"""Build the final results notebook from its percent-cell Python source.

With --execute, evaluate the analysis cells in this process against saved files and
capture real outputs. No model, kernel or notebook server is started.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import sys

from .config import PROJECT_ROOT
from .io import atomic_text


def execute_analysis(notebook, source_name):
    """Capture real code/display outputs in-process; no ports or child kernels."""
    import nbformat
    from IPython.core.formatters import DisplayFormatter
    from unittest.mock import patch

    formatter = DisplayFormatter()
    namespace = {"__name__": "__notebook__"}
    class Stream:
        """Collect ordinary Python writes as notebook stream outputs."""
        def __init__(self, outputs, name):
            """Bind the output list and stdout/stderr stream name."""
            self.outputs, self.name = outputs, name

        def write(self, text):
            """Append text to a notebook stream output and return its character count."""
            if text:
                if self.outputs and self.outputs[-1].output_type == "stream" and self.outputs[-1].name == self.name:
                    self.outputs[-1].text += text
                else:
                    self.outputs.append(nbformat.v4.new_output("stream", name=self.name, text=text))
            return len(text)

        def flush(self):
            """Provide the file-like flush interface; captured output is already in memory."""
            pass

    count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        count += 1
        print(f"[analysis] Executing cell {count}...", flush=True)
        outputs = []
        def display(*objects, **kwargs):
            for obj in objects:
                data, metadata = formatter.format(obj)
                outputs.append(nbformat.v4.new_output("display_data", data=data, metadata=metadata))

        # Rebind display for every cell; otherwise a name imported in an earlier cell
        # keeps writing into that earlier cell's outputs.
        namespace["display"] = display
        with patch("IPython.display.display", display), redirect_stdout(Stream(outputs, "stdout")), \
                redirect_stderr(Stream(outputs, "stderr")):
            exec(compile(cell.source, f"{source_name}:cell-{index + 1}", "exec"), namespace)
        cell.execution_count = count
        cell.outputs = outputs
    return notebook


def build_notebook(source):
    """Convert percent-marked source cells into a notebook with source-hash metadata."""
    import nbformat

    cells, kind, lines = [], None, []
    def emit():
        """Append the accumulated markdown or code lines as one notebook cell."""
        if kind is None:
            return
        text = "\n".join(lines).strip()
        if kind == "markdown":
            text = "\n".join(line[2:] if line.startswith("# ") else "" if line == "#"
                             else line for line in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            cells.append(nbformat.v4.new_code_cell(text))
    for line in source.read_text().splitlines():
        match = re.fullmatch(r"# %%(?: \[(markdown)\])?", line)
        if match:
            emit()
            kind, lines = ("markdown" if match[1] else "code"), []
        elif kind is not None:
            lines.append(line)
    emit()
    return nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python (finalProject)", "language": "python", "name": "finalProject"},
        "language_info": {"name": "python"},
        "source_template": str(source.name),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    })


SOURCE = Path("notebooks/final_results.py")
OUTPUT = Path("notebooks/final_results.ipynb")


def add_arguments(parser):
    """Add the execution flag to a CLI parser."""
    parser.add_argument("--execute", action="store_true",
                        help="Run the analysis cells against saved files; never runs inference")


def generate_notebook(args):
    """Build, optionally execute, validate, and save the final results notebook."""
    project = PROJECT_ROOT
    source, output = project / SOURCE, project / OUTPUT
    print("[analysis] Loading notebook format tools...", flush=True)
    import nbformat
    notebook = build_notebook(source)
    os.environ["LLM_PROJECT"] = str(project)
    if args.execute:
        notebook.metadata["analysis_execution"] = {
            "python_executable": sys.executable,
            "executed_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "saved-record analysis only; executed in-process without a kernel/server",
        }
        execute_analysis(notebook, source.name)
    nbformat.validate(notebook)
    atomic_text(output, nbformat.writes(notebook) + "\n")
    print(f"Notebook: {output}")
    if not args.execute:
        print("Cells were generated but not executed. Use --execute to populate saved-result analysis.")


def main(argv=None):
    """Support direct module execution as well as the unified CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    generate_notebook(parser.parse_args(argv))


if __name__ == "__main__":
    main()
