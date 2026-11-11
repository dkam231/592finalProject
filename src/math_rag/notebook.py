"""Build the No-RAG notebook from its percent-cell Python source template.

With --execute, evaluate saved-record analysis cells in this process and capture
real outputs. No model is started.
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


# Each variant writes its own notebook and analysis exports; neither overwrites the other.
VARIANTS = {
    "capped": {"stem": "no_rag_analysis", "env": {
        "NO_RAG_CONFIG": "configs/no_rag_internal_test.yaml",
        "NO_RAG_RUN_DIR": "artifacts/runs/qwen-s0-internal-test",
        "NO_RAG_ANALYSIS_DIR": "artifacts/analysis/no_rag"}},
    "uncapped": {"stem": "no_rag_analysis_uncapped", "env": {
        "NO_RAG_CONFIG": "configs/no_rag_internal_test_uncapped.yaml",
        "NO_RAG_RUN_DIR": "artifacts/runs/qwen-s0-internal-test-uncapped",
        "NO_RAG_ANALYSIS_DIR": "artifacts/analysis/no_rag_uncapped"}},
    "math500": {"stem": "no_rag_math500_analysis", "env": {
        "NO_RAG_CONFIG": "configs/no_rag_math500.yaml",
        "NO_RAG_RUN_DIR": "artifacts/runs/qwen-s0-math500",
        "NO_RAG_ANALYSIS_DIR": "artifacts/analysis/no_rag_math500"}},
    "math500_uncapped": {"stem": "no_rag_math500_analysis_uncapped", "env": {
        "NO_RAG_CONFIG": "configs/no_rag_math500_uncapped.yaml",
        "NO_RAG_RUN_DIR": "artifacts/runs/qwen-s0-math500-uncapped",
        "NO_RAG_ANALYSIS_DIR": "artifacts/analysis/no_rag_math500_uncapped"}},
}


def add_arguments(parser):
    """Add notebook selection and execution flags to a CLI parser."""
    parser.add_argument("--execute", action="store_true",
                        help="Run analysis cells against saved files; never runs inference")
    parser.add_argument("--uncapped", action="store_true",
                        help="Analyze the uncapped run into separate notebook/analysis files")
    parser.add_argument("--math500", action="store_true",
                        help="Analyze the held-out MATH-500 run (combine with --uncapped if needed)")


def generate_notebook(args):
    """Build, optionally execute, validate, and export a saved-results notebook."""
    project = PROJECT_ROOT
    key = ("math500_uncapped" if args.uncapped else "math500") if args.math500 else \
        ("uncapped" if args.uncapped else "capped")
    source = project / ("notebooks/no_rag_comparison.py" if key == "capped"
                        else "notebooks/no_rag_analysis.py")
    variant = VARIANTS[key]
    output = project / f"notebooks/{variant['stem']}.ipynb"
    print("[analysis] Loading notebook format tools...", flush=True)
    import nbformat
    notebook = build_notebook(source)
    # Pin the run this notebook analyzes, so re-running it in an editor reads the same run.
    selection = {"LLM_PROJECT": str(project), **variant["env"]}
    os.environ.update(selection)
    notebook.cells.insert(0, nbformat.v4.new_code_cell(
        "# Run selection written by math-rag notebook\nimport os\n"
        f"os.environ.update({selection!r})"))
    nbformat.validate(notebook)
    if args.execute:
        notebook.metadata["analysis_execution"] = {
            "python_executable": sys.executable,
            "executed_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "saved-record analysis only; executed in-process without a kernel/server",
        }
        execute_analysis(notebook, source.name)
    nbformat.validate(notebook)
    nbformat.write(notebook, output)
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
