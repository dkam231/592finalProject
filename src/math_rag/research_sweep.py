"""Run and publish the uncapped R0–R6 experiment."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .config import PROJECT_ROOT, load_config
from .io import atomic_text, file_hash, read_json, write_json


SWEEP = PROJECT_ROOT / "artifacts/research/r1-r6-sample150"
SOURCE = SWEEP / "source"
DATASETS = {
    "validation": ("data/splits/research_validation_150.jsonl", "validation", 150),
    "internal-test": ("data/splits/internal_test.jsonl", "internal_test", 1118),
    "math500": ("data/splits/math500.jsonl", "test", 500),
}
METHODS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")
PARTIAL_EXIT = 75


def snapshot():
    """Keep queued jobs on one copy of the code, configs and report template."""
    SWEEP.mkdir(parents=True, exist_ok=True)
    if SOURCE.is_dir():
        return
    with TemporaryDirectory(prefix="source-", dir=SWEEP) as temporary:
        source = Path(temporary) / "source"
        shutil.copytree(PROJECT_ROOT / "src/math_rag", source / "src/math_rag",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(PROJECT_ROOT / "configs", source / "configs",
                        ignore=shutil.ignore_patterns("environment.lock.txt"))
        shutil.copyfile(PROJECT_ROOT / "notebooks/research_sweep_results.py", source / "notebook.py")
        source.rename(SOURCE)


def run_directory(dataset, method):
    return SWEEP / "runs" / dataset / method.lower()


def manifest(dataset, method):
    path = run_directory(dataset, method) / "manifest.json"
    return read_json(path) if path.is_file() else {}


def system_for(method):
    return "S0" if method == "R0" else "S1"


def validation_config(method):
    name = "validation" if method == "R0" else method.lower()
    config = load_config(SOURCE / "configs" / f"research_{name}.yaml")
    config["model"]["context_size"] = 32768
    config["generation"]["max_tokens"] = None
    config["retrieval"]["prompt"] = "optional"
    return config


def report(dataset, methods=METHODS, output=None, figures=True):
    from .research_report import report_runs

    records = PROJECT_ROOT / DATASETS[dataset][0]
    runs = [(method, system_for(method), run_directory(dataset, method)) for method in methods]
    return report_runs(records, runs, "R0", output or SWEEP / "reports" / dataset, 592, figures)


def expansion_config():
    """Select R6's parent using validation accuracy, then mean solver tokens."""
    path = SWEEP / "reports/r6-parent"
    entries = report("validation", METHODS[:-1], output=path, figures=False)
    parent = min(("R3", "R4", "R5"), key=lambda method: (
        -entries[method]["accuracy"], entries[method]["tokens"]["llm_total_tokens"], method))
    write_json(SWEEP / "r6_parent.json", {"method": parent, "validation_accuracy": entries[parent]["accuracy"],
                                        "validation_report_sha256": file_hash(path / "runs.json")})
    config = deepcopy(entries[parent]["config"])
    retrieval = config["retrieval"]
    retrieval.update(method="R6", expansion={"max_tokens": 96})
    if parent == "R4":
        retrieval["reranker"]["enabled"] = True
    return config


def run(dataset, method, minutes):
    from .experiment import run_experiment

    records, split, expected = DATASETS[dataset]
    directory = run_directory(dataset, method)
    before = manifest(dataset, method)
    if dataset == "validation":
        config = expansion_config() if method == "R6" else validation_config(method)
    else:
        from .research_workflow import freeze

        validation = SWEEP / "reports/validation/runs.json"
        if method == "R0":
            config = read_json(validation)["runs"]["R0"]["config"]
        else:
            with TemporaryDirectory(prefix="research-freeze-") as temporary:
                frozen = Path(temporary) / "config.json"
                freeze(validation, method, frozen)
                config = read_json(frozen)
    config["data"].update(records=records, split=split)
    config["experiment"]["allow_heldout"] = dataset == "math500"
    print(f"{dataset} {method}: {expected} questions, resuming from {before.get('completed_answers', 0)}", flush=True)
    run_experiment(config, [system_for(method)], directory, resume=True, time_budget_minutes=minutes)
    after = manifest(dataset, method)
    completed = after.get("completed_answers", 0)
    if after["status"] == "partial" and completed > before.get("completed_answers", 0):
        return PARTIAL_EXIT
    if after["status"] != "completed" or completed != expected or after.get("runtime_errors"):
        raise RuntimeError(f"{dataset} {method} saved {completed}/{expected} answers with status {after['status']}")
    if dataset == "validation" and method == "R6":
        report(dataset)
    return 0


def prepare():
    from .data import load_problems
    from .retrieval import build_index
    from .retrieval_methods import local_reranker

    for dataset, (records, split, expected) in DATASETS.items():
        path = PROJECT_ROOT / records
        problems = load_problems(path)
        source = "HuggingFaceH4/MATH-500" if dataset == "math500" else "PrimeIntellect/Hendrycks-Math"
        if len(problems) != expected or any(row["split"] != split or row["source"] != source for row in problems):
            raise ValueError(f"Unexpected records for {dataset}: {records}")
        if dataset == "validation":
            sample = read_json(path.with_suffix(".manifest.json"))
            if sample["count"] != expected or sample["seed"] != 592 or sample["selected_sha256"] != file_hash(path):
                raise ValueError("The 150-question validation sample does not match its saved manifest.")
    if not (PROJECT_ROOT / "indexes/proofwiki-cpu/manifest.json").is_file():
        raise FileNotFoundError("Build the original dense ProofWiki index first.")
    print(f"Using the pinned reranker at {local_reranker(validation_config('R4')['retrieval']['reranker'])}", flush=True)
    print("Building or verifying the whole-theorem ProofWiki index for R5.", flush=True)
    index = build_index(validation_config("R5"))
    print(f"Whole-theorem index ready: {index['chunk_count']} statements", flush=True)


def write_notebook():
    import nbformat

    from .notebook import build_notebook, execute_analysis

    template = SOURCE / "notebook.py"
    notebook = build_notebook(template)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    execute_analysis(notebook, template.name)
    nbformat.validate(notebook)
    output = PROJECT_ROOT / "notebooks/research_sweep_results.ipynb"
    atomic_text(output, nbformat.writes(notebook) + "\n")
    print(f"Saved {output}", flush=True)


def publish(report_dir=None):
    try:
        for dataset in DATASETS:
            if all(manifest(dataset, method).get("status") == "completed" for method in METHODS):
                output = report_dir / dataset if report_dir is not None else None
                report(dataset, output=output)
                if output is not None:
                    print(f"Saved {output}", flush=True)
    finally:
        if report_dir is None:
            write_notebook()


VOTERS = METHODS[1:]


def validation_order(methods):
    """Order voters by saved validation accuracy (highest first, then method ID) for tie-breaking."""
    from .research_data import load_attempts
    from .research_report import _score

    accuracy = {}
    for method in methods:
        attempts = load_attempts(run_directory("validation", method), system_for(method))[1]
        accuracy[method] = sum(_score(a) for a in attempts.values()) / len(attempts)
    return tuple(sorted(methods, key=lambda m: (-accuracy[m], METHODS.index(m))))


def vote(datasets=tuple(DATASETS), methods=VOTERS, output=None, baseline="R0", tie_break="validation"):
    """Majority-vote the saved answers of ``methods`` for each completed split.

    ``tie_break="validation"`` orders voters by validation accuracy; ``"given"`` keeps
    ``methods`` in the order supplied. The baseline is compared against but never votes.
    """
    from .research_data import load_attempts
    from .io import write_jsonl
    from .voting import summarize_votes, vote_questions

    order = validation_order(methods) if tie_break == "validation" else tuple(methods)
    output = output or SWEEP / "vote" / "-".join(m.lower() for m in order)
    print(f"Voters in tie-break order: {', '.join(order)}; baseline {baseline} does not vote", flush=True)
    summaries = {}
    for dataset in datasets:
        needed = dict.fromkeys((*order, baseline))
        if not all(manifest(dataset, method).get("status") == "completed" for method in needed):
            print(f"Skipping {dataset}: not every method has completed", flush=True)
            continue
        attempts = {m: load_attempts(run_directory(dataset, m), system_for(m))[1] for m in needed}
        rows = vote_questions(attempts, list(order), baseline)
        summaries[dataset] = {"tie_break": tie_break, **summarize_votes(rows, list(order))}
        if tie_break == "validation" and dataset == "validation":
            summaries[dataset]["note"] = "The tie-break order was chosen on this split, so this result is in-sample."
        write_jsonl(output / dataset / "votes.jsonl", rows)
        write_json(output / dataset / "summary.json", summaries[dataset])
        print(f"Saved {output / dataset}", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for stage in ("snapshot", "prepare", "notebook"):
        commands.add_parser(stage)
    publication = commands.add_parser("publish")
    publication.add_argument("--report-dir", type=Path,
                             help="Write completed-split reports to this directory using saved grades")
    voting = commands.add_parser("vote", help="Majority-vote saved answers; no solver or GPU needed")
    voting.add_argument("--methods", default=",".join(VOTERS),
                        help="Comma-separated voting methods (default: R1-R6; the baseline never votes)")
    voting.add_argument("--tie-break", choices=("validation", "given"), default="validation",
                        help="Break ties by validation accuracy (default) or by the order given in --methods")
    voting.add_argument("--baseline", choices=METHODS, default="R0")
    voting.add_argument("--dataset", action="append", choices=DATASETS)
    voting.add_argument("--output", type=Path)
    solve = commands.add_parser("run")
    solve.add_argument("dataset", choices=DATASETS)
    solve.add_argument("method", choices=METHODS)
    solve.add_argument("--minutes", type=float, required=True)
    args = parser.parse_args()
    if args.command == "run":
        return run(args.dataset, args.method, args.minutes)
    if args.command == "vote":
        methods = tuple(m.strip().upper() for m in args.methods.split(",") if m.strip())
        if not methods or any(m not in METHODS for m in methods) or len(set(methods)) != len(methods):
            parser.error(f"--methods must be distinct values from {', '.join(METHODS)}")
        vote(tuple(args.dataset or DATASETS), methods, args.output, args.baseline, args.tie_break)
    elif args.command == "publish":
        publish(args.report_dir)
    else:
        {"snapshot": snapshot, "prepare": prepare, "notebook": write_notebook}[args.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
