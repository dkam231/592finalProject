"""One command-line interface for data, experiments, audits, and notebooks.

Use ``math-rag --help`` or ``python -m math_rag --help`` from an editable
installation. Each operation imports its heavier dependencies only when used.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
import uuid

from .config import PROJECT_ROOT, load_config, project_path
from .io import read_json, read_jsonl, write_json
from .research_workflow import SYSTEMS, add_research_parser

OPERATIONS = {
    "download": "Download and checksum the configured datasets",
    "download-model": "Download a pinned GGUF checkpoint and register it",
    "download-embedding": "Download and checksum the frozen BGE embedding model",
    "download-reranker": "Install and checksum the pinned BGE cross-encoder for R4",
    "register-models": "Verify GGUF files already present in the model store",
    "prepare": "Normalize verified datasets, audit overlap, and create splits",
    "index": "Build the local ProofWiki retrieval index",
    "inspect-retrieval": "Inspect evidence returned for development questions",
    "run": "Run an S0–S2 or B0–B8 system, optionally resuming saved answers",
    "paired": "Run S0 and S1 on the same development questions",
    "smoke": "Check the pipeline using offline synthetic fixtures",
    "labels": "Create router labels from paired development runs",
    "train-router": "Fit and select a question-only router on development labels",
    "export": "Export saved evaluation records",
}


def build_parser():
    """Expose the workflow through subcommands, keeping special analysis options separate."""
    parser = argparse.ArgumentParser(prog="math-rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in OPERATIONS.items():
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument("--config", default="configs/smoke.yaml" if name == "smoke"
                             else "configs/pilot.yaml")
        command.add_argument("--output-dir")
        command.add_argument("--source", nargs="+", choices=["hendrycks", "math500", "proofwiki"])
        command.add_argument("--model", choices=["qwen", "llama", "phi"])
        command.add_argument("--revision")
        command.add_argument("--records")
        command.add_argument("--limit", type=int)
        command.add_argument("--system", choices=("S0", "S1", "S2", *SYSTEMS), default="S0")
        command.add_argument("--run-dir")
        command.add_argument("--train-labels", default="artifacts/labels/train/labels.jsonl")
        command.add_argument("--validation-labels", default="artifacts/labels/validation/labels.jsonl")
        command.add_argument("--live", action="store_true")
        command.add_argument("--resume", action="store_true")
        command.add_argument("--time-budget-minutes", type=float,
                             help="Stop between answers after this session budget; resume later")
        command.add_argument("--allow-heldout", action="store_true",
                             help="Explicit final evaluation only; freeze settings before using")
    notebook = commands.add_parser("notebook", help="Generate or execute saved-results notebooks")
    from .notebook import add_arguments
    add_arguments(notebook)
    commands.add_parser("check-grader", help="Check installed answer-parser dependencies")
    audit = commands.add_parser("audit", help="Review saved grading without changing original records")
    audit.add_argument("--run-dir", required=True)
    audit.add_argument("--output-dir", help="New directory outside the original run")
    audit.add_argument("--sample-size", type=int, default=25)
    audit.add_argument("--seed", type=int, default=592)
    audit.add_argument("--regrade", action="store_true",
                       help="Recompute completed-answer grades in separate audit files")
    add_research_parser(commands)
    return parser


def main(argv=None):
    """Parse a workflow subcommand and execute only the explicitly selected operation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command.replace("-", "_")
    if command == "research":
        from .research_workflow import run_research
        return run_research(args)
    if command == "notebook":
        from .notebook import generate_notebook
        return generate_notebook(args)
    if command == "check_grader":
        from .answers import check_grader
        return check_grader()
    if command == "audit":
        from .grading_audit import audit_grading
        run = project_path(args.run_dir)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = project_path(args.output_dir) if args.output_dir else \
            PROJECT_ROOT / "artifacts/analysis/grading_audit" / run.name / (stamp + "-" + uuid.uuid4().hex[:8])
        result = audit_grading(run, PROJECT_ROOT, output, args.sample_size, args.seed, args.regrade)
        print(json.dumps(result, indent=2))
        print(f"Audit files: {output}")
        return
    config = load_config(args.config)
    if args.records:
        config["data"]["records"] = args.records
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        config["experiment"]["limit"] = args.limit
    if args.model:
        config["model"]["name"] = args.model
    if args.live:
        config["experiment"]["live"] = True
    if args.allow_heldout:
        config["experiment"]["allow_heldout"] = True
    if command == "download_model":
        from .download import download_model
        download_model(args.model or "qwen", args.revision)
    elif command == "download":
        from .download import download_datasets
        download_datasets(config, args.source)
    elif command == "download_embedding":
        from .download import download_embedding
        print(download_embedding()["local_dir"])
    elif command == "download_reranker":
        from .download import download_reranker
        print(download_reranker(args.revision)["local_dir"])
    elif command == "register_models":
        from .registry import register_models
        register_models([args.model] if args.model else None, args.revision)
    elif command == "prepare":
        from .data import prepare_data
        report = prepare_data(config)
        if args.output_dir:
            write_json(project_path(args.output_dir) / "prepared.json", report)
        print(report["split_sizes"])
    elif command == "index":
        from .retrieval import build_index
        if args.output_dir:
            config["retrieval"]["index_dir"] = args.output_dir
        print(build_index(config))
    elif command == "inspect_retrieval":
        from .data import load_problems
        from .io import write_jsonl
        from .retrieval_methods import make_retriever
        if config["retrieval"].get("method") == "R6":
            parser.error("Use run --system S1 for R6 to generate the expansion with the frozen solver")
        retriever = make_retriever(config["retrieval"])
        matches = []
        for problem in load_problems(project_path(config["data"]["records"]), args.limit or 10):
            documents, timings = retriever.search(problem["question"], config["retrieval"]["top_k"])
            matches.append({"example_id": problem["example_id"], "question": problem["question"],
                            "documents": documents, **timings})
            print(problem["question"])
            for document in documents:
                print(document["chunk_id"], document["score"], document["title"], document["url"])
        output = project_path(args.output_dir or "reports/retrieval-inspection")
        write_jsonl(output / "matches.jsonl", matches)
    elif command in ("run", "paired", "smoke"):
        from .experiment import run_experiment
        from .retrieval import build_index
        if command == "smoke" and config["model"]["backend"] == "fake":
            build_index(config)
        if command == "paired" and config["retrieval"].get("method"):
            parser.error("For research retrieval use separate S0 and S1 runs and research router-features")
        systems = ["S0", "S1"] if command in ("paired", "smoke") else [args.system]
        output = run_experiment(config, systems, args.output_dir, args.resume,
                                args.time_budget_minutes)
        print(f"Run outputs: {output}")
        if command in ("paired", "smoke"):
            from .data import load_problems
            from .labels import create_labels
            report = create_labels(output / "runtime.jsonl", output / "evaluation.jsonl",
                                   load_problems(project_path(config["data"]["records"])),
                                   output / "labels")
            print(report)
        if read_json(output / "manifest.json")["runtime_errors"]:
            raise SystemExit("One or more runtime rows failed; inspect runtime.jsonl")
    elif command == "labels":
        from .data import load_problems
        from .labels import create_labels
        if not args.run_dir:
            parser.error("--run-dir is required")
        run = project_path(args.run_dir)
        print(create_labels(run / "runtime.jsonl", run / "evaluation.jsonl",
                            load_problems(project_path(config["data"]["records"])),
                            project_path(args.output_dir) if args.output_dir else run / "labels"))
    elif command == "train_router":
        from .router import train_router
        train = read_jsonl(project_path(args.train_labels))
        validation = read_jsonl(project_path(args.validation_labels))
        artifact = project_path(args.output_dir) / "router.joblib" if args.output_dir else \
            project_path(config["router"]["artifact"])
        result = train_router(train, validation, config, artifact)
        print(result["selection"])
    elif command == "export":
        from .experiment import export_evaluation
        if not args.run_dir:
            parser.error("--run-dir is required")
        run = project_path(args.run_dir)
        print(export_evaluation(run, project_path(args.output_dir) if args.output_dir else
                                PROJECT_ROOT / "artifacts/evaluation" / run.name))
    else:
        raise ValueError(f"Unknown command: {command}")


if __name__ == "__main__":
    raise SystemExit(main())
