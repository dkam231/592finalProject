"""Run the full Hendrycks develop-and-evaluate study for R1–R6."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .config import PROJECT_ROOT
from .data import load_problems
from .io import file_hash, read_json, write_json, write_jsonl
from .research_sweep import DATASETS, METHODS, SOURCE, SWEEP, run_directory, system_for
from .router_study import HENDRYCKS, evaluate_pairs, paired

DEVELOPMENT = {"train": ("data/splits/train.jsonl", 6), "validation": ("data/splits/validation.jsonl", 2)}
HELDOUT = ("internal-test", "math500")
PARTIAL_EXIT = 75


def prepare(output):
    """Freeze the comparison and shard every development question for Slurm."""
    from .research_workflow import freeze

    validation_report = SWEEP / "reports/validation/runs.json"
    report = read_json(validation_report)["runs"]
    heldout = {}
    for name in HELDOUT:
        records, _, count = DATASETS[name]
        heldout[name] = {"records": records, "sha256": file_hash(PROJECT_ROOT / records), "count": count}
        for method in METHODS:
            saved = read_json(run_directory(name, method) / "manifest.json")
            if (saved["status"], saved["completed_answers"], saved["runtime_errors"]) != ("completed", count, 0):
                raise ValueError(f"Missing a complete saved output for {name} {method}")

    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(__file__).resolve().parent, output / "source/math_rag", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    configs = output / "configs"
    for method in METHODS[1:]:
        freeze(validation_report, method, configs / f"{method.lower()}.json")
    originals = {method: read_json(configs / f"{method.lower()}.json") for method in METHODS[1:]}
    originals["R0"] = report["R0"]["config"]

    shards = {}
    for name, (records, parts) in DEVELOPMENT.items():
        problems = load_problems(PROJECT_ROOT / records)
        if len(problems) < parts or any((r["source"], r["split"]) != (HENDRYCKS, name) for r in problems):
            raise ValueError(f"Unexpected Hendrycks records for {name}")
        shards[name] = []
        for i in range(parts):
            shard = f"{name}-{i}"
            payload = problems[i::parts]
            split_path = output / "records" / f"{shard}.jsonl"
            write_jsonl(split_path, payload)
            for method, original in originals.items():
                config = deepcopy(original)
                config["data"].update(records=str(split_path), split=name)
                config["experiment"].update(limit=None, allow_heldout=False, live=False)
                write_json(configs / method.lower() / f"{shard}.json", config)
            shards[name].append({"name": shard, "count": len(payload), "sha256": file_hash(split_path)})

    batches = {stage: [[method, shard] for method in group for split in shards.values() for shard in split]
               for stage, group in (("r1", METHODS[:2]), ("r2-r6", METHODS[2:]))}
    write_json(output / "design.json", {
        "validation_report_sha256": file_hash(validation_report), "development": shards, "heldout": heldout,
        "batches": batches, "method_provenance": {method: {key: report[method][key] for key in (
            "model_identity_hash", "generation_config_hash", "retrieval_identity")} for method in METHODS},
    })


def _records(output, shard):
    path = output / "records" / f"{shard['name']}.jsonl"
    if file_hash(path) != shard["sha256"]:
        raise ValueError(f"Question shard changed after preparation: {path}")
    return path


def _solver_environment(output):
    """Return the solve subprocess environment, optionally overridden by the study's solver.json.

    solver.json may name another copy of the solver code ("source", relative to the
    study) and how many questions to answer at once ("parallel_slots"). Neither
    changes the model, answer settings, or retrieval.
    """
    path = output / "solver.json"
    options = read_json(path) if path.is_file() else {}
    unknown = set(options) - {"source", "parallel_slots"}
    if unknown:
        raise ValueError(f"Unknown solver.json settings: {sorted(unknown)}")
    source = output / options["source"] if "source" in options else SOURCE / "src"
    if not (source / "math_rag").is_dir():
        raise ValueError(f"No math_rag package under {source}")
    env = {**os.environ, "PYTHONPATH": str(source)}
    if "parallel_slots" in options:
        env["LLAMA_PARALLEL"] = str(options["parallel_slots"])
    return env


def solve(output, stage, task, minutes):
    plan = read_json(output / "design.json")["batches"][stage]
    if not 0 <= task < len(plan):
        raise ValueError(f"No task {task} in {stage}")
    method, shard = plan[task]
    _records(output, shard)
    run_dir = output / "runs" / shard["name"] / method.lower()
    manifest_path = run_dir / "manifest.json"
    before = read_json(manifest_path) if manifest_path.is_file() else {}
    if (before.get("status"), before.get("completed_answers"), before.get("runtime_errors")) == (
            "completed", shard["count"], 0):
        return 0
    config = output / "configs" / method.lower() / f"{shard['name']}.json"
    env = _solver_environment(output)
    subprocess.run([sys.executable, "-m", "math_rag", "run", "--config", str(config),
                    "--system", system_for(method), "--output-dir", str(run_dir), "--resume",
                    "--time-budget-minutes", str(minutes)], env=env, check=True, cwd=PROJECT_ROOT)
    manifest = read_json(manifest_path)
    status, count, errors = (manifest[key] for key in ("status", "completed_answers", "runtime_errors"))
    if errors == 0:
        if status == "completed" and count == shard["count"]:
            return 0
        if status == "partial" and count > before.get("completed_answers", 0):
            return PARTIAL_EXIT
    raise RuntimeError(f"{method} {shard['name']} saved {count}/{shard['count']} with status {status}, errors {errors}")


def evaluate(output, method):
    design = read_json(output / "design.json")
    expected = design["method_provenance"][method]

    def development(split):
        rows = []
        for shard in design["development"][split]:
            run_dir = output / "runs" / shard["name"]
            rows.extend(paired(_records(output, shard), run_dir / "r0", run_dir / method.lower()))
        return rows

    train = development("train")
    datasets = {"validation": development("validation")}
    for name in HELDOUT:
        spec = design["heldout"][name]
        path = PROJECT_ROOT / spec["records"]
        if file_hash(path) != spec["sha256"]:
            raise ValueError(f"Held-out records changed after preparation: {path}")
        rows = paired(path, run_directory(name, "R0"), run_directory(name, method))
        if len(rows) != spec["count"]:
            raise ValueError(f"Incomplete held-out coverage for {name} {method}")
        datasets[name] = rows
    if any(any(row[k] != v for k, v in expected.items())
           for split in (train, *datasets.values()) for row in split):
        raise ValueError(f"Observed model, decoding, or retrieval differs from the frozen {method} condition")

    evaluate_pairs(output / "results" / method.lower(), read_json(output / "configs" / f"{method.lower()}.json"),
                   train, datasets)


def publish(output):
    results = {method: read_json(output / "results" / method.lower() / "summary.json") for method in METHODS[1:]}
    write_json(output / "summary.json", {"evaluation": "paired replay", "methods": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    run = commands.add_parser("solve")
    run.add_argument("stage", choices=("r1", "r2-r6"))
    run.add_argument("task", type=int)
    run.add_argument("--minutes", type=float, required=True)
    replay = commands.add_parser("evaluate")
    replay.add_argument("method", choices=METHODS[1:])
    commands.add_parser("publish")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output)
    elif args.command == "solve":
        return solve(output, args.stage, args.task, args.minutes)
    elif args.command == "evaluate":
        evaluate(output, args.method)
    else:
        publish(output)


if __name__ == "__main__":
    sys.exit(main())
