"""Compare question-only routers using paired, frozen Qwen/ProofWiki answers."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import random

from .config import PROJECT_ROOT
from .data import load_problems
from .io import digest, file_hash, read_json, write_json, write_jsonl
from .research_sweep import DATASETS, SWEEP, run_directory

TRAIN_PARTS = ("train-0", "train-1")
HENDRYCKS = "PrimeIntellect/Hendrycks-Math"


def _solver_tokens(runtime):
    tokens = runtime["llm_total_tokens"]
    expansion = runtime.get("query_expansion")
    if tokens is not None and expansion:
        tokens += expansion["input_tokens"] + expansion["output_tokens"]
    return tokens


def prepare(output, train_count):
    """Freeze a seeded Hendrycks training sample and both solver configurations."""
    from .research_workflow import freeze

    train = load_problems(PROJECT_ROOT / "data/splits/train.jsonl")
    if any(row["split"] != "train" or row["source"] != HENDRYCKS for row in train):
        raise ValueError("Expected the prepared Hendrycks training split")
    sample = random.Random(592).sample(sorted(train, key=lambda row: row["example_id"]), train_count)
    report_path = SWEEP / "reports/validation/runs.json"
    report = read_json(report_path)
    output.mkdir(parents=True, exist_ok=False)
    freeze(report_path, "R1", output / "r1.json")
    configs = {"r0": report["runs"]["R0"]["config"], "r1": read_json(output / "r1.json")}
    datasets = {name: sample[i::len(TRAIN_PARTS)] for i, name in enumerate(TRAIN_PARTS)}
    for dataset, rows in datasets.items():
        records = output / f"{dataset}.jsonl"
        write_jsonl(records, rows)
        for method, frozen in configs.items():
            config = deepcopy(frozen)
            config["data"].update(records=str(records), split=rows[0]["split"])
            config["experiment"].update(limit=None, allow_heldout=False)
            write_json(output / f"{dataset}-{method}.json", config)
    write_json(output / "design.json", {
        "seed": 592, "counts": {key: len(rows) for key, rows in datasets.items()},
        "frozen_validation_report_sha256": file_hash(report_path),
    })


def paired(records, base_dir, rag_dir):
    from .labels import transition_label
    from .research_data import comparable, load_attempts
    from .research_report import _score

    problems = {r["example_id"]: r for r in load_problems(records)}
    _, base = load_attempts(base_dir, "S0")
    manifest, rag = load_attempts(rag_dir, "S1")
    if base.keys() != problems.keys() or rag.keys() != problems.keys():
        raise ValueError(f"Paired coverage differs from {records}")
    expected_retrieval = manifest["sessions"][-1]["research_retrieval_hash"]
    rows = []
    for key, problem in problems.items():
        b, bg = base[key]
        r, rg = rag[key]
        comparable(b, r)
        if any(b[k] != problem[k] for k in ("source", "source_revision", "split", "question_hash")):
            raise ValueError(f"Saved attempts differ from {records}: {key}")
        if r.get("retrieval_identity") != expected_retrieval or not expected_retrieval:
            raise ValueError(f"Saved retrieval identity differs from the manifest: {key}")
        gradeable = all(not a.get("error_type") and not (
            g["correct"] is None and a["parse_success"] and a["finish_reason"] == "stop")
                        for a, g in ((b, bg), (r, rg)))
        rows.append({
            **{k: problem[k] for k in ("question", "question_hash", "example_id", "source", "split")},
            **{k: b[k] for k in ("model_identity_hash", "generation_config_hash")},
            "retrieval_identity": expected_retrieval, "rag_index_hash": r["retrieval_index_hash"],
            "gradeable": gradeable, "base_tokens": _solver_tokens(b), "rag_tokens": _solver_tokens(r),
            **transition_label(_score(base[key]), _score(rag[key])),
        })
    return rows


def score(rows, choices, probabilities=None):
    from statistics import mean

    from .research_report import paired_interval

    results = [row["rag_correct"] if retrieve else row["base_correct"]
               for row, retrieve in zip(rows, choices)]
    base = [row["base_correct"] for row in rows]
    tokens = [row["rag_tokens"] if retrieve else row["base_tokens"]
              for row, retrieve in zip(rows, choices)]
    summary = {
        "questions": len(rows), "correct": sum(results), "accuracy": mean(results),
        "retrieval_rate": sum(map(bool, choices)) / len(rows),
        "helpful_retrievals": sum(after > before for before, after in zip(base, results)),
        "harmful_retrievals": sum(after < before for before, after in zip(base, results)),
        "accuracy_delta_vs_no_retrieval_ci95": paired_interval(base, results, 592),
        "mean_solver_tokens": mean(t for t in tokens if t is not None) if any(t is not None for t in tokens) else None,
    }
    if probabilities is not None:
        from sklearn.metrics import average_precision_score, roc_auc_score

        gradeable = [(row["label_rag_helps"], float(p)) for row, p in zip(rows, probabilities)
                     if row["gradeable"]]
        summary["gradeable_pairs"] = len(gradeable)
        summary["auprc"] = summary["auroc"] = None
        if len({y for y, _ in gradeable}) == 2:
            labels, scores = zip(*gradeable)
            summary.update(auprc=float(average_precision_score(labels, scores)),
                           auroc=float(roc_auc_score(labels, scores)))
    return summary


def evaluate(output):
    def new_pair(name):
        return paired(output / f"{name}.jsonl", *(output / "runs" / name / m for m in ("r0", "r1")))

    def saved_pair(name):
        return paired(PROJECT_ROOT / DATASETS[name][0], *(run_directory(name, m) for m in ("R0", "R1")))

    train = [row for name in TRAIN_PARTS for row in new_pair(name)]
    datasets = {name: saved_pair(name) for name in DATASETS}
    evaluate_pairs(output, read_json(output / "r1.json"), train, datasets)


def evaluate_pairs(output, config, train, datasets):
    """Fit each representation on matched development answers and replay held-out choices."""
    from .router import REPRESENTATIONS, Router, train_router

    validation = datasets["validation"]
    if any(row["source"] != HENDRYCKS for row in train + validation):
        raise ValueError("Router fitting requires Hendrycks development questions")
    ids = {r["question_hash"] for r in train + validation}
    if len(ids) != len(train) + len(validation) or any(ids & {r["question_hash"] for r in rows}
                                                     for name, rows in datasets.items() if name != "validation"):
        raise ValueError("Development and evaluation question overlap")
    identities = {tuple(r[k] for k in ("model_identity_hash", "generation_config_hash", "retrieval_identity"))
                  for r in train + [row for rows in datasets.values() for row in rows]}
    if len(identities) != 1:
        raise ValueError("Solver, decoding or ProofWiki retrieval changed across splits")
    config = deepcopy(config)
    training_rows, calibration_rows = ([r for r in split if r["gradeable"]] for split in (train, validation))
    policies = {}
    for representation in REPRESENTATIONS:
        config["router"]["representation"] = representation
        path = output / "models" / f"{representation}.joblib"
        if not path.exists():
            train_router(training_rows, calibration_rows, config, path)
        policy = Router(path, config)
        if policy.artifact["train_hash"] != digest(training_rows) or (
                policy.artifact["validation_hash"] != digest(calibration_rows)):
            raise ValueError(f"Existing router was fitted with different labels: {path}")
        policies[representation] = policy
    report = {"training_transitions": dict(Counter(row["transition"] for row in training_rows)),
              "training_excluded": len(train) - len(training_rows), "splits": {}}
    for name, rows in datasets.items():
        questions = [r["question"] for r in rows]
        metrics = {"never_retrieve": score(rows, [False] * len(rows)),
                   "always_retrieve": score(rows, [True] * len(rows)),
                   "oracle": score(rows, [bool(row["label_rag_helps"]) for row in rows])}
        decisions = [{"example_id": row["example_id"], "transition": row["transition"]} for row in rows]
        for representation, policy in policies.items():
            probabilities = policy.probabilities(policy.transform(questions))
            choices = probabilities >= policy.threshold
            metrics[representation] = score(rows, choices, probabilities)
            metrics[representation]["selection"] = policy.artifact["selection"]
            for row, probability, retrieve in zip(decisions, probabilities, choices):
                row[representation] = {"probability": float(probability), "retrieve": bool(retrieve)}
        report["splits"][name] = {"used_for_calibration": name == "validation",
                                  "transitions": dict(Counter(row["transition"] for row in rows)),
                                  "metrics": metrics}
        write_jsonl(output / "evaluation" / f"{name}.jsonl", decisions)
    write_json(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--train-count", type=int, default=400)
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.train_count < len(TRAIN_PARTS):
            parser.error("--train-count must cover every training shard")
        prepare(args.output.resolve(), args.train_count)
    else:
        evaluate(args.output.resolve())


if __name__ == "__main__":
    main()
