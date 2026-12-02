"""Run the early-stopping majority vote live over R1-R6. R0 is the baseline and never votes.

fit        Choose the voting order and stop rule from saved Hendrycks validation answers only:
           voters are ordered by validation accuracy, and ``stop_at`` is the candidate with the
           highest validation accuracy, then the fewest tokens.
run        For each question, call the methods in that order through one shared Qwen server and
           stop once ``stop_at`` answers agree or the winner can no longer change. Generation and
           retrieval caches are bypassed, so every answer is newly generated. Each call is saved
           as it finishes, so a requeued job resumes without regenerating.
summarize  Compare the live vote with the saved R0 run on the same questions, and report how
           often each live call reproduced the sweep's saved answer for that method.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import uuid

from .config import PROJECT_ROOT
from .io import append_jsonl, digest, exclusive_lock, file_hash, read_json, read_jsonl, write_json
from .research_sweep import DATASETS, PARTIAL_EXIT, SWEEP, run_directory, system_for, validation_order
from .voting import usable_vote, vote_decision

VOTERS = ("R1", "R2", "R3", "R4", "R5", "R6")
CANDIDATE_STOPS = (2, 3, 4, None)
ROOT = SWEEP / "adaptive-vote"
POLICY = ROOT / "policy.json"


# ------------------------------------------------------------------------------------------- fit
def choose_stop(candidates):
    """Highest validation accuracy, then fewest mean tokens, then the earlier candidate."""
    return min(enumerate(candidates),
               key=lambda item: (-round(item[1]["accuracy"], 12), item[1]["mean_tokens"], item[0]))[1]


def fit(output=POLICY):
    from .research_data import load_attempts
    from .voting import sequential_questions

    order = list(validation_order(VOTERS))
    attempts = {m: load_attempts(run_directory("validation", m), system_for(m))[1] for m in order}
    candidates = []
    for stop_at in CANDIDATE_STOPS:
        rows = sequential_questions(attempts, order, stop_at)
        n = len(rows)
        candidates.append({"stop_at": stop_at, "accuracy": sum(r["correct"] for r in rows) / n,
                           "mean_calls": sum(len(r["calls"]) for r in rows) / n,
                           "mean_tokens": sum(r["tokens"] for r in rows) / n})
    chosen = choose_stop(candidates)
    policy = {"voters": order, "stop_at": chosen["stop_at"], "baseline": "R0",
              "selection": "voters by validation accuracy; stop_at by validation accuracy, then fewest tokens",
              "validation_questions": len(next(iter(attempts.values()))), "candidates": candidates,
              "validation_evaluations_sha256": {m: file_hash(run_directory("validation", m) / "evaluation.jsonl")
                                                for m in order},
              "fitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_json(output, policy)
    return policy


# ------------------------------------------------------------------------------------------- run
def answer_question(order, stop_at, saved, call):
    """Call voters in ``order`` until the vote stops; return (call records, winning cluster).

    ``saved`` maps method -> a record kept from an earlier session (reused, not regenerated)
    and ``call(method)`` generates, saves and returns a new record.
    """
    calls, votes = [], []
    for method in order:
        record = saved.get(method) or call(method)
        calls.append(record)
        votes.append((method, usable_vote(record["runtime"])))
        stop, winner, _ = vote_decision(votes, len(order), stop_at)
        if stop:
            return calls, winner
    raise AssertionError("vote_decision stops once every voter has been called")


def method_configs(dataset, order, output):
    """The exact configs the sweep used for each voter on this split, switched to live generation."""
    configs = {}
    for method in order:
        manifest = read_json(run_directory(dataset, method) / "manifest.json")
        if manifest.get("status") != "completed":
            raise RuntimeError(f"The sweep's {dataset} {method} run is not complete")
        config = deepcopy(manifest["config"])
        config["experiment"]["live"] = True
        # Keep retrieval-stage writes inside this run instead of the sweep's shared cache.
        config["retrieval"]["cache_dir"] = str(Path(output) / "stage-cache")
        if dataset != "validation" and not config.get("research_freeze"):
            raise RuntimeError(f"{dataset} {method} has no frozen validation selection")
        configs[method] = config
    shared = {digest({k: c[k] for k in ("seed", "model", "generation")}) for c in configs.values()}
    if len(shared) != 1:
        raise ValueError("All voters must share one model and generation configuration")
    return configs


def _vote_row(run_id, problem, calls, winner, order):
    from .research_report import _score

    chosen = winner["methods"][0] if winner else order[0]
    record = next(c for c in calls if c["method"] == chosen)
    runtimes = [c["runtime"] for c in calls]
    return {
        "run_id": run_id, "example_id": problem["example_id"], "calls": [c["method"] for c in calls],
        "chosen_method": chosen, "voted_answer": winner["answer"] if winner else None,
        "winner_votes": len(winner["methods"]) if winner else 0,
        "winner_methods": winner["methods"] if winner else [],
        "correct": _score((record["runtime"], record["evaluation"])), "evaluation": record["evaluation"],
        "llm_input_tokens": sum(r["llm_input_tokens"] or 0 for r in runtimes),
        "llm_output_tokens": sum(r["llm_output_tokens"] or 0 for r in runtimes),
        "llm_total_tokens": sum(r["llm_total_tokens"] or 0 for r in runtimes),
        "llm_generation_ms": sum(r["llm_generation_ms"] or 0 for r in runtimes),
        "elapsed_ms": sum(r["total_end_to_end_ms"] or 0 for r in runtimes),
    }


def run(dataset, minutes=None, output=None, limit=None):
    """Run or resume the live vote. Returns 0 when complete, PARTIAL_EXIT when the budget ran out."""
    from .answers import require_grader_ready
    from .data import load_problems
    from .experiment import environment, evaluate
    from .pipeline import ExperimentPipeline
    from .retrieval_methods import local_reranker, make_retriever
    from .solver import make_solver

    started = time.monotonic()
    policy = read_json(POLICY)
    order, stop_at = policy["voters"], policy["stop_at"]
    output = Path(output or ROOT / (dataset if limit is None else f"{dataset}-first{limit}"))
    with exclusive_lock(output / ".run.lock"):
        configs = method_configs(dataset, order, output)
        records = PROJECT_ROOT / DATASETS[dataset][0]
        problems = load_problems(records, limit)
        config_hash = digest({"policy": {"voters": order, "stop_at": stop_at},
                              "configs": configs, "data_sha256": file_hash(records), "limit": limit})
        manifest_path = output / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {
            "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
            "config_hash": config_hash, "dataset": dataset, "limit": limit, "policy": policy,
            "configs": configs, "problem_count": len(problems), "sessions": []}
        if manifest["config_hash"] != config_hash:
            raise RuntimeError(f"{output} was started with a different policy, config or data; use a new --output")
        run_id = manifest["run_id"]
        saved, done = {}, set()
        if (output / "calls.jsonl").exists():
            for record in read_jsonl(output / "calls.jsonl"):
                if record["runtime"]["run_id"] != run_id:
                    raise RuntimeError("Saved call from a different run")
                if not record["runtime"]["error_type"]:  # failed calls are retried on resume
                    saved[record["example_id"], record["method"]] = record
        if (output / "votes.jsonl").exists():
            done = {row["example_id"] for row in read_jsonl(output / "votes.jsonl")}
        session = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "completed_at_start": len(done), "time_budget_minutes": minutes,
                   "slurm_job": os.environ.get("SLURM_JOB_ID"), "environment": environment()}
        manifest["sessions"].append(session)
        manifest["status"] = "running"
        write_json(manifest_path, manifest)
        print(f"[startup] {dataset}: {len(problems)} questions, {len(done)} already voted. Voters "
              f"{', '.join(order)}; stop when {stop_at or 'the winner is decided'} agree. Results: {output}",
              file=sys.stderr, flush=True)
        require_grader_ready()
        solver = make_solver(configs[order[0]])
        partial = False
        try:
            pipelines = {}
            for method in order:
                config = configs[method]
                retrieval = config["retrieval"]
                if method == "R4" or method == "R6" and retrieval.get("reranker", {}).get("enabled"):
                    local_reranker(retrieval.get("reranker", {}))
                retriever = make_retriever(retrieval)
                pipeline = ExperimentPipeline(config, solver, None, retriever)
                frozen = config.get("research_freeze")
                if frozen and (retriever.identity != frozen["retrieval_identity"]
                               or pipeline.model_hash != frozen["model_identity_hash"]):
                    raise RuntimeError(f"{method}'s index or model differs from its frozen validation selection")
                pipelines[method] = pipeline
            session["model_identity"] = solver.identity
            write_json(manifest_path, manifest)
            print("[startup] Ready.", file=sys.stderr, flush=True)
            for index, problem in enumerate(problems, 1):
                key = problem["example_id"]
                if key in done:
                    continue
                if minutes is not None and time.monotonic() - started >= minutes * 60:
                    partial = True
                    break

                def call(method, problem=problem):
                    runtime = pipelines[method].answer(problem, "S1", run_id, config_hash)
                    record = {"example_id": problem["example_id"], "method": method,
                              "runtime": runtime, "evaluation": evaluate(runtime, problem)}
                    append_jsonl(output / "calls.jsonl", record)
                    if runtime["error_type"]:
                        raise RuntimeError(f"{method} failed on {problem['example_id']}: "
                                           f"{runtime['error_type']}: {runtime['error_message']}")
                    return record

                previous = {m: saved[key, m] for m in order if (key, m) in saved}
                calls, winner = answer_question(order, stop_at, previous, call)
                row = _vote_row(run_id, problem, calls, winner, order)
                append_jsonl(output / "votes.jsonl", row)
                done.add(key)
                print(f"[{len(done)}/{len(problems)}] {key}: {row['voted_answer']} via {row['chosen_method']} "
                      f"({row['winner_votes']} of {len(calls)} calls: {','.join(row['calls'])}) "
                      f"tokens={row['llm_total_tokens']} elapsed={row['elapsed_ms'] / 1000:.1f}s "
                      f"correct={row['correct']}", flush=True)
        finally:
            solver.close()
            manifest = read_json(manifest_path)
            manifest["completed_questions"] = len(done)
            manifest["status"] = "completed" if len(done) == len(problems) else "partial"
            manifest["sessions"][-1]["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            write_json(manifest_path, manifest)
    if manifest["status"] == "completed":
        summarize(dataset, output)
        return 0
    return PARTIAL_EXIT if partial else 1


# ------------------------------------------------------------------------------------- summarize
def summarize(dataset, output=None):
    """Compare the live vote with the saved R0 run and the saved per-method answers."""
    from .research_data import load_attempts
    from .research_report import _score, paired_interval
    from .voting import mcnemar_exact, same_answer

    output = Path(output or ROOT / dataset)
    manifest = read_json(output / "manifest.json")
    votes = read_jsonl(output / "votes.jsonl")
    calls = [c for c in read_jsonl(output / "calls.jsonl") if not c["runtime"]["error_type"]]
    base = load_attempts(run_directory(dataset, "R0"), system_for("R0"))[1]
    n = len(votes)
    voted = [row["correct"] for row in votes]
    r0 = [_score(base[row["example_id"]]) for row in votes]
    gains = sum(v and not b for b, v in zip(r0, voted))
    losses = sum(b and not v for b, v in zip(r0, voted))
    r0_tokens = sum(base[row["example_id"]][0]["llm_total_tokens"] or 0 for row in votes)
    r0_ms = sum(base[row["example_id"]][0]["total_end_to_end_ms"] or 0 for row in votes)
    sweep, reproduced = {}, Counter()
    for record in calls:
        method, key = record["method"], record["example_id"]
        if method not in sweep:
            sweep[method] = load_attempts(run_directory(dataset, method), system_for(method))[1]
        before, now = usable_vote(sweep[method][key][0]), usable_vote(record["runtime"])
        same = before == now or (before is not None and now is not None and same_answer(before, now))
        reproduced["same" if same else "different"] += 1
    summary = {
        "dataset": dataset, "questions": n, "complete": manifest.get("status") == "completed",
        "policy": {"voters": manifest["policy"]["voters"], "stop_at": manifest["policy"]["stop_at"]},
        "vote_accuracy": sum(voted) / n, "r0_accuracy": sum(r0) / n,
        "vote_vs_r0": {"delta": (sum(voted) - sum(r0)) / n, "gains": gains, "losses": losses,
                       "mcnemar_p": mcnemar_exact(gains, losses), "ci95": paired_interval(r0, voted, 592)},
        "mean_calls": sum(len(row["calls"]) for row in votes) / n,
        "calls_per_question": dict(sorted(Counter(len(row["calls"]) for row in votes).items())),
        "mean_tokens_vote": sum(row["llm_total_tokens"] for row in votes) / n,
        "mean_tokens_r0": r0_tokens / n,
        "token_ratio_vs_r0": sum(row["llm_total_tokens"] for row in votes) / r0_tokens,
        "mean_seconds_vote": sum(row["elapsed_ms"] for row in votes) / n / 1000,
        "mean_seconds_r0": r0_ms / n / 1000,
        "chosen_method_counts": dict(Counter(row["chosen_method"] for row in votes)),
        "live_calls_matching_saved_answer": reproduced["same"] / sum(reproduced.values()) if reproduced else None,
        "note": "R0 is the sweep's saved baseline run for the same questions; it does not vote.",
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fit", help="Choose order and stop rule from saved validation answers")
    solve = commands.add_parser("run", help="Run or resume the live vote on one split (GPU)")
    solve.add_argument("dataset", choices=DATASETS)
    solve.add_argument("--minutes", type=float, help="Stop between questions after this many minutes")
    solve.add_argument("--limit", type=int, help="Only the first N questions (smoke test; separate output)")
    solve.add_argument("--output", type=Path)
    report = commands.add_parser("summarize", help="Compare a finished or partial live vote with R0")
    report.add_argument("dataset", choices=DATASETS)
    report.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        policy = fit()
        print(f"Saved {POLICY}: voters {', '.join(policy['voters'])}, stop_at={policy['stop_at']}")
        return 0
    if args.command == "run":
        return run(args.dataset, args.minutes, args.output, args.limit)
    summary = summarize(args.dataset, args.output)
    print({k: v for k, v in summary.items() if k != "note"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
