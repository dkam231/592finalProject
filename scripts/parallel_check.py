"""Compare a parallel test run with saved one-at-a-time answers and gate the study on it.

The test passes when both question sets finish without errors, at most
--max-changed of each set changes between correct and wrong, and each set runs
at least --min-speedup times faster. On a pass, write the study's solver.json so
its remaining batches answer --slots questions at once. Exit 1 on a failure, so
Slurm jobs that depend on this one are cancelled.
"""
import argparse
import json
from pathlib import Path
import sys

TESTS = {  # test run: (system, saved one-at-a-time run, relative to the project)
    "r0-train0-200": ("S0", "artifacts/research/router-full-20261204/runs/train-0/r0"),
    "r5-val150": ("S1", "artifacts/research/r1-r6-sample150/runs/validation/r5"),
}


def compare(new_dir, old_dir, system, slots, wall_seconds):
    from math_rag.research_data import comparable, load_attempts
    from math_rag.research_report import _score

    manifest, new = load_attempts(new_dir, system)
    _, old = load_attempts(old_dir, system)
    if any(session.get("parallel_slots") != slots for session in manifest["sessions"]):
        raise ValueError(f"{new_dir} did not run with {slots} slots")
    if not new.keys() <= old.keys():
        raise ValueError(f"{new_dir} has questions missing from {old_dir}")
    changed, errors, fresh = [], [], []
    same_answer = same_text = same_evidence = 0
    for key, attempt in new.items():
        before = old[key]
        comparable(before[0], attempt[0])
        if attempt[0]["error_type"]:
            errors.append(key)
        was, now = _score(before), _score(attempt)
        if was != now:
            changed.append({"example_id": key, "one_at_a_time_correct": was, "parallel_correct": now})
        same_answer += before[0]["parsed_answer"] == attempt[0]["parsed_answer"]
        same_text += before[0]["raw_answer"] == attempt[0]["raw_answer"]
        same_evidence += before[0]["retrieved_chunk_ids"] == attempt[0]["retrieved_chunk_ids"]
        if not before[0]["cache_hit"]:
            fresh.append(before[0]["total_end_to_end_ms"] / 1000)
    count = len(new)
    # Saved answers replayed from the cache took no solver time, so estimate the
    # one-at-a-time time from the answers that were actually generated.
    baseline = sum(fresh) / len(fresh) * count
    return {
        "questions": count, "runtime_errors": len(errors),
        "one_at_a_time_accuracy": sum(map(_score, (old[k] for k in new))) / count,
        "parallel_accuracy": sum(map(_score, new.values())) / count,
        "correctness_changed": len(changed), "correctness_changed_rate": len(changed) / count,
        "now_correct": sum(r["parallel_correct"] for r in changed),
        "now_wrong": sum(not r["parallel_correct"] for r in changed),
        "same_final_answer": same_answer, "same_full_text": same_text, "same_evidence": same_evidence,
        "one_at_a_time_seconds_estimate": baseline, "parallel_seconds": wall_seconds,
        "speedup": baseline / wall_seconds, "changed": changed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--max-changed", type=float, default=0.03)
    parser.add_argument("--min-speedup", type=float, default=1.5)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    timing = dict(line.split("\t") for line in (args.test / "timing.tsv").read_text().splitlines())
    results = {name: compare(args.test / "runs" / name, root / saved, system, args.slots,
                             float(timing[name]))
               for name, (system, saved) in TESTS.items()}
    failures = [f"{name}: {problem}" for name, result in results.items() for problem, failed in (
        ("runtime errors", result["runtime_errors"] > 0),
        (f"correctness changed on {result['correctness_changed_rate']:.1%}",
         result["correctness_changed_rate"] > args.max_changed),
        (f"only {result['speedup']:.2f}x faster", result["speedup"] < args.min_speedup),
    ) if failed]
    report = {"slots": args.slots, "max_changed": args.max_changed, "min_speedup": args.min_speedup,
              "passed": not failures, "failures": failures, "results": results}
    (args.test / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, result in results.items():
        print(f"{name}: {result['questions']} questions, accuracy "
              f"{result['one_at_a_time_accuracy']:.1%} -> {result['parallel_accuracy']:.1%}, "
              f"correctness changed on {result['correctness_changed']} "
              f"(+{result['now_correct']}/-{result['now_wrong']}), "
              f"same final answer {result['same_final_answer']}, {result['speedup']:.2f}x faster")
    if failures:
        print("FAILED: " + "; ".join(failures), file=sys.stderr)
        return 1
    solver = {"source": "parallel-source/src", "parallel_slots": args.slots}
    path = args.study / "solver.json"
    if path.exists() and json.loads(path.read_text()) != solver:
        print(f"FAILED: {path} already holds different settings", file=sys.stderr)
        return 1
    path.write_text(json.dumps(solver, indent=2) + "\n")
    print(f"PASSED: wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
