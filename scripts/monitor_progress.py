#!/usr/bin/env python3
"""Follow saved research evaluations in the terminal using local run files."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
RESEARCH_RUNS = {
    "research-pilot-r0-uncapped": ("Validation baseline", 150),
    "research-pilot-r4-relevant-uncapped": ("Validation RAG", 150),
    "research-internal-test-r4-relevant-uncapped": ("Hendrycks internal test", 1118),
    "research-math500-r4-relevant-uncapped": ("MATH-500", 500),
}
TERMINAL_STATES = {"completed", "failed", "interrupted", "partial"}


def read_manifest(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


class EvaluationTail:
    """Count complete appended grades once per question and system."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.identity = None
        self.rows = {}

    def update(self) -> None:
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            self.rows.clear()
            self.offset, self.identity = 0, None
            return
        with stream:
            info = os.fstat(stream.fileno())
            identity = (info.st_dev, info.st_ino)
            if identity != self.identity or info.st_size < self.offset:
                self.rows.clear()
                self.offset, self.identity = 0, identity
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                if line.strip():
                    try:
                        row = json.loads(line)
                        key = (row["example_id"], row["system"])
                        self.rows[key] = (row["correct"], row.get("scoring_error"))
                    except (ValueError, KeyError, TypeError) as error:
                        raise ValueError(f"Malformed evaluation in {self.path} at byte {self.offset}") from error
                self.offset = stream.tell()

    def counts(self) -> dict:
        verdicts = Counter(verdict for verdict, _ in self.rows.values())
        issues = Counter(issue for _, issue in self.rows.values())
        return {"saved": len(self.rows), "correct": verdicts[True], "incorrect": verdicts[False],
                "ungraded": verdicts[None], "cutoffs": issues["truncated_or_incomplete_generation"],
                "errors": issues["runtime_error"]}


def snapshot(tail: EvaluationTail, label: str, expected: int | None) -> dict:
    manifest = read_manifest(tail.path.parent / "manifest.json")
    tail.update()
    counts = tail.counts()
    state = manifest.get("status", "waiting")
    total = manifest.get("expected_answers")
    if total is None:
        problems = manifest.get("problem_count")
        total = problems * len(manifest.get("systems", ["S0"])) if problems is not None else expected
    sessions = manifest.get("sessions") or [{}]
    if state == "initializing" and counts["saved"] > sessions[-1].get("completed_at_start", 0):
        state = "running"
    result = {"run": tail.path.parent.name, "label": label, "status": state, "total": total, **counts}
    if manifest.get("error"):
        result["error"] = manifest["error"]
    return result


def monitoring_complete(results: list[dict], research_suite: bool) -> bool:
    states = {result["status"] for result in results}
    if states <= TERMINAL_STATES:
        return True
    if research_suite and states <= TERMINAL_STATES | {"waiting"}:
        return any(row["status"] in TERMINAL_STATES - {"completed"} for row in results[:2])
    return False


def monitor(root: Path, names: list[str], interval: float, once: bool, research_suite: bool) -> None:
    interactive = sys.stderr.isatty() and not once
    tails = {name: EvaluationTail(root / name / "evaluation.jsonl") for name in names}
    bars = {}
    previous = None
    if interactive:
        from tqdm import tqdm

        print("Watching saved evaluations. Press Ctrl+C to close the monitor.", file=sys.stderr)
    try:
        while True:
            results = [snapshot(tail, *RESEARCH_RUNS.get(name, (name, None))) for name, tail in tails.items()]
            if results != previous:
                if interactive:
                    for index, result in enumerate(results):
                        saved, total = result["saved"], result["total"]
                        bar = bars.get(result["run"])
                        started = (previous is not None and previous[index]["status"] in {"waiting", "initializing"}
                                   and result["status"] == "running")
                        counts = [result["status"], f"{result['correct']} correct", f"{result['incorrect']} wrong"]
                        for key, label in (("ungraded", "ungraded"), ("cutoffs", "cut off"), ("errors", "errors")):
                            if result[key]:
                                counts.append(f"{result[key]} {label}")
                        postfix = " · ".join(counts)
                        if bar is None or saved < bar.n or started:
                            if bar is not None:
                                bar.close()
                            bar = tqdm(total=total, initial=saved, desc=result["label"], position=index,
                                       dynamic_ncols=True, mininterval=interval, postfix=postfix,
                                       bar_format="{desc} {n_fmt}/{total_fmt} |{bar}|{postfix}  ETA {remaining}")
                            bars[result["run"]] = bar
                        else:
                            bar.total = total
                            bar.set_postfix_str(postfix, refresh=False)
                            if not bar.update(saved - bar.n):
                                bar.refresh()
                else:
                    print(json.dumps({"runs": results}), flush=True)
                previous = results
            if once or monitoring_complete(results, research_suite):
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        for bar in bars.values():
            bar.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", metavar="NAME",
                        help="Run directory name. Repeat to follow several. Defaults to the current research suite.")
    parser.add_argument("--root", default="artifacts/runs", help="Run parent directory, relative to the checkout or absolute")
    parser.add_argument("--interval", type=float, default=5, help="Seconds between file checks (default 5, minimum 2)")
    parser.add_argument("--once", action="store_true", help="Print a JSON snapshot and exit")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 2:
        parser.error("--interval must be at least 2 seconds")
    root = PROJECT / Path(args.root).expanduser()
    names = list(dict.fromkeys(args.run or RESEARCH_RUNS))
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in names):
        parser.error("--run must be a run directory name")
    missing = [name for name in names if name not in RESEARCH_RUNS and not (root / name / "manifest.json").is_file()]
    if missing:
        parser.error(f"No run manifest for {', '.join(missing)} under {root}")
    try:
        monitor(root, names, args.interval, args.once, research_suite=args.run is None)
    except ImportError:
        print("The terminal progress bars require tqdm. Use the project environment or pass --once.", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"Progress monitor: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
