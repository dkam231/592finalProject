"""Validate and summarize saved S0 results without loading a solver.

Join the original scoring decisions, retain failed and ungraded attempts, and
separate grading coverage from accuracy among graded answers. Provide tables,
figures, and exports for the notebook; never run inference or regrade answers.
"""
from collections import Counter, defaultdict
import csv
import html
import math
from pathlib import Path
import statistics

from .io import digest, file_hash, read_json, read_jsonl, write_json

OUTCOME_COLORS = {
    "Correct": "#138b82", "Incorrect": "#b84650", "Truncated": "#e0a33d",
    "Runtime error": "#713d78", "Ungraded": "#8b96a5", "Awaiting grading": "#cad1db",
}


def _finite(value):
    """Accept finite numeric measurements while excluding booleans and missing values."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _percentile(values, fraction):
    """Compute a linearly interpolated percentile, or None for an empty sample."""
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    left, right = math.floor(position), math.ceil(position)
    return values[left] + (values[right] - values[left]) * (position - left)


def _stats(values):
    """Summarize finite measurements with count, mean, median, p95, and total."""
    values = [float(value) for value in values if _finite(value)]
    return {"n": len(values), "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "p95": _percentile(values, .95), "total": sum(values) if values else None}


def _read_rows(path, allow_partial=False):
    """Read JSONL, tolerating only an incomplete final append when a run is unfinished."""
    if not path.exists():
        return []
    # A notebook may be refreshed while a foreground job appends its last row.
    # Ignore only an incomplete final line in a noncompleted run; all other
    # JSON corruption is an error, not an exclusion from analysis.
    import json
    text = path.read_text()
    lines = text.splitlines()
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if allow_partial and index == len(lines) - 1 and not text.endswith("\n"):
                break
            raise
    return rows


def summarize_rows(rows, expected_count):
    """Count all attempted outcomes and compute clearly separated coverage/accuracy/costs.

    Latency uses live nonreplayed rows. Missing token counters stay missing;
    they do not become zero-cost observations.
    """
    outcomes = Counter(row["outcome"] for row in rows)
    graded = outcomes["Correct"] + outcomes["Incorrect"]
    live = [row for row in rows if row.get("measurement_mode") == "live" and not row.get("cache_hit")]
    usage = [row for row in rows if all(_finite(row.get(k)) for k in
             ("llm_input_tokens", "llm_output_tokens", "llm_total_tokens"))]
    return {
        "expected_questions": expected_count, "attempted_questions": len(rows),
        "remaining_questions": expected_count - len(rows), "graded_questions": graded,
        "correct_questions": outcomes["Correct"], "incorrect_questions": outcomes["Incorrect"],
        "ungraded_questions": len(rows) - graded,
        "completion_fraction": len(rows) / expected_count if expected_count else None,
        "grading_coverage": graded / len(rows) if rows else None,
        "accuracy_among_graded": outcomes["Correct"] / graded if graded else None,
        "confirmed_correct_share_of_attempted": outcomes["Correct"] / len(rows) if rows else None,
        # A full-benchmark score exists only after every selected question has
        # an attempt. Failed/ungraded attempts earn no confirmed success; their
        # mathematical correctness remains unknown in the individual records.
        "benchmark_accuracy": outcomes["Correct"] / expected_count
        if expected_count and len(rows) == expected_count else None,
        "outcomes": dict(outcomes), "parse_failures": sum(not r["parse_success"] for r in rows),
        "truncated_questions": sum(r.get("finish_reason") == "length" for r in rows),
        "runtime_errors": sum(bool(r.get("error_type")) for r in rows),
        "cache_replays": sum(bool(r.get("cache_hit")) for r in rows),
        "live_latency_seconds": _stats([r["total_end_to_end_ms"] / 1000 for r in live
                                         if _finite(r.get("total_end_to_end_ms"))]),
        "input_tokens": _stats([r["llm_input_tokens"] for r in usage]),
        "output_tokens": _stats([r["llm_output_tokens"] for r in usage]),
        "total_tokens": _stats([r["llm_total_tokens"] for r in usage]),
        "usage_rows": len(usage), "missing_usage_rows": len(rows) - len(usage),
    }


def load_no_rag_run(directory, project_root):
    """Validate a saved S0 run and join its original grading records for analysis.

    Return None if no manifest exists. Reject mixed provenance, duplicate rows,
    retrieval activity, and inconsistent usage; preserve partial/missing grading.
    """
    root, directory = Path(project_root).resolve(), Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = read_json(manifest_path)
    if manifest["systems"] != ["S0"]:
        raise ValueError(f"Notebook expects a standalone No-RAG run: {directory}")
    source_path = Path(manifest["config"]["data"]["records"])
    if not source_path.is_absolute():
        source_path = root / source_path
    if digest({"config": manifest["config"], "data_sha256": file_hash(source_path)}) != manifest["run_config_hash"]:
        raise ValueError("Dataset/configuration hash differs from saved run provenance")
    problems = read_jsonl(source_path)
    limit = manifest["config"]["experiment"]["limit"]
    if limit is not None:
        problems = problems[:limit]
    problem_map = {r["example_id"]: r for r in problems}
    if len(problem_map) != len(problems) or len(problems) != manifest["problem_count"]:
        raise ValueError("Problem IDs/count differ from the run manifest")
    partial = manifest.get("status") != "completed"
    runtime = _read_rows(directory / "runtime.jsonl", partial)
    evaluation = _read_rows(directory / "evaluation.jsonl", partial)
    key_fields = ("run_id", "example_id", "system", "run_config_hash")
    grades = {}
    for row in evaluation:
        key = tuple(row[k] for k in key_fields)
        if key in grades:
            raise ValueError("Duplicate evaluation row")
        grades[key] = row
    seen, rows, notes = set(), [], []
    identities = set()
    for raw in runtime:
        key = tuple(raw[k] for k in key_fields)
        if key in seen:
            raise ValueError("Duplicate runtime row; refusing to inflate the sample count")
        seen.add(key)
        if raw["run_id"] != manifest["run_id"] or raw["run_config_hash"] != manifest["run_config_hash"]:
            raise ValueError("Runtime row belongs to a different run")
        if raw["system"] != "S0" or raw["example_id"] not in problem_map:
            raise ValueError("Unexpected system or example")
        problem = problem_map[raw["example_id"]]
        if raw["question_hash"] != problem["question_hash"] or raw["source_revision"] != problem["source_revision"]:
            raise ValueError("Runtime question provenance differs from the selected data")
        if raw.get("selected_route") not in ("NO_RAG", None) or raw.get("retrieval_index_hash") is not None \
                or raw.get("retrieved_chunk_ids") or raw.get("retrieved_context_tokens", 0) != 0 \
                or raw.get("embedding_ms", 0) != 0 or raw.get("search_ms", 0) != 0:
            raise ValueError("Saved S0 row shows retrieval work")
        identities.add(raw["model_identity_hash"])
        if all(_finite(raw.get(k)) for k in ("llm_input_tokens", "llm_output_tokens", "llm_total_tokens")):
            if raw["llm_total_tokens"] != raw["llm_input_tokens"] + raw["llm_output_tokens"]:
                raise ValueError("Token accounting mismatch")
        grade = grades.get(key)
        row = dict(raw, question=problem["question"], difficulty=problem.get("difficulty"),
                   subject=problem.get("subject"), diagram_dependent=problem.get("metadata", {}).get("diagram_dependent", False),
                   gold_answer=problem["gold_answer"], correct=(grade or {}).get("correct"),
                   scoring_success=(grade or {}).get("scoring_success", False),
                   scoring_error=(grade or {}).get("scoring_error"),
                   scoring_mode=(grade or {}).get("scoring_mode"))
        if grade and grade["gold_answer"] != problem["gold_answer"]:
            raise ValueError("Saved gold answer differs from the selected dataset")
        if raw.get("error_type"):
            outcome = "Runtime error"
        elif raw.get("finish_reason") == "length":
            outcome = "Truncated"
        elif grade is None:
            outcome = "Awaiting grading"
        elif grade.get("scoring_success") and grade.get("correct") is True:
            outcome = "Correct"
        elif grade.get("scoring_success") and grade.get("correct") is False:
            outcome = "Incorrect"
        else:
            outcome = "Ungraded"
        row["outcome"] = outcome
        rows.append(row)
    if len(identities) > 1:
        raise ValueError("Run mixes solver/backend identities")
    if set(grades) - seen:
        raise ValueError("Evaluation rows have no matching saved generation")
    if manifest.get("status") == "completed" and len(rows) != len(problems):
        raise ValueError("Completed manifest has missing answers")
    if any(r["outcome"] == "Awaiting grading" for r in rows):
        notes.append("Some saved generations are still awaiting their scoring row.")
    if any(r.get("cache_hit") or r.get("measurement_mode") != "live" for r in rows):
        notes.append("Latency statistics exclude cache replay and synthetic-fixture rows.")
    if not any(p.get("subject") for p in problems):
        notes.append("This dataset export has no subject labels; topic comparisons are unavailable.")
    backends = []
    sessions = manifest.get("sessions") or []
    for session in sessions:
        if session.get("backend_file"):
            path = (directory / session["backend_file"]).resolve()
            if not path.is_relative_to(directory):
                raise ValueError("Backend manifest path escapes its run directory")
            if path.is_file():
                backends.append(read_json(path))
    if not backends and (directory / "backend.json").is_file():
        backends = [read_json(directory / "backend.json")]
    return {"directory": str(directory), "manifest": manifest, "rows": rows,
            "problems": problems, "notes": notes, "backends": backends,
            "summary": summarize_rows(rows, len(problems))}


def difficulty_summary(report):
    """Summarize each selected difficulty, retaining unattempted groups and missing costs."""
    def label(problem):
        value = problem.get("difficulty")
        return "Unknown" if value is None else f"{float(value):g}"

    expected = Counter(label(problem) for problem in report["problems"])
    groups = defaultdict(list)
    for row in report["rows"]:
        groups[label(row)].append(row)
    result = []
    for key in sorted(expected, key=lambda key: (key == "Unknown", float(key) if key != "Unknown" else 0)):
        summary = summarize_rows(groups[key], expected[key])
        result.append({"difficulty": key, "expected": expected[key],
                       "attempted": len(groups[key]), "remaining": summary["remaining_questions"],
                       "graded": summary["graded_questions"], "correct": summary["correct_questions"],
                       "incorrect": summary["incorrect_questions"], "ungraded": summary["ungraded_questions"],
                       "completion_fraction": summary["completion_fraction"],
                       "confirmed_correct_share_of_attempted": summary["confirmed_correct_share_of_attempted"],
                       "accuracy_among_graded": summary["accuracy_among_graded"],
                       "coverage": summary["grading_coverage"],
                       "truncated": summary["truncated_questions"],
                       "runtime_errors": summary["runtime_errors"],
                       "parse_failures": summary["parse_failures"],
                       "awaiting_grading": summary["outcomes"].get("Awaiting grading", 0),
                       "cache_replays": summary["cache_replays"],
                       "live_latency_rows": summary["live_latency_seconds"]["n"],
                       "mean_latency_s": summary["live_latency_seconds"]["mean"],
                       "median_latency_s": summary["live_latency_seconds"]["median"],
                       "p95_latency_s": summary["live_latency_seconds"]["p95"],
                       "mean_input_tokens": summary["input_tokens"]["mean"],
                       "mean_output_tokens": summary["output_tokens"]["mean"],
                       "mean_llm_tokens": summary["total_tokens"]["mean"],
                       "total_llm_tokens": summary["total_tokens"]["total"],
                       "usage_rows": summary["usage_rows"],
                       "missing_usage_rows": summary["missing_usage_rows"]})
    return result


def compare_development_runs(first, second):
    """Pair development records after checking identical questions and matching settings.

    Only the output-token budget may differ in this comparison.
    """
    before = {r["example_id"]: r for r in first["rows"]}
    after = {r["example_id"]: r for r in second["rows"]}
    if set(before) != set(after):
        raise ValueError("Development comparisons require identical question IDs")
    settings_a = dict(first["manifest"]["config"]["generation"])
    settings_b = dict(second["manifest"]["config"]["generation"])
    settings_a.pop("max_tokens")
    settings_b.pop("max_tokens")
    if settings_a != settings_b:
        raise ValueError("More than the output budget changed between development runs")
    result = []
    for example_id, a in before.items():
        b = after[example_id]
        for field in ("question_hash", "prompt_hash", "model_revision", "checkpoint_sha256", "seed"):
            if a[field] != b[field]:
                raise ValueError(f"Development runs differ in {field}")
        result.append({"example_id": example_id, "before_outcome": a["outcome"],
                       "after_outcome": b["outcome"],
                       "before_output_tokens": a["llm_output_tokens"],
                       "after_output_tokens": b["llm_output_tokens"],
                       "extra_output_tokens": b["llm_output_tokens"] - a["llm_output_tokens"]})
    return result


def metric_cards(report, expected_count):
    """Render HTML dashboard cards, showing pending placeholders when no run exists."""
    if report is None:
        cards = [("Questions saved", f"0 / {expected_count:,}", "Selected evaluation pending"),
                 ("Confirmed correct · attempted", "—", "No saved answers yet"),
                 ("Grading coverage", "—", "No saved answers yet"),
                 ("Accuracy · graded", "—", "No measured result yet"),
                 ("Median latency", "—", "Live runs only"),
                 ("Mean LLM tokens", "—", "Input + generated tokens"),
                 ("Truncated answers", "—", "Reported separately from correctness")]
    else:
        s = report["summary"]
        percent = lambda v: "—" if v is None else f"{100 * v:.1f}%"
        number = lambda v, suffix="": "—" if v is None else f"{v:,.1f}{suffix}"
        cards = [("Questions saved", f"{s['attempted_questions']:,} / {s['expected_questions']:,}", report["manifest"]["status"]),
                 ("Confirmed correct · attempted", percent(s["confirmed_correct_share_of_attempted"]),
                  "Correct ÷ all attempted; ungraded earn no confirmed success"),
                 ("Grading coverage", percent(s["grading_coverage"]), f"{s['graded_questions']} graded; {s['ungraded_questions']} ungraded"),
                 ("Accuracy · graded", percent(s["accuracy_among_graded"]), "Correct ÷ successfully graded"),
                 ("Median latency", number(s["live_latency_seconds"]["median"], " s"), "Initialization and warmup excluded"),
                 ("Mean LLM tokens", number(s["total_tokens"]["mean"]), f"{s['missing_usage_rows']} rows missing usage"),
                 ("Truncated answers", str(s["truncated_questions"]), "Finish reason = length")]
    body = "".join(
        '<div style="flex:1 1 210px;background:#fff;border:1px solid #dce4ec;border-radius:12px;padding:18px">'
        f'<div style="font-size:12px;color:#53657c">{html.escape(label)}</div>'
        f'<div style="font-size:29px;font-weight:700;color:#10243b;margin:8px 0">{html.escape(value)}</div>'
        f'<div style="font-size:11px;color:#64748b">{html.escape(note)}</div></div>'
        for label, value, note in cards)
    return '<div style="display:flex;flex-wrap:wrap;gap:12px;margin:18px 0">' + body + '</div>'


def plot_overview(report):
    """Plot outcome counts, live latency, output-token distribution, and token/latency scatter."""
    import matplotlib.pyplot as plt

    rows, s = report["rows"], report["summary"]
    if not rows:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    counts = Counter(r["outcome"] for r in rows)
    labels = [key for key in OUTCOME_COLORS if counts[key]]
    axes[0, 0].barh(labels, [counts[k] for k in labels], color=[OUTCOME_COLORS[k] for k in labels])
    axes[0, 0].set(title="Answer outcomes · all attempted questions", xlabel="Questions")
    for i, key in enumerate(labels):
        axes[0, 0].text(counts[key], i, f"  {counts[key]}", va="center")
    for outcome in ("Correct", "Incorrect", "Truncated", "Ungraded", "Runtime error"):
        values = sorted(r["total_end_to_end_ms"] / 1000 for r in rows
                        if r["outcome"] == outcome and r.get("measurement_mode") == "live"
                        and not r.get("cache_hit") and _finite(r.get("total_end_to_end_ms")))
        if values:
            axes[0, 1].step(values, [(i + 1) / len(values) for i in range(len(values))],
                            where="post", label=outcome, color=OUTCOME_COLORS[outcome])
    axes[0, 1].set(title="Live end-to-end latency", xlabel="Seconds per question", ylabel="Cumulative fraction")
    if axes[0, 1].lines:
        axes[0, 1].legend(fontsize=8)
    values = [r["llm_output_tokens"] for r in rows if _finite(r.get("llm_output_tokens"))]
    axes[1, 0].hist(values, bins=min(25, max(5, len(values))), color="#2877aa", alpha=.85)
    cap = report["manifest"]["config"]["generation"]["max_tokens"]
    if cap is None:  # uncapped run: the context window is the only ceiling
        cap = report["manifest"]["config"]["model"]["context_size"]
        cap_label = f"Context window: {cap:,}"
    else:
        cap_label = f"Output cap: {cap:,}"
    axes[1, 0].axvline(cap, color="#b84650", linestyle="--", label=cap_label)
    axes[1, 0].set(title="Generated token distribution", xlabel="Output tokens", ylabel="Questions")
    axes[1, 0].legend(fontsize=8)
    for outcome in labels:
        selected = [r for r in rows if r["outcome"] == outcome and r.get("measurement_mode") == "live"
                    and not r.get("cache_hit") and _finite(r.get("llm_output_tokens"))
                    and _finite(r.get("total_end_to_end_ms"))]
        if selected:
            axes[1, 1].scatter([r["llm_output_tokens"] for r in selected],
                               [r["total_end_to_end_ms"] / 1000 for r in selected],
                               s=25, alpha=.65, color=OUTCOME_COLORS[outcome], label=outcome)
    axes[1, 1].set(title="Output length and live latency", xlabel="Output tokens", ylabel="Seconds per question")
    if axes[1, 1].collections:
        axes[1, 1].legend(fontsize=8)
    fig.suptitle(f"Qwen No-RAG · {s['attempted_questions']:,} attempted questions", fontsize=16, fontweight="bold")
    return fig


def plot_difficulty(report):
    """Plot outcome coverage and median live latency by recorded difficulty."""
    import matplotlib.pyplot as plt

    groups = difficulty_summary(report)
    if not groups:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    x = list(range(len(groups)))
    bottom = [0] * len(groups)
    for name, key in (("Correct", "correct"), ("Incorrect", "incorrect"), ("Ungraded", "ungraded")):
        values = [r[key] for r in groups]
        axes[0].bar(x, values, bottom=bottom, color=OUTCOME_COLORS[name], label=name)
        bottom = [a + b for a, b in zip(bottom, values)]
    axes[0].set(title="Coverage and correctness by difficulty", xlabel="Gold difficulty · analysis only", ylabel="Questions")
    axes[0].set_xticks(x, [r["difficulty"] for r in groups])
    axes[0].legend(fontsize=8)
    axes[1].bar(x, [float("nan") if r["median_latency_s"] is None else r["median_latency_s"]
                   for r in groups], color="#2877aa")
    axes[1].set(title="Median live latency by difficulty", xlabel="Gold difficulty · analysis only", ylabel="Seconds")
    axes[1].set_xticks(x, [r["difficulty"] for r in groups])
    return fig


def narrative(report):
    """Explain observed counts, grading denominators, truncation, and partial-run limitations."""
    if report is None:
        return "The selected evaluation has no saved run yet. No accuracy, timing, or token results are available."
    s = report["summary"]
    text = (f"Saved **{s['attempted_questions']:,}/{s['expected_questions']:,}** questions. "
            f"The recorded grader marked **{s['correct_questions']} correct**, "
            f"**{s['incorrect_questions']} incorrect**, and left **{s['ungraded_questions']} ungraded. ")
    if s["grading_coverage"] is not None:
        text += f"Grading coverage is **{100 * s['grading_coverage']:.1f}%**. "
    if s["confirmed_correct_share_of_attempted"] is not None:
        text += (f"The confirmed-correct rate across **all attempted questions** is "
                 f"**{100 * s['confirmed_correct_share_of_attempted']:.1f}%** "
                 f"({s['correct_questions']}/{s['attempted_questions']}). "
                 "Ungraded attempts earn no confirmed success; this does not label them mathematically incorrect. ")
    if s["accuracy_among_graded"] is not None:
        text += (f"Accuracy among graded answers is **{100 * s['accuracy_among_graded']:.1f}%**; "
                 "that denominator excludes ungraded outputs. ")
    text += f"**{s['truncated_questions']}** generations ended at an output or context limit. "
    if s["remaining_questions"]:
        text += "**This is a partial result; completion is required before treating it as the full baseline.** "
    if s["ungraded_questions"]:
        text += "Review grading coverage alongside accuracy; the graded subset may be easier than the ungraded subset. "
    return text


def export_analysis(report, directory):
    """Write derived summary JSON and per-question CSV without changing source run records."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "summary.json", report["summary"])
    fields = ["example_id", "source", "split", "difficulty", "subject", "question", "outcome",
              "parsed_answer", "gold_answer", "correct", "scoring_success", "scoring_error", "scoring_mode",
              "parse_success", "finish_reason", "llm_input_tokens", "llm_output_tokens", "llm_total_tokens",
              "total_end_to_end_ms", "measurement_mode", "cache_hit", "error_type", "error_message",
              "model_revision", "checkpoint_sha256", "prompt_hash", "run_config_hash"]
    with (directory / "per_question.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["rows"])
    return directory
