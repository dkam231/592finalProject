"""Export reproducible grading diagnostics without altering saved experiment rows.

Review all ungraded outputs and a deterministic sample of both positive and
negative decisions. Optional regrading checks reproducibility with today's
extractor/verifier; it is not an independent mathematical judge.
"""
from collections import Counter
import csv
from datetime import datetime, timezone
import random
from pathlib import Path

from .answers import extract_final_answer, grade_answer, require_grader_ready
from .experiment import environment
from .io import file_hash, write_json, write_jsonl
from .no_rag_analysis import load_no_rag_run


def audit_grading(run_dir, project_root, output, sample_size=25, seed=592, regrade=False):
    """Save metrics, every decision, and a review queue to a new output directory.

    Rescoring only considers completed, error-free responses, using the current
    answer extractor plus symbolic equivalence. Truncations remain ungraded.
    Neither revised labels nor human review fields affect the original run.
    """
    if sample_size < 0:
        raise ValueError("Sample size must be nonnegative")
    report = load_no_rag_run(run_dir, project_root)
    if report is None:
        raise FileNotFoundError(f"No run manifest: {run_dir}")
    output = Path(output).resolve()
    source = Path(run_dir).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("Audit output must be outside the original run directory")
    if output.exists():
        raise FileExistsError(f"Choose a new audit directory; existing files are preserved: {output}")
    if regrade:
        require_grader_ready()
    rows = []
    for saved in report["rows"]:
        extraction = extract_final_answer(saved.get("raw_answer") or "")
        row = {key: saved.get(key) for key in (
            "example_id", "question", "raw_answer", "parsed_answer", "gold_answer", "outcome",
            "correct", "scoring_success", "scoring_error", "scoring_mode", "parse_success",
            "parse_mode", "finish_reason", "error_type", "llm_output_tokens")}
        row.update(reextracted_answer=extraction["parsed_answer"],
                   extraction_changed=extraction["parsed_answer"] != saved.get("parsed_answer"),
                   regraded=False, regraded_correct=None, regraded_scoring_success=None,
                   regraded_scoring_error=None, decision_changed=False,
                   human_verdict="", reviewer_notes="")
        if regrade and not saved.get("error_type") and saved.get("finish_reason") == "stop":
            score = grade_answer(extraction["parsed_answer"], saved["gold_answer"])
            row.update(regraded=True, regraded_correct=score["correct"],
                       regraded_scoring_success=score["scoring_success"],
                       regraded_scoring_error=score["scoring_error"],
                       decision_changed=(score["correct"] != saved.get("correct") or
                                         score["scoring_success"] != saved.get("scoring_success")))
        rows.append(row)

    # Include false-positive checks: inspecting only failures cannot reveal
    # overly permissive equivalence or a misleading extracted final answer.
    rng = random.Random(seed)
    sampled = set()
    for outcome in ("Correct", "Incorrect"):
        group = sorted((r["example_id"] for r in rows if r["outcome"] == outcome))
        sampled.update(rng.sample(group, min(sample_size, len(group))))
    review = []
    for row in rows:
        reasons = []
        if row["outcome"] not in ("Correct", "Incorrect"):
            reasons.append("ungraded_or_failed")
        if row["extraction_changed"]:
            reasons.append("extraction_changed")
        if row["decision_changed"]:
            reasons.append("decision_changed")
        if row["example_id"] in sampled:
            reasons.append("sampled_" + row["outcome"].lower())
        if reasons:
            review.append(dict(row, review_reason=";".join(reasons)))

    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "decisions.jsonl", rows)
    fields = list(rows[0]) + ["review_reason"] if rows else ["example_id", "review_reason"]
    with (output / "review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(review)
    summary = dict(report["summary"], review_questions=len(review),
                   extraction_changes=sum(r["extraction_changed"] for r in rows),
                   regraded_questions=sum(r["regraded"] for r in rows),
                   decision_changes=sum(r["decision_changed"] for r in rows),
                   scoring_errors=dict(Counter(r["scoring_error"] for r in rows if r["scoring_error"])))
    write_json(output / "summary.json", summary)
    write_json(output / "provenance.json", {
        "run_directory": str(source), "run_id": report["manifest"]["run_id"],
        "run_config_hash": report["manifest"]["run_config_hash"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "sample_size_per_graded_outcome": sample_size, "regrade": regrade,
        "environment": environment(),
        "grader_source_sha256": file_hash(Path(__file__).with_name("answers.py")),
        "input_sha256": {name: file_hash(source / name) for name in
                         ("manifest.json", "runtime.jsonl", "evaluation.jsonl") if (source / name).exists()},
        "limitations": "Same-verifier regrading checks reproducibility, not independent correctness. "
                        "The stratified review sample is for inspection, not a benchmark estimate. "
                        "Review snapshots of active partial runs may omit an in-progress final append.",
    })
    return summary
