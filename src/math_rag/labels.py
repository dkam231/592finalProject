"""Derive retrieval-benefit labels from matched S0 and S1 development answers.

A positive label means retrieval changed a wrong answer into a correct one.
Retain all four correctness transitions and report exclusions for uncertain
grading, incomplete generation, or missing branches.
"""
from collections import Counter

from .io import digest, read_jsonl, write_json, write_jsonl

TRANSITIONS = {(1, 1): "both_correct", (0, 1): "rag_fixes",
               (1, 0): "rag_harms", (0, 0): "both_wrong"}


def transition_label(base_correct, rag_correct):
    """Describe both-correct, retrieval-fix, retrieval-harm, or both-wrong outcomes."""
    base, rag = int(base_correct), int(rag_correct)
    if base not in (0, 1) or rag not in (0, 1):
        raise ValueError("Correctness must be binary")
    return {"base_correct": base, "rag_correct": rag, "delta": rag - base,
            "label_rag_helps": int(base == 0 and rag == 1),
            "transition": TRANSITIONS[(base, rag)]}


def create_labels(runtime_path, evaluation_path, problems, output):
    """Validate paired development outputs and save labels plus explicit exclusion reasons.

    Only train, validation, and fixture questions are accepted. A positive
    label requires S0 incorrect and S1 correct with both responses fully scored.
    """
    runtime = read_jsonl(runtime_path)
    evaluations = {(r["run_id"], r["example_id"], r["system"]): r
                   for r in read_jsonl(evaluation_path)}
    problem_map = {p["example_id"]: p for p in problems}
    grouped = {}
    for row in runtime:
        if row["system"] in ("S0", "S1"):
            key = row["example_id"]
            if row["system"] in grouped.setdefault(key, {}):
                raise ValueError("Multiple outputs per branch; select one paired run")
            grouped[key][row["system"]] = row
    labels, excluded = [], []
    for example_id, branches in grouped.items():
        problem = problem_map[example_id]
        if problem["split"] not in ("train", "validation", "fixture"):
            raise ValueError("Router labels may only be built from training/validation")
        if set(branches) != {"S0", "S1"}:
            excluded.append({"example_id": example_id, "reason": "missing_branch"})
            continue
        base, rag = branches["S0"], branches["S1"]
        if base["question_hash"] != rag["question_hash"] or \
                base["question_hash"] != problem["question_hash"] or \
                base["source_revision"] != rag["source_revision"]:
            raise ValueError("Paired branches differ from the supplied problem provenance")
        if base["model_identity_hash"] != rag["model_identity_hash"] or \
                base["generation_config_hash"] != rag["generation_config_hash"]:
            raise ValueError("Paired branches use different models/generation settings")
        scored = [evaluations[(r["run_id"], example_id, r["system"])] for r in (base, rag)]
        if any(not e["scoring_success"] or e["correct"] is None for e in scored):
            excluded.append({"example_id": example_id, "reason": "uncertain_scoring"})
            continue
        if any(r["error_type"] or r.get("finish_reason") != "stop" for r in (base, rag)):
            excluded.append({"example_id": example_id, "reason": "generation_error_or_truncation"})
            continue
        labels.append({"example_id": example_id, "question": problem["question"],
                       "question_hash": problem["question_hash"], "split": problem["split"],
                       "model_identity_hash": base["model_identity_hash"],
                       "rag_index_hash": rag["retrieval_index_hash"],
                       "generation_config_hash": base["generation_config_hash"],
                       **transition_label(scored[0]["correct"], scored[1]["correct"])})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "labels.jsonl", labels)
    summary = {"included": len(labels), "excluded": excluded,
               "transitions": dict(Counter(row["transition"] for row in labels)),
               "positive_prevalence": (sum(r["label_rag_helps"] for r in labels) / len(labels))
               if labels else None, "labels_hash": digest(labels)}
    write_json(output / "summary.json", summary)
    return summary
