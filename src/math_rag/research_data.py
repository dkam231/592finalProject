"""Prepare frozen validation samples, reviewed variants, and cached router features."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import re

from .data import load_problems, normalize_problem
from .dedup import question_hash
from .io import digest, file_hash, read_json, read_jsonl, write_json, write_jsonl
from .research_router import feature_values

HENDRYCKS = "PrimeIntellect/Hendrycks-Math"
SUM = "Ayushnangia/unanswerable-math-question"
GSM8K = "openai/gsm8k"
CORRUPTIONS = {"MISSING_VALUE", "MISSING_CONSTRAINT", "AMBIGUOUS_TARGET",
               "CONTRADICTION", "NO_UNIQUE_SOLUTION"}


def stratified_sample(rows, count, seed):
    if count < 1:
        raise ValueError("Sample size must be positive")
    if count >= len(rows):
        return list(rows)
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["example_id"]):
        groups[str(row.get("subject")), str(row.get("difficulty"))].append(row)
    rng = random.Random(seed)
    chosen, used = [], Counter()
    for group in groups.values():
        rng.shuffle(group)
    for step in range(1, count + 1):
        available = [key for key in groups if used[key] < len(groups[key])]
        key = max(available, key=lambda key: (step * len(groups[key]) / len(rows) - used[key], key))
        chosen.append(groups[key][used[key]])
        used[key] += 1
    return chosen


def development_records(path, split):
    rows = load_problems(path)
    if not rows or any(r["source"] != HENDRYCKS or r["split"] != split for r in rows):
        raise ValueError(f"Expected only Hendrycks {split} records")
    return rows


def sample_validation(path, count, output, seed):
    rows = stratified_sample(development_records(path, "validation"), count, seed)
    write_jsonl(output, rows)
    write_json(Path(output).with_suffix(".manifest.json"), {
        "count": len(rows), "seed": seed, "source_sha256": file_hash(path),
        "selected_sha256": file_hash(output),
    })
    return len(rows)


def variant_templates(records, split, count, output, seed):
    rows = stratified_sample(development_records(records, split), count, seed)
    templates = []
    for row in rows:
        templates.append({
            "original_example_id": row["example_id"], "original_question": row["question"],
            "modified_question": "", "missing_information": "", "corruption_type": None,
            "validation_status": "pending", "answerability_label": None,
            "validation_evidence": "",
            "proposals": variant_proposals(row["question"]),
        })
    write_jsonl(output, templates)
    return len(templates)


def variant_proposals(question):
    """Suggest review candidates without making any assertion about answerability."""
    proposals = []
    value = re.search(r"\b(?:of|is|equals)\s+(-?\d+(?:\.\d+)?)(?=[\s,.!?]|$)", question)
    if value:
        lo, hi = value.span(1)
        proposals.append({"corruption_type": "MISSING_VALUE", "missing_information": value[1],
                          "question": question[:lo] + "an unspecified value" + question[hi:]})
    parts = re.split(r"(?<=[.!?]) ", question)
    if len(parts) > 1 and re.match(r"^(?:find|determine|calculate|what|which)\b", parts[-1], re.I):
        proposals.append({"corruption_type": "AMBIGUOUS_TARGET", "missing_information": parts[-1],
                          "question": " ".join([*parts[:-1], "Determine the value."])})
    for i, part in enumerate(parts[:-1]):
        if re.match(r"^(?:assume|suppose|also|where|given that)\b", part, re.I):
            proposals.append({"corruption_type": "MISSING_CONSTRAINT", "missing_information": part,
                              "question": " ".join(parts[:i] + parts[i + 1:])})
            break
    assignment = re.search(r"\$([A-Za-z])\s*=\s*(-?\d+)\$", question)
    if assignment:
        variable, numeric = assignment.groups()
        proposals.append({"corruption_type": "CONTRADICTION",
                          "missing_information": f"Which condition applies to {variable}",
                          "question": question + " Additionally, assume $" + f"{variable} = {int(numeric) + 1}$."})
    return proposals


def reviewed_variants(records, reviews, split, output):
    """Import only variants with an explicit human review and validation argument."""
    lookup = {r["example_id"]: r for r in development_records(records, split)}
    rows, rejected, seen = [], [], {r["question_hash"] for r in lookup.values()}
    for entry in read_jsonl(reviews):
        key = entry["original_example_id"]
        if entry.get("validation_status") != "validated" or entry.get("answerability_label") != "unanswerable":
            rejected.append({"original_example_id": key, "reason": "pending_or_rejected_review"})
            continue
        original = lookup[key]
        modified = entry["modified_question"].strip()
        evidence = entry["validation_evidence"].strip()
        if (entry["original_question"] != original["question"] or not modified or not evidence
                or not entry["missing_information"].strip() or entry["corruption_type"] not in CORRUPTIONS):
            raise ValueError(f"Incomplete or incompatible variant review for {key}")
        qhash = question_hash(modified)
        if qhash in seen:
            raise ValueError(f"Variant duplicates another question: {key}")
        seen.add(qhash)
        if not any(r["example_id"] == key for r in rows):
            rows.append(dict(original, answerable=True, group_id=key))
        rows.append(dict(original, question=modified, question_hash=qhash,
                         example_id=f"{key}:variant:{qhash[:16]}", gold_answer=None,
                         answerable=False, group_id=key, variant=entry,
                         corruption_type=entry["corruption_type"]))
    if not rows:
        raise ValueError("No validated variants to import")
    write_jsonl(output, rows)
    write_json(Path(output).with_suffix(".manifest.json"),
               {"records_sha256": file_hash(records), "review_sha256": file_hash(reviews),
                "answerable": sum(r["answerable"] for r in rows),
                "unanswerable": sum(not r["answerable"] for r in rows), "rejected": rejected})
    return len(rows)


def _external_problems(rows, dataset, revision):
    for i, row in enumerate(rows):
        if dataset == GSM8K:
            _, marker, answer = row["answer"].rpartition("####")
            if not marker or not answer.strip():
                raise ValueError(f"GSM8K test row {i} lacks a final answer marker")
            yield normalize_problem(dict(row, answer=answer.strip().replace(",", "")), dataset, revision,
                                    "test", i)
            continue
        for key, answerable in (("answerable_question", True), ("unanswerable_question", False)):
            question = row[key]
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Missing SUM question at row {i} in {key}")
            yield {"example_id": f"{dataset}:{i}:{key}", "source": dataset,
                   "source_revision": revision, "split": "test", "question": question.strip(),
                   "question_hash": question_hash(question), "group_id": f"{dataset}:{i}",
                   "gold_answer": (row.get("answerable_answer") if answerable else None),
                   "answerable": answerable,
                   "corruption_type": row.get("corruption_type") if not answerable else None,
                   "missing_information": row.get("missing_information") if not answerable else None}


def prepare_external(input_path, dataset, revision, output):
    """Normalize a user supplied pinned local test file without fetching datasets."""
    if not revision or not revision.strip():
        raise ValueError("A pinned upstream dataset revision is required")
    if dataset not in {SUM, GSM8K}:
        raise ValueError("Unknown external dataset")
    path = Path(input_path)
    if path.suffix == ".parquet":
        import pandas as pd
        rows = pd.read_parquet(path).replace({float("nan"): None}).to_dict(orient="records")
    elif path.suffix == ".jsonl":
        rows = read_jsonl(path)
    else:
        raise ValueError("Use a local .jsonl or .parquet test file")
    result = list(_external_problems(rows, dataset, revision))
    if not result:
        raise ValueError("External test file is empty")
    write_jsonl(output, result)
    write_json(Path(output).with_suffix(".manifest.json"),
               {"dataset": dataset, "revision": revision, "raw_sha256": file_hash(path),
                "records_sha256": file_hash(output), "count": len(result)})
    return len(result)


def load_attempts(directory, system, partial=False):
    manifest = read_json(directory / "manifest.json")
    if manifest["status"] != "completed" and not partial:
        raise ValueError(f"Incomplete run: {directory}")
    runtime, results = (read_jsonl(directory / name) for name in ("runtime.jsonl", "evaluation.jsonl"))
    outcomes = {}
    for row in results:
        if row["system"] != system:
            continue
        key = row["example_id"]
        if key in outcomes or row["run_id"] != manifest["run_id"] or row["run_config_hash"] != manifest["run_config_hash"]:
            raise ValueError(f"Invalid evaluation provenance at {directory}: {key}")
        outcomes[key] = row
    paired = {}
    for row in runtime:
        if row["system"] != system:
            continue
        key = row["example_id"]
        if key in paired or row["run_id"] != manifest["run_id"] or row["run_config_hash"] != manifest["run_config_hash"]:
            raise ValueError(f"Invalid runtime provenance at {directory}: {key}")
        if key in outcomes:
            paired[key] = row, outcomes[key]
        elif not partial:
            raise ValueError(f"Missing evaluation result at {directory}: {key}")
    if not paired or set(paired) != set(outcomes):
        raise ValueError(f"Missing runtime or scoring records at {directory}")
    return manifest, paired


def comparable(base, rag):
    fields = ("example_id", "question_hash", "source", "source_revision",
              "model_identity_hash", "generation_config_hash")
    if any(base[name] != rag[name] for name in fields):
        raise ValueError(f"Incompatible paired attempts for {base['example_id']}")


def router_features(records, base_dir, rag_dir, stage, output):
    """Join matched completed S0/S1 records without regenerating or grading anything."""
    records_path = Path(records)
    problems = {r["example_id"]: r for r in load_problems(records_path)}
    base_manifest, base = load_attempts(Path(base_dir), "S0")
    rag_manifest, rag = load_attempts(Path(rag_dir), "S1")
    if base.keys() != rag.keys() or base.keys() != problems.keys():
        raise ValueError("Router runs must cover the same supplied development questions")
    rows, excluded = [], []
    for key, problem in problems.items():
        if problem["source"] != HENDRYCKS or problem["split"] not in {"train", "validation"}:
            raise ValueError("Router features are restricted to Hendrycks train/validation")
        b, bg = base[key]
        r, rg = rag[key]
        comparable(b, r)
        if any(b[k] != problem[k] for k in ("source", "source_revision", "split", "question_hash")):
            raise ValueError(f"Saved attempts differ from development record: {key}")
        if any(attempt.get("error_type") for attempt in (b, r)):
            excluded.append({"example_id": key, "reason": "runtime_error"})
            continue
        if not r.get("retrieval_identity"):
            raise ValueError("Router fitting requires research retrieval traces")
        row = {k: problem[k] for k in ("example_id", "question_hash", "source", "split")}
        row["group_id"] = problem.get("group_id", key)
        row["provenance"] = {"model_identity_hash": b["model_identity_hash"],
                             "generation_config_hash": b["generation_config_hash"],
                             "retrieval_identity": r["retrieval_identity"]}
        if stage == "a":
            if not problem.get("answerable", True):
                raise ValueError("Router A correctness labels require answerable questions")
            unknown = any(g["correct"] is None and attempt["parse_success"]
                          and attempt["finish_reason"] == "stop" for g, attempt in ((bg, b), (rg, r)))
            if unknown:
                excluded.append({"example_id": key, "reason": "unverified_math_grading"})
                continue
            bc, rc = bg["correct"] is True, rg["correct"] is True
            expansion = r.get("query_expansion")
            rag_tokens = r.get("llm_total_tokens")
            if expansion and rag_tokens is not None:
                rag_tokens += expansion["input_tokens"] + expansion["output_tokens"]
            row.update(base_correct=bc, rag_correct=rc, delta=int(rc) - int(bc),
                       label="KNOW" if bc else "SEARCH" if rc else "UNRESOLVED",
                       base_tokens=b.get("llm_total_tokens"), incremental_rag_tokens=rag_tokens,
                       features=feature_values(problem["question"], b))
        elif stage == "b":
            if type(problem.get("answerable")) is not bool or (
                    not problem["answerable"] and problem.get("variant", {}).get("validation_status") != "validated"):
                raise ValueError("Router B requires reviewed Hendrycks variants and their originals")
            row.update(answerable=problem["answerable"], features=feature_values(problem["question"], b, r))
        else:
            raise ValueError("Unknown router stage")
        rows.append(row)
    write_jsonl(output, rows)
    write_json(Path(output).with_suffix(".manifest.json"),
               {"stage": stage, "records_sha256": file_hash(records_path),
                "base_run_id": base_manifest["run_id"], "rag_run_id": rag_manifest["run_id"],
                "features_hash": digest(rows), "count": len(rows), "excluded": excluded})
    return len(rows)
