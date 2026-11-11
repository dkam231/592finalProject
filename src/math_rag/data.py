"""Convert verified local datasets into consistent questions and documents.

Preparation audits MATH-500 overlap, creates seeded development/test splits,
and writes normalized JSONL plus reports of source schemas and exclusions.
"""
from pathlib import Path
import random
import re

from .config import PROJECT_ROOT
from .dedup import audit_overlap, normalize_question, question_hash, split_records
from .download import files_valid
from .io import digest, file_hash, read_json, read_jsonl, write_json, write_jsonl
from .schemas import ProblemRecord


def _first(row, names, default=None):
    """Return the first present, non-None value among supported source-field aliases."""
    return next((row[name] for name in names if row.get(name) is not None), default)


def _text(value):
    """Strip a string field and map nonstring values to empty text."""
    return value.strip() if isinstance(value, str) else ""


def normalize_problem(row, dataset_id, revision, split, index):
    """Map a source row to a question record; reject missing questions or gold answers."""
    question = _text(_first(row, ["question", "problem"]))
    answer = _first(row, ["answer", "gold_answer"])
    if not question or answer is None or not str(answer).strip():
        raise ValueError("missing question or gold answer")
    info = row.get("info") if isinstance(row.get("info"), dict) else {}
    original_id = _first(row, ["unique_id", "id", "problem_id"], info.get("problem_id"))
    original_id = str(original_id) if original_id is not None else f"{split}:{index}"
    return ProblemRecord(
        example_id=f"{dataset_id}:{original_id}", source=dataset_id,
        source_revision=revision, split=split, question=question,
        gold_answer=str(answer), question_hash=question_hash(question),
        subject=_first(row, ["subject", "type"]),
        difficulty=_first(row, ["difficulty", "level"]),
        metadata={"original_id": original_id,
                  "original_split": split,
                  "diagram_dependent": bool(re.search(r"\[asy\]|<img|!\[", question)),
                  "info": info},
    ).as_dict()


def normalize_document(row, dataset_id, revision, split, index):
    """Map a corpus row to a stable statement/proof record without inventing URLs."""
    statement = _text(_first(row, ["statement", "theorem", "problem", "question"]))
    proof = _text(_first(row, ["proof", "solution", "answer"]))
    if not statement:
        raise ValueError("missing theorem statement; inspect corpus schema")
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    url = _first(row, ["url", "source_url"], metadata.get("url"))
    if not isinstance(url, str) or not url.startswith(("https://", "http://")):
        url = None
    return {
        "document_id": digest([dataset_id, statement, proof]),
        "source": dataset_id, "source_revision": revision,
        "title": _text(row.get("title")) or None,
        "statement": statement, "proof": proof,
        "categories": row.get("categories") or [], "url": url,
        "original_split": split, "original_row": index,
    }


def load_raw(entry):
    """Verify saved checksums before loading local dataset files with datasets.load_dataset."""
    from datasets import load_dataset

    directory = Path(entry["local_dir"])
    if entry.get("status") != "downloaded" or not files_valid(directory, entry["files"]):
        raise RuntimeError(f"Raw dataset missing or failed checksum verification: {directory}")
    # Local data only; never invoke a remote dataset script.
    return load_dataset(str(directory), cache_dir=str(PROJECT_ROOT / ".cache/datasets"))


def prepare_data(config):
    """Write normalized data, leakage-filtered splits, and schema/exclusion reports.

    The pilot is a seeded subset of training. MATH-500 stays separate, and
    near-duplicate candidates remain quarantined rather than assumed equivalent.
    """
    downloads = read_json(PROJECT_ROOT / "data/manifests/downloads.json")
    normalized, reports = {}, {}
    for name in ("hendrycks", "math500", "proofwiki"):
        entry = downloads[name]
        datasets = load_raw(entry)
        rows, errors, counts, schemas = [], [], {}, {}
        converter = normalize_document if name == "proofwiki" else normalize_problem
        for split, dataset in datasets.items():
            counts[split] = len(dataset)
            schemas[split] = str(dataset.features)
            # Explicitly use the designated benchmark splits.
            if name == "hendrycks" and split != "train":
                raise RuntimeError("Unexpected Hendrycks split; inspect source configuration")
            if name == "math500" and split != "test":
                raise RuntimeError("Unexpected MATH-500 split; inspect source configuration")
            for index, row in enumerate(dataset):
                try:
                    rows.append(converter(row, entry["dataset_id"], entry["revision"], split, index))
                except ValueError as error:
                    errors.append({"split": split, "row": index, "error": str(error)})
        if not rows:
            raise RuntimeError(f"{name}: no valid rows; inspect recorded schemas")
        normalized[name] = rows
        reports[name] = {"dataset_id": entry["dataset_id"], "revision": entry["revision"],
                         "raw_counts": counts, "schemas": schemas,
                         "normalized_count": len(rows), "errors": errors}

    clean, overlap = audit_overlap(normalized["hendrycks"], normalized["math500"],
                                   config["data"]["near_duplicate_threshold"])
    splits = split_records(clean, config["seed"], config["data"]["train_fraction"],
                           config["data"]["validation_fraction"])
    pilot = list(splits["train"])
    random.Random(config["seed"]).shuffle(pilot)
    # Retain split=train to make development provenance explicit.
    splits["pilot"] = pilot[:config["data"]["pilot_size"]]
    splits["math500"] = normalized["math500"]
    if not splits["pilot"]:
        raise RuntimeError("No training pilot remains after leakage filtering")
    hashes = [set(r["question_hash"] for r in splits[s])
              for s in ("train", "validation", "internal_test", "math500")]
    if any(a & b for i, a in enumerate(hashes) for b in hashes[i + 1:]):
        raise RuntimeError("Question overlap remains across experiment splits")

    seen, documents = set(), []
    heldout_hashes = set(r["question_hash"] for r in normalized["math500"])
    corpus_exclusions = []
    for document in normalized["proofwiki"]:
        key = question_hash(document["statement"])
        if key in heldout_hashes:
            corpus_exclusions.append(document["document_id"])
        elif key not in seen:
            seen.add(key)
            documents.append(document)
    write_jsonl(PROJECT_ROOT / "data/processed/proofwiki.jsonl", documents)
    for name, rows in normalized.items():
        if name != "proofwiki":
            write_jsonl(PROJECT_ROOT / f"data/processed/{name}.jsonl", rows)
    for name, rows in splits.items():
        write_jsonl(PROJECT_ROOT / f"data/splits/{name}.jsonl", rows)
    write_json(PROJECT_ROOT / "reports/overlap.json", overlap)
    report = {
        "seed": config["seed"], "sources": reports,
        "split_policy": "seeded canonical-group shuffle, 70/15/15; no stratification",
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_hashes": {k: digest(v) for k, v in splits.items()},
        "proofwiki_count": len(documents),
        "proofwiki_exact_heldout_exclusions": corpus_exclusions,
        "proofwiki_sha256": file_hash(PROJECT_ROOT / "data/processed/proofwiki.jsonl"),
        "overlap_report": "reports/overlap.json",
    }
    write_json(PROJECT_ROOT / "data/manifests/prepared.json", report)
    return report


def load_problems(path, limit=None):
    """Read questions, fill fixture metadata, and reject duplicate IDs or invalid hashes."""
    rows = read_jsonl(path)
    for row in rows:
        if row.get("source") == "fixture":
            row.setdefault("source_revision", "fixture-v1")
            row.setdefault("split", "fixture")
            row.setdefault("question_hash", question_hash(row["question"]))
            row.setdefault("metadata", {"fixture_only": True})
    if len({r["example_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate example IDs in problem file")
    for row in rows:
        if question_hash(row["question"]) != row["question_hash"]:
            raise ValueError(f"Question hash mismatch: {row['example_id']}")
    return rows if limit is None else rows[:limit]
