"""Audit question overlap and create deterministic, disjoint question groups.

Normalization preserves mathematical variable case. Exact held-out matches
are removed; similar candidates are quarantined for manual review.
"""
from collections import defaultdict
import random
import re
import unicodedata

from .io import digest


def normalize_question(text):
    """Normalize Unicode, spacing, and LaTeX layout while preserving variable case."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\\(?:left|right)\b", "", text)
    text = re.sub(r"\\[,;!]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def question_hash(text):
    """Hash normalized question text for overlap and split-group checks."""
    return digest(normalize_question(text))


def audit_overlap(pool, heldout, threshold=96):
    """Remove exact held-out matches and quarantine fuzzy matches above the threshold."""
    from rapidfuzz import fuzz, process

    heldout_by_hash = defaultdict(list)
    for row in heldout:
        heldout_by_hash[row["question_hash"]].append(row["example_id"])
    normalized = [normalize_question(row["question"]) for row in heldout]
    exact, candidates, clean = [], [], []
    for row in pool:
        if row["question_hash"] in heldout_by_hash:
            exact.append({"example_id": row["example_id"],
                          "heldout_ids": heldout_by_hash[row["question_hash"]]})
            continue
        matches = process.extract(normalize_question(row["question"]), normalized,
                                  scorer=fuzz.ratio, score_cutoff=threshold, limit=5)
        if matches:
            candidates.append({
                "example_id": row["example_id"], "question": row["question"],
                "status": "requires_manual_review", "quarantined": True,
                "matches": [{"example_id": heldout[i]["example_id"],
                             "question": heldout[i]["question"], "similarity": score}
                            for _, score, i in matches],
            })
        else:
            clean.append(row)
    return clean, {"normalization_version": "nfkc-case-preserving-v1",
                   "near_match_scorer": "rapidfuzz.fuzz.ratio",
                   "threshold": threshold, "exact_overlaps": exact,
                   "near_candidates": candidates,
                   "near_candidate_policy": "quarantine pending manual review; not confirmed duplicates"}


def split_records(rows, seed=592, train_fraction=.7, validation_fraction=.15):
    """Seededly assign canonical question groups to train/validation/internal_test.

    Keep one representative per group and record every original source ID.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_hash"]].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    first = int(len(keys) * train_fraction)
    second = first + int(len(keys) * validation_fraction)
    assignments = {"train": keys[:first], "validation": keys[first:second],
                   "internal_test": keys[second:]}
    output = {}
    for name, selected in assignments.items():
        output[name] = []
        for key in selected:
            # Retain a single canonical variant; report all source IDs.
            group = sorted(groups[key], key=lambda r: r["example_id"])
            row = dict(group[0], split=name)
            row["metadata"] = dict(row.get("metadata", {}),
                                   canonical_group_ids=[r["example_id"] for r in group])
            output[name].append(row)
    return output
