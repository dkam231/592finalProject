"""Check source-field mapping, overlap quarantine, and deterministic split groups."""
from math_rag.data import normalize_problem
from math_rag.dedup import audit_overlap, question_hash, split_records


def problem(index, question):
    return {"example_id": str(index), "question": question,
            "question_hash": question_hash(question), "metadata": {}}


def test_schema_mapping():
    row = normalize_problem({"question": "Compute 1+1", "answer": "2",
                             "info": {"problem_id": "p1"}, "difficulty": 1},
                            "source", "revision", "train", 0)
    assert row["example_id"] == "source:p1"
    assert row["gold_answer"] == "2"
    assert row["difficulty"] == 1


def test_overlap_and_near_candidate_quarantine():
    exact = problem(0, "Find the value of $x$ in this equation.")
    near = problem(1, "Find the value of $x$ in this equation!")
    clean = problem(2, "How many ways can ten distinct objects be arranged?")
    output, audit = audit_overlap([exact, near, clean], [exact], threshold=95)
    assert [p["example_id"] for p in output] == ["2"]
    assert len(audit["exact_overlaps"]) == 1
    assert audit["near_candidates"][0]["status"] == "requires_manual_review"
    assert question_hash("$A$") != question_hash("$a$")


def test_grouped_deterministic_splits():
    rows = [problem(i, f"Compute {i}+1") for i in range(30)]
    rows.append(dict(rows[0], example_id="duplicate"))
    first = split_records(rows)
    assert first == split_records(list(reversed(rows)))
    sets = [{r["question_hash"] for r in first[name]}
            for name in ("train", "validation", "internal_test")]
    assert not any(a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    assert sum(map(len, first.values())) == 30
