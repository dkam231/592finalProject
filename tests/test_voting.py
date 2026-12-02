"""Check answer clustering, tie-breaking, scoring and summaries of the majority vote."""
import pytest

from math_rag.voting import majority_vote, mcnemar_exact, same_answer, summarize_votes, vote_questions


def attempt(answer, correct, tokens=100, error=None):
    runtime = {"parsed_answer": answer, "llm_total_tokens": tokens, "error_type": error}
    return runtime, {"correct": correct}


@pytest.mark.parametrize("left,right", [("1/2", r"\frac{1}{2}"), ("0.5", "1/2"), (r"\boxed{7}", "7"),
                                        ("x+x", "2x")])
def test_equivalent_answers_share_a_cluster(left, right):
    assert same_answer(left, right)
    winner, clusters = majority_vote([("R0", left), ("R1", right), ("R2", "3")])
    assert len(clusters) == 2
    assert winner["methods"] == ["R0", "R1"]


def test_different_and_unparsable_answers_stay_apart():
    assert not same_answer("3", "4")
    assert not same_answer(r"\frac{", "1/2")


def test_verifier_timeout_means_different_answers(monkeypatch):
    from math_verify.errors import TimeoutException
    import math_rag.voting as voting

    def slow(*args, **kwargs):
        raise TimeoutException("Timeout during comparison")

    monkeypatch.setattr(voting, "_load_verifier", lambda: (lambda text, **kw: [text], slow))
    assert not voting.same_answer("slow-left", "slow-right")


def test_majority_overrides_first_method():
    winner, _ = majority_vote([("R0", "5"), ("R1", "6"), ("R2", "6")])
    assert winner == {"answer": "6", "methods": ["R1", "R2"]}


def test_tie_goes_to_cluster_with_earliest_method():
    winner, _ = majority_vote([("R0", "5"), ("R1", "6"), ("R2", "6"), ("R3", "5")])
    assert winner["methods"] == ["R0", "R3"]
    winner, _ = majority_vote([("R0", None), ("R1", "6"), ("R2", "5")])
    assert winner["methods"] == ["R1"]


def test_missing_answers_cast_no_vote():
    winner, clusters = majority_vote([("R0", None), ("R1", ""), ("R2", "  ")])
    assert winner is None and clusters == []


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(8, 1) == pytest.approx(0.0390625)
    assert mcnemar_exact(1, 8) == mcnemar_exact(8, 1)


def test_vote_uses_saved_grade_of_chosen_method_and_skips_errors():
    attempts = {
        "R0": {"q1": attempt("5", False), "q2": attempt("1/2", True), "q3": attempt(None, None)},
        "R1": {"q1": attempt("6", True), "q2": attempt("4", False), "q3": attempt("9", True, error="Timeout")},
        "R2": {"q1": attempt("6", True), "q2": attempt("0.5", True), "q3": attempt(None, None)},
    }
    rows = {r["example_id"]: r for r in vote_questions(attempts, ["R0", "R1", "R2"])}
    assert rows["q1"]["chosen_method"] == "R1" and rows["q1"]["correct"] is True
    assert rows["q2"]["chosen_method"] == "R0" and rows["q2"]["winner_votes"] == 2
    # R1's answer on q3 came with a runtime error, so it casts no vote and R0's failed attempt stands.
    assert rows["q3"]["winner_votes"] == 0 and rows["q3"]["chosen_method"] == "R0"
    assert rows["q3"]["correct"] is False
    assert rows["q1"]["tokens"] == 300 and rows["q1"]["baseline_tokens"] == 100


def test_baseline_is_compared_but_never_votes():
    attempts = {
        "R0": {"q1": attempt("5", False, tokens=10), "q2": attempt("2", True, tokens=10)},
        "R1": {"q1": attempt("5", False), "q2": attempt("3", False)},
        "R2": {"q1": attempt("6", True), "q2": attempt("4", False)},
        "R3": {"q1": attempt("6", True), "q2": attempt("4", False)},
    }
    voters = ["R1", "R2", "R3"]
    rows = {r["example_id"]: r for r in vote_questions(attempts, voters, baseline="R0")}
    # With R0 voting, q1 would tie 5/5 vs 6/6 and R0 would win it. Without R0, 6 wins 2-1.
    assert rows["q1"]["chosen_method"] == "R2" and rows["q1"]["correct"] is True
    assert rows["q1"]["baseline_correct"] is False and "R0" not in rows["q1"]["method_correct"]
    assert rows["q1"]["tokens"] == 300 and rows["q1"]["baseline_tokens"] == 10
    summary = summarize_votes(list(rows.values()), voters)
    assert summary["baseline"] == "R0" and summary["baseline_accuracy"] == 0.5
    assert summary["vote_vs_baseline"]["gains"] == 1 and summary["vote_vs_baseline"]["losses"] == 1
    assert summary["best_single_method"] in voters


def test_vote_requires_same_questions():
    with pytest.raises(ValueError):
        vote_questions({"R0": {"q1": attempt("1", True)}, "R1": {"q2": attempt("1", True)}}, ["R0", "R1"])


def test_summary_counts_and_agreement():
    attempts = {
        "R0": {"a": attempt("1", True), "b": attempt("2", False), "c": attempt("3", True), "d": attempt("4", True)},
        "R1": {"a": attempt("1", True), "b": attempt("7", True), "c": attempt("8", False), "d": attempt("4", True)},
        "R2": {"a": attempt("1", True), "b": attempt("7", True), "c": attempt("8", False), "d": attempt("5", False)},
    }
    methods = ["R0", "R1", "R2"]
    summary = summarize_votes(vote_questions(attempts, methods), methods)
    assert summary["vote_accuracy"] == 0.75                      # a, b, d right; c lost to the 8/8 majority
    assert summary["method_accuracy"] == {"R0": 0.75, "R1": 0.75, "R2": 0.5}
    assert summary["best_single_method"] == "R0"                 # ties go to the earlier method
    assert summary["vote_vs_baseline"]["method"] == "R0"
    assert summary["vote_vs_baseline"]["gains"] == 1 and summary["vote_vs_baseline"]["losses"] == 1
    assert summary["oracle_any_correct"] == 1.0
    levels = {row["winner_votes"]: row for row in summary["agreement"]}
    assert levels[3]["questions"] == 1 and levels[3]["accuracy"] == 1.0
    assert levels[2]["questions"] == 3 and levels[2]["coverage_if_answer_at_least"] == 1.0
