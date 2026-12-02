"""Check answer extraction, math equivalence, and visible ungraded parser errors."""
import sys
from types import SimpleNamespace
import pytest

from math_rag.answers import (
    boxed_expressions, extract_final_answer, grade_answer, require_grader_ready,
)


@pytest.mark.parametrize("text", [
    "SOLUTION: a half\nFINAL_ANSWER: 1/2",
    r"Some work. \boxed{1/2}",
    "Reasoning\n#### 1/2",
])
def test_extraction_fallthrough(text):
    result = extract_final_answer(text)
    assert result["parse_success"]
    assert result["parsed_answer"] == "1/2"


def test_balanced_box_and_precedence():
    assert boxed_expressions(r"\boxed{\frac{1}{2}}") == [r"\frac{1}{2}"]
    assert extract_final_answer("FINAL_ANSWER: 2\nOld work: \\boxed{1}")["parsed_answer"] == "2"
    assert not extract_final_answer("unfinished work")["parse_success"]
    assert not extract_final_answer("<think>FINAL_ANSWER: 16")["parse_success"]
    assert extract_final_answer("<think>wrong</think>\nFINAL_ANSWER: 16")["parsed_answer"] == "16"


@pytest.mark.parametrize("prediction,gold", [("0.5", "1/2"), (r"\frac{2}{4}", "1/2"),
                                            ("x+x", "2x"), ("-2", "-2")])
def test_math_equivalence(prediction, gold):
    result = grade_answer(prediction, gold)
    assert result["scoring_success"], result
    assert result["correct"] is True, result


def test_wrong_and_ungraded():
    result = grade_answer("3", "4")
    assert result["scoring_success"], result
    assert result["correct"] is False, result
    assert grade_answer(None, "4")["correct"] is None


def test_missing_verifier_does_not_create_negative_label(monkeypatch):
    monkeypatch.setitem(sys.modules, "math_verify", None)
    result = grade_answer("3/6", "1/2")
    assert result["correct"] is None
    assert not result["scoring_success"]
    assert "math-verify[antlr4_13_2]" in result["scoring_error"]
    with pytest.raises(RuntimeError, match="preflight failed"):
        require_grader_ready()


def test_parser_exception_is_visible_and_ungraded(monkeypatch):
    def parse(*args, **kwargs):
        assert kwargs["raise_on_error"] is True
        raise ImportError("synthetic missing ANTLR runtime")

    monkeypatch.setitem(sys.modules, "math_verify", SimpleNamespace(
        parse=parse, verify=lambda *args, **kwargs: False))
    result = grade_answer("0.5", "1/2")
    assert result["correct"] is None
    assert not result["scoring_success"]
    assert "synthetic missing ANTLR runtime" in result["scoring_error"]


def test_verification_exception_is_not_a_wrong_answer(monkeypatch):
    def verify(*args, **kwargs):
        assert kwargs["raise_on_error"] is True
        raise TimeoutError("synthetic verification timeout")

    monkeypatch.setitem(sys.modules, "math_verify", SimpleNamespace(
        parse=lambda *args, **kwargs: [1], verify=verify))
    result = grade_answer("0.5", "1/2")
    assert result["correct"] is None
    assert not result["scoring_success"]
    assert "synthetic verification timeout" in result["scoring_error"]


def test_math_verify_timeout_is_ungraded_not_a_crash(monkeypatch):
    # TimeoutException derives from BaseException; it once escaped grade_answer and killed a run.
    from math_verify.errors import TimeoutException

    def verify(*args, **kwargs):
        raise TimeoutException("Timeout during comparison")

    monkeypatch.setitem(sys.modules, "math_verify", SimpleNamespace(
        parse=lambda *args, **kwargs: [1], verify=verify))
    result = grade_answer("0.5", "1/2")
    assert result["correct"] is None
    assert not result["scoring_success"]
    assert "Timeout during comparison" in result["scoring_error"]
