"""Extract final expressions and grade them against separately supplied golds.

Try explicit answer markers, balanced LaTeX boxes, and numeric markers.
Normalized exact matches bypass symbolic verification; unsupported expressions
and parser failures remain ungraded instead of receiving wrong-answer labels.
"""
import re


def _load_verifier():
    """Import Math-Verify lazily and explain missing or broken parser dependencies."""
    try:
        from math_verify import parse, verify
    except Exception as error:
        raise RuntimeError(
            "Math-Verify could not be imported in the active Python environment. "
            "In your active Python environment, install its parser runtime using: "
            'python -m pip install "math-verify[antlr4_13_2]". '
            f"Original error: {type(error).__name__}: {error}"
        ) from error
    return parse, verify


def _timeout_error():
    # Math-Verify's TimeoutException derives from BaseException, so ``except Exception`` misses it.
    try:
        from math_verify.errors import TimeoutException
    except Exception:
        return Exception
    return TimeoutException


def require_grader_ready():
    """Reject an unusable grader before loading an expensive solver/index."""
    for prediction, gold, expected in (("0.5", "1/2", True), ("3", "4", False)):
        result = grade_answer(prediction, gold)
        if not result["scoring_success"] or result["correct"] is not expected:
            raise RuntimeError(
                f"Math grader preflight failed for {prediction!r} vs {gold!r}: {result}. "
                "Run math-rag check-grader for diagnostics."
            )


def boxed_expressions(text):
    """Read complete LaTeX boxed expressions while balancing nested braces."""
    output = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth, start = 1, match.end()
        for index in range(start, len(text)):
            if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                depth += 1
            elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    output.append(text[start:index])
                    break
    return output


def normalize_answer(text):
    """Remove outer math wrappers and normalize whitespace before comparing answers."""
    text = str(text).strip()
    boxed = boxed_expressions(text)
    if boxed and text.startswith("\\boxed"):
        text = boxed[-1].strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if text.startswith(left) and text.endswith(right) and len(text) >= len(left + right):
            text = text[len(left):-len(right)].strip()
    return re.sub(r"\s+", " ", text)


def extract_final_answer(text):
    """Extract the last supported answer marker after completed reasoning.

    Try FINAL_ANSWER, then boxed expressions, then #### markers. An unfinished
    think block or absent answer returns parse_success=False, not a guessed value.
    """
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return {"parsed_answer": None, "parse_success": False, "parse_mode": "unfinished_reasoning"}
    matches = re.findall(r"(?im)^\s*FINAL_ANSWER:\s*([^\n]+)", text)
    mode = "explicit"
    if not matches:
        matches, mode = boxed_expressions(text), "boxed"
    if not matches:
        matches, mode = re.findall(r"####\s*([^\n]+)", text), "numeric_marker"
    answer = normalize_answer(matches[-1]) if matches else None
    return {"parsed_answer": answer, "parse_success": bool(answer),
            "parse_mode": mode if answer else "failure"}


def grade_answer(prediction, gold):
    """Return correctness and scoring provenance, keeping uncertain cases ungraded.

    Try normalized exact equality first, then timeout-bounded Math-Verify
    parsing/equivalence. Parsing errors preserve correct=None and their details.
    """
    base = {"correct": None, "scoring_success": False, "scoring_mode": "ungraded",
            "scoring_error": None}
    if prediction is None:
        return dict(base, scoring_error="prediction_parse_failure")
    prediction, gold = normalize_answer(prediction), normalize_answer(gold)
    if not prediction or not gold:
        return dict(base, scoring_error="empty_answer")
    if prediction == gold:
        return dict(base, correct=True, scoring_success=True, scoring_mode="normalized_exact")
    try:
        parse, verify = _load_verifier()

        # The gold is authoritative. No string fallback: unparsable expressions
        # remain ungraded rather than becoming false negative training labels.
        gold_parsed = parse("$" + gold + "$", fallback_mode="no_fallback",
                            parsing_timeout=3, raise_on_error=True)
        pred_parsed = parse("$" + prediction + "$", fallback_mode="no_fallback",
                            parsing_timeout=3, raise_on_error=True)
        if not gold_parsed or not pred_parsed:
            return dict(base, scoring_error="unsupported_or_unparsable_answer")
        correct = bool(verify(gold_parsed, pred_parsed, timeout_seconds=3,
                              raise_on_error=True))
        return dict(base, correct=correct, scoring_success=True, scoring_mode="math_verify")
    except (Exception, _timeout_error()) as error:
        return dict(base, scoring_error=f"{type(error).__name__}: {error}")


def check_grader():
    """Print dependency versions and diagnostic comparisons, returning a success exit code."""
    import importlib.metadata
    import json
    import os
    import sys

    versions = {}
    for package in ("math-verify", "latex2sympy2_extended", "antlr4-python3-runtime", "sympy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed in this interpreter"
    cases = []
    for prediction, gold, expected in (
        ("0.5", "1/2", True), (r"\frac{2}{4}", "1/2", True),
        ("x+x", "2x", True), ("3", "4", False),
    ):
        result = grade_answer(prediction, gold)
        cases.append({"prediction": prediction, "gold": gold, "expected": expected,
                      "passed": result["scoring_success"] and result["correct"] is expected,
                      "result": result})
    report = {"python_executable": sys.executable, "python_version": sys.version,
              "conda_prefix": os.environ.get("CONDA_PREFIX"),
              "versions": versions, "cases": cases}
    print(json.dumps(report, indent=2))
    return 0 if all(case["passed"] for case in cases) else 1

