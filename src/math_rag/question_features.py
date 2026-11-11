"""Extract fixed numeric features from question text for the adaptive router.

Features count text length, numbers, symbols, LaTeX commands, and domain words.
They never use a gold answer, dataset difficulty, or generated solution.
"""
import re

FEATURE_VERSION = "question-v1"
DOMAINS = {
    "geometry": ("triangle", "circle", "angle", "radius", "area", "polygon"),
    "algebra": ("equation", "polynomial", "function", "solve", "quadratic"),
    "number_theory": ("prime", "divisor", "integer", "remainder", "modulo"),
    "combinatorics": ("ways", "choose", "permutation", "combination", "arrange"),
}


def extract_features(question):
    """Count fixed length, numeric, notation, and domain-word features from question text."""
    if not isinstance(question, str):
        raise TypeError("Feature extraction accepts question text only")
    words = re.findall(r"\b\w+\b", question.lower())
    values = {
        "character_count": len(question), "word_count": len(words),
        "digit_count": sum(c.isdigit() for c in question),
        "numeric_literals": len(re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?", question)),
        "plus_count": question.count("+"), "minus_count": question.count("-"),
        "multiply_count": question.count("*") + question.count(r"\times"),
        "divide_count": question.count("/") + question.count(r"\frac"),
        "equals_count": question.count("="), "power_count": question.count("^"),
        "parentheses_count": sum(question.count(c) for c in "()"),
        "braces_count": sum(question.count(c) for c in "{}"),
        "dollar_markers": question.count("$"),
        "display_math_count": question.count("$$") // 2 + question.count(r"\["),
        "latex_commands": len(re.findall(r"\\[A-Za-z]+", question)),
    }
    for name, markers in DOMAINS.items():
        values[name + "_markers"] = sum(words.count(marker) for marker in markers)
    return values


FEATURE_NAMES = tuple(sorted(extract_features("")))


def feature_vector(question):
    """Return question features in the stable FEATURE_NAMES ordering expected by the router."""
    values = extract_features(question)
    return [values[name] for name in FEATURE_NAMES]
