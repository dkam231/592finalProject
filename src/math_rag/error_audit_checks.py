"""Replay narrow, question-only exact checks against the saved math benchmark."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import count, takewhile
from math import prod
from pathlib import Path
import re

from .adaptive_vote import ROOT
from .answers import grade_answer
from .config import PROJECT_ROOT
from .data import load_problems
from .io import read_jsonl, write_json, write_jsonl
from .research_sweep import DATASETS


RULES = (
    "binary_to_octal",
    "repeating_decimal_fraction",
    "custom_integer_operation",
    "terminating_odd_reciprocals",
    "terminating_decimal",
)
REPEATING = r"(\d{0,12})\.(\d{0,12})\\overline\{(\d{1,12})\}"
REPEAT_LITERAL = rf"\${REPEATING}\$"
FACTOR = r"\d{1,9}(?:\^(?:\{\d{1,2}\}|\d))?"


def repeating_value(whole, finite, periodic):
    scale = 10 ** len(finite)
    return (Fraction(int((whole + finite) or "0"), scale)
            + Fraction(int(periodic), scale * (10 ** len(periodic) - 1)))


def terminating_value(numerator, denominator):
    """Compute a terminating decimal exactly using only bounded integer factors."""
    factors = []
    for part in re.split(r"\s*\\cdot\s*", denominator):
        base, _, exponent = part.partition("^")
        power = int(exponent.strip("{}")) if exponent else 1
        if int(base) == 0 or power > 16:
            return None
        factors.append(int(base) ** power)
    reduced = Fraction(int(numerator), prod(factors))
    remainder = reduced.denominator
    powers = []
    for factor in (2, 5):
        power = 0
        while remainder % factor == 0:
            remainder //= factor
            power += 1
        powers.append(power)
    if remainder != 1:
        return None
    precision = max(powers)
    scaled = reduced.numerator * (10 ** precision // reduced.denominator)
    if precision == 0:
        return str(scaled)
    digits = str(scaled).zfill(precision + 1)
    return digits[:-precision] + "." + digits[-precision:]


def exact_answer(question):
    """Solve only prompts matching a supported task and explicitly requested result."""
    text = re.sub(r"\\(?:left|right)\b", "", question)
    text = re.sub(r"\s+", " ", text)

    binary = re.fullmatch(
        r"The binary number \$([01]{1,128})_(?:2|\{2\})\$ is equal to what number in base (?:eight|8)\?",
        text, re.I,
    )
    if binary:
        return RULES[0], f"{int(binary[1], 2):o}_8"

    repeating = re.fullmatch(
        rf"If {REPEAT_LITERAL} is written as a fraction "
        r"\$\\(?:d?frac)\{a\}\{b\}\$ (?:with \$a\$ and \$b\$ being|where \$a\$ and \$b\$ are) positive integers "
        r"with a greatest common divisor of 1, what is \$a\+b\$\?",
        text, re.I,
    )
    if repeating:
        value = repeating_value(*repeating.groups())
        if value > 0:
            return RULES[1], str(value.numerator + value.denominator)

    fraction = re.fullmatch(
        rf"(?:Write|Express) {REPEAT_LITERAL} as a "
        r"(?:simplified fraction|common fraction(?: in lowest terms)?)\.",
        text, re.I,
    )
    if fraction:
        return RULES[1], str(repeating_value(*fraction.groups()))

    decimal = re.fullmatch(
        rf"(?:Convert|Express) \$\\(?:d?frac)\{{(\d{{1,12}})\}}\{{({FACTOR}(?:\s*\\cdot\s*{FACTOR}){{0,4}})\}}\$ "
        r"(?:as|to) a terminating decimal\.",
        text, re.I,
    )
    if decimal:
        result = terminating_value(*decimal.groups())
        if result is not None:
            return RULES[4], result

    operation = re.fullmatch(
        r"If \$a\s*\\star\s*b\s*=\s*([0-9ab+\- ]{1,100})\$, "
        r"what is the value of \$(-?\d{1,9})\s*\\star\s*(-?\d{1,9})\$\?",
        text,
    )
    if operation:
        expression, a, b = operation.groups()
        expression = expression.replace(" ", "")
        if re.fullmatch(r"[+-]?(?:\d+[ab]{0,4}|[ab]{1,4})(?:[+-](?:\d+[ab]{0,4}|[ab]{1,4}))*", expression):
            values = {"a": int(a), "b": int(b)}
            result = sum(
                (-1 if sign == "-" else 1) * int(coefficient or "1")
                * prod(values[symbol] for symbol in variables)
                for sign, coefficient, variables in re.findall(r"([+-]?)(\d*)([ab]*)", expression)
                if coefficient or variables
            )
            return RULES[2], str(result)

    reciprocal = re.fullmatch(
        r"If \$\\(?:d?frac)\{a\}\{b\}\$ is the probability that the reciprocal of a randomly "
        r"selected positive odd integer less than (\d{1,12}) gives a terminating decimal, "
        r"with \$a\$ and \$b\$ being relatively prime positive integers, what is \$a\+b\$\?",
        text, re.I,
    )
    if reciprocal and int(reciprocal[1]) > 1:
        limit = int(reciprocal[1])
        eligible = sum(1 for _ in takewhile(lambda n: n < limit, (5 ** k for k in count())))
        probability = Fraction(eligible, limit // 2)
        return RULES[3], str(probability.numerator + probability.denominator)
    return None


def replay(split):
    problems = load_problems(PROJECT_ROOT / DATASETS[split][0])
    votes = {row["example_id"]: row for row in read_jsonl(ROOT / split / "votes.jsonl")}
    if len(problems) != len(votes):
        raise ValueError(f"The saved live vote is incomplete for {split}")
    checks = []
    for problem in problems:
        match = exact_answer(problem["question"])
        if match is None:
            continue
        rule, answer = match
        vote = votes[problem["example_id"]]
        grade = grade_answer(answer, problem["gold_answer"])
        checks.append({
            "example_id": problem["example_id"], "rule": rule, "answer": answer,
            "gold": problem["gold_answer"], "live_answer": vote["voted_answer"],
            "baseline_correct": vote["correct"] is True, "check_correct": grade["correct"] is True,
            "scoring_mode": grade["scoring_mode"],
        })
    flips = Counter((row["baseline_correct"], row["check_correct"]) for row in checks)
    correct = sum(row["correct"] is True for row in votes.values())
    return checks, {
        "questions": len(problems), "coverage": len(checks),
        "coverage_by_rule": dict(Counter(row["rule"] for row in checks)),
        "baseline_correct": correct, "gains": flips[False, True], "losses": flips[True, False],
        "correct_with_checks": correct + flips[False, True] - flips[True, False],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = {}
    for split in ("internal-test", "math500"):
        checks, summary[split] = replay(split)
        write_jsonl(args.output / f"{split}.jsonl", checks)
    write_json(args.output / "summary.json", summary)
    print((args.output / "summary.json").read_text())


if __name__ == "__main__":
    main()
