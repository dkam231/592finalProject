"""Compare worked-example retrieval and diagram transcription in paired prompts."""

import argparse
import json
from collections import Counter
from pathlib import Path
import random
import re
from statistics import mean

from rapidfuzz.fuzz import ratio

from .adaptive_vote import ROOT
from .answers import extract_final_answer, grade_answer, require_grader_ready
from .config import PROJECT_ROOT
from .data import load_problems
from .dedup import normalize_question
from .io import append_jsonl, read_jsonl, write_json, write_jsonl
from .prompts import build_relevant_prompt, format_research_evidence
from .research_data import load_attempts
from .research_report import _score
from .research_sweep import DATASETS, manifest, run_directory
from .retrieval_methods import BM25, MATH, math_tokens
from .retrieval_topics import question_topics
from .solver import LlamaCppMathSolver

OUTPUT = PROJECT_ROOT / "artifacts/analysis/final/error-audit-pilot"
PREFIX = "HuggingFaceH4/MATH-500:test/"
REFERENCE_BUDGET = 512
GENERATION_BUDGET = 3072
RETRIEVAL_CASES = (
    "counting_and_probability/666.json", "counting_and_probability/430.json",
    "intermediate_algebra/960.json", "prealgebra/1128.json",
)
TRANSCRIPTIONS = {
    "geometry/434.json": (
        "The upper horizontal line passes through A. B and C lie on the lower horizontal line, "
        "in that order from left to right. Rays AB and AC both go down and right from A. "
        "The 124-degree label lies between the leftward horizontal ray at A and AB. "
        "The x-degree label lies between AC and the rightward horizontal ray at A."
    ),
    "prealgebra/1646.json": (
        "The interior angles at B and C are 110 degrees and 100 degrees respectively. "
        "From ray AD toward ray AB at A, the trisectors appear in the order AE, AF. "
        "From ray DA toward ray DC at D, the trisectors appear in the order DE, DF."
    ),
    "prealgebra/874.json": (
        "P and T are on the upper line. Q and R are on the lower line, which extends past R "
        "to the right. The interior angle at P is x degrees and at T is 2x degrees. "
        "The 128-degree angle lies between RT and the rightward extension of QR past R."
    ),
    "geometry/826.json": (
        "A, B, C, D lie in that order on one line, and C, D, E, G go around the square in "
        "that order. B, E, F, H go around the rectangle in that order. Its side FH lies "
        "on the line through A and G."
    ),
    "prealgebra/1044.json": (
        "Number of stamps by decade. Columns are 1950s, 1960s, 1970s, 1980s. "
        "Brazil: 4, 7, 12, 8. France: 8, 4, 12, 15. "
        "Peru: 6, 4, 6, 10. Spain: 3, 9, 13, 9."
    ),
    "geometry/465.json": (
        "The two rays DA and DC divide each circle into a minor and a major sector. "
        "The shaded area outside the unit circle is the minor annular sector. "
        "The shaded area inside the unit circle is the major sector."
    ),
}
STRUCTURES = {
    "choose_groups": r"\b(?:choose|select|form|pick|committee|team|battalion)\w*\b",
    "count_options": r"\b(?:how many|number of|different|possible|arrangements?|ways)\b",
    "transfer": r"\b(?:bag|balls?|puts?|moves?|transfer|return)\w*\b",
    "independent_options": r"\b(?:each|options?|sets?|choices?|types?|pairs?|kinds?)\b",
    "sum_series": r"\\sum|\b(?:series|geometric sum|infinite sum)\b",
    "constraints": r"\\(?:le|ge|ne|neq|in)\b|\b(?:at least|at most|for which|positive integers)\b",
}


def structure_features(question):
    features = Counter(question_topics(question))
    for name, pattern in STRUCTURES.items():
        if re.search(pattern, question, re.I):
            features[name] += 1
    for span in MATH.finditer(question):
        symbols = "".join("#" if token[0].isdigit() else "v" if token.isalpha() else token
                          for token in math_tokens(span[0]) if token not in {"$", "{", "}"})
        features.update(symbols[i:i + 3] for i in range(len(symbols) - 2))
    return set(features)


def candidates():
    records = load_problems(PROJECT_ROOT / DATASETS["validation"][0])
    _, attempts = load_attempts(run_directory("validation", "R0"), "S0")
    documents = []
    for row in records:
        runtime, evaluation = attempts[row["example_id"]]
        if not _score((runtime, evaluation)) or row["metadata"]["diagram_dependent"]:
            continue
        solution = runtime["raw_answer"].split("</think>")[-1].strip()
        if len(solution) > 1850:
            continue
        documents.append({
            "chunk_id": row["example_id"], "title": "Worked example", "type": "proof",
            "text": row["question"], "statement": row["question"] + "\nWorked solution:\n" + solution,
            "normal": normalize_question(row["question"]),
            "structure": structure_features(row["question"]),
        })
    return BM25(documents)


def ranked_examples(index, question):
    eligible = [row for row in index.search(question, len(index.documents))
                if ratio(normalize_question(question), row["normal"]) < 92]
    if not eligible:
        raise ValueError("No eligible worked example for question")
    query = structure_features(question)
    top_score = eligible[0]["score"]
    structural = sorted(eligible, key=lambda row: (
        -(len(query & row["structure"]) / max(len(query | row["structure"]), 1)
          + 0.2 * row["score"] / top_score), row["chunk_id"],
    ))
    return {"lexical": eligible, "structure": structural}


def prepare(output):
    problems = load_problems(PROJECT_ROOT / DATASETS["math500"][0])
    by_id = {row["example_id"]: row for row in problems}
    votes = {row["example_id"]: row for row in read_jsonl(ROOT / "math500/votes.jsonl")}
    _, r5 = load_attempts(run_directory("math500", "R5"), "S1")
    proofwiki = {row["chunk_id"]: row for row in read_jsonl(
        PROJECT_ROOT / "indexes/proofwiki-theorems-cpu/chunks.jsonl")}
    index = candidates()
    rng = random.Random(592)
    retrieval = [by_id[PREFIX + case] for case in RETRIEVAL_CASES]
    controls = []
    for case in retrieval:
        eligible = [
            row for row in problems
            if row["example_id"] not in controls and not row["metadata"]["diagram_dependent"]
            and row["metadata"]["original_id"].split("/")[1] == case["metadata"]["original_id"].split("/")[1]
            and row["difficulty"] == case["difficulty"] and votes[row["example_id"]]["correct"] is True
        ]
        controls.append(rng.choice(eligible)["example_id"])
    plan = []
    for group, ids in (
        ("retrieval_misses", [r["example_id"] for r in retrieval]),
        ("retrieval_controls", controls),
        ("diagram_misses", [PREFIX + case for case in TRANSCRIPTIONS]),
    ):
        for key in ids:
            question = by_id[key]["question"]
            runtime, evaluation = r5[key]
            references = [proofwiki[chunk] for chunk in runtime["retrieved_chunk_ids"]]
            plan.append({
                "example_id": key, "group": group, "question": question,
                "gold": by_id[key]["gold_answer"], "saved_r5_answer": runtime["parsed_answer"],
                "saved_r5_correct": _score((runtime, evaluation)),
                "live_vote_correct": votes[key]["correct"] is True,
                "proofwiki": references,
                "transcription": TRANSCRIPTIONS.get(by_id[key]["metadata"]["original_id"].removeprefix("test/")),
                "examples": {
                    name: [{k: row[k] for k in ("chunk_id", "title", "type", "statement")} for row in ranking[:8]]
                    for name, ranking in ranked_examples(index, question).items()
                } if group != "diagram_misses" else {},
            })
    write_jsonl(output / "plan.jsonl", plan)
    print(f"Prepared {len(plan)} questions and {len(index.documents)} eligible worked examples.", flush=True)


def prompts(solver, case):
    question = case["question"]
    baseline = case["proofwiki"]
    if case["transcription"]:
        transcribed = re.sub(r"\[asy\].*?\[/asy\]", "", question, flags=re.S).strip()
        if transcribed == question:
            raise ValueError(f"Missing diagram source in {case['example_id']}")
        yield "raw_diagram", question, baseline
        yield "transcription", transcribed + "\n\nDiagram or table: " + case["transcription"], baseline
        return
    references = []
    for passage in baseline:
        trial = references + [passage]
        if solver.count_tokens(format_research_evidence(trial)) <= REFERENCE_BUDGET:
            references = trial
    yield "proofwiki", question, references
    for method, ranked in case["examples"].items():
        example = next((row for row in ranked
                        if solver.count_tokens(format_research_evidence([row])) <= REFERENCE_BUDGET), None)
        if example is None:
            raise ValueError(f"No example fits the evidence budget for {case['example_id']}")
        yield method, question, [example]


def run(output, shard, shards, cpu):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid shard index")
    plan = read_jsonl(output / "plan.jsonl")[shard::shards]
    path = output / f"shard-{shard:02d}.jsonl"
    saved = read_jsonl(path) if path.exists() else []
    if any(row.get("generation_budget") != GENERATION_BUDGET
           and (row["finish_reason"] != "stop" or row["output_tokens"] >= GENERATION_BUDGET)
           for row in saved):
        raise ValueError("Earlier results exceeded the current budget. Use a fresh output directory.")
    completed = {(row["example_id"], row["method"]) for row in saved}
    config = manifest("math500", "R5")["config"]
    settings = dict(config["generation"], seed=config["seed"], max_tokens=GENERATION_BUDGET)
    require_grader_ready()
    solver = LlamaCppMathSolver(config, cpu=cpu)
    try:
        for case in plan:
            for method, question, references in prompts(solver, case):
                if (case["example_id"], method) in completed:
                    continue
                prompt = build_relevant_prompt(question, references)
                reply = solver.generate(prompt, settings)
                answer = extract_final_answer(reply.raw_text)["parsed_answer"] if reply.finish_reason == "stop" else None
                grade = grade_answer(answer, case["gold"])
                append_jsonl(path, {
                    "example_id": case["example_id"], "group": case["group"], "method": method,
                    "device": "cpu" if cpu else "cuda", "input_tokens": reply.llm_input_tokens,
                    "output_tokens": reply.llm_output_tokens, "generation_ms": reply.generation_ms,
                    "finish_reason": reply.finish_reason, "prediction": answer, "grade": grade,
                    "generation_budget": GENERATION_BUDGET,
                    "reference_ids": [row["chunk_id"] for row in references],
                    "reference_tokens": solver.count_tokens(format_research_evidence(references)),
                    "raw_answer": reply.raw_text,
                })
                print(case["example_id"], method, grade["correct"], flush=True)
    finally:
        solver.close()


def report(output):
    results = [row for path in sorted(output.glob("shard-*.jsonl")) for row in read_jsonl(path)]
    lookup = {(row["example_id"], row["method"]): row for row in results}
    if len(lookup) != len(results) or len({row["device"] for row in results}) != 1:
        raise ValueError("Duplicate results or mixed devices")
    planned = read_jsonl(output / "plan.jsonl")
    summary = {}
    for group in ("retrieval_misses", "retrieval_controls", "diagram_misses"):
        comparison = ("raw_diagram", "transcription") if group == "diagram_misses" else (
            "proofwiki", "lexical", "structure")
        cases = [case for case in planned if case["group"] == group]
        summary[group] = {}
        for method in comparison:
            pairs = [
                (lookup.get((case["example_id"], comparison[0])), lookup.get((case["example_id"], method)))
                for case in cases
            ]
            if any(ref is None or test is None for ref, test in pairs):
                raise ValueError(f"Incomplete results for {group}/{method}")
            good = [(a["grade"]["correct"] is True, b["grade"]["correct"] is True) for a, b in pairs]
            flips = Counter(good)
            summary[group][method] = {
                "questions": len(pairs), "correct": sum(after for _, after in good),
                "gains": flips[False, True], "losses": flips[True, False],
                "length_stops": sum(row["finish_reason"] == "length" for _, row in pairs),
                "mean_evidence_tokens": mean(b["reference_tokens"] for _, b in pairs),
                "mean_total_tokens": mean(b["input_tokens"] + b["output_tokens"] for _, b in pairs),
            }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "report"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "report":
        report(args.output)
    else:
        run(args.output, args.shard, args.shards, args.cpu)


if __name__ == "__main__":
    main()
