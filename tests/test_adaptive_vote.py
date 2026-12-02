"""Check the early-stopping vote, the stop-rule choice, and the live per-question loop."""
import random

import pytest

from math_rag.adaptive_vote import answer_question, choose_stop
from math_rag.voting import sequential_questions, vote_decision, vote_questions


def attempt(answer, correct=False, tokens=100):
    return {"parsed_answer": answer, "llm_total_tokens": tokens, "error_type": None}, {"correct": correct}


def test_stops_when_enough_agree():
    stop, winner, _ = vote_decision([("R5", "7"), ("R1", "7")], planned=6, stop_at=2)
    assert stop and winner["methods"] == ["R5", "R1"]
    stop, _, _ = vote_decision([("R5", "7"), ("R1", "8")], planned=6, stop_at=2)
    assert not stop


def test_lossless_stop_needs_an_uncatchable_lead():
    four = [(f"R{i}", "7") for i in range(1, 5)]
    assert vote_decision(four, planned=6)[0]                       # 4 > 0 + 2 remaining
    assert not vote_decision(four[:3], planned=6)[0]               # 3 could still be tied 3-3
    mixed = [("R1", "7"), ("R2", "7"), ("R3", "7"), ("R4", "8"), ("R5", "7")]
    assert vote_decision(mixed, planned=6)[0]                      # 4 > 1 + 1
    assert vote_decision(mixed + [("R6", "8")], planned=6)[0]      # nothing left to call


def test_missing_answers_use_up_a_call_without_voting():
    stop, winner, _ = vote_decision([("R5", None), ("R1", "3"), ("R6", "3")], planned=6, stop_at=2)
    assert stop and winner["methods"] == ["R1", "R6"]


def test_lossless_early_stop_always_matches_the_full_vote():
    rng = random.Random(592)
    order = ["R5", "R1", "R6", "R2", "R3", "R4"]
    attempts = {m: {} for m in order}
    for q in range(400):
        for m in order:
            answer = rng.choice(["1", "1", "2", "3", None])
            attempts[m][f"q{q}"] = attempt(answer, correct=answer == "1")
    full = {r["example_id"]: r for r in vote_questions(attempts, order)}
    early = sequential_questions(attempts, order, stop_at=None)
    assert all(r["chosen_method"] == full[r["example_id"]]["chosen_method"] for r in early)
    assert sum(len(r["calls"]) for r in early) < 6 * len(early)     # and it saves calls


def test_choose_stop_prefers_accuracy_then_fewer_tokens():
    candidates = [{"stop_at": 2, "accuracy": 0.96, "mean_tokens": 5000},
                  {"stop_at": 3, "accuracy": 0.9533, "mean_tokens": 7000},
                  {"stop_at": None, "accuracy": 0.96 + 1e-15, "mean_tokens": 9000}]
    assert choose_stop(candidates)["stop_at"] == 2
    candidates[1]["accuracy"] = 0.97
    assert choose_stop(candidates)["stop_at"] == 3


def test_answer_question_calls_in_order_reuses_saved_and_stops_early():
    answers = {"R5": "4", "R1": "9", "R6": "4", "R2": "4"}
    called = []

    def call(method):
        called.append(method)
        return {"method": method, "runtime": attempt(answers[method])[0]}

    saved = {"R5": {"method": "R5", "runtime": attempt("4")[0]}}
    calls, winner = answer_question(["R5", "R1", "R6", "R2", "R3", "R4"], 2, saved, call)
    assert called == ["R1", "R6"]                                   # R5 came from the saved session
    assert [c["method"] for c in calls] == ["R5", "R1", "R6"]
    assert winner["methods"] == ["R5", "R6"] and winner["answer"] == "4"


def test_live_run_checkpoints_resumes_and_scores(tmp_path, monkeypatch):
    import json

    import math_rag.adaptive_vote as adaptive
    import math_rag.data
    import math_rag.experiment
    import math_rag.pipeline
    import math_rag.retrieval_methods
    import math_rag.solver
    from math_rag.adaptive_vote import run
    from math_rag.io import read_jsonl, write_json

    order = ["R5", "R1", "R6"]
    table = {"q1": {"R5": "4", "R1": "4", "R6": "9"},      # first two agree: 2 calls, correct
             "q2": {"R5": "1", "R1": "2", "R6": "2"},      # needs all three; 2 wins
             "q3": {"R5": "5", "R1": "6", "R6": "7"}}      # no agreement: R5 wins the tie
    gold = {"q1": "4", "q2": "2", "q3": "6"}
    problems = [{"example_id": k, "gold_answer": gold[k], "source": "toy"} for k in table]
    generated = []

    class Pipeline:
        model_hash = "model"

        def __init__(self, config, solver, cache, retriever):
            self.method = config["method"]

        def answer(self, problem, system, run_id, config_hash):
            generated.append((problem["example_id"], self.method))
            answer = table[problem["example_id"]][self.method]
            return {"run_id": run_id, "example_id": problem["example_id"], "system": system,
                    "run_config_hash": config_hash, "parsed_answer": answer, "parse_success": True,
                    "finish_reason": "stop", "error_type": None, "error_message": None,
                    "llm_input_tokens": 10, "llm_output_tokens": 5, "llm_total_tokens": 15,
                    "llm_generation_ms": 1.0, "total_end_to_end_ms": 2.0}

    class Solver:
        identity = {"model_id": "fake"}

        def close(self):
            pass

    (tmp_path / "toy.jsonl").write_text("{}\n")
    policy = tmp_path / "policy.json"
    write_json(policy, {"voters": order, "stop_at": 2})
    monkeypatch.setattr(adaptive, "POLICY", policy)
    monkeypatch.setattr(adaptive, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(adaptive, "DATASETS", {"toy": ("toy.jsonl", "test", 3)})
    monkeypatch.setattr(adaptive, "method_configs",
                        lambda ds, voters, out: {m: {"method": m, "retrieval": {}} for m in voters})
    monkeypatch.setattr(adaptive, "summarize", lambda dataset, output: None)
    monkeypatch.setattr(math_rag.data, "load_problems", lambda path, limit=None: problems[:limit])
    monkeypatch.setattr(math_rag.experiment, "environment", lambda: {})
    monkeypatch.setattr(math_rag.solver, "make_solver", lambda config: Solver())
    monkeypatch.setattr(math_rag.retrieval_methods, "make_retriever", lambda config: object())
    monkeypatch.setattr(math_rag.pipeline, "ExperimentPipeline", Pipeline)
    output = tmp_path / "out"

    assert run("toy", minutes=0, output=output) == 75               # budget gone before any question
    assert generated == [] and json.loads((output / "manifest.json").read_text())["status"] == "partial"
    assert run("toy", output=output) == 0
    votes = {row["example_id"]: row for row in read_jsonl(output / "votes.jsonl")}
    assert votes["q1"]["calls"] == ["R5", "R1"] and votes["q1"]["correct"] is True
    assert votes["q2"]["calls"] == order and votes["q2"]["chosen_method"] == "R1" and votes["q2"]["correct"]
    assert votes["q3"]["chosen_method"] == "R5" and votes["q3"]["correct"] is False
    assert votes["q2"]["llm_total_tokens"] == 45
    assert len(read_jsonl(output / "calls.jsonl")) == len(generated) == 8
    assert run("toy", output=output) == 0 and len(generated) == 8   # finished: nothing regenerated
    write_json(policy, {"voters": order, "stop_at": 3})
    with pytest.raises(RuntimeError, match="different policy"):
        run("toy", output=output)


def test_answer_question_runs_everyone_when_nobody_agrees():
    distinct = {m: str(i) for i, m in enumerate(["R1", "R2", "R3"])}
    calls, winner = answer_question(["R1", "R2", "R3"], 2, {},
                                    lambda m: {"method": m, "runtime": attempt(distinct[m])[0]})
    assert len(calls) == 3 and winner["methods"] == ["R1"]          # three-way tie goes to the first voter
