import csv
from pathlib import Path

import pytest

from math_rag.config import load_config
from math_rag.data import load_problems
from math_rag.dedup import question_hash
from math_rag.experiment import evaluate, run_experiment
from math_rag.instrumentation import GenerationCache
from math_rag.io import read_json, read_jsonl, write_json, write_jsonl
from math_rag.pipeline import ExperimentPipeline
from math_rag.prompts import format_research_evidence
from math_rag.research_data import HENDRYCKS, prepare_external, reviewed_variants, stratified_sample, SUM
from math_rag.research_report import paired_interval, relevance_metrics, report_runs, summarize, transition_metrics
from math_rag.research_router import PRE, Policy, feature_values, policy_decisions, train_policy
from math_rag.research_workflow import check_freeze, freeze
from math_rag.retrieval import FakeEncoder, build_index
from math_rag.retrieval_methods import (BM25, StageCache, local_reranker, make_retriever, math_tokens,
                                        pack_evidence, rank_fusion, reranked, theorem_chunks)
from math_rag.solver import FakeMathSolver


def document(key, text, **fields):
    return dict(chunk_id=key, document_id=key, title=key, text=text, **fields)


def test_math_tokens_bm25_and_rrf():
    assert list(math_tokens(r"EUCLIDEAN $\frac{X_1}{x_1} \leq 2.5$")) == [
        "euclidean", "$", r"\frac", "{", "X", "_", "1", "}", "{", "x", "_", "1", "}",
        r"\leq", "2.5", "$"]
    a = document("a", r"Fermat theorem about $X$", score=.9)
    b = document("b", r"Modular arithmetic about $x$", score=.7)
    assert BM25([a, b]).search("modular arithmetic $x$", 2)[0]["chunk_id"] == "b"
    rows = rank_fusion({"dense": [b, a, a], "sparse": [a, b]})
    assert [r["chunk_id"] for r in rows] == ["a", "b"]
    assert rows[0]["rrf_score"] == pytest.approx(1 / 61 + 1 / 62)
    assert (rows[0]["dense_rank"], rows[0]["sparse_rank"], rows[0]["dense_score"]) == (2, 1, .9)
    assert "sparse_score" not in rank_fusion({"dense": [a], "sparse": []})[0]


def test_whole_theorem_and_proof_budget():
    docs = [{"document_id": "parent", "title": "A theorem", "statement": "If a is positive, then a > 0.",
             "proof": r"begin long argument $x + y + z$ and continue applying bounds until finished."}]
    parents, proofs = theorem_chunks(docs, FakeEncoder(), 7, 2)
    assert parents[0]["statement"] == docs[0]["statement"]
    assert all(p["parent_theorem_id"] == "parent" and p["chunk_type"] == "proof" for p in proofs)
    assert len({p["chunk_id"] for p in proofs}) == len(proofs)
    assert any("$x + y + z$" in p["text"] for p in proofs)
    assert theorem_chunks(docs, FakeEncoder(), 7, 2) == (parents, proofs)
    parent = dict(parents[0], proof_passage=" ".join(["proof"] * 100), proof_chunk_id="proof")
    duplicates = [dict(parent, chunk_id="duplicate"), parent]
    evidence, count = pack_evidence(duplicates, lambda text: len(text.split()),
                                    {"max_context_tokens": 20})
    assert len(evidence) == 1
    assert "proof_passage" not in evidence[0]
    assert "If a is positive" in format_research_evidence(evidence)
    assert count <= 20


def test_reranking_shape_and_missing_local_checkpoint(tmp_path):
    class Ranker:
        def scores(self, question, documents):
            assert question == "query"
            assert [d["chunk_id"] for d in documents] == ["a", "b"]
            return [0.5, 0.9]

    ranked = reranked("query", [document("a", "text"), document("b", "text")], Ranker(), 2)
    assert [d["chunk_id"] for d in ranked] == ["b", "a"]
    assert ranked[0]["pre_rerank_rank"] == 2
    assert ranked[1]["reranker_gap_from_top"] == pytest.approx(.4)
    with pytest.raises(FileNotFoundError, match="local cross-encoder"):
        local_reranker({"path": str(tmp_path / "missing")})
    path = tmp_path / "checkpoint"
    write_json(path / "config.json", {"architectures": ["BertForSequenceClassification"]})
    assert local_reranker({"path": str(path)}) == path


def test_ranking_cache_and_geometry(smoke_config, tmp_path):
    build_index(smoke_config)
    options = dict(smoke_config["retrieval"], method="R3", cache_dir=str(tmp_path / "stages"))
    retriever = make_retriever(options)
    first, a = retriever.search("integer addition", 2)
    second, b = retriever.search("integer addition", 2)
    assert first == second and not a["retrieval_cache_hits"]
    assert b["retrieval_cache_hits"] == ["dense", "sparse", "fusion"]
    assert retriever.manifest["dimension"] == 64
    sparse = make_retriever(dict(options, method="R2"))
    assert sparse.encoder is None
    assert sparse.search("integer addition", 2)[0]
    cache = StageCache(tmp_path / "stages")
    assert cache.get("fixture", {"prompt": "old"}, lambda: 1) == (1, False)
    assert cache.get("fixture", {"prompt": "old"}, lambda: 2) == (1, True)
    assert cache.get("fixture", {"prompt": "new"}, lambda: 2) == (2, False)
    postings = next((tmp_path / "stages" / "bm25-index").glob("*.npz"))
    assert BM25.from_cache(retriever.chunks, postings).search("addition", 2) == (
        BM25(retriever.chunks).search("addition", 2))


def test_pre_and_post_features_do_not_leak_gold():
    base = {"llm_output_tokens": 17, "parse_success": True, "finish_reason": "stop",
            "parsed_answer": "2", "gold_answer": 4, "correct": True, "subject": "algebra",
            "generation_metadata": {"raw_response": {"choices": [{"logprobs": {"content": [
                {"token": "FINAL_ANSWER: ", "logprob": -.9}, {"token": "2", "logprob": -.25},
            ]}}]}}}
    features = feature_values("Find x", base)
    assert set(features) == set(PRE)
    assert features["mean_answer_logprob"] == -.25
    rag = {**base, "raw_answer": "SOLUTION: The length is not specified.\nFINAL_ANSWER: UNDERSPECIFIED",
           "parsed_answer": "UNDERSPECIFIED", "retrieved_theorem_ids": ["a", "a"],
           "branch_candidates": {"dense": [{"score": .8}, {"score": .4}]}}
    post = feature_values("Find x", base, rag)
    assert post["missing_value"] == 1 and post["post_parse_success"] == 1
    assert post["dense_gap"] == pytest.approx(.4)
    assert post["bm25_top"] is None and post["theorem_count"] == 1


def routing_rows(split):
    rows = []
    for i in range(16):
        answerable, base, rag = [(True, True, True), (True, False, True),
                                 (False, True, False), (False, False, False)][i % 4]
        key = f"{split}-{i}"
        rows.append({"source": HENDRYCKS, "split": split, "example_id": key, "question_hash": key,
                     "group_id": key, "answerable": answerable,
                     "label": "KNOW" if base else "SEARCH" if rag else "UNRESOLVED",
                     "base_correct": base, "rag_correct": rag,
                     "features": {"question_length": 10 + i, "parse_success": int(base),
                                  "terminated": 1, "post_parse_success": int(answerable),
                                  "post_terminated": 1, "post_missing_information": int(not answerable)},
                     "provenance": {"model_identity_hash": "model", "generation_config_hash": "gen",
                                    "retrieval_identity": "rag"}})
    return rows


@pytest.mark.parametrize("stage,name", [("a", "logistic"), ("a", "utility"), ("b", "learned")])
def test_policies_train_serialize_and_reject_overlap(tmp_path, stage, name):
    train, validation = routing_rows("train"), routing_rows("validation")
    model = tmp_path / "policy.joblib"
    train_policy(train, validation, stage, model, min_class=2)
    policy = Policy(model, stage)
    policy.check("model", "gen", "rag")
    decision, score = policy_decisions(policy, name, validation[0]["features"])
    assert isinstance(decision, bool) and -1 <= score <= 2
    with pytest.raises(ValueError, match="different retrieval"):
        policy.check("model", "gen", "changed")
    validation[0]["group_id"] = train[0]["group_id"]
    with pytest.raises(ValueError, match="overlap"):
        train_policy(train, validation, stage, tmp_path / "second.joblib", min_class=2)


def test_reviewed_variants_sampling_external_and_freeze(tmp_path):
    records = tmp_path / "development.jsonl"
    original = {"example_id": "p", "question": "What is the perimeter of a square of side 5?",
                "gold_answer": "20", "source": HENDRYCKS, "split": "train",
                "source_revision": "v", "subject": "geometry"}
    original["question_hash"] = question_hash(original["question"])
    write_jsonl(records, [original])
    reviews = tmp_path / "reviews.jsonl"
    write_jsonl(reviews, [dict(original_example_id="p", original_question=original["question"],
                               modified_question="What is the perimeter of a square?",
                               missing_information="side length", corruption_type="MISSING_VALUE",
                               validation_status="validated", answerability_label="unanswerable",
                               validation_evidence="A square of side 1 and one of side 5 both fit.")])
    result = tmp_path / "variants.jsonl"
    assert reviewed_variants(records, reviews, "train", result) == 2
    rows = load_problems(result)
    assert [p["answerable"] for p in rows] == [True, False]
    assert rows[0]["group_id"] == rows[1]["group_id"]
    assert stratified_sample(rows, 1, 592) == stratified_sample(rows[::-1], 1, 592)
    raw = tmp_path / "external.jsonl"
    write_jsonl(raw, [{"answerable_question": "Find 2+2.", "unanswerable_question": "Find 2+x."}])
    assert prepare_external(raw, SUM, "fixture-revision", tmp_path / "sum.jsonl") == 2
    config = load_config("configs/research_r3.yaml")
    with pytest.raises(ValueError, match="frozen"):
        check_freeze(config, ["B3"], [dict(original, split="internal_test")])
    validation_report = tmp_path / "validation.json"
    write_json(validation_report, {"dataset": HENDRYCKS, "split": ["validation"], "runs": {
        "R3": {"config": config, "retrieval_identity": "retrieval", "model_identity_hash": "model",
               "generation_config_hash": "generation"}}})
    frozen_file = tmp_path / "frozen.yaml"
    assert freeze(validation_report, "R3", frozen_file)["selection"] == "R3"
    frozen = load_config(frozen_file)
    check_freeze(frozen, ["B3"], [dict(original, split="internal_test")])
    frozen["generation"]["max_tokens"] += 1
    with pytest.raises(ValueError, match="has changed"):
        check_freeze(frozen, ["B3"], [dict(original, split="internal_test")])


def test_metrics_and_partial_relevance_do_not_invent_results(tmp_path):
    counts = transition_metrics([True, True, False, False], [True, False, True, False])
    assert counts["net_accuracy_gain"] == 0 and counts["correction_rate"] == .5
    assert paired_interval([True, True], [True, True], 592, draws=100) == [0.0, 0.0]
    rows = {"p": ({"action": "ASK", "error_type": None, "parse_success": False,
                   "selected_route": "SEARCH"}, {"correct": False, "gold_answer": "2"})}
    result = summarize(rows, {"p": {"answerable": True}})
    assert result["coverage"] == 0 and result["selective_accuracy"] is None
    file = tmp_path / "annotations.jsonl"
    write_jsonl(file, [{"applicable_evidence_exists": None, "rankings": {"R3": ["p"]},
                        "candidate_theorems": [{"theorem_id": "p", "grade": None}],
                        "context_tokens": {"R3": 10}}])
    report = relevance_metrics(file, tmp_path / "metrics.json")
    assert report["status"] == "pending_annotations"
    assert report["methods"]["R3"]["precision"]["mean"] is None


def test_answer_match_credits_equivalence_and_keeps_ungraded_in_denominator():
    pairs, problems = {}, {}
    for key, answer, finish in (("exact", "$1/2$", "stop"), ("equivalent", "0.5", "stop"),
                                ("wrong", "0.6", "stop"), ("truncated", "1/2", "length")):
        problem = {"gold_answer": "1/2"}
        runtime = dict(run_id="run", run_config_hash="hash", example_id=key, system="S0",
                       error_type=None, finish_reason=finish, parsed_answer=answer,
                       parse_success=True, selected_route="NO_RAG")
        pairs[key] = runtime, evaluate(runtime, problem)
        problems[key] = problem

    result = summarize(pairs, problems)
    assert result["gold_available"] == 4
    assert result["exact_match"] == .25
    assert result["answer_match"] == result["accuracy"] == .5


def test_research_pipeline_uses_cache_and_always_rag_skips_base(smoke_config, tmp_path):
    smoke_config["retrieval"].update(method="R3", cache_dir=str(tmp_path / "stages"))
    build_index(smoke_config)
    retriever = make_retriever(smoke_config["retrieval"])
    solver = FakeMathSolver()
    cache = GenerationCache(tmp_path / "generations")
    pipeline = ExperimentPipeline(smoke_config, solver, cache, retriever)
    problem = load_problems(Path(smoke_config["data"]["records"]), 1)[0]
    a = pipeline.answer(problem, "B3", "run", "config")
    b = pipeline.answer(problem, "B3", "run", "config")
    assert a["error_type"] is None and b["error_type"] is None
    assert a["system"] == "B3" and a["model_calls"] == 1 and "base" not in a["branch_attempts"]
    assert a["retrieved_context_tokens"] <= 1200 and b["cache_hit"]
    assert evaluate(a, problem)["correct"] is True


@pytest.mark.parametrize(("threshold", "budget", "fallback"), [
    (0.0, 1200, None),
    (3.0, 1200, "no_relevant_passages"),
    (0.0, 1, "evidence_budget"),
    (0.0, 1200, "unusable_evidence_answer"),
])
def test_relevance_filters_before_prompt_and_falls_back(
        smoke_config, fixture_problems, tmp_path, monkeypatch, threshold, budget, fallback):
    class Ranker:
        identity = "fixture-relevance-ranker"

        def __init__(self, config):
            pass

        def scores(self, question, documents):
            assert "addition" in question
            assert {row["document_id"] for row in documents} == {"fixture:addition"}
            return [2.0 if row["type"] == "statement" else -2.0 for row in documents]

    class RecordingSolver(FakeMathSolver):
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, settings):
            self.prompts.append(prompt)
            if fallback == "unusable_evidence_answer" and "OPTIONAL REFERENCE MATERIAL" in prompt:
                from math_rag.schemas import GenerationRecord

                return GenerationRecord("SOLUTION: Missing reference.\nFINAL_ANSWER: UNDERSPECIFIED",
                                        20, 10, 1.0, "stop")
            return super().generate(prompt, settings)

    monkeypatch.setattr("math_rag.retrieval_methods.CrossReranker", Ranker)
    smoke_config["retrieval"].update(method="R4", relevance={"min_reranker_score": threshold},
                                    evidence={"max_context_tokens": budget},
                                    cache_dir=str(tmp_path / "stages"))
    if fallback == "unusable_evidence_answer":
        smoke_config["retrieval"]["relevance"]["retry_without_evidence"] = True
    build_index(smoke_config)
    solver = RecordingSolver()
    retriever = make_retriever(smoke_config["retrieval"])
    pipeline = ExperimentPipeline(smoke_config, solver, GenerationCache(tmp_path / "answers"), retriever)
    question = fixture_problems[0]["question"] + " Use addition."
    problem = dict(fixture_problems[0], question=question, question_hash=question_hash(question))
    base = pipeline.answer(problem, "S0", "run", "config")
    rag = pipeline.answer(problem, "S1", "run", "config")
    assert rag["error_type"] is None and rag["retrieval_attempted"]
    assert rag["question_topics"] == ["arithmetic"]
    statuses = {candidate["relevance_decision"] for candidate in rag["retrieval_candidates"]}
    assert {"topic_mismatch", "below_threshold"} <= statuses
    assert rag.get("retrieval_fallback") == fallback
    if fallback:
        assert rag["selected_route"] == "NO_RAG" and rag["prompt_hash"] == base["prompt_hash"]
        assert rag["cache_hit"]
        if fallback == "unusable_evidence_answer":
            assert len(solver.prompts) == 2 and rag["model_calls"] == 2 and rag["cache_hits"] == 1
            assert rag["evidence_attempt"]["parsed_answer"] == "UNDERSPECIFIED"
            assert rag["no_evidence_attempt"]["parsed_answer"] == base["parsed_answer"]
            assert rag["llm_total_tokens"] == base["llm_total_tokens"] + 30
        else:
            assert len(solver.prompts) == 1
            assert rag["retrieved_context_tokens"] == 0 and not rag["retrieved_chunk_ids"]
    else:
        assert rag["selected_route"] == "RAG" and not rag["cache_hit"]
        assert rag["retrieved_theorem_ids"] == ["fixture:addition"]
        prompt = solver.prompts[-1]
        assert prompt.startswith(f"TARGET PROBLEM:\n{question}")
        assert "OPTIONAL REFERENCE MATERIAL" in prompt and "continue solving independently" in prompt
        assert "Commutativity" not in prompt and "proof passage" not in prompt
    assert evaluate(rag, problem)["correct"] is True


def test_resumable_research_entry_point_and_report(smoke_config, tmp_path):
    smoke_config["retrieval"].update(method="R2", cache_dir=str(tmp_path / "stages"))
    smoke_config["experiment"]["limit"] = 1
    records = tmp_path / "records.jsonl"
    write_jsonl(records, load_problems(smoke_config["data"]["records"], 1))
    smoke_config["data"]["records"] = str(records)
    build_index(smoke_config)
    baseline, rag = tmp_path / "base", tmp_path / "rag"
    run_experiment(smoke_config, ["S0"], baseline)
    run_experiment(smoke_config, ["B3"], rag)
    run_experiment(smoke_config, ["B3"], rag, resume=True)
    assert read_json(rag / "manifest.json")["status"] == "completed"
    assert len(read_jsonl(rag / "runtime.jsonl")) == 1
    result = report_runs(records, [("R0", "S0", baseline), ("R2", "B3", rag)], "R0",
                         tmp_path / "report", 592)
    assert result["R0"]["accuracy"] == result["R2"]["accuracy"] == 1
    assert result["R2"]["transitions"]["retained_correct"] == 1
    with (tmp_path / "report" / "table_b_systems.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            assert float(row["exact_match"]) == float(row["answer_match"]) == 1


@pytest.mark.parametrize("budget,route,version", [
    (1200, "RAG", "math-evidence-optional-v1"),
    (1, "NO_RAG", "math-answer-v1"),
])
def test_sweep_optional_prompt_packs_evidence_or_uses_baseline(smoke_config, fixture_problems, budget, route, version):
    smoke_config["retrieval"].update(method="R3", prompt="optional", evidence={"max_context_tokens": budget})
    build_index(smoke_config)
    pipeline = ExperimentPipeline(smoke_config, FakeMathSolver(), retriever=make_retriever(smoke_config["retrieval"]))
    problem = fixture_problems[0]
    base = pipeline.answer(problem, "S0", "run", "config")
    result = pipeline.answer(problem, "S1", "run", "config")
    assert result["error_type"] is None and result["retrieval_attempted"]
    assert (result["selected_route"], result["prompt_version"]) == (route, version)
    if route == "NO_RAG":
        assert result["prompt_hash"] == base["prompt_hash"]
    else:
        assert result["retrieved_chunk_ids"] and result["prompt_hash"] != base["prompt_hash"]


def test_expansion_only_runs_after_search_and_ask_preserves_reason(smoke_config, fixture_problems):
    from types import SimpleNamespace
    from math_rag.schemas import GenerationRecord

    class Solver(FakeMathSolver):
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, settings):
            self.prompts.append(prompt)
            if prompt.startswith("List up to six"):
                return GenerationRecord("integer addition, sum", 8, 4, 1.0, "stop")
            if prompt.startswith("REFERENCE MATERIAL"):
                return GenerationRecord("SOLUTION: The side length is not specified.\n"
                                        "FINAL_ANSWER: UNDERSPECIFIED", 12, 9, 1.0, "stop")
            return super().generate(prompt, settings)

    smoke_config["retrieval"]["method"] = "R6"
    build_index(smoke_config)
    solver = Solver()
    pipeline = ExperimentPipeline(smoke_config, solver, retriever=make_retriever(smoke_config["retrieval"]))
    policy_a = SimpleNamespace(stage="a", artifact={"models": {"rule": {"threshold": 3}}})
    policy_b = SimpleNamespace(stage="b", artifact={"models": {"rule": {"threshold": 2}}})
    pipeline.policies = {"a": policy_a, "b": policy_b}
    problem = fixture_problems[0]
    know = pipeline.answer(problem, "B7", "run", "config")
    assert know["selected_route"] == "KNOW" and know["action"] == "ANSWER"
    assert len(solver.prompts) == 1
    policy_a.artifact["models"]["rule"]["threshold"] = 0
    searched = pipeline.answer(problem, "B7", "run", "config")
    assert searched["error_type"] is None
    assert searched["selected_route"] == "SEARCH" and searched["model_calls"] == 3
    assert searched["action"] == "ASK" and searched["ask_reason"] == "MISSING_VALUE"
    assert searched["ask_message"] == "What is the side length?"
    assert sum(prompt.startswith("List up to six") for prompt in solver.prompts) == 1
    assert evaluate(searched, problem)["correct"] is False


def test_research_baseline_uses_original_prompt_when_mixed_with_optimized(
        smoke_config, fixture_problems, tmp_path):
    smoke_config["experiment"]["limit"] = 1
    smoke_config["retrieval"]["baseline_index_dir"] = smoke_config["retrieval"]["index_dir"]
    build_index(smoke_config)
    smoke_config["retrieval"].update(method="R5", layout="theorems",
                                    index_dir=str(tmp_path / "theorems"), attach_proofs=True)
    manifest = build_index(smoke_config)
    assert "proofs.jsonl" in manifest["files"]
    output = run_experiment(smoke_config, ["B2", "B3"], tmp_path / "mixed")
    base, optimized = read_jsonl(output / "runtime.jsonl")
    assert base["prompt_version"] == "math-answer-v1"
    assert optimized["prompt_version"] == "math-evidence-v1"
    assert base["retrieval_index_hash"] != optimized["retrieval_index_hash"]
    assert base["model_identity_hash"] == optimized["model_identity_hash"]
    assert base["model_calls"] == optimized["model_calls"] == 1
