"""Check route selection, retrieval/generation calls, token counts, and timing fields."""
from math_rag.io import digest
from math_rag.pipeline import ExperimentPipeline
from math_rag.solver import FakeMathSolver


class CountingSolver(FakeMathSolver):
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, settings):
        self.calls += 1
        return super().generate(prompt, settings)


class StubRetriever:
    index_hash = "fixture-index"
    embedding_model_id = "fixture-encoder"

    def __init__(self):
        self.calls = 0

    def search(self, question, top_k):
        self.calls += 1
        return [{"chunk_id": "chunk1", "score": 1.0, "text": "Addition reference",
                 "title": "Addition", "url": None}], {"embedding_ms": 0.0, "search_ms": 0.0}


def test_s0_never_retrieves(smoke_config, fixture_problems, monkeypatch):
    retriever = StubRetriever()
    def forbidden(*args):
        raise AssertionError("S0 touched retrieval")
    monkeypatch.setattr(retriever, "search", forbidden)
    solver = CountingSolver()
    row = ExperimentPipeline(smoke_config, solver, retriever=retriever).answer(
        fixture_problems[0], "S0", "run", "config")
    assert row["error_type"] is None
    assert solver.calls == 1
    assert row["selected_route"] == "NO_RAG"
    assert "gold_answer" not in row


def test_s1_one_retrieval_one_generation(smoke_config, fixture_problems):
    retriever, solver = StubRetriever(), CountingSolver()
    row = ExperimentPipeline(smoke_config, solver, retriever=retriever).answer(
        fixture_problems[1], "S1", "run", "config")
    assert row["error_type"] is None
    assert retriever.calls == solver.calls == 1
    assert row["parsed_answer"] == "2"


def test_s2_selects_one_standalone_branch(smoke_config, fixture_problems):
    for probability, expected_route, retrieval_calls in ((.8, "RAG", 1), (.2, "NO_RAG", 0)):
        solver, retriever = CountingSolver(), StubRetriever()
        class StubRouter:
            threshold = .6
            feature_version = "question-v1"
            artifact = {"provenance": {
                "model_identity_hash": digest(solver.identity),
                "generation_config_hash": digest(dict(smoke_config["generation"], seed=592)),
                "rag_index_hash": retriever.index_hash}}

            def transform(self, questions):
                return questions

            def probabilities(self, inputs):
                return [probability for _ in inputs]

        pipeline = ExperimentPipeline(smoke_config, solver, retriever=retriever, router=StubRouter())
        row = pipeline.answer(fixture_problems[1], "S2", "run", "config")
        assert row["error_type"] is None
        assert row["selected_route"] == expected_route
        assert solver.calls == 1 and retriever.calls == retrieval_calls
        standalone = pipeline.answer(fixture_problems[1], "S1" if retrieval_calls else "S0", "run", "config")
        assert row["raw_answer"] == standalone["raw_answer"]


def test_token_counts_and_timing(smoke_config, fixture_problems):
    row = ExperimentPipeline(smoke_config, CountingSolver()).answer(
        fixture_problems[0], "S0", "run", "config")
    assert row["llm_total_tokens"] == row["llm_input_tokens"] + row["llm_output_tokens"]
    assert row["llm_total_tokens"] > 0
    stages = [row[name] for name in ("feature_ms", "classifier_ms", "embedding_ms", "search_ms",
                                     "prompt_build_ms", "llm_generation_ms", "parse_ms")]
    assert min(stages) >= 0
    assert sum(stages) <= row["total_end_to_end_ms"] + 1
