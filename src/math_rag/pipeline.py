"""Answer one question using S0, S1, or S2 and record each timed stage.

S0 bypasses retrieval; S1 retrieves for every question; S2 uses question-only
features to choose one branch. Gold-answer grading happens outside this module.
"""
from dataclasses import asdict
import time

from .answers import extract_final_answer
from .io import digest
from .prompts import PROMPT_VERSION, build_prompt
from .question_features import FEATURE_VERSION, feature_vector
from .schemas import GenerationRecord


class ExperimentPipeline:
    """Route, optionally retrieve, generate, and parse one question with timing records."""
    def __init__(self, config, solver, cache=None, retriever=None, router=None):
        """Bind the backends and reject a router fitted for incompatible run provenance."""
        self.config, self.solver, self.cache = config, solver, cache
        self.retriever, self.router = retriever, router
        self.settings = dict(config["generation"], seed=config["seed"])
        self.model_hash = digest(solver.identity)
        self.generation_hash = digest(self.settings)
        if router:
            expected = router.artifact["provenance"]
            actual = {"model_identity_hash": self.model_hash,
                      "generation_config_hash": self.generation_hash,
                      "rag_index_hash": retriever.index_hash if retriever else None}
            if expected != actual:
                raise RuntimeError("Router was fitted for a different solver/configuration/index")

    def answer(self, problem, system, run_id, config_hash):
        """Execute one selected branch and return its runtime record, including failures.

        S0 never retrieves; S1 always retrieves; S2 chooses before generation.
        Cache replay is labeled separately. Gold answers are not used for prompting,
        routing, or generation; the experiment coordinator grades afterward.
        """
        started = time.perf_counter()
        identity = self.solver.identity
        row = {
            "run_id": run_id, "example_id": problem["example_id"],
            "source": problem["source"], "source_revision": problem["source_revision"],
            "split": problem["split"], "question_hash": problem["question_hash"],
            "system": system, "run_config_hash": config_hash,
            "selected_route": None, "predicted_p_help": None, "threshold": None,
            "model_id": identity["model_id"], "model_revision": identity["revision"],
            "model_identity_hash": self.model_hash,
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "quantization": identity["quantization"],
            "generation_config_hash": self.generation_hash, "generation_settings": self.settings,
            "prompt_version": PROMPT_VERSION, "prompt_hash": None,
            "feature_version": None, "seed": self.config["seed"],
            "embedding_model_id": None, "retrieval_index_hash": None,
            "retrieved_chunk_ids": [], "retrieval_scores": [], "retrieved_context_tokens": 0,
            "raw_answer": None, "parsed_answer": None, "parse_success": False,
            "parse_mode": None, "finish_reason": None,
            "llm_input_tokens": None, "llm_output_tokens": None, "llm_total_tokens": None,
            "feature_ms": 0.0, "classifier_ms": 0.0,
            "embedding_ms": 0.0, "search_ms": 0.0, "prompt_build_ms": 0.0,
            "llm_generation_ms": 0.0, "parse_ms": 0.0,
            "cached_llm_generation_ms": None, "cache_hit": False,
            "measurement_mode": "fixture" if identity["backend"] == "fake" else "live",
            "error_type": None, "error_message": None,
        }
        try:
            if identity["backend"] == "fake" and problem["source"] != "fixture":
                raise RuntimeError("Fake solver is restricted to synthetic fixture records")
            if system not in ("S0", "S1", "S2"):
                raise ValueError("System must be S0, S1, or S2")
            use_rag = system == "S1"
            if system == "S2":
                if not self.router:
                    raise RuntimeError("Adaptive inference requires a fitted router")
                stage = time.perf_counter()
                vector = feature_vector(problem["question"])
                row["feature_ms"] = (time.perf_counter() - stage) * 1000
                stage = time.perf_counter()
                probability = self.router.predict(vector)
                use_rag = probability >= self.router.threshold
                row.update(predicted_p_help=probability, threshold=self.router.threshold,
                           feature_version=FEATURE_VERSION,
                           classifier_ms=(time.perf_counter() - stage) * 1000)
            row["selected_route"] = "RAG" if use_rag else "NO_RAG"
            documents = None
            if use_rag:
                if self.retriever is None:
                    raise RuntimeError("RAG requested without an index")
                documents, timing = self.retriever.search(
                    problem["question"], self.config["retrieval"]["top_k"])
                row.update(timing)
                row.update(
                    retrieved_chunk_ids=[d["chunk_id"] for d in documents],
                    retrieval_scores=[d["score"] for d in documents],
                    embedding_model_id=self.retriever.embedding_model_id,
                    retrieval_index_hash=self.retriever.index_hash,
                )
            stage = time.perf_counter()
            prompt = build_prompt(problem["question"], documents)
            if documents:
                row["retrieved_context_tokens"] = self.solver.count_tokens(
                    "\n".join(d["text"] for d in documents))
            row["prompt_hash"] = digest(prompt)
            row["prompt_build_ms"] = (time.perf_counter() - stage) * 1000
            provenance = {
                "example_id": problem["example_id"],
                "source_revision": problem["source_revision"],
                "question_hash": problem["question_hash"],
                "model_identity_hash": self.model_hash,
                "generation_config_hash": self.generation_hash,
                "prompt_hash": row["prompt_hash"],
                "retrieval_index_hash": row["retrieval_index_hash"],
            }
            cached = (self.cache.get(provenance) if self.cache and
                      not self.config["experiment"]["live"] else None)
            if cached is not None:
                generation = GenerationRecord(**cached)
                row["cache_hit"] = True
                row["cached_llm_generation_ms"] = generation.generation_ms
                if identity["backend"] != "fake":
                    row["measurement_mode"] = "cache_replay"
            else:
                stage = time.perf_counter()
                generation = self.solver.generate(prompt, self.settings)
                row["llm_generation_ms"] = (time.perf_counter() - stage) * 1000
            row.update(raw_answer=generation.raw_text, finish_reason=generation.finish_reason,
                       llm_input_tokens=generation.llm_input_tokens,
                       llm_output_tokens=generation.llm_output_tokens,
                       llm_total_tokens=generation.llm_input_tokens + generation.llm_output_tokens,
                       generation_metadata=generation.metadata)
            stage = time.perf_counter()
            row.update(extract_final_answer(generation.raw_text))
            row["parse_ms"] = (time.perf_counter() - stage) * 1000
            if self.cache and cached is None:
                # Preserve actual generation usage even if publishing a cache
                # entry fails (for example, due to quota or a damaged old entry).
                self.cache.put(provenance, generation)
        except Exception as error:
            row.update(error_type=type(error).__name__, error_message=str(error))
        row["total_end_to_end_ms"] = (time.perf_counter() - started) * 1000
        return row
