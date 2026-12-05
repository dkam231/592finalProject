"""Answer one question using S0, S1, or S2 and record each timed stage.

S0 bypasses retrieval; S1 retrieves for every question; S2 uses question-only
features to choose one branch. Gold-answer grading happens outside this module.
"""
from dataclasses import asdict
import threading
import time

from .answers import extract_final_answer
from .io import digest
from .prompts import (PROMPT_VERSION, RELEVANT_PROMPT_VERSION, RESEARCH_PROMPT_VERSION, build_prompt,
                      build_relevant_prompt, build_research_prompt, expansion_prompt)
from .schemas import GenerationRecord


class ExperimentPipeline:
    """Route, optionally retrieve, generate, and parse one question with timing records."""
    def __init__(self, config, solver, cache=None, retriever=None, router=None):
        """Bind the backends and reject a router fitted for incompatible run provenance."""
        self.config, self.solver, self.cache = config, solver, cache
        self.retriever, self.router = retriever, router
        self.baseline_pipeline = None
        self.policies = {}
        # Parallel runs share one retriever; its tokenizer and caches are not
        # safe for concurrent calls, so retrieval runs one question at a time.
        self.retrieval_lock = threading.Lock()
        self.settings = dict(config["generation"], seed=config["seed"])
        self.model_hash = digest(solver.identity)
        self.generation_hash = digest(self.settings)
        if router:
            expected = router.artifact["provenance"]
            actual = {"model_identity_hash": self.model_hash,
                      "generation_config_hash": self.generation_hash,
                      "rag_index_hash": retriever.index_hash if retriever else None}
            if "retrieval_identity" in expected:
                actual["retrieval_identity"] = getattr(retriever, "identity", None)
            if expected != actual:
                raise RuntimeError("Router was fitted for a different solver/configuration/index")

    def answer(self, problem, system, run_id, config_hash):
        """Execute one selected branch and return its runtime record, including failures.

        S0 never retrieves; S1 always retrieves; S2 chooses before generation.
        Cache replay is labeled separately. Gold answers are not used for prompting,
        routing, or generation; the experiment coordinator grades afterward.
        """
        if system.startswith("B"):
            return self._answer_research(problem, system, run_id, config_hash)
        return self._answer_branch(problem, system, run_id, config_hash)

    def _answer_branch(self, problem, system, run_id, config_hash):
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
                inputs = self.router.transform([problem["question"]])
                row["feature_ms"] = (time.perf_counter() - stage) * 1000
                stage = time.perf_counter()
                probability = float(self.router.probabilities(inputs)[0])
                use_rag = probability >= self.router.threshold
                row.update(predicted_p_help=probability, threshold=self.router.threshold,
                           feature_version=self.router.feature_version,
                           classifier_ms=(time.perf_counter() - stage) * 1000)
            row["selected_route"] = "RAG" if use_rag else "NO_RAG"
            documents = None
            research = False
            filter_relevance = False
            optional_evidence = False
            if use_rag:
                if self.retriever is None:
                    raise RuntimeError("RAG requested without an index")
                research = bool(getattr(self.retriever, "method", None))
                options = self.config["retrieval"]
                if research:
                    filter_relevance = "relevance" in options
                    provenance = {key: problem[key] for key in
                                  ("source", "source_revision", "example_id", "question_hash")}
                    expanded = self._expand_query(problem, provenance, row)
                    evidence_options = {"top_k": options.get("hybrid", {}).get("final_top_k", 4),
                                        **options.get("evidence", {})}
                    prompt_format = options.get("prompt", "compact")
                    if prompt_format not in {"compact", "optional", "legacy"}:
                        raise ValueError(f"Unknown research prompt format: {prompt_format}")
                    compact = prompt_format != "legacy"
                    optional_evidence = filter_relevance or prompt_format == "optional"
                    if optional_evidence:
                        row["retrieval_attempted"] = True
                    candidate_k = (max(options.get("hybrid", {}).get("fused_candidate_k", 30),
                                       evidence_options.get("top_k", 4)) if compact else options["top_k"])
                    if self.retriever.reranker:
                        candidate_k = self.retriever.config.get("reranker", {}).get("candidate_k", 20)
                    with self.retrieval_lock:
                        documents, timing = self.retriever.search(
                            problem["question"], candidate_k, expanded, provenance,
                            replay=not self.config["experiment"]["live"])
                    row["retrieval_method"] = self.retriever.method
                    row["retrieval_identity"] = self.retriever.identity
                else:
                    with self.retrieval_lock:
                        documents, timing = self.retriever.search(
                            problem["question"], options["top_k"])
                    timing["retrieval_ms"] = timing["embedding_ms"] + timing["search_ms"]
                row.update(timing)
            stage = time.perf_counter()
            if research and compact:
                from .retrieval_methods import pack_evidence

                evidence_version = RELEVANT_PROMPT_VERSION if optional_evidence else RESEARCH_PROMPT_VERSION
                has_candidates = bool(documents)

                def evidence():
                    return pack_evidence(documents, self.solver.count_tokens, evidence_options)
                with self.retrieval_lock:
                    (documents, count), hit = self.retriever.cache.get(
                        "evidence", [self.retriever.identity, self.model_hash, evidence_version,
                                     provenance, documents, evidence_options], evidence,
                        replay=not self.config["experiment"]["live"],
                    )
                if hit:
                    row["retrieval_cache_hits"].append("evidence")
                if optional_evidence and not documents:
                    row["selected_route"] = "NO_RAG"
                    row["retrieval_fallback"] = "evidence_budget" if has_candidates else "no_relevant_passages"
                    prompt = build_prompt(problem["question"])
                else:
                    row.update(retrieved_context_tokens=count, prompt_version=evidence_version)
                    prompt_builder = build_relevant_prompt if optional_evidence else build_research_prompt
                    prompt = prompt_builder(problem["question"], documents)
            else:
                prompt = build_prompt(problem["question"], documents)
                if documents:
                    row["retrieved_context_tokens"] = self.solver.count_tokens(
                        "\n".join(d["text"] for d in documents))
            if use_rag:
                row.update(
                    retrieved_chunk_ids=[d["chunk_id"] for d in documents],
                    retrieved_theorem_ids=[d.get("document_id", d["chunk_id"]) for d in documents],
                    retrieval_scores=[d["score"] for d in documents],
                    embedding_model_id=self.retriever.embedding_model_id,
                    retrieval_index_hash=self.retriever.index_hash,
                )
                if research:
                    row["retrieved_proof_ids"] = [d["proof_chunk_id"] for d in documents
                                                  if d.get("proof_chunk_id")]
            row["prompt_hash"] = digest(prompt)
            row["prompt_build_ms"] = (time.perf_counter() - stage) * 1000
            provenance = {
                "example_id": problem["example_id"],
                "source_revision": problem["source_revision"],
                "question_hash": problem["question_hash"],
                "model_identity_hash": self.model_hash,
                "generation_config_hash": self.generation_hash,
                "prompt_hash": row["prompt_hash"],
                "retrieval_index_hash": None if row.get("retrieval_fallback") else row["retrieval_index_hash"],
            }
            stage = time.perf_counter()
            cached = (self.cache.get(provenance) if self.cache and
                      not self.config["experiment"]["live"] else None)
            if self.cache and not self.config["experiment"]["live"]:
                row["generation_cache_load_ms"] = (time.perf_counter() - stage) * 1000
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
            if (filter_relevance and row["selected_route"] == "RAG"
                    and options["relevance"].get("retry_without_evidence") and not _usable_answer(row)):
                self._retry_without_evidence(problem, run_id, config_hash, row)
        except Exception as error:
            row.update(error_type=type(error).__name__, error_message=str(error))
        row["total_end_to_end_ms"] = (time.perf_counter() - started) * 1000
        return row

    def _retry_without_evidence(self, problem, run_id, config_hash, row):
        """Retry unusable evidence answers with the same prompt as the no-RAG baseline."""
        base = self._answer_branch(problem, "S0", run_id, config_hash)
        answer_fields = ("prompt_version", "prompt_hash", "raw_answer", "parsed_answer", "parse_success",
                         "parse_mode", "finish_reason", "generation_metadata", "cache_hit",
                         "cached_llm_generation_ms")
        usage_fields = ("llm_input_tokens", "llm_output_tokens", "llm_total_tokens", "llm_generation_ms",
                        "generation_cache_load_ms", "parse_ms", "prompt_build_ms")
        row["evidence_attempt"] = {key: row.get(key) for key in (*answer_fields, *usage_fields)}
        row["no_evidence_attempt"] = {key: base.get(key) for key in
                                     (*answer_fields, *usage_fields, "error_type", "error_message")}
        row.update(model_calls=2, cache_hits=int(row["cache_hit"]) + int(base["cache_hit"]))
        for key in usage_fields:
            if base.get(key) is not None:
                row[key] = (row.get(key) or 0) + base[key]
        if base["measurement_mode"] == "cache_replay":
            row["measurement_mode"] = "cache_replay"
        if _usable_answer(base):
            row.update({key: base.get(key) for key in answer_fields})
            row.update(selected_route="NO_RAG", retrieval_fallback="unusable_evidence_answer")

    def _expand_query(self, problem, provenance, row):
        if self.retriever.method != "R6":
            return None
        options = self.config["retrieval"].get("expansion", {})
        settings = dict(self.settings, max_tokens=options.get("max_tokens", 96))
        prompt = expansion_prompt(problem["question"])
        key = dict(provenance, model_identity_hash=self.model_hash,
                   generation_config_hash=digest(settings), prompt_hash=digest(prompt))
        from .instrumentation import GenerationCache

        cache = GenerationCache(self.cache.directory / "query-expansions-v1") if self.cache else None
        started = time.perf_counter()
        cached = cache.get(key) if cache and not self.config["experiment"]["live"] else None
        cache_load_ms = (time.perf_counter() - started) * 1000 if cache else 0.0
        if cached is None:
            generation = self.solver.generate(prompt, settings)
            if cache:
                cache.put(key, generation)
        else:
            generation = GenerationRecord(**cached)
        text = generation.raw_text.rsplit("</think>", 1)[-1].strip()
        if generation.finish_reason != "stop" or "<think>" in text:
            text = ""
        query = "\n".join(text.splitlines()[:6])[:512].strip() or None
        row["query_expansion"] = {
            "query": query, "cache_hit": cached is not None,
            "input_tokens": generation.llm_input_tokens,
            "output_tokens": generation.llm_output_tokens,
            "generation_ms": generation.generation_ms,
            "cache_load_ms": cache_load_ms,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
        }
        return query

    def _answer_research(self, problem, system, run_id, config_hash):
        from .research_router import decision_reason, feature_values, policy_decisions

        started = time.perf_counter()
        base = rag = None
        route = "SEARCH" if system in {"B2", "B3"} else "KNOW"
        scores, feature_ms, router_ms = {}, 0.0, 0.0
        if system not in {"B2", "B3"}:
            base = self._answer_branch(problem, "S0", run_id, config_hash)
            begin = time.perf_counter()
            before = feature_values(problem["question"], base)
            feature_ms += (time.perf_counter() - begin) * 1000
            if system in {"B4", "B5", "B6", "B7", "B8"} and not base["error_type"]:
                begin = time.perf_counter()
                name = {"B4": "rule", "B5": "logistic", "B6": "utility",
                        "B7": "rule", "B8": "logistic"}[system]
                search, scores["search"] = policy_decisions(self.policies["a"], name, before)
                route = "SEARCH" if search else "KNOW"
                router_ms += (time.perf_counter() - begin) * 1000
        if route == "SEARCH":
            pipeline = self.baseline_pipeline if system == "B2" and self.baseline_pipeline else self
            rag = pipeline._answer_branch(problem, "S1", run_id, config_hash)
        chosen = rag if rag is not None else base
        action, reason, message = "ANSWER", None, None
        if chosen["error_type"]:
            action = "ERROR"
        elif system == "B1" or rag is not None and system in {"B7", "B8"}:
            begin = time.perf_counter()
            features = before if system == "B1" else feature_values(problem["question"], base, rag)
            feature_ms += (time.perf_counter() - begin) * 1000
            begin = time.perf_counter()
            if system == "B1":
                abstain, scores["ask"] = policy_decisions(self.policies["a"], "base_abstention", features)
            else:
                name = "rule" if system == "B7" else "learned"
                abstain, scores["ask"] = policy_decisions(self.policies["b"], name, features)
            if abstain:
                action = "ASK"
                reason, message = decision_reason(chosen, features, retrieved=rag is not None)
            router_ms += (time.perf_counter() - begin) * 1000
        branches = {name: value for name, value in (("base", base), ("rag", rag)) if value is not None}
        expansions = [v["query_expansion"] for v in branches.values() if v.get("query_expansion")]
        input_tokens = [v["llm_input_tokens"] for v in branches.values()] + [v["input_tokens"] for v in expansions]
        output_tokens = [v["llm_output_tokens"] for v in branches.values()] + [v["output_tokens"] for v in expansions]
        row = dict(chosen, system=system, selected_route=route, action=action, ask_reason=reason,
                   ask_message=message, router_scores=scores, feature_ms=feature_ms,
                   classifier_ms=router_ms, base_generation_ms=base["llm_generation_ms"] if base else 0.0,
                   rag_generation_ms=rag["llm_generation_ms"] if rag else 0.0,
                   llm_generation_ms=sum(v["llm_generation_ms"] for v in branches.values())
                   + sum(v["generation_ms"] for v in expansions if not v["cache_hit"]),
                   model_calls=sum(v.get("model_calls", 1) for v in branches.values()) + len(expansions),
                   cache_hits=sum(v.get("cache_hits", v["cache_hit"]) for v in branches.values()) +
                   sum(v["cache_hit"] for v in expansions),
                   total_end_to_end_ms=(time.perf_counter() - started) * 1000)
        row["llm_input_tokens"] = sum(input_tokens) if None not in input_tokens else None
        row["llm_output_tokens"] = sum(output_tokens) if None not in output_tokens else None
        row["llm_total_tokens"] = (sum(input_tokens + output_tokens)
                                   if None not in input_tokens + output_tokens else None)
        row["branch_attempts"] = {name: {key: value.get(key) for key in
                                         ("raw_answer", "parsed_answer", "finish_reason", "parse_success",
                                          "prompt_hash", "cache_hit", "llm_generation_ms",
                                          "cached_llm_generation_ms", "llm_input_tokens",
                                          "llm_output_tokens", "error_type")}
                                  for name, value in branches.items()}
        if action == "ASK":
            row["parsed_answer"] = None
        return row


def _usable_answer(row):
    """Recognize a completed, parseable answer without looking at the reference grade."""
    return (not row["error_type"] and row["finish_reason"] == "stop" and row["parse_success"]
            and row["parsed_answer"].strip().upper() not in {"UNDERSPECIFIED", "CONTRADICTION"})
