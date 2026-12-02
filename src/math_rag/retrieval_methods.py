"""Opt-in ProofWiki retrieval stages and compact evidence construction."""
from collections import Counter, defaultdict
import heapq
import math
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from .config import project_path
from .download import RERANKER_MODEL, files_valid
from .io import digest, file_hash, read_json, read_jsonl, write_json
from .prompts import RELEVANT_PROMPT_VERSION, RESEARCH_PROMPT_VERSION
from .registry import store_root
from .retrieval import Retriever
from .retrieval_topics import TOPIC_VERSION, passage_topics, question_topics
from .solver import require_allocation

TOKEN = re.compile(r"\\(?:[A-Za-z]+|[^\s])|\d+(?:\.\d+)?|[^\W\d_]+|<=|>=|!=|:=|[^\s]", re.UNICODE)
MATH = re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]|\\begin\{([A-Za-z*]+)\}[\s\S]*?\\end\{\1\}")
MINUS = "\N{MINUS SIGN}"
RETRIEVAL_VERSION = "proofwiki-research-v1"


def math_tokens(text):
    """Fold prose casing while retaining math identifiers, commands and operators."""
    spans = iter(MATH.finditer(text))
    span = next(spans, None)
    for token in TOKEN.finditer(text):
        while span is not None and span.end() <= token.start():
            span = next(spans, None)
        value = token.group()
        in_math = span is not None and span.start() <= token.start()
        if (len(value) > 1 and value.isalpha() and not in_math
                and not (value.isupper() and len(value) <= 3)):
            value = value.casefold()
        yield "-" if value == MINUS else value


class BM25:
    """Okapi BM25 using sparse postings and nonnegative Robertson IDF."""

    def __init__(self, documents):
        self.documents = documents
        self.postings = defaultdict(list)
        lengths = []
        for index, row in enumerate(documents):
            counts = Counter(math_tokens(row["text"]))
            lengths.append(sum(counts.values()))
            for token, freq in counts.items():
                self.postings[token].append((index, freq))
        self.lengths = lengths
        self.mean_length = (sum(lengths) / len(lengths) if lengths else 0) or 1

    @classmethod
    def from_cache(cls, documents, path):
        """Persist corpus postings without pickles and reuse them across allocations."""
        if path is None:
            return cls(documents)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                terms, offsets, pairs, lengths = (saved[key] for key in ("terms", "offsets", "pairs", "lengths"))
            if (len(lengths) != len(documents) or len(offsets) != len(terms) + 1 or
                    pairs.ndim != 2 or pairs.shape[1] != 2 or offsets[-1] != len(pairs)):
                raise RuntimeError(f"Invalid BM25 index: {path}")
            index = cls.__new__(cls)
            index.documents = documents
            index.postings = {term: pairs[offsets[i]:offsets[i + 1]] for i, term in enumerate(terms)}
            index.lengths = lengths
            index.mean_length = float(lengths.mean()) if len(lengths) and lengths.any() else 1.0
            return index
        index = cls(documents)
        terms = sorted(index.postings)
        offsets = np.cumsum([0, *(len(index.postings[term]) for term in terms)], dtype=np.int64)
        pairs = np.empty((offsets[-1], 2), dtype=np.int32)
        for i, term in enumerate(terms):
            pairs[offsets[i]:offsets[i + 1]] = index.postings[term]
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / "postings.npz"
            np.savez_compressed(temp, terms=np.asarray(terms, dtype=str), offsets=offsets,
                                pairs=pairs, lengths=np.asarray(index.lengths, dtype=np.int32))
            os.replace(temp, path)
        return index

    def search(self, query, count, k1=1.5, b=.75):
        if count < 1 or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires positive candidate_k and k1, and 0 <= b <= 1")
        scores = defaultdict(float)
        for token in dict.fromkeys(math_tokens(query)):
            matches = self.postings.get(token, ())
            idf = math.log1p((len(self.documents) - len(matches) + .5) / (len(matches) + .5))
            for index, freq in matches:
                norm = 1 - b + b * self.lengths[index] / self.mean_length
                scores[index] += idf * (freq * (k1 + 1)) / (freq + k1 * norm)
        best = heapq.nsmallest(count, scores, key=lambda i: (-scores[i], self.documents[i]["chunk_id"]))
        return [dict(self.documents[i], score=float(scores[i])) for i in best]


def rank_fusion(rankings, constant=60, limit=30, field="rrf_score"):
    """Merge ranked lists by chunk ID, retaining scores and ranks from every input."""
    if constant < 0 or limit < 1:
        raise ValueError("RRF requires a nonnegative constant and a positive limit")
    merged = {}
    for name, documents in rankings.items():
        seen = set()
        for rank, document in enumerate(documents, 1):
            key = document["chunk_id"]
            if key in seen:
                continue
            seen.add(key)
            row = merged.setdefault(key, {**document, field: 0.0})
            row[field] += 1 / (constant + rank)
            row[f"{name}_score"], row[f"{name}_rank"] = document["score"], rank
    result = sorted(merged.values(), key=lambda row: (-row[field], row["chunk_id"]))[:limit]
    return [dict(row, score=row[field]) for row in result]


def theorem_chunks(documents, encoder, proof_tokens=350, overlap=50):
    """Index whole statements and attach offset-based, equation-aware proof children."""
    if not 0 <= overlap < proof_tokens:
        raise ValueError("Proof overlap must be smaller than the proof window")
    statements, proofs = [], []
    for doc in documents:
        parent = doc["document_id"]
        categories = doc.get("categories") or []
        if isinstance(categories, str):
            categories = [categories]
        common = {key: doc.get(key) for key in ("title", "url", "source", "source_revision")}
        common.update(document_id=parent, theorem_id=parent, parent_theorem_id=parent,
                      categories=categories)
        prefix = f"Title: {doc.get('title') or 'Untitled'}\nCategories: {', '.join(map(str, categories))}\n"
        statement = doc["statement"]
        statements.append(dict(common, type="statement", chunk_type="statement", statement=statement,
                               text=prefix + statement, chunk_id=digest(["theorem-v1", parent])))
        proof = doc.get("proof") or ""
        offsets = encoder.offsets(proof)
        equations = [match.span() for match in MATH.finditer(proof)]
        start = 0
        while start < len(offsets):
            end = min(start + proof_tokens, len(offsets))
            right = offsets[end - 1][1]
            for left_eq, right_eq in equations:
                if left_eq < right < right_eq:
                    before = next((i for i in range(start, end) if offsets[i][1] > left_eq), end)
                    # Move the break before the equation when there is useful preceding text.
                    if before > start:
                        end = before
                    break
            body = proof[offsets[start][0]:offsets[end - 1][1]]
            proofs.append(dict(common, type="proof", chunk_type="proof", token_start=start,
                               text=body, chunk_id=digest(["proof-v1", parent, start, body])))
            if end == len(offsets):
                break
            start = max(start + 1, end - overlap) if end == start + proof_tokens else end
            while start < end and any(lo < offsets[start][0] < hi for lo, hi in equations):
                start += 1
    if not statements:
        raise ValueError("No theorem statements to index")
    return statements, proofs


def _registered_reranker():
    manifest = store_root() / "manifests" / "reranker.json"
    entry = read_json(manifest) if manifest.is_file() else {}
    if entry.get("status") == "downloaded" and entry.get("model_id") == RERANKER_MODEL:
        return entry
    return None


def local_reranker(config):
    """Resolve an explicit checkpoint or a compatible sequence classifier in the model store."""
    explicit = config.get("path")
    if explicit:
        candidates = [project_path(explicit)]
    elif entry := _registered_reranker():
        candidates = [Path(entry["local_dir"])]
    else:
        roots = (store_root(), project_path("models"))
        candidates = []
        for root in dict.fromkeys(roots):
            for folder in (root, root / "rerankers", root / "embeddings", root / "cross-encoders"):
                if folder.is_dir():
                    candidates.extend(p for p in folder.iterdir()
                                      if p.is_dir() and ("reranker" in p.name.lower()
                                                         or "marco" in p.name.lower()))
    for path in sorted(set(candidates)):
        for directory in (path, *sorted((path / "snapshots").glob("*"))):
            schema = directory / "config.json"
            if schema.is_file() and any("SequenceClassification" in name
                                      for name in read_json(schema).get("architectures", [])):
                return directory
    raise FileNotFoundError("R4 needs a local cross-encoder. Run math-rag download-reranker explicitly "
                            "or set retrieval.reranker.path to an existing checkpoint")


class CrossReranker:
    """Run one frozen batch of local query/document sequence-classification pairs."""

    def __init__(self, config):
        path = local_reranker(config)
        device = config.get("device", "cpu")
        require_allocation(gpu=device.startswith("cuda"))
        from sentence_transformers import CrossEncoder

        entry = _registered_reranker()
        if entry and path.resolve() == Path(entry["local_dir"]).resolve():
            if not files_valid(path, entry["files"]):
                raise RuntimeError("Registered reranker files fail checksum verification")
            self.identity = digest([entry["model_id"], entry["revision"], entry["files"]])
        else:
            files = {str(file.relative_to(path)): file_hash(file) for file in path.rglob("*")
                     if file.is_file() and ".cache" not in file.relative_to(path).parts}
            self.identity = digest(files)
        self.batch_size = config.get("batch_size", 16)
        self.model = CrossEncoder(str(path), device=device, max_length=config.get("max_length", 512),
                                  local_files_only=True)
        if self.model.model.config.num_labels != 1:
            raise ValueError("Research reranking requires one relevance logit per question/passage pair")
        self.model.model.eval()
        self.model.model.requires_grad_(False)

    def scores(self, query, documents):
        import torch
        return self.model.predict([(query, row["text"]) for row in documents],
                                  batch_size=self.batch_size, activation_fn=torch.nn.Identity(),
                                  show_progress_bar=False)


def reranked(query, documents, ranker, count):
    """Reorder the head by raw logits and retain original and reranked positions."""
    head = documents[:count]
    if not head:
        return []
    scores = ranker.scores(query, head)
    if len(scores) != len(head):
        raise RuntimeError("Cross-encoder returned a different number of scores than pairs")
    ranked = [dict(row, pre_rerank_rank=rank, reranker_score=float(score))
              for rank, (row, score) in enumerate(zip(head, scores), 1)]
    if not all(math.isfinite(row["reranker_score"]) for row in ranked):
        raise RuntimeError("Cross-encoder returned a nonfinite score")
    ranked.sort(key=lambda row: (-row["reranker_score"], row["pre_rerank_rank"]))
    best = ranked[0]["reranker_score"]
    ranked = [dict(row, post_rerank_rank=rank, score=row["reranker_score"],
                   reranker_gap_from_top=best - row["reranker_score"])
              for rank, row in enumerate(ranked, 1)]
    return ranked + [dict(row, pre_rerank_rank=rank)
                     for rank, row in enumerate(documents[count:], count + 1)]


class StageCache:
    """Versioned, atomic cache for deterministic retrieval, evidence and routing stages."""

    def __init__(self, directory):
        self.directory = Path(directory) if directory else None

    def get(self, stage, identity, compute, replay=True):
        if self.directory is None:
            return compute(), False
        key = digest(["research-stage-v1", stage, identity])
        path = self.directory / stage / (key + ".json")
        if replay and path.exists():
            entry = read_json(path)
            if entry["key"] != key or digest(entry["identity"]) != digest(identity):
                raise RuntimeError(f"Cache provenance mismatch: {path}")
            return entry["value"], True
        value = compute()
        write_json(path, {"key": key, "identity": identity, "value": value})
        return value, False


class ResearchRetriever(Retriever):
    """Compose sparse, dense, fusion, reranking, and optional proof attachment."""

    def __init__(self, config):
        self.method = config["method"]
        if self.method not in {"R1", "R2", "R3", "R4", "R5", "R6"}:
            raise ValueError(f"Unknown retrieval method {self.method}")
        if self.method == "R5" and config.get("layout") != "theorems":
            raise ValueError("R5 requires a theorem index")
        self.min_relevance_score = None
        if "relevance" in config:
            if self.method != "R4" or config.get("prompt", "compact") != "compact" or config.get("attach_proofs"):
                raise ValueError("Relevance filtering requires R4, a compact prompt, and no automatic proof attachment")
            score = config["relevance"]["min_reranker_score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("relevance.min_reranker_score must be a finite number")
            self.min_relevance_score = score
        self.reranker = CrossReranker(config.get("reranker", {})) if (
            self.method == "R4" or self.method == "R6" and config.get("reranker", {}).get("enabled")) else None
        super().__init__(config, load_dense=self.method != "R2")
        self.sparse = None
        self.proofs = defaultdict(list)
        if config.get("attach_proofs"):
            if config.get("layout") != "theorems":
                raise ValueError("Proof attachment requires a theorem index")
            for row in read_jsonl(project_path(config["index_dir"]) / "proofs.jsonl"):
                self.proofs[row["parent_theorem_id"]].append(row)
        directory = config.get("cache_dir")
        self.cache = StageCache(project_path(directory) if directory else None)
        self.stage_identity = {"index": self.index_hash, "build": self.manifest["build_identity"]}
        options = {k: v for k, v in config.items() if k not in {"cache_dir", "index_dir", "baseline_index_dir"}}
        identity = [RETRIEVAL_VERSION, RESEARCH_PROMPT_VERSION, self.stage_identity, options,
                    self.encoder.identity if self.encoder else None,
                    self.reranker.identity if self.reranker else None]
        if self.min_relevance_score is not None:
            identity.extend([TOPIC_VERSION, RELEVANT_PROMPT_VERSION])
        elif config.get("prompt") == "optional":
            identity.append(RELEVANT_PROMPT_VERSION)
        self.identity = digest(identity)

    def _ranking(self, query, provenance, timing, replay):
        sparse_options = self.config.get("bm25", {})
        hybrid = self.config.get("hybrid", {})
        dense_k = hybrid.get("dense_candidate_k", 30)
        sparse_k = (sparse_options.get("candidate_k", 30) if self.method == "R2"
                    else hybrid.get("sparse_candidate_k", 30))
        k1, b = sparse_options.get("k1", 1.5), sparse_options.get("b", .75)
        inputs = [self.stage_identity, provenance, query]
        rankings = {}
        if self.method != "R2":
            dense = super().search
            (rows, measured), hit = self.cache.get(
                "dense", [inputs, self.encoder.identity, dense_k], lambda: dense(query, dense_k), replay)
            if hit:
                timing["retrieval_cache_hits"].append("dense")
            else:
                timing["embedding_ms"] += measured["embedding_ms"]
            rows = sorted(rows, key=lambda row: (-row["score"], row["chunk_id"]))
            rankings["dense"] = rows
        if self.method != "R1":
            def sparse():
                if self.sparse is None:
                    start = time.perf_counter()
                    name = digest([RETRIEVAL_VERSION, self.index_hash]) + ".npz"
                    path = self.cache.directory / "bm25-index" / name if self.cache.directory else None
                    self.sparse = BM25.from_cache(self.chunks, path)
                    timing["sparse_setup_ms"] = (time.perf_counter() - start) * 1000
                return self.sparse.search(query, sparse_k, k1, b)
            rows, hit = self.cache.get("sparse", [inputs, sparse_k, k1, b], sparse, replay)
            if hit:
                timing["retrieval_cache_hits"].append("sparse")
            rankings["sparse"] = rows
        timing["branch_candidates"] = {
            name: [{k: row[k] for k in ("chunk_id", "score")} for row in ranking]
            for name, ranking in rankings.items()
        }
        if len(rankings) == 1:
            kind, rows = next(iter(rankings.items()))
            return [dict(row, **{f"{kind}_score": row["score"], f"{kind}_rank": rank})
                    for rank, row in enumerate(rows, 1)]
        dense_ranks = {row["chunk_id"]: rank for rank, row in enumerate(rankings["dense"], 1)}
        sparse_ranks = {row["chunk_id"]: rank for rank, row in enumerate(rankings["sparse"], 1)}
        shared = dense_ranks.keys() & sparse_ranks.keys()
        timing["shared_candidates"] = len(shared)
        union = dense_ranks.keys() | sparse_ranks.keys()
        timing["ranking_agreement"] = (sum(1 / (1 + abs(dense_ranks[k] - sparse_ranks[k]))
                                            for k in sorted(shared)) / len(union) if union else None)
        constant, limit = hybrid.get("rrf_constant", 60), hybrid.get("fused_candidate_k", 30)
        rows, hit = self.cache.get("fusion", [inputs, self.encoder.identity, dense_k, sparse_k, k1, b, constant, limit],
                                   lambda: rank_fusion(rankings, constant, limit), replay)
        if hit:
            timing["retrieval_cache_hits"].append("fusion")
        return rows

    def search(self, question, top_k, expanded=None, provenance=None, replay=True):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        started = time.perf_counter()
        timing = {"embedding_ms": 0.0, "reranker_ms": 0.0, "retrieval_cache_hits": []}
        filter_relevance = self.min_relevance_score is not None
        if filter_relevance:
            timing["question_topics"] = question_topics(question)
        rows = self._ranking(question, provenance, timing, replay)
        if expanded:
            expanded_timing = {"embedding_ms": 0.0, "retrieval_cache_hits": []}
            other = self._ranking(expanded, provenance, expanded_timing, replay)
            timing["embedding_ms"] += expanded_timing["embedding_ms"]
            timing["sparse_setup_ms"] = timing.get("sparse_setup_ms", 0) + expanded_timing.get("sparse_setup_ms", 0)
            timing["retrieval_cache_hits"] += [f"expanded_{name}" for name in
                                               expanded_timing["retrieval_cache_hits"]]
            timing["expanded_branch_candidates"] = expanded_timing["branch_candidates"]
            settings = self.config.get("hybrid", {})
            rankings = {"original": rows, "expanded": other}
            rows, hit = self.cache.get("query-fusion", [self.identity, provenance, question,
                                                       expanded, rankings], lambda: rank_fusion(
                rankings, settings.get("rrf_constant", 60),
                settings.get("fused_candidate_k", 30), "query_rrf_score"), replay)
            if hit:
                timing["retrieval_cache_hits"].append("query_fusion")
        off_topic = []
        if filter_relevance:
            topics_for_question = set(timing["question_topics"])
            compatible = []
            for row in rows:
                topics = passage_topics(row)
                row = dict(row, passage_topics=topics)
                if topics_for_question and topics and topics_for_question.isdisjoint(topics):
                    off_topic.append(dict(row, relevance_decision="topic_mismatch"))
                else:
                    compatible.append(row)
            rows = compatible
        if self.reranker:
            count = self.config.get("reranker", {}).get("candidate_k", 20)
            if not 1 <= top_k <= count:
                raise ValueError("Reranker candidate_k must cover the evidence top_k")
            timing["reranker_candidate_count"] = min(count, len(rows))
            if rows or not filter_relevance:
                start = time.perf_counter()
                rows, hit = self.cache.get("reranking", [self.identity, provenance, question, rows, count],
                                           lambda: reranked(question, rows, self.reranker, count), replay)
                if hit:
                    timing["retrieval_cache_hits"].append("reranking")
                else:
                    timing["reranker_ms"] = (time.perf_counter() - start) * 1000
        candidates = rows
        if filter_relevance:
            candidates = []
            for row in rows:
                score = row.get("reranker_score")
                if score is None:
                    decision = "unscored"
                elif score < self.min_relevance_score:
                    decision = "below_threshold"
                else:
                    decision = "accepted"
                candidates.append(dict(row, relevance_decision=decision))
            rows = [row for row in candidates if row["relevance_decision"] == "accepted"]
            candidates.extend(off_topic)
        timing["retrieval_candidates"] = [
            {key: value for key, value in row.items()
             if key.endswith(("_id", "_score", "_rank")) or key in
             ("title", "url", "passage_topics", "relevance_decision")}
            for row in candidates
        ]
        selected = []
        for row in rows[:top_k]:
            passages = self.proofs.get(row["document_id"])
            if passages:
                rank = BM25(passages).search(question, 1)
                if rank:
                    row = dict(row, proof_passage=rank[0]["text"], proof_chunk_id=rank[0]["chunk_id"])
            selected.append(row)
        timing["retrieval_ms"] = max(0.0, (time.perf_counter() - started) * 1000 -
                                     timing.get("sparse_setup_ms", 0))
        timing["search_ms"] = max(0.0, timing["retrieval_ms"] - timing["embedding_ms"] - timing["reranker_ms"])
        return selected, timing


def make_retriever(config):
    """Select the legacy dense retriever unless a research method is explicit."""
    if "relevance" in config and "method" not in config:
        raise ValueError("Relevance filtering requires research method R4")
    return ResearchRetriever(config) if "method" in config else Retriever(config)


def pack_evidence(documents, count_tokens, options):
    """Fit complete ranked statements and optional proofs within a shared prompt budget."""
    from .prompts import format_research_evidence

    budget = options.get("max_context_tokens", 1200)
    top_k = options.get("top_k", 4)
    if budget < 1 or top_k < 1:
        raise ValueError("Evidence limits must be positive")
    chosen, parents = [], set()
    for document in documents:
        if len(chosen) >= top_k:
            break
        parent = document["document_id"]
        if parent in parents and options.get("deduplicate_theorems", True):
            continue
        row = {k: v for k, v in document.items() if k not in ("proof_passage", "proof_chunk_id")}
        count = count_tokens(format_research_evidence(chosen + [row]))
        if count <= budget:
            chosen.append(row)
            parents.add(parent)
    if options.get("max_proof_chunks_per_theorem", 1):
        available = {d["chunk_id"]: d for d in documents if d.get("proof_passage")}
        for index, row in enumerate(chosen):
            original = available.get(row["chunk_id"])
            if not original:
                continue
            with_proof = chosen[:index] + [original] + chosen[index + 1:]
            if count_tokens(format_research_evidence(with_proof)) <= budget:
                chosen = with_proof
    return chosen, count_tokens(format_research_evidence(chosen))
