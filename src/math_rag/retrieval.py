"""Build and query a local ProofWiki index with a frozen embedding encoder.

Split statements and proofs into token windows, normalize embeddings, and use
FAISS inner-product search for real retrieval. The hash encoder and NumPy index
are synthetic test alternatives, not benchmark measurements.
"""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import re
import time

import numpy as np

from .config import PROJECT_ROOT, project_path
from .download import files_valid
from .io import digest, exclusive_lock, file_hash, read_json, read_jsonl, write_json, write_jsonl
from .registry import store_root
from .solver import require_allocation


def normalize_vectors(vectors):
    """Return float32 row vectors scaled to unit length, leaving zero vectors finite."""
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class FakeEncoder:
    """Deterministic hash embeddings for synthetic retrieval tests only."""
    identity = {"model_id": "fixture/hash-encoder", "revision": "fixture-v1"}

    def offsets(self, text):
        """Return whitespace-token character spans for fixture chunking."""
        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def encode(self, texts, query=False):
        """Hash fixture word counts into normalized 64-dimensional vectors."""
        vectors = np.zeros((len(texts), 64), dtype="float32")
        for i, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                value = hashlib.sha256(token.encode()).digest()
                vectors[i, int.from_bytes(value[:4], "little") % 64] += 1
        return normalize_vectors(vectors)


class FrozenEncoder:
    """A verified local SentenceTransformer used in evaluation mode without weight updates."""
    def __init__(self, config):
        """Verify the embedding snapshot and load its frozen model on the configured device."""
        require_allocation(gpu=config["device"] == "cuda")
        from sentence_transformers import SentenceTransformer

        manifest = read_json(store_root() / "manifests/embedding.json")
        if manifest["model_id"] != config["embedding_id"]:
            raise RuntimeError("Embedding ID differs from the downloaded registry")
        directory = Path(manifest["local_dir"])
        if manifest.get("status") != "downloaded" or not files_valid(directory, manifest["files"]):
            raise RuntimeError("Embedding files missing or corrupted; run download_embedding.py")
        self.model = SentenceTransformer(str(directory), device=config["device"],
                                         local_files_only=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.tokenizer = self.model.tokenizer
        if not self.tokenizer.is_fast:
            raise RuntimeError("Token-based chunking requires a tokenizer with offset mappings")
        self.batch_size = config["batch_size"]
        self.query_prefix = config["query_prefix"]
        self.identity = {"model_id": manifest["model_id"], "revision": manifest["revision"],
                         "files_hash": digest(manifest["files"]),
                         "query_prefix": self.query_prefix, "device": config["device"],
                         "sentence_transformers_version": importlib.metadata.version("sentence-transformers")}

    def offsets(self, text):
        """Return real tokenizer character spans without truncation or special tokens."""
        return self.tokenizer(text, add_special_tokens=False, truncation=False,
                              return_offsets_mapping=True)["offset_mapping"]

    def encode(self, texts, query=False):
        """Encode texts, adding the configured prefix only for queries, then normalize rows."""
        if query:
            texts = [self.query_prefix + text for text in texts]
        return normalize_vectors(self.model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        ))


def make_encoder(config):
    """Select the synthetic hash encoder or verified frozen embedding model."""
    return FakeEncoder() if config["backend"] == "fake" else FrozenEncoder(config)


def make_chunks(documents, encoder, chunk_tokens=384, overlap=50):
    """Create stable overlapping token windows for statement and proof text separately."""
    if not 0 <= overlap < chunk_tokens:
        raise ValueError("Chunk overlap must be between zero and chunk_tokens - 1")
    chunks = []
    for document in documents:
        title = document.get("title") or "Untitled"
        categories = document.get("categories") or []
        if isinstance(categories, str):
            categories = [categories]
        for kind in ("statement", "proof"):
            text = document.get(kind) or ""
            if not text:
                continue
            prefix = f"TITLE: {title}\nCATEGORIES: {', '.join(map(str, categories))}\nTYPE: {kind}\n"
            capacity = chunk_tokens - len(encoder.offsets(prefix)) - 2
            if capacity <= overlap:
                raise ValueError("Chunk prefix is too long; increase chunk_tokens or shorten metadata")
            offsets = encoder.offsets(text)
            for start in range(0, len(offsets), capacity - overlap):
                window = offsets[start:start + capacity]
                body = text[window[0][0]:window[-1][1]]
                chunk = {"document_id": document["document_id"], "type": kind,
                         "title": title, "url": document.get("url"),
                         "source": document["source"],
                         "source_revision": document["source_revision"],
                         "token_start": start, "text": prefix + body}
                chunk["chunk_id"] = digest(chunk)
                chunks.append(chunk)
                if start + capacity >= len(offsets):
                    break
    if not chunks:
        raise ValueError("No nonempty corpus chunks")
    return chunks


def build_index(config):
    """Embed prepared ProofWiki chunks and save an index with corpus/config/file hashes."""
    with exclusive_lock(project_path(config["retrieval"]["index_dir"]) / ".index.lock"):
        return _build_index(config)


def _build_index(config):
    retrieval = config["retrieval"]
    fixture = retrieval["backend"] == "fake"
    source = PROJECT_ROOT / ("tests/fixtures/documents.jsonl" if fixture else
                             "data/processed/proofwiki.jsonl")
    documents = read_jsonl(source)
    expected_source = "fixture" if fixture else "avewright/proofwiki-math"
    if any(d["source"] != expected_source for d in documents):
        raise RuntimeError("Index corpus contains a source other than the designated ProofWiki corpus")
    encoder = make_encoder(retrieval)
    max_length = getattr(getattr(encoder, "model", None), "max_seq_length", None)
    if max_length and retrieval["chunk_tokens"] + 2 > max_length:
        raise ValueError("Chunk size exceeds embedding encoder maximum input length")
    layout = retrieval.get("layout", "legacy")
    if layout == "theorems":
        from .retrieval_methods import theorem_chunks
        chunks, proofs = theorem_chunks(documents, encoder, retrieval.get("proof_tokens", 350),
                                       retrieval.get("proof_overlap", 50))
    elif layout == "legacy":
        chunks = make_chunks(documents, encoder, retrieval["chunk_tokens"], retrieval["chunk_overlap"])
    else:
        raise ValueError(f"Unknown ProofWiki index layout: {layout}")
    directory = project_path(retrieval["index_dir"])
    build_identity = {"corpus_sha256": file_hash(source), "encoder": encoder.identity,
                      "chunk_tokens": retrieval["chunk_tokens"],
                      "chunk_overlap": retrieval["chunk_overlap"],
                      "chunks_hash": digest(chunks), "backend": retrieval["backend"]}
    if layout == "theorems":
        build_identity.update(layout=layout, proof_tokens=retrieval.get("proof_tokens", 350),
                              proof_overlap=retrieval.get("proof_overlap", 50),
                              proofs_hash=digest(proofs))
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        existing = read_json(manifest_path)
        if existing["build_identity"] != build_identity:
            raise RuntimeError("Index configuration changed. Select a new retrieval.index_dir")
        # Verify all old bytes rather than silently replacing an existing index.
        for filename, checksum in existing["files"].items():
            if file_hash(directory / filename) != checksum:
                raise RuntimeError("Existing index failed checksum verification")
        return existing
    vectors = encoder.encode([chunk["text"] for chunk in chunks])
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / "chunks.jsonl", chunks)
    if layout == "theorems":
        write_jsonl(directory / "proofs.jsonl", proofs)
    if fixture:
        np.save(directory / "vectors.npy", vectors, allow_pickle=False)
        filename, library_version = "vectors.npy", np.__version__
    else:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(directory / "index.faiss"))
        filename, library_version = "index.faiss", faiss.__version__
    files = ["chunks.jsonl", filename]
    if layout == "theorems":
        files.append("proofs.jsonl")
    manifest = {"build_identity": build_identity, "chunk_count": len(chunks),
                "dimension": int(vectors.shape[1]), "index_library_version": library_version,
                "files": {name: file_hash(directory / name) for name in files}}
    manifest["index_hash"] = digest(manifest)
    write_json(manifest_path, manifest)
    return manifest


class Retriever:
    """A verified local chunk index and matching encoder for nearest-passage lookup."""
    def __init__(self, config, load_dense=True):
        """Verify the index manifest, file checksums, backend, and encoder identity."""
        self.config = config
        directory = project_path(config["index_dir"])
        self.manifest = read_json(directory / "manifest.json")
        payload = {k: v for k, v in self.manifest.items() if k != "index_hash"}
        if digest(payload) != self.manifest["index_hash"]:
            raise RuntimeError("Index manifest hash mismatch")
        if config["backend"] != self.manifest["build_identity"]["backend"]:
            raise RuntimeError("Requested retrieval backend differs from saved index")
        for filename, checksum in self.manifest["files"].items():
            if file_hash(directory / filename) != checksum:
                raise RuntimeError(f"Index file checksum mismatch: {filename}")
        build = self.manifest["build_identity"]
        if config.get("layout", "legacy") != build.get("layout", "legacy"):
            raise RuntimeError("Requested retrieval layout differs from saved index")
        self.encoder = make_encoder(config) if load_dense else None
        if self.encoder:
            # The same normalized index can be queried on a different device.
            runtime = {k: v for k, v in self.encoder.identity.items() if k != "device"}
            indexed = {k: v for k, v in build["encoder"].items() if k != "device"}
            if runtime != indexed:
                raise RuntimeError("Runtime encoder differs from index encoder")
        self.chunks = read_jsonl(directory / "chunks.jsonl")
        if len(self.chunks) != self.manifest["chunk_count"] or \
                len({row["chunk_id"] for row in self.chunks}) != len(self.chunks):
            raise RuntimeError("Index metadata count or identifiers are invalid")
        self.index = None
        self.vectors = None
        shape = (self.manifest["chunk_count"], self.manifest["dimension"])
        if load_dense and config["backend"] == "fake":
            self.vectors = np.load(directory / "vectors.npy", allow_pickle=False)
            if self.vectors.shape != shape:
                raise RuntimeError("Fixture vector dimensions differ from index manifest")
        elif load_dense:
            import faiss
            self.index = faiss.read_index(str(directory / "index.faiss"))
            if (self.index.ntotal, self.index.d) != shape or \
                    self.index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise RuntimeError("FAISS shape or metric differs from normalized index manifest")
        self.index_hash = self.manifest["index_hash"]
        self.embedding_model_id = build["encoder"]["model_id"] if load_dense else None

    def search(self, question, top_k):
        """Return up to top_k passages with scores and separate embedding/search milliseconds."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        started = time.perf_counter()
        query = self.encoder.encode([question], query=True)
        if query.shape != (1, self.manifest["dimension"]):
            raise RuntimeError("Query embedding dimensionality differs from index")
        embedding_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        count = min(top_k, len(self.chunks))
        if self.index is None:
            scores = self.vectors @ query[0]
            ids = np.argsort(-scores, kind="stable")[:count]
            selected = [(int(i), float(scores[i])) for i in ids]
        else:
            scores, ids = self.index.search(query, count)
            selected = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        documents = [dict(self.chunks[i], score=score) for i, score in selected]
        return documents, {"embedding_ms": embedding_ms,
                           "search_ms": (time.perf_counter() - started) * 1000}
