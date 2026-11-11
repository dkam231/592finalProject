"""Check synthetic index round trips and generation-cache provenance validation."""
import pytest

from math_rag.instrumentation import GenerationCache
from math_rag.io import read_json, write_json
from math_rag.retrieval import Retriever, build_index
from math_rag.schemas import GenerationRecord


def test_index_roundtrip(smoke_config):
    manifest = build_index(smoke_config)
    first = Retriever(smoke_config["retrieval"]).search("integer addition", 4)[0]
    second = Retriever(smoke_config["retrieval"]).search("integer addition", 4)[0]
    assert manifest["chunk_count"] >= 2
    assert [d["chunk_id"] for d in first] == [d["chunk_id"] for d in second]
    assert [d["score"] for d in first] == [d["score"] for d in second]
    assert all(d["source"] == "fixture" for d in first)


def test_cache_integrity_and_config_separation(tmp_path):
    cache = GenerationCache(tmp_path)
    provenance = {"model": "one", "prompt_hash": "abc"}
    generation = GenerationRecord("FINAL_ANSWER: 2", 10, 3, 1.0, "stop")
    cache.put(provenance, generation)
    assert cache.get(provenance)["raw_text"] == generation.raw_text
    assert cache.get(dict(provenance, model="two")) is None
    path = cache.path(provenance)
    bad = read_json(path)
    bad["provenance"]["model"] = "tampered"
    write_json(path, bad)
    with pytest.raises(RuntimeError, match="provenance"):
        cache.get(provenance)
