"""Exercise the ten-question synthetic experiment and evaluation export workflow."""
from math_rag.experiment import run_experiment
from math_rag.io import read_json, read_jsonl
from math_rag.retrieval import build_index


def test_offline_ten_item_workflow(smoke_config, tmp_path, monkeypatch):
    import urllib.request
    def forbidden(*args, **kwargs):
        raise AssertionError("Fixture smoke must not use the network")
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    build_index(smoke_config)
    output = run_experiment(smoke_config, ["S0", "S1"], tmp_path / "run")
    rows = read_jsonl(output / "runtime.jsonl")
    grades = read_jsonl(output / "evaluation.jsonl")
    assert len(rows) == len(grades) == 20
    assert read_json(output / "manifest.json")["runtime_errors"] == 0
    assert all(r["measurement_mode"] == "fixture" for r in rows)
    assert all("gold_answer" not in r for r in rows)
    assert all(r["llm_total_tokens"] == r["llm_input_tokens"] + r["llm_output_tokens"] for r in rows)
    assert all("scoring_success" in r for r in grades)
    run_experiment(smoke_config, ["S0", "S1"], output, resume=True)
    assert len(read_jsonl(output / "runtime.jsonl")) == 20
