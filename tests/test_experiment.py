"""Exercise the ten-question synthetic experiment and evaluation export workflow."""
import pytest

from math_rag.experiment import run_experiment
from math_rag.io import read_json, read_jsonl
from math_rag.retrieval import build_index
from math_rag.solver import FakeMathSolver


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


def test_fail_fast_keeps_saved_rows_and_rejects_failed_resume(smoke_config, tmp_path, monkeypatch):
    class FailingSolver(FakeMathSolver):
        calls = 0

        def generate(self, prompt, settings):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("solver disconnected")
            return super().generate(prompt, settings)

    solver = FailingSolver()
    monkeypatch.setattr("math_rag.experiment.make_solver", lambda config: solver)
    smoke_config["experiment"].update(stop_on_runtime_error=True, live=True)
    output = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match="solver disconnected"):
        run_experiment(smoke_config, ["S0"], output)
    rows = read_jsonl(output / "runtime.jsonl")
    assert [row["error_message"] for row in rows] == [None, "solver disconnected"]
    assert read_json(output / "manifest.json")["status"] == "failed"
    assert solver.calls == 2

    def unexpected_solver(config):
        pytest.fail("A run with a saved runtime error started the solver")

    monkeypatch.setattr("math_rag.experiment.make_solver", unexpected_solver)
    with pytest.raises(RuntimeError, match="Saved runtime error .*solver disconnected"):
        run_experiment(smoke_config, ["S0"], output, resume=True)
    assert read_jsonl(output / "runtime.jsonl") == rows
