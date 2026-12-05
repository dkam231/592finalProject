"""Exercise the ten-question synthetic experiment and evaluation export workflow."""
import time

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


class _ConcurrentFakeSolver(FakeMathSolver):
    """Fake solver that serves several requests at once and records the peak."""
    def __init__(self, slots, fail_on=None):
        import threading
        self.parallel_slots = slots
        self.fail_on = fail_on
        self.active = self.peak = self.calls = 0
        self.lock = threading.Lock()

    def generate(self, prompt, settings):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            call = self.calls
        try:
            time.sleep(0.02)
            if call == self.fail_on:
                raise RuntimeError("solver disconnected")
            return super().generate(prompt, settings)
        finally:
            with self.lock:
                self.active -= 1


def _answers(output):
    return {(r["example_id"], r["system"]): (r["parsed_answer"], r["retrieved_chunk_ids"])
            for r in read_jsonl(output / "runtime.jsonl")}


def test_parallel_slots_give_the_same_answers_as_one_slot(smoke_config, tmp_path, monkeypatch):
    build_index(smoke_config)
    sequential = run_experiment(smoke_config, ["S0", "S1"], tmp_path / "sequential")
    solver = _ConcurrentFakeSolver(slots=4)
    monkeypatch.setattr("math_rag.experiment.make_solver", lambda config: solver)
    smoke_config["experiment"]["cache_dir"] = str(tmp_path / "parallel-cache")
    parallel = run_experiment(smoke_config, ["S0", "S1"], tmp_path / "parallel")
    assert solver.peak > 1
    assert _answers(parallel) == _answers(sequential)
    assert len(read_jsonl(parallel / "evaluation.jsonl")) == 20
    manifest = read_json(parallel / "manifest.json")
    assert (manifest["status"], manifest["runtime_errors"]) == ("completed", 0)
    assert manifest["sessions"][-1]["parallel_slots"] == 4
    assert read_json(parallel / "backend.json")["parallel_slots"] == 4


def test_parallel_run_stops_on_a_runtime_error(smoke_config, tmp_path, monkeypatch):
    solver = _ConcurrentFakeSolver(slots=3, fail_on=2)
    monkeypatch.setattr("math_rag.experiment.make_solver", lambda config: solver)
    smoke_config["experiment"].update(stop_on_runtime_error=True, live=True)
    output = tmp_path / "failed-parallel"
    with pytest.raises(RuntimeError, match="solver disconnected"):
        run_experiment(smoke_config, ["S0"], output)
    rows = read_jsonl(output / "runtime.jsonl")
    assert "solver disconnected" in [row["error_message"] for row in rows]
    assert len(rows) < 10
    assert read_json(output / "manifest.json")["status"] == "failed"


def test_parallel_run_starts_nothing_after_the_budget(smoke_config, tmp_path, monkeypatch):
    solver = _ConcurrentFakeSolver(slots=4)
    monkeypatch.setattr("math_rag.experiment.make_solver", lambda config: solver)
    output = run_experiment(smoke_config, ["S0"], tmp_path / "budget", time_budget_minutes=1e-9)
    assert solver.calls == 0
    assert read_json(output / "manifest.json")["status"] == "partial"


@pytest.mark.parametrize("value, expected", [(None, 1), ("1", 1), ("8", 8), (" 4 ", 4)])
def test_parallel_slots_reads_llama_parallel(monkeypatch, value, expected):
    from math_rag.solver import parallel_slots
    if value is None:
        monkeypatch.delenv("LLAMA_PARALLEL", raising=False)
    else:
        monkeypatch.setenv("LLAMA_PARALLEL", value)
    assert parallel_slots() == expected


@pytest.mark.parametrize("value", ["0", "-2", "two", "65", ""])
def test_parallel_slots_rejects_bad_values(monkeypatch, value):
    from math_rag.solver import parallel_slots
    monkeypatch.setenv("LLAMA_PARALLEL", value)
    with pytest.raises(ValueError, match="LLAMA_PARALLEL"):
        parallel_slots()
