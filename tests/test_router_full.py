"""Check how the full router study chooses the solver code and parallel slots."""
import json

import pytest

from math_rag import router_full


def test_solver_environment_defaults_to_the_frozen_sweep_source(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_PARALLEL", raising=False)
    monkeypatch.setattr(router_full, "SOURCE", tmp_path / "sweep")
    (tmp_path / "sweep/src/math_rag").mkdir(parents=True)
    env = router_full._solver_environment(tmp_path / "study")
    assert env["PYTHONPATH"] == str(tmp_path / "sweep/src")
    assert "LLAMA_PARALLEL" not in env


def test_solver_json_selects_source_and_slots(tmp_path):
    study = tmp_path / "study"
    (study / "parallel-source/src/math_rag").mkdir(parents=True)
    (study / "solver.json").write_text(json.dumps({"source": "parallel-source/src", "parallel_slots": 8}))
    env = router_full._solver_environment(study)
    assert env["PYTHONPATH"] == str(study / "parallel-source/src")
    assert env["LLAMA_PARALLEL"] == "8"


@pytest.mark.parametrize("options, message", [
    ({"slots": 8}, "Unknown solver.json"),
    ({"source": "missing/src"}, "No math_rag package"),
])
def test_solver_json_rejects_unknown_settings_and_missing_source(tmp_path, options, message):
    (tmp_path / "solver.json").write_text(json.dumps(options))
    with pytest.raises(ValueError, match=message):
        router_full._solver_environment(tmp_path)
