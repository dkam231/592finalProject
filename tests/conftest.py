"""Shared synthetic questions and temporary index/cache settings for tests."""
import pytest

from math_rag.config import PROJECT_ROOT, load_config
from math_rag.data import load_problems


@pytest.fixture
def smoke_config(tmp_path):
    """Copy fixture settings and isolate mutable index/cache files in a temporary test directory."""
    config = load_config("configs/smoke.yaml")
    config["retrieval"]["index_dir"] = str(tmp_path / "index")
    config["experiment"]["cache_dir"] = str(tmp_path / "cache")
    return config


@pytest.fixture
def fixture_problems():
    """Load the ten synthetic addition questions used for plumbing tests."""
    return load_problems(PROJECT_ROOT / "tests/fixtures/problems.jsonl")
