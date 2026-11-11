"""Check pinned download reuse and corruption handling with mocked network calls."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from math_rag import download
from math_rag.io import read_json


def test_pinned_resumable_download_reuse_and_corruption(tmp_path, monkeypatch):
    calls = []
    revision = "a" * 40
    class API:
        def dataset_info(self, repo_id):
            calls.append(("metadata", repo_id))
            return SimpleNamespace(sha=revision)

        def list_repo_files(self, repo_id, **kwargs):
            assert kwargs["revision"] == revision
            return ["data/train.parquet", "README.md", "unrelated.bin"]

    def snapshot(repo_id, **kwargs):
        calls.append(("download", repo_id))
        assert kwargs["revision"] == revision
        assert "unrelated.bin" not in kwargs["allow_patterns"]
        for filename in kwargs["allow_patterns"]:
            path = Path(kwargs["local_dir"]) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic downloader test bytes")

    monkeypatch.setattr(download, "PROJECT_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=API, snapshot_download=snapshot))
    config = {"data": {"sources": {"fixture": "fixture/repository"}}}
    first = download.download_datasets(config)
    assert first["fixture"]["revision"] == revision
    before = len(calls)
    download.download_datasets(config)
    assert len(calls) == before
    corrupted = Path(first["fixture"]["local_dir"]) / "data/train.parquet"
    corrupted.write_text("corrupted")
    with pytest.raises(RuntimeError, match="Downloads failed"):
        download.download_datasets(config)
    assert corrupted.read_text() == "corrupted"
    assert len(calls) == before


def test_metadata_failure_can_be_retried(tmp_path, monkeypatch):
    attempts = []
    class API:
        def dataset_info(self, repo_id):
            attempts.append(repo_id)
            raise ConnectionError("synthetic network unavailable")

    monkeypatch.setattr(download, "PROJECT_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=API, snapshot_download=lambda *args, **kwargs: None))
    config = {"data": {"sources": {"fixture": "fixture/repository"}}}
    for _ in range(2):
        with pytest.raises(RuntimeError):
            download.download_datasets(config)
    assert len(attempts) == 2
    manifest = read_json(tmp_path / "data/manifests/downloads.json")
    assert manifest["fixture"]["dataset_id"] == "fixture/repository"
    assert manifest["fixture"]["status"] == "failed"
