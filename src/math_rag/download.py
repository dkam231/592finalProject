"""Explicitly download and checksum pinned dataset or embedding snapshots.

Downloads run only when these functions are called. Existing verified files
are reused, and damaged files are preserved for inspection rather than replaced.
"""
from contextlib import contextmanager
import fcntl
from fnmatch import fnmatch
import os
from pathlib import Path, PurePosixPath

from .config import PROJECT_ROOT
from .io import file_hash, read_json, write_json

DATA_PATTERNS = ("*.parquet", "*.json", "*.jsonl", "*.csv", "*.arrow")
RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANKER_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
RERANKER_FILES = ("config.json", "model.safetensors", "sentencepiece.bpe.model",
                  "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json")


@contextmanager
def download_lock(path):
    """Fail immediately if another process is downloading into the same manifest store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another download is already using this store") from error
        yield


def safe_files(files):
    """Reject repository filenames that are absolute or contain parent-directory traversal."""
    for name in files:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe repository filename: {name}")
    return files


def files_valid(directory, entries):
    """Check every recorded file's existence, byte size, and SHA-256 digest."""
    return bool(entries) and all(
        (directory / row["path"]).is_file()
        and (directory / row["path"]).stat().st_size == row["size_bytes"]
        and file_hash(directory / row["path"]) == row["sha256"]
        for row in entries
    )


def download_datasets(config, selected=None):
    """Pin requested source revisions, download supported files, and update the manifest.

    A successful existing download is reverified and reused. Failures are
    recorded so a later explicit call can resume the same revision.
    """
    from huggingface_hub import HfApi, snapshot_download

    manifest_path = PROJECT_ROOT / "data/manifests/downloads.json"
    with download_lock(manifest_path.with_suffix(".lock")):
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        errors = []
        for name, repo_id in config["data"]["sources"].items():
            if selected and name not in selected:
                continue
            entry = manifest.get(name, {})
            try:
                if entry and entry.get("dataset_id", repo_id) != repo_id:
                    raise RuntimeError("Configured repository differs from pinned manifest")
                if entry.get("status") == "downloaded":
                    directory = Path(entry["local_dir"])
                    if not files_valid(directory, entry["files"]):
                        raise RuntimeError(
                            "Existing downloaded files fail verification; preserved untouched. "
                            "Inspect the affected paths before retrying."
                        )
                    print(f"{name}: verified existing files in {directory}", flush=True)
                    continue
                if not entry.get("revision"):
                    revision = HfApi().dataset_info(repo_id).sha
                    names = safe_files(HfApi().list_repo_files(
                        repo_id, repo_type="dataset", revision=revision))
                    selected_files = [name for name in names if name == "README.md"
                                      or any(fnmatch(name, p) for p in DATA_PATTERNS)]
                    if not any(any(fnmatch(f, p) for p in DATA_PATTERNS)
                               for f in selected_files):
                        raise RuntimeError("Repository has no supported data files")
                    entry = {
                        "dataset_id": repo_id, "revision": revision,
                        "local_dir": str(PROJECT_ROOT / "data/raw" / name / revision),
                        "selected_files": selected_files, "status": "pending", "files": [],
                    }
                    manifest[name] = entry
                    write_json(manifest_path, manifest)
                print(f"Downloading {repo_id}@{entry['revision']}", flush=True)
                snapshot_download(
                    repo_id, repo_type="dataset", revision=entry["revision"],
                    local_dir=entry["local_dir"], allow_patterns=entry["selected_files"],
                    max_workers=2,
                )
                directory = Path(entry["local_dir"])
                entry["files"] = [{
                    "path": filename,
                    "size_bytes": (directory / filename).stat().st_size,
                    "sha256": file_hash(directory / filename),
                } for filename in entry["selected_files"]]
                entry.update(status="downloaded", error=None)
                print(f"{name}: downloaded and hashed {len(entry['files'])} files", flush=True)
            except Exception as error:
                errors.append(name)
                # Preserve verified status if an existing file is damaged.
                if entry.get("status") != "downloaded":
                    entry["status"] = "failed"
                entry.setdefault("dataset_id", repo_id)
                entry["error"] = str(error)
                manifest[name] = entry
                print(f"{name}: FAILED: {error}", flush=True)
            write_json(manifest_path, manifest)
        if errors:
            raise RuntimeError(f"Downloads failed: {errors}. Inspect {manifest_path}")
    return manifest


def download_embedding():
    """Explicitly fetch the frozen BGE snapshot and save its revision/file checksums."""
    from huggingface_hub import HfApi, snapshot_download

    root = Path(os.environ.get("MODEL_STORE_ROOT", "~/models")).expanduser().resolve()
    manifest_path = root / "manifests/embedding.json"
    with download_lock(root / "manifests/embedding.lock"):
        entry = read_json(manifest_path) if manifest_path.exists() else {}
        if entry.get("status") == "downloaded":
            if not files_valid(Path(entry["local_dir"]), entry["files"]):
                raise RuntimeError("Existing embedding files fail checksum verification")
            print(f"Embedding already verified: {entry['local_dir']}")
            return entry
        if not entry:
            repo_id = "BAAI/bge-small-en-v1.5"
            revision = HfApi().model_info(repo_id).sha
            names = safe_files(HfApi().list_repo_files(repo_id, revision=revision))
            use_safetensors = "model.safetensors" in names
            selected_files = [n for n in names
                              if not n.startswith(("onnx/", "openvino/"))
                              and (n.endswith((".json", ".txt", ".model"))
                                   or n == ("model.safetensors" if use_safetensors
                                            else "pytorch_model.bin"))]
            entry = {"model_id": repo_id, "revision": revision,
                     "local_dir": str(root / "embeddings/bge-small-en-v1.5" / revision),
                     "selected_files": selected_files, "status": "pending"}
            write_json(manifest_path, entry)
        snapshot_download(entry["model_id"], revision=entry["revision"],
                          local_dir=entry["local_dir"],
                          allow_patterns=entry["selected_files"], max_workers=2)
        directory = Path(entry["local_dir"])
        entry["files"] = [{"path": name, "size_bytes": (directory / name).stat().st_size,
                           "sha256": file_hash(directory / name)}
                          for name in entry["selected_files"]]
        entry["status"] = "downloaded"
        write_json(manifest_path, entry)
        return entry


def download_reranker(revision=None):
    """Explicitly install the frozen R4 cross-encoder and record local checksums."""
    import re

    from .registry import store_root

    root = store_root()
    manifest_path = root / "manifests/reranker.json"
    with download_lock(manifest_path.with_suffix(".lock")):
        entry = read_json(manifest_path) if manifest_path.exists() else {}
        if entry and (entry["model_id"] != RERANKER_MODEL or
                      revision is not None and revision != entry["revision"]):
            raise ValueError("Requested reranker differs from the pinned model store entry")
        if entry.get("status") == "downloaded":
            if not files_valid(Path(entry["local_dir"]), entry["files"]):
                raise RuntimeError("Existing reranker files fail checksum verification")
            return entry

        pinned = entry.get("revision") or revision or RERANKER_REVISION
        if not re.fullmatch(r"[0-9a-f]{40}", pinned):
            raise ValueError("Reranker revision must be a full Hugging Face commit SHA")
        directory = root / "rerankers" / "bge-reranker-base" / pinned
        entry = {"model_id": RERANKER_MODEL, "revision": pinned,
                 "local_dir": str(directory), "status": "pending"}
        write_json(manifest_path, entry)

        from huggingface_hub import snapshot_download

        print(f"Downloading {RERANKER_MODEL}@{pinned}", flush=True)
        snapshot_download(RERANKER_MODEL, revision=pinned, local_dir=str(directory),
                          allow_patterns=list(RERANKER_FILES), max_workers=2)
        entry["files"] = [{"path": name, "size_bytes": (directory / name).stat().st_size,
                           "sha256": file_hash(directory / name)} for name in RERANKER_FILES]
        entry["status"] = "downloaded"
        write_json(manifest_path, entry)
        return entry


def download_model(name="qwen", revision=None):
    """Download one pinned GGUF checkpoint and register its revision and checksum.

    Existing registered weights are reverified locally. Existing unregistered
    files are registered from their Hub metadata rather than overwritten.
    """
    from .registry import MODELS, get_model_path, register_models, store_root, verified_entry

    root = store_root()
    with download_lock(root / "manifests/models.lock"):
        path = get_model_path(name, root)
        manifest_path = root / "manifests/models.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        if name in manifest:
            if revision and revision != manifest[name]["revision"]:
                raise ValueError("Requested revision differs from the existing registered model")
            entry = verified_entry(name)
            print(f"{name}: verified existing checkpoint {entry['local_path']}")
            return entry
        if not path.exists():
            from huggingface_hub import HfApi, hf_hub_download

            _, repo_id, filename = MODELS[name]
            pinned = HfApi().model_info(repo_id, revision=revision).sha
            print(f"Downloading {repo_id}@{pinned}: {filename}", flush=True)
            hf_hub_download(repo_id, filename, revision=pinned, local_dir=path.parent)
            revision = pinned
        return register_models([name], revision)[name]
