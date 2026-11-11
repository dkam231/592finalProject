"""Register and verify existing shared GGUF model checkpoints.

Record the repository revision, file size, quantization, and SHA-256 digest
without downloading weights or modifying the checkpoint files.
"""
import os
from pathlib import Path
import re

from .io import file_hash, read_json, write_json

MODELS = {
    "qwen": ("Qwen3.5-4B", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
    "llama": ("Llama-3.2-3B-Instruct", "unsloth/Llama-3.2-3B-Instruct-GGUF",
              "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
    "phi": ("Phi-4-mini-reasoning", "unsloth/Phi-4-mini-reasoning-GGUF",
            "Phi-4-mini-reasoning-Q4_K_M.gguf"),
}


def store_root(value=None):
    """Resolve an explicit model store, MODEL_STORE_ROOT, or the default ~/models."""
    return Path(value or os.environ.get("MODEL_STORE_ROOT", "~/models")).expanduser().resolve()


def get_model_path(name, model_store_root=None):
    """Return the expected shared GGUF path for qwen, llama, or phi."""
    root = store_root(model_store_root)
    folder, _, filename = MODELS[name]
    return root / "llm" / folder / filename


def register_models(names=None, revision=None):
    """Validate GGUF headers, revision metadata, sizes, and hashes; save registry entries."""
    root = store_root()
    manifest_path = root / "manifests/models.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    if revision and (not names or len(names) != 1):
        raise ValueError("An explicit revision requires exactly one --model")
    for name in names or MODELS:
        folder, repo, filename = MODELS[name]
        path = get_model_path(name, root)
        if not path.is_file() or path.stat().st_size < 100_000_000:
            raise RuntimeError(f"Missing or implausibly small checkpoint: {path}")
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise RuntimeError(f"Not a GGUF checkpoint: {path}")
        old = manifest.get(name, {})
        metadata = path.parent / ".cache/huggingface/download" / (filename + ".metadata")
        lines = metadata.read_text().splitlines() if metadata.is_file() else []
        pinned = revision or old.get("revision") or (lines[0] if lines else None)
        expected = old.get("expected_sha256") or old.get("sha256")
        if not expected and len(lines) > 1 and re.fullmatch(r"[a-f0-9]{64}", lines[1]):
            expected = lines[1]
        if not pinned or not re.fullmatch(r"[a-f0-9]{40}", pinned):
            raise RuntimeError(f"{name}: missing repository commit. Supply --model {name} "
                               "--revision COMMIT_SHA after checking the source.")
        actual = file_hash(path)
        if expected and actual != expected:
            raise RuntimeError(f"{name}: checkpoint checksum mismatch; file left untouched")
        if old and old.get("revision") != pinned:
            raise RuntimeError("Refusing to replace an existing registry revision")
        manifest[name] = {
            "model_name": folder, "repo_id": repo, "revision": pinned,
            "filename": filename, "local_path": str(path), "quantization": "Q4_K_M",
            "size_bytes": path.stat().st_size, "sha256": actual,
            "expected_sha256": expected or actual,
            "checksum_provenance": "prior_registry_or_hub_metadata" if expected else "local_file_only",
            "status": "verified",
        }
        write_json(manifest_path, manifest)
        print(f"{name}: {path} sha256={actual}", flush=True)
    return manifest


def verified_entry(name):
    """Recheck the registered checkpoint bytes before allowing a real solver to load it."""
    root = store_root()
    manifest = read_json(root / "manifests/models.json")
    entry = manifest[name]
    path = get_model_path(name, root)
    if entry.get("status") != "verified" or entry["local_path"] != str(path):
        raise RuntimeError("Model registry is unverified or points to another store")
    if path.stat().st_size != entry["size_bytes"] or file_hash(path) != entry["sha256"]:
        raise RuntimeError("Local checkpoint differs from its registered checksum")
    return entry
