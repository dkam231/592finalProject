"""Store reusable generations under hashes of their full input provenance.

Cache records retain original usage and generation metadata. The pipeline
marks replay separately so cached wall times are not reported as live inference.
"""
from dataclasses import asdict
import os
from pathlib import Path
import tempfile

from .io import canonical, digest, read_json


class GenerationCache:
    """Immutable on-disk generation records keyed by complete prompt/model provenance."""
    def __init__(self, directory):
        """Remember the cache directory without creating files or generating responses."""
        self.directory = Path(directory)

    def path(self, provenance):
        """Derive a cache filename from the canonical provenance digest."""
        return self.directory / (digest(provenance) + ".json")

    def get(self, provenance):
        """Return a saved generation only after checking its key and provenance."""
        path = self.path(provenance)
        if not path.exists():
            return None
        entry = read_json(path)
        if entry["provenance"] != provenance or entry["key"] != digest(provenance):
            raise RuntimeError(f"Cache provenance mismatch: {path}")
        return entry["generation"]

    def put(self, provenance, generation):
        """Publish a complete generation atomically and preserve an existing valid entry."""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(provenance)
        value = {"key": digest(provenance), "provenance": provenance,
                 "generation": asdict(generation)}
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as stream:
            temporary = stream.name
            stream.write(canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Immutable cache: another writer may have published the same key.
            try:
                os.link(temporary, path)
            except FileExistsError:
                self.get(provenance)  # Validate the existing entry; preserve it.
        finally:
            os.unlink(temporary)
