"""Read, hash, and save experiment files with consistent serialization.

Whole-file writes use a temporary file and atomic replacement. Append-only
JSONL writes are flushed to disk, and a file lock prevents concurrent run writers.
"""
import dataclasses
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile


def _default(value):
    """Serialize dataclass records and filesystem paths for the JSON helpers."""
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def canonical(value):
    """Serialize JSON deterministically so equal values produce equal hash inputs."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=_default, allow_nan=False)


def digest(value):
    """Return the SHA-256 digest of a value's canonical JSON representation."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    """Hash file bytes in bounded blocks, including large model checkpoints."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_text(path, content):
    """Write UTF-8 text through a flushed temporary file and atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=path.parent, delete=False) as stream:
            temporary = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    """Atomically save readable JSON, rejecting nonfinite numeric values."""
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False,
                                default=_default, allow_nan=False) + "\n")


def read_json(path):
    """Load one JSON document from a local file."""
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    """Load nonblank JSONL lines as a list of records."""
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    """Atomically replace a JSONL file with the supplied records."""
    atomic_text(path, "".join(canonical(row) + "\n" for row in rows))


def append_jsonl(path, row):
    """Append and flush one record so completed answers survive later interruptions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(canonical(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def exclusive_lock(path):
    """Prevent simultaneous writers to one run; no polling or background work."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing this run: {path.parent}") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
