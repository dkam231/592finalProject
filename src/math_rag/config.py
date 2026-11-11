"""Load inherited YAML settings and resolve paths relative to the project.

An experiment file can override selected values from its ``extends`` file;
settings that it does not mention retain their parent values.
"""
from copy import deepcopy
import os
from pathlib import Path
import yaml

PROJECT_ROOT = Path(os.environ.get("LLM_PROJECT", Path(__file__).resolve().parents[2])).expanduser().resolve()


def project_path(value):
    """Expand ~ and resolve relative paths against the project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def merge(base, overrides):
    """Recursively copy and merge override dictionaries without mutating either input."""
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path):
    """Read YAML and recursively merge its optional extends configuration."""
    path = project_path(path).resolve()
    config = yaml.safe_load(path.read_text()) or {}
    parent = config.pop("extends", None)
    if parent:
        config = merge(load_config(path.parent / parent), config)
    return config
