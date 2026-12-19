"""Small file and path helpers shared by every module."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str | os.PathLike, base: str | os.PathLike | None = None, follow_symlinks: bool = True) -> Path:
    """Expand ``~`` and resolve a relative path against ``base`` (default: project root).

    Use ``follow_symlinks=False`` for interpreters: a venv's ``bin/python`` symlink must be kept.
    """
    p = Path(os.path.expanduser(str(path)))
    if not p.is_absolute():
        p = Path(base or PROJECT_ROOT) / p
    return p.resolve() if follow_symlinks else Path(os.path.normpath(p))


def _default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_yaml(path: str | os.PathLike) -> Any:
    with open(path) as f:
        return yaml.safe_load(f)


def save_yaml(path: str | os.PathLike, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Round-trip through JSON so numpy scalars/arrays and Paths become plain types.
    plain = json.loads(json.dumps(value, default=_default))
    with open(path, "w") as f:
        yaml.safe_dump(plain, f, sort_keys=False, width=120)


def save_json(path: str | os.PathLike, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=_default) + "\n")


def append_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> None:
    with open(path, "a") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, default=_default) + "\n")


def read_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
