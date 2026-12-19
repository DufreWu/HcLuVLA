"""Provenance records so every run can be traced to exact code and software versions."""
from __future__ import annotations

import datetime as _dt
import platform
import subprocess
import sys
import uuid
from importlib import metadata
from pathlib import Path

from hcluvla.utils.io import PROJECT_ROOT


def run_id(prefix: str = "") -> str:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix + '_' if prefix else ''}{stamp}_{uuid.uuid4().hex[:6]}"


def git_state(path: str | Path) -> dict:
    """Commit hash and dirty flag of the repository containing ``path`` (None if not a repo)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        if not commit:
            return dict(commit=None, dirty=None)
        return dict(commit=commit, dirty=bool(git("status", "--porcelain", "--untracked-files=no")))
    except (OSError, subprocess.SubprocessError):
        return dict(commit=None, dirty=None)


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def manifest(**repos: str | Path) -> dict:
    """Host, interpreter and repository state; ``repos`` maps a label to a repository path."""
    return dict(
        created_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        host=dict(platform=platform.platform(), machine=platform.machine(), python=sys.version.split()[0],
                  executable=sys.executable),
        packages={n: package_version(n) for n in ("numpy", "PyYAML", "torch", "lerobot")},
        repos={"hcluvla": git_state(PROJECT_ROOT), **{k: git_state(v) for k, v in repos.items()}},
    )
