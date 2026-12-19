"""Adapter for the VLA-HIL repository (Isaac Sim Franka tasks + SmolVLA policy server).

HcLuVLA never edits VLA-HIL. It only
  * launches VLA-HIL's own entry points as subprocesses (``policy_server.py``, ``evaluate.py``),
  * imports read-only helpers from it on demand (e.g. the policy ``Engine`` for profiling),
  * reads the files those entry points write.

``PYTHONDONTWRITEBYTECODE=1`` is set for subprocesses so not even ``__pycache__`` is
written into the VLA-HIL tree.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hcluvla.utils.io import PROJECT_ROOT, load_yaml, resolve

PATHS_FILE = PROJECT_ROOT / "configs" / "paths.yaml"

# Flags of VLA-HIL ``simulator/evaluate.py`` that HcLuVLA passes through.
_EVAL_FLAGS = {"task", "episodes", "seed", "seeds", "timeout", "hold", "mode", "execute_steps", "prefetch",
               "starvation_abort_s", "experiment_id"}
_EVAL_SWITCHES = {"headless", "allow_mock", "save_preview", "no_realtime"}


@dataclass(frozen=True)
class VlaHil:
    root: Path
    sim_python: Path      # Isaac Sim environment (runs evaluate.py)
    policy_python: Path   # LeRobot environment (runs policy_server.py)

    @classmethod
    def from_config(cls, paths_file: str | Path = PATHS_FILE) -> "VlaHil":
        """Paths from ``configs/paths.yaml``; environment variables override each entry."""
        cfg = load_yaml(paths_file)
        root = os.environ.get("HCLUVLA_VLA_HIL_ROOT", cfg["vla_hil_root"])
        sim = os.environ.get("HCLUVLA_SIM_PYTHON", cfg["python"]["sim"])
        pol = os.environ.get("HCLUVLA_POLICY_PYTHON", cfg["python"]["policy"])
        return cls(resolve(root), resolve(sim, follow_symlinks=False), resolve(pol, follow_symlinks=False))

    # ----------------------------------------------------------------- checks
    @property
    def evaluate_script(self) -> Path:
        return self.root / "simulator" / "evaluate.py"

    @property
    def server_script(self) -> Path:
        return self.root / "jetson_orin_nx" / "policy_server.py"

    def check(self) -> list[str]:
        """Return a list of problems (empty if the installation looks usable)."""
        problems = []
        for p in (self.evaluate_script, self.server_script, self.root / "common" / "contract.py"):
            if not p.is_file():
                problems.append(f"missing VLA-HIL file: {p}")
        for label, py in (("sim", self.sim_python), ("policy", self.policy_python)):
            if not py.is_file():
                problems.append(f"missing {label} python: {py}")
        return problems

    # ----------------------------------------------------------------- commands
    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def server_command(self, port: int, *, model: str | Path | None = None, mock: bool = False,
                       device: str = "cuda", host: str = "127.0.0.1") -> list[str]:
        if not mock and model is None:
            raise ValueError("policy server needs a model directory unless mock=True")
        cmd = [str(self.policy_python), str(self.server_script), "--host", host, "--port", str(port)]
        if mock:
            return cmd + ["--mock"]
        return cmd + ["--model", str(resolve(model)), "--device", device]

    def evaluate_command(self, server_url: str, output: str | Path, options: dict[str, Any]) -> list[str]:
        """``evaluate.py --policy remote`` against ``server_url`` with pass-through options."""
        unknown = set(options) - _EVAL_FLAGS - _EVAL_SWITCHES
        if unknown:
            raise ValueError(f"unsupported VLA-HIL evaluate options: {sorted(unknown)}")
        cmd = [str(self.sim_python), str(self.evaluate_script), "--policy", "remote",
               "--server", server_url, "--output", str(output)]
        for key, value in options.items():
            flag = "--" + key.replace("_", "-")
            if key in _EVAL_SWITCHES:
                cmd += [flag] if value else []
            elif isinstance(value, (list, tuple)):
                cmd += [flag, *map(str, value)]
            elif value is not None:
                cmd += [flag, str(value)]
        return cmd

    # ----------------------------------------------------------------- imports
    def import_module(self, name: str):
        """Import a VLA-HIL module (e.g. ``jetson_orin_nx.policy_server``) without copying it."""
        root = str(self.root)
        if root not in sys.path:
            sys.path.insert(0, root)
        sys.dont_write_bytecode = True
        return importlib.import_module(name)
