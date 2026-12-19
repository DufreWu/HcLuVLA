"""Build hardware profiles from measurements already recorded by VLA-HIL (read-only).

Two sources exist in a VLA-HIL checkout:

* ``jetson_orin_nx/benchmark/results/inferences.csv`` -- open-loop DVFS benchmark: model
  forward-pass time and power per (CPU, GPU) frequency pair (``benchmark_dvfs.py``).
* ``<eval>/inference_requests.csv`` -- closed-loop DVFS evaluation: per-request server
  inference time and communication time measured inside the Isaac Sim loop.

Both describe the deployed Franka SmolVLA (``nx_multitask_v2``) on a Jetson Orin NX 16GB.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from hcluvla.hardware.profile import Distribution, HardwareProfile, HardwareState

DEVICE = "Jetson Orin NX 16GB"


def _fmt(mhz: float) -> str:
    return f"{mhz:g}"


def _float(value: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return math.nan
    return v


def from_dvfs_benchmark(csv_path: str | Path, name: str = "jetson_orin_nx_dvfs") -> HardwareProfile:
    """Open-loop forward-pass latency per DVFS pair; only rows with validated frequencies."""
    groups: dict[str, dict] = defaultdict(lambda: dict(lat=[], power=[], tasks=set()))
    knobs: dict[str, dict] = {}
    model = None
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row.get("frequency_valid", "True") != "True":
                continue
            cpu, gpu = _float(row["actual_cpu_mhz"]), _float(row["actual_gpu_mhz"])
            key = f"cpu{_fmt(cpu)}_gpu{_fmt(gpu)}"
            lat, power = _float(row["inference_ms"]), _float(row.get("power_w"))
            if not math.isfinite(lat):
                continue
            g = groups[key]
            g["lat"].append(lat)
            if math.isfinite(power):
                g["power"].append(power)
            g["tasks"].add(row.get("task_name"))
            knobs[key] = dict(cpu_mhz=cpu, gpu_mhz=gpu)
            model = row.get("model_name") or model
    if not groups:
        raise ValueError(f"no valid rows in {csv_path}")
    states = {k: HardwareState(latency_ms=Distribution("empirical", samples=tuple(g["lat"])),
                               knobs=knobs[k],
                               power_w=float(np.mean(g["power"])) if g["power"] else None,
                               extra=dict(tasks=sorted(t for t in g["tasks"] if t)))
              for k, g in sorted(groups.items(), key=lambda kv: (knobs[kv[0]]["cpu_mhz"], knobs[kv[0]]["gpu_mhz"]))}
    return HardwareProfile(name=name, device=DEVICE, policy=f"smolvla ({model})", states=states,
                           source=dict(type="vla_hil_dvfs_benchmark", path=str(Path(csv_path).resolve()),
                                       latency="model forward pass (server-side, CUDA-synchronised)"))


def from_closed_loop(csv_path: str | Path, name: str = "jetson_orin_nx_closed_loop") -> HardwareProfile:
    """Closed-loop per-request latency per configuration (requests that returned a chunk).

    The state's latency is the server inference time; the measured transport overhead
    (``communication_ms`` = RTT - server inference) is kept as ``extra.network_ms`` so a
    scenario can reuse it as its network distribution.
    """
    groups: dict[str, dict] = defaultdict(lambda: dict(lat=[], net=[]))
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row.get("error"):
                continue
            lat, net = _float(row["inference_ms"]), _float(row.get("communication_ms"))
            if not math.isfinite(lat):
                continue
            g = groups[row["configuration"]]
            g["lat"].append(lat)
            if math.isfinite(net) and net >= 0:
                g["net"].append(net)
    if not groups:
        raise ValueError(f"no usable rows in {csv_path}")
    states = {}
    for key, g in sorted(groups.items()):
        knobs = {}
        if key.startswith("cpu") and "_gpu" in key:
            cpu, gpu = key[3:].split("_gpu")
            knobs = dict(cpu_mhz=float(cpu), gpu_mhz=float(gpu))
        else:
            knobs = dict(governor=key)
        extra = {}
        if g["net"]:
            extra["network_ms"] = Distribution("empirical", samples=tuple(g["net"])).to_dict()
        states[key] = HardwareState(latency_ms=Distribution("empirical", samples=tuple(g["lat"])),
                                    knobs=knobs, extra=extra)
    return HardwareProfile(name=name, device=DEVICE, policy="smolvla (nx_multitask_v2)", states=states,
                           source=dict(type="vla_hil_closed_loop", path=str(Path(csv_path).resolve()),
                                       latency="server inference_ms per closed-loop request"))
