"""Hardware profiles: measured inference-latency distributions per hardware operating state.

A profile describes one device running one policy. Each *state* is an operating point of
that device (a DVFS setting, power mode, co-runner load, ...) with a latency distribution
and optional knobs/power. The same structure is produced by local profiling
(:mod:`hcluvla.hardware.profiler`) and by importing VLA-HIL Jetson measurements
(:mod:`hcluvla.hardware.vla_hil_import`), and consumed by the latency runtime.

YAML layout::

    name: jetson_orin_nx_dvfs
    device: Jetson Orin NX 16GB
    policy: smolvla
    source: {...}                        # provenance
    states:
      cpu1984_gpu918:
        knobs: {cpu_mhz: 1984.0, gpu_mhz: 918.0}
        latency_ms: {kind: empirical, samples: [...]}
        summary: {n: 60, mean: ..., p95: ...}   # derived, informational
        power_w: 9.1                     # optional
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hcluvla.utils.io import load_yaml, save_yaml


# ---------------------------------------------------------------------------- distributions
@dataclass(frozen=True)
class Distribution:
    """Non-negative latency distribution in milliseconds.

    kinds: ``constant`` (value), ``empirical`` (samples, resampled with replacement),
    ``lognormal`` (mean, std of the latency itself, not of its log).
    """

    kind: str
    value: float | None = None
    samples: tuple[float, ...] = ()
    mean: float | None = None
    std: float | None = None

    def __post_init__(self):
        if self.kind == "constant":
            if self.value is None or not math.isfinite(self.value) or self.value < 0:
                raise ValueError("constant distribution needs a finite value >= 0")
        elif self.kind == "empirical":
            if not self.samples or any(not math.isfinite(s) or s < 0 for s in self.samples):
                raise ValueError("empirical distribution needs finite samples >= 0")
        elif self.kind == "lognormal":
            if not (self.mean and self.mean > 0 and self.std is not None and self.std >= 0):
                raise ValueError("lognormal distribution needs mean > 0 and std >= 0")
        else:
            raise ValueError(f"unknown distribution kind {self.kind!r}")

    @classmethod
    def from_dict(cls, d: dict | float | int) -> "Distribution":
        if isinstance(d, (int, float)):
            return cls("constant", value=float(d))
        d = dict(d)
        kind = d.pop("kind")
        if "samples" in d:
            d["samples"] = tuple(float(x) for x in d["samples"])
        return cls(kind, **{k: (float(v) if k != "samples" else v) for k, v in d.items()})

    def to_dict(self) -> dict:
        if self.kind == "constant":
            return dict(kind="constant", value=self.value)
        if self.kind == "empirical":
            return dict(kind="empirical", samples=[round(s, 4) for s in self.samples])
        return dict(kind="lognormal", mean=self.mean, std=self.std)

    def sample(self, rng: np.random.Generator) -> float:
        if self.kind == "constant":
            return float(self.value)
        if self.kind == "empirical":
            return float(self.samples[int(rng.integers(len(self.samples)))])
        if self.std == 0:
            return float(self.mean)
        sigma2 = math.log1p((self.std / self.mean) ** 2)
        return float(rng.lognormal(math.log(self.mean) - sigma2 / 2, math.sqrt(sigma2)))

    def expected(self) -> float:
        if self.kind == "constant":
            return float(self.value)
        if self.kind == "empirical":
            return float(np.mean(self.samples))
        return float(self.mean)


def summarize(samples) -> dict:
    x = np.asarray(list(samples), dtype=np.float64)
    if x.size == 0:
        return dict(n=0)
    q = np.percentile(x, [5, 50, 95, 99])
    return dict(n=int(x.size), mean=float(x.mean()), std=float(x.std(ddof=1)) if x.size > 1 else 0.0,
                min=float(x.min()), p5=float(q[0]), p50=float(q[1]), p95=float(q[2]), p99=float(q[3]),
                max=float(x.max()))


# ---------------------------------------------------------------------------- profile
@dataclass
class HardwareState:
    latency_ms: Distribution
    knobs: dict[str, Any] = field(default_factory=dict)
    power_w: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(knobs=self.knobs, latency_ms=self.latency_ms.to_dict())
        if self.latency_ms.kind == "empirical":
            d["summary"] = summarize(self.latency_ms.samples)
        if self.power_w is not None:
            d["power_w"] = self.power_w
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HardwareState":
        return cls(latency_ms=Distribution.from_dict(d["latency_ms"]), knobs=dict(d.get("knobs") or {}),
                   power_w=d.get("power_w"), extra=dict(d.get("extra") or {}))


@dataclass
class HardwareProfile:
    name: str
    device: str
    policy: str
    states: dict[str, HardwareState]
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.states:
            raise ValueError(f"profile {self.name!r} has no states")

    def state(self, name: str) -> HardwareState:
        try:
            return self.states[name]
        except KeyError:
            raise KeyError(f"profile {self.name!r} has no state {name!r}; "
                           f"available: {sorted(self.states)}") from None

    def to_dict(self) -> dict:
        return dict(name=self.name, device=self.device, policy=self.policy, source=self.source,
                    states={k: v.to_dict() for k, v in self.states.items()})

    @classmethod
    def from_dict(cls, d: dict) -> "HardwareProfile":
        return cls(name=d["name"], device=d.get("device", "unknown"), policy=d.get("policy", "unknown"),
                   source=dict(d.get("source") or {}),
                   states={str(k): HardwareState.from_dict(v) for k, v in d["states"].items()})

    @classmethod
    def load(cls, path) -> "HardwareProfile":
        return cls.from_dict(load_yaml(path))

    def save(self, path) -> None:
        save_yaml(path, self.to_dict())

    def table(self) -> list[dict]:
        """One row per state, sorted by expected latency (for printing/reporting)."""
        rows = []
        for name, s in self.states.items():
            row = dict(state=name, **s.knobs, expected_ms=round(s.latency_ms.expected(), 2))
            if s.latency_ms.kind == "empirical":
                sm = summarize(s.latency_ms.samples)
                row.update(n=sm["n"], p50_ms=round(sm["p50"], 2), p95_ms=round(sm["p95"], 2))
            if s.power_w is not None:
                row["power_w"] = round(s.power_w, 3)
            rows.append(row)
        return sorted(rows, key=lambda r: r["expected_ms"])
