"""Latency scenarios: which hardware state is active when, and how much delay to inject.

A *scenario* combines
  * a hardware profile (latency distribution per operating state),
  * a resource process that switches the active state over episode time
    (``static`` | ``markov`` | ``schedule``),
  * an optional network-delay distribution, and
  * an injection mode:
      ``passthrough`` -- inject nothing (baseline, host hardware as is; network still applies),
      ``additive``    -- add the sampled compute latency on top of the upstream server's time,
      ``target``      -- pad the upstream time up to the sampled latency, i.e. emulate a slower
                         device on a faster host (overruns are logged when the host is slower).

Everything is deterministic given (scenario seed, episode key, request index, episode time),
so the same episode sees the same latency trace under every policy being compared.

Scenario YAML::

    name: jetson_dvfs_markov
    mode: target
    profile: configs/hardware/jetson_orin_nx_dvfs.yaml
    latency_scale: 1.0             # optional multiplier on sampled compute latency
    network_ms: {kind: constant, value: 5}   # optional
    seed: 0
    process:
      type: markov                 # static | markov | schedule
      states: [cpu1984_gpu918, cpu729.6_gpu408]   # or "all"
      initial: cpu1984_gpu918      # optional; default uniform over states
      mean_dwell_s: 4.0
      # schedule: [{t: 0, state: A}, {t: 6, state: B}]   (type: schedule)
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hcluvla.hardware.profile import Distribution, HardwareProfile
from hcluvla.utils.io import load_yaml, resolve

MODES = ("passthrough", "additive", "target")


@dataclass(frozen=True)
class ResourceProcess:
    kind: str
    states: tuple[str, ...]
    initial: str | None = None
    mean_dwell_s: float = 5.0
    schedule: tuple[tuple[float, str], ...] = ()

    def __post_init__(self):
        if self.kind not in ("static", "markov", "schedule"):
            raise ValueError(f"unknown process type {self.kind!r}")
        if self.kind == "schedule":
            if not self.schedule or self.schedule[0][0] != 0:
                raise ValueError("schedule must start at t=0")
            if any(b[0] <= a[0] for a, b in zip(self.schedule, self.schedule[1:])):
                raise ValueError("schedule times must be strictly increasing")
        elif not self.states:
            raise ValueError("process needs at least one state")
        if self.initial is not None and self.initial not in self.states:
            raise ValueError(f"initial state {self.initial!r} not in {self.states}")
        if self.kind == "markov" and self.mean_dwell_s <= 0:
            raise ValueError("mean_dwell_s must be positive")

    @classmethod
    def from_dict(cls, d: dict, profile: HardwareProfile) -> "ResourceProcess":
        kind = d.get("type", "static")
        if kind == "schedule":
            sched = tuple((float(x["t"]), str(x["state"])) for x in d["schedule"])
            states = tuple(dict.fromkeys(s for _, s in sched))
        else:
            states = d.get("states", "all")
            states = tuple(profile.states) if states == "all" else tuple(str(s) for s in states)
            sched = ()
        for s in states:
            profile.state(s)  # raises with the list of valid names
        return cls(kind, states, d.get("initial"), float(d.get("mean_dwell_s", 5.0)), sched)

    def realize(self, rng: np.random.Generator) -> "StateTrajectory":
        if self.kind == "schedule":
            return StateTrajectory([t for t, _ in self.schedule], [s for _, s in self.schedule])
        first = self.initial or self.states[int(rng.integers(len(self.states)))]
        traj = StateTrajectory([0.0], [first])
        if self.kind == "markov" and len(self.states) > 1:
            traj.extender = (rng, self)
        return traj


@dataclass
class StateTrajectory:
    """Piecewise-constant state over episode time; Markov trajectories extend lazily."""

    times: list[float]
    states: list[str]
    extender: tuple | None = None

    def state_at(self, t: float) -> str:
        if t < 0:
            raise ValueError("t must be >= 0")
        while self.extender is not None and self.times[-1] <= t:
            rng, proc = self.extender
            nxt = [s for s in proc.states if s != self.states[-1]]
            self.times.append(self.times[-1] + float(rng.exponential(proc.mean_dwell_s)))
            self.states.append(nxt[int(rng.integers(len(nxt)))])
        return self.states[bisect.bisect_right(self.times, t) - 1]


@dataclass(frozen=True)
class LatencySample:
    state: str | None
    compute_ms: float
    network_ms: float


def injected_delay_ms(mode: str, sample: LatencySample, upstream_ms: float) -> tuple[float, float]:
    """Return (delay to inject, overrun) in ms for one request.

    ``upstream_ms`` is the time the real upstream server took (measured at the proxy).
    ``overrun`` > 0 only in ``target`` mode, when the host was already slower than the
    emulated device and the target latency could not be met.
    """
    if mode == "passthrough":
        return sample.network_ms, 0.0
    if mode == "additive":
        return sample.compute_ms + sample.network_ms, 0.0
    if mode == "target":
        return max(0.0, sample.compute_ms - upstream_ms) + sample.network_ms, max(0.0, upstream_ms - sample.compute_ms)
    raise ValueError(f"unknown mode {mode!r}")


def emulated_inference_ms(mode: str, sample: LatencySample, upstream_inference_ms: float) -> float:
    """Inference time to report to the client: what the emulated device would have spent."""
    if mode == "target":
        return max(sample.compute_ms, upstream_inference_ms)
    if mode == "additive":
        return upstream_inference_ms + sample.compute_ms
    return upstream_inference_ms


@dataclass
class LatencyScenario:
    name: str
    mode: str = "passthrough"
    profile: HardwareProfile | None = None
    process: ResourceProcess | None = None
    network: Distribution | None = None
    latency_scale: float = 1.0
    seed: int = 0
    source: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.mode != "passthrough" and (self.profile is None or self.process is None):
            raise ValueError(f"mode {self.mode!r} needs a profile and a process")
        if self.latency_scale <= 0:
            raise ValueError("latency_scale must be positive")

    @classmethod
    def load(cls, path: str | Path) -> "LatencyScenario":
        path = resolve(path)
        d = load_yaml(path)
        profile = HardwareProfile.load(resolve(d["profile"])) if d.get("profile") else None
        process = ResourceProcess.from_dict(d.get("process") or {}, profile) if profile else None
        network = Distribution.from_dict(d["network_ms"]) if d.get("network_ms") is not None else None
        return cls(name=d.get("name", path.stem), mode=d.get("mode", "passthrough"), profile=profile,
                   process=process, network=network, latency_scale=float(d.get("latency_scale", 1.0)),
                   seed=int(d.get("seed", 0)), source=dict(path=str(path), config=d))

    def describe(self) -> dict:
        return dict(name=self.name, mode=self.mode, seed=self.seed, latency_scale=self.latency_scale,
                    profile=self.profile.name if self.profile else None,
                    process=None if self.process is None else dict(
                        type=self.process.kind, states=list(self.process.states), initial=self.process.initial,
                        mean_dwell_s=self.process.mean_dwell_s if self.process.kind == "markov" else None),
                    network_ms=self.network.to_dict() if self.network else None)

    def episode(self, key: int) -> "EpisodeLatency":
        return EpisodeLatency(self, int(key))


class EpisodeLatency:
    """Per-episode realisation: a state trajectory plus per-request latency draws."""

    def __init__(self, scenario: LatencyScenario, key: int):
        self.scenario, self.key = scenario, key
        self.trajectory = (scenario.process.realize(np.random.default_rng([scenario.seed, key, 0]))
                           if scenario.process else None)

    def sample(self, request_index: int, t_s: float) -> LatencySample:
        sc = self.scenario
        rng = np.random.default_rng([sc.seed, self.key, 1, int(request_index)])
        network = sc.network.sample(rng) if sc.network else 0.0
        if self.trajectory is None:
            return LatencySample(None, 0.0, network)
        state = self.trajectory.state_at(max(0.0, t_s))
        compute = sc.profile.state(state).latency_ms.sample(rng) * sc.latency_scale
        return LatencySample(state, compute, network)
