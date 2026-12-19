"""Join VLA-HIL episode results with the proxy's latency log into per-scenario summaries."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from hcluvla.utils.io import read_jsonl

# Episode-level VLA-HIL fields averaged per (scenario, task).
EPISODE_FIELDS = ("mean_rtt_ms", "p95_rtt_ms", "mean_inference_ms", "mean_action_delay_ticks",
                  "dropped_action_slots", "queue_starvation_events", "buffer_underrun_rate",
                  "holding_duration_s", "ajj", "deadline_misses", "real_time_factor", "task_progress")


def _mean(values):
    vals = [float(v) for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def load_episodes(vla_hil_dir: str | Path) -> list[dict]:
    path = Path(vla_hil_dir) / "episodes.jsonl"
    if not path.is_file():
        return []
    rows = []
    for row in read_jsonl(path):
        nested = row.pop("inference_stats", None)
        if isinstance(nested, dict):
            row = {**nested, **row}
        rows.append(row)
    return rows


def latency_summary(log_path: str | Path) -> dict:
    """Injected-latency statistics overall and per emulated hardware state."""
    path = Path(log_path)
    rows = list(read_jsonl(path)) if path.is_file() else []
    if not rows:
        return dict(requests=0)

    def stats(rs):
        emu = np.array([r["emulated_inference_ms"] for r in rs])
        inj = np.array([r["injected_ms"] for r in rs])
        return dict(requests=len(rs), emulated_inference_mean_ms=float(emu.mean()),
                    emulated_inference_p95_ms=float(np.percentile(emu, 95)),
                    injected_mean_ms=float(inj.mean()),
                    upstream_rtt_mean_ms=float(np.mean([r["upstream_rtt_ms"] for r in rs])),
                    overrun_rate=float(np.mean([r["overrun_ms"] > 0 for r in rs])))

    by_state = defaultdict(list)
    for r in rows:
        by_state[str(r["state"])].append(r)
    return dict(stats(rows), episodes=len({r["episode_id"] for r in rows}),
                by_state={k: stats(v) for k, v in sorted(by_state.items())})


def summarize_scenario(scenario_dir: str | Path, scenario_name: str) -> list[dict]:
    """One row per task: VLA-HIL outcome metrics + injected-latency statistics."""
    scenario_dir = Path(scenario_dir)
    episodes = load_episodes(scenario_dir / "vla_hil")
    lat = latency_summary(scenario_dir / "latency_log.jsonl")
    rows = []
    for task in sorted({e["task"] for e in episodes}):
        eps = [e for e in episodes if e["task"] == task]
        row = dict(scenario=scenario_name, task=task, episodes=len(eps),
                   success_rate=float(np.mean([bool(e["success"]) for e in eps])),
                   collision_rate=float(np.mean([bool(e.get("collision")) for e in eps])))
        row.update({f: _mean(e.get(f) for e in eps) for f in EPISODE_FIELDS})
        row.update(proxy_requests=lat.get("requests"), proxy_injected_mean_ms=lat.get("injected_mean_ms"),
                   proxy_overrun_rate=lat.get("overrun_rate"))
        rows.append(row)
    return rows


def write_table(rows: list[dict], path: str | Path) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
