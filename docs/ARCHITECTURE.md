# HcLuVLA Architecture

HcLuVLA studies how a chunked VLA policy behaves, and how it should generate actions, when
the compute it runs on changes during execution. This document covers the code structure
and the boundaries to the two upstream projects.

## 1. Upstream dependencies (unmodified)

| Project | Role in HcLuVLA | How it is used |
|---|---|---|
| **LeRobot 0.4.3** (`lerobot[smolvla]`) | SmolVLA model (`SmolVLAPolicy`, processors) | Installed package in the policy env. `../lerobot` is a reference checkout only. |
| **VLA-HIL** (`../VLA_HIL`) | Isaac Sim 6.0 Franka grasping/pushing, closed-loop evaluator, SmolVLA HTTP policy server, Jetson DVFS measurements | Entry points run as subprocesses; modules imported read-only on demand; result files read. |

HcLuVLA never writes into either tree. Subprocesses run with `PYTHONDONTWRITEBYTECODE=1`
and with their working directory inside HcLuVLA's run folder.

All VLA-HIL knowledge (paths, CLI flags, module names) lives in one adapter,
`hcluvla/environments/vla_hil.py`. If VLA-HIL changes, only that file should need edits.

## 2. Closed-loop data flow

```
 Isaac Sim env (env_isaacsim)          HcLuVLA (any env with numpy+PyYAML)        policy env (hcluvla)
 ┌──────────────────────────┐   HTTP   ┌──────────────────────────────┐   HTTP   ┌──────────────────────────┐
 │ VLA-HIL simulator/       │ ───────► │ LatencyProxy                 │ ───────► │ VLA-HIL jetson_orin_nx/  │
 │ evaluate.py              │  /infer  │  1 forward, time upstream    │  /infer  │ policy_server.py         │
 │  --policy remote         │ ◄─────── │  2 draw hardware state h(t)  │ ◄─────── │  SmolVLA (LeRobot 0.4.3) │
 │  --mode continuous       │  chunk   │    and latency from profile  │  chunk   │  or --mock               │
 │  (20 Hz, wall-clock      │          │  3 sleep injected delay      │          └──────────────────────────┘
 │   paced, delay-faithful  │          │  4 annotate + log JSONL      │
 │   chunk release)         │          └──────────────────────────────┘
 └──────────────────────────┘
```

Injecting latency at the HTTP boundary works because VLA-HIL's continuous mode measures each
chunk's capture-to-arrival delay `τ` and releases the chunk only after `ceil(τ·20 Hz)` control
ticks, dropping slots whose time has passed. A delay added by the proxy therefore reaches the
closed loop the same way a slower device's delay would, including stale-slot dropping,
queue underruns and holding. No VLA-HIL code needs to change.

The proxy forwards every other endpoint (`/health`, `/episode/*`, `/dvfs`) verbatim, so
VLA-HIL's energy and DVFS features keep working when the upstream is a real Jetson.

## 3. Package layout

```
hcluvla/
├── hardware/        profile.py         Distribution (constant | empirical | lognormal), HardwareState, HardwareProfile (YAML)
│                    profiler.py        local SmolVLA latency measurement (VLA-HIL Engine or compute-equivalent stand-in)
│                    vla_hil_import.py  profiles from VLA-HIL Jetson measurements (open-loop DVFS benchmark, closed-loop requests)
├── runtime/         latency.py         ResourceProcess (static | markov | schedule), LatencyScenario, injection rule
│                    proxy.py           LatencyProxy (threaded HTTP, stdlib only)
├── environments/    vla_hil.py         VlaHil adapter: paths, checks, server/evaluate commands, read-only imports
├── evaluation/      closed_loop.py     experiment orchestration (server → proxy per scenario → evaluate.py)
│                    analysis.py        join VLA-HIL episodes.jsonl with the proxy log → results.csv
├── utils/           io.py, repro.py    YAML/JSON/JSONL helpers, path resolution, provenance manifest
├── models/ data/ training/ baselines/  placeholders with scope docstrings (Phase 2+, see ROADMAP.md)
```

`scripts/` are thin CLIs over the package:

| Script | Env | Purpose |
|---|---|---|
| `import_vla_hil_profiles.py` | any | Jetson profiles → `configs/hardware/` |
| `profile_hardware.py` | policy | Measure SmolVLA latency locally, add a state to a profile |
| `run_latency_proxy.py` | any | Standalone proxy (manual runs, remote Jetson upstream) |
| `run_closed_loop.py` | any | Run an experiment config end to end (`--dry-run` prints commands) |
| `summarize_run.py` | any | Recompute `results.csv` / `latency_summary.json` for a run |

## 4. Key abstractions

**Hardware profile.** One device running one policy. It holds one *state* per operating
point (DVFS pair, governor, power cap, co-runner load), each with a latency distribution and
optional knobs and power. Locally profiled and imported data use the same format.

**Latency scenario.** A profile, a resource process, an optional network distribution and
an injection mode:

| Mode | Injected delay | Use |
|---|---|---|
| `passthrough` | network only | baseline on the host as is |
| `target` | `max(0, L − upstream) + network` | emulate a slower device on a faster host; `overrun` is logged when the host is slower than `L` |
| `additive` | `L + network` | add contention on top of real hardware, or use with the mock server |

**Determinism.** Each draw depends only on `(scenario seed, episode key, request index,
episode time)`. The episode key is the first `noise_seed` VLA-HIL sends, which is
deterministic per (seed, task, episode). Every policy compared on the same scenario
therefore sees the same hardware trajectory, and VLA-HIL's own noise seeding also fixes the
flow-matching noise per chunk.

## 5. Environments on this machine

| Env | Python | Used for | Notes |
|---|---|---|---|
| `env_isaacsim` | 3.12, torch 2.11+cu130 | VLA-HIL `evaluate.py`; HcLuVLA orchestration and tests | LeRobot import fails here (transformers 5.x), so it cannot serve SmolVLA |
| `hcluvla` | 3.10, torch 2.7.1+cu128, LeRobot 0.4.3 | VLA-HIL `policy_server.py`; `profile_hardware.py` | Created for this project: `env_lerobot`'s torch (cu126) has no sm_120 kernels for the RTX PRO 4000 Blackwell |
| `env_lerobot` | 3.10, torch 2.7.1+cu126 | mock policy server only | GPU unusable on Blackwell |

Paths are in `configs/paths.yaml`. Override them with `HCLUVLA_VLA_HIL_ROOT`,
`HCLUVLA_SIM_PYTHON` and `HCLUVLA_POLICY_PYTHON`.

## 6. Run artifacts

```
experiments/<name>/<run_id>/
  config.yaml          copy of the experiment config
  manifest.json        host, package versions, git commit + dirty flag of HcLuVLA and VLA-HIL
  policy_server.log
  results.csv/.json    one row per (scenario, task): VLA-HIL outcome + latency metrics
  <scenario>/
    scenario.json      resolved scenario + source YAML
    latency_log.jsonl  one line per /infer: state, sampled/injected/upstream ms, overrun
    evaluate.log
    vla_hil/           untouched VLA-HIL outputs (episodes.jsonl, traces, summaries)
```

## 7. Design rules

- Never fork or patch upstream code. Extend at process and protocol boundaries.
- Keep the core light (numpy and PyYAML) so it imports in both the simulator and policy envs.
- Use one format per concept: profiles are YAML, per-request logs are JSONL, tables are CSV.
- Make results reproducible from `config.yaml` plus `manifest.json`.
