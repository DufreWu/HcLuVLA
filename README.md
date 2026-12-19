# HcLuVLA

**Hardware-Conditioned and Latency-Uncertainty-Aware Action Generation under Dynamic Computing Resources**

Chunked VLA policies such as SmolVLA predict an action chunk from one observation. On edge
hardware the chunk arrives late, by an amount that depends on the device's current
operating state (DVFS clocks, power mode, thermal limits, co-running load), and that state
changes during execution. HcLuVLA measures how much this hurts the original policy, and will
develop action generation that is conditioned on the hardware state and robust to latency
uncertainty.

- Base policy: **SmolVLA** (LeRobot 0.4.3), unmodified.
- Closed-loop evaluation: **VLA-HIL** (Isaac Sim 6.0 Franka grasping/pushing + SmolVLA policy
  server + Jetson Orin NX DVFS tooling), reused **without modification**.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
and [docs/ROADMAP.md](docs/ROADMAP.md).

## How it works (current baseline phase)

```
VLA-HIL evaluate.py ──HTTP──► HcLuVLA LatencyProxy ──HTTP──► VLA-HIL policy_server.py (SmolVLA)
 (Isaac Sim, 20 Hz,            draws hardware state h(t),     (or --mock)
  continuous mode)             delays reply to the profiled
                               latency of h(t), logs it
```

Hardware profiles hold per-state latency distributions, either imported from VLA-HIL's real
Jetson Orin NX measurements or measured locally. Latency scenarios define how the state
evolves (static, scheduled step, Markov switching).

## Layout

```
configs/      paths.yaml · hardware/ (profiles) · latency/ (scenarios) · experiments/
hcluvla/      hardware/ runtime/ environments/ evaluation/ utils/   (implemented)
              models/ data/ training/ baselines/                    (planned, Phase 2+)
scripts/      import_vla_hil_profiles · profile_hardware · run_latency_proxy · run_closed_loop · summarize_run
tests/        unittest suite (stdlib only)
docs/         ARCHITECTURE · METHODOLOGY · ROADMAP
data/ checkpoints/ experiments/ outputs/ notebooks/   (git-ignored artifacts)
```

## Setup

Three Python environments are involved (paths in `configs/paths.yaml`, overridable by env vars):

| Env | Runs | Needs |
|---|---|---|
| Isaac Sim (`env_isaacsim`) | VLA-HIL `evaluate.py`; HcLuVLA scripts and tests | Isaac Sim 6.0.0.1, numpy, PyYAML |
| Policy (`hcluvla`) | VLA-HIL `policy_server.py`; `profile_hardware.py` | LeRobot 0.4.3 + CUDA torch matching the GPU |
| any | HcLuVLA core | numpy, PyYAML |

Policy env used on the RTX PRO 4000 Blackwell host (cu128 is needed for sm_120):

```bash
conda create -n hcluvla python=3.10 -y
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip freeze | grep -E '^(torch|torchvision)==' > torch-constraints.txt
python -m pip install -c torch-constraints.txt 'lerobot[smolvla]==0.4.3' pyyaml
```

The scripts add the repository root to `sys.path` themselves, so no install is required.
`pip install -e .` also works.

## Quick start

```bash
SIM=~/miniconda3/envs/env_isaacsim/bin/python
POL=~/miniconda3/envs/hcluvla/bin/python

# 1. Tests
$SIM -m unittest discover -s tests -t .

# 2. Hardware profiles from VLA-HIL's Jetson measurements -> configs/hardware/
$SIM scripts/import_vla_hil_profiles.py

# 3. Local SmolVLA latency profile (stand-in = compute-equivalent; or --backend checkpoint --model DIR)
$POL scripts/profile_hardware.py --backend standin --device cuda \
    --profile configs/hardware/local_host.yaml --state gpu_default

# 4. End-to-end pipeline check with VLA-HIL's mock server (task failure expected: arm holds pose)
$SIM scripts/run_closed_loop.py configs/experiments/smoke_mock.yaml

# 5. Baseline: original fine-tuned SmolVLA under latency scenarios
#    (needs the VLA-HIL export, e.g. checkpoints/nx_multitask_v2/ with scene_contract.json)
$SIM scripts/run_closed_loop.py configs/experiments/baseline_smolvla.yaml --dry-run
$SIM scripts/run_closed_loop.py configs/experiments/baseline_smolvla.yaml
```

Each run writes `experiments/<name>/<run_id>/`: a config copy, a provenance manifest,
`results.csv`, and per scenario the per-request latency log plus VLA-HIL's untouched
outputs.

## Status

Phase 1 (hardware profiling + latency injection for the original SmolVLA) is implemented and
verified end to end with VLA-HIL's mock server in Isaac Sim. The fine-tuned checkpoint is not
on this machine yet, so baseline numbers with the real policy are the next step. See
[docs/ROADMAP.md](docs/ROADMAP.md).
