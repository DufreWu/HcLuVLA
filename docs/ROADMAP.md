# HcLuVLA Roadmap

Status legend: ✅ done · 🔄 in progress · ⏳ planned

## Phase 0: Foundation ✅

- ✅ Project structure, packaging (`pyproject.toml`), configs, docs.
- ✅ Inspection of VLA-HIL (evaluator, policy server, delay-faithful chunk release, Jetson
  DVFS tooling and data) and LeRobot SmolVLA (config knobs, inference path).
- ✅ Non-invasive integration: VLA-HIL adapter, `PYTHONDONTWRITEBYTECODE`, no upstream edits.
- ✅ Dedicated `hcluvla` policy env (torch cu128 for the Blackwell GPU, LeRobot 0.4.3).

## Phase 1: Hardware profiling and latency-injection baseline 🔄

- ✅ Hardware-profile format (per-state latency distributions, knobs, power).
- ✅ Import of VLA-HIL Jetson Orin NX measurements (36-state DVFS benchmark, 10-state closed loop).
- ✅ Local SmolVLA profiler (VLA-HIL `Engine` on a checkpoint, or a compute-equivalent stand-in).
- ✅ Latency scenarios: static / schedule / Markov processes; passthrough / target / additive modes.
- ✅ `LatencyProxy` with per-request logging and deterministic per-episode latency traces.
- ✅ Experiment orchestration (`run_closed_loop.py`) and result joining.
- ✅ Unit tests and an end-to-end Isaac Sim smoke run with VLA-HIL's mock server.
- ⏳ **Obtain the exported fine-tuned checkpoint** (`nx_multitask_v2`, from the training host or
  Jetson) into `checkpoints/`. It is not on this machine.
- ⏳ Profile the real checkpoint locally (`profile_hardware.py --backend checkpoint`).
- ⏳ **Exit check, fidelity:** `fidelity_jetson.yaml`. Emulated Jetson success should match
  VLA-HIL's real Jetson run (28.5% overall) within CI, with `none` ≈ server (56%) and an
  overrun rate of ≈ 0.
- ⏳ Baseline B1 table over `baseline_smolvla.yaml` scenarios (RQ1 characterisation).

## Phase 2: Characterisation and execution-level baselines ⏳

- Sweeps: latency level (all static DVFS states), variance (lognormal std, `latency_scale`),
  switching rate (Markov dwell 1–16 s).
- Baselines B2 (per-state tuned horizon), B3 (RTC from LeRobot `policies/rtc`), B4
  (adaptive `execute_steps`/`prefetch` from an online latency estimate). These go in
  `hcluvla/baselines/`, wired in through a VLA-HIL `--policy module:Class` client or a
  proxy-side policy.
- Online latency estimator (EWMA and quantile tracking) shared by B4 and the final method.
- Reuse VLA-HIL `posthoc_metrics.py` for paired statistics. Add HcLuVLA-specific plots
  (success vs latency, vs dwell time).

## Phase 3: Hardware-conditioned, latency-uncertainty-aware SmolVLA ⏳

- `hcluvla/data/`: delay-augmented dataset views over VLA-HIL LeRobot datasets (read-only).
- `hcluvla/models/`: hardware-descriptor encoder and conditioning of the action expert, as
  a subclass or wrapper of LeRobot `SmolVLAPolicy` without forking LeRobot.
- `hcluvla/training/`: fine-tuning recipe (expert only, frozen VLM), and ablations
  (point vs distributional conditioning, with or without delay augmentation).
- Serving: a policy server for the new model that is compatible with VLA-HIL's protocol, so
  the whole evaluation stack is reused unchanged.

## Phase 4: Real-hardware validation and write-up ⏳

- Jetson Orin NX closed-loop runs under real DVFS switching (VLA-HIL `--dvfs-control`),
  with energy (VDD_IN) per episode.
- Proxy in `additive` mode in front of the Jetson for contention scenarios.
- Final tables and figures, and a reproducibility package (configs + manifests + profiles).

## Open decisions

- Descriptor design: expected latency only, quantiles, or a learned state embedding.
- Whether to adapt `execute_steps` inside the policy (predicted horizon) or in the runtime.
- Choice of the real-device dynamic process (measured thermal traces vs synthetic Markov).
