# HcLuVLA Methodology

**HcLuVLA: Hardware-Conditioned and Latency-Uncertainty-Aware Action Generation under
Dynamic Computing Resources**

## 1. Problem

A chunked VLA policy `π(a_{t:t+H} | o_t, ℓ)` predicts `H` future actions from one
observation `o_t` and instruction `ℓ`. In the VLA-HIL setup, SmolVLA has `H = 50` actions
of 9-D absolute joint targets, and control runs at 20 Hz (`Δt = 50 ms`). Inference takes
time `τ`, so the chunk computed from `o_t` reaches the controller at `t + τ`. Under
asynchronous (continuous) execution:

- the first `d = ⌈τ / Δt⌉` actions of the chunk are already in the past and are dropped,
- the rest are executed open loop, planned for a world that has moved for `d` ticks,
- if `τ` exceeds the remaining queue, the robot holds its last target (underrun).

On edge hardware `τ` is neither small nor fixed. It depends on the device's
**operating state** `h_t` (DVFS clocks, power mode, thermal throttling, co-running
workloads), and `h_t` changes during an episode:

```
h_t ~ resource process (e.g. continuous-time Markov chain over operating states)
τ_k | h_{t_k} ~ P_h  (per-request latency, profiled per state)
```

The original SmolVLA ignores both `h` and `τ`, so it generates the same chunk whether the
action will start 0.2 s or 3 s after the observation.

**Evidence from VLA-HIL (same fine-tuned SmolVLA, same scenes, paired episodes, n = 200):**

| Inference host | Mean RTT | Mean inference | Success (grasp / push) | Overall |
|---|---|---|---|---|
| RTX 5000 server | 0.44 s | 0.17 s | 67% / 45% | 56.0% |
| Jetson Orin NX 16GB | 1.20 s | 0.85 s | 47% / 10% | 28.5% |

The paired difference is −27.5 pp (95% CI [−36, −19], exact McNemar p ≈ 3e-9). Jetson
DVFS sweeps also show forward-pass latency spanning 0.79 s to 3.1 s across CPU/GPU clock
pairs, and about 11.8 s at minimum CPU clock.

## 2. Research questions

- **RQ1 (characterisation).** How do closed-loop success, smoothness and timing of the
  original SmolVLA degrade as a function of latency level, latency variance, and the rate
  at which the hardware state switches?
- **RQ2 (hardware conditioning).** Does conditioning action generation on a descriptor of
  the current hardware state or its expected latency recover performance?
- **RQ3 (uncertainty awareness).** Does conditioning on, or training against, the latency
  *distribution* rather than a point estimate improve robustness when the state switches
  mid-chunk?
- **RQ4 (cost).** What are the extra compute and energy costs of the method on the target
  device?

## 3. Approach (planned; Phase 2–3)

1. **Hardware descriptor `c_h`.** Built from the profile and online telemetry: latency
   quantiles of the active state, a recent observed-latency estimate (EWMA or quantile
   tracker over the delays VLA-HIL measures), and optionally raw knobs (clocks, power mode).
2. **Latency-conditioned action expert.** Inject `c_h` into SmolVLA's flow-matching action
   expert, for example as an extra prefix token next to the state token, so the chunk is
   generated for its *expected execution window* `[t+d, t+d+H)`.
3. **Latency-uncertainty-aware training.** Build delay-augmented samples from VLA-HIL's
   LeRobot datasets: sample `d ~ P_h` for a sampled state `h`, condition on `(o_t, c_h)`,
   and supervise with `a_{t+d : t+d+H}`. Training over the distribution, not one delay,
   targets robustness to switching.
4. **Runtime integration.** A client-side estimator supplies `c_h` per request, and
   optionally adapts `execute_steps` and `prefetch` to the predicted latency.

The backbone and VLM stay frozen, consistent with SmolVLA fine-tuning
(`train_expert_only`). The baseline phase changes no model weights.

## 4. Experimental methodology

### 4.1 Latency emulation (implemented)

Real edge devices cannot be swept quickly or reproducibly, so the policy runs on a fast host
and the target device's latency is emulated at the HTTP boundary (`LatencyProxy`, `target`
mode):

- per request: observe upstream time `u`, draw `L ~ P_{h(t)}`, delay the reply by
  `max(0, L − u) + network`;
- `h(t)` follows a scenario process (`static`, `schedule`, `markov`) in episode wall time,
  which VLA-HIL paces to simulation time;
- profiles come from real measurements: VLA-HIL's Jetson DVFS benchmark (36 CPU×GPU
  states), VLA-HIL's closed-loop Jetson requests, and local profiling on the host;
- **validity condition:** the host must be faster than every emulated state. The proxy logs
  `overrun_ms` per request, and a run with a non-zero overrun rate in `target` mode is not a
  faithful emulation of that state.

Emulation covers compute and transport latency. It does not reproduce the device's numerics
(fp16 vs fp32 kernels, for example) or its energy use. Energy comes from the profile's power
data or from real-device runs (§4.5).

### 4.2 Scenarios

| Scenario | Process | Purpose |
|---|---|---|
| `none` | – | host speed; upper reference |
| per-state static (e.g. `jetson_maxn_static`) | static | latency level, RQ1 |
| `jetson_dvfs_step` | schedule (fast → slow at 8 s) | abrupt resource drop |
| `jetson_dvfs_markov` | Markov, 4 states, mean dwell 4 s | dynamic resources, RQ1–3 |
| `jetson_default_closed_loop` | static, closed-loop profile + network | fidelity vs real Jetson |

Sweeps over level, variance (scale or lognormal std) and dwell time use the same YAML
fields.

### 4.3 Protocol

- Tasks: VLA-HIL Franka grasping and pushing. Seeds `{42…46}` × 20 episodes per task for
  final numbers, and 3 seeds × 10 episodes for development.
- `--mode continuous` with wall-clock pacing. Sync mode pauses physics, so latency would have
  no effect; it serves only as a quality reference.
- Chunk execution: VLA-HIL defaults per study (`execute_steps` / `prefetch` of 10/5 for the
  server-vs-Jetson protocol, 25/20 for the DVFS protocol), always reported.
- Pairing: initial cube poses depend only on (task, seed, episode), and the latency trace
  depends only on (scenario seed, episode key). So a comparison between policies is paired
  per episode under identical hardware trajectories.

### 4.4 Metrics

From VLA-HIL, per episode: success, collision, completion time, AJJ (smoothness), task
progress, RTT, inference time, mean action delay (ticks), dropped slots, starvation and
underrun rate, holding duration, deadline misses and real-time factor. From the proxy,
per request: hardware state, sampled, injected and upstream latency, and overrun.

Statistics reuse VLA-HIL `posthoc_metrics.py`: per-seed mean ± SD, paired differences with
bootstrap 95% CI, exact McNemar for success and paired permutation tests for continuous
metrics.

### 4.5 Real-hardware confirmation

Emulation results are confirmed on the Jetson Orin NX using VLA-HIL's DVFS control
(`policy_server.py --dvfs-control`, `evaluate.py --dvfs-configs`). The HcLuVLA proxy can
sit in front of the real Jetson in `additive` mode to inject extra contention while
VLA-HIL measures energy.

## 5. Baselines

| ID | Description | Status |
|---|---|---|
| B0 | Original SmolVLA, sync execution (no latency effect) | available via VLA-HIL |
| B1 | Original SmolVLA, continuous, VLA-HIL stale-slot dropping | **current baseline** |
| B2 | B1 + horizon/prefetch tuned per static state (oracle per-state tuning) | planned |
| B3 | Real-time chunking (RTC; inpainting of the in-flight prefix, available in LeRobot) | planned |
| B4 | Latency-aware execution only (adaptive `execute_steps`/`prefetch` from the online estimate, model unchanged) | planned |
| Ours | Hardware-conditioned, latency-uncertainty-aware SmolVLA | Phase 2–3 |

## 6. Threats to validity

- **Emulation fidelity.** Mitigated by the overrun check and by the explicit fidelity
  experiment against VLA-HIL's real Jetson run (`configs/experiments/fidelity_jetson.yaml`).
- **Host contention.** Isaac Sim and the policy share one GPU and can perturb each other.
  The real-time factor and deadline misses are logged per episode, and runs with real-time
  factor < 0.9 are flagged.
- **Stand-in profiling.** Local latency is measured either on the real checkpoint or on a
  compute-equivalent stand-in. The profile records which one was used.
- **Wall-clock state process.** `h(t)` is indexed by wall time since the episode's first
  request, which matches simulation time only under real-time pacing.
