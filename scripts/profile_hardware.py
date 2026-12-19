"""Profile SmolVLA inference latency on this machine and store it as a hardware-profile state.

Run in the policy environment (LeRobot 0.4.3 + CUDA torch), e.g.:

  # Compute-equivalent stand-in (no fine-tuned checkpoint needed)
  python scripts/profile_hardware.py --backend standin --device cuda \
      --profile configs/hardware/local_rtx_pro_4000.yaml --state gpu_default
  # The exported VLA-HIL checkpoint, through VLA-HIL's own Engine
  python scripts/profile_hardware.py --backend checkpoint --model checkpoints/nx_multitask_v2 ...

Repeated calls with different --state names (e.g. under a GPU co-runner, a power cap or on
CPU) add states to the same profile file.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from hcluvla.environments.vla_hil import VlaHil  # noqa: E402
from hcluvla.hardware.profile import HardwareProfile, summarize  # noqa: E402
from hcluvla.hardware.profiler import device_info, make_infer, profile_state  # noqa: E402
from hcluvla.utils.io import resolve  # noqa: E402
from hcluvla.utils.repro import manifest  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["standin", "checkpoint"], default="standin")
    p.add_argument("--model", type=Path, help="exported checkpoint (backend=checkpoint)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--profile", required=True, help="profile YAML to create or extend")
    p.add_argument("--name", default=None, help="profile name (new profiles; default: file stem)")
    p.add_argument("--state", required=True, help="name of the operating state being measured")
    p.add_argument("--knob", action="append", default=[], metavar="KEY=VALUE",
                   help="describe the operating state, e.g. --knob gpu_power_w=60 (repeatable)")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite-state", action="store_true")
    a = p.parse_args()

    path = resolve(a.profile)
    profile = HardwareProfile.load(path) if path.is_file() else None
    if profile and a.state in profile.states and not a.overwrite_state:
        p.error(f"state {a.state!r} already in {path}; pass --overwrite-state")
    knobs = dict(kv.split("=", 1) for kv in a.knob)
    knobs.setdefault("device", a.device)

    info = device_info(a.device)
    infer, backend = make_infer(a.backend, a.device, model=a.model and resolve(a.model),
                                vla_hil=VlaHil.from_config() if a.backend == "checkpoint" else None)
    state = profile_state(infer, samples=a.samples, warmup=a.warmup, seed=a.seed, knobs=knobs)
    state.extra.update(device_info=info, backend=backend, provenance=manifest())
    if profile is None:
        profile = HardwareProfile(name=a.name or path.stem, device=info.get("gpu") or info["cpu"],
                                  policy="smolvla", states={a.state: state},
                                  source=dict(type="hcluvla_profiler", backend=backend["backend"]))
    else:
        profile.states[a.state] = state
    profile.save(path)
    s = summarize(state.latency_ms.samples)
    print(f"{path}: state {a.state}: n={s['n']} mean={s['mean']:.1f} ms p50={s['p50']:.1f} "
          f"p95={s['p95']:.1f} ms ({backend['backend']}, {info.get('gpu') or info['cpu']})")
    for task, ts in state.extra["per_task_summary"].items():
        print(f"  {task[:40]:40s} mean={ts['mean']:.1f} ms p95={ts['p95']:.1f} ms")


if __name__ == "__main__":
    main()
