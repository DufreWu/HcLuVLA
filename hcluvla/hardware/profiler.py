"""Measure SmolVLA inference latency on the local machine and record it as a hardware state.

Backends (both time the same region as VLA-HIL's server: preprocess -> predict_action_chunk ->
per-step unnormalise, CUDA-synchronised):

* ``checkpoint`` -- VLA-HIL's own policy ``Engine`` on an exported checkpoint (the exact
  deployment path, including the scene-contract check).
* ``standin``    -- ``lerobot/smolvla_base`` with the Franka feature layout (one 256x256 camera,
  9-D state, 9-D action, chunk 50, 10 flow steps). Same architecture and token counts as the
  fine-tuned model, so compute cost is equivalent; actions are meaningless. Use it only for
  latency, when the fine-tuned checkpoint is not available on this machine.

torch/lerobot are imported lazily: this module needs the policy environment only when run.
"""
from __future__ import annotations

import platform
import subprocess
import time
from typing import Callable

import numpy as np

from hcluvla.hardware.profile import Distribution, HardwareState, summarize

TASKS = ("Grasp the red cube and lift it above the table.",
         "Push the red cube to the green target on the table.")
IMAGE_KEY = "observation.images.camera1"


def device_info(device: str) -> dict:
    info = dict(platform=platform.platform(), machine=platform.machine(), cpu=_cpu_model(), device=device)
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda)
        if device.startswith("cuda") and torch.cuda.is_available():
            idx = torch.device(device).index or 0
            info["gpu"] = torch.cuda.get_device_name(idx)
            info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(idx)))
        info["cpu_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    query = "name,driver_version,clocks.sm,clocks.max.sm,power.limit,pstate"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        if out:
            info["nvidia_smi"] = dict(zip(query.split(","), [v.strip() for v in out.splitlines()[0].split(",")]))
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


class StandInEngine:
    """SmolVLA base weights with the VLA-HIL Franka feature layout (latency only)."""

    def __init__(self, device: str = "cuda", base: str = "lerobot/smolvla_base"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        cfg = PreTrainedConfig.from_pretrained(base)
        cfg.input_features = {"observation.state": PolicyFeature(FeatureType.STATE, (9,)),
                              IMAGE_KEY: PolicyFeature(FeatureType.VISUAL, (3, 256, 256))}
        cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (9,))}
        cfg.chunk_size = cfg.n_action_steps = 50
        cfg.device = device
        self.torch, self.device = torch, device
        self.policy = SmolVLAPolicy.from_pretrained(base, config=cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, dataset_stats=None)

    def infer(self, state: np.ndarray, rgb: np.ndarray, task: str) -> tuple[np.ndarray, float]:
        torch = self.torch
        obs = {"observation.state": torch.from_numpy(state.astype(np.float32)),
               IMAGE_KEY: torch.from_numpy(rgb).permute(2, 0, 1).float() / 255., "task": task}
        self._sync()
        start = time.perf_counter()
        self.policy.reset()
        with torch.inference_mode():
            normalized = self.policy.predict_action_chunk(self.pre(obs))
            actions = torch.stack([self.post(normalized[:, i, :])[0] for i in range(normalized.shape[1])])
            actions = actions.cpu().numpy()
        self._sync()
        return actions, (time.perf_counter() - start) * 1000

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()


def make_infer(backend: str, device: str, model=None, vla_hil=None) -> tuple[Callable, dict]:
    """Return ``infer(state, rgb, task) -> elapsed_ms`` and a description of the backend."""
    if backend == "standin":
        engine = StandInEngine(device)
        return (lambda s, r, t: engine.infer(s, r, t)[1]), dict(backend="standin", model="lerobot/smolvla_base",
                                                                 note="Franka feature layout; latency only")
    if backend == "checkpoint":
        if model is None or vla_hil is None:
            raise ValueError("checkpoint backend needs model and vla_hil")
        server = vla_hil.import_module("jetson_orin_nx.policy_server")
        contract = vla_hil.import_module("common.contract")
        engine = server.Engine(str(model), device)
        return (lambda s, r, t: engine.infer(dict(state=s.tolist(), rgb_png=contract.encode_image(r), task=t))[1]), \
            dict(backend="checkpoint", model=str(model), engine="VLA-HIL jetson_orin_nx.policy_server.Engine")
    raise ValueError(f"unknown backend {backend!r}")


def measure(infer: Callable, *, samples: int, warmup: int, seed: int = 0) -> dict[str, list[float]]:
    """Time ``infer`` on random 256x256 frames, alternating the two task instructions.

    Returns latency samples per task instruction (instructions differ in token count).
    """
    rng = np.random.default_rng(seed)

    def inputs(i):
        return (rng.uniform(-1, 1, 9).astype(np.float32),
                rng.integers(0, 256, (256, 256, 3), dtype=np.uint8), TASKS[i % len(TASKS)])

    for i in range(warmup):
        infer(*inputs(i))
    out: dict[str, list[float]] = {t: [] for t in TASKS}
    for i in range(samples):
        s, r, t = inputs(i)
        out[t].append(float(infer(s, r, t)))
    return out


def profile_state(infer: Callable, *, samples: int, warmup: int, seed: int, knobs: dict) -> HardwareState:
    per_task = measure(infer, samples=samples, warmup=warmup, seed=seed)
    all_ms = [x for v in per_task.values() for x in v]
    return HardwareState(latency_ms=Distribution("empirical", samples=tuple(all_ms)), knobs=knobs,
                         extra=dict(per_task_summary={t: summarize(v) for t, v in per_task.items()},
                                    warmup=warmup, seed=seed))
