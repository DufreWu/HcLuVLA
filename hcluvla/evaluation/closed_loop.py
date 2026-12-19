"""Closed-loop evaluation of a policy server under latency scenarios, using VLA-HIL.

For one experiment config this
  1. starts VLA-HIL's policy server once (real checkpoint or ``--mock``),
  2. for every latency scenario starts a :class:`LatencyProxy` in front of it and runs
     VLA-HIL ``evaluate.py --policy remote`` against the proxy,
  3. writes per-scenario artifacts and a joined ``results.csv``.

Run layout::

    experiments/<name>/<run_id>/
      config.yaml  manifest.json  policy_server.log  results.csv  results.json
      <scenario>/scenario.json  latency_log.jsonl  evaluate.log  vla_hil/  (VLA-HIL outputs)

Experiment YAML::

    name: smoke_mock
    policy_server: {mock: true, model: null, device: cuda, port: 18080, startup_timeout_s: 600}
    proxy: {port: 18081}
    scenarios: [configs/latency/none.yaml, ...]
    evaluate: {task: grasping, episodes: 1, seeds: [42], mode: continuous, ...}  # VLA-HIL flags
"""
from __future__ import annotations

import shlex
import subprocess
import time
import urllib.request
from pathlib import Path

from hcluvla.environments.vla_hil import VlaHil
from hcluvla.evaluation.analysis import summarize_scenario, write_table
from hcluvla.runtime.latency import LatencyScenario
from hcluvla.runtime.proxy import LatencyProxy
from hcluvla.utils.io import PROJECT_ROOT, load_yaml, resolve, save_json, save_yaml
from hcluvla.utils.repro import manifest, run_id


def wait_healthy(url: str, timeout_s: float, proc: subprocess.Popen | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"policy server exited with code {proc.returncode}; see policy_server.log")
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f"{url}/health not ready after {timeout_s:.0f} s")


def run_experiment(config_path: str | Path, *, dry_run: bool = False, vla_hil: VlaHil | None = None) -> Path | None:
    config_path = resolve(config_path)
    cfg = load_yaml(config_path)
    vla_hil = vla_hil or VlaHil.from_config()
    problems = vla_hil.check()
    if problems:
        raise RuntimeError("VLA-HIL setup is incomplete:\n  " + "\n  ".join(problems))
    scenarios = [LatencyScenario.load(p) for p in cfg["scenarios"]]
    names = [s.name for s in scenarios]
    if len(set(names)) != len(names):
        raise ValueError(f"scenario names must be unique: {names}")
    srv = dict(cfg.get("policy_server") or {})
    upstream = f"http://127.0.0.1:{int(srv.get('port', 18080))}"
    proxy_port = int((cfg.get("proxy") or {}).get("port", 18081))
    server_cmd = vla_hil.server_command(int(srv.get("port", 18080)), model=srv.get("model"),
                                        mock=bool(srv.get("mock")), device=srv.get("device", "cuda"))
    run_dir = resolve(cfg.get("output_root", "experiments"), PROJECT_ROOT) / cfg["name"] / run_id()

    if dry_run:
        print("policy server:", shlex.join(server_cmd))
        for s in scenarios:
            cmd = vla_hil.evaluate_command(f"http://127.0.0.1:{proxy_port}", run_dir / s.name / "vla_hil",
                                           cfg.get("evaluate") or {})
            print(f"[{s.name}] {s.describe()}\n  evaluate: {shlex.join(cmd)}")
        return None

    run_dir.mkdir(parents=True)
    save_yaml(run_dir / "config.yaml", cfg)
    save_json(run_dir / "manifest.json", dict(manifest(vla_hil=vla_hil.root), config=str(config_path),
                                              server_command=server_cmd))
    rows, status = [], {}
    with open(run_dir / "policy_server.log", "w") as server_log:
        server = subprocess.Popen(server_cmd, stdout=server_log, stderr=subprocess.STDOUT, env=vla_hil.env(),
                                  cwd=run_dir)
        try:
            wait_healthy(upstream, float(srv.get("startup_timeout_s", 600)), server)
            for scenario in scenarios:
                sdir = run_dir / scenario.name
                sdir.mkdir()
                save_json(sdir / "scenario.json", dict(scenario.describe(), source=scenario.source))
                with LatencyProxy(upstream, scenario, port=proxy_port, log_path=sdir / "latency_log.jsonl") as proxy:
                    cmd = vla_hil.evaluate_command(proxy.url, sdir / "vla_hil", cfg.get("evaluate") or {})
                    print(f"[hcluvla] scenario {scenario.name}: {shlex.join(cmd)}", flush=True)
                    started = time.monotonic()
                    with open(sdir / "evaluate.log", "w") as log:
                        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=vla_hil.env(),
                                              cwd=sdir).returncode
                    status[scenario.name] = dict(returncode=code, wall_s=time.monotonic() - started,
                                                 proxy=dict(proxy.stats))
                print(f"[hcluvla] scenario {scenario.name}: exit {code}, proxy {status[scenario.name]['proxy']}",
                      flush=True)
                rows += summarize_scenario(sdir, scenario.name)
                write_table(rows, run_dir / "results.csv")
                save_json(run_dir / "results.json", dict(rows=rows, status=status))
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
    failed = [k for k, v in status.items() if v["returncode"] != 0]
    if failed:
        print(f"[hcluvla] WARNING: evaluate.py failed for {failed}; see <scenario>/evaluate.log", flush=True)
    return run_dir
