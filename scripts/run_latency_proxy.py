"""Run the latency-injection proxy standalone (manual experiments, a remote Jetson upstream, ...).

  python scripts/run_latency_proxy.py --upstream http://127.0.0.1:8080 \
      --scenario configs/latency/jetson_dvfs_markov.yaml --port 8081 --log outputs/proxy_log.jsonl
  # then point VLA-HIL at it:
  python simulator/evaluate.py --policy remote --server http://127.0.0.1:8081 --mode continuous ...
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcluvla.runtime.latency import LatencyScenario  # noqa: E402
from hcluvla.runtime.proxy import LatencyProxy  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, help="VLA-HIL policy server URL")
    p.add_argument("--scenario", required=True, help="latency scenario YAML")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--log", type=Path, default=None, help="per-request JSONL log")
    a = p.parse_args()
    scenario = LatencyScenario.load(a.scenario)
    proxy = LatencyProxy(a.upstream, scenario, host=a.host, port=a.port, log_path=a.log)
    print(f"HcLuVLA proxy {proxy.url} -> {a.upstream}  scenario={scenario.describe()}", flush=True)
    try:
        proxy.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print(f"stats: {proxy.stats}")


if __name__ == "__main__":
    main()
