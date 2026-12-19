"""Re-summarize an existing run directory (e.g. after a partial run or a metric change).

  python scripts/summarize_run.py experiments/<name>/<run_id>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcluvla.evaluation.analysis import latency_summary, summarize_scenario, write_table  # noqa: E402
from hcluvla.utils.io import save_json  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    a = p.parse_args()
    rows, latency = [], {}
    for sdir in sorted(d for d in a.run_dir.iterdir() if (d / "scenario.json").is_file()):
        name = json.loads((sdir / "scenario.json").read_text())["name"]
        rows += summarize_scenario(sdir, name)
        latency[name] = latency_summary(sdir / "latency_log.jsonl")
    write_table(rows, a.run_dir / "results.csv")
    save_json(a.run_dir / "latency_summary.json", latency)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for name, lat in latency.items():
        print(f"\n[{name}] requests={lat.get('requests')}")
        for state, s in (lat.get("by_state") or {}).items():
            print(f"  {state}: n={s['requests']} emulated mean={s['emulated_inference_mean_ms']:.1f} ms "
                  f"p95={s['emulated_inference_p95_ms']:.1f} ms overrun={s['overrun_rate']:.2f}")


if __name__ == "__main__":
    main()
