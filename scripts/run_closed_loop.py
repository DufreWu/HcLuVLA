"""Closed-loop VLA-HIL evaluation of a policy under one or more latency scenarios.

  python scripts/run_closed_loop.py configs/experiments/smoke_mock.yaml [--dry-run]

Needs only numpy + PyYAML in the launching interpreter; VLA-HIL's policy server and
evaluator run in the environments named in configs/paths.yaml.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcluvla.evaluation.closed_loop import run_experiment  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--dry-run", action="store_true", help="print commands and scenarios only")
    a = p.parse_args()
    run_dir = run_experiment(a.config, dry_run=a.dry_run)
    if run_dir is not None:
        results = run_dir / "results.csv"
        print(f"\nrun directory: {run_dir}")
        if results.is_file():
            print(results.read_text())


if __name__ == "__main__":
    main()
