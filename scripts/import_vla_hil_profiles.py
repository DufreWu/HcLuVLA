"""Convert VLA-HIL's recorded Jetson Orin NX measurements into HcLuVLA hardware profiles.

  python scripts/import_vla_hil_profiles.py            # both sources, default locations
  python scripts/import_vla_hil_profiles.py --benchmark PATH/inferences.csv --closed-loop PATH/inference_requests.csv

Reads VLA-HIL files only; writes configs/hardware/*.yaml.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hcluvla.environments.vla_hil import VlaHil  # noqa: E402
from hcluvla.hardware.vla_hil_import import from_closed_loop, from_dvfs_benchmark  # noqa: E402
from hcluvla.utils.io import resolve  # noqa: E402


def show(profile, path):
    print(f"\n{profile.name} -> {path}  ({len(profile.states)} states, {profile.source['type']})")
    for row in profile.table():
        print("  " + "  ".join(f"{k}={v}" for k, v in row.items()))


def main():
    root = VlaHil.from_config().root
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", type=Path, default=root / "jetson_orin_nx/benchmark/results/inferences.csv")
    p.add_argument("--closed-loop", type=Path,
                   default=root / "outputs/dvfs_energy_evaluation/grid3x3/inference_requests.csv")
    p.add_argument("--output-dir", default="configs/hardware")
    a = p.parse_args()
    out = resolve(a.output_dir)
    for builder, src, name in ((from_dvfs_benchmark, a.benchmark, "jetson_orin_nx_dvfs"),
                               (from_closed_loop, a.closed_loop, "jetson_orin_nx_closed_loop")):
        if not src.is_file():
            print(f"skip {name}: {src} not found")
            continue
        profile = builder(src, name=name)
        profile.save(out / f"{name}.yaml")
        show(profile, out / f"{name}.yaml")


if __name__ == "__main__":
    main()
