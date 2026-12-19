import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hcluvla.hardware.profile import Distribution, HardwareProfile, HardwareState
from hcluvla.hardware.vla_hil_import import from_closed_loop, from_dvfs_benchmark


def toy_profile():
    return HardwareProfile(name="toy", device="cpu", policy="smolvla", states={
        "fast": HardwareState(Distribution("constant", value=100.0), knobs=dict(f=2)),
        "slow": HardwareState(Distribution("empirical", samples=(400.0, 500.0, 600.0)), power_w=5.0),
    })


class DistributionTest(unittest.TestCase):
    def test_kinds_and_validation(self):
        rng = np.random.default_rng(0)
        self.assertEqual(Distribution("constant", value=3.0).sample(rng), 3.0)
        emp = Distribution("empirical", samples=(1.0, 2.0))
        self.assertTrue(all(emp.sample(rng) in (1.0, 2.0) for _ in range(20)))
        logn = Distribution("lognormal", mean=100.0, std=20.0)
        x = np.array([logn.sample(rng) for _ in range(20000)])
        self.assertAlmostEqual(x.mean(), 100.0, delta=1.0)
        self.assertAlmostEqual(x.std(), 20.0, delta=1.0)
        for bad in (dict(kind="constant", value=-1.0), dict(kind="empirical"), dict(kind="nope")):
            with self.assertRaises((ValueError, TypeError)):
                Distribution(**bad)

    def test_from_dict_scalar_and_roundtrip(self):
        self.assertEqual(Distribution.from_dict(5).value, 5.0)
        d = Distribution("empirical", samples=(1.5, 2.5))
        self.assertEqual(Distribution.from_dict(d.to_dict()), d)


class ProfileTest(unittest.TestCase):
    def test_save_load_roundtrip(self):
        p = toy_profile()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.yaml"
            p.save(path)
            q = HardwareProfile.load(path)
        self.assertEqual(q.to_dict(), p.to_dict())
        self.assertEqual([r["state"] for r in q.table()], ["fast", "slow"])
        with self.assertRaises(KeyError):
            q.state("missing")


class VlaHilImportTest(unittest.TestCase):
    def test_dvfs_benchmark_groups_valid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inferences.csv"
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["actual_cpu_mhz", "actual_gpu_mhz", "inference_ms", "power_w", "frequency_valid",
                            "task_name", "model_name"])
                w.writerow([1984.0, 918.0, 800, 9.0, "True", "grasping", "m"])
                w.writerow([1984.0, 918.0, 820, 9.2, "True", "pushing", "m"])
                w.writerow([1036.8, 408.0, 1400, 6.0, "True", "grasping", "m"])
                w.writerow([1036.8, 408.0, 99999, 6.0, "False", "grasping", "m"])
            prof = from_dvfs_benchmark(path)
        self.assertEqual(sorted(prof.states), ["cpu1036.8_gpu408", "cpu1984_gpu918"])
        self.assertEqual(prof.state("cpu1984_gpu918").latency_ms.samples, (800.0, 820.0))
        self.assertAlmostEqual(prof.state("cpu1984_gpu918").power_w, 9.1)
        self.assertEqual(prof.state("cpu1036.8_gpu408").latency_ms.samples, (1400.0,))

    def test_closed_loop_skips_errors_and_keeps_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inference_requests.csv"
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["configuration", "inference_ms", "communication_ms", "error"])
                w.writerow(["default", 900, 80, ""])
                w.writerow(["cpu1984_gpu918", 780, 70, ""])
                w.writerow(["cpu1984_gpu918", 5, 1, "boom"])
            prof = from_closed_loop(path)
        self.assertEqual(prof.state("default").knobs, dict(governor="default"))
        self.assertEqual(prof.state("cpu1984_gpu918").knobs, dict(cpu_mhz=1984.0, gpu_mhz=918.0))
        self.assertEqual(prof.state("cpu1984_gpu918").latency_ms.samples, (780.0,))
        self.assertEqual(prof.state("default").extra["network_ms"]["samples"], [80.0])


if __name__ == "__main__":
    unittest.main()
