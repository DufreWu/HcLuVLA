import tempfile
import unittest
from pathlib import Path

import numpy as np

from hcluvla.hardware.profile import Distribution
from hcluvla.runtime.latency import (LatencySample, LatencyScenario, ResourceProcess, emulated_inference_ms,
                                     injected_delay_ms)
from hcluvla.utils.io import PROJECT_ROOT, save_yaml
from tests.test_hardware import toy_profile


class ProcessTest(unittest.TestCase):
    def test_static_and_schedule(self):
        rng = np.random.default_rng(0)
        traj = ResourceProcess("static", ("fast",)).realize(rng)
        self.assertEqual({traj.state_at(t) for t in (0, 5, 100)}, {"fast"})
        sched = ResourceProcess("schedule", ("fast", "slow"), schedule=((0.0, "fast"), (8.0, "slow"))).realize(rng)
        self.assertEqual([sched.state_at(t) for t in (0, 7.99, 8.0, 50)], ["fast", "fast", "slow", "slow"])
        with self.assertRaises(ValueError):
            ResourceProcess("schedule", ("a",), schedule=((1.0, "a"),))

    def test_markov_is_deterministic_and_switches(self):
        proc = ResourceProcess("markov", ("fast", "slow"), initial="fast", mean_dwell_s=2.0)
        a, b = proc.realize(np.random.default_rng(1)), proc.realize(np.random.default_rng(1))
        ts = np.linspace(0, 60, 601)
        # Query order must not matter: realisations extend lazily from one stream.
        sa = [a.state_at(t) for t in ts]
        sb = [b.state_at(t) for t in ts[::-1]][::-1]
        self.assertEqual(sa, sb)
        self.assertEqual(sa[0], "fast")
        self.assertGreater(len(a.times), 10)  # ~30 switches expected over 60 s
        self.assertTrue(all(x != y for x, y in zip(a.states, a.states[1:])))


class InjectionRuleTest(unittest.TestCase):
    def test_modes(self):
        s = LatencySample("x", compute_ms=800.0, network_ms=10.0)
        self.assertEqual(injected_delay_ms("passthrough", s, 50.0), (10.0, 0.0))
        self.assertEqual(injected_delay_ms("additive", s, 50.0), (810.0, 0.0))
        self.assertEqual(injected_delay_ms("target", s, 50.0), (760.0, 0.0))
        self.assertEqual(injected_delay_ms("target", s, 900.0), (10.0, 100.0))  # host slower: overrun
        self.assertEqual(emulated_inference_ms("target", s, 30.0), 800.0)
        self.assertEqual(emulated_inference_ms("target", s, 900.0), 900.0)
        self.assertEqual(emulated_inference_ms("additive", s, 30.0), 830.0)
        self.assertEqual(emulated_inference_ms("passthrough", s, 30.0), 30.0)


class ScenarioTest(unittest.TestCase):
    def make(self, **process):
        with tempfile.TemporaryDirectory() as tmp:
            prof = Path(tmp) / "toy.yaml"
            toy_profile().save(prof)
            path = Path(tmp) / "sc.yaml"
            save_yaml(path, dict(name="toy", mode="target", profile=str(prof), seed=3, latency_scale=2.0,
                                 network_ms=dict(kind="constant", value=5), process=process))
            return LatencyScenario.load(path)

    def test_sampling_is_reproducible_per_episode_and_request(self):
        sc = self.make(type="markov", states="all", mean_dwell_s=1.0)
        e1, e2 = sc.episode(42), sc.episode(42)
        draws1 = [e1.sample(i, 0.5 * i) for i in range(30)]
        draws2 = [e2.sample(i, 0.5 * i) for i in range(30)]
        self.assertEqual(draws1, draws2)
        self.assertNotEqual(draws1, [sc.episode(43).sample(i, 0.5 * i) for i in range(30)])
        for d in draws1:
            self.assertEqual(d.network_ms, 5.0)
            self.assertIn(d.compute_ms, (200.0, 800.0, 1000.0, 1200.0))  # latency_scale 2

    def test_unknown_state_and_passthrough(self):
        with self.assertRaises(KeyError):
            self.make(type="static", states=["nope"])
        none = LatencyScenario("none")
        self.assertEqual(none.episode(0).sample(0, 0.0), LatencySample(None, 0.0, 0.0))
        with self.assertRaises(ValueError):
            LatencyScenario("bad", mode="target")

    def test_shipped_scenarios_load(self):
        for path in sorted((PROJECT_ROOT / "configs" / "latency").glob("*.yaml")):
            with self.subTest(path=path.name):
                sc = LatencyScenario.load(path)
                ep = sc.episode(0)
                self.assertGreaterEqual(ep.sample(0, 0.0).compute_ms, 0.0)
                self.assertGreaterEqual(ep.sample(5, 20.0).compute_ms, 0.0)

    def test_lognormal_profile_scaling(self):
        d = Distribution("lognormal", mean=10.0, std=0.0)
        self.assertEqual(d.sample(np.random.default_rng(0)), 10.0)


if __name__ == "__main__":
    unittest.main()
