import json
import tempfile
import unittest
from pathlib import Path

from hcluvla.environments.vla_hil import VlaHil
from hcluvla.evaluation.analysis import latency_summary, summarize_scenario
from hcluvla.utils.io import append_jsonl


class VlaHilCommandTest(unittest.TestCase):
    def setUp(self):
        self.v = VlaHil(Path("/vla"), Path("/sim/python"), Path("/pol/python"))

    def test_evaluate_command(self):
        cmd = self.v.evaluate_command("http://127.0.0.1:1", "/out", dict(
            task="both", seeds=[42, 43], headless=True, allow_mock=False, execute_steps=25, prefetch=None))
        self.assertEqual(cmd[:2], ["/sim/python", "/vla/simulator/evaluate.py"])
        self.assertEqual(cmd[2:8], ["--policy", "remote", "--server", "http://127.0.0.1:1", "--output", "/out"])
        self.assertIn("--headless", cmd)
        self.assertNotIn("--allow-mock", cmd)
        self.assertNotIn("--prefetch", cmd)
        self.assertEqual(cmd[cmd.index("--seeds") + 1:cmd.index("--seeds") + 3], ["42", "43"])
        self.assertEqual(cmd[cmd.index("--execute-steps") + 1], "25")
        with self.assertRaises(ValueError):
            self.v.evaluate_command("u", "/o", dict(policy="local"))

    def test_server_command(self):
        self.assertEqual(self.v.server_command(1, mock=True)[-1], "--mock")
        with self.assertRaises(ValueError):
            self.v.server_command(1)
        cmd = self.v.server_command(1, model="/m", device="cpu")
        self.assertEqual(cmd[-4:], ["--model", "/m", "--device", "cpu"])

    def test_configured_installation(self):
        v = VlaHil.from_config()
        problems = v.check()
        if problems:
            self.skipTest("VLA-HIL not available on this machine: " + "; ".join(problems))


class AnalysisTest(unittest.TestCase):
    def test_summaries_join_episodes_and_latency(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            (sdir / "vla_hil").mkdir()
            (sdir / "vla_hil" / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in [
                dict(task="grasping", success=True, collision=False, mean_rtt_ms=100.0, ajj=1.0),
                dict(task="grasping", success=False, collision=False, mean_rtt_ms=300.0, ajj=None,
                     inference_stats=dict(mean_action_delay_ticks=4.0)),
            ]) + "\n")
            append_jsonl(sdir / "latency_log.jsonl", [
                dict(episode_id="a", state="fast", emulated_inference_ms=100.0, injected_ms=80.0,
                     upstream_rtt_ms=20.0, overrun_ms=0.0),
                dict(episode_id="b", state="slow", emulated_inference_ms=300.0, injected_ms=280.0,
                     upstream_rtt_ms=20.0, overrun_ms=0.0)])
            rows = summarize_scenario(sdir, "sc")
            lat = latency_summary(sdir / "latency_log.jsonl")
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["scenario"], r["task"], r["episodes"], r["success_rate"]), ("sc", "grasping", 2, 0.5))
        self.assertEqual(r["mean_rtt_ms"], 200.0)
        self.assertEqual(r["ajj"], 1.0)
        self.assertEqual(r["mean_action_delay_ticks"], 4.0)
        self.assertEqual(r["proxy_injected_mean_ms"], 180.0)
        self.assertEqual((lat["episodes"], sorted(lat["by_state"])), (2, ["fast", "slow"]))


if __name__ == "__main__":
    unittest.main()
