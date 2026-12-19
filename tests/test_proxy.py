"""End-to-end proxy tests against an in-process stub of VLA-HIL's policy server protocol."""
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hcluvla.hardware.profile import Distribution, HardwareProfile, HardwareState
from hcluvla.runtime.latency import LatencyScenario, ResourceProcess
from hcluvla.runtime.proxy import LatencyProxy
from hcluvla.utils.io import read_jsonl

UPSTREAM_MS = 20.0


class StubServer:
    """Mimics jetson_orin_nx/policy_server.py: /health, /infer (50x9 chunk), 400 on bad input."""

    def __init__(self):
        stub = self
        self.seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, code, value):
                body = json.dumps(value).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    self.reply(200, dict(contract={"schema": "x"}, mock=True))
                else:
                    self.reply(404, {"error": "unknown endpoint"})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.seen.append((self.path, req))
                if self.path != "/infer":
                    self.reply(200, {"echo": self.path})
                elif "state" not in req:
                    self.reply(400, {"error": "missing state"})
                else:
                    time.sleep(UPSTREAM_MS / 1000)
                    self.reply(200, dict(episode_id=req["episode_id"], obs_id=req["obs_id"],
                                         actions=[[0.0] * 9] * 50, inference_ms=UPSTREAM_MS, mock=True))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read()), (time.monotonic() - t) * 1000


def scenario(mode="target", ms=150.0):
    prof = HardwareProfile("p", "dev", "smolvla", {"slow": HardwareState(Distribution("constant", value=ms))})
    return LatencyScenario("const", mode=mode, profile=prof, process=ResourceProcess("static", ("slow",)))


class ProxyTest(unittest.TestCase):
    def setUp(self):
        self.stub = StubServer()
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "log.jsonl"

    def tearDown(self):
        self.stub.close()
        self.tmp.cleanup()

    def test_target_mode_pads_latency_and_annotates(self):
        with LatencyProxy(self.stub.url, scenario("target", 150.0), log_path=self.log) as proxy:
            health = json.loads(urllib.request.urlopen(proxy.url + "/health").read())
            self.assertEqual(health["contract"], {"schema": "x"})
            self.assertEqual(health["hcluvla"]["name"], "const")
            body, rtt = post(proxy.url + "/infer", dict(episode_id="e1", obs_id=0, state=[0] * 9, noise_seed=777))
        self.assertGreaterEqual(rtt, 150.0)
        self.assertLess(rtt, 400.0)
        self.assertEqual(len(body["actions"]), 50)
        self.assertEqual(body["upstream_inference_ms"], UPSTREAM_MS)
        info = body["hcluvla"]
        self.assertEqual((info["state"], info["episode_key"], info["overrun_ms"]), ("slow", 777, 0.0))
        self.assertAlmostEqual(info["injected_ms"] + info["upstream_rtt_ms"], 150.0, places=6)
        self.assertEqual(body["inference_ms"], 150.0)  # emulated device time
        rows = list(read_jsonl(self.log))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["obs_id"], 0)

    def test_additive_mode_and_episode_tracking(self):
        with LatencyProxy(self.stub.url, scenario("additive", 60.0), log_path=self.log) as proxy:
            for eid in ("a", "a", "b"):
                body, rtt = post(proxy.url + "/infer", dict(episode_id=eid, obs_id=0, state=[0] * 9))
                self.assertGreaterEqual(rtt, UPSTREAM_MS + 60.0)
                self.assertAlmostEqual(body["inference_ms"], UPSTREAM_MS + 60.0)
            self.assertEqual(proxy.stats["requests"], 3)
        rows = list(read_jsonl(self.log))
        self.assertEqual([(r["episode_index"], r["request_index"]) for r in rows], [(0, 0), (0, 1), (1, 0)])
        self.assertEqual([r["episode_key"] for r in rows], [0, 0, 1])  # no noise_seed: arrival order

    def test_errors_and_other_endpoints_pass_through(self):
        with LatencyProxy(self.stub.url, LatencyScenario("none")) as proxy:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                post(proxy.url + "/infer", dict(episode_id="e", obs_id=0))
            self.assertEqual(ctx.exception.code, 400)
            self.assertIn("missing state", ctx.exception.read().decode())
            body, _ = post(proxy.url + "/episode/start", dict(tag="t"))
            self.assertEqual(body, {"echo": "/episode/start"})
            status = json.loads(urllib.request.urlopen(proxy.url + "/hcluvla/status").read())
            self.assertEqual(status["errors"], 1)

    def test_unreachable_upstream_is_502(self):
        with LatencyProxy("http://127.0.0.1:9", LatencyScenario("none")) as proxy:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(proxy.url + "/health")
            self.assertEqual(ctx.exception.code, 502)


if __name__ == "__main__":
    unittest.main()
