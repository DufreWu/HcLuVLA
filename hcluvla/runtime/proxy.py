"""HTTP latency-injection proxy between VLA-HIL's evaluator and its policy server.

    evaluate.py --policy remote --server http://PROXY  ->  LatencyProxy  ->  policy_server.py

The proxy speaks VLA-HIL's protocol unchanged (``GET /health``, ``POST /infer`` and any other
endpoint are forwarded verbatim). For each ``/infer`` it

1. forwards the request and times the upstream round trip,
2. draws the emulated hardware state and latency from the scenario,
3. sleeps for the injected delay before replying, and
4. returns the upstream response with ``inference_ms`` set to the emulated compute time,
   the original value in ``upstream_inference_ms`` and the draw under ``hcluvla``.

Because VLA-HIL's continuous mode releases a chunk only after the *measured*
capture-to-arrival delay, the injected delay propagates to the closed loop exactly as a
slower device would. One JSON line per request is appended to ``log_path``.

Episode identity: requests carry a random ``episode_id``; the latency stream is keyed by
the episode's first ``noise_seed`` (deterministic per task/seed/episode in VLA-HIL), or by
the order in which episodes arrive when no seed is sent.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hcluvla.runtime.latency import EpisodeLatency, LatencyScenario, emulated_inference_ms, injected_delay_ms
from hcluvla.utils.io import append_jsonl

MAX_BODY = 4_000_000


@dataclass
class _Episode:
    latency: EpisodeLatency
    t0: float
    index: int  # order of arrival
    requests: int = 0


class LatencyProxy:
    def __init__(self, upstream: str, scenario: LatencyScenario, *, host: str = "127.0.0.1", port: int = 0,
                 log_path: str | Path | None = None, upstream_timeout_s: float = 60.0):
        self.upstream = upstream.rstrip("/")
        self.scenario = scenario
        self.log_path = Path(log_path) if log_path else None
        self.timeout = upstream_timeout_s
        self._episodes: dict[str, _Episode] = {}
        self._n_episodes = 0
        self._lock = threading.Lock()
        self.stats = dict(requests=0, errors=0, overruns=0)
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    # ----------------------------------------------------------------- lifecycle
    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "LatencyProxy":
        self._thread = threading.Thread(target=self._server.serve_forever, name="hcluvla-proxy", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ----------------------------------------------------------------- core
    def _forward(self, method: str, path: str, body: bytes | None) -> tuple[int, bytes, float]:
        req = urllib.request.Request(self.upstream + path, data=body, method=method,
                                     headers={"Content-Type": "application/json"})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status, data = resp.status, resp.read(MAX_BODY)
        except urllib.error.HTTPError as exc:
            status, data = exc.code, exc.read(MAX_BODY)
        return status, data, (time.monotonic() - start) * 1000

    def _episode(self, request: dict, now: float) -> _Episode:
        eid = str(request.get("episode_id"))
        with self._lock:
            ep = self._episodes.get(eid)
            if ep is None:
                index = self._n_episodes
                self._n_episodes += 1
                seed = request.get("noise_seed")
                key = int(seed) if seed is not None else index
                ep = self._episodes[eid] = _Episode(self.scenario.episode(key), now, index)
                while len(self._episodes) > 8:  # only the current episode is ever active
                    self._episodes.pop(next(iter(self._episodes)))
            ep.requests += 1
            return ep

    def handle_infer(self, body: bytes) -> tuple[int, bytes]:
        received = time.monotonic()
        try:
            request = json.loads(body)
        except ValueError:
            return 400, json.dumps({"error": "invalid JSON"}).encode()
        ep = self._episode(request, received)
        request_index = ep.requests - 1
        t_s = received - ep.t0
        status, data, upstream_ms = self._forward("POST", "/infer", body)
        if status != 200:
            with self._lock:
                self.stats["errors"] += 1
            return status, data
        response = json.loads(data)
        sample = ep.latency.sample(request_index, t_s)
        delay_ms, overrun_ms = injected_delay_ms(self.scenario.mode, sample, upstream_ms)
        upstream_inf = float(response.get("inference_ms", 0.0))
        emulated_inf = emulated_inference_ms(self.scenario.mode, sample, upstream_inf)
        # Sleep until the emulated reply time (measured from receipt; absorbs our own overhead).
        remaining = received + (upstream_ms + delay_ms) / 1000 - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        info = dict(scenario=self.scenario.name, mode=self.scenario.mode, state=sample.state,
                    episode_key=ep.latency.key, request_index=request_index, t_episode_s=round(t_s, 4),
                    sampled_compute_ms=sample.compute_ms, network_ms=sample.network_ms,
                    upstream_rtt_ms=upstream_ms, injected_ms=delay_ms, overrun_ms=overrun_ms)
        response.update(inference_ms=emulated_inf, upstream_inference_ms=upstream_inf, hcluvla=info)
        replied = time.monotonic()
        with self._lock:
            self.stats["requests"] += 1
            self.stats["overruns"] += int(overrun_ms > 0)
            if self.log_path is not None:
                append_jsonl(self.log_path, [dict(info, episode_id=request.get("episode_id"),
                                                  obs_id=request.get("obs_id"), episode_index=ep.index,
                                                  upstream_inference_ms=upstream_inf,
                                                  emulated_inference_ms=emulated_inf,
                                                  proxy_total_ms=(replied - received) * 1000,
                                                  wall_time=time.time())])
        return 200, json.dumps(response, allow_nan=False).encode()

    def _handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # keep evaluator output readable
                pass

            def _reply(self, status: int, data: bytes):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _guard(self, fn):
                try:
                    self._reply(*fn())
                except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
                    with proxy._lock:
                        proxy.stats["errors"] += 1
                    self._reply(502, json.dumps({"error": f"upstream failure: {type(exc).__name__}: {exc}"}).encode())

            def do_GET(self):
                if self.path == "/hcluvla/status":
                    body = dict(scenario=proxy.scenario.describe(), upstream=proxy.upstream, **proxy.stats)
                    self._reply(200, json.dumps(body).encode())
                    return

                def get():
                    status, data, _ = proxy._forward("GET", self.path, None)
                    if self.path == "/health" and status == 200:
                        health = json.loads(data)
                        health["hcluvla"] = proxy.scenario.describe()
                        data = json.dumps(health).encode()
                    return status, data
                self._guard(get)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                if not 0 <= length <= MAX_BODY:
                    self._reply(413, b'{"error": "request too large"}')
                    return
                body = self.rfile.read(length)
                if self.path == "/infer":
                    self._guard(lambda: proxy.handle_infer(body))
                else:
                    self._guard(lambda: proxy._forward("POST", self.path, body)[:2])

        return Handler
