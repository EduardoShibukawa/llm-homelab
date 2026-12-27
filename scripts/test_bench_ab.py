"""bench_ab.py against a fake OpenAI-compatible server (no GPU, no serve).

Run: python3 -m unittest scripts/test_bench_ab.py
The fake answers every chat request with a short SSE stream and sends a
mid-stream structured error on every third request, which the bench must
record as an error instead of an empty answer.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_AB = ROOT / "scripts" / "bench_ab.py"


class FakeServe(BaseHTTPRequestHandler):
    calls = 0
    lock = threading.Lock()
    prompts: list = []
    reject_all = False  # answer every chat request with a 503 before any stream

    def log_message(self, *args):  # keep the test output quiet
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._json({"status": "ok"})
        elif self.path.startswith("/metrics"):
            self._json({"swap_used_mb": 128, "rss_mb": 2048,
                        "runtime": {"cap": 4096, "admission": {"preempted_total": 0}}})
        elif self.path.startswith("/v1/models"):
            self._json({"data": [{"id": "fake"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        FakeServe.prompts.append(self.rfile.read(length))
        with FakeServe.lock:
            FakeServe.calls += 1
            n = FakeServe.calls
        if FakeServe.reject_all:
            self._json({"error": {"code": "backpressure", "message": "fake"}}, 503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())

        event({"choices": [{"delta": {"role": "assistant"}}]})
        if n % 3 == 0:
            event({"error": {"code": "context_budget_too_small", "message": "fake"}})
        else:
            for word in ("ok ", "fake ", "answer"):
                event({"choices": [{"delta": {"content": word}}]})
            event({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 3}})
        self.wfile.write(b"data: [DONE]\n\n")


class BenchAbFakeServer(unittest.TestCase):
    def setUp(self):
        FakeServe.calls = 0
        FakeServe.prompts = []
        FakeServe.reject_all = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServe)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_list_shows_the_scenarios(self):
        out = subprocess.run([sys.executable, str(BENCH_AB), "--list", "--scenario", "batch8x2k",
                              "--label", "t", "--out-dir", "unused"],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("batch8x8k", out.stdout)

    def run_ab(self, tmp, scenario, reps="1"):
        out = subprocess.run(
            [sys.executable, str(BENCH_AB), "--scenario", scenario, "--label", "fake",
             "--reps", reps, "--env-b", "", "--out-dir", tmp, "--port", str(self.port),
             "--no-start", "--cooldown-s", "0", "--metrics-poll-s", "0.2"],
            capture_output=True, text=True, timeout=300)
        line = next((l for l in out.stdout.splitlines() if l.startswith("LLMH_BENCH_SUMMARY ")), None)
        self.assertIsNotNone(line, out.stdout[-2000:] + out.stderr[-2000:])
        return out, json.loads(line.split(" ", 1)[1])

    def test_reps_alternate_the_order_of_a_and_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, summary = self.run_ab(tmp, "batch8x2k", reps="2")
            order = [(r["rep"], r["side"]) for r in summary["runs"]]
            self.assertEqual(order, [(1, "A"), (1, "B"), (2, "B"), (2, "A")])

    def test_errors_before_the_stream_count_as_errors(self):
        FakeServe.reject_all = True
        with tempfile.TemporaryDirectory() as tmp:
            _, summary = self.run_ab(tmp, "batch8x2k")
            metrics = {m["metric"]: m for m in summary["metrics"]}
            self.assertEqual(metrics["batch.errors"]["A"], 8)
            self.assertEqual(metrics["batch.successes"]["A"], 0)

    def test_batch_run_against_fake_server_writes_summary_and_counts_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(BENCH_AB), "--scenario", "batch8x2k", "--label", "fake",
                 "--reps", "1", "--env-b", "", "--out-dir", tmp, "--port", str(self.port),
                 "--no-start", "--cooldown-s", "0", "--metrics-poll-s", "0.2"],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            lines = [l for l in out.stdout.splitlines() if l.startswith("LLMH_BENCH_SUMMARY ")]
            self.assertEqual(len(lines), 1, out.stdout[-2000:])
            summary = json.loads(lines[0].split(" ", 1)[1])
            self.assertTrue((Path(tmp) / "summary.json").exists())
            metrics = {m["metric"]: m for m in summary["metrics"]}
            # 8 requests per side, the fake fails every third request in the stream:
            # the bench must count those as errors and the rest as successes.
            for side in ("A", "B"):
                self.assertEqual(metrics["batch.successes"][side] + metrics["batch.errors"][side], 8)
                self.assertGreater(metrics["batch.errors"][side], 0)
                self.assertGreater(metrics["batch.successes"][side], 0)
            self.assertEqual(metrics["metrics.peak.swap_used_mb"]["A"], 128)
            self.assertNotIn(str(Path.home()), (Path(tmp) / "summary.json").read_text())

    def test_session_run_records_mid_stream_errors_as_turn_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(BENCH_AB), "--scenario", "session8k", "--label", "fake",
                 "--reps", "1", "--env-b", "", "--out-dir", tmp, "--port", str(self.port),
                 "--no-start", "--cooldown-s", "0", "--metrics-poll-s", "0.2"],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            line = next(l for l in out.stdout.splitlines() if l.startswith("LLMH_BENCH_SUMMARY "))
            metrics = {m["metric"]: m for m in json.loads(line.split(" ", 1)[1])["metrics"]}
            # Before the fix an error in the middle of the stream looked like an empty turn.
            self.assertGreater(metrics["session.summary.turn_errors"]["A"], 0)


    def test_sessions_mode_runs_n_growing_sessions(self):
        label = "test-sessions"
        port = self.server.server_address[1]
        out = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "bench_coding_agent.py"), "--label", label,
             "--no-start", "--port", str(port), "--mode", "sessions", "--sessions", "3",
             "--turns", "3", "--base-tokens", "512", "--delta-tokens", "128"],
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        result = json.loads(Path(f"/tmp/bench_coding_agent_{label}.json").read_text())
        turns = result["sessions"]["turns"]
        self.assertEqual(sorted((t["session"], t["turn"]) for t in turns),
                         [(s, n) for s in range(3) for n in (1, 2, 3)])
        summary = result["sessions"]["summary"]
        # Every third request of the fake fails mid-stream.
        self.assertEqual(summary["stream_errors"], 3)
        self.assertEqual(summary["http_400_under_cap"], 0)
        for key in ("warm_ttft_s_median", "warm_ttft_s_p95", "decode_tok_s_median", "agg_tok_s"):
            self.assertIsNotNone(summary[key], key)
        self.assertEqual(len(set(FakeServe.prompts)), 9, "each session grows its own prefix")

    def test_lists_pi_real_scenarios(self):
        out = subprocess.run([sys.executable, str(BENCH_AB), "--list"], capture_output=True,
                             text=True, timeout=60, check=True).stdout
        self.assertIn("pi-real3: --mode sessions --sessions 3", out)
        self.assertIn("pi-real8: --mode sessions --sessions 8", out)

    def test_records_phys_footprint_and_ledger_peaks(self):
        import http.server
        bench_path = Path(__file__).resolve().parent / "bench_coding_agent.py"
        spec = importlib.util.spec_from_file_location("bench_coding_agent_mod", bench_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        samples = iter([
            {
                "phys_footprint_mb": 2048.5,
                "rss_mb": 1000.0,
                "runtime": {
                    "memory_ledger": {
                        "trunk_kv_mb": 512.0,
                        "batch_pool_contiguous_mb": 1024.0,
                        "batch_pool_pages_used_mb": 64.0,
                        "total_mb": 1600.0,
                    }
                },
            },
            {
                "phys_footprint_mb": 3072.25,
                "rss_mb": 900.0,
                "runtime": {
                    "memory_ledger": {
                        "trunk_kv_mb": 512.0,
                        "batch_pool_contiguous_mb": 1024.0,
                        "batch_pool_pages_used_mb": 192.0,
                        "total_mb": 1728.0,
                    }
                },
            },
        ])
        last = {"v": None}

        class MetricsHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    last["v"] = next(samples)
                except StopIteration:
                    pass
                body = json.dumps(last["v"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MetricsHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            poller = mod.MetricsPoller("127.0.0.1", srv.server_address[1], 10.0)
            poller._sample()
            poller._sample()
            poller.start()
            summary = poller.stop()
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(summary["peak"]["phys_footprint_mb"], 3072.25)
        self.assertEqual(summary["peak"]["rss_mb"], 1000.0)
        self.assertEqual(summary["peak"]["ledger"]["batch_pool_pages_used_mb"], 192.0)
        self.assertEqual(summary["peak"]["ledger"]["total_mb"], 1728.0)

    def test_records_prefix_cache_fields(self):
        import http.server
        bench_path = Path(__file__).resolve().parent / "bench_coding_agent.py"
        spec = importlib.util.spec_from_file_location("bench_coding_agent_pfx", bench_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        payload = {
            "runtime": {
                "cache": {
                    "cache_mb": 256.0,
                    "prefix_pages": 16,
                    "hits_shared_pages": 5,
                    "hits_host_copy": 2,
                    "evictions_by_slots": 1,
                }
            }
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            poller = mod.MetricsPoller("127.0.0.1", srv.server_address[1], 10.0)
            poller.start()
            summary = poller.stop()
        finally:
            srv.shutdown()
            srv.server_close()

        peak = summary["peak"]
        self.assertEqual(peak["runtime.cache.prefix_pages"], 16)
        self.assertEqual(peak["runtime.cache.hits_shared_pages"], 5)
        self.assertEqual(peak["runtime.cache.hits_host_copy"], 2)
        self.assertEqual(peak["runtime.cache.evictions_by_slots"], 1)


class ParseEnv(unittest.TestCase):
    """parse_env is the input filter of the job on the Mac runner."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("bench_ab", BENCH_AB)
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def test_accepts_plain_llmh_values(self):
        self.assertEqual(self.mod.parse_env("LLMH_A=1 LLMH_B=x,y"), {"LLMH_A": "1", "LLMH_B": "x,y"})

    def test_refuses_other_keys_reserved_keys_and_shell_values(self):
        for bad in ("PATH=x", "DYLD_INSERT_LIBRARIES=x", "LLMH_BIND=x", "LLMH_A=$(id)",
                    "LLMH_A=a;b", "llmh_a=1"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.mod.parse_env(bad)


class ServeLogExcerpt(unittest.TestCase):
    """The job log shows a filtered serve log, since the artifact is not always readable."""

    def test_keeps_init_waves_and_errors_and_trims_the_middle(self):
        spec = importlib.util.spec_from_file_location("bench_ab", BENCH_AB)
        bench_ab = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench_ab)
        lines = ["batch_rt: initialized BatchSlotPool slots=8 cap=16384",
                 "ttft_prof: queue_wait_ms=1.0 queue_depth=0",
                 "Error: OutOfMemory"]
        lines += [f"batch_rt: wave_done steps={i}" for i in range(200)]
        kept = bench_ab.serve_log_excerpt("\n".join(lines), max_lines=20)
        self.assertEqual(kept[0], lines[0])
        self.assertEqual(kept[1], "Error: OutOfMemory")
        self.assertNotIn("ttft_prof: queue_wait_ms=1.0 queue_depth=0", kept)
        self.assertEqual(len(kept), 21)
        self.assertEqual(kept[-1], "batch_rt: wave_done steps=199")


class ProductionPreset(unittest.TestCase):
    """Ensure bench_ab.BASE_ENV and scripts/serve.ts stay in sync on promoted M2b flags."""

    def test_base_preset_has_promoted_flags(self):
        import re

        expected = {
            "LLMH_BATCH_PREFILL_CHUNK": "256",
            "LLMH_PREFILL_ADAPTIVE_CHUNK": "0",
            "LLMH_KV_ONDEMAND": "1",
            "LLMH_TRUNK_KV_FOLLOWS_BATCH": "1",
            "LLMH_PREFIX_PAGES": "1",
            "LLMH_BATCH_CAP": "65536",
            "LLMH_MAX_BATCH_SLOTS": "4",
        }
        spec = importlib.util.spec_from_file_location("bench_ab_preset", BENCH_AB)
        bench_ab = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench_ab)
        for key, value in expected.items():
            self.assertEqual(bench_ab.BASE_ENV.get(key), value, f"bench_ab.BASE_ENV[{key}]")

        serve_ts = (ROOT / "scripts" / "serve.ts").read_text(encoding="utf-8")
        m = re.search(r"const LLMH_DEFAULTS: Record<string, string> = \{(.*?)\};", serve_ts, re.S)
        self.assertIsNotNone(m, "LLMH_DEFAULTS block missing from scripts/serve.ts")
        defaults = dict(re.findall(r'([A-Z0-9_]+):\s*"([^"]*)"', m.group(1)))
        for key, value in expected.items():
            self.assertEqual(defaults.get(key), value, f"scripts/serve.ts LLMH_DEFAULTS[{key}]")

    def test_http_400_over_cap_not_counted_as_under_cap(self):
        bench_path = ROOT / "scripts" / "bench_coding_agent.py"
        spec = importlib.util.spec_from_file_location("bench_coding_agent_400", bench_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        over_raw = {
            "prompt_tokens": None,
            "error": {
                "status": 400,
                "message": "prompt tokens (66129) + max_tokens (256) exceeds context limit 65536",
            },
        }
        self.assertEqual(mod.parse_reported_prompt_tokens(over_raw), 66129)
        under_raw = {
            "prompt_tokens": None,
            "error": {"status": 400, "message": "prompt tokens (1000) bad request"},
        }
        self.assertEqual(mod.parse_reported_prompt_tokens(under_raw), 1000)

        turns = [
            {
                "warm": True,
                "error": over_raw["error"],
                "under_cap": mod.parse_reported_prompt_tokens(over_raw) + 256 <= 65536,
            },
            {
                "warm": True,
                "error": under_raw["error"],
                "under_cap": mod.parse_reported_prompt_tokens(under_raw) + 256 <= 65536,
            },
        ]
        summary_over = mod.summarize_sessions([turns[0]], 1.0)
        self.assertEqual(summary_over["http_400_under_cap"], 0)
        self.assertEqual(summary_over["stream_errors"], 0)

        summary_under = mod.summarize_sessions([turns[1]], 1.0)
        self.assertEqual(summary_under["http_400_under_cap"], 1)
        self.assertEqual(summary_under["stream_errors"], 0)


if __name__ == "__main__":
    unittest.main()
