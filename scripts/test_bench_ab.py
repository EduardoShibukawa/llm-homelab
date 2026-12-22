"""bench_ab.py against a fake OpenAI-compatible server (no GPU, no serve).

Run: python3 -m unittest scripts/test_bench_ab.py
The fake answers every chat request with a short SSE stream and sends a
mid-stream structured error on every third request, which the bench must
record as an error instead of an empty answer.
"""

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
        self.rfile.read(length)
        with FakeServe.lock:
            FakeServe.calls += 1
            n = FakeServe.calls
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


if __name__ == "__main__":
    unittest.main()
