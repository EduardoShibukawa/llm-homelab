"""bench_report.py renders a static, scrubbed page from a bench_ab.py summary.

Run: python3 -m unittest scripts/test_bench_report.py
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "bench_report.py"
spec = importlib.util.spec_from_file_location("bench_report", SCRIPT)
bench_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_report)

SUMMARY = {
    "scenario": "batch8x8k",
    "label": "kv-ondemand",
    "reps": 2,
    "git_sha": "0123456789abcdef0123456789abcdef01234567",
    "env_a": {},
    "env_b": {"LLMH_KV_ONDEMAND": "1"},
    "runs": [
        {
            "label": "A1",
            "side": "A",
            "rep": 1,
            "rc": 0,
            "wall_s": 61.2,
            "status": "ok",
            "error": None,
        },
        {
            "label": "B1",
            "side": "B",
            "rep": 1,
            "rc": 1,
            "wall_s": 9.0,
            "status": "error",
            "error": "connect to 192.0.2.10:8011 failed; log /Users/someone/llm/serve.log <b>",
        },
    ],
    "metrics": [
        {
            "metric": "batch.wall_s",
            "lower_is_better": True,
            "A": 60.0,
            "A_reps": [59.0, 61.0],
            "B": 54.0,
            "B_reps": [53.0, 55.0],
            "delta_pct": -10.0,
        },
        {
            "metric": "batch.agg_tok_s",
            "lower_is_better": False,
            "A": 100.0,
            "A_reps": [100.0],
            "B": 90.0,
            "B_reps": [90.0],
            "delta_pct": -10.0,
        },
    ],
}


class RenderTest(unittest.TestCase):
    def test_states_read_from_lines_or_annotation(self):
        one = '{"when":"before","verdict":"free","pid":1}'
        two = '{"when":"after","verdict":"clean"}'
        for text in (f"{one}\n{two}\n", f"{one} {two} "):
            self.assertEqual(
                bench_report.read_states(text),
                [
                    {"when": "before", "verdict": "free"},
                    {"when": "after", "verdict": "clean"},
                ],
            )

    def test_static_page_with_metrics_and_direction(self):
        page = bench_report.render(SUMMARY, decision="promote B")
        self.assertNotIn("<script", page.lower())
        self.assertNotIn("http", page)  # no external request of any kind
        self.assertIn("batch.wall_s", page)
        self.assertIn("LLMH_KV_ONDEMAND=1", page)
        self.assertIn("promote B", page)
        # lower wall time is good, lower throughput is bad
        self.assertIn('<td class="good">-10.00%</td>', page)
        self.assertIn('<td class="bad">-10.00%</td>', page)
        self.assertIn("1 not ok", page)

    def test_run_text_is_scrubbed_and_escaped(self):
        page = bench_report.render(SUMMARY)
        self.assertNotIn("192.0.2.10", page)
        self.assertNotIn("someone", page)
        self.assertIn("~/llm/serve.log", page)
        self.assertIn("&lt;b&gt;", page)
        self.assertIn("127.0.0.1", bench_report.scrub("http://127.0.0.1:8011"))

    def test_a_only_has_no_b_columns(self):
        page = bench_report.render({**SUMMARY, "env_b": None})
        self.assertNotIn("B vs A", page)
        self.assertIn("not run", page)

    def test_machine_state_keeps_only_categorical_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.json"
            states = Path(tmp) / "machine_state.jsonl"
            summary.write_text(json.dumps(SUMMARY), encoding="utf-8")
            states.write_text(
                json.dumps(
                    {
                        "when": "before",
                        "power": "AC Power",
                        "pressure": "normal",
                        "swap_pct": 12,
                        "gpu_lock": "free",
                        "light_jobs": "none",
                        "verdict": "free",
                        "host": "example-host",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(summary),
                    "--machine-state",
                    str(states),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        self.assertIn("Machine state", out)
        self.assertIn("AC Power", out)
        self.assertNotIn("example-host", out)


if __name__ == "__main__":
    unittest.main()
