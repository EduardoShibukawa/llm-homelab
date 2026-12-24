"""Unit tests for ab_gate.py (LH-I001-S05 AC-1)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_gate  # noqa: E402

SHA = "a" * 40
WALL = "batch.batch_wall_s"
RATE = "batch.agg_tok_s"


def summary(a_wall=(100, 102, 104), b_wall=(90, 91, 92), sha=SHA, status="ok"):
    runs = [{"side": s, "rep": r, "rc": 0, "status": "ok"} for s in "AB" for r in (1, 2, 3)]
    runs[-1]["status"] = status
    return {
        "scenario": "batch8x8k",
        "git_sha": sha,
        "env_a": {},
        "env_b": {},
        "runs": runs,
        "metrics": [
            {"metric": WALL, "lower_is_better": True, "A_reps": list(a_wall), "B_reps": list(b_wall)},
            {"metric": RATE, "lower_is_better": False, "A_reps": [50, 51, 52], "B_reps": [55, 56, 57]},
        ],
    }


class AbGate(unittest.TestCase):
    def gate(self, data, *rules, baseline=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(data))
            argv = [str(path), "--sha", SHA, *rules]
            if baseline is not None:
                base = Path(tmp) / "base.json"
                base.write_text(json.dumps(baseline))
                argv += ["--baseline", str(base)]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = ab_gate.main(argv)
        line = out.getvalue().strip()
        self.assertTrue(line.startswith("LLMH_AB_GATE "), line)
        return code, json.loads(line.split(" ", 1)[1]).get("rule", "")

    def assertFails(self, needle, data, *rules, **kw):
        code, rule = self.gate(data, *rules, **kw)
        self.assertEqual(code, 1)
        self.assertIn(needle, rule)

    def test_passes_good_summary(self):
        code, _ = self.gate(summary(), "--reps", "3", "--all-ok", "--max", f"{WALL}=95",
                            "--min", f"{RATE}=55", "--max-spread", f"{WALL}=20",
                            "--no-worse", WALL, "--no-worse", RATE, "--max-delta", f"{WALL}=-5")
        self.assertEqual(code, 0)

    def test_fails_run_not_ok(self):
        self.assertFails("--all-ok", summary(status="error"), "--all-ok")

    def test_fails_missing_rep(self):
        data = summary()
        data["runs"].pop()
        self.assertFails("--reps 3", data, "--reps", "3")

    def test_fails_missing_metric(self):
        self.assertFails("missing metric", summary(), "--max", "batch.nope=1")
        self.assertFails("missing metric", summary(b_wall=(90, None, 92)), "--max", f"{WALL}=95")

    def test_fails_bound(self):
        self.assertFails("--max", summary(), "--max", f"{WALL}=80")
        self.assertFails("--min", summary(), "--min", f"{RATE}=60")
        self.assertFails("bad rule", summary(), "--max", WALL)
        self.assertFails("bad rule", summary(), "--unknown")

    def test_fails_worse_than_noise(self):
        self.assertFails("--no-worse", summary(b_wall=(110, 111, 112)), "--no-worse", WALL)
        self.assertEqual(self.gate(summary(b_wall=(105, 105, 105)), "--no-worse", WALL)[0], 0)

    def test_fails_delta(self):
        self.assertFails("--max-delta", summary(), "--max-delta", f"{WALL}=-50")

    def test_fails_spread(self):
        self.assertFails("--max-spread", summary(b_wall=(60, 90, 130)), "--max-spread", f"{WALL}=20")

    def test_fails_against_baseline(self):
        self.assertFails("baseline", summary(a_wall=(130, 131, 132)), "--no-worse", WALL,
                         baseline=summary())

    def test_fails_other_commit(self):
        self.assertFails("--sha", summary(sha="b" * 40))


if __name__ == "__main__":
    unittest.main()
