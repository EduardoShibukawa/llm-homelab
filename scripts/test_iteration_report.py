"""iteration_report.py: report rules, search and the PR check, with a fake GitHub GET.

Run: python3 -m unittest scripts/test_iteration_report.py
"""

import base64
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iteration_report as ir  # noqa: E402

EXPECTED = "| Metric | Expected |\n|---|---|\n| peak_memory_mb | <= -30% |\n| agg_tok_s | >= -2% |"


def report(n=1, outcome="partly", change="KV pages on demand.", **over):
    front = {"kind": "iteration", "spec": "LH-I001-S02", "n": str(n), "date": "2027-01-05",
             "scenario": "batch8x8k", "env_a": '""', "env_b": '"LLMH_KV_ONDEMAND=1"',
             "git_sha": "abc1234", "runs": "[5100]",
             "expected_hash": ir.expected_hash(f"## Expected\n{EXPECTED}\n"),
             "outcome": outcome, "decision": "keep_behind_flag"}
    front.update(over)
    head = "\n".join(f"{k}: {v}" for k, v in front.items() if v is not None)
    results = ("| Metric | A | B | Delta |\n|---|---|---|---|\n"
               "| peak_memory_mb | 20000 | 12000 | -40% |\n| agg_tok_s | 100 | 92 | -8% |")
    parts = [change, EXPECTED, results, "Memory met, throughput missed.", "Keep.", "Batch."]
    body = "".join(f"\n## {s}\n{t}\n" for s, t in zip(ir.SECTIONS, parts))
    return f"---\n{head}\n---\n{body}"


DONE = {"status": "completed", "conclusion": "success"}


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / ir.REPORTS).mkdir(parents=True)

    def write(self, text, n=1):
        path = self.root / ir.REPORTS / f"2027-01-05-LH-I001-S02-{n}.md"
        path.write_text(text)
        return path

    def assertRejected(self, text, needle, n=1):
        errors = ir.errors_in(self.write(text, n))
        self.assertTrue(any(needle in e for e in errors), errors)


class CheckTest(Base):
    def test_accepts_valid_report(self):
        self.assertEqual(ir.errors_in(self.write(report())), [])

    def test_rejects_missing_field(self):
        self.assertRejected(report(scenario=None), "missing field: scenario")

    def test_rejects_missing_section(self):
        self.assertRejected(report().replace("## Next", "## Later"), "missing section: Next")

    def test_rejects_wrong_outcome(self):
        self.assertRejected(report(outcome="met"), "the tables give partly")

    def test_rejects_changed_expected(self):
        self.assertRejected(report().replace("<= -30%", "<= -10%"), "expected_hash")

    def test_rejects_leak(self):
        self.assertRejected(report(change="see /Users/someone/run.log"), "home path")
        self.assertRejected(report(change="server at " + ".".join(["10", "1", "2", "3"])), "IPv4")

    def test_rejects_missing_earlier_link(self):
        self.write(report())
        self.assertRejected(report(n=2), "must link an earlier report", n=2)
        linked = report(n=2, change="From [1](2027-01-05-LH-I001-S02-1.md).")
        self.assertEqual(ir.errors_in(self.write(linked, 2)), [])

    def test_rejects_bad_tables(self):
        no_separator = report().replace("|---|---|\n| peak", "| peak", 1)
        self.assertRejected(no_separator, "separator")
        self.assertRejected(report().replace("| 20000 | 12000 |", "| 20000 | inf |"), "finite")

    def test_find_matches_scenario_sha_env(self):
        path = self.write(report())
        env = "LLMH_KV_ONDEMAND=1"
        self.assertEqual(ir.find(self.root, "batch8x8k", "abc1234ff", "", env), [path])
        for args in (("session8k", "abc1234", "", env), ("batch8x8k", "fff1234", "", env),
                     ("batch8x8k", "abc1234", "", "")):
            self.assertEqual(ir.find(self.root, *args), [])


class RunTest(Base):
    def get(self, run, then=None):
        def fake(endpoint):
            if "/contents/" in endpoint:
                return {"content": base64.b64encode(then.encode()).decode()}
            return run
        return fake

    def test_check_run_bench_title(self):
        path = self.write(report())
        run = dict(DONE, path=ir.BENCH_WORKFLOW,
                   display_title=f"llmh bench batch8x8k ({ir.label_of(path)})")
        self.assertEqual(ir.run_errors("o/r", "1", self.get(run), report=path), [])
        for change in ({"path": ".github/workflows/secret-scan.yml"}, {"status": "in_progress"},
                       {"conclusion": "failure"},
                       {"display_title": f"llmh bench session8k ({ir.label_of(path)})"}):
            bad = dict(run, **change)
            self.assertTrue(ir.run_errors("o/r", "1", self.get(bad), report=path), change)
        self.assertTrue(ir.run_errors("o/r", "1", self.get(run), label="other"))

    def test_check_run_rejects_expected_changed_at_head(self):
        path = self.write(report())
        run = dict(DONE, path=".github/workflows/cuda-colab.yml", head_sha="abc", display_title="x")
        same = ir.run_errors("o/r", "1", self.get(run, report()), report=path, root=self.root)
        self.assertEqual(same, [])
        old = report().replace("<= -30%", "<= -10%")
        errors = ir.run_errors("o/r", "1", self.get(run, old), report=path, root=self.root)
        self.assertIn("changed after", errors[0])


class PrTest(Base):
    def get(self, files, labels=("bench",), created="2027-01-06T00:00:00Z"):
        def fake(endpoint):
            if "/files" in endpoint:
                return [{"filename": f, "status": "added"} for f in files]
            if "/actions/runs/" in endpoint:
                title = f"llmh bench x ({ir.label_of(ir.report_files(self.root)[0])})"
                return dict(DONE, path=ir.BENCH_WORKFLOW,
                            display_title=title.replace(" x ", " batch8x8k "))
            return {"created_at": created, "labels": [{"name": n} for n in labels]}
        return fake

    def test_pr_bench_without_report_fails(self):
        errors = ir.pr_errors("o/r", 1, self.get(["README.md"]), self.root)
        self.assertIn("needs an iteration report", errors[0])

    def test_pr_with_report_passes(self):
        path = self.write(report())
        files = [path.relative_to(self.root).as_posix()]
        self.assertEqual(ir.pr_errors("o/r", 1, self.get(files), self.root), [])

    def test_pr_report_in_subfolder_fails(self):
        errors = ir.pr_errors("o/r", 1, self.get([f"{ir.REPORTS}/sub/x.md"]), self.root)
        self.assertIn("directly in", errors[0])

    def test_pr_done_spec_accepts_report_on_main(self):
        self.write(report(spec="LH-I001-S02"))
        (self.root / "a.spec.md").write_text(
            "---\nid: LH-I001-S02\nstate: done\n---\n## Decision (A/B)\nA vs B.\n")
        errors = ir.pr_errors("o/r", 1, self.get(["a.spec.md"], labels=()), self.root)
        self.assertEqual(errors, [])

    def test_pr_before_cutoff_passes(self):
        get = self.get(["README.md"], created="2026-12-23T00:00:00Z")
        self.assertEqual(ir.pr_errors("o/r", 1, get, self.root), [])

    def test_pr_done_spec_with_decision_needs_its_report(self):
        (self.root / "a.spec.md").write_text(
            "---\nid: LH-I001-S04\nstate: done\n---\n## Decision (A/B)\nA vs B.\n")
        errors = ir.pr_errors("o/r", 1, self.get(["a.spec.md"], labels=()), self.root)
        self.assertIn("no iteration report for LH-I001-S04", errors[0])


if __name__ == "__main__":
    unittest.main()
