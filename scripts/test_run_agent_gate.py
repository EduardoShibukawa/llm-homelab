"""Unit tests for scripts/run_agent_gate.py (no GPU, no real serve)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_agent_gate.py"


def load_module():
    spec = importlib.util.spec_from_file_location("run_agent_gate_mod", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_args(port: int = 8011) -> argparse.Namespace:
    return argparse.Namespace(
        host="127.0.0.1",
        port=port,
        model_path="/nonexistent/model",
        lock="/tmp/llmh-pack-test.lock",
        sha="deadbeef",
    )


class ConfigHelpersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_m2b_flags_off_keys_and_values(self):
        self.assertEqual(
            self.mod.M2B_FLAGS_OFF,
            {
                "LLMH_KV_ONDEMAND": "0",
                "LLMH_TRUNK_KV_FOLLOWS_BATCH": "0",
                "LLMH_PREFIX_PAGES": "0",
                "LLMH_PREFILL_ADAPTIVE_CHUNK": "0",
            },
        )

    def test_load_base_env_has_promoted_flags(self):
        env = self.mod.load_base_env()
        self.assertEqual(env.get("LLMH_KV_ONDEMAND"), "1")
        self.assertEqual(env.get("LLMH_TRUNK_KV_FOLLOWS_BATCH"), "1")
        self.assertEqual(env.get("LLMH_PREFIX_PAGES"), "1")
        self.assertEqual(env.get("LLMH_PREFILL_ADAPTIVE_CHUNK"), "1")
        self.assertEqual(env.get("LLMH_BATCH_CAP"), "65536")
        self.assertEqual(env.get("LLMH_MAX_BATCH_SLOTS"), "4")

    def test_git_sha_explicit_strips_whitespace(self):
        self.assertEqual(self.mod.git_sha("  abc123\n"), "abc123")


class GateRunLlmhTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_parses_final_json_line_and_passes(self):
        fake_proc = mock.MagicMock()
        fake_run = mock.Mock(returncode=0, stdout='log line\n{"pass": 18, "total": 20}\n', stderr="")
        with (
            mock.patch.object(self.mod, "start_serve", return_value=(fake_proc, None)),
            mock.patch.object(self.mod, "wait_health"),
            mock.patch.object(self.mod, "stop_serve"),
            mock.patch.object(self.mod.subprocess, "run", return_value=fake_run),
            tempfile.TemporaryDirectory() as td,
        ):
            passed, result = self.mod.gate_run_llmh(make_args(), Path(td))
        self.assertTrue(passed)
        self.assertEqual(result, {"tasks": 20, "completed": 20, "errors": 0, "solved": 18})

    def test_fails_on_nonzero_returncode(self):
        fake_proc = mock.MagicMock()
        fake_run = mock.Mock(returncode=2, stdout="", stderr="boom")
        with (
            mock.patch.object(self.mod, "start_serve", return_value=(fake_proc, None)),
            mock.patch.object(self.mod, "wait_health"),
            mock.patch.object(self.mod, "stop_serve"),
            mock.patch.object(self.mod.subprocess, "run", return_value=fake_run),
            tempfile.TemporaryDirectory() as td,
        ):
            passed, result = self.mod.gate_run_llmh(make_args(), Path(td))
        self.assertFalse(passed)
        self.assertEqual(result["errors"], 1)


class GateGreenfieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_reads_mocked_meta_json(self):
        fake_proc = mock.MagicMock()

        def fake_subproc(cmd, **kwargs):
            out_prefix = cmd[cmd.index("--out-prefix") + 1]
            meta = {"rounds": [{"desktop_png": "desk.png", "vision_desktop": {"ok": True}}]}
            Path(f"{out_prefix}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(self.mod, "start_serve", return_value=(fake_proc, None)),
            mock.patch.object(self.mod, "wait_health"),
            mock.patch.object(self.mod, "stop_serve"),
            mock.patch.object(self.mod.subprocess, "run", side_effect=fake_subproc),
            tempfile.TemporaryDirectory() as td,
        ):
            passed, result = self.mod.gate_greenfield(make_args(), Path(td))
        self.assertTrue(passed)
        self.assertEqual(result, {"pages": 1, "vision_failures": 0})

    def test_fails_when_meta_missing(self):
        fake_proc = mock.MagicMock()
        fake_run = mock.Mock(returncode=0, stdout="", stderr="")
        with (
            mock.patch.object(self.mod, "start_serve", return_value=(fake_proc, None)),
            mock.patch.object(self.mod, "wait_health"),
            mock.patch.object(self.mod, "stop_serve"),
            mock.patch.object(self.mod.subprocess, "run", return_value=fake_run),
            tempfile.TemporaryDirectory() as td,
        ):
            passed, result = self.mod.gate_greenfield(make_args(), Path(td))
        self.assertFalse(passed)
        self.assertEqual(result, {"pages": 0, "vision_failures": 1})


class GateAbTtftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_passes_within_10pct_and_uses_cold_cache(self):
        seen_envs = []

        def fake_side(args, label, extra_env):
            seen_envs.append(dict(extra_env))
            ttft = 2.0 if label.endswith("-a") else 2.15
            return {"runs": 3, "ttft_s_median": ttft}

        with mock.patch.object(self.mod, "run_ab_ttft_side", side_effect=fake_side):
            passed, result = self.mod.gate_ab_ttft(make_args(), Path("/tmp"))
        self.assertTrue(passed)
        self.assertEqual(result, {"reps": 3, "ttft_a_s": 2.0, "ttft_b_s": 2.15})
        self.assertEqual(seen_envs[0].get("LLMH_PREFIX_CACHE"), "off")
        self.assertEqual(seen_envs[1].get("LLMH_PREFIX_CACHE"), "off")

    def test_fails_above_10pct(self):
        def fake_side(args, label, extra_env):
            ttft = 2.0 if label.endswith("-a") else 2.30
            return {"runs": 3, "ttft_s_median": ttft}

        with mock.patch.object(self.mod, "run_ab_ttft_side", side_effect=fake_side):
            passed, _ = self.mod.gate_ab_ttft(make_args(), Path("/tmp"))
        self.assertFalse(passed)


class GateTelemetryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_passes_with_deterministic_lead_dequeue(self):
        fake_proc = mock.MagicMock()
        m0 = {
            "requests_total": 0,
            "runtime": {
                "queue_depth": 0,
                "admission": {"admit_ok": 0},
                "memory_ledger": {"trunk_kv_mb": 1720.0, "total_mb": 1720.0},
            },
        }
        m_lead = {
            "requests_total": 1,
            "runtime": {
                "queue_depth": 0,
                "admission": {"admit_ok": 0},
                "memory_ledger": {"trunk_kv_mb": 1720.0, "total_mb": 1720.0},
            },
        }
        m1 = {
            "requests_total": 3,
            "runtime": {
                "queue_depth": 0,
                "admission": {"admit_ok": 2},
                "memory_ledger": {
                    "trunk_kv_mb": 1720.0,
                    "batch_pool_contiguous_mb": 0.0,
                    "batch_pool_pages_used_mb": 0.0,
                    "prefix_cache_mb": 0.0,
                    "prefill_workspace_mb": 0.0,
                    "snapshot_copies_mb": 0.0,
                    "total_mb": 1720.0,
                },
            },
        }
        with (
            mock.patch.object(self.mod, "start_serve", return_value=(fake_proc, None)),
            mock.patch.object(self.mod, "wait_health"),
            mock.patch.object(self.mod, "stop_serve"),
            mock.patch.object(self.mod, "chat_once", return_value={"choices": []}),
            mock.patch.object(self.mod, "fetch_metrics", side_effect=[m0, m_lead, m1]),
            tempfile.TemporaryDirectory() as td,
        ):
            passed, result = self.mod.gate_telemetry(make_args(), Path(td))
        self.assertTrue(passed)
        self.assertEqual(
            result,
            {
                "requests_bench": 3,
                "requests_metrics": 3,
                "admissions_bench": 2,
                "admissions_metrics": 2,
                "ledger_sum_mb": 1720.0,
                "ledger_total_mb": 1720.0,
            },
        )


if __name__ == "__main__":
    unittest.main()
