"""Unit tests of the fit report in byte_budget.py, on a copy of the official config.json.

Run: python3 -m unittest -v scripts/test_byte_budget.py
"""

import contextlib
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import byte_budget  # noqa: E402

CONFIG = os.path.join(HERE, "testdata", "qwen4-35b-a3b.config.json")


def text_config():
    with open(CONFIG) as handle:
        return json.load(handle)["text_config"]


class ByteBudgetFitTest(unittest.TestCase):
    def test_parameter_breakdown_matches_the_published_size(self):
        p = byte_budget.param_breakdown(text_config())
        self.assertEqual((p["layers"], p["full_attn_layers"], p["linear_layers"]), (40, 10, 30))
        self.assertEqual(p["experts_total"], 256 * 3 * 2048 * 512 * 40)
        self.assertEqual(p["experts_active"], 8 * 3 * 2048 * 512 * 40)
        main = p["experts_total"] + p["trunk"] + p["embed"] + p["lm_head"] + p["mtp"]
        # the release post says ~35B main parameters (the engram is apart)
        self.assertTrue(34e9 < main < 37e9, main)

    def test_ceilings_follow_the_measured_numbers(self):
        fit = byte_budget.fit_report(text_config(), vram_gb=14.5, host_ram_gb=11.6, bw_gbs=238, tflops=47,
                                     pcie_gbs=12.3, expert_bits=2.5, trunk_bits=4.5, ctx=4096)
        per = fit["per_token"]
        self.assertEqual(per["total_bytes"], per["dense_bytes"] + per["expert_bytes"] + per["kv_bytes"])
        self.assertAlmostEqual(fit["ceiling"]["decode_tok_s"], 238e9 / per["total_bytes"], delta=0.1)
        self.assertAlmostEqual(fit["ceiling"]["prefill_tok_s"], 47e12 / per["flops"], delta=0.1)
        # halving the bandwidth halves the decode ceiling
        half = byte_budget.fit_report(text_config(), 14.5, 11.6, 119, 47, 12.3, 2.5, 4.5, ctx=4096)
        self.assertAlmostEqual(half["ceiling"]["decode_tok_s"] * 2, fit["ceiling"]["decode_tok_s"], delta=0.2)

    def test_fit_options(self):
        low = byte_budget.fit_report(text_config(), 14.5, 11.6, 238, 47, 12.3, expert_bits=2.5, trunk_bits=4.5)
        self.assertTrue(low["options"]["F1_all_in_vram"]["fits"])
        high = byte_budget.fit_report(text_config(), 14.5, 11.6, 238, 47, 12.3, expert_bits=4.5, trunk_bits=4.5)
        self.assertFalse(high["options"]["F1_all_in_vram"]["fits"])
        self.assertFalse(high["options"]["F2_gpu_expert_cache"]["fits"])  # 4.5-bit experts exceed 11.6 GB
        rates = high["options"]["F2_gpu_expert_cache"]["decode_ceiling_tok_s_by_hit_rate"]
        self.assertLess(rates["hit_50"], rates["hit_80"])
        self.assertLess(rates["hit_80"], rates["hit_95"])

    def test_cli_json_has_the_fit_block_only_when_asked(self):
        def run(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                byte_budget.main(["--config", CONFIG, "--json", *argv])
            return json.loads(out.getvalue())

        self.assertNotIn("fit", run())
        self.assertIn("F3_mixed_precision", run("--vram-gb", "14.5")["fit"]["options"])


if __name__ == "__main__":
    unittest.main()
