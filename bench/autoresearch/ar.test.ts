import { describe, expect, test } from "bun:test";
import {
  applyThinkingAndSampling,
  armTargetDir,
  augmentPromptDiversity,
  evaluateBenchSample,
  extractMetalKernelNames,
  extractPriorHypotheses,
  validateGateName,
  validatePort,
  validateTemperature,
} from "./ar.ts";

describe("autoresearch validators", () => {
  test("accepts only the 8 PACK_GATES", () => {
    expect(validateGateName("idxb_sparse")).toBe("idxb_sparse");
    expect(validateGateName("v15_spec")).toBe("v15_spec");
    expect(() => validateGateName("unknown_gate")).toThrow();
    expect(() => validateGateName(undefined)).toThrow();
  });

  test("validates ports and temperatures", () => {
    expect(validatePort("18099", 65534)).toBe(18099);
    expect(() => validatePort("0")).toThrow();
    expect(() => validatePort("65535", 65534)).toThrow();
    expect(() => validatePort("abc")).toThrow();
    expect(validateTemperature("0.7")).toBe(0.7);
    expect(() => validateTemperature("2.5")).toThrow();
    expect(() => validateTemperature("-1")).toThrow();
  });

  test("computes per-arm CARGO_TARGET_DIR", () => {
    expect(armTargetDir("/tmp/out/cand", "/tmp/target/")).toBe("/tmp/target/cand");
    expect(armTargetDir("/tmp/out/tree", undefined)).toBeUndefined();
  });
});

describe("diversity and dynamic kernel extraction", () => {
  const samplePrompt = [
    "Optimize this file:",
    "```metal",
    "kernel void k_alpha(device float* x [[buffer(0)]]) {}",
    "kernel void k_beta(device float* x [[buffer(0)]]) {}",
    "```",
    "1\t2026-12-26T23:58:09Z\tmodel:1\tREVERT\tmin_gain\t100.0\t101.0\t0.01\t1\t600.0\tTry vectorizing k_alpha",
  ].join("\n");

  test("extracts kernel names dynamically from any target file", () => {
    expect(extractMetalKernelNames(samplePrompt)).toEqual(["k_alpha", "k_beta"]);
  });

  test("extracts unique prior hypotheses from ledger rows", () => {
    const dup = `${samplePrompt}\n2\t2026-12-27T00:08:09Z\tmodel:2\tREVERT\tmin_gain\t100.0\t100.5\t0.005\t1\t600.0\tTry vectorizing k_alpha`;
    expect(extractPriorHypotheses(dup)).toEqual(["Try vectorizing k_alpha"]);
  });

  test("appends DO NOT REPEAT directive with rotated kernel focus", () => {
    const payload: Record<string, unknown> = {
      messages: [{ role: "user", content: samplePrompt }],
    };
    augmentPromptDiversity(payload);
    const out = (payload.messages as Array<{ content: string }>)[0].content;
    expect(out).toContain("DO NOT REPEAT");
    expect(out).toContain("Try vectorizing k_alpha");
    expect(out).toContain("`k_beta`");
  });

  test("injects thinking_budget=0 as enable_thinking=false and raises temperature", () => {
    const payload: Record<string, unknown> = { temperature: 0 };
    applyThinkingAndSampling(payload, 0, 0.7);
    expect(payload.enable_thinking).toBe(false);
    expect(payload.chat_template_kwargs).toEqual({ enable_thinking: false });
    expect(payload.temperature).toBe(0.7);
    expect(payload.top_p).toBe(0.9);
  });
});

describe("evaluateBenchSample", () => {
  test("requests retry when gpu clock is below floor", () => {
    const res = evaluateBenchSample(
      {
        power: "AC Power",
        valid: true,
        gpu_mhz_active_mean: 820.4,
        ctx: { "1k": { all_ok: true, median_decode_tok_s: 95.1, median_ttft_s: 1.0 } },
      },
      "1k",
      900,
      "cand",
    );
    expect(res.ok).toBe(false);
    expect(res.retry).toBe(true);
    expect(res.reason).toContain("gpu_clock_below_floor");
  });

  test("returns clean JSON payload when valid and above clock floor", () => {
    const res = evaluateBenchSample(
      {
        power: "AC Power",
        valid: true,
        gpu_mhz_active_mean: 1180.26,
        ctx: { "1k": { all_ok: true, median_decode_tok_s: 104.5, median_ttft_s: 0.95 } },
      },
      "1k",
      900,
      "tree",
    );
    expect(res.ok).toBe(true);
    expect(res.payload).toEqual({
      decode_tok_s: 104.5,
      ttft_s: 0.95,
      gpu_mhz: 1180.3,
      ctx: "1k",
      arm: "tree",
    });
  });
});
