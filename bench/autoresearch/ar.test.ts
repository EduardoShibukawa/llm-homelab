import { describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  applyThinkingAndSampling,
  armTargetDir,
  augmentPromptDiversity,
  checkClockDrift,
  evaluateBenchSample,
  evaluateGpuTsSample,
  extractMetalKernelNames,
  extractPriorHypotheses,
  nextForwardedPromptSeq,
  parseGpuFreqActiveMhz,
  resolveSmokeGate,
  saveForwardedPrompt,
  shouldTriggerStage2,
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

describe("LH-I003-S04 2-stage funnel and clock guard", () => {
  test("routes smoke gate by target directory", () => {
    expect(resolveSmokeGate("engine/crates/gpu/src/verify/wide_qmv.metal")).toBe("v14_verify");
    expect(resolveSmokeGate("engine/crates/gpu/src/spec/frspec.metal")).toBe("v13b_mtp");
    expect(resolveSmokeGate("engine/crates/gpu/kernels/k_elem.metal")).toBe("v9_e2e");
  });

  test("enforces intra-pair GPU clock drift guard (<= 3%)", () => {
    expect(checkClockDrift(1000, 1025, 0.03)).toEqual({ ok: true, drift: 0.025 });
    expect(checkClockDrift(1000, 1040, 0.03)).toEqual({ ok: false, drift: 0.04 });
    expect(checkClockDrift(null, 1040, 0.03)).toEqual({ ok: true, drift: null });
  });

  test("parses gpufreq.py CSV preferring active samples", () => {
    const csv = [
      "unix_ms,active_pct,avg_active_mhz,gpu_w,OFF",
      "# freqs_mhz=444;612;1000;1398",
      "1000,5.0,444,1.2,100",
      "1100,85.0,1180,25.0,10",
      "1200,90.0,1220,28.0,5",
    ].join("\n");
    expect(parseGpuFreqActiveMhz(csv)).toBe(1200);
  });

  test("evaluates GPU-timestamp probe sample", () => {
    expect(
      evaluateGpuTsSample(
        { power: "AC Power", valid: true, verify3_tok_s_gpu: 112.3456, verify3_gpu_ms: 26.7033 },
        900,
        "cand",
        1180.5,
      ),
    ).toEqual({
      ok: true,
      payload: {
        verify3_tok_s_gpu: 112.346,
        verify3_gpu_ms: 26.7033,
        gpu_mhz: 1180.5,
        arm: "cand",
      },
    });
    const slowClock = evaluateGpuTsSample(
      { power: "AC Power", valid: true, verify3_tok_s_gpu: 100, verify3_gpu_ms: 30 },
      900,
      "cand",
      850,
    );
    expect(slowClock.ok).toBe(false);
    expect(slowClock.retry).toBe(true);
    const battery = evaluateGpuTsSample(
      { power: "Battery Power", valid: false, verify3_tok_s_gpu: 100, verify3_gpu_ms: 30 },
      900,
      "cand",
      1100,
    );
    expect(battery.ok).toBe(false);
  });

  test("promotes to Stage 2 only when all reps win and median gain >= minGain", () => {
    expect(
      shouldTriggerStage2(
        [
          { tree: 100, cand: 102 },
          { tree: 100, cand: 101.6 },
          { tree: 100, cand: 103 },
        ],
        3,
        0.015,
      ),
    ).toBe(true);
    // 2/3 win -> false
    expect(
      shouldTriggerStage2(
        [
          { tree: 100, cand: 105 },
          { tree: 100, cand: 99 },
          { tree: 100, cand: 105 },
        ],
        3,
        0.015,
      ),
    ).toBe(false);
    // 3/3 win but median gain < minGain -> false
    expect(
      shouldTriggerStage2(
        [
          { tree: 100, cand: 101 },
          { tree: 100, cand: 101.2 },
          { tree: 100, cand: 101.4 },
        ],
        3,
        0.015,
      ),
    ).toBe(false);
    // insufficient pairs -> false
    expect(shouldTriggerStage2([{ tree: 100, cand: 110 }], 3, 0.015)).toBe(false);
  });

  test("persists sanitized forwarded proxy payloads to prompts_sent/", () => {
    const tmp = mkdtempSync(path.join(os.tmpdir(), "ar-prompts-sent-"));
    try {
      const fakeHome = "/example/runner-home";
      expect(nextForwardedPromptSeq(tmp)).toBe(1);
      const file = saveForwardedPrompt(
        tmp,
        1,
        { messages: [{ role: "user", content: `path=${fakeHome}/repo` }], temperature: 0.7 },
        fakeHome,
      );
      expect(file.endsWith("prompts_sent/req-0001.json")).toBe(true);
      expect(nextForwardedPromptSeq(tmp)).toBe(2);
      const file2 = saveForwardedPrompt(
        tmp,
        nextForwardedPromptSeq(tmp),
        { messages: [{ role: "user", content: "second" }], temperature: 0.7 },
        fakeHome,
      );
      expect(file2.endsWith("prompts_sent/req-0002.json")).toBe(true);
      expect(nextForwardedPromptSeq(tmp)).toBe(3);
      const saved = readFileSync(file, "utf8");
      expect(saved).not.toContain(fakeHome);
      expect(saved).toContain("path=~/repo");
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
