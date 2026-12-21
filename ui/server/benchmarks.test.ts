import { describe, expect, test } from "bun:test";
import {
  summarizeBenchmarkFile,
  summarizeCodingBench,
  summarizeGreenfieldBench,
} from "./benchmarks";

const SESSION_BENCH = {
  label: "final_mixed_8k",
  config: { mode: "session", base_tokens: 8192 },
  status: "ok",
  session: {
    mode: "session",
    turns: [{ turn: 1 }, { turn: 2 }],
    summary: {
      cold_t1_ttft_s: 13.8962,
      warm_ttft_s_median: 1.3271,
      decode_tok_s_median: 86.68,
      cache_hit_ratio_mean: 0.929,
      swap_delta_mb: 0,
    },
  },
};

const QUALITY_BENCH = {
  label: "final_quality",
  config: { mode: "quality", base_tokens: 8192 },
  status: "ok",
  quality: {
    mode: "quality",
    passed: 5,
    total: 5,
    score: "5/5",
    results: [
      { ttft_s: 1.3262, decode_tok_s: 116.15 },
      { ttft_s: 1.3078, decode_tok_s: 106.78 },
    ],
  },
};

const BATCH_BENCH = {
  label: "s4_batch_on_c4",
  config: { mode: "batch", concurrency: 4 },
  status: "ok",
  batch: {
    mode: "batch",
    successes: 4,
    errors: 0,
    per_request: [
      { ttft_s: 23.0479, decode_tok_s: 102.41, cache_hit_ratio: null },
      { ttft_s: 11.4762, decode_tok_s: 108.06, cache_hit_ratio: 0.5 },
    ],
  },
};

const GREENFIELD_BENCH = {
  meta: { harness: "direct", suite: "spec_lru", model: "qwen4_moe" },
  results: [
    {
      id: "spec_lru",
      generation: {
        ttft_s: 5.708,
        tok_s: 73.6,
        usage: {
          prompt_tokens: 175,
          completion_tokens: 593,
          prompt_tokens_details: { cached_tokens: 175 },
        },
      },
      verification: { pass: true },
      judge: { parsed: { pass: true, score: 9 } },
      pass: { deterministic: true, judge: true },
    },
    {
      id: "spec_lru2",
      generation: {
        ttft_s: 4.292,
        tok_s: 80.0,
        usage: {
          prompt_tokens: 200,
          completion_tokens: 400,
          prompt_tokens_details: { cached_tokens: 100 },
        },
      },
      verification: { pass: true },
      judge: { parsed: { pass: true, score: 8 } },
      pass: { deterministic: true, judge: true },
    },
  ],
};

describe("summarizeCodingBench", () => {
  test("session mode maps summary fields and scales TTFT to ms", () => {
    const r = summarizeCodingBench("bench_coding_agent_final_mixed_8k.json", SESSION_BENCH);
    expect(r).not.toBeNull();
    expect(r!.kind).toBe("coding");
    expect(r!.mode).toBe("session");
    expect(r!.ttftMs).toBeCloseTo(13896.2, 1);
    expect(r!.decodeTokS).toBe(86.68);
    expect(r!.cacheHit).toBeCloseTo(0.929, 3);
    expect(r!.pass).toBe(true);
    expect(r!.count).toBe(2);
  });

  test("quality mode averages results and carries the score", () => {
    const r = summarizeCodingBench("bench_coding_agent_final_quality.json", QUALITY_BENCH);
    expect(r).not.toBeNull();
    expect(r!.mode).toBe("quality");
    expect(r!.ttftMs).toBeCloseTo(((1.3262 + 1.3078) / 2) * 1000, 1);
    expect(r!.decodeTokS).toBeCloseTo((116.15 + 106.78) / 2, 3);
    expect(r!.cacheHit).toBeNull();
    expect(r!.pass).toBe(true);
    expect(r!.score).toBe("5/5");
  });

  test("returns null for non-coding payloads", () => {
    expect(summarizeCodingBench("x.json", {})).toBeNull();
    expect(summarizeCodingBench("x.json", GREENFIELD_BENCH)).toBeNull();
  });

  test("batch mode averages per_request and derives successes/errors", () => {
    const r = summarizeCodingBench("bench_coding_agent_s4_batch_on_c4.json", BATCH_BENCH);
    expect(r).not.toBeNull();
    expect(r!.mode).toBe("batch");
    expect(r!.ttftMs).toBeCloseTo(((23.0479 + 11.4762) / 2) * 1000, 1);
    expect(r!.decodeTokS).toBeCloseTo((102.41 + 108.06) / 2, 3);
    expect(r!.cacheHit).toBeCloseTo(0.5, 3); // mean ignores null (only 0.5 counted)
    expect(r!.score).toBe("4/4");
    expect(r!.pass).toBe(true);
  });
});

describe("summarizeGreenfieldBench", () => {
  test("averages TTFT/tok_s/cache-hit and judge score", () => {
    const r = summarizeGreenfieldBench("greenfield_suite_spec_lru_judge.json", GREENFIELD_BENCH);
    expect(r).not.toBeNull();
    expect(r!.kind).toBe("greenfield");
    expect(r!.label).toBe("spec_lru");
    expect(r!.ttftMs).toBeCloseTo(((5.708 + 4.292) / 2) * 1000, 1);
    expect(r!.decodeTokS).toBeCloseTo((73.6 + 80.0) / 2, 3);
    // cache hit = mean(175/175, 100/200) = (1 + 0.5)/2 = 0.75
    expect(r!.cacheHit).toBeCloseTo(0.75, 3);
    expect(r!.pass).toBe(true);
    expect(r!.score).toBe("8.5/10");
  });

  test("returns null without meta or results", () => {
    expect(summarizeGreenfieldBench("x.json", { meta: {} })).toBeNull();
    expect(summarizeGreenfieldBench("x.json", { results: [] })).toBeNull();
  });
});

describe("summarizeBenchmarkFile", () => {
  test("dispatches by shape", () => {
    expect(summarizeBenchmarkFile("a.json", SESSION_BENCH)?.kind).toBe("coding");
    expect(summarizeBenchmarkFile("b.json", GREENFIELD_BENCH)?.kind).toBe("greenfield");
    expect(summarizeBenchmarkFile("c.json", { nope: 1 })).toBeNull();
    expect(summarizeBenchmarkFile("c.json", null)).toBeNull();
  });
});
