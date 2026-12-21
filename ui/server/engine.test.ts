import { describe, expect, test } from "bun:test";
import { formatUptime, parseEngineMetrics, swapRatio } from "./engine";

const SAMPLE = {
  uptime_s: 1510.771,
  pid: 17462,
  rss_mb: null,
  swap_total_mb: 12288.0,
  swap_used_mb: 10889.62,
  swap_free_mb: 1398.38,
  serve_process_count: 1,
  requests_total: 35,
  requests_ok: 6,
  requests_err: 0,
  gpu_oom_errors: 0,
};

describe("parseEngineMetrics", () => {
  test("parses a full engine /metrics payload", () => {
    const m = parseEngineMetrics(SAMPLE);
    expect(m).not.toBeNull();
    expect(m!.uptime_s).toBeCloseTo(1510.771, 3);
    expect(m!.pid).toBe(17462);
    expect(m!.rss_mb).toBeNull();
    expect(m!.serve_process_count).toBe(1);
    expect(m!.requests_total).toBe(35);
    expect(m!.gpu_oom_errors).toBe(0);
  });

  test("coerces numeric strings and rejects garbage fields", () => {
    const m = parseEngineMetrics({
      uptime_s: "90",
      serve_process_count: "2",
      requests_err: "not-a-number",
    });
    expect(m!.uptime_s).toBe(90);
    expect(m!.serve_process_count).toBe(2);
    expect(m!.requests_err).toBeNull();
  });

  test("returns null for non-objects and unknown payloads", () => {
    expect(parseEngineMetrics(null)).toBeNull();
    expect(parseEngineMetrics("uptime_s=1")).toBeNull();
    expect(parseEngineMetrics({ foo: "bar" })).toBeNull();
    expect(parseEngineMetrics([])).toBeNull();
  });
});

describe("swapRatio", () => {
  test("computes used/total ratio and clamps to 1", () => {
    expect(swapRatio(parseEngineMetrics(SAMPLE)!)).toBeCloseTo(10889.62 / 12288, 5);
    expect(swapRatio(parseEngineMetrics({ swap_total_mb: 0, swap_used_mb: 5 })!)).toBeNull();
    expect(swapRatio(parseEngineMetrics({ swap_total_mb: 100, swap_used_mb: 250 })!)).toBe(1);
    expect(swapRatio(parseEngineMetrics({ swap_total_mb: null, swap_used_mb: 5 })!)).toBeNull();
  });
});

describe("formatUptime", () => {
  test("renders human-readable durations", () => {
    expect(formatUptime(null)).toBe("—");
    expect(formatUptime(45)).toBe("45s");
    expect(formatUptime(90)).toBe("1m 30s");
    expect(formatUptime(3661)).toBe("1h 1m");
    expect(formatUptime(90061)).toBe("1d 1h");
  });
});
