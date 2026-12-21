import { describe, expect, test } from "bun:test";
import { parseEngineConfig } from "./config";

describe("parseEngineConfig", () => {
  test("extracts LLMH_* keys from a flat payload", () => {
    const cfg = parseEngineConfig({
      LLMH_BACKEND: "metal",
      LLMH_BATCH_DECODE: "1",
      OTHER: "ignored",
    });
    expect(cfg).toEqual({ LLMH_BACKEND: "metal", LLMH_BATCH_DECODE: "1" });
  });

  test("unwraps a nested {config: {...}} payload", () => {
    const cfg = parseEngineConfig({ config: { LLMH_MTP_DEPTH: "4" } });
    expect(cfg).toEqual({ LLMH_MTP_DEPTH: "4" });
  });

  test("coerces numeric/boolean values to strings", () => {
    const cfg = parseEngineConfig({ LLMH_PREFIX_CACHE_MAX_MB: 6144, LLMH_FLAG: true });
    expect(cfg).toEqual({
      LLMH_PREFIX_CACHE_MAX_MB: "6144",
      LLMH_FLAG: "true",
    });
  });

  test("returns null for non-objects or payloads without LLMH_* keys", () => {
    expect(parseEngineConfig(null)).toBeNull();
    expect(parseEngineConfig("nope")).toBeNull();
    expect(parseEngineConfig({})).toBeNull();
    expect(parseEngineConfig({ OTHER: "x" })).toBeNull();
  });
});
