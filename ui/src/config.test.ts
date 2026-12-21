import { describe, expect, test } from "bun:test";
import { classifyFlag } from "./config";

describe("classifyFlag", () => {
  test("BATCH_DECODE=1 is otimizado", () => {
    expect(classifyFlag("LLMH_BATCH_DECODE", "1")).toBe("otimizado");
  });

  test("PREFIX_CACHE_MAX_MB >= 6144 is otimizado, below is ajustar", () => {
    expect(classifyFlag("LLMH_PREFIX_CACHE_MAX_MB", "6144")).toBe("otimizado");
    expect(classifyFlag("LLMH_PREFIX_CACHE_MAX_MB", "2048")).toBe("ajustar");
  });

  test("missing indexer flag with large context is ajustar", () => {
    expect(classifyFlag("LLMH_QSA_INDEXER", "0")).toBe("ajustar");
    expect(classifyFlag("LLMH_QSA_INDEXER", "1")).toBe("otimizado");
  });

  test("unset flags fall back to padrão", () => {
    expect(classifyFlag("LLMH_BACKEND", undefined)).toBe("padrão");
    expect(classifyFlag("LLMH_UNKNOWN", undefined)).toBe("padrão");
  });

  test("PREFIX_CACHE off is ajustar (regression risk)", () => {
    expect(classifyFlag("LLMH_PREFIX_CACHE", "0")).toBe("ajustar");
    expect(classifyFlag("LLMH_PREFIX_CACHE", "1")).toBe("otimizado");
  });
});
