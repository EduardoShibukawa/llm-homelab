import { describe, expect, test } from "bun:test";
import {
  buildPlaygroundPayload,
  normalizePlaygroundRequest,
  parsePlaygroundResult,
} from "./playground";

const RAW_OK = {
  id: "cmpl-1",
  object: "chat.completion",
  created: 1,
  model: "qwen4_moe",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "42", reasoning_content: "thinking…" },
      finish_reason: "stop",
    },
  ],
  usage: {
    prompt_tokens: 100,
    completion_tokens: 50,
    total_tokens: 150,
    completion_tokens_details: { reasoning_tokens: 20 },
    prompt_tokens_details: { cached_tokens: 80 },
  },
};

describe("buildPlaygroundPayload", () => {
  test("maps effort to reasoning_effort and builds messages", () => {
    const payload = buildPlaygroundPayload({
      prompt: "hi",
      system: "you are brief",
      effort: "xhigh",
      temperature: 0.3,
      maxTokens: 256,
    });
    expect(payload["reasoning_effort"]).toBe("xhigh");
    expect(payload["temperature"]).toBe(0.3);
    expect(payload["max_tokens"]).toBe(256);
    expect(payload["stream"]).toBe(false);
    const messages = payload["messages"] as Array<Record<string, unknown>>;
    expect(messages).toHaveLength(2);
    expect(messages[0]).toEqual({ role: "system", content: "you are brief" });
    expect(messages[1]).toEqual({ role: "user", content: "hi" });
  });

  test("omits the system message when blank", () => {
    const payload = buildPlaygroundPayload({
      prompt: "hi",
      system: "   ",
      effort: "off",
      temperature: 0.7,
      maxTokens: 128,
    });
    const messages = payload["messages"] as Array<Record<string, unknown>>;
    expect(messages).toHaveLength(1);
    expect(messages[0]).toEqual({ role: "user", content: "hi" });
  });
});

describe("normalizePlaygroundRequest", () => {
  test("accepts a valid body", () => {
    const req = normalizePlaygroundRequest({
      prompt: "hello",
      system: "",
      effort: "low",
      temperature: 0.2,
      max_tokens: 1024,
    });
    expect(req).not.toBeNull();
    expect(req!.effort).toBe("low");
    expect(req!.maxTokens).toBe(1024);
  });

  test("rejects a missing/empty prompt", () => {
    expect(normalizePlaygroundRequest({})).toBeNull();
    expect(normalizePlaygroundRequest({ prompt: "   " })).toBeNull();
    expect(normalizePlaygroundRequest(null)).toBeNull();
  });

  test("clamps invalid effort/temperature/max_tokens", () => {
    const req = normalizePlaygroundRequest({
      prompt: "hi",
      effort: "nonsense",
      temperature: 99,
      max_tokens: -5,
    });
    expect(req!.effort).toBe("high");
    expect(req!.temperature).toBe(0.7);
    expect(req!.maxTokens).toBe(512);
  });

  test("caps max_tokens at 8192", () => {
    const req = normalizePlaygroundRequest({ prompt: "hi", max_tokens: 99999 });
    expect(req!.maxTokens).toBe(8192);
  });
});

describe("parsePlaygroundResult", () => {
  test("extracts token split and throughput", () => {
    const result = parsePlaygroundResult(RAW_OK, 2000);
    expect(result.ok).toBe(true);
    expect(result.content).toBe("42");
    expect(result.reasoningContent).toBe("thinking…");
    expect(result.finishReason).toBe("stop");
    expect(result.promptTokens).toBe(100);
    expect(result.completionTokens).toBe(50);
    expect(result.reasoningTokens).toBe(20);
    expect(result.contentTokens).toBe(30);
    expect(result.cachedTokens).toBe(80);
    expect(result.wallS).toBe(2);
    expect(result.tokPerSec).toBe(25);
  });

  test("handles missing reasoning tokens as zero", () => {
    const raw = {
      choices: [{ message: { content: "hi" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 10, completion_tokens: 5 },
    };
    const result = parsePlaygroundResult(raw, 1000);
    expect(result.contentTokens).toBe(5);
    expect(result.reasoningTokens).toBeNull();
    expect(result.tokPerSec).toBe(5);
  });

  test("returns error for a non-object / malformed response", () => {
    expect(parsePlaygroundResult(null, 100).ok).toBe(false);
    expect(parsePlaygroundResult(null, 100).error).toBe("empty response");
    const empty = parsePlaygroundResult("not json", 100);
    expect(empty.ok).toBe(false);
  });
});
