import { describe, expect, test } from "bun:test";
import { flattenContent, mapMessage, mapMessages } from "./messages";

describe("flattenContent", () => {
  test("passes strings through", () => {
    expect(flattenContent("hello")).toBe("hello");
  });

  test("joins text parts of an array", () => {
    expect(
      flattenContent([
        { type: "text", text: "a" },
        { type: "text", text: "b" },
      ]),
    ).toBe("a\nb");
  });

  test("handles empty/null content", () => {
    expect(flattenContent(null)).toBe("");
    expect(flattenContent(undefined)).toBe("");
  });
});

describe("mapMessage", () => {
  test("maps a full agentsview message", () => {
    const m = mapMessage({
      id: 433954,
      session_id: "opencode:ses_x",
      ordinal: 0,
      role: "user",
      content: "hello",
    });
    expect(m).toEqual({ id: 433954, ordinal: 0, role: "user", content: "hello" });
  });

  test("returns null for malformed entries", () => {
    expect(mapMessage(null)).toBeNull();
    expect(mapMessage({ role: "", content: "" })).toBeNull();
  });
});

describe("mapMessages", () => {
  test("maps a messages payload, skipping malformed entries", () => {
    const msgs = mapMessages({
      messages: [
        { ordinal: 0, role: "user", content: "a" },
        "garbage",
        { ordinal: 1, role: "assistant", content: [{ type: "text", text: "b" }] },
      ],
    });
    expect(msgs).toHaveLength(2);
    expect(msgs![1].content).toBe("b");
  });

  test("returns null when messages is missing or not an array", () => {
    expect(mapMessages(null)).toBeNull();
    expect(mapMessages({})).toBeNull();
    expect(mapMessages({ messages: "x" })).toBeNull();
  });
});
