import { describe, expect, test } from "bun:test";
import { mapSession } from "./sessions";

const SAMPLE = {
  id: "antigravity-cli:f492aeaa-025b-4434-a4c9-42e21c1c2c51",
  project: "llm_homelab",
  agent: "antigravity-cli",
  display_name: "Validation AgentsView Refactor Execution",
  started_at: "2026-12-21T16:18:39.745569Z",
  ended_at: "2026-12-21T22:37:51.539549Z",
  message_count: 476,
  total_output_tokens: 176684,
  health_score: 87,
  health_grade: "B",
  outcome: "unknown",
};

describe("mapSession", () => {
  test("maps a full agentsview session to a slim row", () => {
    const s = mapSession(SAMPLE);
    expect(s).not.toBeNull();
    expect(s!.id).toBe(SAMPLE.id);
    expect(s!.agent).toBe("antigravity-cli");
    expect(s!.message_count).toBe(476);
    expect(s!.health_grade).toBe("B");
    expect(s!.outcome).toBe("unknown");
  });

  test("falls back to id for missing display_name/agent", () => {
    const s = mapSession({ id: "codex:abc" });
    expect(s!.display_name).toBe("codex:abc");
    expect(s!.agent).toBe("unknown");
    expect(s!.message_count).toBeNull();
  });

  test("returns null without an id or for non-objects", () => {
    expect(mapSession(null)).toBeNull();
    expect(mapSession({ display_name: "x" })).toBeNull();
    expect(mapSession("nope")).toBeNull();
  });
});
