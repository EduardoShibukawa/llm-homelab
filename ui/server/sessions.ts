/**
 * sessions.ts — pure mapper from an `agentsview` session record to the slim
 * shape the dashboard renders. No I/O here so it is unit-testable and safe to
 * re-export into the Vite browser bundle.
 */

export interface SessionRow {
  id: string;
  agent: string;
  display_name: string;
  started_at: string | null;
  ended_at: string | null;
  message_count: number | null;
  total_output_tokens: number | null;
  health_score: number | null;
  health_grade: string | null;
  outcome: string | null;
}

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function str(v: unknown): string | null {
  return typeof v === "string" ? v : null;
}

function num(v: unknown): number | null {
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string") {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

/** Map one agentsview session JSON object to a SessionRow, or null if it lacks an id. */
export function mapSession(raw: unknown): SessionRow | null {
  if (!isObj(raw)) return null;
  const id = str(raw["id"]);
  if (!id) return null;
  return {
    id,
    agent: str(raw["agent"]) ?? "unknown",
    display_name: str(raw["display_name"]) ?? id,
    started_at: str(raw["started_at"]),
    ended_at: str(raw["ended_at"]),
    message_count: num(raw["message_count"]),
    total_output_tokens: num(raw["total_output_tokens"]),
    health_score: num(raw["health_score"]),
    health_grade: str(raw["health_grade"]),
    outcome: str(raw["outcome"]),
  };
}
