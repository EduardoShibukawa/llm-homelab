/**
 * config.ts — pure parser for the engine's `GET /config` payload.
 *
 * The engine exposes the active LLMH_* environment flags as JSON, e.g.:
 *   {"LLMH_BACKEND":"metal","LLMH_BATCH_DECODE":"1", ...}
 * or wrapped: {"config": {...}}. No I/O here so it is unit-testable and safe
 * to re-export into the Vite browser bundle.
 */

export type EngineConfig = Record<string, string>;

const PREFIX = "LLMH_";

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function stringify(v: unknown): string {
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return "";
}

/**
 * Normalize the /config payload to a flat map of LLMH_* keys -> string values.
 * Returns null when the payload is not an object or carries no LLMH_* keys,
 * so the UI can degrade gracefully when the engine is offline or the schema
 * changes.
 */
export function parseEngineConfig(raw: unknown): EngineConfig | null {
  if (!isObj(raw)) return null;
  const source = isObj(raw["config"]) ? (raw["config"] as Record<string, unknown>) : raw;
  const out: EngineConfig = {};
  for (const [key, value] of Object.entries(source)) {
    if (!key.startsWith(PREFIX)) continue;
    const s = stringify(value);
    if (s !== "") out[key] = s;
  }
  return Object.keys(out).length > 0 ? out : null;
}
