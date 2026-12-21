/**
 * engine.ts — typed parser for the engine's native `GET /metrics` payload.
 *
 * The Rust engine serves JSON (not Prometheus text) at /metrics, e.g.:
 *   {"uptime_s":1510.77,"pid":17462,"rss_mb":null,"swap_total_mb":12288.0,
 *    "swap_used_mb":10889.62,"swap_free_mb":1398.38,"serve_process_count":1,
 *    "requests_total":35,"requests_ok":6,"requests_err":0,"gpu_oom_errors":0}
 *
 * No I/O here: pure string/number coercion so it is unit-testable with `bun test`
 * and safe to re-export into the Vite browser bundle.
 */

export interface EngineMetrics {
  uptime_s: number | null;
  pid: number | null;
  rss_mb: number | null;
  swap_total_mb: number | null;
  swap_used_mb: number | null;
  swap_free_mb: number | null;
  serve_process_count: number | null;
  requests_total: number | null;
  requests_ok: number | null;
  requests_err: number | null;
  gpu_oom_errors: number | null;
}

function asNum(v: unknown): number | null {
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string") {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

/**
 * Parse the engine /metrics JSON into a normalized shape. Returns null when the
 * payload is not an object or carries none of the fields we track, so the
 * dashboard can degrade gracefully when the engine is offline or the schema
 * changes.
 */
export function parseEngineMetrics(raw: unknown): EngineMetrics | null {
  if (typeof raw !== "object" || raw === null) return null;
  const o = raw as Record<string, unknown>;
  const known = [
    "uptime_s", "pid", "rss_mb", "swap_total_mb", "swap_used_mb",
    "swap_free_mb", "serve_process_count", "requests_total", "requests_ok",
    "requests_err", "gpu_oom_errors",
  ];
  if (!known.some((k) => k in o)) return null;
  return {
    uptime_s: asNum(o["uptime_s"]),
    pid: asNum(o["pid"]),
    rss_mb: asNum(o["rss_mb"]),
    swap_total_mb: asNum(o["swap_total_mb"]),
    swap_used_mb: asNum(o["swap_used_mb"]),
    swap_free_mb: asNum(o["swap_free_mb"]),
    serve_process_count: asNum(o["serve_process_count"]),
    requests_total: asNum(o["requests_total"]),
    requests_ok: asNum(o["requests_ok"]),
    requests_err: asNum(o["requests_err"]),
    gpu_oom_errors: asNum(o["gpu_oom_errors"]),
  };
}

/** Swap usage ratio in [0,1], or null when total/used are unavailable. */
export function swapRatio(m: EngineMetrics): number | null {
  if (m.swap_total_mb === null || m.swap_used_mb === null) return null;
  if (m.swap_total_mb <= 0) return null;
  return Math.min(1, m.swap_used_mb / m.swap_total_mb);
}

/** Human-readable duration from seconds (e.g. "25m 10s", "90s"). */
export function formatUptime(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return "—";
  const s = Math.floor(seconds);
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (d > 0) return `${d}d ${h}h`;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}
