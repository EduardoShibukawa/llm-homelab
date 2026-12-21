/**
 * index.ts — Bun + Hono backend for the llm-homelab dashboard (MVP).
 *
 * Strictly bound to 127.0.0.1 (port 8012, or PORT env). A thin, safe layer:
 *   GET  /api/health         -> proxy http://127.0.0.1:8011/health (502 on failure)
 *   GET  /api/metrics        -> parsed spec_prof/ttft_prof snapshot (from serve log)
 *   GET  /api/engine-metrics -> native http://127.0.0.1:8011/metrics counters
 *   GET  /api/sessions       -> recent llm_homelab sessions (agentsview :8080)
 *   GET  /api/benchmarks     -> summary of /tmp/bench_*.json runs
 *   POST /api/control        -> allowlisted start|stop|restart via scripts/serve.ts
 *                               (stop/restart require confirm:true)
 *   GET  /api/logs/stream    -> SSE tail of the serve log (new lines as `data: <line>`)
 *   GET  /api/logs/snapshot  -> last ~200 lines of the log as { lines: string[] }
 *   GET  /*                  -> static ui/dist with SPA index.html fallback
 *
 * No shell interpolation anywhere: the control endpoint spawns a fixed argv
 * with an allowlisted action and the repo root as cwd.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { Hono } from "hono";
import { streamSSE } from "hono/streaming";
import { isWithin, resolveArtifact } from "./artifacts";
import { summarizeBenchmarkFile, type BenchRow } from "./benchmarks";
import { parseEngineConfig } from "./config";
import { parseEngineMetrics } from "./engine";
import { mapMessages } from "./messages";
import { MetricsCollector } from "./metrics";
import {
  buildPlaygroundPayload,
  normalizePlaygroundRequest,
  parsePlaygroundResult,
} from "./playground";
import { mapSession, type SessionRow } from "./sessions";

const HOST = "127.0.0.1";
const PORT = Number.parseInt(process.env.PORT ?? "", 10) || 8012;
const ENGINE_BASE = process.env.LLMH_ENGINE_URL ?? "http://127.0.0.1:8011";
const HEALTH_TIMEOUT_MS = 1500;
const PLAYGROUND_TIMEOUT_MS = 300_000;
const LOG_PATH = process.env.LLMH_SERVE_LOG ?? "/tmp/llmh_serve.log";
const REPO_ROOT = resolve(import.meta.dir, "../..");
const DIST_DIR = join(REPO_ROOT, "ui", "dist");
const INDEX_HTML = join(DIST_DIR, "index.html");
const ARTIFACT_DIR =
  process.env.LLMH_ARTIFACT_DIR ?? "/tmp/greenfield_suite_direct_low_artifacts";
const REF_DIR = join(REPO_ROOT, "bench", "greenfield");

const AGENTSVIEW_BASE = process.env.LLMH_AGENTSVIEW_URL ?? "http://127.0.0.1:8080";
const AGENTSVIEW_TIMEOUT_MS = 3000;
const AGENTSVIEW_PROJECT = "llm_homelab";
const SESSIONS_LIMIT = 50;
const BENCH_DIR = process.env.LLMH_BENCH_DIR ?? "/tmp";
const METRICS_TAIL_LINES = 2000;

const SSE_POLL_MS = 400;
const SNAPSHOT_LINES = 200;

const app = new Hono();

// ---------------------------------------------------------------- helpers

/** Last `maxLines` lines of a (possibly large) log file, tail-read only. */
async function readTailLines(path: string, maxLines: number): Promise<string[]> {
  const file = Bun.file(path);
  if (!(await file.exists())) return [];
  const size = file.size;
  const CHUNK = 256 * 1024;
  const from = Math.max(0, size - CHUNK);
  const text = await file.slice(from, size).text();
  const lines = text.split("\n");
  // If we started mid-file the first element is a partial line — drop it.
  if (from > 0) lines.shift();
  while (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
  return lines.slice(-maxLines);
}

interface TailPoll {
  lines: string[];
  nextPos: number;
  state: "ok" | "missing" | "rotated";
}

/** Read complete new lines appended past byte offset `pos` of the log file. */
async function pollTail(path: string, pos: number): Promise<TailPoll> {
  const file = Bun.file(path);
  if (!(await file.exists())) return { lines: [], nextPos: 0, state: "missing" };
  const size = file.size;
  if (size < pos) return { lines: [], nextPos: size, state: "rotated" };
  if (size === pos) return { lines: [], nextPos: pos, state: "ok" };
  const chunk = await file.slice(pos, size).text();
  const nl = chunk.lastIndexOf("\n");
  // No complete line yet (still mid-line): retry on the next poll.
  if (nl === -1) return { lines: [], nextPos: pos, state: "ok" };
  const complete = chunk.slice(0, nl + 1);
  const lines = complete.split("\n");
  if (lines[lines.length - 1] === "") lines.pop();
  return {
    lines,
    nextPos: pos + Buffer.byteLength(complete, "utf8"),
    state: "ok",
  };
}

async function proxyJson(c: import("hono").Context, path: string) {
  try {
    const res = await fetch(`${ENGINE_BASE}${path}`, {
      signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
    });
    if (!res.ok) return c.json({ ok: false }, 502);
    try {
      return c.json(await res.json());
    } catch {
      return c.json({ ok: true });
    }
  } catch {
    return c.json({ ok: false }, 502);
  }
}

/** Scan BENCH_DIR for bench_coding_agent_*.json / greenfield_suite_*.json. */
function listBenchmarkFiles(dir: string): BenchRow[] {
  let names: string[];
  try {
    names = readdirSync(dir);
  } catch {
    return [];
  }
  const rows: BenchRow[] = [];
  for (const name of names) {
    const coding = name.startsWith("bench_coding_agent_") && name.endsWith(".json");
    const green = name.startsWith("greenfield_suite_") && name.endsWith(".json");
    if (!coding && !green) continue;
    try {
      const raw = JSON.parse(readFileSync(join(dir, name), "utf8"));
      const row = summarizeBenchmarkFile(name, raw);
      if (row) rows.push(row);
    } catch {
      // unreadable / corrupt JSON — skip
    }
  }
  return rows.sort(
    (a, b) =>
      statSync(join(dir, b.file)).mtimeMs - statSync(join(dir, a.file)).mtimeMs,
  );
}

// ---------------------------------------------------------------- API

app.get("/api/health", (c) => proxyJson(c, "/health"));

// Parsed spec_prof/ttft_prof snapshot aggregated from the serve log.
app.get("/api/metrics", async (c) => {
  const lines = await readTailLines(LOG_PATH, METRICS_TAIL_LINES);
  const collector = new MetricsCollector();
  collector.ingestAll(lines);
  return c.json({ ok: true, ...collector.snapshot() });
});

// Native engine counters (uptime/swap/requests/oom) from :8011/metrics.
app.get("/api/engine-metrics", async (c) => {
  try {
    const res = await fetch(`${ENGINE_BASE}/metrics`, {
      signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
    });
    if (!res.ok) return c.json({ ok: false, metrics: null });
    const metrics = parseEngineMetrics(await res.json());
    return c.json({ ok: metrics !== null, metrics });
  } catch {
    return c.json({ ok: false, metrics: null });
  }
});

// Recent llm_homelab sessions proxied from agentsview on :8080.
app.get("/api/sessions", async (c) => {
  try {
    const url = new URL(`${AGENTSVIEW_BASE}/api/v1/sessions`);
    url.searchParams.set("project", AGENTSVIEW_PROJECT);
    url.searchParams.set("sort", "recent");
    url.searchParams.set("limit", String(SESSIONS_LIMIT));
    const res = await fetch(url, {
      signal: AbortSignal.timeout(AGENTSVIEW_TIMEOUT_MS),
    });
    if (!res.ok) {
      return c.json({
        ok: false,
        sessions: [],
        total: 0,
        error: `agentsview ${res.status}`,
      });
    }
    const data = (await res.json()) as {
      sessions?: unknown[];
      total?: number;
    };
    const sessions = (data.sessions ?? [])
      .map(mapSession)
      .filter((s): s is SessionRow => s !== null);
    return c.json({
      ok: true,
      sessions,
      total: data.total ?? sessions.length,
    });
  } catch {
    return c.json({ ok: false, sessions: [], total: 0, error: "agentsview offline" });
  }
});

// Active LLMH_* config flags proxied from the engine (:8011/config).
app.get("/api/config", async (c) => {
  try {
    const res = await fetch(`${ENGINE_BASE}/config`, {
      signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
    });
    if (!res.ok) return c.json({ ok: false, config: null });
    const config = parseEngineConfig(await res.json());
    return c.json({ ok: config !== null, config });
  } catch {
    return c.json({ ok: false, config: null });
  }
});

// Transcript for one session, proxied from agentsview (:8080).
app.get("/api/sessions/:id/messages", async (c) => {
  const id = c.req.param("id");
  try {
    const url = new URL(
      `${AGENTSVIEW_BASE}/api/v1/sessions/${encodeURIComponent(id)}/messages`,
    );
    const res = await fetch(url, {
      signal: AbortSignal.timeout(AGENTSVIEW_TIMEOUT_MS),
    });
    if (!res.ok) {
      return c.json({
        ok: false,
        messages: [],
        error: `agentsview ${res.status}`,
      });
    }
    const messages = mapMessages(await res.json());
    if (messages === null) {
      return c.json({
        ok: false,
        messages: [],
        error: "unexpected agentsview payload",
      });
    }
    return c.json({ ok: true, messages });
  } catch {
    return c.json({ ok: false, messages: [], error: "agentsview offline" });
  }
});

// Benchmark summary table from /tmp.
app.get("/api/benchmarks", (c) =>
  c.json({ ok: true, rows: listBenchmarkFiles(BENCH_DIR) }),
);

app.get("/api/logs/snapshot", async (c) =>
  c.json({ lines: await readTailLines(LOG_PATH, SNAPSHOT_LINES) }),
);

app.get("/api/logs/stream", (c) =>
  streamSSE(c, async (stream) => {
    const init = Bun.file(LOG_PATH);
    let pos = (await init.exists()) ? init.size : 0;
    for (;;) {
      await stream.sleep(SSE_POLL_MS);
      const { lines, nextPos, state } = await pollTail(LOG_PATH, pos);
      if (state === "missing") {
        pos = 0;
        continue;
      }
      if (state === "rotated") {
        pos = nextPos; // catch up to the end of the rotated-in file
        continue;
      }
      pos = nextPos;
      for (const line of lines) {
        await stream.writeSSE({ data: line });
      }
    }
  }),
);

const CONTROL_ACTIONS = new Set(["start", "stop", "restart"]);

// ---------------------------------------------------------------- playground

app.post("/api/playground", async (c) => {
  let body: unknown;
  try {
    body = await c.req.json();
  } catch {
    return c.json({ ok: false, error: "body must be JSON" }, 400);
  }
  const req = normalizePlaygroundRequest(body);
  if (!req) return c.json({ ok: false, error: "prompt is required" }, 400);

  const payload = buildPlaygroundPayload(req);
  const started = performance.now();
  try {
    const res = await fetch(`${ENGINE_BASE}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(PLAYGROUND_TIMEOUT_MS),
    });
    const raw: unknown = await res.json().catch(() => null);
    const wallMs = performance.now() - started;
    const result = parsePlaygroundResult(raw, wallMs);
    if (!res.ok && result.error === null) result.error = `engine ${res.status}`;
    return c.json(result, res.ok ? 200 : 502);
  } catch (err) {
    const result = parsePlaygroundResult(null, performance.now() - started);
    result.error = err instanceof Error ? err.message : String(err);
    return c.json(result, 502);
  }
});

// ---------------------------------------------------------------- artifacts

app.get("/api/artifacts", (c) => {
  const reference: string[] = [];
  try {
    for (const name of readdirSync(REF_DIR)) {
      const r = resolveArtifact(name, REF_DIR, ARTIFACT_DIR);
      if (r?.kind === "reference" && existsSync(r.path)) reference.push(name);
    }
  } catch {
    // reference dir missing — return what we have
  }
  const candidates: string[] = [];
  try {
    for (const suite of readdirSync(ARTIFACT_DIR)) {
      const name = `${suite}/screenshot.png`;
      const r = resolveArtifact(name, REF_DIR, ARTIFACT_DIR);
      if (r?.kind === "candidate" && existsSync(r.path)) candidates.push(name);
    }
  } catch {
    // artifact dir missing
  }
  reference.sort();
  candidates.sort();
  return c.json({ ok: true, reference, candidates });
});

app.get("/api/artifact/:name", async (c) => {
  const r = resolveArtifact(c.req.param("name"), REF_DIR, ARTIFACT_DIR);
  if (!r) return c.json({ error: "not allowlisted" }, 404);
  const base = r.kind === "reference" ? REF_DIR : ARTIFACT_DIR;
  if (!isWithin(r.path, base)) return c.json({ error: "forbidden" }, 403);
  const file = Bun.file(r.path);
  if (!(await file.exists())) return c.json({ error: "not found" }, 404);
  return new Response(file, {
    headers: {
      "content-type": file.type ?? "application/octet-stream",
      "cache-control": "no-store",
    },
  });
});

app.post("/api/control", async (c) => {
  let body: { action?: unknown; confirm?: unknown };
  try {
    body = await c.req.json();
  } catch {
    return c.json({ ok: false, error: "body must be JSON" }, 400);
  }
  const action = body?.action;
  if (typeof action !== "string" || !CONTROL_ACTIONS.has(action)) {
    return c.json(
      { ok: false, error: "action must be one of: start, stop, restart" },
      400,
    );
  }
  if ((action === "stop" || action === "restart") && body?.confirm !== true) {
    return c.json(
      { ok: false, error: "confirm:true is required for stop/restart" },
      400,
    );
  }
  try {
    const proc = Bun.spawn(["bun", "run", "scripts/serve.ts", action], {
      cwd: REPO_ROOT,
      stdout: "pipe",
      stderr: "pipe",
    });
    const [exitCode, stdout, stderr] = await Promise.all([
      proc.exited,
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
    ]);
    return c.json({
      ok: exitCode === 0,
      action,
      exitCode,
      stdout: stdout.slice(-2000),
      stderr: stderr.slice(-2000),
    });
  } catch (err) {
    return c.json({ ok: false, action, error: String(err) }, 500);
  }
});

// ---------------------------------------------------------------- static + SPA fallback

app.get("*", async (c) => {
  if (c.req.path.startsWith("/api/")) return c.json({ error: "not found" }, 404);

  const urlPath = decodeURIComponent(new URL(c.req.url).pathname);
  const rel = urlPath === "/" ? "/index.html" : urlPath;
  let filePath = resolve(DIST_DIR, "." + rel);
  if (filePath !== DIST_DIR && !filePath.startsWith(DIST_DIR + sep)) {
    return c.text("forbidden", 403);
  }

  let file = Bun.file(filePath);
  if (await file.exists() && statSync(filePath).isDirectory()) {
    file = Bun.file(join(filePath, "index.html"));
  }
  if (!(await file.exists())) {
    file = Bun.file(INDEX_HTML); // SPA fallback
  }
  if (!(await file.exists())) {
    return c.json(
      { hint: "ui/dist not built yet — run `bun run build` in ui/." },
      404,
    );
  }
  return new Response(file, {
    headers: { "content-type": file.type ?? "application/octet-stream" },
  });
});

app.notFound((c) => {
  if (c.req.path.startsWith("/api/")) return c.json({ error: "not found" }, 404);
  return c.text("not found", 404);
});

export default {
  port: PORT,
  hostname: HOST,
  fetch: app.fetch,
};

console.log(
  `[llmh-ui] dashboard backend listening on http://${HOST}:${PORT} (log: ${LOG_PATH})`,
);
