/**
 * index.ts — Bun + Hono backend for the llm-homelab dashboard (MVP).
 *
 * Strictly bound to 127.0.0.1 (port 8012, or PORT env). A thin, safe layer:
 *   GET  /api/health        -> proxy http://127.0.0.1:8011/health (502 on failure)
 *   GET  /api/metrics       -> proxy http://127.0.0.1:8011/metrics (502 on failure)
 *   POST /api/control       -> allowlisted start|stop|restart via scripts/serve.ts
 *                              (stop/restart require confirm:true)
 *   GET  /api/logs/stream   -> SSE tail of the serve log (new lines as `data: <line>`)
 *   GET  /api/logs/snapshot -> last ~200 lines of the log as { lines: string[] }
 *   GET  /*                 -> static ui/dist with SPA index.html fallback
 *
 * No shell interpolation anywhere: the control endpoint spawns a fixed argv
 * with an allowlisted action and the repo root as cwd.
 */
import { existsSync, statSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { Hono } from "hono";
import { streamSSE } from "hono/streaming";

const HOST = "127.0.0.1";
const PORT = Number.parseInt(process.env.PORT ?? "", 10) || 8012;
const ENGINE_BASE = process.env.LLMH_ENGINE_URL ?? "http://127.0.0.1:8011";
const HEALTH_TIMEOUT_MS = 1500;
const LOG_PATH = process.env.LLMH_SERVE_LOG ?? "/tmp/llmh_serve.log";
const REPO_ROOT = resolve(import.meta.dir, "../..");
const DIST_DIR = join(REPO_ROOT, "ui", "dist");
const INDEX_HTML = join(DIST_DIR, "index.html");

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

// ---------------------------------------------------------------- API

app.get("/api/health", (c) => proxyJson(c, "/health"));

app.get("/api/metrics", (c) => proxyJson(c, "/metrics"));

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
