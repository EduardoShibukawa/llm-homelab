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

// Sessions: prefer native engine (:8011/metrics/sessions). agentsview is optional fallback.
app.get("/api/sessions", async (c) => {
  // Primary: engine native sessions (M2b)
  try {
    const res = await fetch(`${ENGINE_BASE}/metrics/sessions`, {
      signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
    });
    if (res.ok) {
      const data = (await res.json()) as { sessions?: unknown[] };
      const raw = Array.isArray(data.sessions) ? data.sessions : [];
      const sessions = raw.map((x: any) => {
        const o = (x && typeof x === 'object') ? x : {};
        const id = String(o.session_id ?? o.id ?? '');
        return {
          id,
          display_name: id || '(sem id)',
          agent: 'engine',
          started_at: o.last_started_at_unix_ms ? new Date(Number(o.last_started_at_unix_ms)).toISOString() : null,
          ended_at: o.last_updated_at_unix_ms ? new Date(Number(o.last_updated_at_unix_ms)).toISOString() : null,
          message_count: o.requests_total ?? null,
          total_output_tokens: o.last_completion_tokens ?? null,
          health_grade: null,
          outcome: o.last_status ?? null,
          // native extras
          source: 'engine',
          model: o.last_model ?? null,
          status: o.last_status ?? null,
          requests_total: o.requests_total ?? null,
          requests_active: o.requests_active ?? null,
          requests_ok: o.requests_ok ?? null,
          requests_err: o.requests_err ?? null,
          last_ttft_ms: o.last_ttft_ms ?? null,
          last_total_ms: o.last_total_ms ?? null,
          last_decode_tok_s: o.last_decode_tok_s ?? null,
          last_prompt_tokens: o.last_prompt_tokens ?? null,
          last_completion_tokens: o.last_completion_tokens ?? null,
          last_cached_tokens: o.last_cached_tokens ?? null,
          ms_since_last_token: o.ms_since_last_token ?? null,
          last_error: o.last_error ?? null,
        };
      });
      return c.json({ ok: true, source: 'engine', sessions, total: sessions.length });
    }
  } catch { /* fall through to agentsview */ }

  // Fallback: agentsview (opcional)
  try {
    const url = new URL(`${AGENTSVIEW_BASE}/api/v1/sessions`);
    url.searchParams.set("project", AGENTSVIEW_PROJECT);
    url.searchParams.set("sort", "recent");
    url.searchParams.set("limit", String(SESSIONS_LIMIT));
    const res = await fetch(url, {
      signal: AbortSignal.timeout(AGENTSVIEW_TIMEOUT_MS),
    });
    if (!res.ok) return c.json({ ok: false, source: 'agentsview', sessions: [], total: 0, error: `agentsview ${res.status}` });
    const data = (await res.json()) as { sessions?: unknown[]; total?: number };
    const sessions = (data.sessions ?? []).map(mapSession).filter((s): s is SessionRow => s !== null).map((s) => ({...s, source: 'agentsview'}));
    return c.json({ ok: true, source: 'agentsview', sessions, total: data.total ?? sessions.length });
  } catch {
    return c.json({ ok: false, source: 'none', sessions: [], total: 0, error: "sem fonte de sessões (engine/agentsview offline)" });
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

// Transcript for one session. Engine sessions (anon-*) have no chat transcript in agentsview;
// return a clear empty state. agentsview is only an optional fallback for agentsview-sourced ids.
app.get("/api/sessions/:id/messages", async (c) => {
  const id = c.req.param("id");
  const source = c.req.query("source");
  const isEngineSession = source === "engine" || /^anon-/.test(id);
  if (isEngineSession) {
    return c.json({
      ok: true,
      messages: [],
      source: "engine",
      note: "Sessão do engine (:8011) sem transcript de chat. Veja métricas nativas e logs do serve; transcript agentsview só para sessões agentsview.",
    });
  }
  try {
    const url = new URL(
      `${AGENTSVIEW_BASE}/api/v1/sessions/${encodeURIComponent(id)}/messages`,
    );
    const res = await fetch(url, {
      signal: AbortSignal.timeout(AGENTSVIEW_TIMEOUT_MS),
    });
    if (!res.ok) {
      return c.json({ ok: false, messages: [], error: `agentsview ${res.status}` });
    }
    const messages = mapMessages(await res.json());
    if (messages === null) {
      return c.json({ ok: false, messages: [], error: "unexpected agentsview payload" });
    }
    return c.json({ ok: true, messages, source: "agentsview" });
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


// ---------------------------------------------------------------- bench runner (fail-closed)

type BenchPreset = 'coding-session' | 'coding-quality' | 'greenfield-smoke';
const BENCH_PRESETS: Record<BenchPreset, {cmd: string[]; cwd: string; timeoutMs: number; label: string}> = {
  'coding-session': {label:'Coding agent session', cmd:['python3','scripts/bench_coding_agent.py','--mode','session','--label','palco-ui','--base-tokens','8192'], cwd: REPO_ROOT, timeoutMs: 15*60*1000},
  'coding-quality': {label:'Coding agent quality', cmd:['python3','scripts/bench_coding_agent.py','--mode','quality','--label','palco-ui'], cwd: REPO_ROOT, timeoutMs: 15*60*1000},
  'greenfield-smoke': {label:'Greenfield smoke (max-rounds 1)', cmd:['python3','scripts/greenfield_visual.py','--max-rounds','1','--temperature','0.0'], cwd: REPO_ROOT, timeoutMs: 20*60*1000},
};

type BenchRun = {id:string;preset:BenchPreset;status:'running'|'ok'|'error'|'cancelled';startedAt:number;endedAt?:number;exitCode?:number;logPath:string;error?:string;pid?:number};
let activeBench: BenchRun | null = null;
let activeProc: ReturnType<typeof Bun.spawn> | null = null;

async function benchPreflight(): Promise<{ok:boolean;checks:Record<string,unknown>;reasons:string[]}> {
  const reasons: string[] = [];
  const checks: Record<string,unknown> = {};
  // health
  try {
    const r = await fetch(`${ENGINE_BASE}/health`, {signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS)});
    checks.health = r.ok;
    if (!r.ok) reasons.push('engine /health não respondeu OK');
  } catch { checks.health = false; reasons.push('engine offline (/health)'); }
  // engine metrics
  try {
    const r = await fetch(`${ENGINE_BASE}/metrics`, {signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS)});
    if (!r.ok) { checks.engineMetrics=false; reasons.push('engine /metrics indisponível'); }
    else {
      const m = parseEngineMetrics(await r.json());
      checks.engineMetrics = !!m;
      checks.serve_process_count = m?.serve_process_count ?? null;
      checks.gpu_oom_errors = m?.gpu_oom_errors ?? null;
      checks.swap_used_mb = m?.swap_used_mb ?? null;
      checks.swap_total_mb = m?.swap_total_mb ?? null;
      if (!m) reasons.push('engine /metrics sem payload válido');
      if ((m?.serve_process_count ?? 0) !== 1) reasons.push(`serve_process_count deve ser 1 (atual: ${m?.serve_process_count ?? 'null'})`);
      if ((m?.gpu_oom_errors ?? 0) > 0) reasons.push(`gpu_oom_errors > 0 (${m?.gpu_oom_errors})`);
      const total = m?.swap_total_mb ?? 0; const used = m?.swap_used_mb ?? 0;
      if (total > 0 && used/total > 0.9) reasons.push(`swap crítico (${used.toFixed(0)}/${total.toFixed(0)} MB)`);
    }
  } catch { checks.engineMetrics=false; reasons.push('falha ao ler /metrics do engine'); }
  // lock probe (best-effort)
  try {
    const p = Bun.spawn(['lockf','-t','0','/tmp/llmh-pack.lock','true'], {stdout:'ignore',stderr:'ignore'});
    const code = await p.exited;
    checks.lockfFree = code === 0;
    if (code !== 0) reasons.push('lockf /tmp/llmh-pack.lock ocupado (GPU em uso)');
  } catch { checks.lockfFree = null; reasons.push('não foi possível checar lockf'); }
  // single run
  checks.activeRun = activeBench?.status === 'running';
  if (activeBench?.status === 'running') reasons.push('já existe um benchmark rodando');
  return {ok: reasons.length === 0, checks, reasons};
}

app.get('/api/bench/preflight', async (c) => c.json(await benchPreflight()));

app.get('/api/bench/status', (c) => c.json({ok:true, run: activeBench}));

app.post('/api/bench/run', async (c) => {
  let body: any;
  try { body = await c.req.json(); } catch { return c.json({ok:false,error:'body must be JSON'},400); }
  const preset = body?.preset as BenchPreset;
  if (!preset || !(preset in BENCH_PRESETS)) return c.json({ok:false,error:'preset inválido'},400);
  if (body?.confirm !== true) return c.json({ok:false,error:'confirm:true é obrigatório'},400);
  const pre = await benchPreflight();
  if (!pre.ok) return c.json({ok:false,error:'preflight falhou',preflight:pre}, 409);
  const spec = BENCH_PRESETS[preset];
  const id = `bench_${Date.now()}`;
  const logPath = `/tmp/palco_bench_${preset}_${Date.now()}.log`;
  const proc = Bun.spawn(spec.cmd, {cwd: spec.cwd, stdout:'pipe', stderr:'pipe', env: {...process.env}});
  const run: BenchRun = {id,preset,status:'running',startedAt:Date.now(),logPath,pid:proc.pid};
  activeBench = run; activeProc = proc;
  // drain output to log
  const write = async () => {
    const out = await new Response(proc.stdout).text();
    const err = await new Response(proc.stderr).text();
    await Bun.write(logPath, `# ${spec.label}\n# cmd: ${spec.cmd.join(' ')}\n\n## stdout\n${out}\n\n## stderr\n${err}\n`);
  };
  const timeout = setTimeout(() => { try { proc.kill(); } catch {} }, spec.timeoutMs);
  (async () => {
    const code = await proc.exited;
    clearTimeout(timeout);
    await write().catch(()=>{});
    const current = activeBench;
    if (current?.id === id) {
      const finalStatus = current.status === 'cancelled' ? 'cancelled' : (code === 0 ? 'ok' : 'error');
      activeBench = {...current, status: finalStatus, endedAt: Date.now(), exitCode: code};
      activeProc = null;
    }
  })();
  return c.json({ok:true, run: {id,preset,status:run.status,startedAt:run.startedAt,logPath:run.logPath,pid:run.pid}, preflight: pre});
});

app.post('/api/bench/cancel', async (c) => {
  let body: any; try { body = await c.req.json(); } catch { body = {}; }
  if (body?.confirm !== true) return c.json({ok:false,error:'confirm:true é obrigatório'},400);
  if (!activeBench || activeBench.status !== 'running' || !activeProc) return c.json({ok:false,error:'nenhum benchmark rodando'},409);
  try { activeProc.kill(); } catch {}
  activeBench = {...activeBench, status:'cancelled', endedAt: Date.now()};
  return c.json({ok:true, run: activeBench});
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
