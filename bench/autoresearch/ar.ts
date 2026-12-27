#!/usr/bin/env bun
/**
 * Unified TypeScript CLI for llm-homelab's kernel autoresearch harness
 * (LH-I003-S02 / S03), dispatched via `mise run autoresearch:<cmd>`.
 *
 * Subcommands:
 *   gate <gate_name>                                   Run one PACK_GATES parity gate
 *   bench                                              Single-arm paired decode bench (JSON last line)
 *   proposer-start                                     Start loopback serve + thinking-control proxy
 *   proposer-stop                                      Stop proxy + serve, verify ports & GPU lock free
 *   proxy <listen> <upstream> <budget> [temperature]   Loopback HTTP proxy for local proposer
 */

import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  closeSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";

export const PACK_GATES = new Set([
  "idxb_sparse",
  "idxc_plan",
  "v9_e2e",
  "v11b_fused",
  "v13b_mtp",
  "v14_verify",
  "v15_spec",
  "idxg_long_mtp",
]);

const LOCK_PATH = "/tmp/llmh-pack.lock";
const MAX_PROXY_BODY_BYTES = 1024 * 1024;
const LEDGER_ROW_RE = /^(\d+)\t\d{4}-[^\t]+\tmodel:\d+\t([^\n]*)$/gm;
const KERNEL_DECL_RE = /\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;

export interface BenchSampleResult {
  ok: boolean;
  retry?: boolean;
  reason?: string;
  payload?: {
    decode_tok_s: number;
    ttft_s: number;
    gpu_mhz: number | null;
    ctx: string;
    arm: string;
  };
}

export function validateGateName(name: string | undefined): string {
  if (!name || !PACK_GATES.has(name)) {
    throw new Error(`invalid gate name: ${name ?? ""}`);
  }
  return name;
}

export function validatePort(raw: string | undefined, maxPort = 65535): number {
  if (!raw || !/^\d+$/.test(raw)) {
    throw new Error(`invalid port: ${raw ?? ""}`);
  }
  const port = Number(raw);
  if (!Number.isInteger(port) || port < 1 || port > maxPort) {
    throw new Error(`port out of range (1..${maxPort}): ${port}`);
  }
  return port;
}

export function validateNonNegInt(raw: string | undefined, label: string): number {
  if (!raw || !/^\d+$/.test(raw)) {
    throw new Error(`invalid ${label}: ${raw ?? ""}`);
  }
  return Number(raw);
}

export function validateTemperature(raw: string | undefined): number {
  if (!raw || !/^\d+(?:\.\d+)?$/.test(raw)) {
    throw new Error(`invalid temperature: ${raw ?? ""}`);
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0 || value > 2) {
    throw new Error(`temperature out of range (0..2): ${value}`);
  }
  return value;
}

export function armTargetDir(cwd: string, baseTargetDir?: string): string | undefined {
  if (!baseTargetDir) return undefined;
  const trimmed = baseTargetDir.replace(/\/+$/, "");
  return path.join(trimmed, path.basename(cwd));
}

export function extractPriorHypotheses(prompt: string): string[] {
  const hyps: string[] = [];
  LEDGER_ROW_RE.lastIndex = 0;
  for (const match of prompt.matchAll(LEDGER_ROW_RE)) {
    const cols = match[0].split("\t");
    if (cols.length >= 11) {
      const hyp = cols[10].trim();
      if (hyp && !hyps.includes(hyp)) hyps.push(hyp);
    }
  }
  return hyps;
}

export function countPriorLedgerRows(prompt: string): number {
  LEDGER_ROW_RE.lastIndex = 0;
  let count = 0;
  for (const _ of prompt.matchAll(LEDGER_ROW_RE)) count += 1;
  return count;
}

export function extractMetalKernelNames(prompt: string): string[] {
  const names: string[] = [];
  KERNEL_DECL_RE.lastIndex = 0;
  for (const match of prompt.matchAll(KERNEL_DECL_RE)) {
    const name = match[1];
    if (name && !names.includes(name)) names.push(name);
  }
  return names;
}

export function augmentPromptDiversity(payload: Record<string, unknown>): void {
  const messages = payload.messages;
  if (!Array.isArray(messages) || messages.length === 0) return;
  const last = messages[messages.length - 1];
  if (!last || typeof last !== "object") return;
  const msg = last as Record<string, unknown>;
  if (typeof msg.content !== "string") return;

  const hyps = extractPriorHypotheses(msg.content);
  if (hyps.length === 0) return;

  const nRows = countPriorLedgerRows(msg.content);
  const kernels = extractMetalKernelNames(msg.content);
  const focusLine =
    kernels.length > 0
      ? `For this iteration (#${nRows + 1}), target a **different** kernel/mechanism; suggested focus: \`${kernels[nRows % kernels.length]}\`.`
      : `For this iteration (#${nRows + 1}), target a **different** kernel/mechanism.`;
  const bullets = hyps
    .slice(-15)
    .map((h) => `- ${h}`)
    .join("\n");
  msg.content =
    `${msg.content}\n\n## Diversity Requirement (DO NOT REPEAT)\n` +
    `Already attempted (reverted or tested — DO NOT repeat or paraphrase any of these):\n` +
    `${bullets}\n${focusLine}\n`;
}

export function applyThinkingAndSampling(
  payload: Record<string, unknown>,
  thinkingBudget: number,
  temperature: number,
): void {
  if (thinkingBudget <= 0) {
    if (payload.enable_thinking === undefined) payload.enable_thinking = false;
    const existing = payload.chat_template_kwargs;
    if (existing === undefined) {
      payload.chat_template_kwargs = { enable_thinking: false };
    } else if (existing && typeof existing === "object" && !Array.isArray(existing)) {
      const kwargs = existing as Record<string, unknown>;
      if (kwargs.enable_thinking === undefined) kwargs.enable_thinking = false;
    }
  } else if (payload.thinking_budget === undefined) {
    payload.thinking_budget = thinkingBudget;
  }

  if (temperature > 0) {
    payload.temperature = temperature;
    if (payload.top_p === undefined) payload.top_p = 0.9;
  }
}

export function evaluateBenchSample(
  doc: Record<string, unknown>,
  ctx: string,
  minMhz: number,
  arm: string,
): BenchSampleResult {
  const ctxMap = doc.ctx as Record<string, Record<string, unknown>> | undefined;
  const entry = ctxMap?.[ctx];
  if (!entry || entry.all_ok !== true) {
    return { ok: false, reason: "decode_not_ok" };
  }
  if (doc.power !== "AC Power" || doc.valid !== true) {
    return { ok: false, reason: "not_ac_power" };
  }
  const rawMhz = doc.gpu_mhz_active_mean;
  const mhz = typeof rawMhz === "number" && Number.isFinite(rawMhz) ? rawMhz : null;
  if (mhz !== null && mhz < minMhz) {
    return {
      ok: false,
      retry: true,
      reason: `gpu_clock_below_floor:${mhz.toFixed(1)}<${minMhz.toFixed(1)}`,
    };
  }
  const decodeTokS = entry.median_decode_tok_s;
  const ttftS = entry.median_ttft_s;
  if (typeof decodeTokS !== "number" || typeof ttftS !== "number") {
    return { ok: false, reason: "missing_metric" };
  }
  return {
    ok: true,
    payload: {
      decode_tok_s: decodeTokS,
      ttft_s: ttftS,
      gpu_mhz: mhz !== null ? Math.round(mhz * 10) / 10 : null,
      ctx,
      arm,
    },
  };
}

function enrichedPath(): string {
  const home = process.env.HOME ?? os.homedir();
  const extra = [
    path.join(home, ".local/share/mise/shims"),
    path.join(home, ".local/bin"),
    path.join(home, ".cargo/bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
  ];
  const cur = process.env.PATH ?? "";
  return [...extra, cur].filter(Boolean).join(":");
}

function baseEnv(extra: Record<string, string | undefined> = {}): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined) env[k] = v;
  }
  env.PATH = enrichedPath();
  for (const [k, v] of Object.entries(extra)) {
    if (v !== undefined) env[k] = v;
  }
  return env;
}

function restoreArtifacts(cwd: string): void {
  // Restore every modified/untracked file written by pack gates except frozen compare_V12.json.
  Bun.spawnSync(
    [
      "git",
      "checkout",
      "--",
      "docs/tasks/TASK-003-artifacts/",
      ":!docs/tasks/TASK-003-artifacts/compare_V12.json",
    ],
    { cwd, stdout: "ignore", stderr: "ignore" },
  );
  Bun.spawnSync(["git", "clean", "-fd", "docs/tasks/TASK-003-artifacts/"], {
    cwd,
    stdout: "ignore",
    stderr: "ignore",
  });
}

function isAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function stopPid(pid: number): Promise<void> {
  if (!Number.isInteger(pid) || pid <= 0 || !isAlive(pid)) return;
  Bun.spawnSync(["pkill", "-TERM", "-P", String(pid)], { stdout: "ignore", stderr: "ignore" });
  try {
    process.kill(pid, "SIGTERM");
  } catch {
    return;
  }
  for (let i = 0; i < 50; i += 1) {
    if (!isAlive(pid)) return;
    await Bun.sleep(200);
  }
  Bun.spawnSync(["pkill", "-KILL", "-P", String(pid)], { stdout: "ignore", stderr: "ignore" });
  try {
    process.kill(pid, "SIGKILL");
  } catch {
    return;
  }
  await Bun.sleep(500);
}

async function stopPidFile(pidFile: string): Promise<void> {
  if (!existsSync(pidFile)) return;
  const raw = readFileSync(pidFile, "utf8").trim();
  if (/^\d+$/.test(raw)) {
    await stopPid(Number(raw));
  }
  rmSync(pidFile, { force: true });
}

async function portAnswers(port: number): Promise<boolean> {
  try {
    const resp = await fetch(`http://127.0.0.1:${port}/v1/models`, {
      signal: AbortSignal.timeout(1000),
    });
    await resp.arrayBuffer();
    return true;
  } catch {
    return false;
  }
}

function pickFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close();
        reject(new Error("failed to allocate loopback port"));
        return;
      }
      const { port } = addr;
      srv.close(() => resolve(port));
    });
  });
}

function spawnDetached(cmd: string[], logFile: string, env: Record<string, string>): number {
  const fd = openSync(logFile, "a");
  try {
    const proc = Bun.spawn(cmd, {
      env,
      stdin: "ignore",
      stdout: fd,
      stderr: fd,
      detached: true,
    });
    proc.unref();
    return proc.pid;
  } finally {
    closeSync(fd);
  }
}

async function cmdGate(args: string[]): Promise<number> {
  let gate: string;
  try {
    gate = validateGateName(args[0]);
  } catch (err) {
    console.log(`GATE_FAIL ${(err as Error).message}`);
    return 2;
  }

  const cwd = process.env.AR_CWD || process.cwd();
  const targetDir = armTargetDir(cwd, process.env.CARGO_TARGET_DIR);
  const env = baseEnv({
    CARGO_TARGET_DIR: targetDir,
    LLMH_GATE_PARITY_ONLY: "1",
  });

  try {
    const proc = Bun.spawn(["python3", "docs/tasks/_runner/arq0c.py", "gate", "--test", gate], {
      cwd,
      env,
      stdout: "pipe",
      stderr: "pipe",
    });
    const [stdout, stderr, code] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ]);
    if (code !== 0) {
      const tail = (stdout + "\n" + stderr)
        .trim()
        .split(/\r?\n/)
        .slice(-15)
        .join("  ")
        .slice(0, 140);
      console.log(`GATE_FAIL ${gate} rc=${code}: ${tail}`);
      return code;
    }
    console.log(`GATE_PASS ${gate}`);
    return 0;
  } finally {
    restoreArtifacts(cwd);
  }
}

async function cmdBench(): Promise<number> {
  const cwd = process.env.AR_CWD || process.cwd();
  const arm = path.basename(cwd);
  const home = process.env.HOME ?? os.homedir();
  const targetDir = armTargetDir(cwd, process.env.CARGO_TARGET_DIR);
  const serveBin = targetDir
    ? path.join(targetDir, "release/serve")
    : path.join(cwd, "engine/target/release/serve");
  const packDir = process.env.LLMH_PACK || path.join(home, ".cache/llm-homelab/pack-aligned");
  const ctx = process.env.LLMH_AR_CTX || "1k";
  const nonceSeed = process.env.LLMH_AB_NONCE_SEED || "autoresearch";
  const minMhz = Number(process.env.LLMH_MIN_GPU_MHZ || "900");

  if (!existsSync(packDir)) {
    console.log("BENCH_FAIL missing model pack directory");
    return 1;
  }
  if (!existsSync("bench/tools/gpufreq.py")) {
    console.log("BENCH_FAIL missing bench/tools/gpufreq.py");
    return 1;
  }
  if (!Number.isFinite(minMhz) || minMhz < 0) {
    console.log("BENCH_FAIL invalid LLMH_MIN_GPU_MHZ");
    return 1;
  }

  const tmpDir = mkdtempSync(path.join(process.env.TMPDIR || os.tmpdir(), `llmh-ar-bench-${arm}-`));
  const buildLog = path.join(tmpDir, "build.log");
  const srvLog = path.join(tmpDir, "serve.log");
  const outJson = path.join(tmpDir, "decode.json");
  const env = baseEnv({ CARGO_TARGET_DIR: targetDir });
  let activePid: number | null = null;

  const stopActive = async () => {
    if (activePid !== null) {
      const pid = activePid;
      activePid = null;
      await stopPid(pid);
    }
  };

  const runOnce = async (): Promise<BenchSampleResult> => {
    await stopActive();
    rmSync(outJson, { force: true });
    const port = await pickFreePort();
    const srvEnv = baseEnv({
      CARGO_TARGET_DIR: targetDir,
      LLMH_BACKEND: "metal",
      LLMH_BATCH_DECODE: "0",
      LLMH_BATCH_CAP: "32768",
      LLMH_QSA_INDEXER: "1",
      LLMH_KV_CAP: "32768",
      LLMH_PACK: packDir,
      LLMH_BIND: `127.0.0.1:${port}`,
    });
    const srvFd = openSync(srvLog, "w");
    const srv = Bun.spawn(["lockf", "-k", LOCK_PATH, serveBin], {
      cwd,
      env: srvEnv,
      stdin: "ignore",
      stdout: srvFd,
      stderr: srvFd,
    });
    closeSync(srvFd);
    activePid = srv.pid;

    let healthy = false;
    for (let i = 0; i < 900; i += 1) {
      if (!isAlive(srv.pid)) {
        const tail = existsSync(srvLog)
          ? readFileSync(srvLog, "utf8").trim().split(/\r?\n/).slice(-10).join("  ").slice(0, 100)
          : "";
        return { ok: false, reason: `serve_exited_early:${tail}` };
      }
      try {
        const resp = await fetch(`http://127.0.0.1:${port}/health`, {
          signal: AbortSignal.timeout(1000),
        });
        if (resp.ok) {
          healthy = true;
          break;
        }
      } catch {
        // still starting
      }
      await Bun.sleep(200);
    }
    if (!healthy) {
      return { ok: false, reason: "serve_health_timeout" };
    }

    const client = Bun.spawn(
      [
        "python3",
        "bench/decode_bench/run_decode.py",
        "--port",
        String(port),
        "--ctx",
        ctx,
        "--runs",
        "1",
        "--warmup",
        "1",
        "--nonce-seed",
        nonceSeed,
        "--out",
        outJson,
      ],
      { cwd, env, stdout: "pipe", stderr: "pipe" },
    );
    const [cOut, cErr, cCode] = await Promise.all([
      new Response(client.stdout).text(),
      new Response(client.stderr).text(),
      client.exited,
    ]);
    await stopActive();

    if (cCode !== 0 || !existsSync(outJson)) {
      const tail = (cOut + "\n" + cErr)
        .trim()
        .split(/\r?\n/)
        .slice(-10)
        .join("  ")
        .slice(0, 100);
      return { ok: false, reason: `run_decode:${tail}` };
    }
    const doc = JSON.parse(readFileSync(outJson, "utf8")) as Record<string, unknown>;
    return evaluateBenchSample(doc, ctx, minMhz, arm);
  };

  try {
    const build = Bun.spawn(
      ["cargo", "build", "--manifest-path", "engine/Cargo.toml", "--release", "-p", "server", "--bin", "serve"],
      { cwd, env, stdout: "pipe", stderr: "pipe" },
    );
    const [bOut, bErr, bCode] = await Promise.all([
      new Response(build.stdout).text(),
      new Response(build.stderr).text(),
      build.exited,
    ]);
    writeFileSync(buildLog, bOut + bErr);
    if (bCode !== 0) {
      const tail = (bOut + "\n" + bErr)
        .trim()
        .split(/\r?\n/)
        .slice(-10)
        .join("  ")
        .slice(0, 100);
      console.log(`BENCH_FAIL build: ${tail}`);
      return 1;
    }
    if (!existsSync(serveBin)) {
      console.log("BENCH_FAIL serve binary not found after build");
      return 1;
    }

    let result = await runOnce();
    if (!result.ok && result.retry) {
      await Bun.sleep(10_000);
      // Enforce min_mhz on the retry as well (never silently accept throttled clocks).
      result = await runOnce();
    }
    if (!result.ok || !result.payload) {
      console.log(`BENCH_FAIL ${result.reason ?? "unknown"}`);
      return 1;
    }
    console.log(JSON.stringify(result.payload));
    return 0;
  } finally {
    await stopActive();
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function cmdProposerStart(): Promise<number> {
  const port = validatePort(process.env.LLMH_PROPOSER_PORT ?? "18099", 65534);
  const upstreamPort = port + 1;
  const thinkingBudget = validateNonNegInt(
    process.env.LLMH_PROPOSER_THINKING_BUDGET ?? "0",
    "thinking budget",
  );
  const temperature = validateTemperature(process.env.LLMH_PROPOSER_TEMPERATURE ?? "0.7");

  const home = process.env.HOME ?? os.homedir();
  const repoRoot =
    process.env.AR_REPO_ROOT || path.resolve(path.dirname(Bun.main), "../..");
  const serveBin =
    process.env.AR_PROPOSER_BIN ||
    (process.env.CARGO_TARGET_DIR
      ? path.join(process.env.CARGO_TARGET_DIR.replace(/\/+$/, ""), "tree/release/serve")
      : path.join(repoRoot, "engine/target/release/serve"));
  const packDir = process.env.LLMH_PACK || path.join(home, ".cache/llm-homelab/pack-aligned");
  const outDir = process.env.AR_OUT_DIR || "/tmp";
  mkdirSync(outDir, { recursive: true });

  const pidFile = path.join(outDir, "proposer.pid");
  const proxyPidFile = path.join(outDir, "proposer_proxy.pid");
  const logFile = path.join(outDir, "proposer.log");
  const proxyLogFile = path.join(outDir, "proposer_proxy.log");

  if (!existsSync(serveBin)) {
    console.error(`PROPOSER_START_FAIL serve binary not found: ${serveBin}`);
    return 1;
  }
  if (!existsSync(packDir)) {
    console.error("PROPOSER_START_FAIL missing model pack directory");
    return 1;
  }

  const servePid = spawnDetached(
    ["lockf", "-k", LOCK_PATH, serveBin],
    logFile,
    baseEnv({
      LLMH_BACKEND: "metal",
      LLMH_BATCH_DECODE: "0",
      LLMH_BATCH_CAP: "32768",
      LLMH_QSA_INDEXER: "1",
      LLMH_KV_CAP: "32768",
      LLMH_PACK: packDir,
      LLMH_BIND: `127.0.0.1:${upstreamPort}`,
    }),
  );
  writeFileSync(pidFile, `${servePid}\n`);

  const scriptPath = path.join(repoRoot, "bench/autoresearch/ar.ts");
  const proxyPid = spawnDetached(
    [
      process.execPath,
      "run",
      scriptPath,
      "proxy",
      String(port),
      String(upstreamPort),
      String(thinkingBudget),
      String(temperature),
    ],
    proxyLogFile,
    baseEnv(),
  );
  writeFileSync(proxyPidFile, `${proxyPid}\n`);

  await Bun.sleep(1000);
  if (!isAlive(servePid)) {
    await stopPid(proxyPid);
    rmSync(pidFile, { force: true });
    rmSync(proxyPidFile, { force: true });
    console.error("PROPOSER_START_FAIL serve exited immediately");
    return 1;
  }
  if (!isAlive(proxyPid)) {
    await stopPid(servePid);
    rmSync(pidFile, { force: true });
    rmSync(proxyPidFile, { force: true });
    console.error("PROPOSER_START_FAIL proxy exited immediately");
    return 1;
  }

  console.log(
    `PROPOSER_STARTED pid=${servePid} proxy_pid=${proxyPid} bind=127.0.0.1:${port} upstream=127.0.0.1:${upstreamPort} thinking_budget=${thinkingBudget} temperature=${temperature}`,
  );
  return 0;
}

async function cmdProposerStop(): Promise<number> {
  const port = validatePort(process.env.LLMH_PROPOSER_PORT ?? "18099", 65534);
  const upstreamPort = port + 1;
  const outDir = process.env.AR_OUT_DIR || "/tmp";
  await stopPidFile(path.join(outDir, "proposer_proxy.pid"));
  await stopPidFile(path.join(outDir, "proposer.pid"));

  for (const p of [port, upstreamPort]) {
    let busy = true;
    for (let i = 0; i < 25; i += 1) {
      if (!(await portAnswers(p))) {
        busy = false;
        break;
      }
      await Bun.sleep(200);
    }
    if (busy) {
      console.error(`PROPOSER_STOP_FAIL endpoint 127.0.0.1:${p} still answering`);
      return 1;
    }
  }

  const lockCheck = Bun.spawnSync(["lockf", "-t", "10", LOCK_PATH, "true"], {
    stdout: "ignore",
    stderr: "ignore",
  });
  if (lockCheck.exitCode !== 0) {
    console.error(`PROPOSER_STOP_FAIL GPU lock still held: ${LOCK_PATH}`);
    return 1;
  }
  console.log(`PROPOSER_STOPPED port=${port} upstream=${upstreamPort} lock=free`);
  return 0;
}

async function cmdProxy(args: string[]): Promise<number> {
  if (args.length < 3 || args.length > 4) {
    console.error("usage: ar.ts proxy <listen_port> <upstream_port> <thinking_budget> [temperature]");
    return 2;
  }
  const listenPort = validatePort(args[0]);
  const upstreamPort = validatePort(args[1]);
  const thinkingBudget = validateNonNegInt(args[2], "thinking budget");
  const temperature = args[3] !== undefined ? validateTemperature(args[3]) : 0.7;
  if (listenPort === upstreamPort) {
    console.error("listen_port and upstream_port must differ");
    return 2;
  }

  const upstream = `http://127.0.0.1:${upstreamPort}`;
  Bun.serve({
    hostname: "127.0.0.1",
    port: listenPort,
    idleTimeout: 255,
    async fetch(req) {
      const url = new URL(req.url);
      if (req.method === "GET" && (url.pathname === "/v1/models" || url.pathname === "/health")) {
        try {
          const resp = await fetch(`${upstream}${url.pathname}`, {
            signal: AbortSignal.timeout(5000),
          });
          return new Response(await resp.arrayBuffer(), {
            status: resp.status,
            headers: {
              "Content-Type": resp.headers.get("Content-Type") ?? "application/json",
            },
          });
        } catch {
          return Response.json({ error: "upstream_not_ready" }, { status: 503 });
        }
      }

      if (req.method === "POST" && url.pathname === "/v1/chat/completions") {
        const raw = await req.arrayBuffer();
        if (raw.byteLength > MAX_PROXY_BODY_BYTES) {
          return Response.json({ error: "payload_too_large" }, { status: 413 });
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(new TextDecoder().decode(raw));
        } catch {
          return Response.json({ error: "invalid_json" }, { status: 400 });
        }
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          return Response.json({ error: "expected_json_object" }, { status: 400 });
        }
        const payload = parsed as Record<string, unknown>;
        applyThinkingAndSampling(payload, thinkingBudget, temperature);
        augmentPromptDiversity(payload);
        try {
          const resp = await fetch(`${upstream}${url.pathname}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            signal: AbortSignal.timeout(600_000),
          });
          return new Response(await resp.arrayBuffer(), {
            status: resp.status,
            headers: {
              "Content-Type": resp.headers.get("Content-Type") ?? "application/json",
            },
          });
        } catch (err) {
          return Response.json({ error: (err as Error).message }, { status: 502 });
        }
      }

      return Response.json({ error: "not_found" }, { status: 404 });
    },
  });

  // Keep server alive until terminated.
  await new Promise(() => {});
  return 0;
}

if (import.meta.main) {
  const [cmd, ...rest] = process.argv.slice(2);
  let code = 2;
  switch (cmd) {
    case "gate":
      code = await cmdGate(rest);
      break;
    case "bench":
      code = await cmdBench();
      break;
    case "proposer-start":
      code = await cmdProposerStart();
      break;
    case "proposer-stop":
      code = await cmdProposerStop();
      break;
    case "proxy":
      code = await cmdProxy(rest);
      break;
    default:
      console.error(
        "usage: ar.ts <gate|bench|proposer-start|proposer-stop|proxy> [args...]",
      );
      code = 2;
  }
  process.exit(code);
}
