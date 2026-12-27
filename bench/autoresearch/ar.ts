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

import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  closeSync,
  readdirSync,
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
const DEFAULT_MAX_CLOCK_DRIFT = 0.03;
const LEDGER_ROW_RE = /^(\d+)\t\d{4}-[^\t]+\tmodel:\d+\t([^\n]*)$/gm;
const KERNEL_DECL_RE = /\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;

export interface BenchSampleResult {
  ok: boolean;
  retry?: boolean;
  reason?: string;
  payload?: {
    decode_tok_s?: number;
    ttft_s?: number;
    verify3_tok_s_gpu?: number;
    verify3_gpu_ms?: number;
    gpu_mhz: number | null;
    ctx?: string;
    arm: string;
    stage2?: string;
  };
}

export interface FunnelPair {
  tree: number;
  cand: number;
  tree_mhz?: number | null;
  cand_mhz?: number | null;
}

interface FunnelState {
  candKey: string;
  pendingArm: { arm: string; metric: number; gpu_mhz: number | null } | null;
  pairs: FunnelPair[];
}

export function resolveSmokeGate(targetFile: string): string {
  const norm = targetFile.replace(/\\/g, "/");
  if (norm.includes("src/verify/")) return "v14_verify";
  if (norm.includes("src/spec/")) return "v13b_mtp";
  return "v9_e2e";
}

export function checkClockDrift(
  mhzA: number | null,
  mhzB: number | null,
  maxDrift = DEFAULT_MAX_CLOCK_DRIFT,
): { ok: boolean; drift: number | null } {
  if (
    mhzA === null ||
    mhzB === null ||
    !Number.isFinite(mhzA) ||
    !Number.isFinite(mhzB) ||
    mhzA <= 0 ||
    mhzB <= 0
  ) {
    return { ok: true, drift: null };
  }
  const drift = Math.abs(mhzA - mhzB) / mhzA;
  return { ok: drift <= maxDrift, drift };
}

export function parseGpuFreqActiveMhz(csv: string): number | null {
  const active: number[] = [];
  const positive: number[] = [];
  for (const rawLine of csv.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || line.startsWith("unix_ms,")) continue;
    const cols = line.split(",");
    if (cols.length < 3) continue;
    const activePct = Number(cols[1]);
    const avgMhz = Number(cols[2]);
    if (!Number.isFinite(avgMhz) || avgMhz <= 0) continue;
    positive.push(avgMhz);
    if (Number.isFinite(activePct) && activePct >= 20) {
      active.push(avgMhz);
    }
  }
  const sample = active.length > 0 ? active : positive;
  if (sample.length === 0) return null;
  const mean = sample.reduce((acc, v) => acc + v, 0) / sample.length;
  return Math.round(mean * 10) / 10;
}

export function evaluateGpuTsSample(
  doc: Record<string, unknown>,
  minMhz: number,
  arm: string,
  csvGpuMhz: number | null,
): BenchSampleResult {
  if (doc.power !== "AC Power" || doc.valid !== true) {
    return { ok: false, reason: "not_ac_power" };
  }
  const rawDocMhz = doc.gpu_mhz;
  const mhz =
    csvGpuMhz !== null && Number.isFinite(csvGpuMhz) && csvGpuMhz > 0
      ? csvGpuMhz
      : typeof rawDocMhz === "number" && Number.isFinite(rawDocMhz) && rawDocMhz > 0
        ? rawDocMhz
        : null;
  if (mhz !== null && mhz < minMhz) {
    return {
      ok: false,
      retry: true,
      reason: `gpu_clock_below_floor:${mhz.toFixed(1)}<${minMhz.toFixed(1)}`,
    };
  }
  const tokS = doc.verify3_tok_s_gpu;
  const gpuMs = doc.verify3_gpu_ms;
  if (
    typeof tokS !== "number" ||
    !Number.isFinite(tokS) ||
    tokS <= 0 ||
    typeof gpuMs !== "number" ||
    !Number.isFinite(gpuMs) ||
    gpuMs <= 0
  ) {
    return { ok: false, reason: "missing_gpu_ts_metric" };
  }
  return {
    ok: true,
    payload: {
      verify3_tok_s_gpu: Math.round(tokS * 1000) / 1000,
      verify3_gpu_ms: Math.round(gpuMs * 10000) / 10000,
      gpu_mhz: mhz !== null ? Math.round(mhz * 10) / 10 : null,
      arm,
    },
  };
}

function medianNumber(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

export function shouldTriggerStage2(
  pairs: FunnelPair[],
  reps: number,
  minGain: number,
): boolean {
  if (reps <= 0 || pairs.length < reps) return false;
  const window = pairs.slice(-reps);
  const gains: number[] = [];
  for (const p of window) {
    if (!Number.isFinite(p.tree) || !Number.isFinite(p.cand) || p.tree <= 0) {
      return false;
    }
    if (!(p.cand > p.tree)) return false;
    gains.push((p.cand - p.tree) / p.tree);
  }
  return medianNumber(gains) >= minGain;
}

export function nextForwardedPromptSeq(outDir: string): number {
  const dir = path.join(outDir, "prompts_sent");
  if (!existsSync(dir)) return 1;
  let max = 0;
  for (const name of readdirSync(dir)) {
    const m = name.match(/^req-(\d+)\.json$/);
    if (!m) continue;
    const n = Number(m[1]);
    if (Number.isInteger(n) && n > max) max = n;
  }
  return max + 1;
}

export function saveForwardedPrompt(
  outDir: string,
  seq: number,
  payload: Record<string, unknown>,
  home: string,
): string {
  const dir = path.join(outDir, "prompts_sent");
  mkdirSync(dir, { recursive: true });
  const filePath = path.join(dir, `req-${String(seq).padStart(4, "0")}.json`);
  const serialized = JSON.stringify(payload, null, 2);
  const sanitized = home ? serialized.split(home).join("~") : serialized;
  writeFileSync(filePath, sanitized + "\n");
  return filePath;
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

async function runGateOnce(
  gate: string,
  cwd: string,
  targetDir: string | undefined,
): Promise<{ ok: boolean; code: number; tail: string }> {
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
    const tail = (stdout + "\n" + stderr)
      .trim()
      .split(/\r?\n/)
      .slice(-15)
      .join("  ")
      .slice(0, 140);
    return { ok: code === 0, code, tail };
  } finally {
    restoreArtifacts(cwd);
  }
}

function detectSmokeTarget(cwd: string): string {
  if (process.env.AR_TARGET_FILE) return process.env.AR_TARGET_FILE;
  const diff = Bun.spawnSync(["git", "diff", "--name-only", "HEAD"], {
    cwd,
    stdout: "pipe",
    stderr: "ignore",
  });
  const files = new TextDecoder().decode(diff.stdout).split(/\r?\n/).filter(Boolean);
  return files[0] ?? "";
}

async function cmdGate(args: string[]): Promise<number> {
  const cwd = process.env.AR_CWD || process.cwd();
  let gate: string;
  if (args[0] === "smoke") {
    gate = resolveSmokeGate(detectSmokeTarget(cwd));
  } else {
    try {
      gate = validateGateName(args[0]);
    } catch (err) {
      console.log(`GATE_FAIL ${(err as Error).message}`);
      return 2;
    }
  }

  const targetDir = armTargetDir(cwd, process.env.CARGO_TARGET_DIR);
  const res = await runGateOnce(gate, cwd, targetDir);
  if (!res.ok) {
    console.log(`GATE_FAIL ${gate} rc=${res.code}: ${res.tail}`);
    return res.code;
  }
  console.log(`GATE_PASS ${gate}`);
  return 0;
}

function computeCandKey(cwd: string): string {
  const candDir = path.join(path.dirname(cwd), "cand");
  const dir = existsSync(candDir) ? candDir : cwd;
  const headRes = Bun.spawnSync(["git", "rev-parse", "HEAD"], {
    cwd: dir,
    stdout: "pipe",
    stderr: "ignore",
  });
  const diffRes = Bun.spawnSync(["git", "diff"], {
    cwd: dir,
    stdout: "pipe",
    stderr: "ignore",
  });
  const h = createHash("sha256");
  h.update(headRes.stdout);
  h.update("\n");
  h.update(diffRes.stdout);
  return h.digest("hex").slice(0, 16);
}

function readFunnelState(statePath: string, candKey: string): FunnelState {
  try {
    if (existsSync(statePath)) {
      const parsed = JSON.parse(readFileSync(statePath, "utf8")) as FunnelState;
      if (parsed && parsed.candKey === candKey && Array.isArray(parsed.pairs)) {
        return parsed;
      }
    }
  } catch {
    // start fresh
  }
  return { candKey, pendingArm: null, pairs: [] };
}

function writeFunnelState(statePath: string, state: FunnelState): void {
  mkdirSync(path.dirname(statePath), { recursive: true });
  writeFileSync(statePath, JSON.stringify(state) + "\n");
}

async function runGpuTsBench(): Promise<number> {
  const cwd = process.env.AR_CWD || process.cwd();
  const arm = path.basename(cwd);
  const home = process.env.HOME ?? os.homedir();
  const baseTargetDir = process.env.CARGO_TARGET_DIR?.replace(/\/+$/, "");
  const targetDir = armTargetDir(cwd, baseTargetDir);
  const packDir = process.env.LLMH_PACK || path.join(home, ".cache/llm-homelab/pack-aligned");
  const minMhz = Number(process.env.LLMH_MIN_GPU_MHZ || "900");
  const maxClockDrift = Number(process.env.LLMH_AR_MAX_CLOCK_DRIFT || String(DEFAULT_MAX_CLOCK_DRIFT));
  const reps = Number(process.env.LLMH_AR_REPS || "3");
  const minGain = Number(process.env.LLMH_AR_MIN_GAIN || "0.015");
  const stage2Enabled = process.env.LLMH_AR_STAGE2_ENABLED !== "0";

  if (!existsSync(packDir)) {
    console.log("BENCH_FAIL missing model pack directory");
    return 1;
  }
  if (!existsSync("bench/tools/gpufreq.py")) {
    console.log("BENCH_FAIL missing bench/tools/gpufreq.py");
    return 1;
  }
  if (!Number.isFinite(minMhz) || minMhz < 0 || !Number.isFinite(maxClockDrift) || maxClockDrift < 0) {
    console.log("BENCH_FAIL invalid clock guard parameters");
    return 1;
  }

  const tmpDir = mkdtempSync(path.join(process.env.TMPDIR || os.tmpdir(), `llmh-ar-gputs-${arm}-`));
  const outJson = path.join(tmpDir, "gpu_ts.json");
  const freqCsv = path.join(tmpDir, "gpufreq.csv");
  const freqLog = path.join(tmpDir, "gpufreq.log");
  const env = baseEnv({ CARGO_TARGET_DIR: targetDir, LLMH_PACK: packDir });

  try {
    const build = Bun.spawn(
      [
        "cargo",
        "test",
        "--manifest-path",
        "engine/Cargo.toml",
        "--release",
        "-p",
        "gpu",
        "--test",
        "v14_verify",
        "--no-run",
        "--message-format=json",
      ],
      { cwd, env, stdout: "pipe", stderr: "pipe" },
    );
    const [bOut, bErr, bCode] = await Promise.all([
      new Response(build.stdout).text(),
      new Response(build.stderr).text(),
      build.exited,
    ]);
    if (bCode !== 0) {
      const tail = (bOut + "\n" + bErr)
        .trim()
        .split(/\r?\n/)
        .slice(-10)
        .join("  ")
        .slice(0, 120);
      console.log(`BENCH_FAIL build_v14: ${tail}`);
      return 1;
    }

    let testBin = "";
    for (const line of bOut.split(/\r?\n/)) {
      if (!line.startsWith("{")) continue;
      try {
        const msg = JSON.parse(line) as {
          reason?: string;
          target?: { name?: string };
          executable?: string | null;
        };
        if (msg.reason === "compiler-artifact" && msg.target?.name === "v14_verify" && msg.executable) {
          testBin = msg.executable;
        }
      } catch {
        // ignore non-JSON lines
      }
    }
    if (!testBin || !existsSync(testBin)) {
      console.log("BENCH_FAIL v14_verify executable not found after build");
      return 1;
    }

    const runOnce = async (): Promise<BenchSampleResult> => {
      rmSync(outJson, { force: true });
      rmSync(freqCsv, { force: true });
      const freqFd = openSync(freqLog, "w");
      const freqProc = Bun.spawn(["python3", "bench/tools/gpufreq.py", freqCsv, "100"], {
        cwd,
        env,
        stdin: "ignore",
        stdout: freqFd,
        stderr: freqFd,
      });
      closeSync(freqFd);

      try {
        const probeEnv = baseEnv({
          CARGO_TARGET_DIR: targetDir,
          LLMH_PACK: packDir,
          LLMH_V14_GPU_TS_OUT: outJson,
        });
        const probe = Bun.spawn(
          ["lockf", "-k", LOCK_PATH, testBin, "--exact", "v14_gpu_ts_probe", "--ignored", "--nocapture"],
          { cwd, env: probeEnv, stdout: "pipe", stderr: "pipe" },
        );
        const [pOut, pErr, pCode] = await Promise.all([
          new Response(probe.stdout).text(),
          new Response(probe.stderr).text(),
          probe.exited,
        ]);
        if (pCode !== 0 || !existsSync(outJson)) {
          const tail = (pOut + "\n" + pErr)
            .trim()
            .split(/\r?\n/)
            .slice(-10)
            .join("  ")
            .slice(0, 120);
          return { ok: false, reason: `gpu_ts_probe:${tail}` };
        }
      } finally {
        await stopPid(freqProc.pid);
      }

      const csvMhz = existsSync(freqCsv)
        ? parseGpuFreqActiveMhz(readFileSync(freqCsv, "utf8"))
        : null;
      const doc = JSON.parse(readFileSync(outJson, "utf8")) as Record<string, unknown>;
      return evaluateGpuTsSample(doc, minMhz, arm, csvMhz);
    };

    const statePath = path.join(baseTargetDir || os.tmpdir(), "ar_funnel_state.json");
    const candKey = computeCandKey(cwd);
    const state = readFunnelState(statePath, candKey);

    let result = await runOnce();
    if (!result.ok && result.retry) {
      await Bun.sleep(10_000);
      // Enforce min_mhz on retry as well (never silently accept throttled clocks).
      result = await runOnce();
    }
    if (!result.ok || !result.payload || typeof result.payload.verify3_tok_s_gpu !== "number") {
      console.log(`BENCH_FAIL ${result.reason ?? "unknown"}`);
      return 1;
    }

    if (state.pendingArm && state.pendingArm.arm !== arm) {
      let driftCheck = checkClockDrift(state.pendingArm.gpu_mhz, result.payload.gpu_mhz, maxClockDrift);
      for (let retryIdx = 0; !driftCheck.ok && retryIdx < 2; retryIdx += 1) {
        await Bun.sleep(5_000);
        const retried = await runOnce();
        if (!retried.ok || !retried.payload || typeof retried.payload.verify3_tok_s_gpu !== "number") {
          state.pendingArm = null;
          writeFunnelState(statePath, state);
          console.log(`BENCH_FAIL ${retried.reason ?? "clock_drift_retry_failed"}`);
          return 1;
        }
        result = retried;
        driftCheck = checkClockDrift(state.pendingArm.gpu_mhz, result.payload.gpu_mhz, maxClockDrift);
      }
      if (!driftCheck.ok) {
        const dPct = driftCheck.drift !== null ? (driftCheck.drift * 100).toFixed(2) : "?";
        const prevMhz = state.pendingArm.gpu_mhz ?? "?";
        state.pendingArm = null;
        writeFunnelState(statePath, state);
        console.log(`BENCH_FAIL intra_pair_clock_drift:${dPct}%>${(maxClockDrift * 100).toFixed(1)}% (${prevMhz}vs${result.payload.gpu_mhz})`);
        return 1;
      }

      const pair: FunnelPair =
        arm === "cand"
          ? {
              tree: state.pendingArm.metric,
              cand: result.payload.verify3_tok_s_gpu,
              tree_mhz: state.pendingArm.gpu_mhz,
              cand_mhz: result.payload.gpu_mhz,
            }
          : {
              tree: result.payload.verify3_tok_s_gpu,
              cand: state.pendingArm.metric,
              tree_mhz: result.payload.gpu_mhz,
              cand_mhz: state.pendingArm.gpu_mhz,
            };
      state.pairs.push(pair);
      state.pendingArm = null;
      writeFunnelState(statePath, state);

      if (
        stage2Enabled &&
        arm === "cand" &&
        shouldTriggerStage2(state.pairs, reps, minGain)
      ) {
        const smokeGate = resolveSmokeGate(detectSmokeTarget(cwd));
        for (const gate of PACK_GATES) {
          if (gate === smokeGate) continue;
          const gateRes = await runGateOnce(gate, cwd, targetDir);
          if (!gateRes.ok) {
            console.log(`STAGE2_GATE_FAIL ${gate} rc=${gateRes.code}: ${gateRes.tail}`);
            return 1;
          }
        }
        result.payload.stage2 = "pass";
      }
    } else {
      state.pendingArm = {
        arm,
        metric: result.payload.verify3_tok_s_gpu,
        gpu_mhz: result.payload.gpu_mhz,
      };
      writeFunnelState(statePath, state);
    }

    console.log(JSON.stringify(result.payload));
    return 0;
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function cmdBench(): Promise<number> {
  if (process.env.LLMH_AR_BENCH_MODE === "gpu_ts") {
    return runGpuTsBench();
  }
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
    baseEnv({ AR_OUT_DIR: outDir }),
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
  const outDir = process.env.AR_OUT_DIR || "";
  const home = process.env.HOME ?? os.homedir();
  let reqSeq = outDir ? nextForwardedPromptSeq(outDir) - 1 : 0;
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
        if (outDir) {
          reqSeq += 1;
          try {
            saveForwardedPrompt(outDir, reqSeq, payload, home);
          } catch {
            // do not fail proxy request if audit log write fails
          }
        }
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
