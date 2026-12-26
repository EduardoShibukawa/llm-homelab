#!/usr/bin/env bun
/**
 * serve.ts — typed Bun CLI for the llm-homelab server lifecycle.
 *
 * Replaces the fragile inline sh/python snippets that used to live in the
 * Makefile (`serve-bg`, `serve-stop`, `serve-status`). Zero external npm
 * dependencies: only Bun built-ins and node: built-ins.
 *
 * Usage: bun run scripts/serve.ts [start|stop|status|restart|logs]
 *   start    (default) start the server in the background under lockf
 *   stop     kill the server (PID file first, pkill fallback)
 *   status   probe /health and print the body
 *   restart  stop, wait ~1s, start
 *   logs     print the last 40 lines of the serve log
 */

import { closeSync, existsSync, openSync, readFileSync, unlinkSync } from "node:fs";
import { resolve } from "node:path";

const HOST = process.env.HOST ?? "127.0.0.1";
const PORT = process.env.PORT ?? "8000";
const MODEL =
  process.env.MODEL ?? `${process.env.HOME}/.cache/llm-homelab/qwen4-hf-q4pack`;
const PACK_LOCK = process.env.PACK_LOCK ?? "/tmp/llmh-pack.lock";
const SERVE_LOG = process.env.SERVE_LOG ?? "/tmp/llmh_serve.log";
const SERVE_PID = process.env.SERVE_PID ?? "/tmp/llmh_serve.pid";

const BASE = `http://${HOST}:${PORT}`;
const ROOT = resolve(import.meta.dir, "..");
const SERVE_BIN = "engine/target/release/serve";

// Defaults mirror the Makefile's SERVE_ENV; anything already present in the
// environment (e.g. exported by `make serve-bg`) wins.
const LLMH_DEFAULTS: Record<string, string> = {
  LLMH_BACKEND: "metal",
  LLMH_QSA_INDEXER: "1",
  LLMH_MTP_DEPTH: "3",
  LLMH_MTP_ADAPTIVE: "1",
  LLMH_LOOKUP_DRAFT: "1",
  LLMH_PREFIX_CACHE: "exact",
  LLMH_PREFIX_CACHE_SLOTS: "16",
  LLMH_PREFIX_CACHE_MAX_MB: "6144",
  LLMH_MAX_QUEUE: "32",
  LLMH_BATCH_DECODE: "1",
  LLMH_BATCH_CAP: "65536",
  LLMH_MAX_BATCH_SLOTS: "4",
  LLMH_BATCH_PREFILL_CHUNK: "256",
  LLMH_PREFILL_ADAPTIVE_CHUNK: "1",
  LLMH_KV_ONDEMAND: "1",
  LLMH_TRUNK_KV_FOLLOWS_BATCH: "1",
  LLMH_PREFIX_PAGES: "1",
  LLMH_PREFILL_PATH: "batched",
  LLMH_VERIFY_GDN_FUSE: "1",
};

function serveEnv(): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined) env[key] = value;
  }
  for (const [key, value] of Object.entries(LLMH_DEFAULTS)) {
    if (!env[key]) env[key] = value;
  }
  if (!env.LLMH_BIND) env.LLMH_BIND = `${HOST}:${PORT}`;
  return env;
}

async function fetchHealth(timeoutMs: number): Promise<Response | null> {
  try {
    return await fetch(`${BASE}/health`, { signal: AbortSignal.timeout(timeoutMs) });
  } catch {
    return null;
  }
}

function isHealthy(res: Response | null): boolean {
  return res !== null && res.ok;
}

function tailLines(path: string, count: number): string[] {
  if (!existsSync(path)) return [];
  const lines = readFileSync(path, "utf8").split("\n");
  while (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
  return lines.slice(-count);
}

async function start(): Promise<number> {
  if (isHealthy(await fetchHealth(2000))) {
    console.log(`serve already running on ${BASE}`);
    return 0;
  }
  const binPath = resolve(ROOT, SERVE_BIN);
  if (!existsSync(binPath)) {
    console.error(`missing binary ${SERVE_BIN} — run: make build-serve`);
    return 1;
  }

  const logFd = openSync(SERVE_LOG, "w");
  const proc = Bun.spawn(
    ["lockf", "-k", PACK_LOCK, "./target/release/serve", "--model", MODEL],
    {
      cwd: resolve(ROOT, "engine"),
      detached: true,
      stdin: "ignore",
      stdout: logFd,
      stderr: logFd,
      env: serveEnv(),
    },
  );
  closeSync(logFd);
  Bun.write(SERVE_PID, `${proc.pid}\n`);
  proc.unref();

  for (let i = 0; i < 30; i++) {
    await Bun.sleep(1000);
    if (isHealthy(await fetchHealth(2000))) {
      console.log(`serve ready on ${BASE} (pid=${proc.pid}, log=${SERVE_LOG})`);
      return 0;
    }
  }
  console.error(`timeout waiting for ${BASE}/health — see ${SERVE_LOG}`);
  for (const line of tailLines(SERVE_LOG, 20)) console.error(line);
  return 1;
}

async function stop(): Promise<number> {
  if (existsSync(SERVE_PID)) {
    const pid = Number.parseInt(readFileSync(SERVE_PID, "utf8").trim(), 10);
    if (Number.isFinite(pid) && pid > 0) {
      // Kill the entire detached process group (lockf + child `serve`)
      try {
        process.kill(-pid, "SIGTERM");
      } catch {
        try {
          process.kill(pid, "SIGTERM");
        } catch {
          // already gone — the pkill fallback below covers stragglers
        }
      }
    }
    unlinkSync(SERVE_PID);
  }
  Bun.spawnSync(["pkill", "-TERM", "-f", "target/release/serve --model"], {
    stdout: "ignore",
    stderr: "ignore",
  });
  for (let i = 0; i < 6; i++) {
    const check = Bun.spawnSync(["pgrep", "-x", "serve"], { stdout: "ignore", stderr: "ignore" });
    if (check.exitCode !== 0) break;
    await Bun.sleep(500);
  }
  // Force-kill any stuck Metal worker so it cannot leak ~20GB unified memory as an orphan
  const lingering = Bun.spawnSync(["pgrep", "-x", "serve"], { stdout: "ignore", stderr: "ignore" });
  if (lingering.exitCode === 0) {
    Bun.spawnSync(["pkill", "-9", "-x", "serve"], { stdout: "ignore", stderr: "ignore" });
  }
  console.log("serve stopped");
  return 0;
}

async function status(): Promise<number> {
  const res = await fetchHealth(2000);
  if (isHealthy(res)) {
    console.log(await res!.text());
    console.log(`log: ${SERVE_LOG}`);
    return 0;
  }
  console.error(`serve is not responding on ${BASE}`);
  return 1;
}

async function restart(): Promise<number> {
  await stop();
  await Bun.sleep(1000);
  return start();
}

async function logs(): Promise<number> {
  if (!existsSync(SERVE_LOG)) {
    console.log(`no log file at ${SERVE_LOG}`);
    return 0;
  }
  for (const line of tailLines(SERVE_LOG, 40)) console.log(line);
  return 0;
}

const USAGE = "usage: bun run scripts/serve.ts [start|stop|status|restart|logs]";

const command = process.argv[2] ?? "start";
switch (command) {
  case "start":
    process.exit(await start());
    break;
  case "stop":
    process.exit(await stop());
    break;
  case "status":
    process.exit(await status());
    break;
  case "restart":
    process.exit(await restart());
    break;
  case "logs":
    process.exit(await logs());
    break;
  default:
    console.error(USAGE);
    process.exit(2);
}