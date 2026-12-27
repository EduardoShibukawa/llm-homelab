#!/usr/bin/env bun
/**
 * Machine state gate for the self-hosted GPU runner (`llmh-gpu`), dispatched
 * via `mise run ci:machine-state -- pre|post` (and `.github/scripts/machine_state.sh` shim).
 */

import { appendFileSync } from "node:fs";

export interface MachineSnapshot {
  power: string;
  pressure: string;
  freePct: string;
  swapPct: number;
  swapText: string;
  servePids: string[];
  listeners: string[];
  lockHolders: string[];
  lightJobs: string;
}

export function parsePower(pmsetOutput: string): string {
  const firstLine = pmsetOutput.split(/\r?\n/, 1)[0] ?? "";
  const match = firstLine.match(/'([^']*)'/);
  return match ? match[1] : firstLine.trim();
}

export function parsePressureLevel(sysctlOutput: string): string {
  switch (sysctlOutput.trim()) {
    case "1":
      return "normal";
    case "2":
      return "warn";
    case "4":
      return "critical";
    default:
      return "unknown";
  }
}

export function parseFreePct(memPressureOutput: string): string {
  for (const line of memPressureOutput.split(/\r?\n/)) {
    const idx = line.indexOf(": ");
    if (idx !== -1 && line.toLowerCase().includes("free percentage")) {
      return line.slice(idx + 2).trim();
    }
  }
  return "";
}

export function parseSwapUsage(swapOutput: string): { swapPct: number; swapText: string } {
  const tokens = swapOutput.trim().split(/\s+/);
  // Format: "total = 1024.00M  used = 128.00M  free = 896.00M  (encrypted)"
  const totalToken = tokens[2] ?? "0M";
  const usedToken = tokens[5] ?? "0M";
  const total = Number(totalToken.replace(/M$/i, ""));
  const used = Number(usedToken.replace(/M$/i, ""));
  const swapPct = Number.isFinite(total) && total > 0 && Number.isFinite(used)
    ? Math.trunc((used * 100) / total)
    : 0;
  return { swapPct, swapText: `${usedToken} / ${totalToken}` };
}

export function busyReason(
  snap: MachineSnapshot,
  waitLight: boolean,
  maxSwapPct: number,
): string {
  if (snap.power !== "AC Power") return "not on AC power";
  if (snap.servePids.length > 0) return `serve already running (pid ${snap.servePids.join(" ")})`;
  if (snap.listeners.length > 0) return `something listens on LLM port(s) ${snap.listeners.join(" ")}`;
  if (snap.lockHolders.length > 0) return `GPU lock held by pid ${snap.lockHolders.join(" ")}`;
  if (waitLight && snap.lightJobs !== "not checked" && snap.lightJobs.trim() !== "") {
    return `light runner job running (pid ${snap.lightJobs.trim()})`;
  }
  if (snap.pressure === "critical") return "memory pressure critical";
  if (snap.swapPct >= maxSwapPct) return `swap ${snap.swapPct}% >= ${maxSwapPct}%`;
  return "";
}

export function formatMarkdownTable(
  title: string,
  verdict: string,
  snap: MachineSnapshot,
): string {
  return [
    `### Machine state: ${title}`,
    "",
    "| check | value |",
    "|---|---|",
    `| power | ${snap.power} |`,
    `| memory pressure | ${snap.pressure} (free ${snap.freePct || "?"}) |`,
    `| swap used | ${snap.swapText} (${snap.swapPct}%) |`,
    `| serve processes | ${snap.servePids.length > 0 ? snap.servePids.join(" ") : "none"} |`,
    `| listening LLM ports | ${snap.listeners.length > 0 ? snap.listeners.join(" ") : "none"} |`,
    `| GPU lock holders | ${snap.lockHolders.length > 0 ? snap.lockHolders.join(" ") : "none"} |`,
    `| light runner jobs | ${snap.lightJobs || "none"} |`,
    `| verdict | ${verdict} |`,
    "",
    "",
  ].join("\n");
}

export function formatStateJson(
  when: string,
  verdict: string,
  snap: MachineSnapshot,
): string {
  const gpu_lock = snap.lockHolders.length > 0 ? "held" : "free";
  let light_jobs: string;
  if (snap.lightJobs === "not checked") light_jobs = "not checked";
  else if (snap.lightJobs.trim() === "") light_jobs = "none";
  else light_jobs = "running";

  let kind = "other";
  if (verdict.startsWith("free")) kind = "free";
  else if (verdict === "clean") kind = "clean";
  else if (verdict.startsWith("BUSY")) kind = "busy";
  else if (verdict.startsWith("LEFTOVER")) kind = "leftover";

  return JSON.stringify({
    when,
    power: snap.power,
    pressure: snap.pressure,
    swap_pct: snap.swapPct,
    gpu_lock,
    light_jobs,
    verdict: kind,
  });
}

function runCmd(cmd: string[]): { stdout: string; exitCode: number } {
  const res = Bun.spawnSync(cmd, { stdout: "pipe", stderr: "ignore" });
  return {
    stdout: new TextDecoder().decode(res.stdout),
    exitCode: res.exitCode ?? 1,
  };
}

function listPids(cmd: string[]): string[] {
  const { stdout, exitCode } = runCmd(cmd);
  if (exitCode !== 0) return [];
  return stdout
    .split(/\s+/)
    .map((s) => s.trim())
    .filter((s) => /^\d+$/.test(s));
}

function takeSnapshot(
  lockPath: string,
  ports: string[],
  waitLight: boolean,
  lightWorker: string,
): MachineSnapshot {
  const power = parsePower(runCmd(["pmset", "-g", "batt"]).stdout);
  const pressure = parsePressureLevel(
    runCmd(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).stdout,
  );
  const freePct = parseFreePct(runCmd(["memory_pressure", "-Q"]).stdout);
  const { swapPct, swapText } = parseSwapUsage(
    runCmd(["sysctl", "-n", "vm.swapusage"]).stdout,
  );
  const servePids = listPids(["pgrep", "-x", "serve"]);
  const listeners = ports.filter(
    (p) => runCmd(["lsof", "-nP", `-iTCP:${p}`, "-sTCP:LISTEN", "-t"]).exitCode === 0,
  );
  const lockHolders = listPids(["lsof", "-t", lockPath]);
  const lightJobs = waitLight ? listPids(["pgrep", "-f", lightWorker]).join(" ") : "not checked";
  return { power, pressure, freePct, swapPct, swapText, servePids, listeners, lockHolders, lightJobs };
}

function pidCwd(pid: string): string {
  const { stdout } = runCmd(["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"]);
  for (const line of stdout.split(/\r?\n/)) {
    if (line.startsWith("n")) return line.slice(1);
  }
  return "";
}

function emitReport(
  title: string,
  verdict: string,
  snap: MachineSnapshot,
  summaryPath: string,
  stateOutPath: string,
): void {
  const md = formatMarkdownTable(title, verdict, snap);
  process.stdout.write(md);
  if (summaryPath && summaryPath !== "/dev/null") {
    appendFileSync(summaryPath, md);
  }
  if (stateOutPath) {
    appendFileSync(stateOutPath, formatStateJson(title, verdict, snap) + "\n");
  }
}

async function main(): Promise<number> {
  const mode = process.argv[2];
  if (mode !== "pre" && mode !== "post") {
    console.error("usage: machine_state.ts pre|post");
    return 2;
  }

  const lockPath = process.env.LLMH_PACK_LOCK || "/tmp/llmh-pack.lock";
  const ports = (process.env.LLMH_CI_PORTS || "8000 8011").split(/\s+/).filter(Boolean);
  const waitMin = Number(process.env.LLMH_CI_WAIT_MIN || "20");
  const maxSwapPct = Number(process.env.LLMH_CI_MAX_SWAP_PCT || "90");
  const summaryPath = process.env.GITHUB_STEP_SUMMARY || "";
  const stateOutPath = process.env.LLMH_CI_STATE_OUT || "";
  const waitLight = process.env.LLMH_CI_WAIT_LIGHT === "1";
  const lightWorker =
    process.env.LLMH_CI_LIGHT_WORKER || "actions-runner-light[^/ ]*/bin/Runner.Worker";

  if (mode === "pre") {
    const deadlineMs = Date.now() + waitMin * 60_000;
    while (true) {
      const snap = takeSnapshot(lockPath, ports, waitLight, lightWorker);
      const reason = busyReason(snap, waitLight, maxSwapPct);
      if (!reason) {
        emitReport("before", "free, starting", snap, summaryPath, stateOutPath);
        return 0;
      }
      if (Date.now() >= deadlineMs) {
        emitReport("before", `BUSY after ${waitMin} min: ${reason}`, snap, summaryPath, stateOutPath);
        console.log(`::error::GPU not free after ${waitMin} min: ${reason}`);
        return 1;
      }
      console.log(`waiting: ${reason}`);
      await Bun.sleep(30_000);
    }
  }

  const snap = takeSnapshot(lockPath, ports, waitLight, lightWorker);
  const work = process.env.GITHUB_WORKSPACE || process.env.AR_CWD || process.cwd();
  const leftover: string[] = [];
  for (const pid of [...snap.servePids, ...snap.lockHolders]) {
    if (pidCwd(pid).startsWith(work)) {
      leftover.push(pid);
    }
  }
  if (leftover.length > 0) {
    emitReport("after", `LEFTOVER job process: pid ${leftover.join(" ")}`, snap, summaryPath, stateOutPath);
    console.log("::error::the job left an engine process behind");
    return 1;
  }
  emitReport("after", "clean", snap, summaryPath, stateOutPath);
  return 0;
}

if (import.meta.main) {
  process.exit(await main());
}
