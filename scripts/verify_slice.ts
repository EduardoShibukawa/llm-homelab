#!/usr/bin/env bun
/**
 * Per-slice verification (CPU by default; GPU smoke only with `RUN_GPU=1`),
 * dispatched via `mise run verify:slice` (and `scripts/verify_slice.sh` shim).
 */

import path from "node:path";

function runStep(label: string, cmd: string[], cwd: string): void {
  console.log(`== ${label} ==`);
  const res = Bun.spawnSync(cmd, {
    cwd,
    stdin: "inherit",
    stdout: "inherit",
    stderr: "inherit",
  });
  if (res.exitCode !== 0) {
    process.exit(res.exitCode ?? 1);
  }
}

const repoRoot = path.resolve(path.dirname(Bun.main), "..");
const engineDir = path.join(repoRoot, "engine");

runStep("git status", ["git", "status", "--short"], repoRoot);
runStep("cargo check", ["cargo", "check", "-p", "gpu", "-p", "server"], engineDir);
runStep("gpu prefill tests", ["cargo", "test", "-p", "gpu", "prefill", "--lib"], engineDir);
runStep("spec tests", ["cargo", "test", "-p", "gpu", "spec::", "--lib"], engineDir);

if (process.env.RUN_GPU === "1") {
  runStep(
    "gpu smoke (lockf)",
    [
      "lockf",
      "-k",
      "/tmp/llmh-pack.lock",
      "cargo",
      "test",
      "-p",
      "gpu",
      "--release",
      "--lib",
      "gpu_paged_kv_matches_contiguous_kv",
      "--",
      "--ignored",
      "--nocapture",
    ],
    engineDir,
  );
}

console.log("OK");
