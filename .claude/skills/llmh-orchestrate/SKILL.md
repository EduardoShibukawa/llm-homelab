---
name: llmh-orchestrate
description: llm-homelab orchestration rules for coordinating local pi + llmh/qwen4-mtplx workers and Orca slices. Use when acting as coordinator (no Task/Dispatch ID) to plan, dispatch, review, and integrate work.
---

# llmh-orchestrate — coordinating work in llm-homelab

## Roles
- **Coordinator** (no Orca `Task`/`Dispatch ID` preamble): plan slices, write self-contained specs, dispatch via `orca orchestration worker-start`, review diffs, run final gates, and commit locally (never push).
- **Dispatched worker** (has `Task`/`Dispatch ID`): execute the slice directly without sub-dispatching, do not commit, report with `worker_done`.

## Default executor (`$0` API)
- Prefer local **`--agent pi --model llmh/qwen4-mtplx`** (1 worker at a time when using `:8011`).
- Use `opencode-go/*` or `antigravity` only for parallel disjoint work or when a slice needs a different model family.
- **Judge rule:** judge must be a different model family than the implementing worker.

## Sweet-spot spec formula for `pi/llmh`
- Scope: **1–5 files** (exact allowlist).
- Include: objective, invariants, exact `file:line` pointers, verification commands, and explicit constraints.
- Do **not** forbid editing files with private fields you expect the worker to inspect/wire; do **not** paste full implementation code.

## GPU / `:8011` exclusion
- **Never** run GPU benchmarks or pack gates while a local `pi/llmh` worker is actively calling `:8011`.
- Use `--no-start` with `scripts/bench_coding_agent.py` when `serve` already holds `/tmp/llmh-pack.lock`.

## Pre-integration coordinator checklist
1. Inspect `git status -s` and `git diff --stat`; preserve pre-existing untouched files (`compare_V12.json`, `S3_design.md`, `docs/benchmarks/ratchet.json`).
2. Verify `cd engine && cargo check --release --workspace --tests` → **0 warnings, 0 errors** (no gratuitous `#[allow]`, `#[ignore]`, or `--skip`).
3. Verify relevant unit/parity tests actually passed in the worker report (rerun only for gaps/contradictions).
4. Commit locally with a clean atomic message; never push/deploy.
