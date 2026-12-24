---
id: SPEC-PALCO-UI-V3
title: "Palco UI V3 — educational, realtime, debug-oriented dashboard"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Palco UI V3 (UX redesign)

## Why
The current UI exposes raw metrics without context. The user does not know what to look at, the
controls do not reflect the real state and the logs are not realtime. The vision of `choro/palco`
(README) is to be **educational and honest**: show what happens, why it matters and what to do.

## Principles
- **Few numbers, well explained** (progressive disclosure: Overview → detail).
- **Truly realtime** (SSE `/api/logs/stream`; metrics via light polling).
- **Explicit state**: buttons disabled according to state (`rodando`/`iniciando`/`parando`/`offline`).
- **Single Conversation/Artifacts component** reused in Sessions and Benchmarks.
- **Data source ≠ tab**: agentsview feeds sessions, but has no tab of its own.
- **Safe by default**: touching config = "apply & restart" (confirmation); benchmark only with a free GPU (`serve_process_count==1`, drained queue).

## IA (tabs)

### 1. Overview (home)
- **Controls**: Start/Stop/Restart with real state (`/health` + in-flight action). Start disabled if running.
- **4 KPIs** (with 1 educational line each): decode `tok/s`, `TTFT/prefill`, `cache KV` (% + hit/disk), `memória/pressão` (RSS, swap, pressure, OOM=0).
- **Realtime logs** (SSE `/api/logs/stream`) + filter (text, level, `spec_prof|ttft_prof|erro|aviso`).
- **Active config (read-only)**: `LLMH_*` flags + optimized/default/adjust badge. Editing = "Apply & restart" (future, explicit confirmation).

### 2. Metrics (deep debug)
Grouped, each card = value + sparkline + "what it means / when to worry / what to adjust":
- **Performance**: TTFT, TPOT, queue_wait, prefill vs decode, accept_rate/rollbacks (spec).
- **Cache & Memory**: cache_mb/%/cliff, hits (ram/disk), disk spill, RSS, swap, memory_pressure.
- **GPU & System**: gpu_busy, cpu/load, ncpu, serve_process_count (must be 1), gpu_oom.
- **Errors**: requests_ok/err, latest errors.

### 3. Sessions
- List (agentsview) with overall metrics per session (prompt tokens, TTFT/TPOT, cache hit, status).
- Drill-down per session: metrics + the session's filtered logs + **Conversation** (formatted realtime transcript) + **Artifacts**.
- Depends on M2 (`x-llmh-session`, `/metrics/sessions`) for real per-session metrics/logs; transcript already via agentsview.

### 4. Benchmarks (integrated runner)
- Presets: greenfield / coding-agent / quality, with parameters.
- Runs via the backend (controlled spawn), **only if the GPU is free** (lockf + drained queue); shows live progress.
- Reuses the **Conversation/Artifacts** component (replay of the iterations). The Visual comparator becomes part of this (input: prompt+system+initial artifact; output: generated artifacts).

## Shared components
- `ChatTranscript` (messages+artifacts, realtime, collapse large blocks) — used in Sessions and Benchmarks.
- `KpiCard` (value, label, educational hint, ok/warn/bad state).
- `LogTail` (SSE, filter, autoscroll).

## Slices
- **V3.0**: new navigation shell + Overview (KPIs+controls with real state confirmed via `/health`, Start disabled if running) + realtime SSE `LogTail` (onopen/onerror, pause/autoscroll, text/level filter). Consolidate polling into a store. Remove the "AgentsView" label (the data source stays).
- **V3.1**: grouped Metrics tab + educational texts (what it is / when to worry / what to do) + read-only active Config (diff+confirm+restart only in an explicit slice).
- **V3.2**: Sessions drill-down + shared `ChatTranscript` + artifacts (depends on M2 for per-session metrics/logs; agentsview as the transitional transcript source).
- **V3.3**: unified Benchmarks runner + replay + integrated visual (fail-closed: lockf, free GPU, drained queue, 1 run, cancel/timeout).
- **V3.4**: **Insights** tab — deterministic analysis (M3 advisor rules) + explanation by the local model (`:8011`) with a bounded prompt, only with a drained queue, "suggestion (may be wrong)" label, never auto-apply.
- **V3.5**: **Evolution** tab (experiments) — timeline of each perf change: hypothesis, workload, baseline→result, delta, badge **improved / neutral / regression** (regression = red, never promoted), theory/decision. Source: experiment records (`docs/benchmarks/`/JSONL) required by the perf-loop. Makes it possible to understand the optimization session and guarantee zero regressions.

## Gates
- `cd ui && bun test && bunx tsc --noEmit && bun run build` green.
- Do not commit `ui/node_modules/` or `ui/dist/`. No push/deploy.
