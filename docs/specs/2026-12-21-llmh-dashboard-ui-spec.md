---
id: SPEC-LLMH-DASHBOARD-UI
title: "llm-homelab Dashboard UI — MVP, V1, V2"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — `llm-homelab` Local Inference Dashboard UI

## 1. Principles & Stack Decision *(reviewed by an independent Judge)*
- **Decoupled from the Rust engine:** runs in a separate lightweight process at **`127.0.0.1:8012`**, zero risk of regression or rebuild in `serve` (`:8011`, which already uses **Axum**).
- **Chosen stack:** **`Bun + Hono` (API/SSE/static) + `Vite + React 19` (lightweight SPA, no Next.js/SSR/shadcn) + CSS custom properties (tokens) + inline `<svg>` in the MVP**.
  - *Why `React 19` instead of `Preact`:* saving ~40 KB on `127.0.0.1` is worth `<1 ms`, but `preact/compat` causes subtle friction (`class`/`className`, `onInput`/`onChange`, `jsxImportSource`). `Vite + React 19` has the **highest hit rate for local and remote agents** and solid HMR.
  - *Why not `Svelte 5` / `Solid` / `Vue` / `HTMX`:* Svelte 5 mixes 4/5 syntax in LLMs; Solid has a smaller corpus; Vue splits Options/Composition; HTMX fights token-by-token streaming and (in Axum) couples UX to the 21 GB reload on the GPU.
  - *Why not `Next.js` / `Encore`:* Next.js is excessive weight for localhost; Encore solves cloud infra (Postgres/PubSub/queues).
  - *Deferred to V2 (no over-engineering in the MVP):* `uPlot` (only for thousands of points), `marked` + `highlight.js` (only when the Playground arrives), global router/store (3–4 tabs fit in `useState`).
- **Security & stability:** strict bind on `127.0.0.1`; closed allowlist for control (`start`/`stop`/`restart` via `scripts/serve.ts`, no free shell); bounded ring buffer + throttle on the SSE tail (handling absence/rotation of `/tmp/llmh_serve.log`).

## 2. Layout (`ui/`)
```text
ui/
  package.json       # scripts: dev, build, start, test
  vite.config.ts     # proxy /api -> http://127.0.0.1:8012
  server/
    index.ts         # Bun + Hono (REST + SSE + static dist/, bind 127.0.0.1:8012)
    metrics.ts       # Pure parser of ttft_prof:/spec_prof: logs (+ cache cliff alert)
    metrics.test.ts  # Unit tests (bun test)
  src/
    main.tsx         # React 19 entry
    styles.css       # CSS custom properties (dark mode tokens, no tailwind.config.js)
    App.tsx          # Tabs, local state (useState), SSE client
    Sparkline.tsx    # inline <svg> (~20 lines, sharp on Retina)
```

---

## 3. Phases (MVP → V1 → V2)

### MVP — Observability & Control (`:8012`, `mise run ui`)
- **Status Card:** `/health` of `:8011` (`online`/`offline`, `model`, `context_limit`, `indexer`, `indexer_block_topk`, PID).
- **Controls:** `Start`, `Stop`, `Restart` buttons (calls `scripts/serve.ts` with confirmation for `Stop`/`Restart`).
- **Real-time KPIs** (extracted from `/tmp/llmh_serve.log`):
  - Latest `decode_tok_s` + SVG sparkline (last 40 generations).
  - Latest `accept_rate` and `tok_per_step`.
  - Latency breakdown: `verify_ms/step`, `draft_ms/step`, `accept_host_ms`, `commit_ms`.
  - **`cache_mb / 6144 MB`** bar with a visual alert at `>= 80%` (re-prefill cliff).
- **Live logs (SSE):** streaming tail of `/tmp/llmh_serve.log` with filters (`all`, `spec_prof`, `ttft_prof`, `aviso`, `erro`).
- **MVP acceptance:** `bun test ui/metrics.test.ts` PASS; UI loads in `< 200ms` with no console errors; shows real metrics from `:8011` and handles an offline server gracefully.

### V1 — Sessions & Benchmarks
- **Sessions tab:** queries `agentsview` (`http://127.0.0.1:8080`, filter `llm_homelab`) with a graceful fallback if the daemon is offline; shows date, agent, model, grade (`A..F`), messages and tokens.
- **Benchmarks tab:** reads `/tmp/bench_coding_agent_*.json` and `/tmp/greenfield_suite_*.json`, showing a comparison table (cold/warm TTFT, decode tok/s, cache hit, VLM/text judge score, deterministic pass/fail).
- **V1 acceptance:** both tabs render real data when available and a clear empty state when absent.

### V2 — Playground & Native `/metrics`
- **Native JSON `/metrics` endpoint in `serve` (Rust):** exposes live counters without parsing a text log (p50/p95 latencies, queue, slots, `DeviceCaps`, RSS).
- **Playground tab:** quick chat against `:8011/v1/chat/completions` with an `effort` selector (`off`, `low`, `high`, `xhigh`), `temperature`, `max_tokens`, and a side-by-side display of **`reasoning_tokens` vs `content_tokens` vs `tok/s`**.
- **Visual comparator:** side-by-side preview of the `bench/greenfield/` screenshots (`reference.png` vs `candidate.png`).
