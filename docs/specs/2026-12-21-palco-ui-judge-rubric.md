# Judge Rubric — Palco UI (per milestone)

The judge does NOT just take a screenshot. It **tests** the UI against the spec.

## Two axes (evaluate separately)
1. **UX/Product (experience):** it is clean, guided, noise-free, with clear hierarchy, usable in 5s; "what to do now" is obvious. (if it looks bad, it fails here)
2. **Vision/spec (content):** does it have what we promised? educational (what it is/when to worry/what to do), real states, realtime, own data source, replay/artifacts etc., per milestone.

## Mandatory evidence (every slice)
1. Read the slice's spec (`docs/specs/2026-12-21-palco-ui-v3-spec.md`) and list the criteria.
2. Run `cd ui && bun test && bunx tsc --noEmit && bun run build`.
3. Start the UI (`bun run server/index.ts`) and **exercise** it (not just look): click tabs, filter logs, pause/resume, open a session, trigger start/stop (confirm state), resize to mobile.
4. Desktop (1280x800) + mobile (390x844) screenshots **after interaction** (e.g.: filter applied, drawer open, running/offline state).
5. Point to `file:line` for each problem.

## Tool (agent-friendly)
Prefer **Playwright** (`ui/e2e/`) for reproducible verification: it starts the UI, clicks, filters, opens the drawer, asserts text/state and takes screenshots. The judge uses Playwright when it exists; until then, it exercises manually + screenshots as evidence.

## Score (0–2 each). PASS >= 8/10 and NO 0 in A/B/C.
- **A. State/control (mandatory):** Start disabled if running; Stop/Restart consistent; loading/error visible; impossible actions blocked.
- **B. Hierarchy/clarity:** in 5s you can understand the engine state and the next step; no noise.
- **C. Educational:** each key metric has “what it is / when to worry / what to do” in plain language.
- **D. Realtime/data:** live SSE logs with state (connected/reconnecting/paused), filter and pause work; data shows age/freshness.
- **E. Layout/responsive:** desktop+mobile with no overflow/breakage; clickable targets.

## Criteria per milestone
### V3.0 Overview
- Only 4 KPIs (tok/s, TTFT/prefill, KV cache, memory/pressure) with educational text.
- Controls reflect the real `/health`; Start disabled when running.
- Realtime SSE LogTail (onopen/onerror, pause, autoscroll, text/level filter) visible in the Overview.
- No "AgentsView" tab.

### V3.1 Metrics
- Groups Performance/Cache & Memory/GPU & System/Errors.
- Each card: value + “what it is/when to worry/what to do” + ok/warn/bad state.
- Read-only active config (LLMH_*) with an optimized/default/adjust badge. No apply/restart.

### V3.2 Sessions
- The list comes from our backend (`/metrics/sessions`/`/api/sessions`), **does not depend on agentsview**.
- Drill-down: session metrics + transcript (shared ChatTranscript) + artifacts; clear empty states.

### V3.3 Benchmarks
- Unified runner (greenfield/coding/quality/real-batch) with presets.
- Button disabled when the GPU is busy/the queue is not drained (shows the reason). Fail-closed.
- Live progress + replay via ChatTranscript; integrated Visual comparator (input vs output).

### V3.4 Insights
- Deterministic rules first + explanation by the local model (`:8011`), bounded prompt, drained queue.
- “suggestion (may be wrong)” label; never auto-apply.

## Verdict
- PASS/FAIL + score per item + list of fixes ordered by impact + "what is missing vs the vision".
