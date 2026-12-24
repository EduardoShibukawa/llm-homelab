# Spec/Intent — Palco Multi-stack A/B (TS reference + LiveView + Slint)

## Goal
Validate the engine (`:8011` local qwen4) with real tasks and, in parallel, prototype 2 alternative stacks for the Palco. The current UI (TS) is the **reference**.

## Tracks
- **A (reference, now):** current `ui/` (Bun+Hono+Vite+React TS) + **Playwright e2e** (agent-first gate). Improve UX/vision according to the 2-axis rubric.
- **B (prototype):** `ui-liveview/` — Elixir + Phoenix LiveView. Realtime fit; `LiveViewTest` (no browser) for agentic verification.
- **C (prototype):** `ui-slint/` — Rust + Slint. Native/MCP + headless test backend; reuse of the Rust core.

Same scope for A/B/C (PoC): Overview (4 KPIs + "what to do now" + engine state + log tail + start/stop) reading `:8011`.

## When
- Now: strengthen A (Playwright + UX fixes) and **specify** B/C.
- Once the engine is at a decent level: implement the B/C PoCs and judge all 3 (UX, perf, DX, agentic verification, stability). Metrics per session/suffering/latency.

## Criteria (judge of the 3)
UX/clarity, educational, realtime, agentic verification (determinism), perf (startup/RSS), DX/maintenance, reuse with the engine.

## Conventions (AI-first)
State/rules core separate from the view; contracts `/health,/metrics,/metrics/sessions,/config`; Playwright/LiveViewTest/Slint tests as the gate; no regression; record decisions in docs.
