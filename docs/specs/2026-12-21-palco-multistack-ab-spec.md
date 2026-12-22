# Spec/Intent — Palco Multi-stack A/B (TS referência + LiveView + Slint)

## Objetivo
Validar o motor (`:8011` qwen4 local) com tarefas reais e, em paralelo, prototipar 2 stacks alternativas para o Palco. A UI atual (TS) é a **referência**.

## Trilhas
- **A (referência, agora):** `ui/` atual (Bun+Hono+Vite+React TS) + **Playwright e2e** (gate agent-first). Melhorar UX/visão conforme rubrica 2 eixos.
- **B (protótipo):** `ui-liveview/` — Elixir + Phoenix LiveView. Fit realtime; `LiveViewTest` (sem browser) para verificação agêntica.
- **C (protótipo):** `ui-slint/` — Rust + Slint. Nativo/MCP + headless test backend; reuso do core Rust.

Mesmo escopo para A/B/C (PoC): Overview (4 KPIs + "o que fazer agora" + estado engine + log tail + start/stop) lendo `:8011`.

## Quando
- Agora: fortalecer A (Playwright + correções UX) e **especificar** B/C.
- Após motor em nível decente: implementar PoCs B/C e fazer judge das 3 (UX, perf, DX, verificação agêntica, estabilidade). Métricas por sessão/sofrimento/latência.

## Critérios (judge das 3)
UX/clareza, educativo, realtime, verificação agêntica (determinismo), perf (startup/RSS), DX/manutenção, reuso com engine.

## Convenções (AI-first)
Core de estado/regras separado da view; contratos `/health,/metrics,/metrics/sessions,/config`; Playwright/LiveViewTest/Slint tests como gate; sem regressão; registrar decisões em docs.
