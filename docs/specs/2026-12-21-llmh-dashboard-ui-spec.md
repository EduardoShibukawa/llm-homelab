---
id: SPEC-LLMH-DASHBOARD-UI
title: "llm-homelab Dashboard UI — MVP, V1, V2"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — `llm-homelab` Local Inference Dashboard UI

## 1. Princípios & Decisão de Stack *(revisada por Judge independente)*
- **Desacoplado do engine Rust:** roda em processo leve separado em **`127.0.0.1:8012`**, zero risco de regressão ou rebuild no `serve` (`:8011`, que já usa **Axum**).
- **Stack escolhida:** **`Bun + Hono` (API/SSE/static) + `Vite + React 19` (SPA leve, sem Next.js/SSR/shadcn) + CSS custom properties (tokens) + `<svg>` inline no MVP**.
  - *Por que `React 19` em vez de `Preact`:* economizar ~40 KB em `127.0.0.1` vale `<1 ms`, mas `preact/compat` gera atritos sutis (`class`/`className`, `onInput`/`onChange`, `jsxImportSource`). `Vite + React 19` tem a **maior taxa de acerto para agentes locais e remotos** e HMR sólido.
  - *Por que não `Svelte 5` / `Solid` / `Vue` / `HTMX`:* Svelte 5 mistura sintaxe 4/5 em LLMs; Solid tem corpus menor; Vue divide Options/Composition; HTMX briga com streaming token-a-token e (em Axum) acopla UX ao reload de 21 GB no GPU.
  - *Por que não `Next.js` / `Encore`:* Next.js é peso excessivo para localhost; Encore resolve infra cloud (Postgres/PubSub/filas).
  - *Adiado para V2 (sem over-engineering no MVP):* `uPlot` (só para milhares de pontos), `marked` + `highlight.js` (só quando o Playground entrar), router/store global (3–4 abas cabem em `useState`).
- **Segurança & estabilidade:** bind estrito em `127.0.0.1`; allowlist fechada para controle (`start`/`stop`/`restart` via `scripts/serve.ts`, sem shell livre); ring buffer limitado + throttle no tail SSE (tratando ausência/rotação de `/tmp/llmh_serve.log`).

## 2. Layout (`ui/`)
```text
ui/
  package.json       # scripts: dev, build, start, test
  vite.config.ts     # proxy /api -> http://127.0.0.1:8012
  server/
    index.ts         # Bun + Hono (REST + SSE + static dist/, bind 127.0.0.1:8012)
    metrics.ts       # Parser puro de logs ttft_prof:/spec_prof: (+ alerta cache cliff)
    metrics.test.ts  # Testes unitários (bun test)
  src/
    main.tsx         # React 19 entry
    styles.css       # CSS custom properties (tokens dark mode, sem tailwind.config.js)
    App.tsx          # Abas, estado local (useState), client SSE
    Sparkline.tsx    # <svg> inline (~20 linhas, nítido em Retina)
```

---

## 3. Fases (MVP → V1 → V2)

### MVP — Observabilidade & Controle (`:8012`, `mise run ui`)
- **Status Card:** `/health` de `:8011` (`online`/`offline`, `model`, `context_limit`, `indexer`, `indexer_block_topk`, PID).
- **Controles:** botões `Start`, `Stop`, `Restart` (chama `scripts/serve.ts` com confirmação para `Stop`/`Restart`).
- **KPIs em tempo real** (extraídos de `/tmp/llmh_serve.log`):
  - Último `decode_tok_s` + sparkline SVG (últimas 40 gerações).
  - Último `accept_rate` e `tok_per_step`.
  - Breakdown de latência: `verify_ms/step`, `draft_ms/step`, `accept_host_ms`, `commit_ms`.
  - Barra de **`cache_mb / 6144 MB`** com alerta visual `>= 80%` (cliff de re-prefill).
- **Logs ao vivo (SSE):** tail streaming de `/tmp/llmh_serve.log` com filtros (`all`, `spec_prof`, `ttft_prof`, `aviso`, `erro`).
- **Aceite MVP:** `bun test ui/metrics.test.ts` PASS; UI carrega em `< 200ms` sem erros de console; mostra métricas reais de `:8011` e trata server offline gracefully.

### V1 — Sessões & Benchmarks
- **Aba Sessões:** consulta `agentsview` (`http://127.0.0.1:8080`, filtro `llm_homelab`) com fallback gracioso se o daemon estiver offline; mostra data, agente, modelo, grade (`A..F`), mensagens e tokens.
- **Aba Benchmarks:** lê `/tmp/bench_coding_agent_*.json` e `/tmp/greenfield_suite_*.json`, exibindo tabela comparativa (TTFT frio/quente, decode tok/s, cache hit, score VLM/text judge, pass/fail determinístico).
- **Aceite V1:** ambas as abas renderizam dados reais quando disponíveis e empty-state claro quando ausentes.

### V2 — Playground & `/metrics` Nativo
- **Endpoint `/metrics` JSON nativo no `serve` (Rust):** expõe contadores ao vivo sem parsear log de texto (latências p50/p95, fila, slots, `DeviceCaps`, RSS).
- **Aba Playground:** chat rápido contra `:8011/v1/chat/completions` com seletor de `effort` (`off`, `low`, `high`, `xhigh`), `temperature`, `max_tokens`, e exibição lado a lado de **`reasoning_tokens` vs `content_tokens` vs `tok/s`**.
- **Comparador visual:** preview lado a lado dos screenshots de `bench/greenfield/` (`reference.png` vs `candidate.png`).
