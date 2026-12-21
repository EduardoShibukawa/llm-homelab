---
id: SPEC-LLMH-DASHBOARD-UI
title: "llm-homelab Dashboard UI — MVP, V1, V2"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — `llm-homelab` Local Inference Dashboard UI

## 1. Princípios & Stack
- **Desacoplado do engine Rust:** roda em processo leve separado (`:8012`), zero risco de regressão ou rebuild no `serve` (`:8011`).
- **Stack leve e moderna:** **Bun** (`mise` já fixa `bun = "1.4.4"`) servindo API REST + SSE + SPA dark-mode (HTML/CSS/JS moderno com sparklines SVG nativas — zero frameworks pesados, zero `node_modules` inchado).
- **Boas práticas:** módulos pequenos por responsabilidade, parser puro com `bun test`, estado ao vivo via SSE (sem polling agressivo), erro/offline tratados gracefully.

## 2. Layout (`ui/`)
```text
ui/
  server.ts        # HTTP + SSE server (:8012), controle via scripts/serve.ts
  metrics.ts       # Parser puro de logs ttft_prof:/spec_prof: (+ alertas de cache cliff)
  metrics.test.ts  # Testes unitários (bun test)
  public/
    index.html     # SPA dark-mode responsiva
    styles.css     # Tokens de design, cards, badges, sparklines
    app.js         # SSE client, sparklines SVG, abas, filtros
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
