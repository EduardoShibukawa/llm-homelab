---
id: SPEC-PALCO-UI-V3
title: "Palco UI V3 — dashboard educativa, realtime, orientada a debug"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Palco UI V3 (redesign UX)

## Por quê
A UI atual expõe métricas cruas sem contexto. O usuário não sabe o que olhar, os
controles não refletem estado real e os logs não são realtime. A visão do `choro/palco`
(README) é ser **educativa e honesta**: mostrar o que acontece, por que importa e o que fazer.

## Princípios
- **Poucos números, bem explicados** (progressive disclosure: Overview → detalhe).
- **Realtime de verdade** (SSE `/api/logs/stream`; métricas por poll leve).
- **Estado explícito**: botões desabilitados conforme estado (`rodando`/`iniciando`/`parando`/`offline`).
- **Componente único de Conversa/Artefatos** reutilizado em Sessões e Benchmarks.
- **Fonte de dados ≠ aba**: agentsview alimenta sessões, mas não tem aba própria.
- **Seguro por padrão**: mexer em config = "aplicar & reiniciar" (confirmação); benchmark só com GPU livre (`serve_process_count==1`, fila drenada).

## IA (abas)

### 1. Overview (home)
- **Controles**: Start/Stop/Restart com estado real (`/health` + ação em voo). Start desabilitado se rodando.
- **4 KPIs** (com 1 linha educativa cada): `tok/s` decode, `TTFT/prefill`, `cache KV` (% + hit/disk), `memória/pressão` (RSS, swap, pressure, OOM=0).
- **Logs realtime** (SSE `/api/logs/stream`) + filtro (texto, nível, `spec_prof|ttft_prof|erro|aviso`).
- **Config ativa (read-only)**: flags `LLMH_*` + selo otimizado/padrão/ajustar. Edição = "Aplicar & reiniciar" (futuro, confirmação explícita).

### 2. Métricas (debug profundo)
Agrupadas, cada card = valor + sparkline + "o que significa / quando preocupar / o que ajustar":
- **Desempenho**: TTFT, TPOT, queue_wait, prefill vs decode, accept_rate/rollbacks (spec).
- **Cache & Memória**: cache_mb/%/cliff, hits (ram/disk), disk spill, RSS, swap, memory_pressure.
- **GPU & Sistema**: gpu_busy, cpu/load, ncpu, serve_process_count (deve ser 1), gpu_oom.
- **Erros**: requests_ok/err, últimos erros.

### 3. Sessões
- Lista (agentsview) com métricas gerais por sessão (prompt tokens, TTFT/TPOT, cache hit, status).
- Drill-down por sessão: métricas + logs filtrados da sessão + **Conversa** (transcript realtime formatado) + **Artefatos**.
- Depende de M2 (`x-llmh-session`, `/metrics/sessions`) para métricas/log por sessão reais; transcript já via agentsview.

### 4. Benchmarks (runner integrado)
- Presets: greenfield / coding-agent / quality, com parâmetros.
- Roda via backend (spawn controlado), **somente se GPU livre** (lockf + fila drenada); mostra progresso ao vivo.
- Reusa o componente **Conversa/Artefatos** (replay das iterações). Comparador Visual vira parte daqui (entrada: prompt+system+artefato inicial; saída: artefatos gerados).

## Componentes compartilhados
- `ChatTranscript` (mensagens+artefatos, realtime, colapsar blocos grandes) — usado em Sessões e Benchmarks.
- `KpiCard` (valor, rótulo, hint educativa, estado ok/warn/bad).
- `LogTail` (SSE, filtro, autoscroll).

## Fatias
- **V3.0**: shell de navegação novo + Overview (KPIs+controles com estado real confirmado via `/health`, Start desabilitado se rodando) + `LogTail` SSE realtime (onopen/onerror, pausa/autoscroll, filtro texto/nível). Consolidar polling numa store. Remover rótulo "AgentsView" (fonte de dados segue).
- **V3.1**: aba Métricas agrupada + textos educativos (o que é / quando preocupar / o que fazer) + Config ativa read-only (diff+confirmar+restart só em fatia explícita).
- **V3.2**: Sessões drill-down + `ChatTranscript` compartilhado + artefatos (depende M2 para métricas/log por sessão; agentsview como fonte transitória do transcript).
- **V3.3**: Benchmarks runner unificado + replay + visual integrado (fail-closed: lockf, GPU livre, fila drenada, 1 run, cancel/timeout).
- **V3.4**: aba **Insights** — análise determinística (regras advisor M3) + explicação pelo modelo local (`:8011`) com prompt bounded, só com fila drenada, rótulo "sugestão (pode errar)", nunca auto-aplicar.
- **V3.5**: aba **Evolução** (experimentos) — linha do tempo de cada mudança de perf: hipótese, workload, baseline→resultado, delta, badge **melhorou / neutro / regressão** (regressão = vermelho, nunca promovida), teoria/decisão. Fonte: registros de experimento (`docs/benchmarks/`/JSONL) exigidos pelo perf-loop. Permite entender a sessão de otimização e garantir zero regressões.

## Gates
- `cd ui && bun test && bunx tsc --noEmit && bun run build` verde.
- Não commitar `ui/node_modules/` nem `ui/dist/`. Sem push/deploy.
