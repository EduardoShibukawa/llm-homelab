---
id: SPEC-CHORO-INTERLEAVED-PREFILL
title: "Chunked-Prefill Interleaved no BatchEngine"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Chunked-Prefill Interleaved (`choro`)

Inspirado no overlap scheduler / chunked-prefill do `sgl-project/sglang`.

## Problema
No `BatchEngine` (`gpu/src/batch_engine/` + `server/src/batch_rt.rs`), admitir um novo agente roda um prefill frio bloqueante (`n=4` frio: `4 × ~0.7s`) que domina o wall-time e causa spikes de TPOT nos slots que já estão decodando.

## Escopo (2 fatias pequenas)
1. **IP1 — Orçamento de chunk na admissão (`server/src/batch_rt.rs`):**
   - Introduzir `PrefillBudget` configurável (`LLMH_BATCH_PREFILL_CHUNK`, default conservador ex.: `256` ou `512` tokens, opt-in `0` = comportamento atual).
   - Em vez de prefillar todo o prompt frio de uma vez antes de voltar para a wave de decode, avançar **1 chunk** do slot em admissão por `N` steps de decode (ou alternado).
2. **IP2 — Telemetria e A/B multi-agente (`bench_coding_agent.py --mode batch`):**
   - Logar `tpot_p95_ms` e `ttft_admit_ms` durante a admissão de um 4º agente enquanto 3 já estão em decode.
   - Comparar `interleaved` vs `blocking` no mesmo M3 Max (AC power, `lockf`).

## Critérios de aceite
- Redução mensurável do **TPOT p95** dos slots ativos durante a entrada de novo agente, sem degradar o throughput agregado (`agg tok/s`) acima de `3%`.
- `cargo check --release --workspace --tests` → **0 warnings, 0 errors**.
- `gpu --lib` + `server --lib` **100% PASS**.
