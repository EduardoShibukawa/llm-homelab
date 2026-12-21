---
id: SPEC-CHORO-RADIX-PREFIX-CACHE
title: "RadixAttention sobre PrefixCache + paged_kv"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Radix Tree Prefix Cache (`choro`)

Inspirado no `sgl-project/sglang` (`RadixCache` + `MlxAuxiliaryStatePool`).

## Problema
Hoje `server/src/prefix_cache.rs` usa um **LRU linear de 16 slots** com `exact` / `extend_hit`: excelente para turnos sequenciais do **mesmo** agente (`91.5–97.9%` hit), mas agentes **divergentes** com o mesmo system prompt / base de repo não compartilham sub-prefixos em árvore. O `gpu/src/paged_kv.rs` já possui `PAGE_TOKENS=64`, `refcount`, `fork_prefix` e `cow_if_shared`.

## Escopo (2 fatias pequenas)
1. **RX1 — Estrutura `RadixPrefixIndex` pura (`server/src/radix_cache.rs`):**
   - Árvore compactada indexada por blocos alinhados (`PAGE_TOKENS=64`).
   - Operações: `longest_match(tokens) -> Match`, `insert(tokens, handle)`, `evict_lru(budget_bytes)`.
   - Zero dependência de GPU; suite de testes unitários cobrindo fork, merge, partial match, eviction e invariants de `refcount`.
2. **RX2 — Integração com `paged_kv` + checkpoints GDN/PLE (`server/src/prefix_cache.rs` + `gpu/`):**
   - Ligar os nós da árvore a `fork_prefix` / `cow_if_shared` (KV zero-copy) + snapshots recorrentes (GDN+PLE) alinhados ao limite de bloco.
   - Manter `LLMH_PREFIX_CACHE=radix` opt-in atrás de A/B antes de promover para default.

## Critérios de aceite
- Paridade exata: saída greedy idêntica vs `LLMH_PREFIX_CACHE=exact` e vs sem cache.
- A/B multi-agente (`BatchEngine` `B=4` e `B=8` com system prompt compartilhado e sufixos divergentes): redução clara de TTFT quente e **zero** swap cliff dentro de `LLMH_PREFIX_CACHE_MAX_MB`.
