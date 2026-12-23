---
id: SPEC-CHORO-RADIX-PREFIX-CACHE
title: "RadixAttention over PrefixCache + paged_kv"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — Radix Tree Prefix Cache (`choro`)

Inspired by `sgl-project/sglang` (`RadixCache` + `MlxAuxiliaryStatePool`).

## Problem
Today `server/src/prefix_cache.rs` uses a **linear 16-slot LRU** with `exact` / `extend_hit`: excellent for sequential turns of the **same** agent (`91.5–97.9%` hit), but **divergent** agents with the same system prompt / repo base do not share sub-prefixes in a tree. `gpu/src/paged_kv.rs` already has `PAGE_TOKENS=64`, `refcount`, `fork_prefix` and `cow_if_shared`.

## Scope (2 small slices)
1. **RX1 — Pure `RadixPrefixIndex` structure (`server/src/radix_cache.rs`):**
   - Compressed tree indexed by aligned blocks (`PAGE_TOKENS=64`).
   - Operations: `longest_match(tokens) -> Match`, `insert(tokens, handle)`, `evict_lru(budget_bytes)`.
   - Zero GPU dependency; unit test suite covering fork, merge, partial match, eviction and `refcount` invariants.
2. **RX2 — Integration with `paged_kv` + GDN/PLE checkpoints (`server/src/prefix_cache.rs` + `gpu/`):**
   - Wire the tree nodes to `fork_prefix` / `cow_if_shared` (zero-copy KV) + recurrent snapshots (GDN+PLE) aligned to the block boundary.
   - Keep `LLMH_PREFIX_CACHE=radix` opt-in behind an A/B before promoting it to default.

## Acceptance criteria
- Exact parity: identical greedy output vs `LLMH_PREFIX_CACHE=exact` and vs no cache.
- Multi-agent A/B (`BatchEngine` `B=4` and `B=8` with a shared system prompt and divergent suffixes): clear reduction of warm TTFT and **zero** swap cliff within `LLMH_PREFIX_CACHE_MAX_MB`.
