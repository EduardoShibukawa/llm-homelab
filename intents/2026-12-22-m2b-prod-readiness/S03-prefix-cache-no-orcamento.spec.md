---
kind: spec
id: LH-I001-S03
intent: LH-I001
milestone: M2b
title: "Prefix cache inside the KV budget, sharing pages instead of copying them"
state: aligned         # draft | aligned | approved | running | blocked | done | dropped
priority: 1
depends_on: [LH-I001-S02]
needs_mac: true
draft: S03-prefix-cache-no-orcamento.draft.md
approval:
  by: null
  at: null
  spec_hash: null
  evidence: null
  quote: null
pr: null
updated: 2026-12-22
---

# LH-I001-S03 — Prefix cache inside the KV budget, sharing pages instead of copying them

## Why

Warm turns are what keep a `pi` session fast: in S01 the session8k warm TTFT was 1.8 to
2.5 s with a 0.93 cache hit, against 13.7 to 25 s cold. With several sessions the prefix
cache decides whether a turn is warm or cold.

Today the prefix cache keeps each prefix as a host copy of its whole KV
(`PrefixSnapshot`, up to `LLMH_PREFIX_CACHE_MAX_MB`, 6,144 MB in the preset), separate from
the KV of the slot that uses it, and a restore copies it back into the slot
(`import_snapshot`, `gpu/src/batch_engine/pool.rs`). At 64K a prefix is about 1.3 GB of
batch KV (1.8 GB with the trunk's indexer keys), so 3 sessions at 64K hold about 4 to 5 GB
twice, and the 6 GB ceiling fits only three or four such prefixes before sessions evict
each other and go cold.

With S02's pages, a cached prefix can be the same pages the slot reads (copy-on-write
already exists in `SequencePageTable`), and the cache can live inside the one KV budget:
it grows into free memory and is the first thing reclaimed under pressure.

## Scope

In:
1. **Cached prefixes as shared pages** (behind `LLMH_PREFIX_PAGES=1`, needs
   `LLMH_KV_ONDEMAND=1`): a finished turn leaves its pages referenced by the cache; the
   next turn of the same session forks them instead of restoring a host copy.
2. **Cache inside the budget:** the cache holds pages only from the budget's free part;
   when a running slot needs pages, the least recently used cached prefixes go first,
   before any preempt.
3. **Spill before drop** (optional, Q2): an evicted prefix goes to the existing cold tier
   on SSD (`LLMH_PAGED_KV_COLD_DIR`) and comes back on the next turn of that session.
4. **Metrics:** cache pages, hits by kind (shared pages, host copy, SSD), evictions caused
   by running slots.

Out: changing the cache key or the radix matching; lossy KV compression.

## Done when

- [ ] Restoring a cached prefix through shared pages gives the same tokens as the host-copy
      restore (greedy, `pi-real3` turns, byte-identical output).
- [ ] Engine lib tests green on the Mac runner; 0 warnings.
- [ ] A/B 3x against S02's flags alone, same commit, on the runner:
      - `pi-real3`: warm TTFT median and p95 no worse (Q1 sets the margin), cache hit not
        lower, peak `phys_footprint` lower, swap does not grow;
      - `pi-real8` (stretch): reported, not gating;
      - session8k at cap 65536 and quality: no regression beyond noise.

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| Restore identity | `server` test with a fake engine plus a pack test on the Mac | cloud, mac | byte-identical output |
| Lib tests | `engine (Mac GPU)` | mac | all pass |
| A/B | `llmh bench (Mac GPU)`, `--env-a "LLMH_KV_ONDEMAND=1"`, `--env-b "LLMH_KV_ONDEMAND=1 LLMH_PREFIX_PAGES=1"`, 3 reps | mac | rules above |

## Decision (A/B)

Promote `LLMH_PREFIX_PAGES=1` when every row holds. If memory drops but warm TTFT gets
worse beyond the margin, keep it off and record why.

## Risks and rollback

- Shared pages tie the cache to slot lifetimes; a bug there corrupts a later turn's
  context. The identity gate covers it.
- Rollback: the flag; the host-copy cache stays.

## Questions for the owner

| # | Question | Blocking | Answer |
|---|---|---|---|
| Q1 | How much warm TTFT may a turn lose for lower memory: none, or up to 10%? | yes | None beyond run-to-run noise (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; the stricter option) |
| Q2 | May idle sessions' prefixes go to SSD (a few hundred MB to 2 GB each), or should they stay in RAM only? | no | — |
