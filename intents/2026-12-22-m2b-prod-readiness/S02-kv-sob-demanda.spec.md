---
kind: spec
id: LH-I001-S02
intent: LH-I001
milestone: M2b
title: "One KV budget: on-demand paged KV and a preempt that requeues"
state: aligned         # draft | aligned | approved | running | blocked | done | dropped
priority: 1
depends_on: [LH-I001-S01]
needs_mac: true
draft: S02-kv-sob-demanda.draft.md
approval:
  by: null
  at: null
  spec_hash: null
  evidence: null
  quote: null
pr: null
updated: 2026-12-22
---

# LH-I001-S02 — One KV budget: on-demand paged KV and a preempt that requeues

## Why

The S01 baseline ([report](../../docs/benchmarks/2026-12-22-m2b-s01-baseline.md)) showed
that the 8x8k bench is slow because of prefill, not KV memory (the batch pool is 3.1 GB).
KV memory matters for the scenario the owner cares about, `pi-real`: 3 sessions (gate) to 8
(stretch) that grow to 64K tokens each. Today three KV stores are sized before any request
arrives:

| Store | Sized by | Size at today's defaults |
|---|---|---|
| Single-stream (trunk) KV and QSA indexer keys | `qsa_context_cap_for_model` (`gpu/src/plan/mod.rs`): `min(max_pos, LLMH_KV_BUDGET_MB / 27.5 KB)`, clamped to 262,144 | up to about 7.2 GB when `LLMH_KV_CAP` is unset |
| Batch pool contiguous KV | `num_slots x cap x 20 KB` (`gpu/src/batch_engine/pool.rs`) | 2.6 GB at 8 x 16K; 10.7 GB at 8 x 64K |
| Batch pool pages (`LLMH_PAGED_KV=1`) | up to `num_slots x cap` again, written next to the contiguous cache | same again, on top |

So 8 slots at cap 65,536 reserve the 8 x 64K case even when every session is at 9K, and
the trunk reserves 262K tokens it never uses while batch decode is on. The preempt that
exists today (`LLMH_PREEMPT_SWAP_MB`, `server/src/batch_rt.rs`) answers 429 to the last
active slot after swap has already grown.

Covers the INTENT criteria "structural C: paged KV on demand and preempt/retract tied to
the global KV budget" and, with S03, "memory under 3 x 64K sessions".

## Scope

In:
1. **Measure first (from the S01 metric gaps).** `/metrics` gets the process
   `phys_footprint` (`task_vm_info`, what macOS uses for memory pressure) and a per-store
   ledger: trunk KV and indexer, batch pool (contiguous and pages: reserved, used, free),
   prefix cache, prefill workspace, and the bytes of the transient snapshot copies
   (`export_snapshot`/`import_snapshot`). The bench records their peaks.
2. **A multi-session bench.** `bench_coding_agent.py --mode sessions --sessions N` runs N
   session clients at once, each with its own growing prefix (the S01 `pi-real` scenario);
   `bench_ab.py` gets the scenarios `pi-real3` (3 x 8K to 64K) and `pi-real8` (stretch).
3. **One KV budget.** `LLMH_KV_GLOBAL_BUDGET_MB` covers the trunk KV, the batch pages and
   (in S03) the prefix cache. Default: `hw.memsize` minus the measured weight footprint
   minus a reserve for macOS and other apps (Q1).
4. **Trunk KV sized to what it serves.** With batch decode on, the trunk only prefills
   prompts up to the batch cap; its KV cap follows `LLMH_BATCH_CAP` instead of 262,144
   (Q2). Behind `LLMH_TRUNK_KV_FOLLOWS_BATCH=1`.
5. **Batch KV on demand.** Behind `LLMH_KV_ONDEMAND=1` (implies `LLMH_PAGED_KV=1`): the
   pool stops allocating the contiguous `slots x cap` cache; a slot takes 64-token pages
   from the budget as it grows and returns them when it finishes or is preempted.
6. **Paged attention at full speed.** The paged read today is one dispatch per row with a
   simple kernel (one threadgroup of 32 per head, `paged_kv.rs` `sdpa_vector`). It gets the
   split-K GQA-fused kernel of `batch_slots.metal` with a page-table lookup (a 256-token
   chunk spans 4 pages), and one batched append dispatch per layer instead of one per row.
7. **Preempt that requeues.** When a step needs a page and the budget has none: pick a
   victim (most remaining work; never the only active slot), free its pages, and put its
   request back at the head of the queue with its prompt plus the tokens already streamed,
   so it resumes through the prefix cache. The client's stream stays open (Q3). 429 stays
   only for a full queue.
8. **Error message fix found in S01.** `context_cap_exceeded` says "prompt+max_tokens"
   even when the prompt alone exceeds the cap; it states the prompt size and the cap.

Out: the prefix cache inside the budget (S03); prefill throughput (S05); the final A/B and
the AGENTS.md gates (S04); 4-bit or 2-bit KV; the CUDA backend.

## Done when

- [ ] Items 1 and 2 on `main`; a `pi-real3` baseline of `main` on the runner (3 reps).
- [ ] Paged split-K kernel bit-identical to the contiguous split-K kernel on the same K/V
      (unit test in `cargo test -p gpu --lib`); the `batch_engine_splitk_long_ctx` pack
      test passes with `LLMH_KV_ONDEMAND=1` with top-1 and KL within today's limits.
- [ ] A test with a 2-page budget requeues and completes every request; no 429 while the
      queue has room.
- [ ] Engine lib tests green on the Mac runner; 0 warnings; no `#[allow]`.
- [ ] With the flags off, batch4x8k, batch8x2k, session8k (cap 65536) and quality do not
      move beyond run-to-run noise (3 reps; noise = the S01 spread of each metric).
- [ ] With the flags on, A/B 3x against the flags off, same commit, on the runner:
      - `pi-real3`: 0 stream errors, 0 400 under the cap, swap does not grow over the run,
        memory pressure stays normal, peak `phys_footprint` at least 5 GB lower (Q4);
      - long44kx2: 2/2 ok;
      - decode per slot and warm TTFT no worse than the flags-off median minus noise.

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| Kernel parity | `cargo test -p gpu --lib batch_sdpa_paged` | mac | bit-identical to the contiguous split-K kernel |
| Pack parity | `batch_engine_splitk_long_ctx` with `LLMH_KV_ONDEMAND=1` | mac | top-1 and KL within today's limits |
| Lib tests | `engine (Mac GPU)` | mac | all pass |
| Requeue | `server` unit test with a fake engine and a 2-page budget | cloud | every request completes |
| A/B | `llmh bench (Mac GPU)`, `--env-b "LLMH_KV_ONDEMAND=1 LLMH_TRUNK_KV_FOLLOWS_BATCH=1"`, 3 reps | mac | rules above |

## Decision (A/B)

Promote both flags to default only if every row of "Done when" holds. If memory improves
but decode per slot or warm TTFT drops beyond noise, keep the flags off and record why.

## Risks and rollback

- Paged attention reads scattered pages: if the kernel loses bandwidth against the
  contiguous one, 128-token pages are the fallback (one page table entry per half chunk).
- A requeued request pauses while its prefix is restored; the client sees a slower stream,
  not an error.
- The CUDA backend runs in parallel (owner, 2026-12-22: fronts in parallel; M2b decides
  conflicts). Its code is in `engine/crates/cuda`; this SPEC changes `engine/crates/gpu`
  (Metal kernels, batch pool) and `engine/crates/server`. The page allocator, the page
  tables and the budget are plain CPU code (`gpu/src/paged_kv.rs`); Q5 asks whether they
  move to a backend-neutral crate now.
- Rollback: the flags; the contiguous path stays until S04 decides.

## Questions for the owner

| # | Question | Blocking | Answer |
|---|---|---|---|
| Q1 | How much memory should stay free for macOS and your other apps while `serve` runs? Today the pool budget keeps 12 GiB and uses 80% of the rest. | yes | Keep today's rule: 12 GiB stay free and the budget uses 80% of the rest (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; no option was proposed, so the current default stands) |
| Q2 | With batch decode on, can the single-stream path drop its 262K context and follow the batch cap (65,536 for `pi-real`)? Longer single requests would get a 400. | yes | Yes (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; yes/no question) |
| Q3 | When a request is preempted, should it resume silently, or should the stream tell the client that it waited? | no | — |
| Q4 | Is "peak footprint at least 5 GB lower on `pi-real3`" the right bar, or do you prefer "fits 8 x 64K without swap growth"? | yes | Peak footprint at least 5 GB lower on `pi-real3` is the gate; 8 x 64K without swap growth is reported as the stretch (owner, 2026-12-22, "Ok para tudo" in the project chat, 16:29 UTC, to the list of questions; the first option, as written in "Done when") |
| Q5 | Should the budget and page allocator move to a backend-neutral crate now, so the CUDA backend shares them, or stay in the Metal crate until CUDA needs them? | no | — |
