# IDXg — MTP depth 2 at long context (8K/32K) with the indexer

**Date:** 2026-12-15 · **Slice:** T-IDX IDXg · **Worker:** Claude Opus 5.5 (Orca)

## What changed (technical summary)

1. **Sparse verify (V14 + indexer).** The verify plan (`r = 2..4`) now
   captures, in the QSA layers with an attached indexer, `index_qk_proj` (qmv_wide) →
   `k_index_prep_pool_multi` → `k_index_score_bf16` (rows = r) →
   `k_index_topk_parallel` → `k_attn_sparse_2pass_1_opt`/`_2`, writing raw
   keys and blocks into the **same** `IndexerCache` as decode. Positions via
   `ScheduledPlan::patch_position` (without changing `plan.rs`). The indexer cursor
   advances in the verify and rolls back on `commit`.
2. **Bug fixed in `k_index_score_bf16` (multi-row).** The kernel did an
   early return of the simdgroups without blocks **before** the `threadgroup_barrier`
   that loads `q_sh`; in the last threadgroup part of `q_sh` (row 1 with
   rows = 3) was left unloaded → garbage scores in the last ≤ 63 blocks → wrong
   top-k. Regression covered by `idxg_long_mtp::indexer_multirow_kernels_match_single_row`
   (rows = 3 bit-exact against rows = 1 in score, top-k ids and attention).
3. **MTP head with a sliding window.** The head's KV cache (2,048) becomes a
   window: when space runs out, it discards the oldest tokens until
   `cap − 512` remain (memmove on the host, `KvCacheGpu::shift_front`) and RoPE uses
   the absolute position (`pos_offset + idx`). The prefill seeds only the tail of up to
   1,536 rows and the trunk keeps only those hiddens
   (`prefill_batched_with_hidden_from`), instead of `P × 32 KiB` on the host.
   `LLMH_MTP_KV_CAP` allows a larger window (alternative measured below).

## Greedy parity (criterion E1(b) of Amendment E9)

`lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxg_long_mtp long_context -- --ignored --nocapture --test-threads=1`
(128 tokens, depth 2 against depth 0, same process, indexer on).

| prompt | tokens | 1st divergence | AR margin | 2 bf16 ULP | E1(b) |
|---|---:|---:|---:|---:|---|
| decode_1k | 1,025 | 48 | 0.5 | 0.25 | **fails** (pre-existing, see below) |
| prefill_8k | 8,079 | 114 | 0 (tie) | 0.25 | passes |
| code8k (Rust source) | 7,188 | 12 | 0.125 | 0.25 | passes |
| prefill_32k | 32,252 | 87 | 0.25 | 0.25 | passes |
| code32k (Rust source) | 26,704 | 48 | 0 (tie) | 0.25 | passes |

Determinism: 1K run 2× on the isolated tree → same tokens and same divergence.

**1K (4 ULP) predates the V14 verify, not IDXg:**
- checkpoint `pre-IDXg`, same prompt: indexer on diverges at token 7
  (margin 0.25, near-tie); indexer off diverges at 47 (margin 0.125).
  With the IDXg code and the indexer off the result is identical to the checkpoint
  (47, 0.125) — the path without the indexer did not change.
- Test `verify_commit_chain_matches_ar` (verify r=3 + commit chained
  over the AR's own tokens, with and without rollback): the verify's logits
  differ from M=1 decode from index 4 on **without the indexer** (original dense
  verify, `max |Δlogit| = 3,69`, mean of the per-row maximum 1.05) and from
  5 on with the new sparse verify (`max |Δ| = 1,75`, mean 0.79). An inversion
  with margin 0.5 is within the noise the V14 verify already had; in the first three
  rows from the prefill the sparse verify is bit-exact with AR
  (`rel_l2 = 0`). The cause is the numerics of the rest of the V14 verify (same
  family as the MoE top-8 qmv_wide × qmv_fast tie recorded in E9).

## Acceptance and in-process decode (128 tokens)

| prompt | depth 2 tok/s | acceptance | tokens/step | depth 0 tok/s |
|---|---:|---:|---:|---:|
| decode_1k | 102.98 | 0.667 | 2.31 | 67.63 |
| prefill_8k | **101.42** | 0.770 | 2.54 | 66.57 |
| prefill_32k | 90.04 | 0.712 | 2.40 | 63.68 |
| code8k | 59.55 | 0.512 | 2.02 | 55.01 |
| code32k | 66.21 | 0.529 | 2.05 | 57.29 |

### Design alternatives measured (prefill_8k)

| design | acceptance | tok/s |
|---|---:|---:|
| sparse verify + MTP window 2,048 (**chosen**) | 0.770 | 101.42 |
| sparse verify + MTP window 8,192 (`LLMH_MTP_KV_CAP=8192`, the head sees ~all of the dense context) | 0.496 | 58.72 |
| old **dense** verify + window 2,048 (`LLMH_VERIFY_DENSE=1`, before the kernel fix) | 0.466 | 50.25 |
| sparse verify with the score bug (before the fix) | 0.823 | 99.85 |

The local 2,048 window gives higher acceptance than the dense head over the whole
context. I did not implement the indexer inside the MTP head: the window already matches
the 1K acceptance at 8K/32K, and the long dense head was worse.

## Server (common protocol, port 8111, N=3, 64 tokens)

Binaries from the isolated trees (`git archive pre-IDXg` and `pre-IDXg` + only the
IDXg files), so as not to mix in IDXh's WIP. Measured with other slices
compiling on the machine (lockf covers only the GPU): **high noise** (±20%).

| ctx | before (pre-IDXg, MTP only ≤ 2K) | after (IDXg) | after, round 2 |
|---|---|---|---|
| 1K | 67.54 / 71.71 / 69.33 → **69.33** | 69.17 / 68.54 / 72.57 → **69.17** | 55.46 / 62.52 / 67.14 → 62.52 |
| 8K | 57.62 / 61.26 / 53.82 → **57.62** (AR) | 54.59 / 81.04 / 55.70 → **55.70** (MTP) | 59.02 / 67.48 / 52.47 → 59.02 |
| 32K | 50.54 / 49.82 / 47.04 → **49.82** (AR) | 49.73 / 58.56 / 65.24 → **58.56** (MTP) | — |

Active MTP confirmed on the server via `LLMH_SPEC_LOG=1` (`spec:` lines with
`fallback_ar ≤ 1`, acceptance 0.39–0.65 at 8K/32K). TTFT 8K ~77 s, 32K ~307 s.

**Why the server does not repeat the in-process result:** (a) the server's response
(no system prompt, nonce) has lower acceptance (~0.5 against 0.77); (b) on the
server the verify spends ~28–34 ms of wall time for 18–19 ms of GPU, ~10–12 ms of
host per step, against ~1.5 ms in-process. Main suspicion: the gather of the
PLE sidecar (`ngram-table` mmap) with cold pages on the critical path of each
verify, plus scheduling of the engine thread. Raising the engine thread's QoS
(`USER_INTERACTIVE`) brought it down to 3–12 ms (1K 72.52 median), without eliminating it.

## Memory (server, after 32K)

| | phys_footprint (end) | phys_footprint_peak |
|---|---:|---:|
| before | 2,790 MB | 19 GB |
| after | 2,711 MB | 18 GB |

The ~18–19 GB peak comes from the 32K prefill and already existed; IDXg does not make it worse
(it keeps only 1,536 hiddens instead of 32K × 32 KiB ≈ 1 GiB). The ~1.84 GiB cited
in the handoff were the MoE footprint, not the process peak.
