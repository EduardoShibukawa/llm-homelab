# Batch SDPA > 2048: split-K review + GQA-fused pass 1 (2026-12-22)

Task `task_0621eaae90ae`. Loop: `llmh-perf-loop`. Hardware: M3 Max, AC, `lockf -k /tmp/llmh-pack.lock`,
no `serve` running during measurements.

## Problem

After split-K (`k_batch_sdpa_split_1/2`) was added for batch caps > 2048, the 4x8192 wave
(prompt ~10149 tok, cap 16384, 4 slots) still showed decode at ~39 steps/s
(~10-20 tok/s/slot) vs the 2048 baseline (82 tok/s/slot).

## Review of the split-K implementation

| # | Finding | Severity | Fix |
|---|---|---|---|
| 1 | Split-K partials (`qsa_split_o/ml`) sized by `num_slots`, but the kernel indexes them per **row**. Packed/spec steps run up to `MAX_BATCH_DECODE_ROWS = 16` rows (e.g. 4 slots x 2 rows), so rows >= num_slots wrote **out of bounds** in the pool arena (silent GPU memory corruption). | bug | Partials sized for `MAX_BATCH_DECODE_ROWS` rows (`batch_slots::splitk_partial_elems`), plus an `ensure!` on buffer size in `sdpa_vector_splitk`. |
| 2 | The pool's manual `mem` tally did not count the partials, so `debug_assert_eq!(mem, memory_bytes)` would fail in debug builds for caps > 2048. | bug | Tally and estimator use the same helper. |
| 3 | `k_batch_sdpa_vector_tiled` + `sdpa_vector_tiled` were no longer dispatched (dead code); logs still said `kernel_variant=sdpa_vector_tiled`. | cleanup | Removed. Logs now report `sdpa_vector` / `sdpa_split_k_gqa` / `sdpa_split_k`. |
| 4 | Kernel math (barriers, early return before barriers is TG-uniform, `m` finite / `l >= 1` per non-empty chunk, combine reads only `c < n`, GQA head mapping, strides) matches the reference patch. | ok | Proven by tests below. |

## Instrument / analyze

Kernel micro-bench (`batch_sdpa_splitk_microbench`, us per call = one QSA layer; 8 rows = 4 slots x 2 packed rows):

| kernel | ctx 2k, 4 rows | ctx 2k, 8 rows | ctx 10k, 8 rows | ctx 30k, 8 rows |
|---|---|---|---|---|
| original fast path `k_batch_sdpa_vector` | 478 | 503 | n/a | n/a |
| split-K per head (`split_1`) | 172 | 293 | **2610** (64 GB/s) | 8345 (59 GB/s) |
| split-K GQA-fused (`split_1_gqa`) | **96** | **134** | **569** (292 GB/s) | **1565** (314 GB/s) |

With 10 QSA layers, per-head split-K at 10k x 8 rows costs ~26 ms per step in attention alone,
which matches the observed ~25 ms/step (39 steps/s). **Root cause:** each of the 8 query heads that
share a KV head (GQA 16/2) ran its own threadgroup and re-read the same K/V chunk, so the kernel
was L2/latency bound at ~60 GB/s instead of DRAM bound.

## Hypotheses (ours + refs)

- H1 (adopted): GQA-fused pass 1. One TG per (kv_head, row, chunk) serves all 8 query heads: each
  K row / V row is loaded once (8x less K/V traffic). This is the same idea as FlashDecoding++ /
  vLLM's and llama.cpp's GQA-aware decode kernels, and the single-stream engine's
  `k_attn_sparse_2pass_1_i8` GQA=8 staging (`91f6d21`). Condition: decode, GQA ratio 8, D=256.
  Test: kernel micro-bench + E2E step time.
- H2 (flag, not promoted): use split-K for caps <= 2048 too. The original fast path runs one TG per
  (head, row) with a serial P*V over every key (latency bound), so split-K is 3.7x faster at the kernel level.
  But it is not bit-identical to the fast path (<= 1 bf16 ulp in 2/16384 outputs), so it is a lossy tier.
- H3 (next, not done): fuse packed rows of the same slot (spec/MTP rows share the KV prefix) so
  K/V is read once per slot instead of once per row. At 8 rows = 4 slots x 2, this would roughly halve the remaining traffic.
- H4 (next, not done): for 32k+ contexts, the single-stream path uses the QSA sparse indexer (top-k
  blocks), while batch attends **densely**. Dense is the exact reference, but it costs O(ctx) bandwidth.
  A batch sparse path would bound it.

## Change

- `engine/crates/gpu/kernels/batch_slots.metal`: new `k_batch_sdpa_split_1_gqa`, which uses the same
  per-head accumulation order as `split_1`, so the outputs are **bit-identical**. It writes the same
  partial layout, so `split_2` is unchanged. Removed the dead `k_batch_sdpa_vector_tiled`.
- `engine/crates/gpu/src/batch_slots.rs`: `sdpa_vector_splitk(.., gqa_fused)`,
  `splitk_partial_elems`, `splitk_used_for_cap`, `splitk_gqa_enabled` (`LLMH_BATCH_SPLITK_GQA`,
  default on, `=0` selects per-head), `splitk_small_enabled` (`LLMH_BATCH_SPLITK_SMALL`, default off).
- `engine/crates/gpu/src/batch_engine/pool.rs`: partials sized for `MAX_BATCH_DECODE_ROWS`; tally fixed.
- `engine/crates/gpu/src/batch_engine/engine.rs`: split-K is selected when the pool allocated partials
  (cap > 2048, or `LLMH_BATCH_SPLITK_SMALL=1`); otherwise the original fast path runs unchanged.

## Verify

Parity (`batch_sdpa_splitk_matches_fast_path_and_oracle`, unit test, runs in `cargo test -p gpu --lib`):
- cap 2048: split-K vs fast path is exact on 16382/16384 outputs, max 1 bf16 ulp. Split-K vs f64 oracle: 0 outputs > 1 ulp.
- cap 16384, 6 rows on 2 slots (rows > num_slots, positions 0/255/256/10148/10149/16383): 0 outputs > 1 ulp vs the f64 oracle;
  the 1-key row equals V exactly.
- GQA-fused == per-head split-K **bit-for-bit** (`assert_eq!`) in both cases.

E2E with the real pack (`batch_engine_splitk_long_ctx_parity_and_step_time`, teacher-forced 8 steps vs
the single-stream engine, `LLMH_QSA_INDEXER=1` so >2048 references are sparse):

| prompt | top1 | KL (worst) |
|---|---|---|
| 4100 tok (split-K) | 8/8 | 7.7e-3 |
| 2600 tok (split-K) | 8/8 | 2.2e-2 |
| 1500 tok (split-K, cap 16384 pool) | 7/8 | 3.6e-2 |
| 1500 tok, original fast path (cap 2048 pool) | 7/8 | 1.9e-2 |
| 1500 tok, split-K at cap 2048 (`SPLITK_SMALL=1`, same rows) | 7/8 | 3.6e-2 |

GQA on and off produce identical KL and top1 (bit-identical). Greedy sequences at 4100/2600 are
identical to single-stream.

E2E step time, B=4, same harness, 3 runs each (absolute values drift about ±15% between runs; compare within a row):

| config | ctx 10k (cap 16384) | ctx 2k (cap 2048) |
|---|---|---|
| A per-head split-K (before) | 47.0 / 46.1 / 48.0 -> **47.0 ms** | 34.0 / 30.1 / 32.0 (fast path) |
| B GQA-fused (default) | 27.8 / 27.8 / 31.8 -> **29.1 ms (-38%)** | 30.8 / 30.7 / 33.1 (fast path) |
| C GQA + `SPLITK_SMALL=1` | 31.6 / 31.1 / 33.6 | 26.2 / 27.1 / 29.8 -> **27.7 ms (-12%)** |

Theory: linear scaling of the 8-row micro-bench to 4 rows predicts >= 10 layers x (2610 - 569) us x 4/8
~= 10 ms/step saved. The measured saving is 18 ms (47 -> 29). Per-head split-K at 4 rows is more
latency bound than linear scaling assumes (fewer TGs to hide the 8x redundant loads), so the 10 ms
prediction is a lower bound; a 4-row micro-bench point would confirm it. Long-context decode is now at or below the 2k fast-path step time: the GQA-fused kernel
reads K/V at ~300 GB/s, close to M3 Max DRAM bandwidth.

## Decision

- **Promote GQA-fused split-K as the default for caps > 2048** (`LLMH_BATCH_SPLITK_GQA=1` default,
  `=0` is the kill switch). Outputs are bit-identical to the per-head split-K, so there is zero quality risk.
  Kernel: -78% at 10k. E2E: -38% step time at 10k.
- **Keep `LLMH_BATCH_SPLITK_SMALL` off.** It gives -12% step time at 2k, but KL vs single-stream rises from
  1.9e-2 to 3.6e-2 (top1 is unchanged). Promotion needs the KL/top1 gate (`llmh-kernel-parity`) plus
  `bench_coding_agent --mode quality`, which is the owner's call.
- The 2048 fast path is untouched and bit-identical by default.

## Pending (needs serialized GPU, queue drained)

The 4x8192 wave was dominated by prefill (prefill_ms 46310 of 49537 wall), so wall/TTFT mostly
measures prefill throughput, not decode. A/B commands (AC power, no other `serve`):

```bash
# kernel + E2E evidence (already run, re-runnable)
lockf -k /tmp/llmh-pack.lock cargo test -p gpu --release --lib batch_sdpa_splitk -- --include-ignored --nocapture --test-threads=1
LLMH_QSA_INDEXER=1 SMOKE_PACK=$HOME/.cache/llm-homelab/qwen4-hf-q4pack lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test batch_engine_smoke batch_engine_splitk_long_ctx -- --ignored --nocapture --test-threads=1
# real session A/B: restart serve with LLMH_BATCH_SPLITK_GQA=0 (A) vs unset (B), same cap/slots as the c10 runs
python3 scripts/bench_coding_agent.py --label splitk-gqa-A --mode session --mixed --base-tokens 8192
python3 scripts/bench_coding_agent.py --label splitk-gqa-B --mode session --mixed --base-tokens 8192
python3 scripts/bench_coding_agent.py --label splitk-gqa-B --mode session --mixed --base-tokens 32768
python3 scripts/bench_coding_agent.py --label splitk-gqa-B --mode quality
```
