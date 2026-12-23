# IDXf — Decode with indexer + MTP (1K/8K/32K) and indexer fusion/top-k

**Date:** 2026-12-14
**Slice:** T-IDX part 5 (kernel fusion, MTP depth 2/3 and performance)
**Worker model:** opencode-go/deepseek-v4-pro

## Summary

- **Dispatches/token (decode, indexer on):** 946 after the V11b fusions +
  `index_prep_pool` (from 2,122 without fusion). It did not get to < 500 (stretch goal);
  see the "Fusion" section.
- **MTP depth 2 is the default** (`LLMH_MTP_DEPTH` not set) and gives a ~1.9×
  decode gain in dense context (1K: 87.4 vs 45.5 tok/s without MTP).
- **MTP at context > 2,048** was **broken**: the MTP head has a dense KV cache
  of 2,048 tokens and `prefill`/decode tried to seed the whole prefix,
  blowing up with `FastMtp history update exceeds KV cache capacity`. Fixed:
  speculation turns off gracefully above the head's ceiling and falls back to sparse
  AR (the same path as `depth 0`).
- **Indexer at 32K:** `k_index_topk_parallel` now covers the 8,192 blocks
  of 32K on the in-register path (`REG_CAP` 8→32), eliminating the re-read of
  `scores` from global memory on every pass of the radix select. Result
  bit-identical.

## Measurement protocol

Release server, realigned pack, SSE client, everything under `lockf -k /tmp/llmh-pack.lock`,
machine on AC power:

```bash
cd engine && cargo build --release -p server --bin serve
lockf -k /tmp/llmh-pack.lock env \
  LLMH_BACKEND=metal LLMH_MTP_DEPTH=<d> \
  LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768 \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  LLMH_BIND=127.0.0.1:<port> ./engine/target/release/serve
```

Client (Python, `urllib`): `POST /v1/chat/completions`, `temperature=0`,
`enable_thinking=false`, `stream=true`, `stream_options.include_usage=true`,
`max_tokens=64`. Versioned prompts: `bench/decode_bench/prompts/{decode_1k,prefill_8k,prefill_32k}.txt`.
`decode_tok_s = (completion_tokens - 1) / (t_last_token - t_first_token)`.

## Measured decode tok/s

| context | prompt_tokens | depth 0 | depth 2 (default) | depth 3 |
|---|---:|---:|---:|---:|
| 1K | 1,026 | 45.50 | **87.42** | 58.16 |
| 8K | 8,080 | — | **48.19** (AR fallback) | — |
| 32K | 32,253 | — | **40.77** (AR fallback) | — |

TTFT (depth 2): 1K = 8.11 s · 8K = 68.52 s · 32K = 348.57 s.

All responses: `finish_reason=length`, `error=null`, no NaN and coherent
text (at 8K/32K the response describes the prompt's repeated block and deduplicates it).

## MTP gain (1K context)

| depth | decode tok/s | gain vs depth 0 |
|---|---:|---:|
| 0 (AR) | 45.50 | 1.00× |
| 2 | 87.42 | 1.92× |
| 3 | 58.16 | 1.28× |

Depth 2 is the sweet spot; depth 3 is slower than 2 because each step verifies
`r = 4` tokens and the acceptance rate does not make up for the extra cost of `verify`.

## Per-kernel costs (`profile_decode_kernels` profile, pos0=8191, 8K)

Total ~12.4 ms/token of summed GPU time (the waves run in parallel). Top:

| kernel | count | total us | % |
|---|---:|---:|---:|
| k_qmv_fast_q8 | 160 | 2,252 | 18.1 |
| k_fused_hc_read_down | 81 | 1,707 | 13.8 |
| k_fused_lm_head_argmax | 1 | 1,568 | 12.6 |
| k_qmv_fast_q4 | 120 | 1,550 | 12.5 |
| k_fused_moe_gate_up_swiglu | 40 | 1,146 | 9.2 |
| k_fused_hc_read_up | 81 | 1,100 | 8.9 |
| k_gather_fast_q4 | 40 | 599 | 4.8 |
| k_fused_shared_gate_up_swiglu | 40 | 452 | 3.6 |
| k_gdn_recurrence | 30 | 427 | 3.4 |
| k_attn_sparse_2pass_1 | 10 | 302 | 2.4 |
| k_index_topk_parallel | 10 | 179 | 1.4 |
| k_index_score | 10 | 65 | 0.5 |
| k_index_prep_pool | 10 | 36 | 0.3 |

The indexer (score + topk + prep_pool + attn_sparse) is ~5–6% of the time at 8K. At
32K `k_index_score` scales ×4 (256 TG) and `k_index_topk_parallel` ×4 before
`REG_CAP`; the incremental cost of the indexer at 32K is what drags decode down from
~51 (8K) to ~41 (32K) tok/s on the AR path.

## Correction round — Antigravity (Orca)

### Fusions and parity

The IDXf deep fusions got to **486 dispatches/token**, but `idxc_plan`
failed with `rel_l2=6.081e-2` (ceiling `<2e-2`), even though top1 matched. By
keeping the `moe_down_combine_hc` tail on the original kernels, the error fell to
`2.065e-2`, still outside the gate. The production configuration disables
`idxf_deep`; the validated plan has **946 dispatches/token**, unfused bit-exact
(`bit_diffs=0`) and fused `rel_l2=2.865e-7`, top1 `220` equal to serial. So
486 is not an acceptable result; the current floor with proven parity is 946.

### Cost at 8,192 blocks

Test `bench_indexer_and_sparse_at_8192_blocks`, Metal/release/AC, three
external runs; each number below is the internal median of 10 repetitions:

| Case | Baseline | Optimized variant | Parity / cost |
|---|---:|---:|---|
| Score rows=1 | f32 28.6 µs | BF16 29.7 µs | bit-exact; equivalent cost |
| Score rows=3 | f32 22.1 µs | BF16 20.9 µs | bit-exact; 1.06× |
| Sparse decode rows=1 | 1-pass 326.6 µs | 2-pass opt 31.6 µs | rel_l2 `1.21e-6`; 10.3× |
| Sparse decode rows=3 | 1-pass 348.0 µs | 2-pass opt 54.7 µs | rel_l2 `1.11e-6`; 6.4× |
| Sparse prefill rows=64 | 1-pass 1,034.3 µs | GQA 887.9 µs | rel_l2 `4.92e-7`; 1.16× |

GQA decode did not speed up: rows=1/3 measured 366.5/408.0 µs against 326.6/348.0
µs for 1-pass. The cost regression test requires BF16 score `<=105%` of f32 and optimized
2-pass sparse `<25%` of 1-pass; both passed at both widths.

### Real decode — N=3

AC, Metal release server, indexer on, KV cap 32,768, depth 2, SSE,
temperature 0, thinking off, 64 generated tokens, one discard and three measurements.
8K/32K used a short nonce per request to avoid the prefix cache.

| Context | Prompt tokens | TTFT of the 3 measurements (s) | Decode of the 3 measurements (tok/s) | Medians TTFT / tok/s | MTP |
|---|---:|---|---|---:|---|
| 1K | 1,026 | 7.738 / 7.740 / 7.763 | 95.936 / 96.274 / 95.455 | 7.740 / 95.936 | active |
| 8K | 8,107 | 67.462 / 63.626 / 74.644 | 47.523 / 43.847 / 59.172 | 67.462 / 47.523 | AR fallback |
| 32K | 32,280 | 303.696 / 309.564 / 311.871 | 49.940 / 47.632 / 50.521 | 309.564 / 49.940 | AR fallback |

All samples completed 64 tokens with `finish_reason=length` and
`error=null`. Decode stayed below 100 tok/s at 1K and 8K. MTP is still
off at long context: there was no port to indexer/verify. Temporary raw
JSONs: `/tmp/idxf-correction-runs.json` (1K) and
`/tmp/idxf-decode-long.json` (8K/32K). I did not measure an external
MLX/MTPLX reference; these values document the engine's AR fallback, not an
external floor.

### Gates

- `idxb_sparse`: PASS, rel_l2 `3.633e-3` (ceiling `<=3.633e-3`), pooling `3.987e-6`.
- `idxc_plan`: PASS with 946 dispatches and the parity metrics above.
- V9 E2E: PASS, N=3, median decode 66.721 tok/s, prefill 67.121 tok/s,
  896 dispatches.
- `cargo test --release --workspace`: PASS, 79 suites, 280 passed, 0 failed,
  68 ignored.
- `ratchet.py check`: **FAIL** on `V9.metal.peak_rss_gb` and
  `V9.metal.startup_s`; `ratchet.json` was not edited.
