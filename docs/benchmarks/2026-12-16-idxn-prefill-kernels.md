# IDXn — prefill kernels (MoE, qmm, hc, dense attention, GDN scan) (2026-12-16)

Machine: M3 Max (05f31e0b530b), on AC (`pmset` before and after each block), GPU under `lockf -k /tmp/llmh-pack.lock`, with no other GPU process of mine. Clock from IOReport (`/tmp/idxl/gpufreq.py`, 250 ms), because `sudo`/powermetrics do not work in the agent's environment.

- **Base:** tag `judge-IDXm2` (3afda90), built from `git archive` in `/tmp/idxn/base`.
- **New:** the IDXn working tree. All new kernels sit behind `LLMH_IDXN_KERNELS` (default `all`; `none` goes back to the V12/IDXm kernels in the same binary).
- Raw data: `docs/tasks/TASK-003-artifacts/bench_IDXn.json` and `/tmp/idxn/`.

## 1. Identity

The new kernels are bit-for-bit identical to the ones they replace. `idxn_prefill_ab` compares, across the whole engine, logits, final hidden, GDN/KV state of all layers and the indexer cache (FNV-1a):

| Prompt | Tokens | Fingerprint (base = `none` = `all`) |
|---|---|---|
| decode_1k | 1025 | `0145d8699b265e07/008944dffec936d1` |
| prefill_8k | 8079 | `a221e34db3cfaae9/e57ba0f9ecf670d9` |
| prefill_32k | 32252 | identical between `none` and `all` (gate `idxn_ab_32k`) |

The 1K and 8K fingerprints are the same ones measured before any new kernel. `idxk_spec_identity` gives `f3fdf74321a79fb7` (default) and `56e71f8c2d52a7a1` (legacy). `idxj_verify_identity` gives `f33bb1fa13d4e76b` (default) and `f04a2a63e7bba900` (legacy). The post-prefill E1(b) is identical to the recorded one: 8K 7/0.625 and 32K 11/1.625; 1K and code pass strict.

## 2. Prefill in the same process (alternating A/B `none` × `all`, GPU per chunk)

| Prompt | GPU base | GPU new | new/base | wall base | wall new |
|---|---|---|---|---|---|
| 1K (1025) | 1.169 s | 0.866 s | **0.740** | 1.223 s | 0.920 s |
| 8K (8079) | 9.66 s | 7.49 s | **0.776** | 10.18 s | 7.80 s |
| 32K (32252) | 41.24 s | 30.87 s | **0.749** | 43.04 s | 33.17 s |

1K and 8K: N=3, ABBA order, medians. 32K: N=1, inside the gate. A 1024-row chunk at long context drops from ~1.2–1.3 s to ~0.95–1.0 s.

## 3. Time per stage (8K chunk, `LLMH_IDXM_PROFILE_QSA=1`, ms/chunk, proportions only)

The profile synchronizes at each stage, so it is only good for proportions. The "new" column predates the parallel conv1d.

| Stage | base | new | new/base |
|---|---|---|---|
| moe.gate_up | 337 | 183 | 0.54 |
| gdn.in_proj | 156 | 147 | 0.94 |
| moe.down | 128 | 91 | 0.71 |
| sparse_attn (k_index, outside the slice) | 79 | 76 | 0.97 |
| gdn.scan | 72 | 54 | 0.75 |
| hc.down | 66 | 47 | 0.72 |
| hc.up + hc.gate_mean | 70 | 36 | 0.51 |
| gdn.out_proj | 53 | 53 | 1.00 |
| qkv_proj (QSA) | 44 | 38 | 0.86 |
| moe.shared | 36 | 36 | 1.00 |
| dense_attn (≤ 2048 keys) | 33 | 14 | 0.41 |
| profile total | 1198 | 895 | 0.75 |

## 4. Per-kernel micro-bench (`idxn_moe_bench`, minimum of 11, same input, bit-for-bit identical)

| Kernel | old | new | new/old |
|---|---|---|---|
| MoE gate_up, real distribution of one layer (1025 rows) | 7.5–8.8 ms | 4.4–4.8 ms | 0.54–0.60 |
| MoE down | 3.0–3.3 ms | 2.2–2.4 ms | 0.71–0.75 |
| MoE gate_up, full tiles only (synthetic) | 5.2 ms | 3.5 ms (~9.9 TFLOPS) | 0.67 |
| qmm in_proj_qkv (1024×8192×2048) | 3.40 ms | 3.18 ms (10.8 TFLOPS) | 0.94 |
| whole hc_read | 1.84 ms | 1.28 ms | 0.69 |
| dense attention kv=1025 | 7.77 ms | 2.81 ms | 0.36 |
| dense attention kv=2048 | 22.8 ms | 8.0 ms | 0.35 |

MoE diagnosis: the per-expert counts in a real chunk are very uneven (median 9 rows, 51 empty experts, maximum 846). The old kernel used one threadgroup per expert and N-tile; the most loaded expert serialized the end of the dispatch. With 64-row tiles, the cost follows `D·tiles + m·rows` with D ≈ 14 equivalent rows. The fixed part (dequantization) is ~30% of the time on the real distribution.

## 5. Server (port 8117/8118)

Protocol: `run_decode.py` v1, 64 tokens, `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768`, adaptive MTP depth 2 spec, `LLMH_SPEC_LOG=1`.

### 5.1 Paired A/B (main number)

Both servers are up at the same time (new 8117, base 8118), with 1 warm-up request per side. Then come 4 rounds per context, alternating one request from each side in ABBA order, so both sides face the same thermal state.

| Context | TTFT base (median) | TTFT new (median) | **new/base (median of pairs)** | decode base | decode new |
|---|---|---|---|---|---|
| 1K | 1.904 s | 1.648 s | **0.882** | 86.5 tok/s | 86.6 tok/s |
| 8K | 12.37 s | 9.82 s | **0.796** | 91.4 | 86.9 |
| 32K | 53.90 s | 40.92 s | **0.800** | 75.4 | 78.7 |

- **Clock:** average with the GPU busy 1034 MHz (338–1380). The machine was throttled in this window: the base itself did 8K in 12.4 s, versus 10.3–11.2 s in the IDXm window.
- **Peak memory:** base 18.51 GB, new 18.52 GB. 0 errors.
- **Why 1K stays at 0.88 and not 0.74:** on the server, the 1K TTFT includes fixed parts that did not change (MTP seeding, tokenization, first step).

### 5.2 Sequential (base_a, new_a, new_b, base_b): confounded by throttling

Under continuous load, the clock drops from ~1290 to ~900 MHz after ~4 min. Whoever runs first has the advantage.

| Server | average MHz | 1K | 8K | 32K |
|---|---|---|---|---|
| base_a | 1290 | 1.43 s | 10.2 s | 42.5 s |
| new_a | 976 | 1.08 | 8.9 | 43.9 |
| new_b | 960 | 1.57 | 10.8 | 41.9 |
| base_b | 1038 | 1.72 | 11.5 | 54.6 |

Medians: new/base = 0.84 (1K), 0.85 (8K) and 0.94 (32K). I do not use this block as the main number.

### 5.3 New alone in a cooler window

First attempt of the A/B. The base did not start because the tokenizer manifest was missing from the archived tree.

| Server | average MHz | 1K | 8K | 32K |
|---|---|---|---|---|
| new_a | 1264 | 1.01–1.02 s | 7.74–7.82 s | 32.6–33.6 s |
| new_b | 1043 | 0.97 | 7.83–8.01 | 38.0–48.5 |

In the high-clock window, the new one reaches 8K ≈ 7.8 s and 32K ≈ 33 s, close to MTPLX (7.07 / 35.6 s). At 1K it stays at ~1.0 s, versus MTPLX's 0.88 s.

## 6. Decode (step-by-step paired A/B, `idxn_decode_paired`, IDXm2 method)

Two engines in the same process: A with `all` prefill, B with `none`. Paired steps, order reversed each round.

| Case | forced A/B | greedy A/B | verify A/B (drafted) | steps/drafted A, B | identical tokens and logits |
|---|---|---|---|---|---|
| 1K depth 2 | 0.997 | 0.992 | 1.002 (2) | 112/216, 112/216 | yes |
| 1K depth 1 | 0.996 | 0.978 | 0.999 (1) | 148/144, 148/144 | yes |
| 1K A/A (control) | 1.004 | 1.003 | 0.987 (2) | identical | yes |
| 8K depth 2 | 0.991 | 1.000 | 0.986 (2) | 96/189, 96/189 | yes |
| 8K depth 1 | 0.991 | 0.990 | 0.995 (1) | 111/108, 111/108 | yes |

All ratios fall within the range of the A/A control. Since the state after prefill is bit-for-bit identical and the decode/verify path did not change, decode is the same by construction.
