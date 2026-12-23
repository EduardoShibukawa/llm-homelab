# IDXq — prefill kernels II, cold window, chunk and MTPLX profile

Date: 2026-12-17, 10:30–14:30 (−03). Machine: M3 Max 48 GB, AC power for every measurement (`pmset` recorded before and after each server and test), `powermode 2`. Base: `a8b13f2` (code = `judge-IDXp`); base binary `/tmp/idxq/serve_base` (`git archive a8b13f2`). GPU clock from IOReport (`/tmp/idxl/gpufreq.py`, activity-weighted mean, samples with GPU > 30%). Raw data and scripts: `/tmp/idxq/`.

## 1. Summary

| Question | Answer |
|---|---|
| A faster bit-exact kernel for prefill sparse attention? | **No.** 16 bit-exact variants, all between 1.00× and 3.9× the original's time (§2). |
| Is there still bit-exact headroom in the prefill GEMMs? | Little, ~2–4% of the total. gate_up runs at 9.3 useful TFLOPS, plus 10% padding inherent to the 8×8 MMA; `in_proj` at 10.8 TFLOPS (§3). |
| Decode 1K ≥ 100 in a cold window? | **Yes:** base 100.2 / 108.3 / 100.8 tok/s, median 100.8, at 1380 MHz (§4). |
| TTFT 8K ≤ MTPLX in the cold window? | **No.** Base 7.63 s, PIPE 7.46 s, MTPLX 6.15 s, all at ~1370 MHz (§4). |
| `LLMH_IDXP_PREFILL_PIPE` when cold | Wins wall time: 8K 0.977, 32K 0.944; 1K neutral. Bit-exact. Proposed as default (§5). |
| Chunk 2048/4096 (`LLMH_PREFILL_CHUNK`) | **Not bit-exact** (logits differ from the 1st token). 2048 wins 3–6% at 8K and ~7% at 32K (same process and server); 4096 does not win. Greedy divergence exceeds 2 ULP in 3 of 4 cases. Recorded only (§6). |
| Where does MTPLX's ~20% at 8K come from? | MoE ~57% of the gap, GDN ~35%, hc ~8%; QSA attention is equal or better on our side (§7). |

## 2. Prefill sparse attention (`k_attn_sparse_gqa_shared`)

### 2.1 Micro-bench

Chunk of 1024 rows, 16 heads, 2 KV, `head_dim` 256, top-k 512 blocks of 4, ascending lists (16 recent blocks + random draw). The original measures **10.3 ms** at kv 8192 and **10.6 ms** at 32768, matching the real profile (10.23 ms per layer per chunk). Every variant was checked against the original: `bit_diffs=0` in all of them.

| Variant | Idea | 8K | 32K |
|---|---|---|---|
| `p1_bb` | structured copy of the original | 1.065 | 1.065 |
| `p2_bb` / `p4_bb` | 2 / 4 pairs per barrier (bf16) | 1.023 / 1.167 | 1.023 / 1.210 |
| `p1_ff` / `p2_ff` | K and V in f32 in threadgroup memory (without repeating the unpacking in 8 simdgroups) | 1.143 / 1.260 | 1.141 / 1.300 |
| `p2_fb` | only K in f32, 2 pairs | 1.096 | 1.082 |
| `h2_s1` / `h2_s2` | 2 heads per simdgroup (K/V unpacked once, 2 heads) | 1.114 / 1.110 | 1.114 / 1.125 |
| `h4_s1` / `h4_s2` | 4 heads per simdgroup | 1.397 / 1.812 | 1.422 / 1.848 |
| `h2_d` / `h4_d` / `h8_d` | H heads per simdgroup, K/V straight from device memory, no barriers | 1.191 / 1.386 / 3.895 | 1.360 / 1.564 / 3.901 |
| `pf` | next pair in registers + double buffer, one barrier per pair | 1.026 | 1.000 |
| `t1` / `t2` | transposed reduction of the 8 scores (9 shuffles instead of 40), 1 / 2 pairs | 1.166 / 1.134 | — |

### 2.2 Diagnosis (ablations, not bit-exact)

Measured on a copy of the original, only to find the bottleneck:

| Ablation | Time / original |
|---|---|
| without the cooperative load (K/V read from threadgroup memory without writing) | 0.537 |
| without barriers | 0.932 |
| without the V accumulation | 0.629 |
| without the scores | 0.591 |
| without scores and without V | 0.143 |

- With identical lists in every row (everything in cache) the time does not change (10.30 ms): it is not memory bandwidth.
- Scores and V add up to ~85% and are additive, so the kernel is bound by instruction issue/latency per simdgroup.
- The variants that cut instructions (f32, H heads, transposed) lose occupancy or add selects and end up slower.
- Prefetch (`pf`) changes nothing.

### 2.3 Finding: the order of `simd_sum`

`tests/idxq_sparse.rs::idxq_simd_sum_order_probe` (2,097,152 samples with exponents from −20 to +20):

| Tree | Differences against `simd_sum` |
|---|---|
| `x += shuffle_xor(x, d)`, d = 1, 2, 4, 8, 16 | **0** |
| `x += shuffle_xor(x, d)`, d = 16, 8, 4, 2, 1 | 1,243,840 (59%) |
| `shuffle_down` 16..1 + broadcast | 1,243,840 |

On the M3 Max, `simd_sum` is bit-exact with the xor butterfly 1→16. That is why the transposed reduction (`t1`/`t2`) gave `bit_diffs=0`. A rewritten reduction can use this fact without changing a bit.

## 3. Prefill GEMMs: the bit-exact ceiling

Micro-bench `idxn_moe_bench`, layer 0, 1024 rows:

| Projection | ms | TFLOPS |
|---|---|---|
| `moe.gate_up` (v1) | 4.456 | 7.7 on average; 9.3 useful in the MMA (see below) |
| `moe.down` (v1) | 2.250 | 7.6 |
| `in_proj_qkv` (N 8192, K 2048) | 3.18 | 10.8 |
| `in_proj_z` | 1.62 | 10.6 |
| `out_proj` | 1.74 | 9.9 |
| `shared gate` / `up` (N 512) | 0.28 each | 7.6 |
| `shared_expert_gate` (N 1) | 0.082 | — |

- Bit-exact parity fixes the sequence of 8×8×8 MMAs per element. Only the tile, the distribution and where the operands live are left.
- In gate_up, IDXn measured 3.7 ms of MMA in 4.45 ms. Padding to multiples of 8 rows per expert gives 1.098× (360,208 rows computed for 328,000 real ones across the 40 layers of the log), and it is inherent to the 8×8 MMA.
- Cost model `D·tiles + rows`:
  - 128/256 tiles for heavy experts: 0.971 of gate_up (~0.7% of the total);
  - shared expert with gate+up+SiLU fused: ~0.06 ms per layer and chunk (~0.3% of the total).
- Realistic bit-exact ceiling: ~2–4% of prefill, far from the gap to MTPLX.

## 4. Server in the cold window (base × PIPE × MTPLX)

**Protocol:**
- Port 8121, one server at a time, rotating order, 3 launches per side.
- `cold_client.py`: same request as `run_decode.py` (imported), 64 tokens, 1 warm-up of 1K, then **60 s of pause before each measured request** (1K, 8K, 32K) and 20 s between servers.
- Clock per request: during prefill, for TTFT; during decode, for tok/s.
- MTPLX: `/tmp/mtplx-clean-v2`, same command line as IDXo/IDXp.

| | 1K TTFT | 1K tok/s | 8K TTFT | 8K tok/s | 32K TTFT | 32K tok/s |
|---|---|---|---|---|---|---|
| base_1 | 1.198 @1379 | 100.2 @1380 | 7.658 @1374 | 93.7 | 32.33 @1308 | 85.1 |
| base_2 | 1.183 @1367 | 108.3 @1380 | 7.612 @1374 | 104.3 | 32.30 @1299 | 93.6 |
| base_3 | 1.177 @1366 | 100.8 @1380 | 7.631 @1373 | 93.6 | 31.86 @1319 | 97.8 |
| PIPE (`new_1`) | 1.203 @1367 | 101.7 | 7.459 @1373 | 101.1 | 30.51 @1315 | 92.4 |
| PIPE (`new_3`) | 1.185 @1367 | 104.4 | 7.454 @1373 | 101.0 | 30.50 @1315 | 100.7 |
| MTPLX_1 | 0.860 @1353 | 75.6 | 6.122 @1366 | 72.1 | 36.18 @1170 | 67.5 |
| MTPLX_2 | 1.169 @949 | 82.1 | 6.723 @1233 | 88.4 | 33.85 @1265 | 68.7 |
| MTPLX_3 | 0.874 @1354 | 75.8 | 6.151 @1372 | 87.5 | 34.77 @1225 | 79.4 |
| **base median** | 1.183 | **100.8** | 7.631 | 93.7 | 32.30 | 93.6 |
| **PIPE median** | 1.194 | 103.1 | **7.457** | 101.1 | **30.50** | 96.6 |
| **MTPLX median** | 0.874 | 75.8 | **6.151** | 87.5 | 34.77 | 68.7 |

- **`new_2` discarded:** in that launch the GPU got stuck at 338–955 MHz with 100% activity and 4–20 W, with no thermal warning in `pmset -g therm`. The same limit appeared two more times in the session (chunk §6). It is not an effect of the code: it is the same binary as `new_1`/`new_3`.
- **Decode 1K ≥ 100 holds in the cold window:** base median 100.8 at 1380 MHz, PIPE 103.1. In IDXp's throttled window (~1.21 GHz) it was 98.6.
- **TTFT 8K:** when cold, MTPLX is 19–24% ahead (6.15 against 7.63 / 7.46 s), a larger gap than the one estimated in IDXp (8.51 against 7.01 at 1.21 GHz).
- **TTFT 32K:** we are still ahead (30.5 / 32.3 against 34.8 s).

## 5. `LLMH_IDXP_PREFILL_PIPE` (proposed default)

| Window | Measure | serial | PIPE | ratio |
|---|---|---|---|---|
| cold, server (§4) | TTFT 8K median | 7.631 | 7.457 | **0.977** |
| cold, server (§4) | TTFT 32K median | 32.30 | 30.50 | **0.944** |
| cold, server (§4) | TTFT 1K median | 1.183 | 1.194 | 1.009 (noise; single chunk) |
| warming up, same process (`idxp_prefill_pipe_ab`, 8K, 4 ABBA rounds, 1373 → 1126 MHz) | median wall | 8.238 | 8.069 | 0.980 |
| throttled, IDXp (`/tmp/idxp/pipe_ab8k.log`, 6 rounds) | wall 8K | — | — | 0.999 |

- **Bit-exact:** the fingerprints are identical in every round (`a221e34db3cfaae9/e57ba0f9ecf670d9/af2f63d2aeb406d2` with `hidden_from` in the server window); IDXp's `idxp_prefill_pipe_ab` covers 1K/8K/32K × 3 `hidden_from`.
- **Proposal:** turn it on by default. It wins 2–6% of wall time when the GPU is not power-limited and stays neutral when it is. The default in the code was not changed (decision at merge).

## 6. Prefill chunk (`LLMH_PREFILL_CHUNK`)

### 6.1 Identity

Full fingerprint (`idxq_prefill_ab`: logits, final hidden, GDN/KV state, indexer cache) per process:

| Prompt | 1024 | 2048 | 4096 |
|---|---|---|---|
| decode_1k (1025 tokens, single chunk) | `0145d869…/008944df…` | same | same |
| prefill_8k | `a221e34d…/e57ba0f9…` | `7afa9e8a…/2c42c6f8…` | `7ebf10f0…/61eb7e8e…` |
| prefill_32k | `f820802b…/6f2a34d1…` | `d55d527b…/03c4d75d…` | `982543a1…/7455667f…` |

Not bit-exact at 8K/32K. Kernel selection depends on M (qmm split-k, MoE tiles, dense or sparse attention per chunk), and the logits already differ at the 1st token.

### 6.2 Greedy divergence (rule E1(b) as reference)

`idxq_chunk_greedy`: batched prefill + 64 greedy AR steps per process, compared with chunk 1024. The margin is top1 − top2 in bf16 ULP of top1.

| Prompt | chunk | 1st divergence | margin at 1024 | margin at the other |
|---|---|---|---|---|
| 8K | 2048 | step 7 | 7 ULP | 3 ULP |
| 8K | 4096 | step 11 | 4 ULP | 1 ULP |
| 32K | 2048 | step 23 | 1 ULP | 0 ULP |
| 32K | 4096 | step 11 | 9 ULP | 2 ULP |

In 3 of the 4 cases the divergence happens with a margin > 2 ULP at chunk 1024. By the E1(b) yardstick this would be a new divergence. **It is only recorded; the default stays 1024.**

### 6.3 Time (same process, 45–60 s pause before each prefill)

| chunk | 8K wall (clock) | 32K wall (clock) |
|---|---|---|
| 1024 | 7.536 / 7.528 (1372–1374); 7.739 / 7.770 (1342–1360) | 32.88 (1267); 33.37 (1255) / 32.29 (1322); 33.84 (1253) / 33.12 (1302) |
| 2048 | 7.401 (1324) / 7.314 (1360); 7.305 (1366) / 7.296 (1343) | 30.86 (1268) / 30.61 (1282); 30.75 (1285) / 30.48 (1304); 30.89 (1277) / 31.09 (1273) |
| 4096 | 7.515 (1365) / 7.504 (1366) | 32.25 (1245) / 32.40 (1266) |

- 2048: ~0.97 at 8K and ~0.93 at 32K.
- 4096: ~1.00 at 8K and ~0.98 at 32K.
- Discarded for clock < 1.2 GHz: 1024 32K B (711 MHz), 2048 1K/8K from the first pass (815–1088 MHz) and 1024 8K from the second (933/1120 MHz).

### 6.4 Server and peak memory

Server (port 8121, base, one 8K request and one 32K request per launch with a 60 s pause, order 1024, 2048, 4096, 2048, 1024; `/usr/bin/time -l` around `serve`):

| chunk | TTFT 8K (clock) | TTFT 32K (clock) | decode 8K / 32K | peak memory (`peak memory footprint`) |
|---|---|---|---|---|
| 1024 | 7.991 (1359) / 7.892 (1347) | 32.97 (1307) / 33.66 (1273) | 100.2 / 87.1; 93.1 / 89.0 | 18.47 GB in both |
| 2048 | 7.476 (1363) / 7.424 (1365) | 31.11 (1281) / 31.17 (1277) | 98.7 / 102.7; 97.9 / 96.8 | 7.48 GB in both |
| 4096 | 7.912 (1367) | 33.49 (1223) | 102.6 / 83.4 | 10.28 GB |

- 2048 against 1024 on the server: TTFT 8K 0.94, 32K 0.93.
- The lower peak memory with chunk 2048 than with 1024 is counterintuitive. It was reproduced in both launches of each side, but I did not investigate the cause; the `phys_footprint` accounting with the pack's no-copy buffers may weigh in. It needs checking before being used as an argument.
- In this block, 8K with chunk 1024 came in at 7.9 s, against 7.63 s in §4 with the same binary and a similar clock. The difference between sessions is larger than the variation within a session, so the ratios only hold within the same block.

## 7. Per-stage profile: ours × MTPLX (prefill 8K)

**Method:**
- MTPLX with the repository's own instrument (`MTPLX_QWEN4_PREFILL_PROFILE=1`, `mtplx/qwen4_prefill_profile.py`, read-only): an `mx.eval` barrier before and after each component, wall time.
- 8K request after a 60 s pause: TTFT 6.84 s with the barriers (6.15 without), 1364 MHz.
- Difference between the report after the 1K warm-up and the final one: 4 chunks (2048, 2048, 2048, 1944).
- Our side: `idxn_profile` with `LLMH_IDXM_PROFILE_QSA=1` (commit+wait per stage, GPU per stage), 1306 MHz. Without profiling, our 8K GPU time is 7.09 s at 1372 MHz.
- To compare without the cost of the MLX barriers, the MTPLX components were scaled by 6.0/6.54. Hypothesis: without barriers the work fits in ~6.0 s, the 6.15 s TTFT minus ~0.15 s outside the trunk; that MTPLX remainder was not measured. Our profile adds up to 7.08 s, equal to the GPU time without profiling.

| Component | Ours (GPU, s) | MTPLX profile (s) | MTPLX scaled | Difference (ours − MTPLX) |
|---|---|---|---|---|
| MoE (router, sort, gate_up, down, shared, combine) | 2.627 | 2.183 | 2.00 | **+0.63** |
| GDN (in_proj, conv, scan, norm_gate, out_proj) | 2.219 | 1.989 | 1.83 | **+0.39** |
| QSA (qkv, indexer, attention, gate+o_proj) | 1.254 | 1.394 | 1.28 | −0.03 |
| hc_read | 0.825 | 0.755 | 0.69 | +0.13 |
| hc_write | 0.097 | 0.155 | 0.14 | −0.05 |
| PLE | 0.060 | 0.065 | 0.06 | 0.00 |
| **total** | **7.08** | **6.54** | **6.00** | **+1.08** |

Inside our MoE: gate_up 1.454, down 0.723, shared 0.287, router 0.085, combine 0.065, sort 0.014. Inside GDN: in_proj 1.173, scan 0.431, out_proj 0.422, conv 0.139, norm_gate 0.054. In MTPLX, the shared expert alone measures 0.223 s (ours, 0.287) and the indexer 0.111 s.

**Reading:**
- **MoE: ~57% of the gap.** MTPLX runs the prefill MoE with bf16 activations and MLX's `gather_qmm` over rows sorted by expert (`sorted_experts`), in chunks of 2048 (twice the rows per expert, less padding and per-row dequantization). We keep activations in f32 and round to bf16 inside the kernel (parity with the reference), with chunk 1024. Chunk 2048 measures only ~3% at 8K in our engine, so the rest comes from the data path (bf16 against f32) and the kernel's shape. None of this is bit-exact with our engine.
- **GDN: ~35%.** MTPLX uses the sequential blocked scan (`mtplx/kernels/gdn_blocked_prefill.py`, a port from omlx: K/Q in blocks of 32 tokens in threadgroup memory, state in registers, reductions via `simd_shuffle_down`), plus bf16 inputs in the projections. Different reduction order: not bit-exact.
- **QSA:** tie or we win. At 32K we win by far (§4).
- **Outside the trunk GPU:** our TTFT 8K has ~0.5 s beyond the prefill GPU (7.63 s on the server against 7.09 s of GPU at the same clock), including MTP seeding (~85 ms) and the gaps between chunks. PIPE recovers ~0.17 s of that.

## 8. Proposals outside bit-exactness (not implemented)

| Proposal | Estimated gain at 8K | Parity risk |
|---|---|---|
| Chunk 2048 | 3–6% (8K), ~7% (32K) | Different logits; greedy diverges with a margin of up to 7 ULP at 2048 and 9 ULP at 4096 (§6.2): E1(b) would reject it as it stands. |
| bf16 activations in the prefill MoE (x and hidden in bf16 in memory instead of rounded f32) | part of the MoE's 0.63 s; less bandwidth in gate_up/down | Changes the order of input rounding; needs E1(b) and a re-evaluation of parity against MLX. |
| omlx-style blocked GDN scan | part of the scan's 0.43 s | Different reduction order (`shuffle_down` against our layout); E1(b). |
| Combination of the three | ~10–15% (rough estimate from the §7 table) | All of the above; needs the owner's authorization and a new parity battery. |

## 9. Commands

```sh
# simd_sum (finding) and same-process prefill A/B with pause
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxq_sparse -- --ignored --nocapture --test-threads=1
LLMH_IDXQ_A="PIPE=0" LLMH_IDXQ_B="PIPE=1" LLMH_IDXQ_PROMPTS=prefill_8k LLMH_IDXQ_ROUNDS=3 LLMH_IDXQ_COOL_S=45 \
  lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxq_prefill idxq_prefill_ab -- --ignored --nocapture --test-threads=1
# chunk: identity/time and greedy per process
LLMH_PREFILL_CHUNK=2048 LLMH_IDXQ_A="PIPE=0" LLMH_IDXQ_B="PIPE=0" ... idxq_prefill_ab ...
LLMH_PREFILL_CHUNK=2048 LLMH_IDXQ_PROMPTS=prefill_8k,prefill_32k LLMH_IDXQ_STEPS=64 LLMH_IDXQ_OUT=... idxq_prefill idxq_chunk_greedy
# server in the cold window (port 8121): /tmp/idxq/coldab.sh <dir> 60 1 "1k 8k 32k" "label|bin|env" ...; aggregation /tmp/idxq/coldagg.py
# MTPLX profile: /tmp/idxq/prof/mtplx_prof.sh; /tmp/idxq/prof/mtplx_diff.py; ours: /tmp/idxq/prof/ours_agg.py
```
