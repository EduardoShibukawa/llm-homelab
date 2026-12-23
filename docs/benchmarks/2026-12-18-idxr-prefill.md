# IDXr — experimental prefill: bf16 in the MoE, GDN scan, chunk 2048 (2026-12-18)

Worker: Claude Opus 5.5 (Orca, task_93da37a99737). Base `7353043` (tag `judge-IDXv2`), HEAD `8086b8a` (spec only). M3 Max, AC power for every measurement (`pmset` recorded in each script), GPU under `lockf -k /tmp/llmh-pack.lock`, clock from `bench/tools/gpufreq.py`. Raw data in `/tmp/idxr/`. Port 8123.

## 1. Summary

| Lever | Flag (off by default) | Numerics | Measured gain |
|---|---|---|---|
| 1. bf16 activations in the MoE | `LLMH_IDXR_MOE_BF16=1` | **bit-exact** | 8K in-process 0.989 |
| 2. GDN scan in lane blocks | `LLMH_IDXR_GDN_SCAN=1` (`l16`; `l8`/`l4` for comparison) | **bit-exact** | scan stage 0.75; 8K in-process 0.984 |
| 3. Chunk 2048 | `LLMH_IDXR_CHUNK=1` (`LLMH_PREFILL_CHUNK` takes precedence) | changes (kernels chosen by M) | server 8K 0.973, 32K 0.978; 32K peak 16.0 → 7.1 GB |
| 1+2+3 | all three | like 3 | **server 8K 0.941 (7.04 s), 32K 0.943 (29.1 s), 1K 0.979** |

- TTFT 8K ≤ MTPLX target: **not reached**. In the same window, MTPLX 6.16 s against 7.04 s (0.875 of ours; the gap fell from 21% to 14%).
- 32K is still ahead of MTPLX (29.1 s; MTPLX measured 34.8 s in IDXq's cold window, not remeasured here).
- Combined gain ≥ ~5%: **yes** (5.9% at 8K, 5.8% at 32K, A/A 1.000).
- Parity: levers 1 and 2 bit-exact (whole-engine fingerprint and teacher-forced across the 40 layers). Chunk 2048: strict E1(b) at 1K and code, 8K guard better than the recorded one (token 12, margin 0.125 against 7/0.625) and 32K equal to the recorded one (token 11, margin 1.625); per-layer teacher-forced **closer** to the f64 oracle across the 40 layers (rel_l2 0.81–0.97×).

## 2. Lever 1: bf16 activations in the MoE

The IDXn MoE kernels already rounded `x` to bf16 on load (`bfloat(float)`), and `hidden` (SiLU(gate)·up) and the experts' output were already bf16 values stored in f32. Storing them in bf16 changes only memory traffic, not a bit:

- `x` converted once per layer (`k_prefill_idxr_f32_to_bf16`, RNE, the same conversion as on load) into a buffer unused during prefill (`x_pairs`);
- gate/up and down instantiated with `XT`/`OT` = `bfloat` (templates `idxn_gather_dual_v1` and `idxn_gather_v1`; the f32 instances stay the same);
- combine reading the bf16 output (`k_prefill_idxr_moe_combine_bf16`, same arithmetic).

Identity (`idxq_prefill_ab`, `LLMH_IDXR_MOE_BF16=0` × `1`): 1K `0145d869…/008944df…` and 8K `a221e34d…/e57ba0f9…` in both arms, the same as IDXq.

## 3. Lever 2: GDN scan in lane blocks (bit-exact)

The IDXn scan uses one simdgroup per column `(head, dv)` and two 32-lane `simd_sum` per row (10 shuffles). The new kernel (`k_prefill_idxr_gdn_scan_l{4,8,16}`) puts `32 / LPC` columns in a simdgroup, `LPC` lanes per column and `128 / LPC` state elements per lane. Each lane sums its groups of 4 in a local tree and only `log2(LPC)` shuffles cross lanes.

The tree reproduces the xor butterfly 1, 2, 4, 8, 16, which IDXq showed to be the M3 Max's `simd_sum`: group `j` of lane `l` is the old lane `l·NG + j`. Each sum has the same operands (addition is commutative), so the output is bit-exact. Checked on the whole engine: the three variants give the same fingerprints at 1K and 8K, and teacher-forced (§6) gives identical output across the 40 layers.

I did not implement the chunked/WY scan (blocked algorithm with MMA): the bit-exact restructuring already takes 25% off the scan with no parity risk, and the whole scan is ~6% of the 8K prefill. WY would yield at most ~3% more, with high numerical risk (per-block decay products, triangular inverse).

Per-stage profile (8K, `LLMH_IDXM_PROFILE_QSA=1`, sum over 30 layers × 8 chunks, `/tmp/idxr/l2prof/`):

| Variant | scan (ms) |
|---|---|
| base (IDXn) | 451.8 / 459.7 / 450.6 |
| l16 (TG 4) | 343.8 / 343.1 (TG 1: 349.0; TG 2: 346.1; TG 8: 336.2) |
| l4 | 442.9 / 442.0 |
| l8 | 705.5 / 704.3 (TG 1: 659.3; TG 8: 739.5) |

`l8` is slower; I did not investigate the cause (occupancy or registers). The flag's default is `l16`.

## 4. Same-process A/B (levers 1 and 2)

`idxq_prefill_ab` (ABBA, 5 rounds, 30 s pause before each prefill, PIPE on, `/tmp/idxr/inproc/`). Every variant bit-exact with the base.

| Comparison | prompt | wall A (s) | wall B (s) | B/A wall | B/A GPU | clock (median) |
|---|---|---|---|---|---|---|
| A/A | 8K | 7.389 | 7.390 | **1.000** | 0.999 | 1372 |
| L1 (MoE bf16) | 8K | 7.371 | 7.294 | **0.989** | 0.989 | 1371 |
| L2 (scan l16) | 8K | 7.384 | 7.268 | **0.984** | 0.984 | 1373 |
| L1+L2 | 1K | 1.145 | 1.118 | 0.976 | 0.971 | 1278 (whole series) |
| L1+L2 | 8K | 7.379 | 7.186 | **0.974** | 0.973 | |
| L1+L2 | 32K | 31.18 | 30.05 | **0.964** | 0.964 | |

The L1+L2 32K had two rounds with a low clock (36.2/36.3 s, in both arms in the same round); the ratio of the medians does not change with or without them.

## 5. Server, same window (the three levers, MTPLX)

Protocol (`/tmp/idxr/srv_campaign.sh`, `seq.sh`, `srv1.sh`, `srv_mtplx.sh`, `client.py`):
- a new release server per launch, port 8123, `LLMH_KV_CAP=32768`;
- sequence warm-up 1K → 1K → 8K → 32K, 30 s pause before each measured request;
- server `footprint` after each request (V16a protocol, same phase in every arm);
- 5 cycles with the arms base, A/A (copy of the base), L12 (levers 1+2), chunk (lever 3), all (1+2+3) and MTPLX (8K only, its server alone under the same `lockf`, `/tmp/mtplx-clean-v2` read-only);
- reversed order in the even cycles.
- Per-request CSV with clock and Gcycles: `/tmp/idxr/srv/per_request.csv`.
- Aggregation: `/tmp/idxr/srvagg.py` (per-cycle ratio) and `/tmp/idxr/srvvalid.py` (base pooled base+A/A).

**Invalid window:** in cycles 2 and 3 the GPU dropped to 553–986 MHz on base requests (8K 17.6 and 11.1 s), and in cycle 3 the all arm stayed at 1108–1150 MHz. Those requests are left out of the table below (criterion: active clock ≥ 1250 MHz at 1K/8K and ≥ 1200 MHz at 32K). The per-cycle ratios normalized by Gcycles, which use every request, give the same result ("cycles" column).

| Arm | 1K TTFT (ratio) | 8K TTFT (ratio; cycles) | 32K TTFT (ratio; cycles) | peak after 32K |
|---|---|---|---|---|
| base+A/A pooled (N=9/8/8) | 1.179 | 7.478 | 30.90 | 16.0 GB |
| A/A alone (N=5) | 1.000 | 1.001; 0.999 | 1.000; 1.000 | 16.0 GB |
| L12 (N=4/5/5) | 0.977 | 0.972; 0.973 | 0.977; 0.976 | 16.0 GB |
| chunk 2048 (N=5) | 1.003 | 0.973; 0.972 | 0.978; 0.964 | **7.1 GB** |
| **all** (N=4) | **0.979** (1.155 s) | **0.941** (7.04 s); 0.942 | **0.943** (29.1 s); 0.938 | **7.1 GB** |
| MTPLX (N=5) | | 0.824 (6.16 s); 0.819 | | |

Median clock of the valid requests: 1366–1380 MHz (1K/8K) and 1276–1294 MHz (32K).

TTFT per valid request (s):
- all 8K: 7.034 / 7.056 / 7.030 / 7.040;
- all 32K: 29.08 / 28.61 / 29.17 / 29.46;
- MTPLX 8K: 6.407 / 6.138 / 6.160 / 6.127 / 6.426.

**Decode** (64 tokens, median; depth 2, MTP):

| Arm | 1K | 8K | 32K |
|---|---|---|---|
| base+A/A | 96.7 | 94.2 | 96.5 |
| L12 | 103.3 | 97.0 | 100.4 |
| chunk | 93.8 | 94.4 | 98.8 |
| all | 94.0 | 105.1 | 96.1 |

- No regression. Levers 1 and 2 do not touch decode, and the post-prefill state is bit-exact.
- The 1K prompt (1025 tokens) is a single chunk in every arm, so the state is identical in the five arms: the 1K range (93.8–103.3) is request noise. The spread within a single arm goes from 83 to 115 tok/s.
- Verify did not change, so `ab_v14d.py` does not apply.

## 6. Parity

### 6.1 E1(b) against the M=1 prefill (`idxm_e1b_post_prefill`, chunk 2048)

`/tmp/idxr/e1b/chunk2048.{log,json}`; M=1 reference in cache (`/tmp/idxr/refcache`).

| Prompt | depth 0 / 2 | 1st divergence | M=1 margin | rule | result |
|---|---|---|---|---|---|
| decode_1k | 0 and 2 | token 0 | 0.0 | strict E1(b) (≤ 0.25) | PASS (same as 1024: the prompt is a single chunk) |
| code (5.4K) | 0 and 2 | none | — | strict E1(b) | **exact** |
| prefill_8k | 0 and 2 | token 12 | 0.125 (1 ULP) | guard: token ≥ 7, margin ≤ 0.625 | PASS, and would pass strict E1(b) |
| prefill_32k | 0 and 2 | token 11 | 1.625 | guard: token ≥ 11, margin ≤ 1.625 | PASS (same as recorded) |

`E1B_ACCEPTED_DIVERGENCE` was not changed. The gate battery repeats the full `idxm_prefill` with the three flags on (§7).

### 6.2 Per-layer teacher-forced against the f64 oracle

`idxr_layer_teacher_forced` (`tests/idxr_prefill.rs`, `/tmp/idxr/tf/tf_2048.{log,json}`):
- **Inputs:** the first 2048 tokens of `prefill_8k`, on the oracle's own trajectory (`model::oracle64`). The input of layer `l` is the f64 output of layer `l − 1`, in f32.
- **GPU:** runs the whole layer (PLE, hc, GDN or dense QSA, hc, MoE with its own routing, hc) in chunks of 1024 (2 × 1024, state carried over) and of 2048 (1 × 2048), each with flags 1+2 off and on (`prefill::idxr_layer_chunked`).
- **Result:**
  - across the 40 layers, chunk 2048 with a lower rel_l2 against f64 than chunk 1024: ratio 0.808–0.965, median 0.914;
  - flags 1+2 with bit-exact output across the 40 layers, in both chunks.

Sample (rel_l2 against f64, chunk 1024 → 2048):

| layer | type | 1024 | 2048 |
|---|---|---|---|
| 0 | GDN | 1.743e-2 | 1.628e-2 |
| 3 | QSA | 1.555e-2 | 1.440e-2 |
| 13 | GDN | 3.787e-2 | 3.445e-2 |
| 22 | GDN | 5.516e-2 | 4.893e-2 |
| 36 | GDN | 2.751e-2 | 2.223e-2 |
| 39 | QSA | 2.179e-2 | 1.920e-2 |

The mean error in bf16 ULP of the f64 value also falls in most layers, but rises in 8 (0, 12, 13, 17, 18, 30, 31, 33). In layer 0 it goes from 18.6 to 233.5 with a lower rel_l2. That mean is dominated by f64 elements near zero (tiny ULP); the robust median was not computed. The criterion of the existing gates (V12/E7) is rel_l2.

Probable cause: the qmm split-k (`mlx_emu::qk::choose_split_k`) and the dense kernel (`k_dense::dense_kernel`) are chosen by M. With 2048 rows the summation order changes in some projections.

### 6.3 Last-token logits against f64 (end to end)

`idxr_oracle_compute` + `idxr_oracle_compare`, same 2048 tokens, `/tmp/idxr/oracle/`. The oracle took 975 s on the CPU.

| Arm | rel_l2 against f64 | max_abs | top-1 |
|---|---|---|---|
| chunk 1024 (flags 1+2 off or on: same fingerprint) | 0.535 | 9.45 | = f64 |
| chunk 2048 (same) | 0.627 | 13.07 | = f64 |

End to end, after 2048 recurrence steps, both end up far from f64 (rel_l2 ≈ 0.5), and the order between them is reversed relative to teacher-forced. It is a single sample dominated by the chaotic amplification of the 1 ULP (the same phenomenon as in E1 and IDXh), so it is not usable as a yardstick. The decision criterion is the per-layer teacher-forced (§6.2), but I record the number.

## 7. Memory (V16a, `footprint`)

Peak after 32K (phase 1K → 1K → 8K → 32K, server):

| Arm | after 1K | after 8K | after 32K |
|---|---|---|---|
| chunk 1024 (base, A/A, L12) | 2.94–3.0 | 4.48–4.54 | 16.0 GB |
| chunk 2048 (chunk, all) | 3.0 | 4.85 | **7.1 GB** |

Diagnosis of the chunk 1024 peak (open item from IDXv), `/tmp/idxr/mem/`:
- **Growth per chunk** (`LLMH_V17_TRACE=1`, a line with `footprint`/`peak` per chunk): with chunk 1024 the footprint grows ~0.5 GiB per chunk from ~6K tokens on (2.6 → 15.4 GiB at 32K). With 2048 it grows ~0.1 GiB per 1K tokens (3.8 → 6.6 GiB).
- **Nature** (`idxr_mem_probe` with the process's own `footprint`): the memory is all `IOAccelerator (graphics)`, 15 GB dirty in the middle of the prefill. It is transient: once the prefill ends, the footprint returns to 2.55 GB with both chunks; only the peak remains.
- **What it is not:** the growth is the same with `LLMH_IDXN_KERNELS=none`, with `LLMH_IDXM_LEGACY_QSA=1` and with PIPE off. There is no per-chunk buffer allocation in the code (arenas with `reset`).
- **Hypothesis:** the ceiling (~15–17 GB) matches the experts' weights in the no-copy pack (~16 GB of 20 GB): pack pages touched by the GPU counted as `IOAccelerator` while the prefill is in flight.
- **Not explained:** why chunk 2048 accumulates less. I did not investigate further; with chunk 2048 the peak stays at 7.1 GB.

## 8. Default proposals

| Flag | Proposal | Reason |
|---|---|---|
| `LLMH_IDXR_MOE_BF16` | turn on | bit-exact, −1.1% at 8K |
| `LLMH_IDXR_GDN_SCAN` (l16) | turn on | bit-exact, −1.6% at 8K (−25% of the scan) |
| `LLMH_IDXR_CHUNK` | turn on, with the owner's decision | −2.7% at 8K, −2.2 to −3.6% at 32K and 32K peak from 16.0 to 7.1 GB; E1(b) and teacher-forced pass. Changes numbers: re-baseline of `V15.spec.tokens_per_step_thinking` (proposal in `ratchet_pending/IDXr.json`) and new hashes where the prompt goes past 1151 tokens |

No default was changed in this slice.

## 9. Gates

Battery `/tmp/idxr/gates.sh` (copy of IDXv2 + 7 runs with the three flags on), AC, `lockf`, `--release`, `--test-threads=1`, `/tmp/idxr/gates/status.txt`. Window of 912–1014 MHz (mean of the previous 180 s): usable only as a gate, not as a time measurement.

- **Flags off: 27/27 PASS** (identities, IDXp/IDXo, `workspace`, `idxb_sparse`, `idxc_plan`, `v12_prefill`, `idxm_prefill`, `idxn_prefill_ab`, `v9_e2e`, `v9_bench`, `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `kindex_timing`, `idxg_long_mtp`).
- **Flags on** (`LLMH_IDXR_MOE_BF16=1 LLMH_IDXR_GDN_SCAN=1 LLMH_IDXR_CHUNK=1`):
  - `idxk_spec_identity`, `idxj_verify_identity`: PASS, identical hashes (the prompts fit in one chunk);
  - `v12_prefill`: PASS, 40/40 (worst_tf_cpu 1.064e-3 ≤ 2e-3);
  - `idxm_prefill`: PASS (E1(b) from §6.1);
  - `v15_spec`: PASS;
  - `idxg_long_mtp`: PASS (divergence at position 16 with AR margin 0.25 = 2 ULP, inclusive; in the base, position 32 with margin 0);
  - legacy `idxk_spec_identity`: **expected FAIL, new hash** `78efbe36f8e3ef38`. Only the chunk changes the hash: with MOE_BF16+GDN_SCAN and chunk 1024 the hash stays `56e71f8c2d52a7a1`. Legacy `idxj_verify_identity` with the flags: `b95de5c0ea1713b7` (base `f04a2a63e7bba900`).

| Hash | Flags off | Flags 1+2 | Flags 1+2+3 |
|---|---|---|---|
| `idxk_spec_identity` | `f3fdf74321a79fb7` | same | `f3fdf74321a79fb7` |
| legacy `idxk_spec_identity` | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` | `78efbe36f8e3ef38` |
| `idxj_verify_identity` | `f33bb1fa13d4e76b` | same | `f33bb1fa13d4e76b` |
| legacy `idxj_verify_identity` | `f04a2a63e7bba900` | — | `b95de5c0ea1713b7` |
| `V15` tps_thinking (probe) | 2.1610 `9ab7d051…` | — | **2.2768** `0521cc96…` |

**Ratchet:** the artifacts rewritten by the battery (window < 1.2 GHz) were copied to `/tmp/idxr/gate_artifacts/` and restored from HEAD. `ratchet.py check` gives RATCHET OK; only the pre-existing informational regressions show up (`V14.rollback_ms`, `V12.batch_vs_decode_state_over_mlx_floor`, V9/V13b).

## 10. Commands

```sh
# identity + same-process A/B
/tmp/idxr/ab_inproc.sh <dir> <label> "LLMH_IDXR_MOE_BF16=0;LLMH_IDXR_GDN_SCAN=0" "LLMH_IDXR_MOE_BF16=1;LLMH_IDXR_GDN_SCAN=1" prefill_8k 5 30
# E1(b) against M=1 with chunk 2048
/tmp/idxr/e1b_chunk.sh chunk2048 LLMH_PREFILL_CHUNK=2048 LLMH_IDXM_PROMPTS=decode_1k,code,prefill_8k,prefill_32k
# per-layer teacher-forced against f64 (CPU + GPU, ~15 min)
LLMH_IDXR_OUT=/tmp/idxr/tf/tf_2048.json lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxr_prefill idxr_layer_teacher_forced -- --ignored --nocapture --test-threads=1
# f64 oracle of the logits (no GPU) and comparison
cargo test --release -p gpu --test idxr_prefill idxr_oracle_compute -- --ignored --nocapture
LLMH_PREFILL_CHUNK=2048 lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxr_prefill idxr_oracle_compare -- --ignored --nocapture --test-threads=1
# memory
LLMH_PREFILL_CHUNK=1024 LLMH_IDXR_FP_AT=30 LLMH_KV_CAP=32768 lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxr_prefill idxr_mem_probe -- --ignored --nocapture --test-threads=1
# server (port 8123) and aggregation
/tmp/idxr/srv_campaign.sh; python3 /tmp/idxr/srvagg.py; python3 /tmp/idxr/srvvalid.py
```
