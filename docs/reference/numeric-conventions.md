# Numeric conventions

Reference for the tolerances, precisions and determinism rules used
by the engine's parity gates. Everything here was checked against the
code at commit `b023566b27893bbb1105e3bea7683f3d8b6eba0a` and revalidated
against `5140c27b10afbad57b60d1bd74839e066be2c578` (HEAD at the end of the slice); every
claim about code carries `file:line`.

Normative authority: `docs/ADRs/006-engine-layered-runtime.md`,
`docs/tasks/_worker_specs/TIDX-COMMON.md` and the amendments `E1`…`E9` in
`docs/reviews/`. This document **describes** what the code does; it is not a
new specification. Divergences between a published value and the value the
code actually requires are recorded in [Known divergences](#7-known-divergences-unresolved) and
**are not resolved here**.

---

## 1. Metrics

The metrics live in `engine/crates/harness_io/src/metrics.rs` and are consumed
by the GPU parity harness (`engine/crates/gpu/src/harness.rs`).

| Metric | Definition | Source |
|---|---|---|
| `rel_l2` | `‖ref − cand‖₂ / ‖ref‖₂`, accumulated in `f64` | `engine/crates/harness_io/src/metrics.rs:12` |
| `max_abs` | largest element-wise absolute error | `engine/crates/harness_io/src/metrics.rs:34` |
| `cosine` | cosine similarity in `f64` (0 if either norm is 0) | `engine/crates/harness_io/src/metrics.rs:44` |
| `kl_from_logits` | `KL(ref ‖ cand)` over **unnormalized** logits, via `log_softmax` | `engine/crates/harness_io/src/metrics.rs:82` |
| `bf16_ulp` | distance between adjacent BF16 values **in the value's binade** (truncates, does not round) | `engine/crates/harness_io/src/metrics.rs:114` |
| `mismatch_frac` | fraction of elements whose values rounded to BF16 differ | `engine/crates/gpu/src/harness.rs:23` |
| `max_ulp_bf16` | largest BF16 ULP distance between the rounded values, with `−0.0` normalized to `0.0` | `engine/crates/gpu/src/harness.rs:24` |

`rel_l2` returns `+∞` when the reference is the null vector and the candidate is not
(`engine/crates/harness_io/src/metrics.rs:22`); `0.0` when both are null.

`bf16_ulp` is *binade-aware*: for `|x| < 1` it returns `2^(exp−127−7)`, and
for BF16 subnormals it returns `2^-133`
(`engine/crates/harness_io/src/metrics.rs:124`–`132`). This matters because
`2 × bf16_ulp(top1)` is the yardstick for E1(b) and E9: replacing it with an
"average" ULP would change the gate's result.

The harness `topk` breaks ties by **ascending index** and orders NaN
by the IEEE total order (`engine/crates/harness_io/src/metrics.rs:100`–`108`).

### 1.1 How to read `rel_l2` with the host's `f64`

`rel_l2` accumulates in `f64` over `f32` buffers; so the reading error is
~`1e-7` relative, far below any gate tolerance (the smallest is
`1e-5`). No gate decides on a `rel_l2` below `1e-6`.

---

## 2. Parity tiers

Defined in `engine/crates/gpu/src/harness.rs:11`–`20` (normative
comment) and implemented in `engine/crates/gpu/src/harness.rs:47`–`95`.

| Tier | `mismatch_frac` | `max_ulp_bf16` | `rel_l2` | When |
|---|---|---|---|---|
| **T0** (exact) | `== 0` | `== 0` | **informative** | kernels that port the MLX order of operations without transcendentals |
| **T1** (linear) | `<= 1e-3` | `<= 1` | `<= 3e-3` | linear operations |
| **T1** (transcendental) | `<= 2e-2` | `<= 1` | `<= 3e-3` | operations with `exp/sigmoid/softplus/silu/cos/sin/rsqrt` |
| **T2** (f32 state) | `∞` (not judged) | `u32::MAX` (not judged) | `<= 1e-5` per step, `<= 1e-4` after 156 steps | recurrent state |

References: `engine/crates/gpu/src/harness.rs:56` (T0), `:63` (T1 linear),
`:70` (T1 transcendental), `:78` (T2 parameterized).

In T0, `rel_l2` is only informative because "two `f32` values that fall on the same
BF16 are indistinguishable to the engine"
(`engine/crates/gpu/src/harness.rs:14`–`15`). `mean_streams` is measured in T0
— stricter than the plan's T1 — precisely because the sequential sum in
BF16 and the divisor at the end reproduce the MLX order
(`engine/crates/gpu/tests/v3_elem.rs:49`–`52`).

---

## 3. Tolerances per gate

The **live** tolerances are the `const` constants in the test files. This
table is the index of "which number the code actually requires".

### 3.1 GPU gates (`engine/crates/gpu/tests/`)

| Gate | Constant | Value | File:line |
|---|---|---|---|
| `v1_qmv` | `GROUP_SIZE` (trunk) | `64` | `engine/crates/gpu/tests/v1_qmv.rs:56` |
| | `MTP_GROUP_SIZE` | `32` | `engine/crates/gpu/tests/v1_qmv.rs:58` |
| | `LM_HEAD_TARGET_GBPS` | `250.0` | `engine/crates/gpu/tests/v1_qmv.rs:70` |
| | `WIDE_MATRIX_TARGET_GBPS` | `230.0` | `engine/crates/gpu/tests/v1_qmv.rs:71` |
| `v2a_router_gather` | `MIXED_TOLERANCE` | `1e-2` | `engine/crates/gpu/tests/v2a_router_gather.rs:90` |
| `v2b_moe_block` | `MIXED_TOLERANCE` | `1e-2` | `engine/crates/gpu/tests/v2b_moe_block.rs:82` |
| | `MLX_TOLERANCE` | `1e-2` | `engine/crates/gpu/tests/v2b_moe_block.rs:84` |
| | `CPU_TOLERANCE` | `2e-3` | `engine/crates/gpu/tests/v2b_moe_block.rs:86` |
| `v4a_dense` | `GBPS_TARGET` | `200.0` | `engine/crates/gpu/tests/v4a_dense.rs:66` |
| `v4b_hc_top` | `BLOCK_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v4b_hc_top.rs:97` |
| `v5b_gdn_block` | `BLOCK_CPU_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v5b_gdn_block.rs:43` |
| | `STATE_STEP_LIMIT` | `1e-5` | `engine/crates/gpu/tests/v5b_gdn_block.rs:44` |
| | `STATE_FINAL_LIMIT` | `1e-4` | `engine/crates/gpu/tests/v5b_gdn_block.rs:45` |
| | `MLX_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v5b_gdn_block.rs:46` |
| | `MLX_REC_LIMIT` | `1e-4` | `engine/crates/gpu/tests/v5b_gdn_block.rs:47` |
| `v6_ple` | `STATE_STEP_LIMIT` | `1e-5` | `engine/crates/gpu/tests/v6_ple.rs:35` |
| | `STATE_FINAL_LIMIT` | `1e-4` | `engine/crates/gpu/tests/v6_ple.rs:36` |
| `v7_qsa` | `MAX_2PASS_OVER_MLX_FLOOR_V7` | `1.0` | `engine/crates/gpu/tests/v7_qsa.rs:131` |
| `v9_e2e` | `P1_KL_LIMIT` | `1e-3` | `engine/crates/gpu/tests/v9_e2e.rs:16` |
| | `P2_CPU_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v9_e2e.rs:17` |
| | `P2_MLX_REL_L2_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v9_e2e.rs:18` |
| | `P3_FLOOR_KL` | `0.212894` | `engine/crates/gpu/tests/v9_e2e.rs:19` |
| | `P3_FLOOR_TOP1` | `0.8926` | `engine/crates/gpu/tests/v9_e2e.rs:20` |
| | `MLX_FLOOR_B_FIRST_DIVERGENCE` | `Some(25)` | `engine/crates/gpu/tests/v9_e2e.rs:26` |
| `v11a_bench` | `MAX_ENCODE_CPU_MS_PER_TOKEN` | `2.0` | `engine/crates/gpu/tests/v11a_bench.rs:39` |
| | `MAX_GPU_IDLE_MS_PER_TOKEN` | `1.5` | `engine/crates/gpu/tests/v11a_bench.rs:40` |
| | `MIN_DECODE_TOK_S` | `40.0` | `engine/crates/gpu/tests/v11a_bench.rs:41` |
| | `E3_TARGET_RATIO` | `0.9` | `engine/crates/gpu/tests/v11a_bench.rs:42` |
| `v11b_fused` | fused parity | `rel_l2 <= 5e-3` **and** exact top-1 **and** all tokens equal | `engine/crates/gpu/tests/v11b_fused.rs:651` |
| `v12_prefill` | `LAYER_CPU_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v12_prefill.rs:37` |
| | `LAYER_MLX_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v12_prefill.rs:38` |
| | `P3_FLOOR_KL` / `P3_FLOOR_TOP1` | `0.212894` / `0.8926` | `engine/crates/gpu/tests/v12_prefill.rs:35`–`36` |
| `v13b_mtp` | `LAYER_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v13b_mtp.rs:24` |
| | `PREPARE_REL_L2_LIMIT` | `2e-3` | `engine/crates/gpu/tests/v13b_mtp.rs:25` |
| | `TOP1_LIMIT` | `0.99` | `engine/crates/gpu/tests/v13b_mtp.rs:26` |
| | `EXPECTED_POSITIONS` | `156` | `engine/crates/gpu/tests/v13b_mtp.rs:23` |
| | `REPETITIONS` / `BENCH_DRAFTS` | `3` / `64` | `engine/crates/gpu/tests/v13b_mtp.rs:27`–`28` |
| `v14_verify` | `LOGITS_REL_L2_LIMIT` | `1e-2` | `engine/crates/gpu/tests/v14_verify.rs:19` |
| | `STATE_REL_L2_LIMIT` | `1e-3` | `engine/crates/gpu/tests/v14_verify.rs:20` |
| | `VERIFY3_OVER_DECODE1_LIMIT` | `1.35` | `engine/crates/gpu/tests/v14_verify.rs:21` |
| `v15_spec` | `ACCEPT_OFF_INFO` | `0.63` | `engine/crates/gpu/tests/v15_spec.rs:31` |
| | `ACCEPT_THINKING_INFO` | `0.51` | `engine/crates/gpu/tests/v15_spec.rs:32` |
| | `ACCEPT_MTPLX_RATIO_MIN` | `0.95` | `engine/crates/gpu/tests/v15_spec.rs:35` |
| | `DECODE_OFF_TOK_S_MIN` | `96.0` | `engine/crates/gpu/tests/v15_spec.rs:52` |
| | `CHI2_P_MIN` | `0.01` | `engine/crates/gpu/tests/v15_spec.rs:54` |
| `idxb_pack` | GPU×CPU pooling | `< 1e-5` | `engine/crates/gpu/tests/idxb_pack.rs:213` |
| | GPU×CPU projection | `< 1e-2` | `engine/crates/gpu/tests/idxb_pack.rs:211` |
| `idxb_sparse` | incremental GPU×CPU pooling | `< 1e-3` | `engine/crates/gpu/tests/idxb_sparse.rs:132` |
| | sparse × dense | `< 1e-2` | `engine/crates/gpu/tests/idxb_sparse.rs:138` |
| `idxc_plan` | fused `PlanConcurrent` × `LegacySerial` | `< 2e-2` **and** equal argmax | `engine/crates/gpu/tests/idxc_plan.rs:309`–`312` |
| `v0_infra` | `RSS_LIMIT_BYTES` | `50 << 20` | `engine/crates/gpu/tests/v0_infra.rs:74` |
| | `ENCODE_TARGET_US` / `ENCODE_GATE_US` | `5.0` / `10.0` | `engine/crates/gpu/tests/v0_infra.rs:76`–`77` |
| `v5a_gdn_pre` | GDN preprocessing | (CPU oracle, no gate constant) | `engine/crates/gpu/tests/v5a_gdn_pre.rs` |
| `v8a_qmv_wide` | `qmv_wide` (E3) | (CPU oracle, no gate constant) | `engine/crates/gpu/tests/v8a_qmv_wide.rs` |
| `v8b_qmm` | split-k `qmm` | (CPU oracle, no gate constant) | `engine/crates/gpu/tests/v8b_qmm.rs` |

`v12_prefill` does not use `LAYER_MLX_LIMIT` as an absolute ceiling: the effective limit
is `max(1e-2, 1.01 * cpu_vs_mlx.rel_l2)`
(`engine/crates/gpu/tests/v12_prefill.rs:452`–`454`). The CPU ceiling
(`2e-3`) is rigid (`engine/crates/gpu/tests/v12_prefill.rs:456`).

### 3.2 CPU oracle gates (`engine/crates/model/tests/`)

| Test | Constant | Value | File:line |
|---|---|---|---|
| `parity_s1_top_head` | `lm_head` × logits | `rel_l2 <= 5e-3` + identical top-5 | `engine/crates/model/tests/parity_s1_top_head.rs:70`, `:132` |
| | KL of the mixer chain | `<= 1e-3` | `engine/crates/model/tests/parity_s1_top_head.rs:83`, `:137` |
| `parity_s3a_hc` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s3a_hc.rs:9` |
| `parity_s3b_moe` | `ROUTER_TOLERANCE` | `1e-2` | `engine/crates/model/tests/parity_s3b_moe.rs:30` |
| | `MOE_OUT_TOLERANCE` | `1e-2` | `engine/crates/model/tests/parity_s3b_moe.rs:31` |
| | `BOUNDARY_GAP_TOLERANCE` | `1e-3` | `engine/crates/model/tests/parity_s3b_moe.rs:32` |
| `parity_s3d_layer0` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s3d_layer0.rs:12` |
| `parity_s4b_qsa` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s4b_qsa.rs:12` |
| `parity_s4c_layers04` | `TEACHER_FORCED_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s4c_layers04.rs:15` |
| | `FREE_RUNNING_LIMIT` | `2e-2` | `engine/crates/model/tests/parity_s4c_layers04.rs:16` |
| `parity_s5a_full` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_s5a_full.rs:17` |
| | `KL_LIMIT` (informative post-E1) | `1e-3` | `engine/crates/model/tests/parity_s5a_full.rs:18` |
| | `TOP1_LIMIT` (informative post-E1) | `0.995` | `engine/crates/model/tests/parity_s5a_full.rs:19` |
| | `P3_FLOOR_KL` | `0.212894` | `engine/crates/model/tests/parity_s5a_full.rs:25` |
| | `P3_FLOOR_TOP1` | `0.8926` | `engine/crates/model/tests/parity_s5a_full.rs:26` |
| | `P3_FLOOR_KL_ALL_POSITIONS` (informative) | `0.205212` | `engine/crates/model/tests/parity_s5a_full.rs:28` |
| `parity_s5b_decode` | `CACHE_LIMIT` | `1e-5` | `engine/crates/model/tests/parity_s5b_decode.rs:12` |
| `parity_v13a_mtp` | `REL_L2_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_v13a_mtp.rs:51` |
| | `KL_LIMIT` | `1e-2` | `engine/crates/model/tests/parity_v13a_mtp.rs:53` |
| | `TOP1_LIMIT` | `0.97` | `engine/crates/model/tests/parity_v13a_mtp.rs:55` |
| | `CACHE_LIMIT` | `1e-4` | `engine/crates/model/tests/parity_v13a_mtp.rs:57` |
| | `FREE_RUNNING_REL_L2` | `0.5` | `engine/crates/model/tests/parity_v13a_mtp.rs:61` |

`P2_ROUTING_LAYERS` is `[0, 1, 2, 3, 4, 7, 39]` on both sides
(`engine/crates/model/tests/parity_s5a_full.rs:30`,
`engine/crates/gpu/tests/v2b_moe_block.rs:102`,
`engine/crates/gpu/tests/v2a_router_gather.rs:92`).

### 3.3 P3 floor and Amendment E1

The P3 gate is not "small KL": it is "**no worse than the measured floor**". The floor comes from
a correctly rounded `exp` and is `KL 0.212894` / `top-1 0.8926`
(`engine/crates/model/tests/parity_s5a_full.rs:23`–`26`,
`engine/crates/gpu/tests/v9_e2e.rs:19`–`20`). The gate passes if
`mean_kl <= P3_FLOOR_KL && top1_accuracy >= P3_FLOOR_TOP1`
(`engine/crates/model/tests/parity_s5a_full.rs:559`–`560`,
`engine/crates/gpu/tests/v9_e2e.rs:403`).

The original limits (`KL_LIMIT 1e-3`, `TOP1_LIMIT 0.995`, `REL_L2_LIMIT 1e-2`)
are still **measured and printed**, but they are informative
(`engine/crates/model/tests/parity_s5a_full.rs:552`–`555`). The
`P3_FLOOR_KL_ALL_POSITIONS` (`0.205212`) is also informative
(`engine/crates/model/tests/parity_s5a_full.rs:27`–`28`).

`v9_e2e` pins the floors in a dedicated test so that nobody changes them
silently: `assert_eq!(P2_CPU_REL_L2_LIMIT, 2e-3)` etc.
(`engine/crates/gpu/tests/v9_e2e.rs:240`–`243`).

### 3.4 Ratchet

`docs/benchmarks/ratchet.json` holds the metric
`S5a.P3.mean_kl_eligible_vs_mlx`, with `direction: "min"`, `eps: 1e-06`,
`baseline_mlx_floor: 0.212894`, `scope: "machine"` and `kind_class:
"correctness"`. The recorded `best` for machine `05f31e0b530b` is
`0.1777126187962956` (history: E1.2 rebase from `0.172821`).

The ratchet rule is "never get worse, always improve"
(`docs/benchmarks/ratchet.json`, field `description`); the
`best_global_informational` never blocks (E2.2). The `best` blocks **only against
the machine** (`scope: "machine"`), and a metric is worse than the `best` when
`v > best + eps` (for `direction: "min"`)
(`docs/tasks/_runner/ratchet.py:72`–`73`).

Under Amendment E8, metrics with `kind_class = "perf"` get
`eps = max(current eps, 0.0125 × best)` on machine `05f31e0b530b` (1.25 %, the
maximum drift measured with identical code being 1.02 %); correctness
metrics do **not** get this drift allowance
(`docs/reviews/2026-12-13-emenda-e8-ratchet-ruido-perf.md:24`). In practice, the
correctness metrics in `ratchet.json` have a small or zero absolute `eps`
(e.g.: `S5a.P3.mean_kl_eligible_vs_mlx` has `eps: 1e-06`;
`V9.metal.greedy_matched_prefix` has `eps: 0.0`), while the perf ones have
an `eps` proportional to the `best` (e.g.: `V13b.mtp_draft_ms` has
`eps: 0.05588` for `best: 2.235208`, i.e. 2.5 % — the exception that
E8 itself records for this metric).

---

## 4. Where it accumulates in `f32` and where it stores in BF16

This is the engine's central boundary: **the numeric state is `f32`; the
persistence between layers/steps is BF16 or quantized**.

### 4.1 The oracle's BF16 emulation

`Precision` has exactly two modes: `F32` and `Bf16Emu`
(`engine/crates/model/src/precision.rs:1`–`5`). `round_bf16` does round-to-nearest-even
with ties broken toward the even mantissa and preserves NaN
(`engine/crates/model/src/precision.rs:9`–`17`); `rp` applies the rounding
element-wise at a tensor's boundary
(`engine/crates/model/src/precision.rs:20`–`26`).

The rounding does **not** contract implicit FMA: the test
`msl_keeps_the_exact_arithmetic_contract` requires the MSL to contain
`simd_shuffle_xor`, `simd_sum` and `fp contract(off)`, forbids `fast::` and
`rsqrt`, and allows exactly **one** occurrence of `fma(`
(`engine/crates/gpu/src/k_elem.rs:540`–`547`).

### 4.2 The `qmv` recipe (the canonical example)

`engine/crates/gpu/kernels/k_qmv.metal:8`–`21` documents the arithmetic ported
from MLX 0.32.2, and it is the reference for where `f32` accumulates:

- `x` is read as `f32` and **rounded to BF16 inside the kernel** — equivalent
  to the `astype(x, bf16)` the op does before the kernel and to the oracle's
  `rp(Bf16Emu)`. The engine's activations stay in `f32` in the arena; the rounding
  happens **exactly once per element**
  (`engine/crates/gpu/kernels/k_qmv.metal:8`–`11`).
- **4 bits**: partial sums of 4 elements of `x` in **BF16** arithmetic (each
  `+` rounds); exact products in `f32` because the nibbles come pre-scaled
  by powers of 2 (`x/16`, `x/256`, `x/4096`) — same summation order as MLX
  (`engine/crates/gpu/kernels/k_qmv.metal:12`–`14`).
- **8 bits**: no pre-scaling; sequential `accum += x*q`
  (`engine/crates/gpu/kernels/k_qmv.metal:15`).
- **Group term**: `fma(scale, accum, sum * bias)` in **`f32`**, accumulated
  across blocks (`result[row] +=`)
  (`engine/crates/gpu/kernels/k_qmv.metal:16`–`17`).
- **Reduction across the 32 lanes**: `simd_sum` (xor tree of 1, 2, 4, 8, 16),
  mirroring the oracle's `simd_sum_xor`
  (`engine/crates/gpu/kernels/k_qmv.metal:18`–`19`).
- **Output**: a single conversion to BF16 (RNE), stored as `f32` with bits
  preserved — the harness compares in BF16 (tier T0)
  (`engine/crates/gpu/kernels/k_qmv.metal:20`–`21`).

Summary: **the partial sum within the group of 4 is BF16; the group accumulator and
the final `fma` are `f32`; the reduction across lanes is `f32` in an xor tree; only the
output goes back to BF16.** `group_size` is a runtime parameter (trunk 64,
MTP 32) and `bits` specializes the kernel by template
(`engine/crates/gpu/kernels/k_qmv.metal:23`–`24`).

### 4.3 Recurrent states: always `f32`

| State | Where | Precision |
|---|---|---|
| GDN state (conv + rec) | `engine/crates/model/src/gdn.rs:24`–`27` (`GdnState { conv: Vec<f32>, rec: Vec<f32> }`); sizes at `:18`–`19` | `f32` |
| GDN state on the GPU | `engine/crates/gpu/src/blk_gdn.rs:248`–`251` (`GdnStateGpu { conv: BufView, rec: BufView }`); `new` at `:255`–`261`, `reset` at `:264`–`267` | `f32` |
| PLE conv state | `engine/crates/model/src/ple.rs:513`–`514` (`PleState { conv: Vec<f32> }`); `PLE_CONV_STATE_LEN` at `:19` | `f32` |

That is why tier T2 exists: "f32 state: the criterion is `rel_l2`; BF16 is not
the granularity" (`engine/crates/gpu/src/harness.rs:81`). The isolated step
requires `1e-5` and the state after 156 steps requires `1e-4`
(`engine/crates/gpu/src/harness.rs:19`–`20`,
`engine/crates/gpu/tests/v5b_gdn_block.rs:44`–`45`).

### 4.4 KV cache: BF16 on the GPU, `f32` in the oracle

The GPU keeps the KV cache in **BF16**: `KvCacheGpu` uses `GpuTensor::detached`
with `loader::DType::BF16` and shape `[cap, kv_heads, head_dim]`
(`engine/crates/gpu/src/k_attn.rs:666`–`717`). The capacity ceiling comes from
`MAX_KV_CAP` (`engine/crates/gpu/src/k_attn.rs:684`–`687`).

The CPU oracle keeps `KvCache` with `keys: Vec<f32>` / `values: Vec<f32>` in
layout `[token, kv_head, head_dim]`
(`engine/crates/model/src/kvcache.rs:8`–`19`), and does **not** page or quantize
(`engine/crates/model/src/kvcache.rs:8`–`10`). The dense context limit is
`DEFAULT_MAX_CONTEXT = 2048`
(`engine/crates/model/src/kvcache.rs:4`), and exceeding it raises the error
`"dense QSA context limit exceeded: … (the sparse indexer is not implemented)"`
(`engine/crates/model/src/kvcache.rs:86`–`90`).

Practical consequence: **the GPU×CPU cache comparison cannot be bit for bit**;
that is why the `CACHE_LIMIT` of `1e-5` exists
(`engine/crates/model/tests/parity_s5b_decode.rs:12`) and the one of `1e-4` in MTP
(`engine/crates/model/tests/parity_v13a_mtp.rs:57`).

### 4.5 Weights

The weights come from the pack already quantized (q4/q8) or in BF16; the `lm_head` is q8 with
group 64 (`engine/crates/gpu/src/blk_top.rs:50`–`55`). No weight is copied
into the KV cache: "No weight is copied here"
(`engine/crates/gpu/src/k_attn.rs:665`).

### 4.6 MoE router

The router projects in BF16 (the boundary `rp(&mut logits, self.precision)` is at
`engine/crates/model/src/moe_block.rs:424`, and the BF16 softmax at
`engine/crates/model/src/moe_block.rs:430`) and does top-8 with ties broken by the
**highest index**
(`engine/crates/model/src/moe_block.rs:93`–`110`: "ties resolved by the highest
index").

`silu` is deliberately **two** BF16 operations, not one in `f32`:
`x * mx.sigmoid(x)` rounds the sigmoid before the multiplication, and the form
`x / (1 + e^-x)` in `f32` "gives results that differ by ~1 bf16 ULP and does not close
parity" (`engine/crates/model/src/moe_block.rs:40`–`47`). That ~1 ULP is the
historical origin of the T1 (not T0) gates in MoE.

---

## 5. Reductions that must be deterministic

Determinism is a **structural** property, not a tolerance: a non-deterministic
kernel does not fail for being "almost equal" — it fails because the gate
requires bit-for-bit reproducibility across runs.

### 5.1 Ban on atomics

- The fused kernels are "strictly deterministic with zero atomics"
  (`engine/crates/gpu/src/k_fused.rs:6`).
- The GPU argmax uses "two deterministic passes, no atomics"
  (`engine/crates/gpu/src/blk_top.rs:24`–`26`).
- The `verify` MSL is compiled **without** `atomic_`, guaranteed by a test
  (`engine/crates/gpu/src/verify.rs:3684`–`3695`).

### 5.2 Total order in the argmax

The argmax comparator is a **total order** (value descending, index
ascending): the result does not depend on scheduling order and ties resolve
to the **lowest index** (`engine/crates/gpu/src/blk_top.rs:27`–`29`). The same
principle appears in the harness `topk`
(`engine/crates/harness_io/src/metrics.rs:101`–`108`).

### 5.3 Tree reductions, not sequential, where MLX also uses a tree

`simd_sum` (xor tree 1/2/4/8/16) is mandatory in `qmv`
(`engine/crates/gpu/kernels/k_qmv.metal:18`–`19`) and in `mean_streams`, measured
in T0 (`engine/crates/gpu/tests/v3_elem.rs:49`–`52`). Where the sum **cannot**
be reordered, the sparse indexer test records it explicitly: "The
sparse path sums the score in a different order (`simd_sum` versus sequential sum),
so equality is up to rounding, not bit for bit"
(`engine/crates/gpu/tests/idxb_sparse.rs:136`–`138`).

### 5.4 RNG

The sampler is deterministic per seed: `SamplerConfig.seed: Option<u64>`
(`engine/crates/model/src/sampler.rs:19`) with SplitMix64 (Vigna)
(`engine/crates/model/src/sampler.rs:83`–`108` — each draw consumes one `u64` and
the conversion to `f64` uses the upper 53 bits multiplied by `2^-53`).
`v7_qsa`
uses the fixed seed `0x7ea_51de` for the synthetic generator
(`engine/crates/gpu/tests/v7_qsa.rs:107`–`108`).

### 5.5 Where order divergence is accepted on purpose

- `idxb_sparse` accepts `< 1e-2` between sparse and dense because the summation order
  differs (`engine/crates/gpu/tests/idxb_sparse.rs:136`–`138`).
- `idxc_plan` accepts `< 2e-2` between the fused and the serial plan, but requires an
  **identical argmax** (`engine/crates/gpu/tests/idxc_plan.rs:308`–`312`).

---

## 6. How to read a chaotic divergence

The MTPLX engine generates text by argmax; a 1 ULP difference in one layer
can change the token and, from there on, produce a completely
different sequence. This is **not** a bug: it is the expected amplification of an
autoregressive system. The project's protocol handles it with four mechanisms.

### 6.1 The yardstick: E1(b) — margin of the first tie

The E1(b) yardstick is: **only the first divergence is evaluated**, and it passes
if the margin between top-1 and top-2 is `<= 2.0 * bf16_ulp(top1)`.
Implementation: `evaluate_e1b_parity` in
`engine/crates/gpu/tests/v15_spec.rs:969`–`1000`; the inclusive comparison is
at `engine/crates/gpu/tests/v15_spec.rs:988` (`margin <= limit`).

The rationale: if the sampled token and the alternative token are within 2 BF16
ULP, they are **indistinguishable to the engine** — swapping one for the other is not
a rounding error, it is a legitimate tie. That is why the gate excludes
"near-ties" from the KL mean: `margin < 2.0 * ulp` marks the position as a tie
(`engine/crates/model/tests/parity_s5a_full.rs:315`–`317`).

The same cutoff appears in the decode oracle
(`engine/crates/model/tests/parity_s5b_decode.rs:228`–`232`) and in MTP
(`engine/crates/model/tests/parity_v13a_mtp.rs:145`–`147`).

### 6.2 Amendment E9 — the `<=` is inclusive

E9 §1 fixes the yardstick as **inclusive**: `margin <= 2.0 * bf16_ulp(top1)`.
Consequence: a position whose margin is **exactly** 2 ULP is approved.
The `v15_spec` implementation uses `<=`
(`engine/crates/gpu/tests/v15_spec.rs:988`); the `parity_s5b_decode` test uses
`<` (see
[Divergences](#7-known-divergences-unresolved)).

### 6.3 MLX divergence floor

`v9_e2e` records `MLX_FLOOR_B_FIRST_DIVERGENCE = Some(25)`: MLX itself
diverges from the ground truth from step 25 on, and the engine is only judged up to
there (`engine/crates/gpu/tests/v9_e2e.rs:26`, `:483`). In the decode oracle the
floor is `None` — no divergence is expected
(`engine/crates/model/tests/parity_s5b_decode.rs:18`).

The floor is applied like this: the gate passes if the **first** divergence
happens at a step `>= 25`
(`engine/crates/gpu/tests/v9_e2e.rs:483`).

### 6.4 Where divergence is **not** acceptable

Not every divergence is tolerated chaos. The following are hard errors:

- **Bit-exactness required**: `v11b_fused` requires `rel_l2 <= 5e-3` **and** equal
  top-1 **and** `matched == ref_toks.len()` — all tokens must match
  (`engine/crates/gpu/tests/v11b_fused.rs:648`–`651`).
- **Equal argmax required**: `idxc_plan` requires `argmax(fused) == argmax(serial)`
  (`engine/crates/gpu/tests/idxc_plan.rs:312`).
- **Exact top-1 required**: `parity_s1_top_head` requires an identical top-5
  (`engine/crates/model/tests/parity_s1_top_head.rs:70`, `:136`).
- **The P1 gate's KL** is rigid (`1e-3`), with no floor and no tie exclusion
  (`engine/crates/gpu/tests/v9_e2e.rs:16`, `:276`).

### 6.5 Checklist for reading a numeric failure

1. **Is it T0, T1 or T2?** The tier decides what is an error. A `rel_l2` of `5e-4` passes
   in T2 (`1e-5` per step? no) and fails in T0.
2. **Is the divergence at the first position, or at a later position?**
   Use the E1(b) log: the first divergence with a margin `> 2 ULP` is the
   real bug candidate.
3. **Is it a change in reduction order?** Compare with the kernel comment
   (`simd_sum` vs. sequential) before investigating arithmetic.
4. **Is it storage precision?** BF16 on the GPU vs `f32` in the oracle explains
   `1e-5`–`1e-3` without a bug.
5. **Is the expectation the floor?** Compare with the floor in the §3 table before opening
   an investigation.

---

## 7. Known divergences (unresolved)

This section exists to **record**, not to fix. Each item says where the
publication and the code diverge.

### 7.1 `idxb_sparse`: `< 1e-2` in the code vs. `≤ 3.633e-3` published

- The published `idxb_sparse` gate records `rel_l2 = 3.633e-3` for
  sparse attention against dense
  (`docs/tasks/_judge_reports/IDXij.md`, section "Reproducing the numbers").
- The code requires `l2 < 1e-2` (`engine/crates/gpu/tests/idxb_sparse.rs:138`),
  that is, an allowance ~2.75× larger than the published value.
- **Unresolved.** The code is deliberately more tolerant because the
  sparse path sums the score in a different order (`simd_sum` versus sequential
  sum), as the comment itself records
  (`engine/crates/gpu/tests/idxb_sparse.rs:136`–`137`). The question of whether the
  published gate should be `3.633e-3` or `1e-2` is left to the owner.

### 7.2 E1(b): `<` in the oracle vs. `<=` in Amendment E9

- Amendment E9 §1 fixes `margin <= 2.0 * bf16_ulp(top1)` (inclusive).
- `engine/crates/gpu/tests/v15_spec.rs:969`–`1000` implements it with `<=`.
- `engine/crates/model/tests/parity_s5b_decode.rs:232` filters near-ties with
  `margin < 2.0 * bf16_ulp(top1)` (**exclusive**).
- Practical difference: only the position with a margin **exactly** equal to 2 ULP.
  **Unresolved.**

### 7.3 V12: `1e-2`/`1e-3` downgraded to informative

Amendment E7 (§`docs/reviews/2026-12-13-emenda-e7-v12-batch-vs-decode.md`)
downgrades the per-layer limits of `1e-2` (MLX) and `1e-3` (CPU) to informative,
because batch and decode do not produce the same logits in MLX. In the current
code the limits are `LAYER_CPU_LIMIT = 2e-3` and `LAYER_MLX_LIMIT = 1e-2`
(`engine/crates/gpu/tests/v12_prefill.rs:37`–`38`), with the effective MLX ceiling
`max(1e-2, 1.01 * cpu_vs_mlx.rel_l2)`
(`engine/crates/gpu/tests/v12_prefill.rs:452`–`454`). The constants' names
preserve traceability to the plan. **Unresolved, as a documented
divergence.**

### 7.4 `v7_qsa`: factor 2.0 → 1.0

Amendment E4 R1 publishes the floor per case `(kL, rows)` and the definitive target of
`1.0 ×` the MLX floor; the code uses `MAX_2PASS_OVER_MLX_FLOOR_V7 = 1.0`
(`engine/crates/gpu/tests/v7_qsa.rs:131`) with the explicit comment "In V7 the
provisional floor was 2.0; in V11b it dropped to the definitive target 1.0"
(`engine/crates/gpu/tests/v7_qsa.rs:130`). The 9 floor values are in
`engine/crates/gpu/tests/v7_qsa.rs:115`–`125`. **Documented, not an active
divergence.**

### 7.5 `mlx_2pass_vs_dense_V7.json` — external reference

The `v7_qsa` floors come from
`docs/tasks/TASK-003-artifacts/mlx_2pass_vs_dense_V7.json`, generated by the script
`docs/reference/mlx-emu-scripts/mlx_2pass_vs_dense.py` with the same seeds and
shapes as the test (`engine/crates/gpu/tests/v7_qsa.rs:109`–`114`). **The gate
fails if a case has no tabulated floor** — it is a dependency on an external
artifact that the judge must check.

---

## 8. References

- `engine/ARCHITECTURE.md` — overview of the layered runtime.
- `docs/reference/kernel-conventions.md` — kernel names, threadgroups, MSL.
- `docs/reference/rust-perf-conventions.md` — where the time goes; A/B and measurement.
- `docs/ADRs/006-engine-layered-runtime.md` — design authority.
- `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md` … `2026-12-13-emenda-e9-v15-spec.md` — amendments E1…E9.
- `docs/benchmarks/ratchet.json` — metrics and `best` per machine.
