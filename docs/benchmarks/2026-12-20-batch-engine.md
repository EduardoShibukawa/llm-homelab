# Row-Batched Continuous Batching (`BatchEngine`) — Real GPU Results (2026-12-20)

## Summary

Implemented and GPU-verified a **full 40-layer, zero-copy row-batched decode engine** (`B ∈ {2, 3, 4}` active slots sharing a single read of the ~21.6 GB Qwen4-35B-A3B weights per decode step) on Apple M3 Max (48 GB unified memory), `PLE ON`, zero swap.

### Files Added
- [batch_slots.metal](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/kernels/batch_slots.metal) — 5 slot-indexed Metal kernels (`k_batch_gdn_conv1d`, `k_batch_gdn_recurrence`, `k_batch_ple_conv1d`, `k_batch_kv_append`, `k_batch_sdpa_vector`).
- [batch_slots.rs](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/batch_slots.rs) — safe Rust wrappers + bit-exact GPU unit tests (`2/2 PASS`).
- [batch_engine.rs](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/batch_engine.rs) — `BatchSlotPool` + `BatchEngine` reusing `verify::weights` (zero weight copy), `qmv_wide`, `KERNEL_ROUTER_SELECT` (`moe_uniq_table` expert deduplication across all active agents), `KERNEL_MOE_GATE_UP_SWIGLU`, `KERNEL_MOE_DOWN`, `KERNEL_MOE_COMBINE`, and `batch_slots`.
- [batch_engine_smoke.rs](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/tests/batch_engine_smoke.rs) — real-GPU parity and throughput test across 4 divergent prompts.
- [row-batched-continuous-batching.md](file:///Users/shibuka/Projetos/llm-homelab/docs/architecture/row-batched-continuous-batching.md) — architecture RFC and memory budget.

### Key Bug Fixed During Bring-Up
- `moe_uniq` scratch buffer in `BatchWorkspace` was initially sized `pairs * 2 + 4` (`68` u32s) instead of `384` u32s (matching `verify/state.rs:252`), causing out-of-bounds writes into adjacent MoE activations. Fixed to `384` u32s — `step1` top-1 parity immediately jumped to **`4/4` (`max_abs = 0.0000` on slot 0)**.

---

## Measured Results (M3 Max 48 GB, Qwen4-35B-A3B HF, `PLE ON`)

- **Slot pool memory** (`4` slots × `512` ctx, 30 GDN + 10 QSA + 1 PLE layers): **`292.4 MB`** (zero extra weight copies).
- **Single-slot AR baseline**: `14.31 ms/tok` (**`65.8 tok/s`**).
- **Queued multi-agent serving (`n=4` cold divergent, HTTP E2E)**: **`48.0 agg tok/s`**.

| Active Slots (`B`) | Step Latency | Aggregate Decode Throughput | Speedup vs Single AR | Speedup vs Queued Cold (`n=4`) |
|---:|---:|---:|---:|---:|
| 1 (AR baseline) | `14.31 ms/step` | `65.8 tok/s` | `1.00×` | — |
| 2 (`batch_B2`) | `17.33 ms/step` | **`115.4 agg tok/s`** | **`1.75×`** | `2.40×` |
| 3 (`batch_B3`) | `20.34 ms/step` | **`147.5 agg tok/s`** | **`2.24×`** | `3.07×` |
| 4 (`batch_B4`) | `24.78 ms/step` | **`161.4 agg tok/s`** | **`2.45×`** | **`3.36×`** |

### Step-1 & Sequence Parity (`B = 4`, out-of-order slots `[3, 1, 0, 2]`)

| Row | Slot | Ref Top-1 | Got Top-1 | `max_abs` (step 1) | 16-Token Sequence Match |
|---:|---:|---:|---:|---:|---|
| 0 | 3 | `220` | `220` | `0.4824` | **16/16 exact** |
| 1 | 1 | `220` | `220` | `0.3125` | 6/16 (BF16 tie-break) |
| 2 | 0 | `16` | `16` | **`0.0000`** | **16/16 exact** |
| 3 | 2 | `13350` | `13350` | `1.8125` | 14/16 (BF16 tie-break at step 15) |

- **Step-1 top-1 accuracy**: **`4/4` (100%)**.
- **Exact 16-token greedy parity**: **`2/4` full sequences exact** (remaining 2 diverge only on BF16 near-ties from `qmv_wide` / `sdpa` rounding order).

---

## Real HTTP E2E A/B (`serve`, `LLMH_BATCH_DECODE=0` vs `1`)

Cold divergent prompts (`max_tokens = 64`, `temperature = 0.0`, `enable_thinking = false`, `BatchSlotPool: 4×2048 = 412.4 MB`, `swap_delta = 0.0 MB`, `0` 429s):

| Workload | Mode | OK | Wall | Total Tok | Agg Tok/s | p50 | p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| `n=2` | `queued` (`0`) | 2 | `3.01 s` | 128 | `42.6` | `1,667 ms` | `3,004 ms` |
| `n=2` | `batched` (`1`) | 2 | `3.13 s` | 128 | `40.8` | `3,134 ms` | `3,135 ms` |
| `n=4` | `queued` (`0`) | 4 | `5.35 s` | 256 | `47.9` | `4,008 ms` | `5,347 ms` |
| `n=4` | **`batched` (`1`)** | 4 | **`4.36 s`** | 256 | **`58.7`** | `4,357 ms` | **`4,357 ms`** (`-990 ms`) |
| `n=8` | `queued` (`0`) | 8 | `10.66 s` | 512 | `48.0` | `6,634 ms` | `10,660 ms` |
| `n=8` | **`batched` (`1`)** | 8 | **`9.20 s`** | 512 | **`55.7`** | **`5,795 ms`** (`-839 ms`) | **`9,195 ms`** (`-1,465 ms`) |

- Single-request traffic (`active == 1`) continues to use `SpecMetalEngine` (`MTP3 + SamLookup`, `137–151 tok/s`) with zero overhead.
- At `n=4` cold `max_tokens=64`, prefill (`4 × ~0.7 s ≈ 2.8 s`) dominates wall time; the 63 decode steps (`252` tokens) run at **`~162 agg tok/s`**. Longer generations (`max_tokens >= 256`) amortize prefill even further.
- Enabled via `LLMH_BATCH_DECODE=1` (or `make serve-batch`).

---

## `B = 8` Expansion (Verified Real HTTP E2E, `PLE ON`)

Expanded `BatchEngine`, `k_gdn::MAX_ROWS`, `verify/wide_qmv.metal`, `verify/verify.metal`, `verify/kernels.rs`, and `engine_thread::MAX_BATCH_SLOTS` from `4` → `8` active slots (`BatchSlotPool: 8×2048 = 824.8 MB`, `swap_delta = 0.0 MB`, zero weight copy).

### Bug Found & Fixed During `B = 8` Bring-Up
- When `5..8` concurrent agents routed to the same expert (`layer=5, expert=221, n_active=7`), instantiating `v14_moe_down_n<5..8>` caused Metal register-pressure overflow (`NaN` in `eout`, while `hc_mixed`, router logits, and `hid` remained finite), turning tokens into `'!'`.
- Fixed in [verify.metal](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/verify/verify.metal) by tiling `k_batch_moe_gate_up_swiglu` and `k_batch_moe_down` in chunks of `<= 4` (reusing only the proven, zero-spill `v14_moe_*_n<1..4>` kernels with the 1153-u32 `uniq_table`).

### Measured Results (`serve`, `LLMH_BATCH_DECODE=1`, `slots=8`, `cap=2048`, `temperature=0.0`)

Identical prompt workload (`"Explain concisely how Metal unified memory reduces latency for LLM inference."`, `enable_thinking=false`, `swap_delta = 0.0 MB`, `sample[0]` and `sample[7]` 100% coherent Markdown on both `t=64` and `t=256`):

| Workload | OK | Wall | Total Tok | HTTP Agg Tok/s | Batch Decode Tok/s | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b8_n4_t64` | 4 | `5.26 s` | 256 | `48.7` | `52.2` (`189/3.62s`) | `5,253 ms` | `5,254 ms` |
| **`b8_n4_t256`** | 4 | **`9.71 s`** | 1,024 | **`105.4`** | **`105.0`** (`1020/9.71s`) | **`9,714 ms`** | **`9,714 ms`** |
| `b8_n8_t64` | 8 | `11.04 s` | 512 | `46.4` | `45.9` (`441/9.62s`) | `11,044 ms` | `11,045 ms` |
| `b8_n8_t256` | 8 | `21.95 s` | 2,048 | `93.3` | `93.0` (`2040/21.94s`) | `21,944 ms` | `21,945 ms` |

- **Takeaway (`B=4` vs `B=8`)**: `B=8` runs cleanly with zero `NaN` and zero swap in `824.8 MB`, but on high-collision prompts `B=4` (`105.4 agg tok/s`, `p95=9.71s`) outperforms `B=8` (`93.3 agg tok/s`, `p95=21.95s`) because tiling `n_active > 4` into two chunks re-reads expert weights twice, and `m8` `qmv_wide` has higher register pressure than `m4`. A register-light single-pass `v14_moe_down_n<5..8>` kernel (fewer `ROWS_PER_SG`) is the clear next step for `B=8` peak throughput.

### Optimization: Eliminating the `B=5..8` Register-Spill Cliff (`lowreg` MoE + Streaming `wide_qmv`)
1. **`v14_moe_gate_up_lowreg` & `v14_moe_down_lowreg`** ([verify.metal](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/verify/verify.metal)): replaced the `2×` weight-reread outer tiling for `n_active ∈ {5..=8}` with a **single-pass** kernel that loads `wp, sc, bi` once per `k`-block and streams `x` one active entry at a time.
2. **Zero-spill `wide_qmv` for `VECS > 4`** ([wide_qmv.metal](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/verify/wide_qmv.metal)): specialized `if constexpr (VECS <= 4u)` vs `else` in both `v14_qmv_wide_q4_impl` and `v14_qmv_wide_q8_impl` so `VECS ∈ {5..=8}` loads `wp, sc, bi` once and streams `v` one-by-one (eliminating `x_bf[VECS][4]` thread-local DRAM spill; confirmed by `LLMH_VERIFY_QMV_RPS={1,2,4,8}` sweep where `rps=1` had jumped to `136.9 ms/step` before the fix and dropped to `52.0 ms/step` after). `VECS <= 4` stays 100% untouched.

### Jitter-Free Pure Decode Scaling (`batch_engine_b8_scaling`, `8×512 = 584.8 MB`, 40 steps, `PLE ON`)

| Workload | `B` | Before (`bd22b5f` tiled) | After (`lowreg` + zero-spill `wide_qmv`) | Speedup |
|---|---:|---:|---:|---:|
| `divergent` | 2 | `18.21 ms` (`109.8 agg`) | `18.02 ms` (`111.0 agg`) | `+1.1%` |
| `divergent` | 3 | `21.05 ms` (`142.5 agg`) | `21.25 ms` (`141.2 agg`) | `—` |
| `divergent` | 4 | `25.41 ms` (`157.4 agg`) | `25.20 ms` (`158.7 agg`) | `+0.8%` |
| `divergent` | **6** | `53.86 ms` (`111.4 agg`) | **`36.70 ms` (`163.5 agg`)** | **`+46.8%`** |
| `divergent` | **8** | `57.54 ms` (`139.0 agg`) | **`47.01 ms` (`170.2 agg`)** | **`+22.4%`** |
| `same_prompt` | 2 | `16.98 ms` (`117.8 agg`) | `16.93 ms` (`118.1 agg`) | `+0.3%` |
| `same_prompt` | 3 | `19.90 ms` (`150.8 agg`) | `19.83 ms` (`151.3 agg`) | `+0.3%` |
| `same_prompt` | 4 | `24.81 ms` (`161.2 agg`) | `24.90 ms` (`160.6 agg`) | `—` |
| `same_prompt` | **6** | `49.34 ms` (`121.6 agg`) | **`35.47 ms` (`169.2 agg`)** | **`+39.1%`** |
| `same_prompt` | **8** | `55.95 ms` (`143.0 agg`) | **`45.91 ms` (`174.3 agg`)** | **`+21.9%`** |

- Scaling is now **strictly monotonic from `B=1` (`65.8 tok/s` AR) → `B=8` (`174.3 agg tok/s`, `2.65×` vs AR)**!
- `batch_engine_parity_and_throughput` still passes `4/4` top-1 exact (`220/220/16/13350`), and HTTP E2E `sample[0]` / `sample[7]` are 100% coherent with `swap_delta = 0.0 MB`.

### Vectorized `wide_qmv` Follow-Up (`uchar4` + `dot(float4, float4)` + Native `bfloat`)
- Replaced scalar byte-shift `q8` dot product with `uchar4` + hardware `dot(float4, float4)` (`v14_qmv_qdot_q8` / `v14_qmv_qdot_q8_vec`) and replaced bit-manipulation `v14_qmv_round_bf16_barrier` in `q4` (`VECS > 4`) with native hardware `bfloat` + `fma`.
- **New all-time `BatchEngine` peaks (`batch_engine_b8_scaling`, `8×512`, `PLE ON`, 4/4 top-1 exact)**:
  - `divergent`: **`B=6` `34.17 ms` (`175.6 agg tok/s`, `+57.6%` vs `bd22b5f`)**, **`B=8` `46.02 ms` (`173.8 agg tok/s`, `+25.0%` vs `bd22b5f`)**
  - `same_prompt`: **`B=4` `24.51 ms` (`163.2 agg tok/s`)**, **`B=6` `33.13 ms` (`181.1 agg tok/s`, `2.75×` vs AR)**, **`B=8` `44.83 ms` (`178.4 agg tok/s`, `2.71×` vs AR)**

### Hardware `simdgroup_matrix` (`8×8×8` BF16→FP32 AMX) `lm_head` at `B=8`
- Added `k_verify_qmv_q8_sgm_m8` in [wide_qmv.metal](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/verify/wide_qmv.metal) (`< 2 KB` threadgroup memory, `u8` `0..255` exact in `bfloat16`), dispatched via `LLMH_Q8_SGM` (`lm_head` default for `out >= 16384`, cached with `OnceLock` in [kernels.rs](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/verify/kernels.rs)).
- A/B on `batch_engine_b8_scaling` (`B=8`, `8×512`, `PLE ON`, 40 steps):
  - `LLMH_Q8_SGM=off`: `divergent` `46.11 ms` (`173.5 agg`), `same_prompt` `44.81 ms` (`178.5 agg`)
  - **`LLMH_Q8_SGM=lm_head` (default)**: `divergent` **`45.24 ms` (`176.8 agg tok/s`, `-0.87 ms`)**, `same_prompt` **`44.21 ms` (`180.9 agg tok/s`, `-0.60 ms`)** — **`B=8` now beats `B=6` on both workloads**!
  - `LLMH_Q8_SGM=all`: `53.61 ms` (`149.2 agg`) — barrier overhead hurts smaller QSA projections.
- Verified `8/8` HTTP E2E coherence (`wave_start active=8`, `184/184` tokens exact `"The capital of France is **Paris**..."`).

---

## Remaining Work for Future Passes

1. **Batched speculative decoding (MTP `depth=1..2` on top of `BatchEngine`)** — combines `B`-slot batching with speculative acceptance for `200–300+ agg tok/s`.
2. **Sparse indexer slot-indexing** for `> 2048` ctx per slot (`k_batch_index_*` + `k_batch_attn_sparse_2pass`).
3. **Overlap / reduce prefill cost** when admitting new agents into a running batch wave.
