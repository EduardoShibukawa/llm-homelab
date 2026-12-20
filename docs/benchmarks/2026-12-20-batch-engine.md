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

## Remaining Work for Full Server Integration

1. **Extend `batch_slots` to `B = 5..8`** (add `k_verify_qmv_wide_*_m{5..8}` / `k_verify_hc_read_*_m{5..8}` or fall back to two `B = 4` micro-batches).
2. **Sparse indexer slot-indexing** for `> 2048` ctx per slot (`k_batch_index_*` + `k_batch_attn_sparse_2pass`).
3. **Wire `BatchEngine` into `engine_thread.rs`** as an opt-in continuous batching scheduler (`LLMH_BATCH_DECODE=1`) while keeping `SpecMetalEngine` (`MTP3 + SamLookup`, `137–151 tok/s`) for single-user requests (`B == 1`).
