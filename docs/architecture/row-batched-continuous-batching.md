# Architecture RFC: Row-Batched Continuous Batching (`slot_id[row]`)

## Goal

Share a single read of the ~21.6 GB Qwen4-35B-A3B weights per decode step across `B = 2..8` concurrently active agents on Apple M3 Max (48 GB unified memory).

Current queued multi-agent serving (`LLMH_MAX_QUEUE=32` + portable LRU pool + `store_system` checkpointing) achieves:
- `0` HTTP 429s, `0.0 MB` swap delta
- `47–48 agg tok/s` cold divergent, `78–81 agg tok/s` LRU pool hit, `40.3 agg tok/s` Turn-1 shared system prompt (`1.20×` over `off`)
- Decode remains memory-bandwidth bound at ~260 GB/s effective (~`14.3 ms/tok` AR), reading weights once per queued agent.

With row-batched decode (`B = 4..8` independent slots per forward step), linear/MoE weight reads are amortized across all active agents while the 5 stateful kernels run in parallel across slots via 2D grids.

---

## Kernel Surface Area

All stateless kernels (Q4/Q8 QMV/QMM projections, HC norms/mixers, MoE router + shared + routed experts, embeddings, LM head) already support multi-row `rows = 2..8` (exercised today by `VerifyPlan`).

Only **5 stateful kernels** needed slot-indexed generalization. Prototypes implemented and GPU-verified in:
- [batch_slots.metal](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/kernels/batch_slots.metal)
- [batch_slots.rs](file:///Users/shibuka/Projetos/llm-homelab/engine/crates/gpu/src/batch_slots.rs)

| Kernel | Grid | Per-slot state | Stride (f32 / u32) |
|---|---|---|---|
| `k_batch_gdn_conv1d` | `(GDN_CONV_DIM / 256, rows)` | `[3, 8192]` f32 | `24,576` f32 (`96 KB`) |
| `k_batch_gdn_recurrence` | `(32 * 128, rows)` | `[32, 128, 128]` f32 | `524,288` f32 (`2 MB`) |
| `k_batch_ple_conv1d` | `(PLE_FLAT / 256, rows)` | `[9, 8192]` f32 | `73,728` f32 (`288 KB`) |
| `k_batch_kv_append` | `(kv_heads * 256 / 512, rows)` | `[cap, kv_heads, 256]` bf16 | `cap * kv_heads * 128` u32 |
| `k_batch_sdpa_vector` | `(heads, rows)` | reads `slot_k`/`slot_v` up to `pos[row] + 1` | same as above |

*(Next kernel to add for `> 2048` ctx: `k_batch_attn_sparse_2pass_1_opt` + `k_batch_index_prep_pool_multi` + `k_batch_index_score_bf16` with `idx_base(slot_id[row])`.)*

---

## Memory Budget (M3 Max 48 GB)

- Weights (no-copy mmap): `~21.65 GB`
- Single-model arena + hot PLE pages: `~2.5–3.5 GB`
- Headroom for slot pools: `~16–18 GB`

Per active slot (40 layers: 30 GDN, 10 QSA, 1 PLE):
- GDN recurrent (`30 × 2 MB`): `60 MB`
- GDN conv (`30 × 96 KB`): `2.8 MB`
- PLE conv (`1 × 288 KB`): `0.3 MB`
- QSA KV (`10 × 2 × 2 × 256 × 2 B = 20 KB/tok`):
  - @ `2K` ctx: `40 MB/slot` -> **`~103 MB/slot`** (`S = 8` = **`~0.83 GB`**)
  - @ `4K` ctx: `80 MB/slot` -> **`~143 MB/slot`** (`S = 8` = **`~1.15 GB`**)
  - @ `8K` ctx: `160 MB/slot` -> **`~223 MB/slot`** (`S = 8` = **`~1.78 GB`**)

All easily fit inside 48 GB unified memory with **zero swap**.

---

## Wiring Plan into `MetalEngine` & `EngineHandle`

1. **Slot pool allocator (`BatchSlotPool`)**:
   - Pre-allocates contiguous `states` buffers for `S` slots (default `S = 4` or `8` via `LLMH_BATCH_SLOTS`).
   - Tracks `SlotState { free, prefilling, decoding { pos, history, sampler, stop_ids, events } }`.
2. **Slot-indexed `forward_batch(slot_ids, positions, token_ids)`**:
   - Uses existing `k_qmv_wide` / `k_qmm` multi-row paths for all linear and MoE layers.
   - Calls `batch_slots::{gdn_conv1d, gdn_recurrence, ple_conv1d, kv_append, sdpa_vector}` for stateful layers.
   - Single `commit_and_wait()` returns `[B, vocab]` logits for all active slots simultaneously.
3. **Continuous batching scheduler in `engine_thread.rs`**:
   - Each tick: admit any queued request whose prefill finishes into a free slot (copying from the portable LRU pool when cached!), run one `forward_batch` over all `decoding` slots, sample per-slot token, emit SSE token to each slot's `tokio_mpsc::Sender`, and immediately free finished slots.
4. **Expected speedup**:
   - AR single-slot `14.3 ms/tok` (`~70 tok/s`).
   - At `B = 4` active slots, weight read is amortized 4× (~`17–22 ms/step` total) → **`~180–230 agg tok/s`** (**`~3×`** over queued serving!).
   - At `B = 8` active slots (~`24–30 ms/step`) → **`~260–330 agg tok/s`** on dense/shared prompts (lower on divergent MoE routes due to union of active experts).
