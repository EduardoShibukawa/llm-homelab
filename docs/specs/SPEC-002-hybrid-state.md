---
id: SPEC-002
title: "SPEC-002: State and Topology of Qwen4-35B-A3B"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# SPEC-002: State and Topology of Qwen4-35B-A3B

## Context

Qwen4-35B-A3B is a **hybrid** model with 4 components:

1. **GatedDeltaNet (GDN)**: linear attention with recurrent state (30 layers)
2. **QSA (Qwen Sparse Attention)**: sparse attention with indexer (10 layers, indices 3, 7, ..., 39)
3. **PLE (Per-Layer Embeddings)**: module **inside** GDN layer 1 (layer 2, one-indexed), before the HC
4. **HC (Hyper-Connections)**: 4 residual streams (residual = 4 × hidden = 8192)

## Topology

- 40 layers, pattern `LLLF` × 10 (30 GDN + 10 QSA)
- hidden = 2048, 16 attention heads, 2 KV heads, head_dim = 256
- 256 experts, top-8 active, intermediate = 512, shared expert = 512
- hc_count = 4, hc_lowrank = 256
- indexer_budget = 2048, compress_ratio = 4, indexer_head_dim = 128, 1 KV head in the indexer
- mtp_num_hidden_layers = 1, mtp_depth_max = 3 (depth d, backend default 3, maximum 3 (`--depth`); the reference service uses 2, ASR-001)
- Interleaved mRoPE (mrope_section [11, 11, 10], partial_rotary_factor 0.25)
- max_position_embeddings = 1,048,576 (pack config, rope_type: default)

## Layers

| Type | Count | Indices (0-based) | State |
|---|---|---|---|
| GDN (linear attention) | 30 | all except 3,7,...,39 | 2 slots (4 in the PLE layer) |
| QSA (sparse attention) | 10 | 3, 7, 11, ..., 39 | KV cache + indexer cache (raw_keys + pooled) |
| PLE (inside GDN 1) | 1 | layer 1 (0-based) | dilated conv + n-gram history |

Note: the PLE is a module inside GDN layer 1, not a separate layer. The table does not add up to 41.

## GDN layer cache (2 slots; 4 in the PLE layer)

The GDN layer with the PLE (index 1) has 4 slots; the other 29 have 2:

| Slot | Content | Shape | Description |
|---|---|---|---|
| 0 | GDN conv | (B, 3, 8192) | conv1d state (kernel 4, C_conv = 8192) |
| 1 | GDN recurrent | (B, 32, 128, 128) fp32 | Recurrent state (2 MiB/layer; ~63 MB across the 30 layers) |
| 2 | PLE conv | (B, 9, 8192) | Dilated conv (dilation = ngram_size = 3, 9 positions) |
| 3 | N-gram history | (B, 2) int | N-gram context IDs (token history) |

The PLE layer (inside GDN 1) runs before the HC.

## KV Cache (QSA layers)

- Paged (blocks of N tokens)
- Quantizable (int8, q4_0 with Hadamard rotation)
- Prefix cache: reuse of shared blocks
- **Indexer cache** (QSACache, 3 parts):
  1. KV (quantizable)
  2. full-length `raw_keys` (1 × 128 per token, **not compressed**, positional buffer indexed by `kv.offset`)
  3. `pooled` (compressed 4×, blocks of 4 tokens)
- Selection: top `budget/ratio` complete blocks + incomplete tail
- **Positional invariant**: buffers indexed by `kv.offset`. `trim` only adjusts `pooled_len = min(pooled_len, offset // ratio)`. The incomplete tail is not pooled. Restore recomputes `pooled_len` from the restored KV.
- **Historical failures (mandatory test cases)**:
  1. Append-only fell out of sync with the KV (crash of 2026-08-27)
  2. Sub-prefix restore inherited the donor's `pooled`

## GDN State (Linear Attention)

- 30 layers
- Recurrent state: 32 v heads × 128 × 128 in fp32 ≈ **2 MiB per layer** (≈ 63 MB across the 30 layers)
- conv1d state: kernel 4 per layer
- Per-sequence snapshot/restore (2 slots; 4 in the PLE layer)
- Rollback in MTP: ~126 MB (snapshot + restore) ≈ 0.3 ms at 400 GB/s

## PLE State (layer 2, inside GDN 1)

- `ple_conv_kernel_size` = 4, `conv_dilation` = `ngram_size` = 3
- Conv state: 9 positions ( (4-1) × 3 )
- N-gram history: context ids (slot 3)
- `ngram_size` = 3, `heads_per_ngram` = 8, `split_ngram_parts` = 128
- Hash by multipliers (`_build_layer_multipliers`)
- Snapshot/restore/rollback of the n-gram history (otherwise the lookup uses rejected tokens)

## MTP Head

- `mtp_num_hidden_layers` = 1, `mtp_depth_max` = 3 (depth d, backend default 3, maximum 3 (`--depth`); the reference service uses 2, ASR-001)
- Topology: full DecoderLayer (QSA + MoE + HC) with its own `QSACache`
- Weights: q4/g32
- Own cache: KV + raw_keys + pooled (same as QSA)
- Rollback: snapshot/restore of the MTP head's QSA cache

## PLE + N-gram Table

- Per-layer embeddings — **only in layer 2** (one-indexed)
- N-gram table: base of **10M** entries (pack), sidecar of **12.8 GB** (q4/g32)
- Read from the SSD on demand (mmap or pread)
- Sidecar I/O: performance parameter (`MTPLX_NGRAM_HOT_MB`, `MTPLX_NGRAM_PREFETCH`)
- Pages touched: measured separately (ASR-001)

## Format and quantization

| Tensor | Quantization |
|---|---|
| Routed experts | q4/g64 |
| Shared expert | q8/g64 |
| Router (mlp.gate) | q8/g64 |
| q/k/v/o projections | q8/g64 |
| index_qk_proj | q8/g64 |
| out_proj (GDN) | q8/g64 |
| embed_tokens | q8/g64 |
| lm_head | q8/g64 |
| MTP | q4/g32 |
| n-gram table | q4/g32 |

## HC (Hyper-Connections)

- 4 residual streams (residual = 4 × hidden = 8192)
- `hc_lowrank` = 256
- Affects the whole kernel chain
- Activation memory: 4× hidden per layer
- Formula and tensors: see the reference function in `qwen4_exp.py` (HC block) and the op inventory (TASK-000 item 19)

## MoE

- 256 experts, top-8 active
- `norm_topk_prob=True`
- Shared expert with its own gate
- Router q8/g64

## RoPE

- Interleaved mRoPE: mrope_section [11, 11, 10], partial_rotary_factor 0.25, θ = 1e7
- In pure text: equivalent to plain RoPE
- The indexer has its own RoPE
- Vision (`model-vision.safetensors`, 0.9 GB): encoding **implemented separately** (S10a/S10b) — Accelerate `cblas_sgemm` (encode `1280×800`: `51–65s → ~4.6s`) + batched `prefill_vision` (`21,025 → 1,350 ms`, `15.6×`); S10c (Metal `VisionEncoder::encode`) deferred as low ROI

## Memory

- KV: ~20 KB/token (QSA) + 2.5 KB (raw_keys) + 0.6 KB (pooled) + MTP head ≈ **25.5 KB/token**
- At 262K: ~6.6 GB
- At 1M: ~25.5 GiB (requires q4 KV)
- Weights: ~21 GB
- MTP: ~0.6 GB
- N-gram sidecar: 12.8 GB (lazy access)

## State Snapshot (Prefix Cache + MTP)

For prefix cache and MTP speculative decoding, it is necessary to:
1. **Capture** GDN state (2 slots; 4 in the PLE layer: conv, recurrent, PLE conv, n-gram history) + indexer cache (KV + raw_keys + pooled) + the MTP head's QSA cache
2. **Restore** when rejecting tokens (MTP) or reusing a prefix (recompute pooled_len from the KV)
3. **Rollback** the GDN + PLE state + indexer cache + the MTP head's QSA cache when truncating tokens

## Additional kernels

- GDN: causal conv1d, gated norm, delta rule scan
- QSA: indexer projection, q/k RMSNorm, own RoPE, scoring, block top-k, KV gather
- PLE: n-gram lookup (hash by multipliers), dilated conv, per-layer embeddings
- HC: 4 residual streams
- MoE: gather_qmm, fused

## Reference: MTPLX

- `mtplx/models/qwen4_exp.py` (7,647 lines) — reference implementation
- `mtplx/gdn_capture.py` (3,276 lines) — GDN state-capture verify
- `mtplx/kernels/qwen4_m4_geometry.py` — model geometry
- 184 uses of `metal_kernel` in MTPLX
- Pack: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`

## Acceptance criteria

Verified on `main` (2026-12-21). Evidence: `docs/architecture/llm-homelab-engine-guide.md` (verified optimizations, §2 and §5.6) and `CONTRIBUTING.md` (mandatory gates, §2.1).

- [x] GDN state captured and restored correctly (2 slots; 4 in the PLE layer: conv, recurrent, PLE conv, n-gram history) — `metal_engine` snapshot/restore + R1 resident prefix restore; gates `v11b_fused`, `v14_verify`
- [x] PLE state (dilated conv + n-gram history) captured and restored correctly — included in the prefix cache snapshot/restore (`PREFIX_CACHE=exact`)
- [x] Indexer cache (KV + raw_keys + pooled) captured and restored correctly — gates `idxg_long_mtp`, `idxc_plan`
- [x] MTP head QSA cache captured and restored correctly — gate `v13b_mtp`
- [x] Rollback in the middle of a block of 4 works (positional invariant) — gates `idxc_plan`, `idxj_verify_identity`, `idxk_spec_identity`
- [x] Sub-prefix restore recomputes pooled_len (historical test case) — `restore_prefix_snapshot` (R1, zero-copy, `gpu --lib` 146/146 PASS)
- [x] Prefix cache works with GDN + PLE + QSA state — `PREFIX_CACHE=exact` + `LLMH_PREFIX_CACHE_MAX_MB=6144` (guide §5.1/§5.6)
- [x] MTP rollback works with GDN + PLE + QSA state + MTP head — gates `v15_spec`, `idxk_spec_identity`; S4a batch spec
- [x] Numerical parity against MTPLX (ASR-002 tolerances) — tiers T0/T1/T2 (`engine/crates/gpu/src/harness.rs`)
- [x] Golden tests for GDN state (snapshot/restore/rollback, 2 slots; 4 in the PLE layer) — `v11b_fused`, `v14_verify`
- [x] Golden tests for the indexer cache (snapshot/restore/rollback, including mid-block) — `idxg_long_mtp`, `idxc_plan`, `idxj_verify_identity`, `idxk_spec_identity`
- [x] Golden tests for PLE (dilated conv + n-gram history) — covered by `v13b_mtp`, `v15_spec` (rollback includes PLE state)