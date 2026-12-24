# Prefill — vertical slice (extensible)

## Goal
Allow swapping the prefill strategy (chunking, kernel lane, pipeline) without breaking decode/spec/MTP.

## Slice
- Input: ids/prompt, engine state.
- Output: logits + KV/GDN/PLE state ready for decode.
- Owner: `engine/crates/gpu/src/prefill.rs` + orchestration in `metal_engine.rs`.

## Strategies (Strategy pattern)
- `PrefillChunkStrategy`: Fixed / Adaptive (picks the chunk by remaining+cap).
- `GdnScanStrategy`: Off/L4/L8/L16 (enum already exists).
- Future: `PrefillKernelLane` (moe bf16 on/off, pipe on/off), `PrefixCacheStrategy` (none/1-slot).

## Rule
- Strategy selected by config/env at startup (no env reads in the hot path).
- Every change behind a toggle + before/after benchmark + G-ident/G-pack.

## Applied
- `GdnScanStrategy` (Off/L4/L8/L16) — used in `prefill.rs` `refresh_flags()`.
- `PrefillChunkStrategy` (Fixed) — used in `metal_engine.rs` `next_chunk_rows()`.
- `PrefillPipeStrategy` (On/Off) — used in `metal_engine.rs` pipeline decision.
All selected by config/env (OnceLock), with no direct reads in the compute hot path.

## Extension points (next)
- `PrefillKernelLane` (moe bf16, dense lane) as a Strategy.
- `PrefixCacheStrategy` (none/1-slot) at the server/engine boundary.
- `ModelProfile` already exists in the server (ARQ9a) for multiple models.
