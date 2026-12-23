---
id: ASR-002
title: "ASR-002: Numerical Correctness"
type: asr
status: approved
layer: "3. Architecturally Significant Requirements (ASRs)"
updated: 2026-12-10
---

# ASR-002: Numerical Correctness

## Reference

- **Primary**: MTPLX (`qwen4_exp.py` with fusions off, flags listed in TASK-000 item 2)
- Never compare with the original bf16 checkpoint (quantization noise is orders of magnitude larger than the tolerances)
- **Secondary**: HF `qwen4_moe` layer by layer (dequantized weights, input captured from the dump) — not the whole model in bf16 (~70 GB, does not fit)
- **mlx-lm**: only for `qwen3_5`/`qwen3_next` blocks (it has no Qwen4)

## Tolerances (corrected)

### Per layer
- Relative error ‖Δ‖/‖ref‖ < 1e-2 (bf16)
- Input: teacher-forced from the reference

### Logits
- KL(ref‖engine) < 1e-3 per token
- Top-1 agreement ≥ 99.5% under teacher forcing

### Greedy decode
- Identical up to the first position where the reference's top1−top2 margin is < ε
- Divergence is counted only outside near-ties
- "Bit-exact" applies only to the engine itself: MTP × AR on the same path and run-to-run determinism
- Tolerance for divergence due to reduction order: removed (bit-exact is on the same path, so there is no divergence to tolerate)

### Tokenizer
- Golden tests: encode/decode byte by byte against Python
- Generated automatically from hundreds of conversations

### Chat encoder
- Golden tests: output byte by byte against Python (814 + 351 = 1,165 lines)
- Includes the tool call parser
- Reasoning levels: xhigh, high, low, off (not medium)

### GDN state
- Snapshot/restore/rollback: state parity after accepting/rejecting tokens
- Golden tests for GDN state (2 slots; 4 in the PLE layer: conv, recurrent, PLE conv, n-gram history)

### PLE state
- Snapshot/restore/rollback: dilated conv (9 positions) + n-gram history
- Golden tests for PLE (dilated conv + n-gram history)

### QSA state (indexer cache)
- Snapshot/restore/rollback: KV + raw_keys + pooled (positional invariant)
- Golden tests for QSA (including mid-block, sub-prefix restore)

### MTP head state
- Snapshot/restore/rollback: its own QSACache
- Golden tests for the MTP head

### Speculative decoding (MTP)
- For greedy: bit-exact MTP × AR on the same path
- For sampling: rejection sampling preserves the distribution (not "identical output")


## How to measure

1. Teacher-forced dump per layer (reference: MTPLX)
2. Compare relative error per layer
3. Compare KL and top-1 of the logits
4. Greedy decode on N fixed prompts, compare token by token (with near-ties)
5. Golden tests for the tokenizer and encoder (generated from Python)
6. Golden tests for GDN, PLE, QSA and MTP head state (snapshot/restore/rollback)

## Benchmark configuration

- Fixed context
- On AC power
- No other server running
- Memory measured with a defined context (ASR-001)