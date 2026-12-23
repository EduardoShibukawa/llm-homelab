---
id: VISION-MVP
title: "MVP Vision — Our Own Inference Engine"
type: vision
status: active
layer: "1. Vision & Master Architecture"
updated: 2026-12-10
---

# MVP Vision

## Goal
An inference engine that runs Qwen4-35B-A3B on the Mac with basic performance and correctness.

## Success Criteria

| Metric | Target | How to measure |
|---|---|---|
| Decode tok/s (warm, no thinking) | ≥ 40 | decode_bench (neutral) |
| Numerical parity (logits) | relative error < 1e-2 (bf16), KL < 1e-3, top-1 ≥ 99.5% | dump vs MTPLX (teacher-forced) |
| Greedy decode | identical up to near-ties (top1−top2 margin ≥ ε) | token-by-token comparison |
| Thinking off | 0 reasoning tokens | trace |
| Grade (s2_kv_wal) | non-inferiority vs MTPLX (N ≥ 36, margin δ = 20 pp) | LiveBench matrix |
| Tool-calling | parser 100% golden + non-inferiority (N ≥ 36, margin δ = 20 pp) | LiveBench matrix |
| Startup (cold) | < 30s | health check |
| Peak memory | ≤ MTPLX under the ASR-001 protocol | ASR-001 |

## MVP Features

1. **Model loading**: Safetensors (mmap), Qwen4-35B-A3B (MTPLX Bare-Speed pack)
2. **Basic inference**: forward pass (GDN, QSA, PLE, HC, MoE, attention)
3. **Tokenizer**: tiktoken BPE + chat encoder (1,165 lines, golden tests)
4. **Sampling**: temp, top_p, top_k, min_p, pp, rp, seed
5. **Thinking on/off**: reasoning_effort (xhigh/high/low/off)
6. **OpenAI-compatible API**: /v1/chat/completions, /v1/models, /health
7. **Streaming**: SSE (chunked transfer)
8. **KV cache**: basic (no quantization, contiguous; paged in Phase 3, or earlier if TASK-000 item 18 decides so)
9. **Tool-calling**: tool call parsing (golden tests)
10. **Numerical parity**: relative error < 1e-2, KL < 1e-3, top-1 ≥ 99.5%

## Not in the MVP

- MTP speculative decoding
- KV cache quantization
- Expert cache
- Session files
- Continuous batching

- Rope scaling
- min_thinking_tokens (experimental)
- num_experts_per_token (experimental)

## Stack

- **Language**: Zig or Rust (to be decided in Phase -1)
- **Compute**: Metal (shaders) + the chosen language
- **Model format**: Safetensors (mmap)
- **API**: the chosen language (neutral HTTP library)

## MVP Phases

See `PLANO_ENGINE.md`, Phases 0–2.
