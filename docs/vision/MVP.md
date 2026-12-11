---
id: VISION-MVP
title: "Visão MVP — Inference Engine Próprio"
type: vision
status: active
layer: "1. Vision & Master Architecture"
updated: 2026-12-10
---

# Visão MVP

## Objetivo
Engine de inferência que roda Qwen4-35B-A3B no Mac com performance básica e correctness.

## Critérios de Sucesso

| Métrica | Meta | Como medir |
|---|---|---|
| tok/s decode (warm, sem thinking) | ≥ 40 | decode_bench (neutro) |
| Paridade numérica (logits) | erro relativo < 1e-2 (bf16), KL < 1e-3, top-1 ≥ 99.5% | dump vs MTPLX (teacher-forced) |
| Greedy decode | idêntico até quase-empates (margem top1−top2 ≥ ε) | comparação token a token |
| Thinking off | 0 reasoning tokens | trace |
| Grade (s2_kv_wal) | não inferioridade vs MTPLX (N ≥ 36, margem δ = 20 pp) | LiveBench matrix |
| Tool-calling | parser 100% golden + não inferioridade (N ≥ 36, margem δ = 20 pp) | LiveBench matrix |
| Startup (cold) | < 30s | health check |
| Memória pico | ≤ MTPLX no protocolo do ASR-001 | ASR-001 |

## Funcionalidades MVP

1. **Carregamento de modelo**: Safetensors (mmap), Qwen4-35B-A3B (pack MTPLX Bare-Speed)
2. **Inferência básica**: forward pass (GDN, QSA, PLE, HC, MoE, attention)
3. **Tokenizer**: tiktoken BPE + encoder de chat (1.165 linhas, golden tests)
4. **Sampling**: temp, top_p, top_k, min_p, pp, rp, seed
5. **Thinking on/off**: reasoning_effort (xhigh/high/low/off)
6. **API OpenAI-compatible**: /v1/chat/completions, /v1/models, /health
7. **Streaming**: SSE (chunked transfer)
8. **KV cache**: básico (sem quantização, contíguo; paged na Fase 3 ou antes, se a TASK-000 item 18 decidir)
9. **Tool-calling**: parsing de tool calls (golden tests)
10. **Paridade numérica**: erro relativo < 1e-2, KL < 1e-3, top-1 ≥ 99.5%

## O que NÃO está no MVP

- MTP speculative decoding
- KV cache quantization
- Expert cache
- Session files
- Continuous batching

- Rope scaling
- min_thinking_tokens (experimental)
- num_experts_per_token (experimental)

## Stack

- **Linguagem**: Zig ou Rust (a decidir na Fase -1)
- **Compute**: Metal (shaders) + linguagem escolhida
- **Model format**: Safetensors (mmap)
- **API**: linguagem escolhida (biblioteca HTTP neutra)

## Fases do MVP

Ver `PLANO_ENGINE.md`, Fases 0–2.