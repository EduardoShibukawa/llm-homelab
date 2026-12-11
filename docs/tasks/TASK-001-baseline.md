---
id: TASK-001
title: "TASK-001: Baseline (Fase 0)"
type: task
status: active
layer: "6. Tasks & Execution Tracking"
updated: 2026-12-10
---

# TASK-001: Baseline (Fase 0) — Épico

## Objetivo
Carregar modelo Qwen4-35B-A3B, fazer inferência básica, medir tok/s.

## Pré-requisito
- Fase -1 (Spike de decisão) concluída
- Linguagem decidida: **Rust** (ADR-002)
- Rota decidida (mlx-c ou do zero) — **pré-requisito da sub-tarefa 5 (forward), não do épico** (scaffold/loader/tokenizer podem começar em paralelo; ver TASK-002 C1)
- TASK-000 (Harness de referência) concluída
- Checkpoint-alvo: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed` (pack MTPLX, q4/g64 com q8 misto)

## Sub-tarefas

1. [ ] Setup do projeto (Rust, ADR-002) — **delegado → TASK-002**
2. [ ] Carregar Safetensors (mmap, parse header) + PLE/n-gram sidecar — **delegado → TASK-002**
3. [ ] Implementar tokenizer (tiktoken BPE, golden tests contra Python) — **delegado → TASK-002**
4. [ ] Implementar encoder de chat (Qwen4ChatEncoder; parser de saída fora da 0.1) + golden tests — **delegado → TASK-002**
5. [ ] Implementar forward pass básico (GDN, QSA, PLE, HC, MoE, attention) — requer rota decidida
6. [ ] Implementar sampling básico (temp, top_p)
7. [ ] Implementar API HTTP (OpenAI-compatible)
8. [ ] Implementar streaming (SSE)
9. [ ] Medir tok/s (baseline)
10. [ ] Verificar paridade numérica (logits, greedy decode)
11. [ ] Documentar resultados

## Critérios de aceite

- [ ] Modelo carrega sem erro
- [ ] Inferência gera texto coerente
- [ ] /health retorna ok
- [ ] /v1/chat/completions funciona (sem streaming)
- [ ] /v1/chat/completions funciona (com streaming)
- [ ] Paridade numérica: erro relativo < 1e-2 (bf16) por camada, KL < 1e-3, top-1 ≥ 99.5%
- [ ] Greedy decode: idêntico até quase-empates (com margem top1−top2 ≥ ε)
- [ ] Tokenizer golden tests: encode/decode byte a byte contra Python
- [ ] Encoder de chat golden tests: output byte a byte contra Python
- [ ] End-to-end de uma conversa com tool call por curl funciona
- [ ] Medir e registrar tok/s no decode_bench (não gate)
- [ ] Especificação de I/O do sidecar n-gram (mmap × pread, prefetch) — **parcial → TASK-002 item 2**

## Referências

- MTPLX: /Users/shibuka/Projetos/mtplx (Apache 2.0, referência nº 1 para Qwen4)
- MTPLX pack: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`
- MTPLX modelo: `mtplx/models/qwen4_exp.py` (7.647 linhas)
- MTPLX gdn_capture: `mtplx/gdn_capture.py` (3.276 linhas)
- MTPLX geometry: `mtplx/kernels/qwen4_m4_geometry.py`
- oMLX: /Users/shibuka/Projetos/omlx (Apache 2.0, sampling, thinking) — blocos reutilizados
- llama.cpp: ggml-metal kernels (referência Metal)
- tiktoken: https://github.com/openai/tiktoken
- xgrammar: constrained decoding para tool calls
- HF transformers: qwen4_moe (camada a camada, só sanidade qualitativa; **não** referência de gate — pack quantizado diverge do bf16, ver TASK-002 C4/review)