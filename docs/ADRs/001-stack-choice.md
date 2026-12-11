---
id: ADR-001
title: "ADR 001: Escolha de Stack"
type: adr
status: proposed
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-10
---

# ADR 001: Escolha de Stack

## Status
Proposto (corrigido após validação Opus 5.5)

## Contexto
Precisamos escolher a stack para o inference engine. Analisamos:
- MTPLX (fork local, Apache 2.0, kernels Metal otimizados, camada sobre MLX)
- oMLX (open-source, Apache 2.0, sampling nativo, 25k+ stars)
- Strata (MIT, multi-plataforma, KV quantization, expert cache, session files, commits não verificados)
- vLLM (Linux only, não roda no Mac)
- llama.cpp (C++, rápido, Metal kernels, GGUF)
- Rust + Metal (candle, mistral.rs, uzu)
- mlx-c (API C oficial do MLX)
- Zig + Metal (zig-objc para interop ObjC)

## Decisão
- **Runtime**: A decidir após Fase -1 (Spike de decisão) — Zig ou Rust
- **Compute**: Metal (shaders MSL) + linguagem escolhida
- **Base de código**: Rota híbrida (engine próprio sobre mlx-c) OU do zero (a decidir no spike)
- **API**: OpenAI-compatible (linguagem escolhida)
- **Model format**: Safetensors (mmap, zero-copy)
- **Tokenizer**: tiktoken BPE (Qwen4 usa tiktoken) + encoder de chat (814 + 351 = 1.165 linhas de Python → portar para Zig/Rust, com golden tests)
- **Speculative decoding**: MTP head (portar do MTPLX, com rollback de GDN + PLE + QSA + cabeça MTP)
- **KV cache**: Paged (linguagem escolhida), com snapshot de GDN + PLE + QSA + cabeça MTP para prefix cache

## Justificativa

1. **Modelo híbrido**: Qwen4-35B-A3B usa GDN (linear attention) + QSA (sparse attention) + PLE (per-layer embeddings) + HC (hyper-connections) + MoE (256 experts, top-8). Isso exige snapshot/rollback de estado recorrente (GDN, conv, QSA cache) para MTP e prefix cache.
2. **Kernels Metal**: Não são "portáveis" diretamente do MTPLX. Os 184 metal_kernel do MTPLX dependem do layout de buffers e do formato de quantização do MLX. Ao sair do MLX, reescrevemos dispatch, gestão de memória e command buffers.
3. **Rota híbrida (mlx-c)**: Engine próprio (scheduler, KV/GDN state, MTP, API, policy) sobre mlx-c. Permite MVP em semanas e troca de compute depois.
4. **Fase -1 (Spike)**: Medir GEMV 4-bit + dispatch Metal em Zig e Rust contra MLX. Decidir por evidência.
5. **Licença MTPLX**: Apache 2.0 (não proprietário). Portar código é permitido, mas exige manter aviso e NOTICE.

## Consequências

- Positivas: decisão baseada em evidência (spike), rota híbrida permite MVP rápido
- Negativas: mais tempo de decisão (1-1.5 semanas de spike), mais complexidade (mlx-c + kernels próprios)
- Riscos: kernels próprios podem ser 2-5x mais lentos que MLX por meses

## Alternativas consideradas

- **Zig/Rust puro do zero**: máxima performance, mas 20-30 semanas (MVP), IA gera Zig com dificuldade
- **Rust + candle/mistral.rs**: safety, ecossistema ML, IA gera bem, mas FFI para Metal (mesmo custo que Zig)
- **Python + MLX (oMLX)**: rápido, 98 tok/s, mas dependência de Python e MLX
- **mlx-c (rota híbrida)**: engine próprio sobre mlx-c, MVP em semanas, troca compute depois
- **llama.cpp (GGUF)**: máximo suporte de hardware, mas não MLX-native

## Nota sobre linguagem

A decisão final de linguagem (Zig vs Rust) será tomada após a Fase -1 (Spike de decisão), com base em medições reais de GEMV 4-bit + dispatch Metal.

## Regra de rota (decisão)

- mlx-c como padrão para chegar ao MVP.
- Do zero só se mlx-c inviável: falta metal_kernel ou gather_qmm na API C, ou overhead de dispatch > 2×.

## Referências

- MTPLX: /Users/shibuka/Projetos/mtplx (Apache 2.0, kernels Metal, GDN state-capture)
- oMLX: /Users/shibuka/Projetos/omlx (Apache 2.0, sampling nativo)
- mlx-c: API C oficial do MLX
- candle: Rust + Metal backend
- mistral.rs: Rust LLM inference
- uzu: Rust inference para Apple Silicon
- llama.cpp: ggml-metal kernels