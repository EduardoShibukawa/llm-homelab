---
id: PRD-006
title: "Hardening de verificação do engine Rust (Kani, Miri, fuzz/proptest) — Lean não adotado"
status: proposto (pós-MVP-α)
date: 2026-12-11
owner: Shibuka
---

# PRD-006 — Hardening de verificação

## Pergunta
Vale usar Lean (provas formais) para os testes do engine Rust?

## Decisão: não adotar Lean agora
- O risco dominante é **numérico/empírico**: reproduzir o comportamento do MLX em bf16 (ordem de redução, `qmm` que desquantiza pesos para bf16, P em bf16 no SDPA steel). A referência é o comportamento de outro programa, verificável só por testes diferenciais com dumps — não por prova matemática.
- Provas sobre ponto flutuante em Lean são caras; exigiriam remodelar o código em Lean (ou Aeneas, ainda pesquisa, sem suporte prático a rayon/mmap/`unsafe`), e o modelo divergiria do código a cada refatoração.
- Nenhuma das falhas reais do MVP (bf16 do `qmm`, P do SDPA, PLE) teria sido evitada por prova formal.
- Reavaliar Lean apenas se quisermos especificação formal do contrato da API/sampler.

## O que adotar (pós-MVP-α, 1–2 dias)

| Área | Ferramenta | Propriedade |
|---|---|---|
| Hash n-gram da PLE (`wrapping_mul`, `rem_euclid`), unpack q4/q8, offsets de experts 3D | **Kani** | Equivalência com implementação de referência simples; sem overflow/panic para entradas limitadas |
| `unsafe` do loader (mmap, safetensors, slices) | **Miri** | Sem UB (testes com safetensors sintéticos pequenos) |
| Parsers: tool-call, pyjson, SSE, detok incremental UTF-8 | **cargo-fuzz** + **proptest** | Sem panic em entrada arbitrária; round-trip render→parse; nunca emite UTF-8 parcial |
| Sampler | **proptest** | `top_k=1` ≡ argmax; massa normalizada; determinismo por seed; penalties monotônicas |
| Forward | Testes diferenciais vs MTPLX (já existentes) | Paridade por bloco e KL/top-1 fim a fim |

## Aceite
- Harnesses Kani rodando em CI local (`cargo kani`) para PLE/dequant, todos verificados.
- `cargo +nightly miri test -p loader` verde.
- Fuzz ≥ 10 min por alvo sem crash; corpus salvo.
- Nenhuma regressão de paridade (S5a/S5b inalteradas).
