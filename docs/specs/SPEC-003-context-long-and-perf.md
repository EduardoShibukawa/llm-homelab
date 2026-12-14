---
id: SPEC-003
title: "SPEC-003: Contexto Longo (32K) e Performance para Alcançar Velocidade do MTPLX"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-14
---

# SPEC-003: Contexto Longo (32K) e Performance para Alcançar Velocidade do MTPLX

## Estado atual (14/12/2026)

- Contexto: 8K com indexer ligado (LONG_CONTEXT=8192, MAX_KV_CAP=8192).
- Decode 8K: 38,61 tok/s (IDXc-fix + otimização). MTPLX: ~97,9 tok/s (oMLX warm) / ~110 tok/s (microbench). Meta stretch: 130 tok/s.
- Prefill 8K: 115,6 s (vs 408 s original, -71,6% total).
- Plano fundido ativo com indexer (PlanConcurrent), bit-exato vs LegacySerial.
- 79 suites ok, ratchet OK.

## Objetivo

1. Subir contexto para 32K (LONG_CONTEXT=32768).
2. Reduzir custo por token para alcançar ~100+ tok/s em decode (paridade com MTPLX).
3. Otimizar memória (MoE) para suportar 32K sem estourar RAM.

## Bloqueios conhecidos

- Memória do MoE (256 experts, top-8) cresce com contexto. "Cortar memória do MoE fica para a trilha de contexto longo" (decisão do owner na V18).
- KV cache de 32K = 4x a memória de 8K.
- k_attn_sparse e k_index_score ainda são gargalo (reduzidos mas não eliminados).

## Etapas propostas

### Etapa A: Otimização de memória do MoE
- Reduzir footprint do MoE (expert caching, evicção de experts não usados).
- Meta: phys_footprint_peak < 2,5 GiB com 8K antes de subir para 32K.

### Etapa B: Subir para 32K
- LONG_CONTEXT = 32768, MAX_KV_CAP = 32768.
- Validar k_attn_sparse com 32K (top_k=512, ratio=4 → 8192 blocos).
- Medir prefill 32K e decode tok/s.

### Etapa C: Performance para paridade MTPLX
- Fusionar k_index_score + k_index_pool (já iniciado).
- Reduzir overhead de dispatch (956 dispatches → menos).
- Avaliar MTP depth 2/3 para ganho de tok/s (stretch 130).
- Medir com protocolo ratchet.

## Conversor HF→pack (opcional, não bloqueante)
- Converter Qwen/Qwen4-35B-A3B (HF) para o formato pack (q4/g64 + q8 misto + MTP + ngram).
- Esforço: 2-4 semanas (Python).
- Não planejado; pack MTPLX já é a conversão otimizada.

## Critérios de sucesso

- cargo test --workspace verde
- ratchet.py check OK
- Decode >= 95 tok/s (paridade MTPLX) em 1K/8K
- Prefill 32K sem NaN, texto coerente
- phys_footprint_peak dentro do orçamento
EOF