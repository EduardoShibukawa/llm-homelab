---
id: PRD-005
title: "Speculative KV coding para o KV cache das camadas QSA"
status: proposto (backlog Fase 3)
date: 2026-12-11
owner: Shibuka
---

# PRD-005 — Speculative KV coding

## Ideia
Comprimir o KV cache codificando cada entrada K/V como **resíduo** em relação a uma predição (ex.: token/posição anterior, média do bloco, ou projeção barata), armazenando o resíduo com menos bits. A definição exata da técnica ainda está em aberto: anexar a referência/paper quando houver.

## Contexto do Qwen4-35B-A3B (por que não é prioridade no MVP)
- Só **10 de 40 camadas** têm KV (QSA, GQA 2 cabeças KV × 256). As 30 GDN guardam estado fixo `[32,128,128]` por camada, que não cresce com o contexto.
- KV bf16 ≈ 10 camadas × (K+V) × 2 × 256 × 2 B ≈ **20 KB/token**, o que dá ~40 MB a 2K e ~1,3 GB a 65K tokens.
- O gargalo do decode são os **pesos** (~3 GB lidos/token; J1 §1). O KV é <1% disso até contextos longos.
- Codificação com perda quebra a paridade exata exigida até a S5b (MVP-α).

## Quando faz sentido
Fase 3 (KV paginado/quantizado), com contexto ≥ 32K, quando o indexer QSA (S10) estiver ativo e a memória de KV/raw_keys/pooled passar a pesar (ASR-001: pico ≤ MTPLX em 65.536 tokens).

## Plano proposto
1. **Spike (barato, sem engine):** usar os dumps P3 (e um P4 > 2048 tokens, a capturar) para medir a entropia/previsibilidade de K/V por camada/cabeça: variância do resíduo com cada preditor vs. variância bruta; bits efetivos.
2. **Comparar** contra baselines: KV int8 e fp8 por bloco (g64), e KV bf16 (referência).
3. **Métricas de aceite:** KL vs. MTPLX ≤ 1e-3 e top-1 ≥ 99,5% em P3/P4, memória de KV, custo de encode/decode por token (CPU e Metal), sem regressão de tok/s.
4. **Decisão:** ADR de KV cache (Fase 3) escolhe entre bf16 / int8 / fp8 / speculative coding com base nos números.

## Alternativa de maior impacto em tok/s
O pack já traz a cabeça **MTP** (58 tensores). Speculative decoding com MTP (Fase 5) ataca o gargalo real (banda de pesos) e deve render mais tok/s do que qualquer compressão de KV.
