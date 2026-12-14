---
id: EMENDA-E6
title: "Emenda E6 — V14: correção de bugs latentes nos kernels compartilhados; rebase de 2 bests (lm_head q8 −0,68%; razão E3 por melhora do denominador)"
date: 2026-12-13
status: APROVADA PELO OWNER em 2026-12-14 (revisão final da V1): bests rebaixados mantidos (lm_head q8 397,92; razão E3 0,9767), correção de FMA/WAR mantida
---

# Emenda E6 — custo medido da correção de FMA/WAR (V14)

## Evidência
Relatório `docs/tasks/_worker_reports/V14.md` (seção "Pré-requisito", worker Antigravity), números antes → depois com código diferente (A/B real da correção):
- Bugs corrigidos (achados na V13b): corrida WAR em `sg_red` e redução do normalizador em `k_sdpa_vector`; `exp`/divisão aproximadas em `qsa_output_gate`; contração FMA implícita em `k_qmv_fast_{q4,q8}` (agora `fp contract(off)` + `fma` explícito na ordem do MLX).
- Ganhos: `V1.qmv_q4_8192x2048_gbps` 278,5 → **290,2**; `V7.qsa_decode_layer_us_kL1k` 131,3 → **129,5**; P2 pior camada 1,08e-3 → **5,34e-4**; decode V11b 65,72 → 65,73 tok/s; B_eff 201,75 → 201,80.
- Custos: `V1.qmv_q8_lm_head_gbps` 400,63 → **397,92 (−0,68%)**, junto ao teto prático de banda do M3 Max (~400 GB/s); `V11b.e3.qmv_wide_q4_m3_over_m1` 0,9784 → **0,9767**, porque o denominador (qmv q4 M=1) ficou ~4% mais rápido — o numerador não piorou; continua ≥ 0,9 (meta E3).

## Decisão
1. A correção dos bugs é obrigatória (a corrida WAR é defeito real; a ordem FMA é a do MLX/oráculo). Seu custo medido é aceito.
2. Rebase na máquina `05f31e0b530b`: `V1.qmv_q8_lm_head_gbps` best = **397,92**; `V11b.e3.qmv_wide_q4_m3_over_m1` best = **0,9767**. Histórico registra o valor anterior e esta emenda. Daqui em diante, nunca pioram.
3. Recomendação (não bloqueante) para fatias futuras: razões cujo denominador é outra métrica rastreada devem ser acompanhadas também pelo numerador absoluto, para não penalizar melhorias no denominador.
4. Vale para o merge. O owner revisa ao final da V1 junto com E5/E7; se rejeitar, os bests anteriores são restaurados e as regressões tratadas sem rebaixamento.
