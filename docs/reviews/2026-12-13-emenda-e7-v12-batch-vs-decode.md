---
id: EMENDA-E7
title: "Emenda E7 — V12: critérios 'prefill em lote × prefill por decode' recalibrados pelo piso medido do MLX (mesmo fenômeno da E1)"
date: 2026-12-13
status: aprovada pela coordenadora; PENDENTE de revisão do owner
---

# Emenda E7 — V12 batched × token-a-token

## Evidência
`docs/tasks/TASK-003-artifacts/compare_V12_mlx_floor.json` (worker V12#2), **reproduzido de forma independente pelo juiz#2** (MiniMax M3.1, `docs/tasks/_judge_reports/V12.md` §2.6): MTPLX/MLX 0.32.2, mesmo pack, P3, 156 tokens, prefill em lote × token a token:
- logits do último token: rel_l2 **0,364** (top-1 igual); hidden: **0,315**; pior estado (GDN/KV): **0,216**; mesmo a camada 0 já fica em 4,6e-3/7,1e-3 (> 1e-3).
- Nosso engine: logits 0,339; pior estado 0,259 (camada 32 GDN).
- O próprio MLX está 20–200× acima dos limites do plano (1e-2 logits/hidden; 1e-3 estado). A causa é a mesma da E1: dois caminhos com ordem de soma diferente (qmm em lote × qmv por linha) alimentam um MoE roteado em BF16 e GDN recorrente, e a divergência se amplifica caoticamente ao longo da sequência.

## Decisão
1. Os critérios do plano §V12 "logits batched × decode `rel_l2 ≤ 1e-2`" e "estado GDN/KV batched × decode `rel_l2 ≤ 1e-3`" passam a ser **métricas informativas**, comparadas ao piso do MLX: `V12.batch_vs_decode_logits_over_mlx_floor` e `V12.batch_vs_decode_state_over_mlx_floor` (direction min, ratchet; hoje ~0,93 e ~1,20). Não bloqueiam a V12.
2. A paridade do caminho em lote é provada por:
   a. T0/T1 de cada kernel de prefill contra o oráculo CPU (já OK);
   b. **paridade por camada teacher-forced** (critério do plano, limiares de bloco) em **todas as 40 camadas** — continua obrigatória;
   c. **P3 com prefill em lote no piso E1** (KL elegível médio e top-1 médio sobre as posições do P3, mesmos limiares da E1 usados na V9) — obrigatório, medido em todas as posições, não só no último token.
3. Desempenho: **prefill 1K ≥ 600 tok/s** permanece (hoje 419,9).
4. **Owner:** revisar quando possível.
