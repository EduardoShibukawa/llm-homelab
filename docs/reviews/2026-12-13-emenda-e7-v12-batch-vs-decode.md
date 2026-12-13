---
id: EMENDA-E7
title: "Emenda E7 — V12: critérios 'prefill em lote × prefill por decode' recalibrados pelo piso medido do MLX (mesmo fenômeno da E1)"
date: 2026-12-13
status: aprovada pela coordenadora (autoridade delegada pelo owner); revisão do owner ao final da V1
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

## E7.1 — paridade por camada com roteamento MoE teacher-forced (12-13, coordenadora)
Evidência do worker V12 (Antigravity): nenhuma falha de kernel (qmm/gather/moe/gdn sub-blocos bit-exatos com entrada exata). As 4 camadas que falhavam (14, 22, 25, 32 no P3) divergem só por **1–4 de 156 empates de fronteira no roteamento MoE BF16**, disparados por (i) `exp` CR × `exp` nativo do Metal no `compute_g` (L22: o próprio oráculo CPU fica a 1,145e-2 do MLX) e (ii) `f32::exp` do oráculo CPU (libm do macOS) com erro de 1 ULP em 43/4992 entradas, enquanto o `gdn_exp_df` da GPU é CR bit-exato contra f64. Com `exp` nativo, as 40 passam × MLX, mas 12 falham × CPU e o P3 E1 cai para top-1 0,859; com `exp` CR, o P3 E1 em lote **passa** (KL eleg. 0,1039 ≤ 0,2129; top-1 0,9195 ≥ 0,8926).
Decisão:
1. `v12_layer_parity` valida as 40 camadas com **roteamento MoE teacher-forced** (índices do oráculo, `forward_with_moe_indices`, como S5a/E1), nos limiares de bloco do plano (× CPU ≤ 2e-3; × MLX ≤ 1e-2), sem relaxar nada.
2. A versão com roteamento próprio fica como diagnóstico **informativo** no artefato, reportando por camada o número de tokens com troca de roteamento e o rel_l2 dos sub-blocos sem troca (que devem ficar ≤ 2e-3).
3. Manter `KERNEL_COMPUTE_G_PRECISE` (CR): a GPU fica mais exata que o oráculo libm, o que a diretriz do owner permite ("melhor que o MLX, que bom"), e é o que fecha o P3 E1.

## E7.2 — camadas sem `topk_idx` do MLX no dump (12-13, coordenadora)
O dump P3 só salva `layer_XX_prefill_moe_topk_idx.npy` nas camadas 0, 1, 2, 3, 4, 7 e 39; nas demais, a saída MLX usa roteamento próprio (exp nativo). Na L22: cpu_vs_mlx = 1,1450e-2, gpu_vs_mlx = 1,1449e-2 (GPU tão próxima do MLX quanto o oráculo aprovado).
Decisão: nas camadas sem `topk_idx` do MLX, o critério × MLX passa a ser `gpu_vs_mlx ≤ max(1e-2, 1,01 × cpu_vs_mlx)` (a GPU não pode ficar mais longe do MLX do que o oráculo CPU, com 1% de margem de arredondamento); o critério × CPU (≤ 2e-3, roteamento teacher-forced) continua obrigatório em todas as 40. Nas camadas com `topk_idx` salvo, o × MLX continua ≤ 1e-2 literal. Mesmo princípio do cross-regime da V9.

## E7.3 — métricas informativas não bloqueiam (12-13 19:40)
As métricas `V12.batch_vs_decode_*_over_mlx_floor` são caóticas por construção (empates MoE BF16 entre dois caminhos de aritmética diferente): após a V14 restaurar os kernels rápidos de decode, a de estado foi de 1,20 para 1,52 sem mudança no prefill. Conforme a decisão 1 da E7 ("não bloqueiam a V12"), elas recebem `informational: true` no `ratchet.json`; o `ratchet.py` as reporta mas não as conta como REGRESSION. Bloqueia apenas a paridade teacher-forced por camada e o P3 E1.
