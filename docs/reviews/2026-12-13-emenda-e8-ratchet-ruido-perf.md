---
id: EMENDA-E8
title: "Emenda E8 — tolerância de deriva da máquina para métricas de desempenho do ratchet, calibrada por A/B de código idêntico"
date: 2026-12-13
status: APROVADA PELO OWNER em 2026-12-14 (revisão final da V1); regra aplicada também às métricas perf criadas depois (V12, V15, V16a), que estavam com eps=0
---

# Emenda E8 — deriva de máquina em métricas de desempenho

## Evidência (A/B alternado, mesma sessão, lockf, release, AC — 12-13 ~16:30)
OLD = commit `961cf07` (V11b PASS, antes de qualquer mudança da V14 nos kernels); NEW = árvore atual. Ordem OLD→NEW→OLD→NEW:

| métrica | best | OLD#1 / OLD#2 | NEW#1 / NEW#2 |
|---|---|---|---|
| V1.qmv_q8_lm_head_gbps | 397,92 | 396,48 / 395,40 | 395,38 / 396,02 |
| V7.qsa_decode_layer_us_kL1k | 131,31 | 132,13 / 132,65 | 132,94 / 132,69 |
| V9.metal.decode_tok_s | 65,72 | 65,57 / 65,39 | 64,94 / 64,79 |
| V11b.metal.beff_gbps | 201,75 | 201,31 / 200,75 | 199,35 / 198,91 |
| V1.qmv_q4_8192x2048_gbps | 278,50 | 281,89 / 299,47 | 269,85 / 270,74 |

O **mesmo código** (OLD) já não reproduz os bests de q8 (−0,6%) e V7 (+1,02%) depois de >24 h de carga contínua de GPU: deriva de máquina, não regressão. Com `eps=0`, isso bloquearia toda fatia futura (ver também E5).

## Decisão
1. Métricas com `kind_class = perf` passam a ter `eps = max(eps atual, 0,0125 × best)` na máquina `05f31e0b530b` (1,25%: deriva máxima medida com código idêntico = 1,02%, mais margem). Métricas de corretude (`kind_class = correctness`) continuam com `eps = 0`. Bests não mudam.
2. Regressões maiores que 1,25% continuam bloqueando. Em particular, o A/B mostra que a V14 tem **custo real** (NEW < OLD de forma consistente): q4 −4% a −10%, decode −0,9%, B_eff −0,9% → a V14 volta para correção (recuperar desempenho mantendo a correção da corrida WAR).
3. Qualquer outra suspeita de deriva segue o mesmo protocolo: A/B alternado de código idêntico antes de qualquer emenda.
4. Correção de classificação: métricas de tempo/vazão que estavam marcadas como `correctness` por engano (ex.: `V7.qsa_decode_layer_us_kL1k`, a razão de vazão `V11b.e3.qmv_wide_q4_m3_over_m1`) foram reclassificadas como `perf` pelo nome (`_us`, `_ms`, `tok_s`, `gbps`, `ttft`, `startup`, `rss`, razões de vazão) e recebem o mesmo eps.

## E8.1 — `V13b.mtp_draft_ms` (12-13 18:50)
O juiz da V14 bloqueou só por `V13b.mtp_draft_ms` = 2,2716 ms (best 2,2352; eps E8 até 2,2631). A/B alternado de código idêntico (OLD = `0bde03f`, commit do PASS da V13b; NEW = árvore atual), lockf, release, AC: OLD 2,2535 / 2,2731 / 2,2758 ms; NEW 2,2601 / 2,2702 / 2,2791 ms. O próprio código da V13b fica até **1,82%** acima do best: deriva de máquina numa métrica curta (~2 ms), sem custo da V14. Decisão: para `V13b.mtp_draft_ms`, `eps = 2,5% do best` (deriva medida 1,82% + margem). Best inalterado.
