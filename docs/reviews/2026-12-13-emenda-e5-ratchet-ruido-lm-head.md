---
id: EMENDA-E5
title: "Emenda E5 — tolerância de ruído (eps) para V8a.qmv_wide_lm_head_m3_gbps, calibrada por A/B com código idêntico"
date: 2026-12-13
status: aprovada pela coordenadora (diretriz do owner: métricas calibradas pelo piso de ruído; ratchet nunca piora)
---

# Emenda E5 — ruído de máquina no lm_head da V8a

## Evidência
- Best da máquina `05f31e0b530b`: **384,657 GB/s** (medido na V8a, 12-12 ~17h, `eps=0`).
- Em 12-13 06:56 o ratchet bloqueou o PASS da V11b (juiz Nemotron aprovou: decode 65,72 tok/s, B_eff 201,75 GB/s, E3 0,978) por `V8a.qmv_wide_lm_head_m3_gbps` = 380,7.
- Remedições da coordenadora sob `lockf`, release, AC, com o código da V11b: **381,6 / 381,8 / 381,7 GB/s**.
- **A/B com código idêntico:** worktree no commit `d3c2e12` (V11a PASS; o caminho medido pelo teste V8a — `k_qmv_wide.{metal,rs}`, `backend/recorder.rs`, `tests/v8a_qmv_wide.rs` — não mudou entre `d3c2e12` e `190ebae`): **380,5 / 382,1 GB/s**.
- Conclusão: a queda de ~0,8% é deriva da máquina (térmica/carga após horas de GPU com workers paralelos), não do código. A métrica não é reprodutível dentro de `eps=0` entre sessões.
- Observação: `V7.qsa_decode_layer_us_kL1k` mostrou deriva semelhante (+0,7%) e voltou ao best numa remedição — o mesmo fenômeno.

## Decisão
1. `V8a.qmv_wide_lm_head_m3_gbps`: **`eps = 4,0 GB/s`** (~1,0% do best) em `docs/benchmarks/ratchet.json`. O **best permanece 384,657** (não é rebaixado); só regressões maiores que 1% bloqueiam.
2. Nenhuma outra métrica muda. Se outra métrica de desempenho bloquear por deriva, o procedimento é o mesmo: A/B com código idêntico; só com essa evidência uma emenda pode dar `eps` calibrado.
3. **V11b:** aprovada pelo juiz e liberada pelo ratchet com E5.
