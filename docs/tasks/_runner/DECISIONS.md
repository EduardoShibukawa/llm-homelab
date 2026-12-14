# Decisões pendentes para a supervisora (Claude) / owner

A coordenadora automática (Ergo) escala aqui o que não pode decidir: emendas, mudanças em ratchet/limiar/escopo, regressões persistentes. Cada bloco: `## <data> <FATIA> — <título>`, evidência, opções, o que ficou parado. A supervisora responde abaixo do bloco com `**Decisão:** ...`.

## Pendências do owner (revisar ao final da V1)
- Emendas E5 (eps de ruído no lm_head V8a), E6 (rebase lm_head q8 / razão E3 após correção de FMA/WAR), E7/E7.1/E7.2 (V12: batch × decode informativo pelo piso do MLX; paridade por camada com roteamento teacher-forced; critério × MLX ancorado no oráculo).

**Decisão do owner (2026-12-14):** E5 APROVADA (eps 4,0 GB/s no `V8a.qmv_wide_lm_head_m3_gbps`, best 384,657 mantido). E8/E8.1 APROVADAS (perf eps 1,25%; `V13b.mtp_draft_ms` 2,5%; bests mantidos). E8 aplicada também às métricas perf criadas depois, que estavam com eps=0: V12.metal.prefill_tok_s_1k, V12.metal.ttft_1k_s, V15.spec.decode_tok_s_off, V16a.decode_bench.off_tok_s, V16a.decode_bench.thinking_high_tok_s, V16a.startup_s. E6 APROVADA (bests rebaixados mantidos: `V1.qmv_q8_lm_head_gbps` 397,92; `V11b.e3.qmv_wide_q4_m3_over_m1` 0,9767; correção de FMA/WAR mantida). E7/E7.1/E7.2 seguem sem decisão formal do owner; na prática o E7.3 já vale no juiz (métricas batch×decode informativas).
