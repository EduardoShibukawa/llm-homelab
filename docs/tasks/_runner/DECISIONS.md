# Decisões pendentes para a supervisora (Claude) / owner

A coordenadora automática (Ergo) escala aqui o que não pode decidir: emendas, mudanças em ratchet/limiar/escopo, regressões persistentes. Cada bloco: `## <data> <FATIA> — <título>`, evidência, opções, o que ficou parado. A supervisora responde abaixo do bloco com `**Decisão:** ...`.

## 2026-12-14 V18 — pico de memória do chunk 1024

A V17 trocou o chunk do prefill de 512 para 1024 e o `peak_phys_gb` do servidor subiu de 2,2207 para 2,282 GB (+2,8%). A V18 cortou o desperdício (scratch de 2-pass do QSA de 2048 para 64 MiB, capacidade `min(rows, chunk)`, pool da arena em 1,5×) e o pico caiu de 2634 para 2337 MB no protocolo do gate. O que sobra é estrutural: o workspace em 1024 linhas usa 700,59 MiB contra ~350 em 512. Três políticas de pool foram testadas e ficaram piores; o aliasing de ~55 MiB saiu idêntico em correção mas subiu o pico em 42 MB, e foi revertido.

**Decisão do owner (2026-12-14):** aceitar **2,282 GB** como novo best de `V16a.peak_phys_gb` (troca medida: −8,9% de TTFT, +1% de decode off, +2,8% de pico). Reduzir o workspace do MoE fica como opção para a trilha de contexto longo (T-IDX), não como pré-requisito.

## Pendências do owner (revisar ao final da V1)
- Emendas E5 (eps de ruído no lm_head V8a), E6 (rebase lm_head q8 / razão E3 após correção de FMA/WAR), E7/E7.1/E7.2 (V12: batch × decode informativo pelo piso do MLX; paridade por camada com roteamento teacher-forced; critério × MLX ancorado no oráculo).

**Decisão do owner (2026-12-14):** E5 APROVADA (eps 4,0 GB/s no `V8a.qmv_wide_lm_head_m3_gbps`, best 384,657 mantido). E8/E8.1 APROVADAS (perf eps 1,25%; `V13b.mtp_draft_ms` 2,5%; bests mantidos). E8 aplicada também às métricas perf criadas depois, que estavam com eps=0: V12.metal.prefill_tok_s_1k, V12.metal.ttft_1k_s, V15.spec.decode_tok_s_off, V16a.decode_bench.off_tok_s, V16a.decode_bench.thinking_high_tok_s, V16a.startup_s. E6 APROVADA (bests rebaixados mantidos: `V1.qmv_q8_lm_head_gbps` 397,92; `V11b.e3.qmv_wide_q4_m3_over_m1` 0,9767; correção de FMA/WAR mantida). E7, E7.1, E7.2 e E7.3 APROVADAS pelo owner em 2026-12-14: métricas `V12.batch_vs_decode_*_over_mlx_floor` ficam informativas (não bloqueiam); a paridade do prefill em lote continua provada por teacher-forced nas 40 camadas (× CPU ≤ 2e-3; × MLX ≤ 1e-2 ou a regra da E7.2 nas camadas sem `topk_idx` do MLX) e pelo P3 E1 em lote; prefill 1K ≥ 600 tok/s mantido. Nenhuma pendência de emenda em aberto.
