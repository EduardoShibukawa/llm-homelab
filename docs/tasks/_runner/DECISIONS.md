# Decisões pendentes para a supervisora (Claude) / owner

A coordenadora automática (Ergo) escala aqui o que não pode decidir: emendas, mudanças em ratchet/limiar/escopo, regressões persistentes. Cada bloco: `## <data> <FATIA> — <título>`, evidência, opções, o que ficou parado. A supervisora responde abaixo do bloco com `**Decisão:** ...`.

## 2026-12-14 V18 — pico de memória do chunk 1024

A V17 trocou o chunk do prefill de 512 para 1024 e o `peak_phys_gb` do servidor subiu de 2,2207 para 2,282 GB (+2,8%). A V18 cortou o desperdício (scratch de 2-pass do QSA de 2048 para 64 MiB, capacidade `min(rows, chunk)`, pool da arena em 1,5×) e o pico caiu de 2634 para 2337 MB no protocolo do gate. O que sobra é estrutural: o workspace em 1024 linhas usa 700,59 MiB contra ~350 em 512. Três políticas de pool foram testadas e ficaram piores; o aliasing de ~55 MiB saiu idêntico em correção mas subiu o pico em 42 MB, e foi revertido.

**Decisão do owner (2026-12-14):** aceitar **2,282 GB** como novo best de `V16a.peak_phys_gb` (troca medida: −8,9% de TTFT, +1% de decode off, +2,8% de pico). Reduzir o workspace do MoE fica como opção para a trilha de contexto longo (T-IDX), não como pré-requisito.

## Pendências do owner (revisar ao final da V1)
- Emendas E5 (eps de ruído no lm_head V8a), E6 (rebase lm_head q8 / razão E3 após correção de FMA/WAR), E7/E7.1/E7.2 (V12: batch × decode informativo pelo piso do MLX; paridade por camada com roteamento teacher-forced; critério × MLX ancorado no oráculo).

**Decisão do owner (2026-12-14):** E5 APROVADA (eps 4,0 GB/s no `V8a.qmv_wide_lm_head_m3_gbps`, best 384,657 mantido). E8/E8.1 APROVADAS (perf eps 1,25%; `V13b.mtp_draft_ms` 2,5%; bests mantidos). E8 aplicada também às métricas perf criadas depois, que estavam com eps=0: V12.metal.prefill_tok_s_1k, V12.metal.ttft_1k_s, V15.spec.decode_tok_s_off, V16a.decode_bench.off_tok_s, V16a.decode_bench.thinking_high_tok_s, V16a.startup_s. E6 APROVADA (bests rebaixados mantidos: `V1.qmv_q8_lm_head_gbps` 397,92; `V11b.e3.qmv_wide_q4_m3_over_m1` 0,9767; correção de FMA/WAR mantida). E7, E7.1, E7.2 e E7.3 APROVADAS pelo owner em 2026-12-14: métricas `V12.batch_vs_decode_*_over_mlx_floor` ficam informativas (não bloqueiam); a paridade do prefill em lote continua provada por teacher-forced nas 40 camadas (× CPU ≤ 2e-3; × MLX ≤ 1e-2 ou a regra da E7.2 nas camadas sem `topk_idx` do MLX) e pelo P3 E1 em lote; prefill 1K ≥ 600 tok/s mantido. Nenhuma pendência de emenda em aberto.

## 2026-12-14 IDXf — juiz FAIL na rodada de correção (Codex)

Evidência: `docs/tasks/_judge_reports/IDXf.md` (VERDICT: FAIL). Worker: Codex (Orca, dispatch ctx_e7515f608eab). Juiz: MiniMax (manual).

Bloqueios de performance não atingidos:
- dispatches/token = 946 (meta <500). Tentativas de fusão profunda (486) quebram paridade (rel_l2 6,081e-2 > 2e-2); piso validado = 946.
- decode 1K = 95,94 tok/s (meta 100). decode 8K = 47,52 tok/s (meta 95/100).
- MTP desligado em 8K/32K (fallback AR). Cache denso da cabeça MTP limitado a 2048; portar indexer para MTP/verify não feito.
- ratchet FAIL: V9.metal.peak_rss_gb (0,282 vs 0,265 GB) e V9.metal.startup_s (0,058 vs 0,051 s).

Gates que passam: idxb_sparse (3,633e-3), idxc_plan (946, bit-exato), cargo test --workspace (79 suítes), V9 E2E (66,72 tok/s). Otimizações k_index (score BF16, sparse 2-pass, topk REG_CAP 8→32) mantêm paridade.

Opções:
1. Aceitar o piso documentado (946 dispatches, 95,94 tok/s em 1K, MTP só em 1K) e fechar IDXf como "floor measured", avançando para próxima fatia.
2. Dividir IDXf em fatias menores: (a) fusão MoE/HC com paridade, (b) portar indexer para cabeça MTP + verify esparso, (c) otimizar RSS/startup.
3. Reverter as mudanças da rodada de correção (git checkout dos 6 arquivos) e voltar ao checkpoint dd5c278, mantendo apenas as otimizações k_index.

O que ficou parado: trabalho de performance não commitado (6 arquivos modificados + benchmark + relatório). Ratchet não atualizado. Aguarda decisão do owner.

## 2026-12-15 T-IDX — re-baseline de V9.metal.peak_rss_gb / V9.metal.startup_s (supervisora Opus)

Evidência: `docs/tasks/_worker_reports/IDXf-ratchet.md`. A/B: dd5c278 (antes da IDXf) já reprova (RSS 0,280 GB, startup 0,067 s); a IDXf soma ~1–2 MB. Causa: o best (0,265 GB / 0,0514 s) foi medido em ea78da7, antes do DecodePlan da V11a/V11b (2052→896 dispatches, decode 51→65,7 tok/s). O `bench_V9.json` não era regenerado desde então, por isso o check ficou "OK" por engano. O startup é muito ruidoso (0,049–0,081 s na mesma tomada) contra eps de 0,00064 s.

Opções: (1) re-baseline para os valores medidos no checkpoint, como no precedente V18 (recomendado); (2) fatia de memória/startup sobre o DecodePlan (ganho esperado pequeno, risco de paridade); (3) reverter a V11b (não recomendado).

Enquanto isso: as fatias IDXg/IDXh/IDXi são gateadas por "sem regressão nova" nessas duas métricas (RSS ≤ 0,284 GB, startup mediana ≤ 0,081 s); todas as outras seguem bloqueando normalmente. `ratchet.json` não foi alterado.

## 2026-12-15 IDXh — meta "dispatches/token < 500" (supervisora Opus)

Evidência: `docs/tasks/_worker_reports/IDXh.md` (Rodada 2). Produção passou de 946 para 736 dispatches, com rel_l2 2,865e-7 e −1,84% de tempo de parede no A/B alternado N=5 in-process (15.038 → 14.761 µs/token). As duas fusões restantes (QSA prep-all; QMV Q8+HC write) divergem do serial por 1 arredondamento f32→bf16 num único elemento (camadas 8 e 15). Contra o oráculo f64 o erro absoluto é praticamente igual (num caso o fundido fica até mais perto). A recorrência caótica amplifica esse 1 ULP para rel_l2 ~3e-2 no fim do replay (mesmo fenômeno da E1). Mesmo com as duas, o plano fica em 606; < 500 exige fusões novas. Ganho medido ≈ 1,3 µs por dispatch removido, então chegar a < 500 renderia ~2% de decode.

Opções: (1) rebaixar "< 500" a informativo e medir a trilha por tok/s (recomendado); (2) emenda trocando o gate rel_l2 fim-a-fim do idxc_plan por um gate teacher-forced por camada contra f64 (fundido não mais longe do oráculo que o serial), liberando 606 e fusões futuras; (3) manter < 500 como bloqueante (exige novas fusões, ganho ~2%).

## 2026-12-15 IDXj — profundidade MTP adaptativa e V15.spec.tokens_per_step (supervisora Opus)

A IDXj adicionou um controlador adaptativo (padrão ligado; `LLMH_MTP_ADAPTIVE=0` desliga) que escolhe k ∈ {1,2} por passo pelo aceite e custo medidos. A saída greedy não muda. Com ele, `V15.spec.tokens_per_step_off` cai de 2,23 para 1,90 por construção (passos com k=1), enquanto `decode_tok_s_off` sobe de 98,9 para 100,5. Decisão da supervisora (aguarda revisão do owner): as métricas `tokens_per_step_*` continuam definidas com k=2 fixo e são medidas com `LLMH_MTP_ADAPTIVE=0` (mede a qualidade do draft, sem relaxar o best); o tok/s é medido em produção (adaptativo); os números do adaptativo entram como métricas novas em `ratchet_pending/IDXj.json`.

## 2026-12-16 IDXm — E1(b) do prefill em lote contra o prefill M=1 em contexto longo (coordenador Opus)

Evidência (pergunta da IDXm, msg_58b21ec21c5a; detalhes no relatório `docs/tasks/_worker_reports/IDXm.md` quando sair): saída greedy de 64 tokens depois do prefill em lote contra depois do prefill M=1, com o indexer ligado. 1K empata (divergência no token 0 com margem 0) e o prompt de código de 5,4K é exato. 8K diverge no token 7 com margem 0,625 (5 ULP bf16) e 32K no token 11 com margem 1,625, em depth 0 e depth 2. É **pré-existente**: o caminho em lote anterior à IDXm, que já era o padrão do servidor, diverge no mesmo token 7 com a mesma margem em 8K. Causa provável: qmm (lote) contra qmv (M=1) já diferem rel_l2 ≈ 0,33 nos logits no caminho denso (V12 registra 0,329; piso MLX 0,364). Os gates por camada com o indexer passam nos limiares da V12.

Decisão do coordenador (aguarda revisão do owner): o lote continua como padrão (TTFT 8K ~10 s contra ~83 s no M=1), sem limiar novo e sem trocar para M=1 acima de N tokens; a IDXm para se o caminho novo divergir mais cedo ou com margem maior que o legado. Opções do owner: (1) aceitar o lote com o critério "não pior que o legado" (recomendado); (2) exigir E1(b) ≤ 2 ULP contra M=1 em contexto longo, o que obriga M=1 no prefill (~8× mais lento) ou um qmm com ordem de soma igual ao qmv; (3) padrão híbrido por tamanho de prompt. Relacionado: item de 4 ULP em 1K da E1(b).

**Decisão do owner (2026-12-16): opção 1.** O prefill em lote fica como padrão com o critério "não pior que o legado" em contexto longo: E1(b) estrita em 1K e código; em 8K/32K vale a guarda de regressão de `engine/crates/gpu/tests/idxm_prefill.rs` (`E1B_ACCEPTED_DIVERGENCE`: 8K token ≥ 7 e margem ≤ 0,625; 32K token ≥ 11 e margem ≤ 1,625). Qualquer piora além disso reprova; atualizar a tabela exige nova decisão do owner.

## 2026-12-17 — Lote de decisões do owner (fim da T-IDX)

Recomendações de um subagent de revisão (só leitura), aceitas integralmente pelo owner ("ok", 2026-12-17):

1. **Propostas da IDXq fora do bit a bit:** uma fatia experimental (IDXr) atrás de flag, nesta ordem: ativações bf16 no MoE, scan GDN bloqueado, chunk 2048 medido contra o M=1 (a referência da E1(b) em contexto longo). Paridade: teacher-forced por camada não mais longe do oráculo f64 que o caminho atual; E1(b) estrita em 1K e código; `E1B_ACCEPTED_DIVERGENCE` inalterada em 8K/32K. Arquivar se 1K/código perderem a E1(b) estrita ou se o ganho combinado ficar < ~5%. O pico de memória por chunk da IDXq (18,47/7,48/10,28 GB, `/usr/bin/time -l`) não vale como evidência; medir de novo no protocolo da V16a. A IDXr roda depois da ARQ0b.
2. **Dispatches/token < 500:** vira métrica informativa; a trilha é medida por tok/s. Piso atual 736 em produção (juiz IDXh).
3. **V9:** re-baseline de `V9.metal.peak_rss_gb` para ~0,282 (causa: DecodePlan da V11b). `V9.metal.startup_s` não é re-baselinado: medir mediana N ≥ 7 em janela guardada; se ≤ 0,081 s, vira o novo best; se não, investigar como regressão.
4. **Métricas de tempo dependentes de clock** (v14 critério d, `V14.rollback_ms`, `V13b.mtp_draft_ms` e afins): deixam de bloquear por best absoluto; viram informativas com clock registrado, e o bloqueio passa a ser o A/B na mesma janela contra o base (alternado/pareado, N ≥ 5, A/A ≤ 1%). O critério (d) do `v14_verify` passa a ser a razão novo/base no mesmo processo. `V15.spec.tokens_per_step_thinking` não é de clock: bisseção curta e re-baseline só se a causa for mudança numérica já aceita. `V15.spec.decode_tok_s_off` resolvida (103–104 contra best 98,9).
5. **1K 4 ULP:** medir de novo no HEAD (`idxg_long_mtp`, `LLMH_IDXG_PROMPT=decode_1k`); se continuar > 2 ULP, vira entrada de guarda no modelo da IDXm, sem afrouxar a E1(b). **idxb_sparse:** apertar o limiar do código de `< 1e-2` para `≤ 4e-3`.
6. **Limpeza:** não adotar `panic="abort"`. `LLMH_MTP_ADAPTIVE` só sai depois de virar API de teste; `LLMH_SPEC_OVERLAP`, `LLMH_PLE_PREFETCH` e as flags de reversão IDX (`IDXK_SYNC_ROLLBACK`, `IDXM_LEGACY_QSA`, `IDXN_KERNELS`, `IDXO_CHAIN`, `IDXP_DRAFT_CHAIN`) saem na ARQ0d, mantendo as usadas por testes de identidade. O assert de tempo do micro-bench do `k_index` vai para um teste `#[ignore]` com lock, sem relaxar o limiar.
7. **Ordem:** juiz IDXq e PIPE por padrão → decisões 2–5 aplicadas → ARQ0a (CPU) → ARQ0b (guardas de AC/lock/clock) → fatia de verificação (startup V9, bisseção tokens_per_step_thinking, 1K 4 ULP, memória) → IDXr → resto da T-ARQ (ARQ5 sem panic=abort; ARQ0d com a limpeza de flags).

## 2026-12-17 — Decisões do owner sobre a IDXv
1. `V15.spec.tokens_per_step_thinking`: re-baseline 2,1983 → 2,1610 (mudança numérica aceita da V17, `a2d07ad`; HEAD com chunk 512 reproduz 2,1983 com o mesmo hash). Mudança futura de chunk (IDXr) vira re-baseline explícito.
2. `V9.metal.startup_s`: informativa (dominada por `MetalContext::new`, driver). Bloqueante nova: tempo do `open` sem `MetalContext::new`, a medir e baselinar numa fatia de GPU.
3. V14 critério (d): bloqueio é a razão novo/base na mesma janela (ABBA, N ≥ 5, A/A ≤ 1%); `V14.verify3_over_decode1` e o teto 1,35 ficam informativos.
4. PIPE (`LLMH_IDXP_PREFILL_PIPE`) ligado por padrão (decisão do coordenador na IDXv, 32K por ciclos com A/A ≤ 0,4%).

## 2026-12-18 — Decisão do owner sobre a IDXr
Ligar por padrão as três alavancas da IDXr (`LLMH_IDXR_MOE_BF16`, `LLMH_IDXR_GDN_SCAN`, `LLMH_IDXR_CHUNK` = 2048), desligáveis com `=0`. Re-baseline de `V15.spec.tokens_per_step_thinking` 2,1610 → 2,2768 e hashes legados de identidade atualizados (idxk `78efbe36f8e3ef38`, idxj `b95de5c0ea1713b7`). Juiz IDXr PASS.
