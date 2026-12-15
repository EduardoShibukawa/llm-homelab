# IDXg — MTP em contexto longo (8K/32K)

Worker: Claude Opus 5.5 (Orca, `claude-opus-5-5`). Base: `pre-IDXg` (4f9fc0d), workspace compartilhado com a IDXh.
Benchmark detalhado: `docs/benchmarks/2026-12-15-idxg-mtp-long-context.md`.

## Resultado em uma linha

O MTP depth 2 agora fica **ativo em 8K e 32K**: verify esparso com o indexer, cabeça MTP com janela deslizante e um bug real corrigido em `k_index_score_bf16`. In-process, o prompt 8K do bench dá **101,4 tok/s** (aceite 0,77, AR 66,6) e o 32K dá 90,0 tok/s. **Pelo protocolo do servidor, a meta de 8K ≥ 95 tok/s NÃO foi atingida**: a mediana ficou em 55,7–59,0 tok/s, contra 57,6 do AR no baseline, com ruído alto. Em 32K o servidor foi de 49,8 para 58,6 tok/s.

## Arquivos alterados (todos da posse IDXg)

- `engine/crates/gpu/src/verify.rs`: o plano do verify captura o caminho esparso do indexer nas camadas QSA com indexer: `index_qk_proj` qmv_wide, `prep_pool_multi`, `score_bf16` rows=r, `topk_parallel` e `sparse_2pass_opt`. O scratch é `VerifyIndexScratch`, e o kernel `k_index` entrou na biblioteca do verify. `LLMH_VERIFY_DENSE=1` força o verify denso antigo (só para A/B).
- `engine/crates/gpu/src/blk_qsa.rs`: `IndexerRefs` e `BlkQsa::indexer_refs()` (acesso somente-leitura ao indexer).
- `engine/crates/gpu/src/metal_engine.rs`: o verify avança o cursor do indexer (`sync_indexer`) e o `commit` recua. Entraram também `prefill_batched_with_hidden_from` e `prefill_with_hidden_from`, que retêm só a cauda dos hiddens.
- `engine/crates/gpu/src/k_attn.rs`: `KvCacheGpu::shift_front(drop)`, um memmove no host para a janela deslizante.
- `engine/crates/gpu/src/spec.rs`:
  - a cabeça MTP usa janela deslizante (`make_room`, `pos_offset` com RoPE absoluto, `MTP_WINDOW_SLACK = 512`, `LLMH_MTP_KV_CAP`);
  - o prefill semeia só a cauda de até 1.536 linhas;
  - saíram as guardas da IDXf que desligavam a especulação acima de 2.048;
  - `SpecStats::mtp_window_shifts` é contador novo;
  - `LLMH_SPEC_LOG=1` imprime aceites e ms/etapa a cada request.
- `engine/crates/gpu/kernels/k_index.metal`: **correção de bug** em `k_index_score_bf16`, ver a seção abaixo.
- `engine/crates/server/src/engine_thread.rs`: a thread do motor pede `QOS_CLASS_USER_INTERACTIVE`.
- Testes novos `engine/crates/gpu/tests/idxg_long_mtp.rs`, todos ignored, release, lockf:
  - `long_context_mtp_depth2_matches_depth0_greedy` é o gate. Compara depth 2 com depth 0 pelo E1(b), reporta o aceite e exige o MTP ativo.
  - `indexer_multirow_kernels_match_single_row` é a regressão do bug: rows=3 deve ser bit-exato com rows=1.
  - `verify_rows_match_ar_decode_logits` e `verify_commit_chain_matches_ar` são diagnósticos.
- Docs e artefatos: este relatório, o benchmark, `TASK-003-artifacts/bench_IDXg.json` e `ratchet_pending/IDXg.json`.
- O gate `v9_e2e` regravou `bench_V9.json`, `compare_V9.json` e `ratchet_pending/V9.json`, como já acontecia na IDXf.

## Bug real corrigido: `k_index_score_bf16` multi-linha

O caminho rows ≥ 2, usado só pelo verify, fazia `return` dos simdgroups sem blocos **antes** da `threadgroup_barrier` que carrega `q_sh` de forma cooperativa. No último threadgroup, as threads 160–255 saíam antes de carregar as entradas delas. Com rows=3, a linha 1 ficava com consulta lixo: 36 dos 2.020 scores errados a 8K, top-k diferente e atenção diferente.

Para corrigir, todos os simdgroups passam pela barreira e só depois saem. O caminho rows=1 do decode não mudou.

O teste `indexer_multirow_kernels_match_single_row` mostrava `score_bit_diffs=36/2020 id_diffs=492` na linha 1 antes da correção. Depois dela, todas as linhas dão `0/2020, 0, 0/4096`, tanto na biblioteca do verify quanto na do motor.

## Paridade greedy (E1(b) da Emenda E9, conforme a resposta do coordenador)

| prompt | tokens | 1ª divergência | margem AR | E1(b) |
|---|---:|---:|---:|---|
| decode_1k | 1.025 | 48 | 0,5 (4 ULP) | falha, **pré-existente** |
| prefill_8k | 8.079 | 114 | 0 | passa |
| code8k (fonte Rust, `/tmp/IDXg-prompt-8k-code.txt`) | 7.188 | 12 | 0,125 | passa |
| prefill_32k | 32.252 | 87 | 0,25 | passa |
| code32k (`/tmp/IDXg-prompt-32k-code.txt`) | 26.704 | 48 | 0 | passa |

**1K, classificação.** As medições foram feitas em árvores isoladas: `git archive pre-IDXg` e `pre-IDXg` com só os arquivos da IDXg, cada uma com `CARGO_TARGET_DIR` próprio. O resultado é determinístico (2 repetições idênticas).

- No checkpoint, com o indexer ligado, a saída diverge já no token 7 (margem 0,25). Por isso não dá para comparar o token 48 com o checkpoint.
- Com o indexer desligado, checkpoint e IDXg dão resultado **idêntico**: divergência no token 47, margem 0,125.
- O diagnóstico `verify_commit_chain_matches_ar` encadeia verify e commit sobre os tokens do próprio AR, então não depende da qualidade do draft. Os logits do verify V14 diferem do decode M=1 já no índice 4 **sem indexer**, com max |Δ| = 3,69 e média do máximo por linha de 1,05. Com o verify esparso novo, a diferença começa no índice 5, com max |Δ| = 1,75 e média de 0,79.
- Uma inversão com margem 0,5 está dentro do ruído que o verify V14 já tinha. A causa é a numérica do restante do verify (qmv_wide, MoE e afins), da mesma família do empate de MoE top-8 registrado na E9. Não é do caminho do indexer em rows > 1, que agora é bit-exato.
- Fica para o owner decidir se isso vira emenda.

**Observação sobre o workspace compartilhado.** Com o indexer desligado, o workspace diverge no token 21, e não no 47 da árvore isolada. O código IDXg não toca esse caminho, então a diferença vem do WIP da IDXh em `plan.rs`/`k_fused.rs`, que muda a numérica do decode.

## Desenho e alternativas medidas (prefill_8k, in-process, 128 tokens)

| desenho | aceite | tok/s |
|---|---:|---:|
| verify esparso + janela MTP 2.048 (**escolhido**) | 0,770 | 101,42 |
| verify esparso + janela MTP 8.192 (`LLMH_MTP_KV_CAP=8192`) | 0,496 | 58,72 |
| verify denso antigo (`LLMH_VERIFY_DENSE=1`) + janela 2.048 | 0,466 | 50,25 |

A cabeça com atenção densa sobre quase todo o contexto aceitou menos que a janela local. Por isso não implementei o indexer dentro da cabeça MTP, porque a janela já dá aceite igual ou maior que em 1K. Em prompts não repetitivos (código-fonte) o aceite cai para cerca de 0,51–0,53, com 59–66 tok/s.

## Decode pelo protocolo comum (servidor, porta 8111, N=3)

Binários isolados, sem o WIP da IDXh. A máquina tinha outras fatias compilando, e o ruído chega a ±20%.

| ctx | antes (pre-IDXg) | depois (IDXg) | depois, rodada 2 |
|---|---|---|---|
| 1K | 67,54 / 71,71 / 69,33 → 69,33 | 69,17 / 68,54 / 72,57 → 69,17 | 55,46 / 62,52 / 67,14 → 62,52 |
| 8K | 57,62 / 61,26 / 53,82 → 57,62 (AR) | 54,59 / 81,04 / 55,70 → **55,70** | 59,02 / 67,48 / 52,47 → 59,02 |
| 32K | 50,54 / 49,82 / 47,04 → 49,82 (AR) | 49,73 / 58,56 / 65,24 → **58,56** | — |

O MTP aparece ativo no log `spec:` em 8K e 32K (`fallback_ar ≤ 1`, aceite entre 0,39 e 0,65). Em 1K não há regressão mensurável: a mediana ficou igual dentro do ruído, e in-process deu 103 tok/s antes e depois.

**Por que o servidor fica abaixo do in-process:**

- O aceite da resposta do servidor é menor (cerca de 0,5).
- Cada verify gasta de 28 a 34 ms de parede para 18–19 ms de GPU: são **10–12 ms de host por passo**, contra cerca de 1,5 ms in-process.
- A suspeita é o gather do sidecar PLE (`ngram-table` via mmap) com páginas frias no caminho crítico, somado ao escalonamento da thread do motor.
- Com a QoS `USER_INTERACTIVE` esse custo caiu para 3–12 ms e a mediana de 1K ficou em 72,5 tok/s, mas não sumiu.
- Esse é o próximo alvo para chegar a 95 em 8K no servidor. Fica fora da posse IDXg (PLE/host).

## Memória (servidor, depois do 32K)

| | phys_footprint (fim) | phys_footprint_peak |
|---|---:|---:|
| antes | 2.790 MB | 19 GB |
| depois | 2.711 MB | 18 GB |

O pico de 18–19 GB vem do prefill de 32K e já existia antes. A IDXg não o aumenta: agora retém só 1.536 hiddens, e não mais cerca de 1 GiB.

## Gates (workspace compartilhado, com o WIP da IDXh)

- `cargo test --workspace` (sob lockf): 0 falhas.
- `idxg_long_mtp indexer_multirow…`: PASS (bit-exato).
- `idxb_sparse`: PASS, rel_l2 `3.633e-3` (no teto), pooling `3.987e-6`.
- `idxc_plan`: PASS (2 testes). As linhas de diagnóstico "IDXh …" são da IDXh.
- `v9_e2e`: PASS (22,6 s).
- `ratchet.py check`:
  - continua reprovando só nas duas métricas pré-existentes;
  - `V9.metal.peak_rss_gb` = **0,2823** (limite ≤ 0,284) e `V9.metal.startup_s` = **0,0807** (limite ≤ 0,081), medição única;
  - `V12.batch_vs_decode_state` é informativa (E7.3);
  - nenhuma outra REGRESSION;
  - `ratchet.json` não foi editado.

## O que falta e desvios

- A meta **8K ≥ 95 tok/s pelo servidor não foi atingida** (cerca de 56–59). In-process ela é atingida no prompt do bench (101,4). O gargalo restante é o host no verify do servidor (PLE e escalonamento) e o aceite menor em texto não repetitivo.
- 1K com E1(b) em 4 ULP é pré-existente ao verify V14 (seção acima) e vai para emenda do owner.
- O startup N=3 do V9 não foi refeito. O valor de 0,0807 vem de uma única execução do `v9_e2e`.
- Os prompts extras de código ficam em `/tmp/IDXg-prompt-{8k,32k}-code.txt` e não foram versionados.
