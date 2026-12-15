# IDXij — Juiz integrado IDXi (fase 2) + IDXj (T-IDX)

Modelo juiz: DeepSeek V4 Pro (gates, revisão, servidor) + MiniMax-M3.1-Flash (A/B v14, ratchet, veredito)

> Relatório final. O relatório parcial original do DeepSeek V4 Pro foi preservado em `docs/tasks/_judge_reports/IDXij.md.deepseek-parcial.md`.

## Escopo e atribuição

- **IDXi fase 2**: `git diff judge-IDXgh (2b96962) → judge-IDXi (a840583) -- engine`, excluindo a coordenação do `all_enabled`/V11b em `k_fused.rs` e `idxc_plan.rs`.
- **IDXj**: `git diff judge-IDXi (a840583) → judge-IDXij (641e117) -- engine`.
- Base do A/B: `a840583` (tag `judge-IDXi`), árvore `/tmp/tidx-judge-i`, build `/tmp/tidx-judge-i-target`.
- Árvore juzada: `/tmp/tidx-judge-ij` (tag `judge-IDXij`), build `/tmp/tidx-judge-ij-target`.
- O DeepSeek V4 Pro executou e reportou os gates, a revisão de código e o servidor. O juiz final não repetiu esses gates, mas conferiu de forma independente amostras do código e dos logs, repetiu o `v14_verify` (d) em A/B alternado e reexecutou o ratchet.
- Nenhum código, limiar ou artefato de benchmark foi implementado ou alterado pelo juiz final.

## Critérios por fatia

| Critério | IDXi | IDXj | Resultado final | Evidência |
|---|---:|---:|---|---|
| `cargo test --workspace --release` | gate | gate | **PASS** | 283 passed / 0 failed / 78 ignored (DeepSeek) |
| `idxb_sparse`, rel_l2 ≤ 3,633e-3 | gate | gate | **PASS** | 3,633e-3 (DeepSeek) |
| `idxc_plan`, unfused bit-exato e fused < 2e-2 | gate | gate | **PASS** | unfused 0,0; fused 2,865e-7; 946 dispatches (DeepSeek) |
| `v9_e2e` | gate | gate | **PASS** | 21,5 s (DeepSeek) |
| `v11b_fused` | gate | gate | **PASS** | `parity_ok=true`, `bit_identical=true` (DeepSeek) |
| `v13b_mtp` | gate | gate | **PASS** | logits bit-exatos (DeepSeek) |
| `v14_verify` (a), (b), MTP, determinismo | gate | gate | **PASS** | `bit_diffs=0` (DeepSeek) |
| `v14_verify` (d), verify(3)/decode(1) ≤ 1,35 | gate | gate | **PASS no novo** | três invocações novas: 1,3291 / 1,2775 / 1,2659; mediana 1,2775 |
| `v15_spec` (a)–(e) | gate | gate | **PASS** | todos os critérios (DeepSeek) |
| `idxg_long_mtp`, E1(b) 8K | gate | gate | **PASS** | first_diff 114, margem 0 (DeepSeek) |
| Identidade base × novo | — | gate | **PASS** | hash total `f04a2a63e7bba900` nos dois binários |
| `cargo test -p model` | gate | — | **PASS** | 400 casos do greedy rápido + testes existentes (DeepSeek) |
| `ratchet.py check` | gate | gate | **PASS no contexto das exceções/A/B** | sem regressão de tempo nova atribuível; detalhes abaixo |

## Parte conferida do DeepSeek V4 Pro

### Gates e revisão

Segundo o relatório parcial do DeepSeek V4 Pro, preservado em `IDXij.md.deepseek-parcial.md`, foram obtidos os seguintes resultados:

- Workspace release: 283 passed, 0 failed, 78 ignored.
- `idxb_sparse`: esparsa×densa `rel_l2=3.633e-3`; pooling incremental GPU×CPU `rel_l2=3.987e-6`.
- `idxc_plan`: 946 dispatches; unfused `rel_l2=0`, `bit_diffs=0`; fused `rel_l2=2.865e-7` e mesmo top-1.
- `v9_e2e`: PASS em 21,5 s; `v11b_fused`: paridade e bit-identidade; `v13b_mtp`: logits bit-exatos; `v15_spec`: critérios (a)–(e) verdes; `idxg_long_mtp`: E1(b) verde em 8K.
- Revisão IDXi: o prefetch `madvise(MADV_WILLNEED)` é advisory; o greedy rápido do sampler preserva a aritmética e os erros do caminho de referência; o encode do verify sobreposto ao draft escreve os inputs antes do commit e não introduz corrida; os contadores de perfil são atômicos e não alteram o motor.
- Revisão IDXj: `ROWS_PER_SG` altera apenas o mapeamento de linhas para simdgroups; a dedup paralela do router preserva ordem, contagens e pares; o skip one-shot do checkpoint do slot 0 só ocorre quando o passo vai fazer commit de ≥ 1 linha e `commit(0)` é recusado; o `DepthController` escolhe apenas a profundidade; `v15_spec.rs` não alterou limiares.

### Amostragem independente pelo juiz final

Três afirmações do relatório parcial foram reconferidas diretamente:

1. **Identidade bit a bit.** `idxj_verify_identity_base.log` e `idxj_verify_identity_new.log` mostram os 10 hashes intermediários iguais e o total `IDXj ident prompt=decode_1k total=f04a2a63e7bba900` em base e novo.
2. **Ausência de relaxamento de limiar.** As constantes de `engine/crates/gpu/tests/v15_spec.rs:35,52,54` são idênticas nas tags `judge-IDXi` e `judge-IDXij`: `ACCEPT_MTPLX_RATIO_MIN=0.95`, `DECODE_OFF_TOK_S_MIN=96.0`, `CHI2_P_MIN=0.01`. O diff da IDXj apenas separa runs adaptativos de runs com `k=2` fixo e acrescenta a paridade P3 com `k` fixo ao critério (a).
3. **Profundidade adaptativa não muda a saída greedy.** `engine/crates/gpu/src/spec.rs:371-456` mostra o `DepthController` retornando somente `k`; em `spec.rs:2783-2788` esse `k` escolhe o número de drafts; a aceitação/bonus e o commit são feitos sobre o argmax do target (`spec.rs:2940-3015`). A paridade E1(b) verde nos gates confirma o efeito no caminho exercitado.

Essas amostras concordam com o relatório do DeepSeek e não dependem das conclusões dele.

## A/B final do `v14_verify` (d)

Comando executado para o novo (um por vez, em primeiro plano, GPU sob `lockf`):

```sh
cd /tmp/tidx-judge-ij/engine && \
CARGO_TARGET_DIR=/tmp/tidx-judge-ij-target \
LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
lockf -k /tmp/llmh-pack.lock \
cargo test --release -p gpu --test v14_verify -- \
  --ignored --nocapture --test-threads=1 \
  > /tmp/tidx-judge-ij-logs/v14_newN.log 2>&1
```

Para o base, o mesmo comando foi executado em `/tmp/tidx-judge-i/engine`, com `CARGO_TARGET_DIR=/tmp/tidx-judge-i-target` e log `v14_baseN.log`. A sequência alternada solicitada usou o `v14_base1.log` preexistente como o primeiro slot base e, depois, new1/base1, new2/base2 e new3/base3. Cada invocação produziu seu próprio resumo `median N=3` interno.

| Slot | Binário | decode(1), mediana interna | verify(3), mediana interna | razão | (d) ≤ 1,35 |
|---|---|---:|---:|---:|---|
| new1 | novo | 15,067 ms | 20,552 ms | **1,3291** | PASS |
| base1 | base (preexistente) | 15,529 ms | 23,691 ms | **1,4834** | FAIL |
| new2 | novo | 15,113 ms | 19,271 ms | **1,2775** | PASS |
| base2 | base | 15,130 ms | 19,834 ms | **1,3100** | PASS |
| new3 | novo | 15,114 ms | 19,146 ms | **1,2659** | PASS |
| base3 | base | 15,155 ms | 19,885 ms | **1,3136** | PASS |

### Medianas entre as três invocações de cada binário

| Binário | mediana decode(1) | mediana verify(3) | mediana da razão | dispersão da razão (max−min) |
|---|---:|---:|---:|---:|
| novo | **15,113 ms** | **19,271 ms** | **1,2775** | 0,0632 |
| base | **15,155 ms** | **19,885 ms** | **1,3136** | 0,1734 |

A diferença absoluta entre as medianas de razão é 0,0361, **menor que a dispersão interna de ambos os binários**; além disso, o sinal é favorável ao novo (1,2775 contra 1,3136). As três invocações do novo passaram (d). Logo, **não há regressão de tempo atribuível à IDXj**. O `base1` foi uma amostra ruidosa: a razão 1,4834 diminuiu para 1,3100 e 1,3136 nos dois processos base seguintes, enquanto o novo permaneceu em 1,2775/1,2659.

## Ratchet

Comando:

```sh
cd /tmp/tidx-judge-ij && python3 docs/tasks/_runner/ratchet.py check
```

Saída bruta relevante (`/tmp/tidx-judge-ij-logs/ratchet_check.log`):

```text
V9.metal.peak_rss_gb ... now=0.282018 REGRESSION
V9.metal.startup_s ... now=0.11538 REGRESSION
V14.rollback_ms ... now=0.618583 REGRESSION
V12.batch_vs_decode_state_over_mlx_floor ... now=1.51914 REGRESSION
V15.spec.tokens_per_step_thinking ... now=2.16102 REGRESSION
RATCHET FAIL: V9.metal.peak_rss_gb, V9.metal.startup_s, V14.rollback_ms, V15.spec.tokens_per_step_thinking
```

Disposição segundo as regras da COMMON e o A/B desta janela:

| Métrica | Disposição | Justificativa |
|---|---|---|
| `V9.metal.peak_rss_gb=0,282018` | pré-existente, aguardando owner | 0,282018 ≤ 0,284 GB, tolerado pela regra |
| `V9.metal.startup_s=0,11538` | pré-existente, aguardando owner | explicitamente isento pelo briefing |
| `V12.batch_vs_decode_state_over_mlx_floor=1,51914` | pré-existente, aguardando owner | explicitamente isento pelo briefing |
| `V15.spec.tokens_per_step_thinking=2,16102` | pré-existente, aguardando owner | igual ao base `a840583`, conforme o contexto autorizado |
| `V14.rollback_ms=0,618583` | **não atribuível à IDXj** | no mesmo A/B, rollback mediano no novo = 0,619 ms e no base = 0,680 ms; os três base (0,700/0,680/0,671 ms) estão todos acima do best 0,59675 ms e piores que os novos (0,669/0,604/0,619 ms) |

O ratchet não mostrou outra regressão de tempo. `V14.verify3_over_decode1` e `V14.verify3_ms` estão **improved**, e `V9.metal.decode_tok_s`, `V11b.metal.beff_gbps` e `V15.spec.decode_tok_s_off` estão `ok`. Portanto, o `exit 1` bruto do ratchet não representa uma REGRESSION nova atribuível no contexto desta fatia.

## Servidor e metas da trilha

Medianas recalculadas pelo juiz final **sem o warmup**, a partir de:

- `decode_result_ad_1k8k.json` — novo, adaptativo;
- `decode_result_fix_1k8k.json` — novo, `k=2` fixo;
- `decode_result_ad_32k.json` — novo, adaptativo.

| Configuração | Contexto | 3 amostras sem warmup (tok/s) | mediana (tok/s) | meta | resultado da meta |
|---|---|---|---:|---:|---|
| adaptativo (produção) | 1K | 102,9753 · 99,2659 · 91,8724 | **99,2659** | ≥ 100 | **não atingida** |
| adaptativo (produção) | 8K | 90,5424 · 96,7965 · 89,2716 | **90,5424** | ≥ 95 | **não atingida** |
| adaptativo (produção) | 32K | 91,1459 · 97,1088 · 105,0723 | **97,1088** | sem meta numérica; MTP ativo | **MTP ativo** |
| `k=2` fixo (comparação) | 1K | 90,4361 · 87,3088 · 96,7668 | **90,4361** | comparativo | — |
| `k=2` fixo (comparação) | 8K | 88,9440 · 81,9832 · 97,2473 | **88,9440** | comparativo | — |

O servidor registra `depth=2`, `tokens/step>1` e drafts/aceite em 8K e 32K, confirmando MTP ativo. As metas de 1K e 8K não foram atingidas nesta janela, mas, conforme a instrução, elas **não decidem o VERDICT**, que julga integridade, correção, paridade e regressão atribuível.

## Problemas

| Severidade | Problema | Evidência | Atribuição |
|---|---|---|---|
| **Média, pré-existente a investigar** | SIGKILL intermitente do servidor em 32K, na terceira requisição após warmup + uma amostra. Ocorreu no base e no novo; uma segunda tentativa no novo completou warmup + N=3. | `/tmp/tidx-judge-ij-logs/decode_32k_clean.wrapper.log:65` (novo); `/tmp/tidx-judge-ij-logs/decode_32k_base.wrapper.log:55` (base); segunda tentativa completa em `decode_result_ad_32k.json:48` | **Não atribuível à fatia IDXj**: reproducido no base; investigar causa ambiental/de memória no owner |
| **Média, meta não é gate do veredito** | Servidor adaptativo abaixo da meta: 1K 99,2659 < 100 e 8K 90,5424 < 95 tok/s. | `decode_result_ad_1k8k.json:48` e `:95` | Limitação de throughput; não é regressão de correção e não decide o VERDICT |
| **Baixa, aguardando owner** | Métricas pré-existentes do ratchet: RSS 0,282018 GB, startup 0,11538 s, `V12.batch_vs_decode_state...=1,51914` e `tokens_per_step_thinking=2,16102` igual ao base. | `ratchet_check.log:64-65,81,83` | Fora da IDXj e explicitamente isentas/aguardando owner |
| **Informativa, sem regressão** | `V14.rollback_ms=0,618583` supera o best 0,59675 ms, mas o mesmo A/B mede rollback pior no base (mediana 0,680 ms). | `ratchet_check.log:76`; logs `v14_new{1,2,3}.log` e `v14_base{1,2,3}.log` | Ruído/condição comum; não atribuível à IDXj |

Nenhum problema encontrado caracterizou trapaça, limiar relaxado, paridade contra si mesmo, gate ignorado indevidamente ou regressão nova atribuível à IDXj.

## Conclusão

Os gates obrigatórios estão verdes; a identidade bit a bit base × novo foi reproduzida; E1(b) está verde; o A/B final do `v14_verify` (d) mostra três execuções novas verdes, mediana 1,2775 e nenhuma regressão contra o base; e o ratchet não contém regressão de tempo nova atribuível. As metas de tok/s ficaram abaixo do alvo e o SIGKILL em 32K permanece como problema pré-existente a investigar, mas ambos não invalidate a correção da fatia.

VERDICT: PASS
