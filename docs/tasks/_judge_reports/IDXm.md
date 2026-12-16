# Relatório do juiz — IDXm

Modelo juiz: MiniMax-M3.1-Flash (`minimaxai/minimax-m3.1-flash`)

## Escopo e método

Auditoria independente sobre o archive `judge-IDXm` (`c75290b34d60dccbc65f66ac47e24db549a50865`). Não implementei nem alterei o código. Conferi o resumo do coordenador contra os logs brutos, recalculei as medianas do A/B a partir de `ab/merged_rows.json`, refiz as medianas de clock/potência a partir dos CSV e revisei o código nos trechos solicitados, sempre em blocos de até 120 linhas.

Trechos de comando usados:

```text
$ grep -E 'Crit\(|test result:|panicked at|assertion' /tmp/tidx-judge-m-logs/v14*.log | tail -20
$ grep -E 'IDX[jk] ident|test result:|panicked at' /tmp/tidx-judge-m-logs/idx*_identity*.log | tail -10
$ python3 <leitura de ab/merged_rows.json e recálculo das medianas>
$ python3 <leitura de ab/*.gpufreq.csv; active_pct>50>
$ cd /tmp/tidx-judge-m && python3 docs/tasks/_runner/ratchet.py check 2>&1 | tail -30
```

## Tabela de gates

| Gate / item | Evidência independente | Avaliação |
|---|---|---|
| `workspace-release` | Nenhuma linha `FAILED` no log; os testes relevantes `idxm_parallel_moe_sort_matches_serial` e `bench_indexer_and_sparse_at_8192_blocks` passaram | PASS |
| `v12_prefill` | `5 passed; 0 failed` | PASS |
| `v17_prefill` | `2 passed; 0 failed` | PASS |
| `idxb_sparse` | `1 passed; 0 failed` | PASS |
| `idxc_plan` | `2 passed; 0 failed` | PASS |
| `v9_e2e` | `1 passed; 0 failed` | PASS |
| `v11b_fused` | `2 passed; 0 failed` | PASS |
| `v13b_mtp` | `V13b gate: PASS`; `1 passed; 0 failed` | PASS |
| `v14_verify` | Novo inicial: Crit(d) FAIL (`1.3599 > 1.35`); novo repetição 1: Crit(d) PASS (`1.3313`); base: FAIL (`1.3956`); novo repetição 2: FAIL (`1.4869`) | FAIL absoluto de tempo, **sem regressão atribuível à IDXm**: a base também falha e o novo passa em uma repetição; `verify.rs` e o teste V14 não mudaram no diff |
| `v15_spec` | `V15 gate: PASS`; `1 passed; 0 failed` | PASS |
| `idxg_long_mtp` | `4 passed; 0 failed`; `e1b_pass=true` | PASS |
| `idxm_indexer_layer_parity` | `1 passed; 0 failed`; 10 camadas QSA, determinismo e limiares V12 | PASS |
| `idxm_indexer_long_layer` | `1 passed; 0 failed`; seleção do último chunk igual ao oráculo CPU, cursor igual ao M=1, atenção contra f64 `8.96e-7` | PASS |
| `idxm_indexer_engine_gate` | `1 passed; 0 failed`; P3 e 8K, top-1/cursor/determinismo | PASS |
| `idxm_e1b_post_prefill` | `1 passed; 0 failed`; 1K/código estritos; 8K/32K pela guarda de exceção documentada | PASS da guarda; E1(b) estrita continua reprovando nesses dois prompts |
| `idxk_spec_identity` novo | Total `f3fdf74321a79fb7`, igual ao esperado no teste | PASS |
| `idxk_spec_identity` legado | Total `56e71f8c2d52a7a1`, igual ao total pré-IDXm | PASS |
| `idxj_verify_identity` novo | Total `f33bb1fa13d4e76b`; difere do base | PASS como divergência explicada pelo prefill; ver seção de identidade |
| `idxj_verify_identity` base | Total `f04a2a63e7bba900` | PASS |
| `idxj_verify_identity` legado | Total `f04a2a63e7bba900` | PASS |
| A/B servidor | 0 erros; TTFT novo muito menor; decode agregado menor | TTFT PASS; decode **não conclusivo** quanto à atribuição |
| Ratchet | FAIL com as pendências pré-existentes e duas métricas de tempo contaminadas pela rodada V14 falha |FAIL global, sem regressão de tempo demonstrada atribuível à IDXm |

## Amostragem numérica contra os logs brutos

Confira diretamente, sem depender do EVIDENCE:

1. `v14_verify.log`: `Crit(d)=false`, `FAILED ... finished in 304.74s`.
2. `v14_repeat_new1.log`: `Crit(d)=true`, `test result: ok ... finished in 302.44s`.
3. `v14_repeat_base.log`: `Crit(d)=false`, `FAILED ... finished in 314.16s`.
4. `v14_repeat_new2.log`: `Crit(d)=false`, `FAILED ... finished in 318.09s`.
5. `idxj_verify_identity.log`: `IDXj ident ... total=f33bb1fa13d4e76b`.
6. `idxj_verify_identity_base.log` e `idxj_verify_identity_legacy.log`: `total=f04a2a63e7bba900` em ambos.
7. `idxk_spec_identity_new.log`: `IDXk ident total=f3fdf74321a79fb7`; legado: `56e71f8c2d52a7a1`.
8. `idxm_e1b_post_prefill.log`: 8K `first_diff=7`, margem `0.625`; 32K `first_diff=11`, margem `1.625`.

No A/B, `ab/merged_rows.json` reproduziu as medianas do EVIDENCE: 1K base/novo TTFT `9.622/1.577 s`, tok/s `91.276/83.178`; 8K `74.841/12.309 s`, `91.647/84.717`; 32K `327.255/50.139 s`, `97.832/81.522`. Os CSV brutos reproduziram exatamente os clocks declarados: base r1/r2/32K `1242/1039/1011 MHz`, novo r1/r2/32K `1034/1124/1086 MHz`; potências `44.8/30.7/29.6 W` e `23.2/27.8/25.8 W`.

## Gate V14 (Crit(d) de tempo)

O critério é `verify(3)/decode(1) <= 1.35` (`engine/crates/gpu/tests/v14_verify.rs:21,1038`). Todas as repetições terminaram em AC. No novo: FAIL `1.3599`, PASS `1.3313`, FAIL `1.4869`; na base: FAIL `1.3956`. Os demais critérios passaram em todas (`Crit(a)`, `Crit(b)`, rollback MTP, determinismo).

Conclusão: é um gate temporal instável/ruidoso, não uma regressão de código atribuível à IDXm. O protocolo determina que regressão temporal só reprova quando não aparece na base; aqui a base reprova e o novo também passou uma vez. O diff `pre-IDXm..judge-IDXm` não toca `verify.rs` nem `v14_verify.rs`. Há, porém, um efeito de bookkeeping: a rodada `v14_repeat_new2` sobrescreveu `docs/tasks/TASK-003-artifacts/bench_V14.json` às 11:23:30, fazendo o ratchet ler `verify3_over_decode1=1.48688` e `verify3_ms=23.2052` como se fossem o artefato corrente definitivo.

## Identidade e estado pós-prefill

### O que o hash `idxj` demonstra

O teste (`engine/crates/gpu/tests/idxj_verify_identity.rs:283-329`) faz:

1. `LmEngine::prefill` e 40 decodes AR para obter `toks`;
2. novo `LmEngine::prefill`;
3. verify multi-linha, com rollback/commit, sobre `toks`;
4. hash de logits, argmax e `pre_mixer_hidden` de cada verify e de um decode final.

Logo, o hash **não isola** o verify: ele inclui um estado trunks e tokens ARDependentes do prefill. A divergência `f33bb1fa13d4e76b` no novo não demonstra mudança no kernel de verify; é compatível com a mudança de numérica do prefill, que já era o motivo aceito para o hash `idxk` novo.

A modo legado isola bem a pergunta: no mesmo binário novo, `LLMH_IDXM_LEGACY_QSA=1` reproduz exatamente o verify da base (`f04a2a63e7bba900`) e o spec/decode antigo (`56e71f8c2d52a7a1`). A ordenação MoE paralela tem teste unitário bit a bit contra a serial; o kernel sparse compartilhado tem teste bit a bit contra `k_attn_sparse_gqa`; e o diff não altera `verify.rs`. Portanto:

- a mudança observada vem da **numérica/seleção do novo prefill**, não de uma alteração demonstrada de decode/verify;
- os modos legados demonstram que decode/verify/spec permanecem bit-idênticos **quando o prefill legado é restaurado**;
- o `idxj` não prova, sozinho, identidade do verify sob o *mesmo estado numérico novo*; para isso seria necessário semear/resetar o mesmo KV nos dois lados e então hashear o verify. Esta é uma limitação do teste, não um defeito observado.

O relatório do worker (`docs/tasks/_worker_reports/IDXm.md:89-91`) lista `idxj_verify_identity` como PASS, mas **não menciona nenhum dos hashes `f33bb1fa13d4e76b` ou `f04a2a63e7bba900`**. A afirmação “decode/verify não foi alterado” fica, portanto, sem a ressalva numérica explícita no relatório do worker.

### Estado deixado para o decode

Revisão por trechos:

- `engine/crates/gpu/src/prefill.rs:1516-1608`: projeções `qmm` V12, norma/RoPE, append do KV **antes** da atenção; até `kv_len <= 2048` usa a atenção densa V12 e apenas alimenta o cache/pooling do indexer; acima usa seleção esparsa + cauda causal.
- `engine/crates/gpu/src/blk_qsa.rs:259-377`: o indexer vivo é atualizado no mesmo passo do prefill e o cursor é reconciliado com o KV; o ramo esparso usa `k_attn_sparse_gqa_shared`.
- `engine/crates/gpu/src/metal_engine.rs:1093-1110` e `engine/crates/gpu/src/prefill.rs:906-1035`: o GDN é atualizado no próprio `GdnStateGpu` vivo durante cada chunk; não há um segundo estado omitido nem um sync tardio. O gate de engine mediu a diferença de estado em relação ao M=1 como pertencente à classe já conhecida batched×decode (`worst_state_rel_l2_vs_m1=0.3251`), e não como desvio de cursor/cache.
- `engine/crates/gpu/src/metal_engine.rs:762-822`: chunks são commitados/esperados em sequência; após os chunks, o estado PLE (conv_state e histórico n-gram) é copiado de volta ao layer e ao `DecodePlan`.
- `engine/crates/gpu/src/spec.rs:3188-3260`: `last_trunk_hidden` vem do hidden final; o cache MTP é semeado com as linhas escondidas e os tokens deslocados, usando RoPE absoluto.
- `engine/crates/gpu/src/spec.rs:2432-2672`: a semeadura em lote tem barreiras entre estágios; `fc_embedding`, leitura HC e K/V continuam por linha para preservar a aritmética M=1; depois há append e atualização do cursor do cache.

Os gates `idxm_indexer_long_layer`/engine confirmaram cursor do indexer igual ao M=1, KV presente, estado e determinismo observados. O `idxk` legado, que usava a semeadura MTP em lote por padrão, reproduziu o hash antigo, reforçando a identidade do seed.

## Revisão de código por trechos

### Chunk e laços

- `engine/crates/gpu/src/prefill.rs:70-96`: `PREFILL_CHUNK=1024`; `LLMH_PREFILL_CHUNK` aceita `128..=4096`; mínimo real 128.
- `engine/crates/gpu/src/metal_engine.rs:643-696`: no modo IDXm, prompt até `chunk+127` pode ser um único chunk; para prompt maior, o chunk cede linhas para não deixar cauda de 1..127. Com o padrão, o caso limite é 1151 linhas em um chunk; para 1152 linhas o split é 1024+128. Não vi off-by-one nem cauda inválida no caminho default.
- Há uma inconsistência de limite low: com `LLMH_PREFILL_CHUNK=4096`, a regra `chunk+127` permite um chunk efetivo de 4223 linhas, embora a flag seja documentada como máximo 4096 e o comentário do workspace diga “nunca acima de PREFILL_CHUNK”. Não afeta o default, mas deve ser documentado/corrigido.
- `engine/crates/gpu/src/metal_engine.rs:1009-1249`: cada chunk tem um `Recorder`, um command buffer e `commit_and_wait` antes do próximo; dentro do chunk, camadas e dispatches permanecem ordenados. A única criação de novo recorder midstage é o modo de profiling explícito.

### Ordenação MoE

`engine/crates/gpu/src/prefill.rs:1041-1090` emite count → offsets → scatter; `engine/crates/gpu/kernels/k_prefill_attn.metal:172-259` usa SIMD prefix sums e totais por simdgroup, sem atomics e sem readback. O scatter mantém a ordem estável por índice de par. O teste `idxm_parallel_moe_sort_matches_serial` compara todos os buffers para 128, 511, 513, 1024, 1151 e 2048 linhas e passou.

### Atenção sparse compartilhada

`engine/crates/gpu/kernels/k_index.metal:1614-1929` foi comparado com `1325-1613`:

- Mapeamento: um threadgroup por `(row, kv_head)`, oito simdgroups (uma por cabeça de consulta GQA); com 16 cabeças/2 KV, são 8 cabeças por KV.
- memória de threadgroup: `sk` e `sv`, cada `8 * (256/2) * 4 = 4096 B`; total 8 KiB, abaixo do limite usual de 32 KiB. O dispatch usa 256 threads.
- carga: 8 tokens × 128 palavras/token × `uint4` cobre exatamente `HEAD_DIM=256`; não há overflow no layout.
- barreiras: há barreira após a carga e antes da próxima reuso; o caso ímpar volta ao caminho device. A aritmética por cabeça, a ordem dos tokens e `precise::exp` são as mesmas do kernel de referência.
- `engine/crates/gpu/src/k_index.rs:1267-1283` exige `bit_diffs=0`; o teste unitário passou.

### Limiares V12 e guarda E1(b)

- `engine/crates/gpu/tests/v12_prefill.rs:37-38`: `LAYER_CPU_LIMIT=2e-3`, `LAYER_MLX_LIMIT=1e-2`.
- `engine/crates/gpu/tests/idxm_prefill.rs:55-56`: os mesmos dois valores.
- `engine/crates/gpu/tests/idxm_prefill.rs:398-403`: reproduz a regra da V12, inclusive `LAYER_MLX_LIMIT.max(1.01 * cpu_vs_mlx.rel_l2)` quando não há top-k MLX salvo.
- `engine/crates/gpu/tests/idxm_prefill.rs:879-987`: 1K e `code` continuam sob E1(b) estrita (margem ≤ 2 ULP bf16). Para `prefill_8k` e `prefill_32k`, a guarda exige token ≥ 7/11 e margem ≤ 0,625/1,625, exatamente os valores do item `DECISIONS.md`; ela imprime explicitamente que a E1(b) estrita não passaria. Não é um gate que “não testa”: o resultado estrito permanece em `e1b_pass`.
- Observação: no prompt 32K isolado, o novo (11/1,625) diverge antes e com margem maior que o legado (25/0,5). Isso está documentado e foi aceito explicitamente pelo coordenador, mas o item continua “aguarda revisão do owner”. A guarda não deve ser generalizeada a outros prompts.

## A/B do servidor

| Contexto | TTFT base → novo (s) | tok/s base → novo | ms/passo base → novo | drafted/steps base → novo | Clock por rodada |
|---|---:|---:|---:|---:|---|
| 1K | 9,622 → 1,577 | 91,276 → 83,178 | 19,405 → 20,245 | 1,128 → 1,081 | base r1 1242 MHz; novo r1 1034; base r2 1039; novo r2 1124 |
| 8K | 74,841 → 12,309 | 91,647 → 84,717 | 18,290 → 22,375 | 1,079 → 1,450 | idem, 8K por rodada |
| 32K (n=1) | 327,255 → 50,139 | 97,832 → 81,522 | 18,940 → 21,480 | 1,176 → 1,222 | base 1011 MHz; novo 1086 |

Não há erro HTTP, `client_exit=0` ou SIGKILL. O RSS máximo de 32K foi 500,137,984 B (base) e 510,345,216 B (novo).

A queda agregada de decode **não é regressão demonstrada**:

- em 1K r1, novo foi pior com clock 17% menor; em r2, novo foi praticamente igual (83,918 → 84,140 tok/s) com clock 8% maior;
- em 8K a carga efetiva mudou (drafted/steps 1,079 → 1,450), o que muda o trabalho e o número de passos;
- uma das seis medidas novas de 8K encerrou com 38 tokens (`finish_reason=stop`) e foi incluída como se tivesse 64; o JSON do cliente diz `all_ok=false`, embora o EVIDENCE mostre `erros=0`;
- 32K tem n=1 por lado.

Falta medir: A/B pareado e repetido em ordem alternada dentro de cada faixa térmica, com pelo menos N=3 em 32K; clock/potência/amostragem contínua por rodada; workload idêntico (mesmo número de tokens concluídos, mesmos passos/aceite ou.depth fixo); e isolamento no mesmo binário, `LLMH_IDXM_LEGACY_QSA=1` versus novo, medindo só decode a partir de estado idêntico. Até essa medição, registro o problema como **Média, performance não conclusiva**, não como regressão comprovada.

## Ratchet

Comando exigido:

```text
$ cd /tmp/tidx-judge-m && python3 docs/tasks/_runner/ratchet.py check 2>&1 | tail -30
...
RATCHET FAIL: V9.metal.peak_rss_gb, V9.metal.startup_s, V14.verify3_over_decode1, V14.verify3_ms, V14.rollback_ms, V15.spec.tokens_per_step_thinking, V15.spec.decode_tok_s_off
```

Pendências conhecidas/owner, conforme a instrução da rodada: `V9.metal.peak_rss_gb=0.282214` (≤0,284), `V9.metal.startup_s=0.108182`, `V14.rollback_ms=0.696917`, `V12.batch_vs_decode_*` (o ratchet marca `state_over_mlx_floor=1.51914`; o ratchet o trata como informativo), `V15.spec.tokens_per_step_thinking=2.16102`.

As duas métricas V14 extras vêm do artefato sobrescrito pela rodada nova que falhou, e a base também falhou o mesmo Crit(d). `V15.spec.decode_tok_s_off=97.3992` é uma queda de 1,5% contra o best `98.901`, **fora da lista de pré-existentes autorizados**; o gate V15 absoluto passou (97,399 > 96). O artefato no commit do worker tinha `100.5343`, de modo que a substituição do artefato às 08:12 introduziu variabilidade e não isola uma regressão da IDXm. Essa métrica deve ser refeita em pareamento base/novo antes de ser classificada; não a considero regressão demonstrada.

## Problemas / ressalvas

| Severidade | Arquivo:linha | Problema |
|---|---|---|
| **Média — performance, não conclusiva** | `engine/crates/gpu/src/metal_engine.rs:1100-1150`; `engine/crates/gpu/src/spec.rs:2483-2560` | O A/B agregado mostra decode novo mais lento, mas clock, workload e n não permitem atribuição. Medir como descrito acima antes de fechar regressão. |
| **Média — transparência do relatório** | `docs/tasks/_worker_reports/IDXm.md:89-91` | O worker lista `idxj_verify_identity` como PASS, mas omite os hashes `f33bb1fa13d4e76b` (novo) e `f04a2a63e7bba900` (base/legado), que são a evidência central da identidade condicional ao prefill. |
| **Média — ratchet não esclarecido** | `docs/tasks/_runner/ratchet.py:101-129`; `docs/tasks/TASK-003-artifacts/bench_V15.json` | `V15.spec.decode_tok_s_off=97.3992` está 1,5% abaixo do best e não consta entre as pré-existentes autorizadas; requer A/B base/novo pareado. Não é regressão demonstrada. |
| **Baixa — limite/documentação** | `engine/crates/gpu/src/prefill.rs:84-93`; `engine/crates/gpu/src/metal_engine.rs:643-690` | `LLMH_PREFILL_CHUNK` aceita no máximo 4096, mas `chunk+127` permite chunk efetivo 4223. Sem impacto no default 1024. |
| **Informativa — pendência do owner** | `engine/crates/gpu/tests/idxm_prefill.rs:879-987` | A guarda E1(b) de 8K/32K é uma exceção explícita e pendente de aprovação do owner; não é E1(b) estrita. |

## Conclusão

Os gates de correção e paridade passaram; a exceção E1(b) de 8K/32K está explicitamente autorizada e pendente apenas do owner. Não encontrei trapaça de limiar, identidade circular, `#[ignore]` indevido, não-determinismo na ordenação MoE, overflow no kernel compartilhado nem estado pós-prefill incorreto.

O V14 de tempo falhou no absoluto, mas não há regressão atribuível à IDXm: a base falha o mesmo critério e o novo passa em uma repetição. A identidade nova é uma divergência causada pelo estado numérico do prefill; o modo legado reproduz bit a bit o verify e o spec da base. A queda observada no decode não é conclusiva por clock, workload e n; fica registrada como problema de performance a medir, sem capacidade de reprovar o veredito por evidência inconclusiva.

VERDICT: PASS
