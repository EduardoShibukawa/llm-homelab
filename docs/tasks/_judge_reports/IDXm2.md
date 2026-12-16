# JUDGE-IDXm2 — auditoria independente

## Escopo e método

Auditoria da fatia IDXm2 sobre a cópia congelada `/tmp/tidx-judge-m2` (tag `judge-IDXm2`, commit `3afda90`) e dos dados brutos em `/tmp/tidx-judge-m2-logs/raw`.

Respeitei a restrição: não rodei `cargo test`, servidor, benchmark nem qualquer carga de GPU. Usei somente leitura de fonte/logs, `git diff`, hashes de arquivos e recálculos Python leves com a biblioteca padrão.

O recálculo foi independente dos resumos do worker:

- **servidor:** parsei as linhas `spec:` de `raw/main/*.server.log`; em cada servidor/contexto descartei a primeira requisição (warmup) e calculei medianas de `engine_tok_s`, `total`, `verify_gpu` e `drafted/steps`;
- **clock:** cruzei `raw/main/gf.csv` com `raw/main/times.txt` e fiz a média de `avg_active_mhz` nas amostras com `active_pct > 50`;
- **pareado:** li diretamente `raw/paired_*.csv`, excluí a rodada 0 e calculei a mediana das razões individuais `a_ms/b_ms`; para verify, conservei apenas pares com `drafted_a=drafted_b=2`;
- **in-process:** refiz as medianas de ms e clock local a partir de `raw/inproc_*.csv` e `raw/inproc_*.gf.csv`.

## Resumo

A alegação central, entendida como **“não foi demonstrada regressão de decode atribuível ao prefill novo”**, está sustentada pelos dados para 1K e 8K. As razões pareadas do A/B 1K são compatíveis com o controle A/A, o 8K pareado fica próximo de 1, e a mudança de produção é inerte por default.

Não encontrei finding crítico/alto. Há ressalvas de escopo e de linguagem: os dados não provam que A é literalmente `<= B` em cada estimativa, cobrem um prompt por contexto e não cobrem 32K; e a queda anterior é compatível com os quatro confundidores citados, mas não é atribuída causalmente a um deles de forma única.

## Números conferidos

| Local do relatório | Valor publicado | Recálculo independente | Fonte bruta |
|---|---:|---:|---|
| §3, 1K A | n=16; 75,47 tok/s; 24,13 ms/passo; 21,01 ms verify GPU; 1,08 drafted/steps | idêntico, após arredondamento | `raw/main/{A_a,A_b,A_c,A_d}.server.log` + `raw/main/gf.csv` |
| §3, 1K B | n=16; 82,98 tok/s; 22,66 ms/passo; 19,82 ms verify GPU; 1,09 drafted/steps | idêntico, após arredondamento | `raw/main/{B_a,B_b,B_c,B_d}.server.log` + `raw/main/gf.csv` |
| §3, 8K A | n=15; 72,66 tok/s; 23,28 ms/passo; 20,52 ms verify GPU; 1,11 drafted/steps | idêntico, após arredondamento | `raw/main/{A_a,A_b,A_c,A_d}.server.log` |
| §3, 8K B | n=16; 68,85 tok/s; 26,70 ms/passo; 23,09 ms verify GPU; 1,43 drafted/steps | idêntico, após arredondamento | `raw/main/{B_a,B_b,B_c,B_d}.server.log` |
| §3, clock | A_a=1261 MHz; B_c=807 MHz | idêntico | `raw/main/gf.csv`, `raw/main/times.txt`; cross-check em `raw/main_agg.txt:1` |
| §3, aceitação com depth=1 | 1K A=0,680, B=0,680; 8K A=0,658, B=0,658 | medianas `accepted/steps`: 1K 0,6803/0,6803; 8K 0,65789/0,65789 | `raw/main/{A1_a,A1_b,A1_c,B1_a,B1_b,B1_c}.server.log` |
| §4.2, A/A 1K | forçado 1,0145; greedy 0,9949; verify k=2 0,9885 | 1,014475; 0,994921; 0,988527 | `raw/paired_decode_1k_aa.csv`; resumo em `raw/paired_decode_1k_aa.log:71-75` |
| §4.2, A/B 1K, 4 rodadas | forçado 1,0155; greedy 0,9482; verify k=2 1,0160 | 1,015506; 0,948178; 1,015965 | `raw/paired_decode_1k.csv`; `raw/paired_decode_1k.log:72-74` |
| §4.2, A/B 1K, réplica de 6 rodadas | forçado 1,0137; greedy 0,9909; verify k=2 0,9957 | 1,013733; 0,990865; 0,995675 | `raw/paired_decode_1k_ab6.csv`; `raw/paired_decode_1k_ab6.log:71-75` |
| §4.2, A/B 8K | forçado 0,9921; greedy 1,0061; verify k=2 0,9961 | 0,992117; 1,006075; 0,996083 | `raw/paired_prefill_8k.csv`; `raw/paired_prefill_8k.log:72-74` |
| §4.1, decode M=1 1K | A 13,34 ms @1231 MHz; B 13,21 ms @1292 MHz | 13,336/1231,33; 13,205/1292,00 | `raw/inproc_decode_1k.csv` + `raw/inproc_decode_1k.gf.csv` |
| §4.1, decode M=1 8K | A 16,72 ms @854 MHz; B 16,55 ms @805 MHz | 16,724/853,67; 16,547/804,67 | `raw/inproc_prefill_8k.csv` + `raw/inproc_prefill_8k.gf.csv` |

Também refiz as medianas por rodada do decode forçado:

- A/B 1K, 4 rodadas: `1,0828, 0,9515, 1,0205, 1,0116`;
- A/B 1K, réplica: `1,0038, 1,0240, 1,0246, 1,0145, 1,0154, 0,9985`;
- A/A 1K: `0,9882, 1,0314, 0,9565, 1,0289, 1,0565, 1,0075`.

A diferença entre o A/B replicado e o A/A no ponto central (1,0137 versus 1,0145) é de cerca de 0,1 ponto percentual, muito menor que a dispersão entre rodadas. As médias geométricas dão a mesma leitura: 1,0090 no A/B replicado e 1,0015 no A/A para o decode forçado.

## Verificação do controle A/A

**PASS.**

- `raw/paired_decode_1k_aa.log:71` registra `B_ENV=LLMH_IDXM2_NOOP=1`; `raw/paired_decode_1k_ab6.log:71` registra `B_ENV=LLMH_IDXM_LEGACY_QSA=1`.
- Ambos executam o mesmo `decode_paired`, prompt `decode_1k`, 64 tokens, depth 2 e 6 rodadas medidas: n=384 para forced/greedy e n=162 para verify k=2. Os dois logs apontam o mesmo target `idxm2_decode_ab-20cb96e077f89e3d`, sem recompilação entre as execuções.
- `LLMH_IDXM2_NOOP` não tem nenhuma referência no código do repositório; portanto, no A/A, o B abre pelo mesmo caminho default do A.
- `engine/crates/gpu/tests/idxm2_decode_ab.rs:535-551` abre A antes, aplica `LLMH_IDXM2_B_ENV` somente ao B e o remove depois da abertura. `engine/crates/gpu/src/metal_engine.rs:305` captura `LLMH_IDXM_LEGACY_QSA` na abertura, de modo que os dois lados ficam efetivamente distintos no A/B e iguais no A/A.

Ressalva: o A/A foi uma execução separada do A/B, não intercalada, na mesma janela temporal, com o mesmo binário e as mesmas opções de teste.

## Verificação da flag `LLMH_IDXM2_INDEXER_STEP_ROWS`

**PASS.**

O diff solicitado `80db8ef~2..judge-IDXm2 -- engine/crates/gpu/src/metal_engine.rs` mostra somente:

1. a inclusão de `indexer_step_rows()`;
2. a troca da constante `INDEXER_STEP_ROWS` por esse getter no caminho novo.

Evidência estática:

- `engine/crates/gpu/src/metal_engine.rs:90`: o default continua sendo `INDEXER_STEP_ROWS = 4`;
- `engine/crates/gpu/src/metal_engine.rs:92-101`: env ausente, inválido ou fora de 1..=4096 retorna 4;
- `engine/crates/gpu/src/metal_engine.rs:362-373`: no ramo legado continua `attach_indexer`, com 1024 linhas; a getter só entra no caminho novo;
- `engine/crates/gpu/src/blk_qsa.rs:187-212`: o parâmetro dimensiona apenas o scratch do indexer; não muda fórmula, seleção, ordenação ou estado matemático.

Logo, sem a env, o valor efetivo continua 4 e não há mudança de comportamento default ou de matemática.

## Verificação da justiça do teste pareado

**PASS com ressalva de baixa severidade.**

- `engine/crates/gpu/tests/idxm2_decode_ab.rs:559-601`: a sequência forçada é a mesma nos dois motores; a razão só entra após a rodada 0; o conteúdo greedy é mantido separado.
- `engine/crates/gpu/tests/idxm2_decode_ab.rs:565,583-597`: a ordem de execução dos passos A/B inverte a cada rodada; a rodada 0 é aquecimento e é descartada.
- `engine/crates/gpu/tests/idxm2_decode_ab.rs:613-646`: verify só entra na razão quando ambos draftaram 2, evitando comparar profundidades diferentes.
- O arquivo é um teste de integração novo; ele não altera kernels nem rotinas de produção. A única alteração de produção é a capacidade diagnóstica do scratch verificada acima.

Ressalva: em `engine/crates/gpu/tests/idxm2_decode_ab.rs:569-570` e `613-614`, o prefill é sempre A e depois B; somente a ordem de decode/spec é alternada. O A/A não cobre essa assimetria específica de ordem de prefill. Isso reduz a força de uma afirmação causal sobre DVFS, embora não invalide a equivalência observada entre A/B e A/A.

## Achados por severidade

| Severidade | Arquivo:linha | Achado |
|---|---|---|
| **Média — atribuição causal mais forte que a prova** | `docs/tasks/_worker_reports/IDXm2.md:9-13`; `docs/benchmarks/2026-12-16-idxm2-decode-ab.md:15-21` | Clock, profundidade adaptativa, DVFS e texto diferente são confundidores plausíveis e vários são corroborados: clock de 807 a 1261 MHz; `drafted/steps` 8K de 1,11 (A) contra 1,43 (B); B com clock maior em 1K no teste in-process; e textos divergentes nos logs do cliente. Entretanto, esses experimentos não identificam uma causa única da queda 91→83 do juiz anterior. A formulação tecnicamente defensável é “regressão não demonstrada, com explicações plausíveis”, não atribuição causal comprovada. O próprio juiz anterior já classificou o A/B antigo como não conclusivo (`docs/tasks/_judge_reports/IDXm.md:142-149`). |
| **Baixa — “A=B”/“não mais lento” literal** | `docs/tasks/_worker_reports/IDXm2.md:7,13,102-106` | Na estimativa pontual do decode forçado 1K, A é 1,37–1,55% mais lento que B, não literalmente igual ou mais rápido. Como o A/A mede 1,4475%, a diferença é indistinguível do ruído do método. No primeiro greedy, a razão A/B de 0,9482 significa A 5,18% mais rápido que B, ainda não indicando regressão do A. A conclusão principal — “regressão não demonstrada” — está correta; “A=B” deve ser entendido como equivalência dentro do ruído, não igualdade numérica. |
| **Baixa — afirmação imprecisa sobre as razões 8K** | `docs/tasks/_worker_reports/IDXm2.md:109-111` | A frase “todas as razões ficam em 0,992–1,006” vale para os três agregados da tabela, mas não para as medianas por rodada: no CSV 8K, forced varia `0,9768–1,0122`, greedy `0,9717–1,0376` e verify `0,9763–1,0158`. Isso não muda a conclusão agregada, mas a frase deve dizer “razões agregadas”. |
| **Baixa — cobertura e generalização** | `docs/tasks/_worker_reports/IDXm2.md:150-154`; `engine/crates/gpu/tests/idxm2_decode_ab.rs:565-646` | Há um prompt por contexto, 4–6 rodadas e posições correlacionadas; não há 32K nem replicação por prompt. O resultado sustenta “não demonstrada” para 1K/8K observados, não uma garantia para todo prompt ou contexto. A pendência de 32K está declarada no relatório. |
| **Baixa — ordem de prefill não alternada** | `engine/crates/gpu/tests/idxm2_decode_ab.rs:569-570,613-614` | O pareamento alterna a ordem do decode, mas não a ordem do prefill. Como o prefill legado é muito mais longo, uma melhoria futura deveria alternar também o prefill e/ou registrar o clock por passo. |
| **Informativa — A/A não intercalado** | `raw/paired_decode_1k_aa.log:71-75`; `raw/paired_decode_1k_ab6.log:71-75` | A/A e A/B são o mesmo teste/binário e mudam apenas `LLMH_IDXM2_B_ENV`, mas foram execuções consecutivas, não simultâneas. Isso ainda calibra o método, com a limitação temporal já registrada acima. |

## Conclusão

Os números publicados nos três conjuntos pedidos são reproduzíveis. O A/B pareado e o controle A/A concordam dentro do ruído do próprio método; o 8K pareado fica entre 0,9921 e 1,0061 nas três métricas agregadas. O controle A/A usa de fato o mesmo teste e muda apenas o ambiente do B; a flag diagnóstica não altera o default; e o teste alterna a ordem dos passos, descarta a rodada de aquecimento e usa a mesma sequência forçada nos dois motores.

A conclusão correta é: **não há regressão de decode atribuível ao prefill novo demonstrada nos prompts 1K/8K medidos**. As quatro explicações para a queda anterior são hipóteses corroboradas, não uma causa causal única; e os dados não permitem afirmar que A é estritamente mais rápido ou igual em cada rodada.

VERDICT: PASS
