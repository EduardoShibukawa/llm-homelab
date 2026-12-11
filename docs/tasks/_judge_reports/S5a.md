# Juiz S5a — 40 camadas, prefill, logits

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

Raiz: `/Users/shibuka/Projetos/llm-homelab`

Lidos: plano autoritativo (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, convenções comuns, seção S5a, seção 3 e item 1 da tabela do MVP-α), specs do worker (`docs/tasks/_worker_specs/S5a.md` e `COMMON.md`), relatório do worker (`docs/tasks/_worker_reports/S5a.md`), código da fatia e dependências (`engine/crates/model/src/{model40.rs,moe_block.rs,decoder.rs,qsa.rs,gdn.rs,top_head.rs}`, `engine/crates/model/tests/parity_s5a_full.rs`, `engine/crates/harness_io/src/metrics.rs`), artefato `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json`, research read-only `docs/reference/mlx-0.32.2-quantized-dispatch.md` e referência MTPLX em `/tmp/mtplx-clean-v2/mtplx`.

## 1. Comandos executados pelo juiz

### 1.1 Gate oficial S5a

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l \
  cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture
```

Exit code: **101**. Trechos relevantes da execução do juiz:

```text
{"test":"S5a.P2.embedding.Bf16Emu","tensor":"P2/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P3.embedding.Bf16Emu","tensor":"P3/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P2.teacher_forced.layer_23.Bf16Emu.own_routing","tensor":"layer_23_prefill_layer_out","rel_l2":0.02783230705584701,"max_abs":0.3017578125,"cos":0.9996126069027033,"pass":false}
{"test":"S5a.P1.logits.Bf16Emu","tensor":"logits_last","rel_l2":0.06160378685242328,"max_abs":0.8203125,"cos":0.9984962126784538,"pass":false}
{"test":"S5a.P3.logits.Bf16Emu","tensor":"global_prefill_logits","rel_l2":0.17336031983010844,"max_abs":11.546875,"cos":0.9850291153529445,"pass":false}
{"elapsed_seconds":83.381515083,"f32_informational_p2_failures":19,"own_routing_informational_failures":2,
 "p1_pass":false,"p2_comparisons":40,"p2_failures":8,
 "p2_worst":{"rel_l2":0.02783230705584701,"tensor":"layer_23_prefill_layer_out"},
 "p3_eligible_positions":149,"p3_mean_kl":0.16835170846628472,"p3_near_ties_excluded":7,
 "p3_prefill_seconds":33.914929,"p3_top1_accuracy":0.9261744966442953,"pass":false,"test":"S5a"}
Error: S5a parity failures: ["…layer_12… 2.043124715e-2", "…layer_13… 1.832969047e-2",
 "…layer_16… 1.023587931e-2", "…layer_17… 2.591391919e-2", "…layer_21… 1.400653879e-2",
 "…layer_23… 2.783230706e-2", "…layer_25… 1.572458098e-2", "…layer_26… 2.225889058e-2",
 "S5a.P1.logits.Bf16Emu… 6.160378685e-2", "S5a.P3.logits.Bf16Emu… 1.733603198e-1"]
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 83.56s
83.63 real
32593313792  maximum resident set size
```

O `compare_S5a.json` foi relido após a execução e contém `pass:false`, 10 falhas e os limites intactos: `rel_l2_limit=0.01`, `kl_limit=0.001`, `top1_accuracy_limit=0.995`.

### 1.2 Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

Exit code: **0**. Todos os blocos executados terminaram com `test result: ok`; zero falhas. O teste real do pack permaneceu corretamente `ignored` fora do gate explícito.

### 1.3 Regressões exigidas pela spec de correção

Executadas sequencialmente sob o mesmo lock:

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3b_moe -- --ignored --nocapture
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3c_gdn -- --ignored --nocapture
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4b_qsa -- --ignored --nocapture
```

Resultados: **exit 0 nos três**.

```text
parity_s3b_moe: {"test":"parity_s3b_moe","compare_json":"…/compare_S3b.json","pass":true}
parity_s3c_gdn: {"elapsed_seconds":0.37850475,"pass":true,"test":"S3c"}
parity_s4b_qsa: test result: ok. 1 passed; 0 failed
```

Também rodei a regressão da dependência S4c, que exercita o MoE alterado:

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4c_layers04 -- --ignored --nocapture
```

Exit code: **0**; `{"comparisons":11,"failures":0,"pass":true,"test":"S4c"}`.

### 1.4 Probe de fidelidade do roteador

```bash
lockf -k /tmp/llmh-pack.lock \
  /Users/shibuka/Projetos/mtplx/.venv/bin/python /tmp/s5a-probes/s5a_argprobe.py
```

Exit code: **0**:

```text
rows=12288 set_mismatches=0 order_mismatches=0 boundary_ties=369
all-equal tie -> highest 8 indices: True
argpartition output order for the first all-equal row: [248, 249, 250, 251, 252, 253, 254, 255]
PROBE_ARGPROBE_OK
```

O gate permanente também mediu as 7 camadas P2 capturadas: 5886–5888/5888 células bit-exatas por camada e top-8 idêntico em 23/23 linhas em cada camada.

### 1.5 Conferência independente da regra de quase-empate de P3

Reli `P3/global_prefill_logits.npy` e P1 diretamente, sem confiar apenas no teste:

```text
P3 shape (156, 248320)
P3 near_tie_count 7 positions [31, 40, 50, 66, 88, 110, 147]
P3 near_tie_margins [0.125, 0.125, 0.125, 0.0625, 0.0, 0.0, 0.125]
P1 shape (248320,) top1 11 top5 [11, 4858, 0, 321, 660]
```

A exclusão das 7 posições coincide exatamente com a implementação do gate; o denominador 149 e `top1_matches=138` não foram inflados.

## 2. Critérios de aceite, um a um

| Critério | Limite | Medido pelo juiz | Resultado |
|---|---:|---:|---|
| Gate oficial S5a | deve passar | exit 101, `test result: FAILED` | **FALHA** |
| P2: 40 camadas teacher-forced | todas com `rel_l2 ≤ 1e-2` | 32/40 passam; pior L23 `0.0278323071` | **FALHA** |
| P1: top-1 | exatamente 11 | referência 11; candidato 11 | OK |
| P1: KL | `≤ 1e-3` | Bf16Emu `0.005665803003478503` (5,67×) | **FALHA** |
| P3: KL médio | `≤ 1e-3` | `0.16835170846628472` (168×) | **FALHA** |
| P3: top-1 elegível | `≥ 0.995` | 138/149 = `0.9261744966442953`; 11 trocas | **FALHA** |
| P3: logits | `rel_l2 ≤ 1e-2` | `0.17336031983010844`; `max_abs=11.546875` | **FALHA** |
| Fallback F32 se Bf16 falhar | não pode mascarar falha | F32 também falha P2 (19/40) e P3 (`rel_l2=0.1811745`, KL `0.1447968`, top-1 `0.8993289`); P1 F32 passa | **FALHA** |
| P2: lista da pior camada | obrigatória | L23: `rel_l2=0.02783230705584701`, `max_abs=0.3017578125`, `cos=0.9996126069027033` | OK |
| Correção do roteador: empate na fronteira | índice maior; probe ≥10 mil linhas | 12.288 linhas, 369 empates de fronteira, 0 divergências de conjunto/ordem; teste permanente 23/23 linhas nas 7 camadas | OK |
| Estrutura `embed → tile×4 → 40 layers → mixer → lm_head` | fidelidade MTPLX | implementado em `model40.rs:78-91`; config do pack: 40 layers, `hc_count=4`, `tie_word_embeddings=false`; sem `model.norm` | OK |
| Cap de contexto | 2048, erro claro | `MAX_CONTEXT=2048`; `validate_prefill_ids` com mensagem contendo 2048; unitário verde | OK |
| Tempo de prefill P3 | medir | `33.914929 s` | OK |
| RSS de pico | medir | `32.593.313.792 bytes` ≈ 30,35 GiB | OK |
| `cargo test --workspace` | verde | exit 0, zero falhas | OK |
| Regressões S3b/S3c/S4b/S4c | verdes | todas exit 0 | OK |
| Artefato `compare_S5a.json` | gravado e honesto | `pass:false`, 10 falhas, limites intactos | OK |

As 8 camadas P2 que falham são L12 (`0.0204312472`), L13 (`0.0183296905`), L16 (`0.0102358793`), L17 (`0.0259139192`), L21 (`0.0140065388`), L23 (`0.0278323071`), L25 (`0.0157245810`) e L26 (`0.0222588906`).

## 3. Auditoria de fidelidade e busca de trapaças

### 3.1 O que está correto

- **Limiares não relaxados:** `REL_L2_LIMIT=1e-2`, `KL_LIMIT=1e-3` e `TOP1_LIMIT=0.995` em `parity_s5a_full.rs:17-19`; o teste termina com `ensure!(failures.is_empty(), ...)`.
- **Teste real, não stub:** abre o pack real, valida shapes dos dumps, roda as 40 camadas e calcula P1/P3 pelo caminho de produção. Os modos F32 são claramente marcados como informativos.
- **Sem cópia da referência como saída:** `model40.rs` e `moe_block.rs` não leem `.npy`, dumps, `compare_*` nem variáveis de ambiente de referência. O caminho P1/P3 usa somente ids como entrada teacher-forced.
- **Sem `#[ignore]` indevido:** em `parity_s5a_full.rs` há um único ignore, no teste real de pack exigido pelo gate.
- **Sem valores de saída hard-coded:** P1 exige top-1 11 conforme o plano; não há vetores de logits/ativação embutidos.
- **Sem `+1` em norms:** o embedding/HC/GDN usam os pesos do pack sem deslocamento artificial.
- **Sem peso f32 materializado >64 MiB:** QLinear/MoeLinear dequantizam por linha; o maior tensor f32 é a saída contratual de logits `[156,248320]`, não um peso.
- **Desempate do roteador corrigido:** `select_topk`/`mlx_topk_order` usam índice maior no empate de fronteira e preservam a ordem do `argpartition`; o probe de 12.288 linhas passou.
- **Arquivos:** por mtime, os únicos fontes alterados pelo worker na S5a foram `model40.rs`, `moe_block.rs` e `parity_s5a_full.rs`; `moe_block.rs` estava expressamente autorizado. O relatório e `compare_S5a.json` foram gravados como exigidos. Não encontrei edição não autorizada pelo worker.

### 3.2 Fidelidade que ainda não fecha

O plano/worker spec exige fidelity ao despacho MLX 0.32.2 em **QSA, MoE e GDN**, separando `qmv` (pesos desquantizados em float) de `qmm` (pesos materializados em bf16). O estado atual não satisfaz integralmente essa exigência:

1. **MoE — condição do `gather_qmm_rhs` incorreta.** Em `moe_block.rs:206-217`, a condição é `rows == 1 && total_pairs >= 16 && sorted && total_pairs / NUM_EXPERTS >= 4`. Aqui `rows` é o batch **por expert** (`batch_rows`, `moe_block.rs:581-586`), não o número de pares do `gather_qmm`. A referência decide pelo total `R=rows_token*8`; com E=256, P3 tem R=1248 e R/E=4, portanto deve usar `gather_qmm_rhs`, mas o código só pode entrar no ramo quando há exatamente um token roteado para um expert. P3 está, portanto, no caminho errado.
2. **GDN — não há despacho qmv/qmm.** `gdn.rs:122-135` chama `QLinear::forward` diretamente para todas as projeções, tanto em M=1 quanto em prefill M=23/156. O prefill deveria usar qmm com pesos bf16; o decode M=1 deveria usar qmv com dequantização float. A nota do coordenador adicionada à spec exige essa correção e a regressão S3c.
3. **Aritmética do kernel ainda não reproduzida.** O ramo qmv de QSA (`qsa.rs:289-291`) cai no dot escalar genérico, e a redução split-K de QSA/MoE (`qsa.rs:364`, `moe_block.rs:257`) é uma soma sequencial genérica, não as reduções `col_reduce_small`/`col_reduce_looped` do MLX. Isso é coerente com o sintoma medido: P1 F32 passa (KL `0.0003402067`), mas Bf16Emu falha (KL `0.0056658030`).

## 4. Problemas encontrados e correção exigida

1. **BLOQUEANTE — o gate oficial e os critérios de aceite não passam.** P2 fecha 32/40; P1 KL é 5,67× o limite; P3 KL é 168×, top-1 é 92,62% contra 99,5% e `rel_l2` é 17,34×. Correção exigida: tornar as 40 camadas e a cadeia livre P1/P3 dentro dos limites, sem relaxar métricas.

2. **BLOQUEANTE — despacho do `gather_qmm` do MoE incorreto para P3.** Correção exigida em `engine/crates/model/src/moe_block.rs:206-217,581-586`: usar `R = total token×top_k`, `sorted = R>=64`, `R>=16` e `R/E>=4`; no regime R/E>=4 emular `gather_qmm_rhs` (peso bf16, accum f32 sequencial), mantendo `gather_qmv` para P2 (R=184, R/E=0). Rodar novamente S3b/S4c/S5a.

3. **BLOQUEANTE — despacho qmv/qmm ausente no GDN.** Correção exigida em `engine/crates/model/src/gdn.rs:122-135`: implementar o regime M=1/qmv versus M>=13/qmm conforme shapes reais, com a aritmética bf16 do qmm e reexecutar S3c/S4c/S5a.

4. **MAIOR — o caminho qmv/qmm ainda não reproduz a aritmética do kernel MLX.** Correção exigida em `moe_block.rs` e `qsa.rs`: usar as receitas exatas de `docs/reference/mlx-0.32.2-quantized-dispatch.md` para qmv, qmm e reduções split-K, medindo-as contra o MLX. O sintoma P1 Bf16Emu pior que F32 precisa ser corrigido, não documentado como limite.

5. **MENOR — metadado de tolerância do teste de roteador inconsistente.** `parity_s5a_full.rs:166-179` chama `2^-17` de “1 ULP bf16”; nessa faixa o ULP BF16 é da ordem de `2^-16`. A tolerância efetiva continua pequena e o top-k foi exato, portanto isto não altera o veredito, mas o nome/limiar deve ser corrigido.

6. **MENOR — `forward_layers_impl` recarrega cada `DecoderLayer` e relê `config.json` dentro do laço** (`model40.rs:284-285`). Não viola aceite, mas aumenta o prefill e será custo por token no S5b; recomenda-se cachear as camadas.

## 5. Conclusão

A correção do roteador exigida foi implementada e comprovadamente reproduz o desempate do MLX; o embedding é exato, a cadeia estrutural está correta, os limiares não foram relaxados, o JSON é honesto e o workspace/regressões estão verdes. Porém o gate de paridade continua falhando, com falhas objetivas em P2, P1 e P3. Além disso, a correção adicional de despacho qmv/qmm que consta da spec vigente não foi implementada: o MoE seleciona incorretamente o regime do `gather_qmm` em P3 e o GDN não tem despacho algum. Sem esses itens e sem atingir os limites numéricos, a S5a não pode ser aprovada.

VERDICT: FAIL
