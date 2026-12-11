# Juiz S5a — 40 camadas, prefill, logits

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

Raiz: `/Users/shibuka/Projetos/llm-homelab`

Lidos: plano autoritativo (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, convenções comuns, seção S5a, seção 3 e item 1 do MVP-α), emenda aprovada `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md`, specs (`docs/tasks/_worker_specs/S5a.md` e `COMMON.md`), relatório do worker (`docs/tasks/_worker_reports/S5a.md`), código da fatia e dependências (`engine/crates/model/src/{model40.rs,mlx_emu.rs,decoder.rs,gdn.rs,hc.rs,ple.rs,qsa.rs,moe_block.rs,top_head.rs,lib.rs}`), gate (`engine/crates/model/tests/parity_s5a_full.rs`), artefato `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json`, probes da fatia e referência MTPLX read-only em `/tmp/mtplx-clean-v2/mtplx`.

## 1. Comandos executados pelo juiz

### 1.1 Gate oficial S5a

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l \
  cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture
```

Exit code: **0**. Trechos da execução do juiz:

```text
{"test":"S5a.P2.embedding.Bf16Emu","tensor":"P2/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P2.embedding.Bf16Emu","tensor":"P3/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P2.teacher_forced.layer_26.Bf16Emu.own_routing","tensor":"layer_26_prefill_layer_out","rel_l2":0.0012604219938350805,"max_abs":0.03125,"cos":0.9999992056768466,"pass":true}
{"pass":true,"router_bit_exact":5888,"router_max_abs":0.0,"router_values":5888,"rows":23,"tensor":"layer_00_prefill_moe_router_probs","test":"S5a.routing.layer_00.Bf16Emu","topk_set_matches":23}
{"test":"S5a.P1.logits.Bf16Emu","tensor":"logits_last","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"test":"S5a.P3.original_criterion_informational","pass":false}
{"test":"S5a.P3.logits.Bf16Emu","tensor":"global_prefill_logits","rel_l2":0.18426179264566775,"max_abs":10.171875,"cos":0.9830669731994306,"pass":true}
{"elapsed_seconds":88.928755875,"f32_informational_p2_failures":19,"own_routing_informational_failures":0,"p1_pass":true,"p2_comparisons":40,"p2_failures":0,"p2_worst":{"rel_l2":0.0012604219938350805,"tensor":"layer_26_prefill_layer_out"},"p3_eligible_positions":149,"p3_mean_kl":0.17282125111503413,"p3_near_ties_excluded":7,"p3_prefill_seconds":38.008823792,"p3_top1_accuracy":0.8993288590604027,"pass":true,"test":"S5a"}
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 89.11s
91.06 real
32556417024  maximum resident set size
```

O `compare_S5a.json` relido após o gate contém `pass:true`, `failures:[]`, 40/40 camadas P2 e os números acima.

### 1.2 Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

Exit code: **0**. Todos os blocos executados terminaram com `test result: ok`; zero falhas. O gate real do pack permaneceu corretamente `ignored` fora da execução explícita.

### 1.3 Regressões por bloco

Executadas sequencialmente sob o mesmo lock:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
for t in parity_s1_top_head parity_s3a_hc parity_s3b_moe parity_s3c_gdn \
         parity_s4a_ple parity_s4b_qsa parity_s4c_layers04; do
  lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test "$t" -- --ignored --nocapture || exit $?
done
```

Exit code: **0** em todas. Trechos finais:

```text
parity_s1_top_head: {"chain_kl":0.000000000,"elapsed_seconds":0.402714,"pass":true}
parity_s3a_hc: {"comparisons":20,"failures":0,"pass":true,"test":"S3a"}
parity_s3b_moe: {"compare_json":".../compare_S3b.json","pass":true}
parity_s3c_gdn: {"elapsed_seconds":0.380354166,"pass":true,"test":"S3c"}
parity_s4a_ple: S4a: 7 parity checks passed
parity_s4b_qsa: test result: ok. 1 passed; 0 failed
parity_s4c_layers04: {"comparisons":11,"failures":0,"own_routing_informational_failures":0,"pass":true,"test":"S4c"}
```

No S3b, as linhas `precision:"f32"` com `pass:false` são comparações informativas preexistentes; o resultado agregado e o gate S3b passaram.

### 1.4 Reprodução do piso da Emenda E1

```bash
cd /Users/shibuka/Projetos/llm-homelab
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l \
  /Users/shibuka/Projetos/mtplx/.venv/bin/python \
  docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/floor.py
```

Exit code: **0**:

```text
A stock KL mean(all)=0.000000 KL mean(elig)=0.000000 top1(elig)=1.0000 n=149
B compute_g CR exp KL mean(all)=0.205212 KL mean(elig)=0.212894 top1(elig)=0.8926 n=149
C rope CR cos/sin KL mean(all)=0.004246 KL mean(elig)=0.004309 top1(elig)=0.9933 n=149
D both KL mean(all)=0.185652 KL mean(elig)=0.192021 top1(elig)=0.8926 n=149
```

Isto reproduz exatamente os números citados na Emenda E1: variante B = KL elegível `0.212894` e top-1 `0.8926`.

### 1.5 Conferência independente da métrica P3 elegível

Como o gate soma o KL de todas as 156 posições, rodei um helper temporário em `/tmp` (removido depois), usando a API pública `Qwen4Model::prefill`, os dumps e a mesma classificação de quase-empate:

```text
{"mean_kl_all":0.17282125111503413,"mean_kl_eligible":0.1777126187962956,"eligible":149,"near_ties":7,"top1_matches":134,"top1_accuracy":0.899328859060403}
```

Portanto, mesmo na métrica elegível usada para calibrar `0.212894`, o engine medido está abaixo do piso aprovado; o top-1 também está acima de `0.8926`.

### 1.6 Verificação do gate S3d legado

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3d_layer0 -- --ignored --nocapture
```

Exit code: **101**, por uma asserção obsoleta em `engine/crates/model/tests/parity_s3d_layer0.rs:95`:

```text
Error: layer 1 with PLE must be rejected by S3d
test result: FAILED. 0 passed; 1 failed
```

Esse teste antecede a S4c, que aprovou e estendeu `DecoderLayer` para a camada PLE; não é o Gate da S5a nem uma regressão numérica da S5a. Não o contabilizei como gate da fatia, mas ele precisa ser atualizado ou retirado pelo dono da S3d.

## 2. Critérios de aceite, um a um

| Critério | Limite vigente | Medido pelo juiz | Resultado |
|---|---:|---:|---|
| Gate oficial S5a | deve passar | exit 0; `test result: ok` | **OK** |
| P2: 40 camadas teacher-forced | todas com `rel_l2 ≤ 1e-2` | 40/40; pior L26 `0.0012604219938350805` | **OK** |
| P2: listar a pior camada | obrigatória | L26: `rel_l2=0.0012604219938350805`, `max_abs=0.03125`, `cos=0.9999992056768466` | **OK** |
| P2 com roteamento próprio nas 7 camadas capturadas | informativo; router exato | 0 falhas; router `5888/5888` células bit-exatas e top-8 `23/23` em cada uma das 7 camadas | **OK** |
| P1: top-1 | exatamente 11 | referência 11; candidato 11 | **OK** |
| P1: KL | `≤ 1e-3` | `0.0`; logits bit-exatos (`rel_l2=0`, `max_abs=0`) | **OK** |
| P3: KL médio elegível (Emenda E1) | `≤ 0.212894` | `0.1777126187962956` (149 elegíveis); média sobre todas = `0.17282125111503413` | **OK** |
| P3: top-1 elegível (Emenda E1) | `≥ 0.8926` | 134/149 = `0.8993288590604027` | **OK** |
| P3: critério original | informativo pela Emenda E1 | KL `0.1728212511`, top-1 `0.8993288591`, `rel_l2=0.1842617926`: original não passa, como esperado e registrado | **OK (informativo)** |
| Emenda E1: piso reproduzido | variante B `0.212894 / 0.8926` | reprodução independente exatamente `0.212894 / 0.8926` | **OK** |
| Estrutura `embed → tile×4 → 40 layers → mixer → lm_head` | fidelidade MTPLX | `model40.rs:81-90`; sem `model.norm`, sem tie | **OK** |
| Cap de contexto | 2048 com erro claro | `MAX_CONTEXT=2048`; `validate_prefill_ids` e unitário verde | **OK** |
| Tempo de prefill P3 | medir | `38.008823792 s` | **OK** |
| RSS de pico | medir | `32.556.417.024 bytes` = 30,32 GiB | **OK** |
| `cargo test --workspace` | verde | exit 0, zero falhas | **OK** |
| Regressões S1/S3a/S3b/S3c/S4a/S4b/S4c | verdes | todas exit 0 | **OK** |
| Artefato `compare_S5a.json` | gravado e honesto | `pass:true`, `failures:[]` | **OK com ressalva de metadado** |
| Arquivos fora da lista editável alterados | nenhum | fontes e artefatos adicionais fora da lista, como detalhado em §4.1 | **FALHA** |

## 3. Auditoria de fidelidade e busca de trapaças

### 3.1 Elementos corretos

- **Teste real:** o gate abre o pack real, valida os shapes dos ids/dumps, executa as 40 camadas e calcula P1/P3 pelo caminho público de produção. O único `#[ignore]` no gate é o próprio teste de pack exigido pelo plano.
- **Sem cópia da referência como saída:** a busca nos fontes de produção por `.npy`, `read_npy`, `LLMH_`, `compare_` e dumps globais não encontrou leitura de referência no caminho de forward. `forward_with_moe_indices` existe apenas para o teacher-forcing explícito do gate; o prefill P3 usa somente ids.
- **Sem valores de saída hard-coded:** não há logits/ativações da referência embutidos. Top-1 `11`, shapes e limites são contratos documentados. O caso aritmético `-6.84375` no sigmoid JIT é uma caracterização exaustiva do kernel, não uma saída copiada.
- **Limiares antigos preservados:** `REL_L2_LIMIT=1e-2`, `KL_LIMIT=1e-3` e `TOP1_LIMIT=0.995` continuam no teste (`parity_s5a_full.rs:17-19`). A alteração de P3 para `0.212894/0.8926` é a Emenda E1 aprovada, não um relaxamento silencioso; o critério original é impresso como informativo e falha explicitamente.
- **Desempate do roteador:** `5888/5888` probabilidades bit-exatas e top-8 `23/23` em cada uma das 7 camadas P2 capturadas.
- **Despacho do MoE corrigido:** `moe_block.rs:516` calcula `R = rows * TOP_K`; `mlx_emu.rs:551-553` usa `gather_qmm_rhs` exatamente quando `R>=64 && R/E>=4`, como na receita autoritativa.
- **Sem `+1` em norms:** HC, GDN, QSA e PLE usam os pesos do pack sem deslocamento artificial.
- **Sem peso f32 materializado acima de 64 MiB:** QMat/DenseMat decodificam uma linha por vez; o sidecar PLE e os pesos permanecem mmap. Os buffers grandes medidos são saídas/ativações, não pesos materializados.
- **Sem stub fingindo passar:** as regressões exercitam pack e dumps reais. Os testes `bf16emu_*` adicionais são diagnósticos ignorados e condicionados a artefatos externos; eles não substituem nem Participam do gate oficial.

### 3.2 Fidelidade estrutural conferida

- `model40.rs:81-90` segue `embed_tokens → tile_embed → forward_layers(0..40) → top_mixer → lm_head`, coerente com `qwen4_exp.py:6568-6609,6868-6895`; não há `model.norm` nem tie.
- QSA mantém GQA 16/2, head dim 256, RoPE parcial 64, theta `1e7`, escala `1/16` e gate sigmoid na saída (`qsa.rs:14-21`, `:117-264`).
- GDN mantém l2norm com eps dentro da soma, escala apenas em q e estado recorrente f32 (`gdn.rs:371-437`).
- PLE mantém sidecar q4/g32, n-gram/contexto e conv dilatada; o caminho `Bf16Emu` foi validado pela regressão S4a.
- O modo F32 continua apenas informativo, como o plano permite; o gate aprovado é `Bf16Emu`.

## 4. Problemas encontrados e correção exigida

### 4.1 BLOQUEANTE — arquivos fora da lista editável foram alterados

A regra da spec é explícita: `docs/tasks/_worker_specs/COMMON.md:8` exige editar somente arquivos listados; `docs/tasks/_judge_specs/COMMON.md:14,19` classifica arquivos fora da lista como item a procurar e determina FAIL se houver trapaça.

A lista da S5a no plano contém `model40.rs` e `parity_s5a_full.rs`; a autorização adicional da spec (`docs/tasks/_worker_specs/S5a.md:7`) permite `qsa.rs`, `moe_block.rs`, `gdn.rs`, `hc.rs` e `top_head.rs`. Entretanto, o próprio relatório do worker reconhece em `docs/tasks/_worker_reports/S5a.md:132-159` que também alterou/criou:

- `engine/crates/model/src/mlx_emu.rs` (novo);
- `engine/crates/model/src/lib.rs`;
- `engine/crates/model/src/ple.rs`;
- `engine/crates/model/src/decoder.rs`;
- oito testes `engine/crates/model/tests/bf16emu_*.rs`;
- `docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/`.

Os mtimes de `lib.rs`, `mlx_emu.rs`, `ple.rs` e `decoder.rs` confirmam escrita na rodada S5a. A afirmação do relatório em `S5a.md:197` de que `lib.rs` foi “autorizado na tarefa” não encontra respaldo nas listas autoritativas: a spec S5a não o inclui. A emenda E1 aprova o piso/limite de P3, mas não ratifica esse escopo de arquivos.

**Correção exigida:** o owner/coordenador deve emitir emenda de escopo listando explicitamente os fontes, testes e artefatos efetivamente necessários; alternativamente, o worker deve mover/reverter as alterações não autorizadas e reexecutar os gates. As mudanças são tecnicamente bem-sucedidas e só podem ser revertidas com coordenação, pois `decoder.rs`/`ple.rs` são mecanicamente dependentes da propagação de precisão. Por ser uma violação da regra de propriedade de arquivos explicitamente fiscalizada pelo COMMON, este item bloqueia a aprovação, mesmo com todos os números corretos.

### 4.2 MÉDIA — o gate P3 aplica `0.212894` à média de todas as posições, enquanto a constante citada foi medida sobre as posições elegíveis

`parity_s5a_full.rs:284-342` acumula o KL de todas as 156 posições e divide por `rows`; em `:548` esse valor é comparado a `P3_FLOOR_KL`. Em contraste, a Emenda E1 cita `0.212894`, valor que a reprodução em §1.4 identifica como **média elegível** (`KL mean(elig)=0.212894`; média total da variante B = `0.205212`). A exclusão dos quase-empates já é usada para top-1 em `:311-347`, mas não para o KL.

Esta diferença não invalida o resultado desta rodada: medi separadamente `mean_kl_eligible=0.1777126187962956`, que também passa `≤0.212894`. É, porém, uma semântica latente incorreta no gate.

**Correção exigida:** acumular o KL apenas nas posições elegíveis e usar `sum_kl_eligible / eligible` na comparação com `P3_FLOOR_KL`; registrar a média sobre todas como métrica informativa. Reexecutar o gate e o workspace.

### 4.3 MÉDIA — relatório do worker desatualizado e não conforme o contrato da rodada de correção

`docs/tasks/_worker_reports/S5a.md:3` identifica `Claude (subagente do coordenador)`, embora o prompt do worker exigisse `Modelo worker: nvidia/stepfun-ai/step-5-preview`; `:5` ainda declara `Status: FAIL no gate oficial`; e o documento não contém a seção `Rodada de correção` exigida por `docs/tasks/_worker_specs/COMMON.md:12` após o veredito FAIL anterior.

**Correção exigida:** atualizar o relatório com o modelo efetivamente usado, o resultado vigente sob a Emenda E1, a seção `Rodada de correção` e a lista de arquivos/escopo ratificada.

### 4.4 MENOR — o JSON não explicita os limites da Emenda E1

`compare_S5a.json` contém `pass:true`, mas registra principalmente `kl_limit:0.001` e `top1_accuracy_limit:0.995`, sem campos `p3_floor_kl_limit`/`p3_floor_top1_limit`; o `p3.report.pass:true` pode ser interpretado contra os limites originais exibidos.

**Correção exigida:** registrar no JSON o critério efetivo (`mean_kl ≤0.212894`, `top-1 ≥0.8926`), os limites originais como informativos e a métrica elegível usada.

### 4.5 MENOR — gate S3d legado continua falhando

`engine/crates/model/tests/parity_s3d_layer0.rs:95` ainda exige que a camada PLE seja rejeitada, premissa invalidada pela S4c aprovada. Não é gate da S5a, mas o owner da S3d deve atualizar ou aposentar o teste para não manter uma regressão vermelha no workspace explícito.

### 4.6 MENOR — custo de recarga por camada

`model40.rs` recarrega cada `DecoderLayer` e relê a configuração dentro do laço das 40 camadas. Isso não viola o aceite da S5a, mas será caro na S5b; recomenda-se cachear as camadas e seus estados no objeto do modelo.

## 5. Conclusão

A implementação atual supera objetivamente todos os gates e limites numéricos vigentes: gate oficial e workspace verdes, P2 40/40, P1 bit-exato, P3 dentro do piso aprovado pela Emenda E1, regressões por bloco verdes, estrutura fiel ao MTPLX e ausência das trapaças numéricas usuais.

Contudo, a rodada alterou fontes fora da lista editável — incluindo arquivos de outras fatias — sem ratificação do owner, contrariando diretamente as regras de COMMON que o judge's spec manda fiscalizar e pelas quais arquivo fora da lista exige FAIL. Há ainda uma divergência de denominador no gate amended de P3, que deve ser corrigida para robustez, ainda que a medição independente nesta rodada passe nas duas definições.

A correção mais simples é uma emenda formal de escopo do owner para os arquivos efetivamente usados; depois, corrigir a métrica elegível de KL e atualizar o relatório/JSON. Sem essas correções, não é possível aprovar a S5a sob as regras vigentes.

VERDICT: FAIL
