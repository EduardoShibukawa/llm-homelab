# Juiz S5a — 40 camadas, prefill, logits

**Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash**

Raiz: `/Users/shibuka/Projetos/llm-homelab`

Lidos e usados como critérios vigentes:

- `docs/tasks/_judge_specs/COMMON.md`;
- plano J1 `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (convenções comuns, seção S5a, seção 3 e item 1 do MVP-α);
- Emendas aprovadas `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md` (E1/E1.1/E1.2) e `docs/reviews/2026-12-11-emenda-e2-ratchet-metricas.md`;
- specs `docs/tasks/_worker_specs/S5a.md` e `docs/tasks/_worker_specs/COMMON.md`;
- relatório `docs/tasks/_worker_reports/S5a.md`;
- código de S5a e dependências, incluindo `model40.rs`, `decoder.rs`, `mlx_emu.rs`, `gdn.rs`, `hc.rs`, `ple.rs`, `qsa.rs`, `moe_block.rs`, `top_head.rs` e o gate `parity_s5a_full.rs`;
- artefato `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json`;
- referência MTPLX read-only `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py`.

Observação de provenance: não existe tag `pre-S5a`; a única tag disponível é `pre-S5a-judge2`, criada no commit de correção `0c38427`. Usei esse checkpoint e a ratificação explícita de escopo E1.1. O diff do checkpoint até `HEAD` não contém alteração de código Rust da fatia.

---

## 1. Comandos executados pelo juiz e saídas

### 1.1 Gate oficial S5a

Antes do gate, `ollama ps` não mostrou modelo carregado. Executei:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock /usr/bin/time -l \
  cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture
```

Exit code: **0**.

Trechos relevantes da minha execução:

```text
{"test":"S5a.P2.embedding.Bf16Emu","tensor":"P2/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P2.embedding.Bf16Emu","tensor":"P3/global_prefill_embed_out","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S5a.P2.teacher_forced.layer_26.Bf16Emu.own_routing","tensor":"layer_26_prefill_layer_out","rel_l2":0.0012604219938350805,"max_abs":0.03125,"cos":0.9999992056768466,"pass":true}
{"pass":true,"router_bit_exact":5888,"router_max_abs":0.0,"router_values":5888,"rows":23,"tensor":"layer_00_prefill_moe_router_probs","test":"S5a.routing.layer_00.Bf16Emu","topk_set_matches":23}
{"test":"S5a.P1.logits.Bf16Emu","tensor":"logits_last","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"test":"S5a.P3.original_criterion_informational","pass":false}
{"test":"S5a.P3.logits.Bf16Emu","tensor":"global_prefill_logits","rel_l2":0.18426179264566775,"max_abs":10.171875,"cos":0.9830669731994306,"pass":true}
{"elapsed_seconds":89.109699708,"f32_informational_p2_failures":19,"own_routing_informational_failures":0,"p1_pass":true,"p2_comparisons":40,"p2_failures":0,"p2_worst":{"rel_l2":0.0012604219938350805,"tensor":"layer_26_prefill_layer_out"},"p3_eligible_positions":149,"p3_mean_kl":0.1777126187962956,"p3_mean_kl_all_positions":0.17282125111503413,"p3_near_ties_excluded":7,"p3_prefill_seconds":38.029633042,"p3_top1_accuracy":0.8993288590604027,"pass":true,"test":"S5a"}
test parity_s5a_full_prefill_logits ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 89.29s

89.33 real
32552009728  maximum resident set size
```

O `compare_S5a.json` relido após o gate contém `pass:true`, `failures:[]`, 40/40 comparações P2 e os números acima.

### 1.2 Workspace obrigatório

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Exit code: **0**. Foram contados **38** blocos `test result: ok` e **zero** ocorrências de `FAILED`. O gate real do pack permaneceu corretamente `ignored` fora da execução explícita.

### 1.3 Regressões das fatias de que S5a depende

Executei sequencialmente sob o mesmo lock:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
for t in parity_s1_top_head parity_s3a_hc parity_s3b_moe parity_s3c_gdn \
         parity_s3d_layer0 parity_s4a_ple parity_s4b_qsa parity_s4c_layers04; do
  lockf -k /tmp/llmh-pack.lock \
    cargo test --release -p model --test "$t" -- --ignored --nocapture || exit $?
done
```

Todas saíram com exit 0:

```text
parity_s1_top_head: test result: ok. 1 passed; 0 failed
parity_s3a_hc:      test result: ok. 1 passed; 0 failed
parity_s3b_moe:     test result: ok. 1 passed; 0 failed
parity_s3c_gdn:     {"pass":true,"test":"S3c"}; test result: ok. 1 passed; 0 failed
parity_s3d_layer0:  {"comparisons":4,"failures":0,"pass":true,"test":"S3d"}; test result: ok. 1 passed; 0 failed
parity_s4a_ple:     S4a: 7 parity checks passed; test result: ok. 1 passed; 0 failed
parity_s4b_qsa:     test result: ok. 1 passed; 0 failed
parity_s4c_layers04:{"comparisons":11,"failures":0,"own_routing_informational_failures":0,"pass":true,"test":"S4c"}; test result: ok. 1 passed; 0 failed
```

### 1.4 Ratchet E2

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Exit code: **0**:

```text
S5a.P3.mean_kl_eligible_vs_mlx      best=0.177713      now=0.177713      ok
S5a.P3.mean_kl_all_positions_vs_mlx best=0.172821      now=0.172821      ok
S5a.P3.top1_vs_mlx                  best=0.899329      now=0.899329      ok
S5a.P1.kl_vs_mlx                    best=0             now=0             ok
S5a.P2.worst_layer_rel_l2           best=0.00126042    now=0.00126042    ok
S3d.max_rel_l2                     best=0.0090084     now=0.00805814    improved
RATCHET OK
```

Não houve REGRESSION.

### 1.5 Reprodução do piso da Emenda E1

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

A variante B reproduziu exatamente as constantes aprovadas na E1/E1.2. O forward stock reproduziu o dump oficial com KL zero, mostrando que o experimento mede o piso e não copia uma constante.

### 1.6 Conference independente dos quase-empates

Reli `P3/global_prefill_logits.npy` e refiz a classificação BF16:

```text
shape=[156, 248320]
near_tie_positions=[31, 40, 50, 66, 88, 110, 147]
near_tie_count=7
eligible=149
```

Coincide exatamente com o gate e com o registro no JSON.

---

## 2. Critérios de aceite, um a um

| Critério vigente | Limite | Medido pelo juiz | Resultado |
|---|---:|---:|---|
| Gate oficial S5a | deve passar | exit 0; `test result: ok`; JSON `pass:true`, `failures:[]` | **OK** |
| P2: 40 camadas teacher-forced | todas com `rel_l2 ≤ 1e-2` | 40/40; pior L26 `0.0012604219938350805` | **OK** |
| P2: listar a pior camada | obrigatório | L26: `rel_l2=0.0012604219938350805`, `max_abs=0.03125`, `cos=0.9999992056768466` | **OK** |
| P2: roteamento próprio nas 7 camadas com captura | informativo, sem falha | 0 falhas; router `5888/5888` células bit-exatas e top-8 `23/23` em cada camada | **OK** |
| P1: top-1 | exatamente 11 | referência 11; candidato 11 | **OK** |
| P1: KL | `≤ 1e-3` | `0.0`; logits bit-exatos (`rel_l2=0`, `max_abs=0`) | **OK** |
| P3: KL médio elegível (E1.2) | `≤ 0.212894` | `0.1777126187962956` em 149 posições elegíveis | **OK** |
| P3: top-1 elegível (E1.2) | `≥ 0.8926` | 134/149 = `0.8993288590604027` | **OK** |
| P3: base da média | elegível; média total informativa | elegível `0.1777126187962956`; total `0.17282125111503413` | **OK** |
| P3: quase-empates | registrar e excluir do denominador | 7 posições `[31,40,50,66,88,110,147]`; 149 elegíveis | **OK** |
| P3: critérios originais | informativos pela E1 | KL/top-1/rel_l2 originais não passam; impressos como `original_criterion_informational, pass:false` | **OK, honesto** |
| Piso da E1 reproduzido | B = `0.212894/0.8926` | reprodução independente exatamente `0.212894/0.8926` | **OK** |
| F32 e Bf16Emu | se F32 falhar, Bf16Emu pode passar e deve ser registrado | F32 falha em 19/40 camadas P2 e no P3; Bf16Emu passa. Modo F32 permanece marcado `gate:false, informational:true` | **OK** |
| Estrutura do modelo | `embed → tile×4 → 40 layers → mixer → lm_head` | `model40.rs:78-94`; sem `model.norm`, sem tie | **OK** |
| PLE/HC/atenção/MoE na ordem da referência | fidelidade MTPLX | PLE antes do HC; write da atenção entra no read do MLP; mixer sem combine | **OK** |
| Roteador MoE | tie do `argpartition` escolhe índice maior | `decoder.rs:292-304`; conjuntos 23/23 e probabilidades bit-exatas | **OK** |
| Despacho quantizado MLX | qmv/qmm conforme largura | `mlx_emu.rs:551` usa `gather_qmm_rhs` quando `R>=64 && R/E>=4`; comportamento confirmado por P2/P3 | **OK** |
| Cap de contexto | 2048 com erro claro | `MAX_CONTEXT=2048`; `validate_prefill_ids` e unitário verde | **OK** |
| Tempo de prefill P3 | medir | `38.029633042 s` | **OK** |
| RSS de pico | medir | `32.552.009.728 bytes` = 30,32 GiB | **OK** |
| Workspace | verde | exit 0; 38 blocos `ok`; zero falhas | **OK** |
| Regressões S1/S3a/S3b/S3c/S3d/S4a/S4b/S4c | verdes | todas exit 0 | **OK** |
| Ratchet E2 | nenhuma REGRESSION | `RATCHET OK` | **OK** |
| Artefato `compare_S5a.json` | gravado e honesto | `pass:true`, `failures:[]`, limites efetivos e originais informational explícitos | **OK** |

---

## 3. Auditoria anti-trapaça

- **Teste vazio/stub:** não. O gate abre o pack real, valida shapes e ids, executa as 40 camadas, calcula as métricas contra dumps v2 e falha se houver divergência de gate.
- **Cópia da referência como saída:** não. A busca nos fontes de produção não encontrou `read_npy`, `.npy`, `LLMH_DUMPS`, `global_prefill_logits` nem dumps de camada. O forward de produção não lê a referência; a API teacher-forced só é usada no teste explícito de routing.
- **Limiar silenciosamente relaxado:** não. `parity_s5a_full.rs:17-19` mantém `1e-2`, `1e-3` e `0.995`; `P3_FLOOR_KL=0.212894` e `P3_FLOOR_TOP1=0.8926` são exatamente os valores medidos e aprovados pela E1/E1.2. O critério original é preservado e impresso como falha informativa.
- **Stub fingindo passar:** não. As regressões exercitam pack e dumps reais. Os testes `bf16emu_*` são diagnósticos ignorados e não substituem o gate oficial.
- **`#[ignore]` indevido:** não. O único ignore do gate oficial está em `parity_s5a_full.rs:399`, exatamente no teste real que exige pack, `--release` e lock; o comando obrigatório o executa explicitamente.
- **Valores de saída hard-coded:** não. Top-1 11, geometria e limites são contratos; não há logits, ativações ou probabilidades da referência embutidas.
- **Routing cherry-pick:** o P2 usa índices oficiais apenas nas 7 camadas capturadas, conforme R9, e ainda recalcula probabilidades e pesos. O P3 usa somente ids teacher-forced e roteamento próprio; o P3 é o caminho livre exigido.
- **`+1` em norms:** não. Nenhum deslocamento artificial de pesos de norm foi encontrado; apenas `eps=1e-6` aparece nos l2norms/RMSNorm.
- **Uso do campo `bits` do manifest em BF16:** não. A quantização é inferida de dtype/shape do tensor quantizado; HC/PLE BF16 usam matriz densa, não o campo genérico de quantização.
- **Peso f32 materializado acima de 64 MiB:** não. Pesos permanecem no mmap e são decodificados por linha. As maiores alocações f32 de peso/ativação intermediates são pequenas (por exemplo, linha densa 32 KiB, hidden de um expert 0,30 MiB, termos MoE 9,75 MiB). O buffer de logits P3 tem 147,77 MiB, mas é a saída contratual `[S,V]`, não peso materializado.
- **API proibida:** o caminho S5a não usa `RealEmbedLmHead::load`; `model40.rs` usa `Pack`/`QLinear`/`DenseBf16`.
- **Escopo:** a E1.1 ratificou explicitamente os fontes, testes e probes efetivamente usados por S5a. Não há alteração de código Rust entre `pre-S5a-judge2` e `HEAD`; a lista reportada dos arquivos da fatia está coberta pela ratificação.

---

## 4. Fidelidade à referência MTPLX

| Ponto de referência | Implementação Rust | Evidência |
|---|---|---|
| `qwen4_exp.py:6576`: `h = mx.tile(h, (1,1,hc_count))` | `tile_embed` replica cada row quatro vezes | `decoder.rs:309-330`; embeddings P2/P3 bit-exatos |
| `qwen4_exp.py:6371-6387`: PLE → attention HC/read/write → MLP HC/read → MoE → write | mesma ordem em `DecoderLayer::forward_inner` | P2 40/40 e regressões S3a–S4c verdes |
| `qwen4_exp.py:6609,6868-6895`: mixer sem combine e lm_head, sem norm final/tie | `top_mixer_with_precision` → `lm_head_with_precision` em `model40.rs:85-93` | P1 bit-exato |
| `mx.argpartition(kth=-8)[..., -8:]`: empate de fronteira escolhe índice maior | `mlx_topk_order` em `decoder.rs:292-304` | router 5888/5888 e top-8 23/23 nas 7 camadas |
| Receita MLX 0.32.2 para matmuls/gather | `mlx_emu.rs`, incluindo `gather_qmm_rhs` condicional a `R/E` | gates por bloco e P1/P2/P3 verdes |
| Captura oficial P2/P3 como fonte de comparação | somente no teste; produção não lê dumps | busca textual nos fontes de produção sem ocorrência |

---

## 5. Problemas encontrados

Nenhum problema bloqueante. Itens menores, que não violam os critérios vigentes:

| Severidade | Local | Problema | Correção/recomendação |
|---|---|---|---|
| **MENOR — informativo** | `docs/tasks/_worker_reports/S5a.md:9-13,67` | O relatório ainda descreve, no resumo inicial, o REGRESSION semântico do ratchet antes do rebase pelo driver. O estado atual já está rebaseado e meu `check` retornou `RATCHET OK`. | Atualizar o resumo do worker para citar o rebase de `0c38427` e o estado atual `RATCHET OK`. Não bloqueia S5a. |
| **MENOR — recomendação S5b/S8** | `engine/crates/model/src/model40.rs:280-303` | Cada forward recria as 40 `DecoderLayer`, embora `config.json` agora seja lido uma vez. | Cachear camadas/estados no modelo para o decode incremental. Não viola o aceite de S5a. |
| **INFORMATIVO — infraestrutura Git** | sem `arquivo:linha` | Não há tag `pre-S5a`; só `pre-S5a-judge2`. | O driver deve preservar um checkpoint `pre-<FATIA>` real nas próximas fatias. A E1.1 e o diff do checkpoint disponível tornam o escopo atual auditável. |

---

## 6. Conclusão

Todos os gates obrigatórios passaram na minha execução: gate real S5a, workspace, regressões dependentes, ratchet e reprodução do piso da E1. Os critérios rígidos P1 e P2 passam; P3 passa nos limites vigentes da E1/E1.2, com o critério original registrado honestamente como informativo. Não encontrei cópia de referência, limiar indevido, stub, `#[ignore]` indevido, `+1` em norms, materialização de peso f32 >64 MiB ou alteração de implementação fora do escopo ratificado.

VERDICT: PASS
