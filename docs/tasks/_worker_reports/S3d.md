# Worker S3d — Camada 0 completa (composição)

Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

**Status: PASS.** O gate real de paridade passou em P2 e P1 nos modos `Bf16Emu` e `F32`, e `cargo test --workspace` terminou verde sem executar testes `--ignored`.

## Arquivos criados/alterados

- `engine/crates/model/src/decoder.rs`
  - Implementados `DecoderLayer`, `LayerState::Gdn`, `DecoderLayer::forward` e `tile_embed`.
  - Composição: HC attention → GDN → write → HC MLP → MoE → write, reutilizando as APIs de S3a/S3b/S3c.
  - Estado conv/rec do GDN avançado entre chamadas; shapes e ids validados sem `unwrap` em caminhos de erro.
  - Camadas QSA e camadas com PLE são rejeitadas. O `config.json` bruto usa `ple_layer_ids` 1-based (`[2]` = camada interna 1).
  - `Bf16Emu` aplica `rp` nas fronteiras materializadas em BF16; `F32` não aplica esses arredondamentos.
  - Dois testes unitários cobrem tiling `[e,e,e,e]` e validação de entrada.
- `engine/crates/model/tests/parity_s3d_layer0.rs` (novo)
  - P2 teacher-forced de `layer_00_prefill_layer_in` para `layer_00_prefill_layer_out`.
  - P1 de `tile(embed_out.npy)` para o artefato v1 `layer_00_out.npy`.
  - Executa e assere os dois modos de `Precision`, exige exatamente quatro comparações e verifica rejeição das camadas 1/PLE e 3/QSA.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3d.json` (novo): `pass=true`, quatro resultados, `failures=[]`.
- `docs/tasks/_worker_reports/S3d.md` (este relatório).

Nenhum arquivo de outra fatia foi editado; não houve alteração de testes de referência, dumps ou limiares.

## Métricas finais

| Caso | Precisão | rel_l2 | max_abs | cos | Limite |
|---|---|---:|---:|---:|---:|
| P2 camada 0 teacher-forced | Bf16Emu | 0.0090083983 | 0.01171875 | 0.9999595266 | 0.01 |
| P1 `tile(embed)` → v1 | Bf16Emu | 0.0058526134 | 0.005859375 | 0.9999833951 | 0.01 |
| P2 camada 0 teacher-forced | F32 | 0.0078374028 | 0.0114382505 | 0.9999694574 | 0.01 |
| P1 `tile(embed)` → v1 | F32 | 0.0062510316 | 0.0108070374 | 0.9999845295 | 0.01 |

## Gates executados

### Testes unitários e compilação do alvo

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test -p model --lib decoder::
cargo test -p model --test parity_s3d_layer0
```

```text
running 2 tests
test decoder::tests::decoder_input_validation_checks_rows_and_flat_width ... ok
test decoder::tests::tile_embed_repeats_each_row_consecutively ... ok
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 44 filtered out

running 1 test
test parity_s3d_layer0_p2_teacher_forced_and_p1_from_embed ... ignored
test result: ok. 0 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out
```

### Gate real S3d

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3d_layer0 -- --ignored --nocapture
```

Saída final relevante:

```text
{"test":"S3d_P2_bf16_emu","tensor":"layer_00_prefill_layer_out","rel_l2":0.009008398316103413,"max_abs":0.01171875,"cos":0.9999595265518205,"pass":true}
{"test":"S3d_P1_bf16_emu","tensor":"layer_00_out_v1","rel_l2":0.0058526133925554304,"max_abs":0.005859375,"cos":0.9999833951280399,"pass":true}
{"test":"S3d_P2_f32","tensor":"layer_00_prefill_layer_out","rel_l2":0.007837402831634071,"max_abs":0.011438250541687012,"cos":0.9999694574269129,"pass":true}
{"test":"S3d_P1_f32","tensor":"layer_00_out_v1","rel_l2":0.0062510316012220355,"max_abs":0.010807037353515625,"cos":0.9999845295257785,"pass":true}
{"comparisons":4,"elapsed_seconds":0.433931,"failures":0,"output":".../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3d.json","pass":true,"test":"S3d"}
test parity_s3d_layer0_p2_teacher_forced_and_p1_from_embed ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.44s
```

### Workspace sem `--ignored`

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Exit code 0. Resumo dos alvos principais e cauda:

```text
model lib: test result: ok. 41 passed; 0 failed; 5 ignored
parity_s3b_moe: 2 passed; 0 failed; 1 ignored
parity_s4a_ple: 1 passed; 0 failed; 1 ignored
s0_foundation: 5 passed; 0 failed; 1 ignored
sampler: 16 passed; 0 failed; 0 ignored
server lib: 3 passed; api_mock: 7 passed
parity_s3d_layer0: 0 passed; 0 failed; 1 ignored (somente o teste real de pack)

Doc-tests tokenizer
running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

Todos os demais targets e doc-tests também passaram. Os warnings exibidos pertencem a arquivos fora da fatia e não foram alterados.

## Ajuste durante a implementação e dúvidas

A primeira execução do gate parou na checagem de rejeição de PLE antes de calcular paridade: o código inicial tratava `ple_layer_ids` como 0-based. A inspeção do pack confirmou `text_config.ple_layer_ids=[2]`; a validação foi corrigida para a convenção 1-based do `config.json`, e o gate final acima foi reexecutado integralmente. Não restam desvios ou dúvidas pendentes.
