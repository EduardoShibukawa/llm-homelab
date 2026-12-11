# Worker S3b — Bloco MoE

**Modelo worker: nvidia/moonshotai/kimi-k3.1-pro**

**Status: PASS.** O gate real da fatia e `cargo test --workspace` estão verdes, sem alterar limiares ou dumps de referência. O JSON final é `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3b.json`, com `"pass": true` e `failures: []`.

## Rodada de correção

O relatório do juiz apontava falha na camada 3/P2 prefill (`forced=1.0692e-2`, próprio `1.0811e-2`) e arredondamentos bf16 incompletos. Nesta rodada:

- implementei em `moe_block.rs` um wrapper local sobre `QLinear`, sem editar `qlinear.rs`;
- reproduzi o `qmm_splitk` do MLX: entrada e pesos desquantizados arredondados a bf16, acumulação f32 e **store bf16 por partição split-K** antes da redução;
- identifiquei empiricamente a transição do `quantized_matmul` para `qmm` em `M=13` neste MLX 0.32.2/M3 Max;
- corrigi a normalização dos scores: `scores.sum` e as oito multiplicações/somas dos experts são reduções sequenciais com arredondamento bf16 em cada adição;
- preservei a API pública `topk_idx` em probabilidade descendente, mas uso internamente a ordem ascendente do `argpartition` (empate → menor índice), que é a ordem da redução no MLX;
- mantive o modo `F32` como informativo e o `Bf16Emu` como modo assertado.

Resultado na antiga falha, camada 3/P2 prefill:

- `moe_out_forced`: **0.00991556 ≤ 0.01**;
- `moe_out_own_unambiguous_rows`: **0.00990800 ≤ 0.01**;
- `moe_router_probs`: **0.0, bit-exato**.

## Arquivos criados/alterados

- `engine/crates/model/src/moe_block.rs` — implementação e correções numéricas do bloco.
- `engine/crates/model/tests/parity_s3b_moe.rs` — teste real de paridade/formatação.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3b.json` — evidência final, 96 entradas, `pass=true`.
- `docs/tasks/_worker_reports/S3b.md` — este relatório.

Não editei `qlinear.rs`, `moe.rs`, arquivos de outras fatias nem os dumps `.npy`.

## Evidência dos probes

Os probes temporários rodaram fora do repo e foram removidos. MLX e qualquer leitura do pack usaram `lockf -k /tmp/llmh-pack.lock`.

1. `mx.quantized_matmul`, M=1..32: M=2..12 segue o caminho vetorial f32; a partir de M=13 entra o caminho matricial.
2. Um `qmm_splitk` real da camada 3, contra dequant+dot NumPy:

```text
scalar_bf16_weights:          exact=0.645720 rel=0.00224936019
scalar_bf16_weights_splitk64: exact=1.000000 rel=0 max=0
```

3. Reexecução do bloco MLX com índices e pesos forçados reproduziu o dump integralmente:

```text
MLX forced vs dump rel=0 max=0 exact=1.000000
```

4. Reduções validadas com tensores reais:

```text
scores, sequential_bf16:  rel=0 exact=1.0  (camadas 0, 3 e 39)
experts, sequential_bf16: rel=0 exact=1.0 max=0.0
experts, f32:             rel=0.00332507 exact=0.547215
```

### Detalhe de dispatch encontrado

A regra de `GatherQMM::eval_gpu` no `quantized.cpp` do MLX 0.32.2 só escolhe `gather_qmm_rhs` quando `M==1 && B>=16 && sorted && B/E>=4`. Em P2, `B=184` e `E=256`, portanto os experts usam **`gather_qmv` com pesos f32**, não `gather_qmm`. Aplicar bf16 indiscriminadamente aos experts piorou a paridade e foi descartado. O wrapper implementa essa distinção; router/shared no prefill usam `qmm_splitk` bf16.

## Gate final da fatia

Comando:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3b_moe -- --ignored --nocapture
```

Saída relevante:

```text
{"layer":0,"precision":"bf16_emu","tensor":"moe_router_probs","rel_l2":0.0000590031,"pass":true}
{"layer":0,"precision":"bf16_emu","tensor":"moe_out_forced","rel_l2":0.0065636177,"max_abs":0.0078125,"pass":true}
{"layer":3,"precision":"bf16_emu","tensor":"moe_router_probs","rel_l2":0.0,"pass":true}
{"layer":3,"precision":"bf16_emu","tensor":"moe_out_forced","rel_l2":0.0099155562,"max_abs":0.001953125,"pass":true}
{"layer":3,"pass":"prefill","tensor":"moe_out_own_unambiguous_rows","rows":16,"rel_l2":0.009908,"pass":true}
{"layer":39,"precision":"bf16_emu","tensor":"moe_router_probs","rel_l2":0.0,"pass":true}
{"layer":39,"precision":"bf16_emu","tensor":"moe_out_forced","rel_l2":0.0071247275,"max_abs":0.125,"pass":true}
{"test":"parity_s3b_moe","compare_json":".../compare_S3b.json","pass":true}
test moe_parity_p2_layers_0_3_39 ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 1.81s
```

## Números finais — `Precision::Bf16Emu`

| Camada | Passe | `router_probs` | `moe_out` forçado | próprio, linhas com mesmo conjunto top-8 |
|---|---|---:|---:|---:|
| 0 | prefill | 5.9003e-5 | 6.5636e-3 | 6.6620e-3 (17 linhas) |
| 0 | decode | 0.0 | 4.0087e-3 | 4.0087e-3 (1) |
| 3 | prefill | **0.0** | **9.9156e-3** | **9.9080e-3 (16)** |
| 3 | decode | 0.0 | 9.2320e-3 | 9.2320e-3 (1) |
| 39 | prefill | **0.0** | 7.1247e-3 | 6.6721e-3 (14) |
| 39 | decode | 0.0 | 6.9542e-3 | 6.9542e-3 (1) |

Todos estão abaixo do limiar `1e-2`. O forçado com índices e pesos da referência tem o mesmo valor do forçado normal nas três camadas, evidenciando que os pesos normalizados usados pelo Rust agora coincidem com os da referência.

### Top-8 e empates

Prefill: camada 0 = 17/23 conjuntos idênticos, camada 3 = 16/23, camada 39 = 14/23. Todas as divergências têm `gap_prob8_minus_prob9 = 0.0 < 1e-3`, satisfazendo a escape clause explícita do plano; índices e gaps estão listados no JSON. Decode = 1/1 nas três camadas.

### F32 informativo (não assertado)

- prefill `moe_out_forced`: L0 `6.6889e-3`, L3 `1.09465e-2`, L39 `7.8155e-3`;
- decode `moe_out_forced`: L0 `4.4984e-3`, L3 `1.26895e-2`, L39 `6.9787e-3`.

O F32 continua acima do limiar na camada 3, como já ocorria; o aceite exigido é atendido pelo modo `Bf16Emu`.

## Gate do workspace

Comando:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Saída relevante:

```text
model (lib): test result: ok. 39 passed; 0 failed; 5 ignored
parity_s3b_moe: test result: ok. 2 passed; 0 failed; 1 ignored
harness-io: 11 passed; tokenizer: 16 passed; server: 3 passed; demais alvos ok
Doc-tests backend/harness_io/loader/model/server/tokenizer: 0 failed
```

Todos os testes sem `--ignored` passaram. Restam somente warnings preexistentes em `real_forward.rs` (`unused_parens`/`unused_variables`), arquivo de outra fatia que não foi alterado.
