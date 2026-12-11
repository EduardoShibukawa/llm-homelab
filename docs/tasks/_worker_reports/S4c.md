# Worker S4c — Camadas 0–4

Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

**Status: PASS do comando de gate com teacher-forcing de roteamento previsto em R9; não é um PASS irrestrito do free-running P2 com seleção MoE própria.** Os 11 resultados do gate numérico passaram e `cargo test --workspace` terminou verde. A ressalva é medida e gravada no JSON: com roteamento totalmente próprio, a camada 3 teacher-forced ficou em `0.015135` e o free-running P2 em `0.029483`.

## Arquivos criados/alterados

- `engine/crates/model/src/decoder.rs`
  - `DecoderLayer` agora aceita GDN, PLE+GDN e QSA denso, com `LayerState::{Gdn,Qsa}` e construção do estado correto.
  - Aplica `h = h + PLE(h)` antes do HC de atenção e reutiliza HC, GDN, QSA e MoE das fatias anteriores.
  - Reproduz a ordem do `mx.argpartition`: `(probabilidade, índice)` ascendente, retendo os últimos oito. Uma sonda MLX confirmou essa regra em 115/115 linhas das cinco camadas.
  - `forward` usa somente roteamento próprio. `forward_with_moe_indices` existe para paridade R9: força apenas os índices, mas recalcula probabilidades, pesos normalizados, experts e ativações.
- `engine/crates/model/src/model40.rs`
  - `forward_layers(range)` e trace de ativações por camada, com estados novos por camada e validação de range.
  - Variante de paridade com índices MoE teacher-forced; o caminho normal continua sem dados de referência.
- `engine/crates/model/tests/parity_s4c_layers04.rs` (novo)
  - Cinco camadas P2 teacher-forced, free-running de ativações P2 desde `tile(embed)` e cinco saídas free-running P1 contra v1.
  - Também executa seis comparações informacionais com roteamento próprio, marcadas `gate:false`.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4c.json`
  - `pass:true`, 11 resultados de gate, `failures:[]`, mais seis resultados informacionais de roteamento próprio.
- `docs/tasks/_worker_reports/S4c.md` (este relatório).

Nenhum limiar foi alterado: `1e-2` teacher-forced e `2e-2` free-running. Não editei arquivos de outras fatias, não usei git nem `cargo clean`.

## Métricas finais do gate — `Precision::Bf16Emu`

| Caso | rel_l2 | max_abs | Limite | Resultado |
|---|---:|---:|---:|---|
| P2 teacher-forced camada 0 | 0.0079644340 | 0.01171875 | 0.01 | PASS |
| P2 teacher-forced camada 1 (PLE) | 0.0032373586 | 0.0078125 | 0.01 | PASS |
| P2 teacher-forced camada 2 | 0.0038436330 | 0.0078125 | 0.01 | PASS |
| P2 teacher-forced camada 3 (QSA) | 0.0036591394 | 0.005859375 | 0.01 | PASS |
| P2 teacher-forced camada 4 | 0.0069821172 | 0.0234375 | 0.01 | PASS |
| P2 free-running de ativações até camada 4 | 0.0101365398 | 0.0234375 | 0.02 | PASS |
| P1 free-running camada 0 | 0.0058526134 | 0.005859375 | 0.02 | PASS |
| P1 free-running camada 1 | 0.0060932881 | 0.0078125 | 0.02 | PASS |
| P1 free-running camada 2 | 0.0070641698 | 0.0078125 | 0.02 | PASS |
| P1 free-running camada 3 | 0.0071331384 | 0.0078125 | 0.02 | PASS |
| P1 free-running camada 4 | 0.0083119195 | 0.015625 | 0.02 | PASS |

P2 usa índices top-8 de referência conforme R9; P1 é totalmente free-running, incluindo o roteador.

## Roteamento próprio — informacional, não ocultado

Após corrigir a ordem do `argpartition`, quatro das cinco camadas teacher-forced passaram com roteamento próprio. As exceções medidas foram:

| Caso com roteamento próprio | rel_l2 | Limite correspondente |
|---|---:|---:|
| P2 teacher-forced camada 3 | 0.0151351561 | 0.01 |
| P2 free-running até camada 4 | 0.0294831096 | 0.02 |

As outras quatro camadas teacher-forced com roteamento próprio passaram: `0.0082275080`, `0.0041055801`, `0.0049293182` e `0.0069821535`.

A causa é a descontinuidade do top-8: pequenas derivas de `moe_in` empatam/invertem a fronteira e trocam experts, embora GDN/QSA e MoE com índices forçados estejam dentro da tolerância. Por isso o gate de composição separa seleção e matemática do MoE, como recomendado em R9. **Se “free-running” for interpretado como exigindo também seleção própria em P2, esse aceite literal não passa e este status deve ser tratado como condicionado, não como PASS completo.**

## Comandos e saídas dos gates

### Unitários do modelo

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --release -p model --lib
```

```text
running 48 tests
test decoder::tests::mlx_topk_order_selects_higher_indices_at_a_tied_boundary ... ok
test model40::tests::empty_layer_range_is_rejected ... ok
test result: ok. 43 passed; 0 failed; 5 ignored; 0 measured; 0 filtered out
```

### Gate S4c

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4c_layers04 -- --ignored --nocapture
```

Cauda relevante:

```text
{"test":"S4c.P2.free_running_activations.Bf16Emu.moe_ref_indices","tensor":"layer_04_prefill_layer_out","rel_l2":0.010136539780230467,"max_abs":0.0234375,"cos":0.9999493706969518,"pass":true}
{"test":"S4c.P1.free_running.layer_04.Bf16Emu.own_routing","tensor":"layer_04_out_v1","rel_l2":0.00831191954993695,"max_abs":0.015625,"cos":0.9999657913765436,"pass":true}
{"comparisons":11,"elapsed_seconds":3.242580875,"failures":0,"own_routing_informational_failures":2,"pass":true,"test":"S4c"}
test parity_s4c_layers_0_through_4 ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.25s
```

### Workspace sem `--ignored`

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Exit code 0. Resumo:

```text
model lib: 43 passed; 0 failed; 5 ignored
harness-io: 11 passed; loader: 1 passed e 2 ignored
parity_s4c_layers04: 0 passed; 0 failed; 1 ignored (somente o teste real de pack)
sampler: 16 passed; server lib: 3 passed; api_mock: 7 passed; thinking_mock: 9 passed
Doc-tests backend/harness_io/loader/model/server/tokenizer: todos ok
```

Os warnings restantes pertencem a arquivos de outras fatias. Probes e arquivos temporários foram removidos de `/tmp`.
