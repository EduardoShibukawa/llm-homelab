# Worker S4a — PLE (camada 1) + sidecar n-gram

Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

## Resultado

**PASS.** A fatia foi implementada por inteiro e os dois gates obrigatórios passaram. Foram 7/7 checagens de paridade aprovadas, além do teste unitário de EOS e do workspace completo sem `--ignored`.

## Arquivos criados/alterados

- `engine/crates/model/src/ple.rs`
  - constantes I64 lidas do pack; hash n=2/n=3 com `wrapping_mul`, XOR e `rem_euclid`;
  - segmentação por EOS, histórico inicial/final de dois tokens e ordem das 16 cabeças;
  - gather mmap seletivo do sidecar q4/g32, sem materializar a tabela, com saída arredondada para BF16 como no `mx.dequantize` de referência;
  - projeções BF16 reutilizando `DenseBf16`, GroupedRMSNorm, gates e convolução depthwise k=4/d=3;
  - estado PLE `[9,8192]` + `hist[2]`, reutilizado entre prefill e decode.
- `engine/crates/model/tests/parity_s4a_ple.rs`
  - teste unitário sintético com EOS no meio do prompt e vetor esperado da fórmula NumPy;
  - paridade P1, P2 prefill e P2 decode, incluindo continuidade de estado.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4a.json`
  - relatório JSON das sete checagens.
- `docs/tasks/_worker_reports/S4a.md` — este relatório.

## Gates e saídas

### 1. Paridade real S4a

Comando:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4a_ple -- --ignored --nocapture
```

Saída relevante:

```text
{"test":"S4a","tensor":"P1/ple_rows","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"test":"S4a","tensor":"P2/prefill/ple_rows","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S4a","tensor":"P2/prefill/ple_emb","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S4a","tensor":"P2/prefill/ple_out","rel_l2":0.0066003547900007585,"max_abs":0.007923871278762817,"cos":0.9999783291660171,"pass":true}
{"test":"S4a","tensor":"P2/decode/ple_rows","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S4a","tensor":"P2/decode/ple_emb","rel_l2":0.0,"max_abs":0.0,"cos":0.9999999999999998,"pass":true}
{"test":"S4a","tensor":"P2/decode/ple_out","rel_l2":0.005116753782568661,"max_abs":0.0021852850914001465,"cos":0.9999889873245194,"pass":true}
S4a: 7 parity checks passed; report=/Users/shibuka/Projetos/llm-homelab/engine/crates/model/../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4a.json
test parity_p1_p2_and_decode_against_v2 ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.06s
```

Aceite medido:

| Tensor | rel_l2 | max_abs | Limite rel_l2 | Resultado |
|---|---:|---:|---:|---|
| P1 `ple_rows` | 0.0 | 0.0 | igualdade exata | PASS |
| P2 prefill `ple_rows` | 0.0 | 0.0 | igualdade exata | PASS |
| P2 decode `ple_rows` | 0.0 | 0.0 | igualdade exata | PASS |
| P2 prefill `ple_emb` | 0.0 | 0.0 | 1e-3 | PASS |
| P2 decode `ple_emb` | 0.0 | 0.0 | 1e-3 | PASS |
| P2 prefill `ple_out` | 0.0066003548 | 0.0079238713 | 1e-2 | PASS |
| P2 decode `ple_out` | 0.0051167538 | 0.0021852851 | 1e-2 | PASS |

### 2. Workspace completo

Comando:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Resultado: todos os crates, testes de integração não ignorados e doc-tests passaram. Saídas relevantes:

```text
running 2 tests
test parity_p1_p2_and_decode_against_v2 ... ignored
test ngram_rows_eos_in_the_middle_matches_numpy_reference ... ok

test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

```text
test result: ok. 35 passed; 0 failed; 5 ignored; 0 measured; 0 filtered out; finished in 0.07s  # model lib
test result: ok. 5 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.05s    # s0_foundation
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 78.56s # sampler

Doc-tests backend ... ok
Doc-tests harness_io ... ok
Doc-tests loader ... ok
Doc-tests model ... ok
Doc-tests server ... ok
Doc-tests tokenizer ... ok
```

O build emitiu apenas warnings preexistentes em arquivos de outras fatias; nenhum arquivo alheio foi alterado.

### 3. Compilação e teste unitário da fatia

Comando adicional:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --release -p model --test parity_s4a_ple
```

```text
test ngram_rows_eos_in_the_middle_matches_numpy_reference ... ok
test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

## Observações e desvios

- A captura v2 de P1 contém `ids` e saídas de camada, mas não contém `ple_rows/ple_emb/ple_out`. Para cumprir a checagem exata de P1 sem editar a captura de S2, o teste usa um vetor esperado fixo produzido pela fórmula `_ngram_rows_np` de referência com as constantes I64 reais do pack. P2 prefill/decode usam diretamente os dumps v2.
- O sidecar precisa de arredondamento BF16 após cada valor dequantizado. Uma checagem independente mostrou `rel_l2=0.0014176553` sem esse arredondamento e igualdade bit a bit com ele; a implementação reproduz a referência.
- Não faltou acessor no loader. Nenhum arquivo fora da lista da fatia e os artefatos/relatório permitidos foi modificado.
- A soma `h = h + ple_out` antes do HC pertence à composição do decoder (S4c); o contrato está documentado em `PleLayer::forward_with_intermediates`, sem editar `decoder.rs` nesta fatia.
