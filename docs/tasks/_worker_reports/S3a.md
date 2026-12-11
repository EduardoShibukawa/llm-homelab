# Worker S3a — HC por camada (read/write)

Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

## Status

- **Implementação S3a: concluída.**
- **Gate de paridade S3a: PASS — 20/20 comparações, `rel_l2 <= 1e-2`.**
- **Gate do workspace: BLOQUEADO por falha externa à fatia** em `gdn::tests::recurrence_decays_updates_and_is_chunk_consistent` (`engine/crates/model/src/gdn.rs:420`). Foram feitas cinco tentativas, com esperas de 150 s entre elas, sem alterar arquivos de outros workers.

## Arquivos criados/alterados

- `engine/crates/model/src/hc.rs`
  - Adicionados `HcWeights::load(pack, layer, which)`, `hc_read` e `hc_write`.
  - Pesos BF16 carregados por mmap/`DenseBf16`; shapes, dtype e comprimentos validados.
  - Suporte a prefill `[rows, 8192]` e decode `[1, 8192]`; divisão por `n_streams` antes de SiLU e do sigmoid de inject.
  - Write soma no `hyper` não normalizado.
  - `gated_residual_mix_no_combine` preservado.
  - Testes unitários independentes para read multi-row, write e erros de shape.
- `engine/crates/model/tests/parity_s3a_hc.rs` (novo)
  - P2 prefill/decode, camadas 0/3, HC attention/MLP; write com GDN na camada 0 e QSA na camada 3.
  - Emite um JSON por comparação e grava o relatório consolidado.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3a.json` (novo)
- `docs/tasks/_worker_reports/S3a.md` (este relatório)

## Comandos e saídas dos gates

### Testes unitários da implementação

```bash
cd engine && cargo test --release -p model --lib hc::
```

```text
running 4 tests
test hc::tests::split_merge_roundtrip ... ok
test hc::tests::sum_streams_ok ... ok
test hc::read_write_tests::write_uses_unnormalized_streams_and_validates_shapes ... ok
test hc::read_write_tests::read_matches_independent_scalar_formula_for_multiple_rows ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 39 filtered out
```

### Gate S3a

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3a_hc -- --ignored --nocapture
```

Últimas linhas:

```text
{"test":"S3a","comparisons":20,"failures":0,"pass":true,"output":"/Users/shibuka/Projetos/llm-homelab/engine/crates/model/../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3a.json"}
test parity_s3a_hc_p2_prefill_and_decode ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s
```

Resumo das 20 medições (todas passaram):

| Tensor | Comparações | Maior `rel_l2` | Maior `max_abs` |
|---|---:|---:|---:|
| `mixed` | 8 | 0.004345262964719769 | 0.07122516632080078 |
| `inject` | 8 | 0.006617789140751437 | 0.00752866268157959 |
| `write` | 4 | 0.00500680670879853 | 0.004137575626373291 |

Menor cosseno observado: `0.9999892315593841`. O detalhamento por camada/fase está em `compare_S3a.json`.

### Workspace sem `--ignored`

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --release --workspace
```

Resultado igual nas cinco tentativas; últimas linhas da última:

```text
---- gdn::tests::recurrence_decays_updates_and_is_chunk_consistent stdout ----
thread 'gdn::tests::recurrence_decays_updates_and_is_chunk_consistent' panicked at crates/model/src/gdn.rs:420:9:
assertion failed: (full_y[GDN_VALUE_DIM] - 1.25).abs() < 1e-6

failures:
    gdn::tests::recurrence_decays_updates_and_is_chunk_consistent

test result: FAILED. 37 passed; 1 failed; 5 ignored; 0 measured; 0 filtered out
error: test failed, to rerun pass `-p model --lib`
```

Os testes de HC passaram também dentro das execuções do workspace. Não houve desvio numérico ou relaxamento de limiar; o único pendente é a falha de GDN fora dos arquivos editáveis da S3a.
