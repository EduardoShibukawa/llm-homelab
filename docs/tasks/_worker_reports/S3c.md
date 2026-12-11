# Worker S3c — Bloco GDN com estado

**Status: PASS**  
Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

## Arquivos criados/alterados

- `engine/crates/model/src/gdn.rs`: implementação completa do bloco, `GdnState`, `GdnWeights`, `gdn_forward` e recorrência isolada; inclui 2 testes unitários.
- `engine/crates/model/tests/parity_s3c_gdn.rs`: paridade real P2 nas camadas 0 e 2, prefill, decode e consistência 15+1.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3c.json`: 16 relatórios, todos com `pass=true`.
- `docs/tasks/_worker_reports/S3c.md`: este relatório.

A implementação reusa `QLinear` (q4/q8, g64), mantém `conv[3,8192]` e `rec[32,128,128]`, faz convolução causal, l2norm/escala de q, repeat consecutivo de cabeças, recorrência F32, RMSNorm gated e projeção de saída. As entradas e estados têm shapes validados e os pesos permanecem mmap/dequantizados on-the-fly.

## Métricas medidas

| Camada | Tensor/caminho | rel_l2 | max_abs | Limite rel_l2 |
|---|---|---:|---:|---:|
| 0 | recorrência isolada, `rec_state` | 2.099405e-7 | 2.682209e-7 | 1e-4 |
| 0 | recorrência isolada, `y` | 1.703496e-3 | 2.250224e-4 | 1e-2 |
| 0 | bloco completo, `gdn_out` | 6.013752e-3 | 3.349304e-2 | 1e-2 |
| 0 | bloco completo, `conv_state` | 2.364143e-3 | 1.110477e-1 | 1e-2 |
| 0 | decode a partir do prefill, `gdn_out` | 5.940918e-3 | 1.997191e-2 | 1e-2 |
| 2 | recorrência isolada, `rec_state` | 2.181161e-7 | 9.685755e-8 | 1e-4 |
| 2 | recorrência isolada, `y` | 1.695207e-3 | 6.034039e-5 | 1e-2 |
| 2 | bloco completo, `gdn_out` | 6.031418e-3 | 1.915598e-2 | 1e-2 |
| 2 | bloco completo, `conv_state` | 2.459218e-3 | 4.713726e-2 | 1e-2 |
| 2 | decode a partir do prefill, `gdn_out` | 6.008262e-3 | 6.383896e-3 | 1e-2 |

Auto-consistência `prefill(P2[0..16])` contra `prefill(P2[0..15]) + decode(P2[15])`: `rel_l2=0` e `max_abs=0` para `gdn_out`, `conv_state` e `rec_state` nas duas camadas (limite 1e-5).

## Gates executados

### Paridade real

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3c_gdn -- --ignored --nocapture
```

Saída final relevante:

```text
{"elapsed_seconds":0.368144417,"pass":true,"report":"/Users/shibuka/Projetos/llm-homelab/engine/crates/model/../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3c.json","test":"S3c"}
test real_pack_gdn_parity_prefill_decode_and_chunking ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.37s
```

### Workspace exigido

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Todos os targets terminaram verdes, sem executar testes `#[ignored]`. Exemplos e cauda da saída:

```text
test result: ok. 38 passed; 0 failed; 5 ignored; 0 measured; 0 filtered out  # model lib
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out # sampler
...
Doc-tests tokenizer
running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

Verificação adicional `cargo test --release --workspace`: também verde em todos os targets; os 2 testes unitários do GDN passaram. Os warnings exibidos pertencem a arquivos fora da fatia e não foram alterados.

## Desvios e observações

- A primeira execução falhou somente no `rec_state` (~2e-3). A inspeção de `gated_delta.py` e dos operadores MLX mostrou que `logaddexp` e `sigmoid` arredondam **etapas intermediárias** em BF16 (`exp`, `log1p`, soma, recíproco e seleção), antes da recorrência F32. A implementação reproduz essa semântica; depois disso o erro caiu para ~2.1e-7. Nenhum limiar ou teste foi relaxado.
- Não foram portados kernels fused, nem implementados snapshot/rollback. Não há dúvidas ou desvios pendentes.
