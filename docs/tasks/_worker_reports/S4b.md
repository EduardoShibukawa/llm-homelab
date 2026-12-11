# Worker S4b — QSA denso + RoPE parcial + KV cache

**Status: PASS — gate de paridade 24/24 e workspace verdes.**  
Modelo worker: nvidia/moonshotai/kimi-k3.1-pro

## Arquivos criados/alterados

- `engine/crates/model/src/qsa.rs`: QSA denso q8 g64, split q/gate por cabeça, RMSNorm, RoPE parcial (`rot=64`), GQA 16/2, máscara causal, KV cache, gate e `o_proj`. Nesta correção foram adicionados o caminho MLX `qmm` com pesos BF16, split-K, limites de dispatch do M3 e as fronteiras BF16 do SDPA steel/output gate.
- `engine/crates/model/src/kvcache.rs`: cache contíguo `[token, kv_head, head_dim]`, append, visões head-major e limite de 2048 tokens (já implementado na rodada anterior; sem mudança nesta correção).
- `engine/crates/model/tests/parity_s4b_qsa.rs`: teste de paridade da rodada anterior, **inalterado**; limiar mantido em `1e-2`.
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4b.json`: regenerado pelo gate; **24 PASS, 0 FAIL**.
- `docs/tasks/_worker_reports/S4b.md`: este relatório.

Não houve alteração em `qlinear.rs`, arquivos de outras fatias, limiar ou resultado de teste.

## Rodada de correção

O `VERDICT: FAIL` anterior tinha somente duas falhas: `layer_07.prefill.qsa_out`, F32 `0.0110744803` e Bf16Emu `0.0109513974`.

### Diagnóstico com evidência

1. **Dispatch qmv/qmm:** probe MLX com o `q_proj` real da camada 7 (`K=2048`), sob `lockf`, variando M. Até M=12 a emulação qmv com pesos float foi exata. A transição ocorreu em M=13:

| M | rel_l2 pesos float | rel_l2 pesos BF16 | elementos BF16 bit a bit |
|---:|---:|---:|---:|
| 12 | 0.0000000 | 0.0017890 | 0.7201 |
| 13 | 0.0020590 | 0.0015000 | 0.6779 |
| 23 | 0.0021090 | 0.0017504 | 0.6698 |

O código `quantized.cpp` do MLX 0.32.2 confirmou no M3: limite 13 para q/k/v e limite 15 para `o_proj` (`K=4096`).

2. **Split-K era indispensável:** o mesmo código mostrou `qmm_splitk` mirando ~512 threadgroups. Para P2 (`M=23`), as partições são: `q_proj=2`, `k/v_proj=32`, `o_proj=8`. Cada parcial é materializada em BF16 antes da redução. O probe NumPy/MLX com split-K e pesos BF16 produziu **q/k/v pós-RoPE bit a bit iguais aos dumps nas camadas 3 e 7**. Nesse probe, usando SDPA/gate de referência, `qsa_out` foi `0.0042580729` (camada 3) e `0.0043067466` (camada 7).

3. **SDPA/head-chunking:** P2 tem `S=23`; o recorte confirmou `heads_per_chunk=1, chunks=16`. Com q/k/v exatos do dump, as chamadas head-chunked e cheia do MLX foram bit a bit idênticas, e a saída completa reproduziu `qsa_out` bit a bit. No probe escalar, arredondar P antes de P·V alterou o SDPA de `0.0050854670` para `0.0050735356`: efeito pequeno isoladamente, mas a fronteira foi mantida no prefill steel (`S>8`). O denominador permanece f32; a saída é normalizada e armazenada em BF16.

4. **v/gate/o_proj:** v, saída do SDPA, sigmoid e produto `out·sigmoid(gate)` seguem as fronteiras BF16 do hardware. O `o_proj` usa split-K=8 e saída BF16. Essas fronteiras físicas também se aplicam ao caminho F32; norms e RoPE continuam seguindo `Precision` e o decode (`S=1`) conserva o caminho vetorial.

### Evolução do tensor bloqueante (`layer_07.prefill.qsa_out`)

| Etapa | F32 rel_l2 | Bf16Emu rel_l2 | Resultado |
|---|---:|---:|---|
| Rodada anterior | 0.0110744803 | 0.0109513974 | FAIL |
| Pesos BF16 + P·V, ainda sem split-K | 0.0110744803 | 0.0105348534 | FAIL |
| Split-K 2/32/8 | 0.0110744803 | **0.0092988060** | BF16 PASS |
| qmm nativo também no F32 | 0.0109322922 | **0.0092988060** | F32 FAIL |
| Fronteiras nativas SDPA/gate no prefill | **0.0097032089** | **0.0092988060** | PASS |

## Resultado final dos aceites

JSON final: **24 relatórios, 24 PASS, 0 FAIL**.

| Tensor | Pior caso final | rel_l2 | max_abs | cos |
|---|---|---:|---:|---:|
| `q_post_rope` | `S4b.P2.layer_03.decode.F32` | 0.0031129921 | 0.0420331955 | 0.9999951576 |
| `k_post_rope` | `S4b.P2.layer_03.decode.F32` | 0.0024627168 | 0.0230817795 | 0.9999969718 |
| `qsa_out` | `S4b.P2.layer_07.prefill.F32` | **0.0097032089** | 0.0141601563 | 0.9999530266 |

Destaques BF16: `k_post_rope` prefill/decode ficou exato nas duas camadas; `q_post_rope` prefill ficou em `5.17718e-6` (camada 3) e `5.43943e-5` (camada 7). O pior `qsa_out` BF16 foi `0.0092988060`. Decode com cache de P2 passou em todas as camadas e modos.

## Gates executados

### Unitários da fatia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --release -p model --lib qsa::tests
```

```text
test qsa::tests::rope_at_zero_is_identity_and_rotation_preserves_norm ... ok
test qsa::tests::mlx_qmm_dispatch_matches_the_m3_qsa_shapes ... ok
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out
```

O teste de dispatch cobre limites 13/15, split-K 2/32/8 e a redução para uma partição com M=64. Os unitários de KV cache também passaram no workspace.

### Paridade real

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4b_qsa -- --ignored --nocapture
```

Cauda relevante:

```text
{"test":"S4b.P2.layer_07.prefill.Bf16Emu","tensor":"qsa_out","rel_l2":0.009298806003608912,"max_abs":0.014404296875,"cos":0.9999567797437965,"pass":true}
{"test":"S4b.P2.layer_07.decode.Bf16Emu","tensor":"q_post_rope","rel_l2":0.000025778782031785642,"max_abs":0.001953125,"cos":0.9999999996677338,"pass":true}
{"test":"S4b.P2.layer_07.decode.Bf16Emu","tensor":"k_post_rope","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"test":"S4b.P2.layer_07.decode.Bf16Emu","tensor":"qsa_out","rel_l2":0.0012428063778645668,"max_abs":0.001953125,"cos":0.9999992282773483,"pass":true}
test parity_s4b_qsa_p2_prefill_and_decode_layers_3_and_7 ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.19s
```

### Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Resultado: **PASS**, sem executar testes ignorados. Cauda/números relevantes:

```text
model (lib): test result: ok. 39 passed; 0 failed; 5 ignored
parity_s4b_qsa: test result: ok. 0 passed; 0 failed; 1 ignored
sampler: test result: ok. 16 passed; 0 failed; 0 ignored
server api_mock: test result: ok. 7 passed; 0 failed; 0 ignored
Doc-tests backend/harness_io/loader/model/server/tokenizer: todos ok
```

Há somente warnings já existentes em arquivos de outras fatias (`real_forward.rs`, `loader`, `backend`, `tokenizer`); nenhum arquivo alheio foi alterado.

## Desvios/dúvidas

Nenhum bloqueio restante. Não foram implementados indexer, pooled/raw keys ou top-k de blocos, conforme o escopo; contexto acima de 2048 continua retornando erro explícito.
