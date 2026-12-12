# Relatório do juiz — V4a (GEMV/GEMM denso BF16)

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

Data: 2026-12-12 · Máquina: Apple M3 Max, 48 GB, `05f31e0b530b`, na tomada (`pmset -g batt` = `AC Power`).  
Raiz: `/Users/shibuka/Projetos/llm-homelab`.

## 1. Escopo e materiais lidos

Juiz independente da V4a. Não implementei nem corrigi a fatia; os únicos comandos de escrita foram os artefatos que o próprio gate V4a regenera e este relatório de juiz.

Fontes autoritativas e artefatos conferidos:

- `docs/tasks/_judge_specs/COMMON.md`;
- `docs/reviews/2026-12-12-plano-v1-fatias.md` — §1.9, §2, seção V4a da §3 e linha V4a da §4;
- `docs/reviews/2026-12-12-juiz-plano-v1.md`;
- `docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md` e `docs/reviews/2026-12-11-emenda-e2-ratchet-metricas.md`;
- `docs/tasks/_worker_specs/V4a.md` e `docs/tasks/_worker_specs/COMMON.md`;
- `docs/tasks/_worker_reports/V4a.md`;
- `engine/crates/gpu/src/k_dense.rs`, `engine/crates/gpu/kernels/k_dense.metal` e `engine/crates/gpu/tests/v4a_dense.rs`;
- oráculo `engine/crates/model/src/mlx_emu.rs:882-1078` e referência MTPLX read-only em `/tmp/mtplx-clean-v2/mtplx`;
- `compare_V4a.json`, `bench_V4a.json` e `ratchet_pending/V4a.json`.

O diff contra a tag `pre-V4a` foi usado somente para atribuição de escopo. As mudanças de `k_qmv*`, `k_elem*`, `v1_qmv.rs`, `v3_elem.rs`, `bench_V1/V3.json`, `compare_V1/V3.json`, `ratchet_pending/V1/V3.json` e `_worker_reports/V3.md` pertencem às fatias paralelas V1/V3 e não foram atribuídas à V4a.

## 2. Comandos executados pelo juiz e resultados

### 2.1 Estado do ambiente

```text
$ ollama ps
NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL

$ pmset -g batt
Now drawing from 'AC Power'
```

Não havia modelo Ollama carregado e a máquina estava na tomada.

### 2.2 Workspace

```bash
cd engine && cargo test --workspace
```

**Exit code: 0.** Todos os alvos executados passaram. Trechos:

```text
Running tests/v4a_dense.rs
running 2 tests
test v4a_dense_gate ... ignored, precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored
test library_and_shapes_are_sane ... ok
test result: ok. 1 passed; 0 failed; 1 ignored
...
Running tests/v1_qmv.rs
test v1_qmv_gate ... ignored
test synthetic_qmv_matches_the_cpu_oracle_in_both_paths ... ok
test result: ok. 1 passed; 0 failed; 1 ignored
...
Running tests/v3_elem.rs
test v3_elem_gate ... ignored
test bad_shapes_fail_before_dispatch ... ok
test synthetic_kernels_match_the_cpu_oracle ... ok
test result: ok. 2 passed; 0 failed; 1 ignored
...
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
...
Doc-tests tokenizer
test result: ok. 0 passed; 0 failed
```

O target da V4a foi verde (`gpu --test v4a_dense`: 1 passou, 1 ignorado; o ignorado exige pack/GPU e foi executado separadamente nas §2.3). Não houve falha alheia a atribuir.

### 2.3 Gate específico da V4a — duas execuções independentes

Comando executado duas vezes, sob o lock e com `--release`:

```bash
cd engine
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
       LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v4a_dense -- --ignored --nocapture
```

**Primeira execução — exit code 0:**

```text
pack  : /Users/shibuka/.cache/llm-homelab/pack-aligned
dumps : /Users/shibuka/.cache/llm-homelab/dumps/v2
device: Apple M3 Max
pack mapeado: 6 arquivos, 2116 tensores, 21652324352 B
...
determinismo: 0 diferenças de 3328 valores (bit-idêntico: true)
...
=== V4a gate (N = 3 processos, mediana) ===
paridade T0 : 45 casos, pior mismatch_frac = 0.000e0 -> true
determinismo: bit-idêntico = true
GEMV 8192x256: 13.03 µs/dispatch, 322.0 GB/s p50 (alvo 200 GB/s)
V4a gate: PASS (T0 em 45 casos, determinismo bit-idêntico, GEMV [8192,256] 13.03 µs / 322.0 GB/s p50, AC=true)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out
```

**Segunda execução — exit code 0:**

```text
determinismo: 0 diferenças de 3328 valores (bit-idêntico: true)
...
=== V4a gate (N = 3 processos, mediana) ===
paridade T0 : 45 casos, pior mismatch_frac = 0.000e0 -> true
determinismo: bit-idêntico = true
GEMV 8192x256: 13.10 µs/dispatch, 320.2 GB/s p50 (alvo 200 GB/s)
V4a gate: PASS (T0 em 45 casos, determinismo bit-idêntico, GEMV [8192,256] 13.10 µs / 320.2 GB/s p50, AC=true)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out
```

Todas as 45 linhas medidas em cada uma das duas execuções tiveram `mismatch_frac=0`, `max_ulp_bf16=0`, `rel_l2=0`. A mensagem sobre `ngram-table.safetensors` ser pulado pelo no-copy é esperada: o sidecar n-gram é CPU-only e não participa da V4a.

Como efeito esperado do gate, `compare_V4a.json`, `bench_V4a.json` e `ratchet_pending/V4a.json` foram regenerados pelo binário de teste com a medição do juiz.

### 2.4 Ratchet

Executado após cada execução do gate:

```bash
python3 docs/tasks/_runner/ratchet.py check
```

**Exit code: 0**, nas duas vezes. Trecho final:

```text
machine 05f31e0b530b Apple M3 Max 48GB P12/E4 GPU40 macOS27 power=AC
...
V13a.mtp.draft1_mean_kl_vs_mtplx      best[05f31e0b530b]=8.81093e-06  now=8.81093e-06  ok
RATCHET OK
```

Nenhuma métrica rastreada apresenta `REGRESSION`.

### 2.5 Conferências estáticas e de escopo

Também executei:

```bash
git diff --stat pre-V4a
git diff --name-status pre-V4a
git diff --check pre-V4a
rg -n '#\[ignore|atomic|waitUntilCompleted|buffer_from_bytes|...' <arquivos V4a>
```

Resultados relevantes:

- `git diff --check pre-V4a`: sem saída (nenhum whitespace inválido);
- arquivos rastreados atribuíveis à V4a: `engine/crates/gpu/src/k_dense.rs` e `engine/crates/gpu/kernels/k_dense.metal`;
- arquivos V4a novos: `engine/crates/gpu/tests/v4a_dense.rs`, `docs/tasks/TASK-003-artifacts/{compare_V4a.json,bench_V4a.json}`, `docs/tasks/TASK-003-artifacts/ratchet_pending/V4a.json` e `docs/tasks/_worker_reports/V4a.md`;
- `docs/benchmarks/ratchet.json` não foi alterado;
- nenhuma alteração rastreada adicional da V4a foi encontrada; as demais são V1/V3/coordenação.

## 3. Critérios de aceite, um a um

| Critério | Limiar exigido | Medição do juiz | Resultado |
|---|---:|---:|---|
| Gate `v4a_dense` | PASS | 2/2 execuções PASS; cada uma com 3 processos | **OK** |
| `cargo test --workspace` | exit 0 | exit 0, sem falhas | **OK** |
| T0 `input_mix_weight_down` [256, 8192] | `mismatch_frac == 0` | 9/9 larguras: mismatch 0, ULP 0, rel_l2 0 | **OK** |
| T0 `input_mix_weight_up` [8192, 256] | `mismatch_frac == 0` | 9/9 larguras: mismatch 0, ULP 0, rel_l2 0 | **OK** |
| T0 `block_inject` de uma camada | `mismatch_frac == 0` | camada 0: 9/9; camada 20: 9/9; todos mismatch 0, ULP 0, rel_l2 0 | **OK** |
| T0 `mtp.fc_hidden` [2048, 2048] | `mismatch_frac == 0` | 9/9 larguras: mismatch 0, ULP 0, rel_l2 0 | **OK** |
| Total T0 da V4a | todos os casos T0 | 45/45; pior mismatch 0; pior ULP 0; pior rel_l2 0 | **OK** |
| Bandas GEMV [8192, 256], M=1 | ≥ 200 GB/s | execução 1: 322,0 GB/s p50; execução 2/final: **320,2249 GB/s p50** | **OK** |
| Tempo do GEMV | registrar µs | final: **13,10119 µs/dispatch** | **OK** |
| Determinismo | duas execuções bit-idênticas | 0 diferenças em 3328 valores, em todos os processos e nas 2 execuções do gate | **OK** |
| Métrica nova em `ratchet_pending/V4a.json` | existir e bater com o medido | `dense_gemv_8192x256_us=13,101190450556931` (min), `dense_gemv_8192x256_gbps=320,22494565153477` (max), mismatch 0 (min); todos idênticos ao `bench_V4a.json` final | **OK** |
| Ratchet global | sem REGRESSION | `RATCHET OK` | **OK** |
| Escopo editável | só V4a + artefatos/relatório permitidos | nenhuma violação atribuível à V4a | **OK** |

As larguras `M` efetivamente exercitadas foram 1, 2, 3, 4, 13, 64, 156, 256 e 512. Os cinco kernels/ordens de soma cobertos foram `gemv_bn8`, `gemv_bn1`, `steel` e `splitk` com 2, 4, 8, 16 e 32 partições.

## 4. Fidelidade à referência e revisão anti-trapaça

### 4.1 Fidelidade aritmética ao oráculo denso

O código foi confrontado com `model::mlx_emu::dense` (`mlx_emu.rs:882-1078`):

1. **Despacho:** `k_dense::dense_kernel` reproduz `dense::dense_kernel` para `Gemv`, `GemvWide` (mapeado pelo próprio oráculo a `steel_dot`) e `SplitK`; o teste unitário compara 17 shapes do modelo com o despachante do oráculo.
2. **GEMV M=1:** BN=8 exatamente quando `K >= 16*N && K > 64`; 4 valores contíguos por lane; FMA explícito; cadeia contínua; redução descendente 16/8/4/2/1 por `simd_shuffle_down`; parciais dos simdgroups somados sequencialmente; round BF16 final. O uso deliberado da borboleta descendente, em vez do `simd_sum` ascendente do MSL, corresponde a `gemv_dot` e é coberto por T0 real, inclusive no caso com cancelamento `input_mix_weight_up`.
3. **Steel:** acumulação f32 sequencial por saída; `K % 16` processado antes do prefixo alinhado; produto e soma separados por `#pragma METAL fp contract(off)`; arredondamento BF16 somente no fim.
4. **Split-K:** cada partição acumula em f32 e os totais são somados sequencialmente, sem atômicas, como `dense::matmul`.
5. **Layout/peso:** o kernel lê pesos BF16 diretamente do buffer do pack (`ushort`/`ushort4`), sem converter o peso para f32 e sem criar buffer de peso por cópia.

### 4.2 Teste real, não stub

- O gate abre o pack realinhado (`2.116` tensores mapeados), lê pesos BF16 reais e usa entradas reais de `P3/layer_00_prefill_layer_in.npy` e `P3/global_prefill_embed_out.npy`.
- A referência é calculada pelo oráculo CPU `dense::matmul` a partir dos mesmos pesos/entradas; não há valores de saída esperados hard-coded no kernel ou no teste.
- `#[ignore]` existe somente no gate que exige pack/GPU/dumps, com justificativa explícita; existe também teste sintético não ignorado, e o gate foi executado com `--ignored` como prescrito.
- Os limiares permaneceram `Tier::T0` e 200 GB/s. Não há `#[ignore]` indevido, stub, `todo!`, `unimplemented!` ou reference-output copiado.
- Não há `atomic_*` nas reduções. Não há `waitUntilCompleted` no caminho de produção; as esperas estão no harness do teste.
- Não há materialização f32 de pesos >64 MB: o único `alloc_f32` de peso é o tensor sintético pequeno [96, 512] do teste unitário; no gate, pesos vêm do pack no-copy. O oráculo CPU decodifica no máximo uma linha por vez, e não materializa a matriz inteira em f32.
- Não há `+1` em norma nem alteração de tolerância; a V4a não implementa normas.
- A medição de banda usa N=3 processos, 2 aquecimentos + 7 réplicas por processo e mediana; AC confirmado. A cadeia percorre 84 matrizes reais [8192, 256], com 352.407.552 bytes por cadeia, evitando medir apenas cache quente.

## 5. Achados e recomendações

Nenhum problema bloqueante, nenhuma falha de gate e nenhum aceite não atingido.

| Severidade | Local | Achado | Correção |
|---|---|---|---|
| Baixa, não bloqueante | `engine/crates/gpu/src/k_dense.rs:11` | O resumo da tabela menciona `simd_sum`, mas a implementação correta usa a borboleta descendente; o próprio MSL e o restante do comentário estão corretos. | Atualizar apenas a docstring em uma futura manutenção para dizer `shuffle_down`/borboleta descendente. |
| Baixa, não bloqueante | `engine/crates/gpu/tests/v4a_dense.rs:338,462` | Dois warnings `unused_mut` (`y_view`, `y_up`). | Remover os `mut`; não afeta o gate nem a correção. |
| Informativa, limite herdado do oráculo | `engine/crates/gpu/src/k_dense.rs:83-88`; `engine/crates/model/src/mlx_emu.rs:1058-1060`; `/tmp/mtplx-clean-v2/mtplx/kernels/hc_verify_read.py:29-37,121-128` | Para M=2..15, a V4a usa `steel_dot` porque o `dense::matmul` aceito pelo plano classifica `GemvWide` como “Provisional” e o emula com soma sequencial. O caminho otimizado do MTPLX para verify M=2..8 usa o `GemvWide` real da biblioteca MLX. Portanto, a V4a é T0 contra o oráculo CPU autoritativo e cumpre o aceite literal, mas este gate não prova bit-exatidão com o `GemvWide` real do MTPLX nesses widths. | Manter a V4a aprovada conforme o critério explícito; antes de uma afirmação de paridade bit-exata MTPLX em verify M=2..8 (por exemplo, no gate E2E/V4b), portar o `GemvWide` real ou obter emenda do owner que fixe o oráculo provisório. |

## 6. Conclusão

Todos os gates foram reproduzidos pelo juiz na tomada. O gate V4a passou duas vezes, o workspace inteiro passou, o ratchet global não teve regressão, os 45 casos T0 foram bit-idênticos ao oráculo CPU, o GEMV atingiu 320,22 GB/s p50 (meta ≥ 200) e registrou 13,10 µs/dispatch. Os artefatos existem e seus valores batem com a medição. Não foi encontrada trapaça nem violação de escopo atribuível à V4a.

VERDICT: PASS
