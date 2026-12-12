# Juiz da fatia V2a — Router MoE + `gather_qmv` na GPU

**Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash**

Data do julgamento: 2026-12-12  
Raiz: `/Users/shibuka/Projetos/llm-homelab`  
Plano: `docs/reviews/2026-12-12-plano-v1-fatias.md` §2, §3 (`### V2a`) e §4  
Correção do plano: `docs/reviews/2026-12-12-juiz-plano-v1.md`  
Especificação do worker: `docs/tasks/_worker_specs/V2a.md` e `docs/tasks/_worker_specs/COMMON.md`

## 1. Resumo

A implementação da V2a atende aos critérios numéricos da fatia:

- top-8 idêntico ao oráculo em **6240/6240** pares linha/camada do P3;
- probabilidades do router em T1, com `max_ulp_bf16 = 1`, `mismatch_frac <= 1,252e-4` e `rel_l2 <= 6,211e-5`;
- pesos normalizados em T1, com `max_ulp_bf16 = 1`, `mismatch_frac <= 8,013e-4` e `rel_l2 <= 1,023e-4`;
- `gather_qmv` em T0: **12/12 casos reais e 4/4 casos sintéticos** com `mismatch_frac = 0`, `max_ulp_bf16 = 0` e `rel_l2 = 0`;
- cadeia softmax → top-k → normalização → gather em **1 command buffer**, sem readback dos índices;
- determinismo: **4368 valores, 0 diferenças**;
- `V2a.gather_qmv_gbps = 253,56593558231015 GB/s` (mediana de 3 processos), com o ratchet pendente batendo com o artefato medido;
- `python3 docs/tasks/_runner/ratchet.py check`: **RATCHET OK**.

O gate `cargo test --workspace` completo não fechou por uma falha de compilação em `engine/crates/gpu/tests/v8a_qmv_wide.rs`, arquivo da fatia V8a, e o crate `gpu` também tem uma falha alheia em `engine/crates/gpu/src/k_attn.rs`, arquivo da V7. Conforme a regra explícita de atribuição de falhas paralelas do `COMMON.md`, essas falhas não são imputáveis à V2a. Todos os testes e binaries atribuíveis à V2a passaram.

## 2. Ambiente e escopo do diff

- `pmset -g batt`: `Now drawing from 'AC Power'`.
- `ollama ps`: nenhum modelo carregado.
- Pack: `$HOME/.cache/llm-homelab/pack-aligned`; dumps: `$HOME/.cache/llm-homelab/dumps/v2`.
- Todo comando que tocou GPU/pack foi executado sob `lockf -k /tmp/llmh-pack.lock`; os testes Rust de GPU foram executados com `--release`.
- `pre-V2a` aponta para `488137e`, quando os dois arquivos de código da V2a ainda eram stubs.
- O diff da V2a nos arquivos de código editáveis é:
  - `engine/crates/gpu/src/k_gather.rs`: stub → implementação e testes unitários;
  - `engine/crates/gpu/kernels/k_gather.metal`: stub → quatro variantes de `gather_qmv` e os kernels de router;
  - `engine/crates/gpu/tests/v2a_router_gather.rs`: novo.
- Os demais arquivos de `git diff pre-V2a` são atribuíveis às fatias irmãs e/ou aos artefatos exigidos pelo protocolo. `docs/benchmarks/ratchet.json` não foi alterado pela V2a.
- Não encontrei `buffer_from_bytes`, materialização de pesos em f32, `atomic_*`, chamada real a `waitUntilCompleted`, stub de kernel ou cópia da saída de referência para a saída comparada. O único `#[ignore]` é o gate real, que exige pack, dumps e GPU; os casos sintéticos e os testes unitários não são ignorados.

## 3. Comandos executados e resultados

### 3.1 Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Saída relevante:

```text
error: cannot find macro `ensure_eq` in this scope
  --> crates/gpu/tests/v8a_qmv_wide.rs:328:5
error: could not compile `gpu` (test "v8a_qmv_wide") due to 1 previous error
```

Atribuição: `engine/crates/gpu/tests/v8a_qmv_wide.rs` pertence à V8a e está fora dos três arquivos editáveis da V2a. A falha ocorreu antes de o runner da V2a ser executado; não há diagnóstico em arquivo da V2a.

Para separar a falha alheia, rodei:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace --exclude gpu
```

Trecho final:

```text
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
Doc-tests tokenizer
Running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

O `model` finished com `56 passed; 0 failed`, e os demais crates fora do `gpu` também passaram.

Para o crate `gpu` em que a V2a reside, rodei os testes unitários específicos e o binário da V2a:

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
       LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --lib k_gather::tests -- --nocapture
```

```text
running 6 tests
test k_gather::tests::bitonic_network_orders_stably ... ok
test k_gather::tests::synthetic_router_matches_the_cpu_oracle ... ok
...
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 43 filtered out
```

A execução ampla de `cargo test --release -p gpu --lib` teve **48 passed e 1 failed**; a única falha foi `k_attn::tests::kernel_source_has_every_kernel`, em `engine/crates/gpu/src/k_attn.rs:620`, arquivo da V7. Os seis testes de `k_gather` passaram na mesma execução.

### 3.2 Gate sintético, sem pack real e não ignorado

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
       LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v2a_router_gather -- --nocapture
```

```text
synthetic synth_g4fast: ... via k_gather_fast_q4, 6 pares -> mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic synth_g8fast: ... via k_gather_fast_q8, 6 pares -> mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic synth_g4slow: ... via k_gather_slow_q4, 6 pares -> mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
synthetic synth_g8slow: ... via k_gather_slow_q8, 6 pares -> mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
test result: ok. 1 passed; 0 failed; 1 ignored
```

O único ignorado é o gate que exige o pack real; o teste sintético acima passou normalmente.

### 3.3 Gate oficial da V2a

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
       LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v2a_router_gather -- --ignored --nocapture
```

Trechos da execução do juiz:

```text
teacher-forced pronto: 40 camadas x 156 posições em 18.7s
validação mixed: camada 00 (23 posições) rel_l2=2.105e-4 (tol 1e-2)
validação mixed: camada 01 (23 posições) rel_l2=2.730e-4 (tol 1e-2)
validação mixed: camada 02 (23 posições) rel_l2=3.306e-4 (tol 1e-2)
validação mixed: camada 03 (23 posições) rel_l2=0.000e0 (tol 1e-2)
validação mixed: camada 04 (23 posições) rel_l2=1.284e-4 (tol 1e-2)
validação mixed: camada 07 (23 posições) rel_l2=0.000e0 (tol 1e-2)
validação mixed: camada 39 (23 posições) rel_l2=0.000e0 (tol 1e-2)
router: 40 camadas x 156 posições, top-8 idêntico em 6240/6240 linhas; um command buffer por camada = true
cadeia router + gather em 1 command buffer(s) (alvo 1, sem waitUntilCompleted no meio)
determinismo: 4368 valores, 0 diferenças
bench gather: 120 dispatches/amostra (40 camadas x 3), 572129280 B/amostra -> 254.9 GB/s p50
processo 0: PASS em 0.4s (gather 254.9 GB/s p50, 2244.1 µs/amostra)
processo 1: PASS em 0.4s (gather 253.6 GB/s p50, 2256.3 µs/amostra)
processo 2: PASS em 0.4s (gather 253.6 GB/s p50, 2256.4 µs/amostra)
=== V2a gate (N = 3 processos, mediana) ===
gather_qmv: 253.6 GB/s p50 (2256.3 µs/amostra, 572129280 B/amostra)
determinismo: bit-idêntico nos 3 processos
V2a gate: PASS (gather_qmv 253.6 GB/s p50)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out
```

Todos os 12 casos reais de `gather_qmv`-saíram com:

```text
mismatch_frac=0.000e0 ulp=0 rel_l2=0.000e0 pass=true
```

### 3.4 Ratchet e artefatos

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

```text
machine 05f31e0b530b Apple M3 Max 48GB P12/E4 GPU40 macOS27 power=AC
...
RATCHET OK
```

Leitura segura por `json` dos artefatos:

| Artefato | Verificação |
|---|---|
| `docs/tasks/TASK-003-artifacts/compare_V2a.json` | existe; `pass=true`; 92/92 linhas passam; 80 linhas T1 do router + 12 linhas T0 do gather |
| `docs/tasks/TASK-003-artifacts/bench_V2a.json` | existe; `pass=true`; 3 runs; `V2a.gather_qmv_gbps=253.56593558231015`; 120 dispatches/amostra; 572129280 B/amostra |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/V2a.json` | existe; `V2a.gather_qmv_gbps`, direção `max`, `best=253.56593558231015`, batendo com o medido |

## 4. Conferência numérica dos critérios

| Critério da V2a | Limiar | Medido pelo juiz | Resultado |
|---|---:|---:|---|
| Top-8 igual ao oráculo, P3 | 6240/6240 linhas | 6240/6240; 0 linhas divergentes em 40 camadas | OK |
| Empates sintéticos | casos de empate de fronteira e ordem estável | 11 máximos iguais → 8 índices maiores; 9 empatados na fronteira; rede bitônica comparada ao argsort lexicográfico | OK |
| Probabilidades do softmax | T1: ULP ≤ 1; mismatch ≤ 2e-2; rel_l2 ≤ 3e-3 | ULP máx. 1; mismatch máx. 1,252003205128205e-4; rel_l2 máx. 6,211060580290197e-5; 40/40 camadas | OK |
| Pesos normalizados | T1 linear: ULP ≤ 1; mismatch ≤ 1e-3; rel_l2 ≤ 3e-3 | ULP máx. 1; mismatch máx. 8,012820512820513e-4; rel_l2 máx. 1,0227770008051924e-4; 40/40 camadas | OK |
| `gather_qmv` real | T0: mismatch = 0 | 12/12 casos, mismatch 0, ULP 0, rel_l2 0 | OK |
| `gather_qmv` sintético | caminhos fast/slow, 4/8 bits | 4/4 casos, mismatch 0, ULP 0, rel_l2 0 | OK |
| Command buffer único | 1 | 1 por camada e 1 na cadeia router+gather | OK |
| Sem readback dos índices | índices permanecem em buffer GPU | o kernel lê `indices[pair]` no device; a cadeia usa a saída GPU do top-k diretamente | OK |
| Determinismo | bit-exato | 4368 valores, 0 diferenças; 3 processos | OK |
| Ratchet | nenhuma regressão | `RATCHET OK`; métrica pendente = medição | OK |
| Escopo de arquivos | somente os três arquivos de código da V2a | diff atribuível: `k_gather.rs`, `k_gather.metal`, `v2a_router_gather.rs` | OK |

## 5. Fidelidade à referência

- `docs/reference/mlx-0.32.2-quantized-dispatch.md` §6 especifica `N_READS=4`, `simd_max`, `fast::exp`, soma/`simd_sum`, multiplicação pelo recíproco e um único arredondamento bf16. `k_router_softmax` segue essa ordem; o desvio residual do `fast::exp` foi medido e permanece dentro de T1.
- A mesma referência registra que o `argpartition` da GPU do MLX materializa um argsort estável ascendente por `(probabilidade, índice)`; os últimos oito índices retêm, portanto, o índice maior no empate de fronteira. A rede bitônica de `k_router_topk` usa a ordem total `(probabilidade, índice)`, produz `idx_asc` na ordem do `argpartition` e `idx_desc` na ordem pública. A comparação integral com `moe_block::select_topk` confirmou as duas ordens.
- Em `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py` (~linhas 1405–1409, 1446–1450 e 1489–1495), o MTPLX usa `softmax(..., precise=True)`, `argpartition(kth=-8)[..., -8:]`, `take_along_axis` e normalização dos pesos. A V2a cobre essa cadeia e a normalização contra o oráculo CPU aprovado.
- Para `gather_qmv`, a referência interna `mlx_emu::qk::gather` escolhe o caminho `qmv` no regime exercitado e a implementação Metal replica a aritmética da V1. O `#pragma METAL fp contract(off)` é o remédio expressamente autorizado pelo §2 do plano para preservar T0.
- Nos casos de prefill com `R=184` e `E=256`, `R/E=0`, portanto o oráculo também usa `gather_qmv`, não `gather_qmm_rhs`; isso é consistente com a regra `R >= 64 && R/E >= 4` apontada no §4 do plano.

## 6. Problemas encontrados

1. **Externo à V2a — gate de workspace bloqueado por fatia irmã.** `engine/crates/gpu/tests/v8a_qmv_wide.rs:328` não compila por `ensure_eq!` ausente; `engine/crates/gpu/src/k_attn.rs:620` falha no teste de fonte do kernel da V7. **Correção exigida:** os donos de V8a/V7 devem corrigir seus arquivos. **Não reprova a V2a**, por ser falha alheia em workspace paralelo, conforme o `COMMON.md`.
2. **Baixa — imprecisão numérica no relatório do worker.** `docs/tasks/_worker_reports/V2a.md:71,84,104` informa `mismatch_frac` máximo de `2,5e-5` e 37/40 probabilidades bit-idênticas; a medição completa do juiz encontrou `1,252003205128205e-4` e 35/40 probabilidades bit-idênticas (os pesos ficaram 39/40 bit-idênticos). **Correção recomendada:** atualizar esses números no relatório. Isso não altera o tier T1 nem viola o aceite.
3. **Baixa — cobertura direta de `w_asc`.** `engine/crates/gpu/tests/v2a_router_gather.rs:944-949` calcula `expected_exec_weights`, mas a comparação usa `w_desc`; `synthetic_ties` também permanece vazio em `engine/crates/gpu/tests/v2a_router_gather.rs:1123`. **Correção recomendada:** comparar explicitamente `w_asc` com `expected_exec_weights` e registrar os casos sintéticos de empate no artefato. Não há trapaça: os pesos públicos e a ordem de execução já são confrontados pelo oráculo, e os casos sintéticos não ignorados passaram.

Nenhum problema acima viola os critérios de aceite da V2a. A implementação é real, usa o oráculo CPU e o pack no-copy, não contém limiar relaxado, stub fingindo passar ou materialização de pesos.

VERDICT: PASS
