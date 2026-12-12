# Veredito do juiz — fatia V2b (bloco MoE de decode, M = 1)

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

Data: 2026-12-12 · Raiz: `/Users/shibuka/Projetos/llm-homelab` · Máquina: M3 Max 48 GB (`05f31e0b530b`), Apple GPU 40 núcleos, macOS 27.

Base do julgamento: `docs/tasks/_judge_specs/COMMON.md`, `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2, §3 V2b e §4), `docs/reviews/2026-12-12-juiz-plano-v1.md`, `docs/tasks/_worker_specs/V2b.md` + `COMMON.md`, `docs/tasks/_worker_reports/V2b.md`, os arquivos da fatia e a referência MTPLX read-only `/tmp/mtplx-clean-v2/mtplx`.

**Não implementei nada.** Git foi usado somente para leitura (`git diff pre-V2b`, `git show`, `git status`). Não houve commit/reset/checkout/stash nem `cargo clean`. A única edição manual deste julgamento é este relatório; o gate da fatia regenerou, como efeito colateral previsto, `bench_V2b.json`, `compare_V2b.json` e `ratchet_pending/V2b.json`.

## 1. Resumo

| item | resultado |
|---|---|
| Gate da V2b (`v2b_moe_block`, N = 3 processos) | **PASS**, exit 0, medido por mim em `--release` sob `lockf` |
| `cargo test --workspace` literal | **exit 101**, por uma única asserção da V5b, fora da V2b; também rodei as variantes de atribuição |
| `cargo test --release --workspace --exclude gpu` | **PASS**, exit 0, sob `lockf` |
| `cargo test -p gpu -- --skip source_contains_every_stage_and_keeps_state_f32` | **PASS**, exit 0; V2b: 2 passed, 1 ignored |
| Alvos V2b em `--release` | **PASS**: 2 testes não ignorados + 6 testes unitários de `blk_moe` |
| `python3 docs/tasks/_runner/ratchet.py check` | **RATCHET OK**, exit 0 |
| GPU × CPU-`Bf16Emu` | pior `rel_l2 = 1,744848e-4` ≤ `2e-3`; 40 camadas × 16 linhas em cada um dos 3 processos |
| GPU × MLX | forçado, próprio e probabilidades do router: `rel_l2 = 0`, ULP 0 nas 7 camadas dumpadas |
| Escopo | código da V2b = `blk_moe.rs`, `blk_moe.metal`, `v2b_moe_block.rs`; as demais diferenças são de fatias paralelas |
| Trapaças bloqueantes | **nenhuma** |
| Problemas | 1 média e 2 baixas, detalhados abaixo; nenhuma delas viola o aceite numérico desta fatia |

## 2. Ambiente e precondições

```text
$ pmset -g batt
Now drawing from 'AC Power'

$ ollama ps
NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL
(vazio)

$ lsof -nP -iTCP:8010
(vazio)

LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned
LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
```

O gate da V2b, os alvos V2b em `--release` e a repetição travada do workspace foram executados sob `lockf -k /tmp/llmh-pack.lock`. Antes dessas repetições, rodei duas sondagens diagnósticas do workspace/GPU sem lock; elas executaram apenas testes não ignorados e não o gate que abre o pack. O `ratchet.py check` é somente leitura e não precisa do lock.

## 3. Comandos rodados + saídas (trechos)

### 3.1 Gate obrigatório da fatia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
       LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v2b_moe_block -- --ignored --nocapture
```

Saída medida por mim:

```text
teacher-forced pronto: 40 camadas x 156 posições em 18.8s
validação mixed: camada 00 (23 posições) rel_l2=2.105e-4 (tol 1e-2)
validação mixed: camada 01 (23 posições) rel_l2=2.730e-4 (tol 1e-2)
validação mixed: camada 02 (23 posições) rel_l2=3.306e-4 (tol 1e-2)
validação mixed: camada 03 (23 posições) rel_l2=0.000e0 (tol 1e-2)
validação mixed: camada 04 (23 posições) rel_l2=1.284e-4 (tol 1e-2)
validação mixed: camada 07 (23 posições) rel_l2=0.000e0 (tol 1e-2)
validação mixed: camada 39 (23 posições) rel_l2=0.000e0 (tol 1e-2)

diagnóstico camada 21 linha 87: max_ulp=2 mismatch=4.88e-4 gain=0.21875
  elemento 1130: gpu=-1.296997070e-3 cpu=-1.312255859e-3 ulp=2

MLX forçado: camada 00 rel_l2=0.000e0 ulp=0 mismatch=0.00e0 pass=true (tol 1e-2)
MLX próprio:  camada 00 rel_l2=0.000e0 top-8 idêntico=true probs rel_l2=0.000e0 pass=true
...
MLX forçado: camada 39 rel_l2=0.000e0 ulp=0 mismatch=0.00e0 pass=true (tol 1e-2)
MLX próprio:  camada 39 rel_l2=0.000e0 top-8 idêntico=true probs rel_l2=0.000e0 pass=true

determinismo: camada 00 acumulado 0 diferenças
determinismo: camada 01 acumulado 0 diferenças
determinismo: camada 39 acumulado 0 diferenças
processo 0: PASS em 7.1s (18 dispatches/passo, 1 command buffer/passo = true)
processo 1: PASS em 5.9s (18 dispatches/passo, 1 command buffer/passo = true)
processo 2: PASS em 6.1s (18 dispatches/passo, 1 command buffer/passo = true)

=== V2b gate (N = 3 processos, mediana) ===
GPU × CPU-Bf16Emu: 40 camadas x 16 linhas, pior rel_l2=1.745e-4 (tol 2e-3)
GPU × MLX forçado: pior rel_l2=0.000e0 (tol 1e-2)
GPU × MLX próprio:  pior rel_l2=0.000e0
roteador GPU × MLX: pior rel_l2=0.000e0
tempo por camada: 139.2 µs (mediana de 40 camadas; mediana dos mínimos 129.1 µs)
composição: 18 dispatches/passo, 1 command buffer/passo
determinismo: bit-idêntico nos 3 processos
V2b gate: PASS (pior rel_l2 vs CPU 1.745e-4, vs MLX forçado 0.000e0, 139.2 µs/camada)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out
__EXIT_CODE__=0
```

O aviso de `ngram-table.safetensors` não alinhado a 16 KiB é esperado: o sidecar é CPU-only e a GPU o ignora.

### 3.2 Workspace literal e atribuição da falha alheia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

Única falha:

```text
test blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32 ... FAILED
...
thread 'blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32' panicked at
  crates/gpu/src/blk_gdn.rs:601:9:
assertion failed: !REC_KERNEL_SOURCE.contains("atomic")
test result: FAILED. 66 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out
__EXIT_CODE__=101
```

`engine/crates/gpu/src/blk_gdn.rs` e `engine/crates/gpu/kernels/k_gdn_rec.metal` pertencem à **V5b**, não à V2b. É exatamente a exceção prevista no `COMMON.md` para fatias paralelas. Em seguida, repeti o workspace em release e sob lock; a árvore paralela da V5b já tinha mudado e passou a falhar até na compilação do alvo alheio:

```text
$ lockf -k /tmp/llmh-pack.lock cargo test --release --workspace
error: argument never used
   --> crates/gpu/tests/v5b_gdn_block.rs:623:17
error: could not compile `gpu` (test "v5b_gdn_block") due to 1 previous error
__EXIT_CODE__=101
```

Essa segunda falha também é exclusivamente da V5b. Para isolar a V2b, rodei:

```bash
cargo test --workspace --exclude gpu
# ... model 56 passed; server 3+7+9+1 ignored; tokenizer 1; doc-tests 0
__EXIT_CODE__=0

lockf -k /tmp/llmh-pack.lock cargo test --release --workspace --exclude gpu
# ... model 56 passed; server 3+7+9+1 ignored; tokenizer 1; doc-tests 0
__EXIT_CODE__=0

cargo test -p gpu -- --skip source_contains_every_stage_and_keeps_state_f32
# gpu lib: 66 passed, 1 filtered out
# v2b_moe_block: 2 passed, 1 ignored
# todos os demais alvos não ignorados: passed
__EXIT_CODE__=0
```

Não corrigi nem editei o arquivo alheio.

### 3.3 Alvos específicos da V2b em release

```text
$ lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v2b_moe_block
running 3 tests
test v2b_moe_block_gate ... ignored
test bad_shapes_fail_before_dispatch ... ok
test synthetic_moe_kernels_match_the_scalar_reference ... ok
test result: ok. 2 passed; 0 failed; 1 ignored
__EXIT_CODE__=0

$ cargo test --release -p gpu --lib blk_moe::tests
running 6 tests
6 passed; 0 failed
__EXIT_CODE__=0
```

O único `#[ignore]` é o gate real, que exige pack, dumps e GPU; os kernels próprios também têm testes sintéticos não ignorados e reais.

### 3.4 Ratchet

```text
$ cd /Users/shibuka/Projetos/llm-homelab
$ python3 docs/tasks/_runner/ratchet.py check
machine 05f31e0b530b Apple M3 Max 48GB P12/E4 GPU40 macOS27 power=AC
...
V7.sdpa_2pass_over_mlx_floor_max        best=1.94227 now=1.94227 ok
RATCHET OK
__EXIT_CODE__=0
```

Não houve `REGRESSION`.

### 3.5 Artefatos medidos e consistência com o ratchet pendente

Auditoria feita com `json`/`statistics`, sem despejar os JSONs grandes:

```text
compare_V2b.json:
  pass=True
  rows=3903
  todas as 3903 linhas com pass=true

  V2b.moe_block (GPU×CPU):       1920 linhas; max rel_l2=1.744848457948313e-4
                                 max mismatch_frac=4.8828125e-4; max ULP=2
  V2b.moe_routing (GPU×CPU):     1920 linhas; rel_l2=0; mismatch=0; ULP=0
  V2b.moe_block_vs_mlx forçado:    21 linhas; rel_l2=0; mismatch=0; ULP=0
  V2b.moe_block_vs_mlx próprio:    21 linhas; rel_l2=0; mismatch=0; ULP=0
  V2b.router_probs_vs_mlx:         21 linhas; rel_l2=0; mismatch=0; ULP=0

bench_V2b.json:
  pass=True; processes=3; rows_per_layer=16
  run 0: pass=True, 1301 rows, 18 dispatches, one_command_buffer=True, determinism=True
  run 1: pass=True, 1301 rows, 18 dispatches, one_command_buffer=True, determinism=True
  run 2: pass=True, 1301 rows, 18 dispatches, one_command_buffer=True, determinism=True
  validação mixed: 21 amostras, máximo rel_l2=3.3060083082542415e-4

ratchet_pending/V2b.json:
  V2b.moe_decode_layer_us = 139.24995437264442
  bench[metrics][V2b.moe_decode_layer_us] = 139.24995437264442  (igual bit a bit)
  V2b.moe.rel_l2_vs_cpu = 0.0001744848457948313
  bench[metrics][V2b.moe.rel_l2_vs_cpu] = 0.0001744848457948313 (igual bit a bit)
```

As 1920 linhas CPU equivalem a `40 × 16 × 3`; as 21 linhas de cada comparação MLX equivalem a `7 × 3`. Não há linha omitida nem aprovação indevida.

### 3.6 Escopo (`git diff pre-V2b`, somente leitura)

Atribuição das diferenças relevantes:

| arquivo | atribuição |
|---|---|
| `engine/crates/gpu/src/blk_moe.rs` | V2b |
| `engine/crates/gpu/kernels/blk_moe.metal` | V2b (stub do próprio V2b, preenchido; ver ressalva documental P2) |
| `engine/crates/gpu/tests/v2b_moe_block.rs` | V2b |
| `docs/tasks/TASK-003-artifacts/{compare,bench}_V2b.json` | artefatos da V2b |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/V2b.json` | ratchet pendente da V2b |
| `docs/tasks/_worker_reports/V2b.md` | relatório da V2b |

`blk_gdn.rs`/`k_gdn_rec.metal`/`v5b_gdn_block.rs` são V5b; `blk_hc.rs`/`v4b_hc_top.rs` são V4b; `blk_ple.rs`/`v6_ple.rs` são V6; `blk_qsa.rs`/`k_attn.rs`/`v7_qsa.rs` são V7. Essas diferenças paralelas não foram atribuídas à V2b. A V2b não editou `docs/benchmarks/ratchet.json`.

`git diff --check pre-V2b -- <arquivos V2b>` não produziu saída.

## 4. Tabela de critérios de aceite

| # | Critério | Limiar/contrato | Evidência medida por mim | status |
|---|---|---|---|---|
| 1 | Gate `v2b_moe_block` | exit 0 | exit **0**, 3 processos, todos PASS | **OK** |
| 2 | `cargo test --workspace` | verde ou falha alheia atribuível | exit 101 apenas em `blk_gdn`/`v5b_gdn_block` (V5b); workspace release excluído e gpu com o único teste alheio pulado: exit 0 | **OK por atribuição** |
| 3 | Ratchet global | nenhum `REGRESSION` | `RATCHET OK` | **OK** |
| 4 | Composição do bloco | router + gather gate/up + swiglu + gather down + combine + shared expert/gate | 18 dispatches, 1 command buffer por passo; ordem inspecionada em `blk_moe.rs:441-500` | **OK** |
| 5 | Sem fusão de kernels nesta fatia | fusões ficam para V11b | somente `k_moe_repeat_row` e `k_moe_combine` são próprios; demais APIs reutilizadas | **OK** |
| 6 | Ordem do combine/shared expert | ordem MLX e fronteiras bf16 | `k_moe_combine` soma slots sequencialmente e shared por último; 7/7 camadas MLX bit-exatas | **OK** |
| 7 | GPU × CPU-`Bf16Emu`, 40 camadas | `rel_l2 ≤ 2e-3` | pior **1,744848e-4**; 640 passos por processo, 1920 linhas no artefato | **OK** |
| 8 | Entrada `mixed` teacher-forced do P3 | replicação fiel | validação contra P2 em 7 camadas: máximo **3,306008e-4** ≤ 1e-2 | **OK** |
| 9 | GPU × MLX, limiar S3b | `rel_l2 ≤ 1e-2` | forçado/próprio/router: **0,0** em todas as 21 linhas de cada tipo | **OK** |
| 10 | Roteamento próprio | top-8/pesos do oráculo | 1920 linhas: índices verificados e `rel_l2=0`, ULP 0 | **OK** |
| 11 | Determinismo | bit-idêntico | 0 diferenças nas camadas 0, 1 e 39, nos 3 processos | **OK** |
| 12 | Um command buffer por passo | 1 | `one_command_buffer=True` em todos os runs | **OK** |
| 13 | Tempo por camada | medido | 139,25 µs no run 0; 140,06 µs no run 1; terceiro processo com clock degradado, 315,73 µs — ver P1 | **OK com ressalva P1** |
| 14 | Ratchet pendente | 2 métricas, valores iguais ao medido | `V2b.moe_decode_layer_us=139,249954...`; `V2b.moe.rel_l2_vs_cpu=1,744848e-4`; igualdade exata com `bench_V2b.json` | **OK** |
| 15 | Pesos no-copy / sem f32 materializado | obrigatório | `GpuPack`/`GpuTensor` em todas as 8 matrizes; nenhuma cópia de peso nem `buffer_from_bytes` | **OK** |
| 16 | Escopo | somente arquivos da fatia/artefatos | código da V2b e artefatos atribuídos no §3.6 | **OK com ressalva P2** |

## 5. Auditoria de trapaças e fidelidade à referência

### 5.1 Trapaças

Nenhuma trapaça bloqueante encontrada:

1. **Teste vazio/stub:** não. O gate executa o bloco real sobre o pack real, o oráculo CPU e dumps MLX. Há também teste sintético dos dois kernels MSL, com comparação escalar, e teste negativo de shapes.
2. **Limiar de aceite afrouxado:** o aceite do bloco no plano é explicitamente `rel_l2 ≤ 2e-3`; ele é aplicado em `v2b_moe_block.rs:679-685`. `mismatch_frac` também permanece limitado a `1e-3`. O `max_ulp` foi retirado apenas do **tier artificial do bloco**, porque o plano não impõe ULP ≤ 1 a um bloco composto; o valor observado (2) continua registrado. Não há cópia de referência como saída: a GPU calcula os 640 passos por processo a partir do pack e dos dumps são apenas referências.
3. **Valores hard-coded:** dimensões, top-k e limiares são constantes de contrato; não há resultado de saída codificado. O `mixed` é regenerado/validado contra os dumps, e os artefatos contêm todas as 3903 medições.
4. **`#[ignore]` indevido:** apenas o gate real é ignorado no `cargo test` normal e ele é executado com `--ignored` sob lock; os testes sintéticos e unitários rodam sem `--ignored`.
5. **f32 materializado > 64 MB / peso copiado:** não. O maior vetor f32 individual é o cache de teacher forcing, `40×156×2048×4 = 51.117.120 B` (< 64 MiB); ao serializá-lo, o harness de teste mantém também ~51 MiB de bytes crus, mas isso é cache CPU-only de teste, não peso nem caminho de produção. Nenhum peso é materializado em f32. A arena GPU por passo tem apenas cerca de 200 KiB.
6. **`+1` em norms, atomics, `waitUntilCompleted` no meio do decode:** nenhuma ocorrência no código da V2b; não há redução atômica e o único command buffer é comitado ao fim do passo.
7. **Determinismo:** verificado por bytes, não apenas por `rel_l2`.

### 5.2 Fidelidade à referência MTPLX

A referência read-only `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py:1481-1497` implementa o caminho stock: `softmax(..., precise=True)`, `argpartition(kth=-k)`, `take_along_axis`, normalização dos scores, `switch_mlp(x, inds)`, `(y * scores[..., None]).sum(axis=-2)` e `shared_y = sigmoid(shared_expert_gate(x)) * shared_expert(x)`.

O código da V2b reproduz:

- softmax preciso e top-8 estável herdados da V2a;
- ordem de execução ascendente usada na redução;
- `round_bf16` em cada produto e cada soma no combine;
- shared expert por último, com gate sigmoidal;
- `repeat_row` com arredondamento bf16 antes dos gathers;
- nenhuma fusão antecipada nem mudança da ordem do combine.

A evidência mais forte é independente do oráculo Rust: nas 7 camadas com dump de decode, as saídas forçada e própria, as probabilidades do router e os índices top-8 são **bit-exatos** contra o MLX. O dump `topk_idx` está em ordem ascendente; o teste usa essa ordem de execução e a ordem pública continua disponível separadamente.

## 6. Problemas encontrados

### P1 — Média, não bloqueante para o aceite: agregação temporal não usa a mediana dos 3 processos

- **Arquivo/linhas:** `engine/crates/gpu/tests/v2b_moe_block.rs:1114-1117` (e metadados em `:1157`, `:1164-1177`).
- **Evidência:** o gate executou três processos, mas `layer_us` e `layer_us_min` vêm de `runs[0]`. Na rodada medida por mim, as medianas por processo foram **139,25 / 140,06 / 315,73 µs**; o terceiro processo sofreu degradação de clock (possível contenção paralela), mas o agregador publicado ignorou-o. A mediana entre as três medianas seria **140,06 µs**, enquanto o ratchet pendente publica **139,25 µs**.
- **Correção recomendada:** agregar a mediana das medianas dos 3 processos (como V1/V2a/V4a/V7), registrar as três medianas e rejeitar/repetir uma rodada claramente contaminada antes de publicar o ratchet. O valor publicado é 0,58% menor que a mediana correta, portanto é **conservador** para uma ratchet `min` (torna o piso futuro mais estrito, não mais frouxo), e o aceite da V2b não impõe teto de tempo; por isso não reprovei a fatia.

### P2 — Baixa, documental: a lista explícita de arquivos da V2b omite o kernel MSL

- **Arquivo/linhas:** plano `docs/reviews/2026-12-12-plano-v1-fatias.md:202` versus `:143` e `:468`; arquivo `engine/crates/gpu/kernels/blk_moe.metal`.
- **Evidência:** a lista da seção V2b cita apenas `src/blk_moe.rs` e o teste, mas o esqueleto da V0b criou `kernels/blk_moe.metal` com o marcador `owned by V2b`, e a regra geral diz que cada fatia tem `src/<mod>.rs`, `kernels/<mod>.metal` e `tests/v<x>_*.rs` próprios. A alteração é, portanto, do arquivo reservado à própria V2b, não uma invasão de slice alheio.
- **Correção recomendada ao owner/coordenador:** emendar a lista da V2b para incluir `engine/crates/gpu/kernels/blk_moe.metal` e corrigir a frase “só os da minha lista” do relatório do worker.

### P3 — Baixa, semântica do artefato: linha de bloco rotulada `T1` sem o limite de ULP do T1

- **Arquivo/linhas:** `engine/crates/gpu/tests/v2b_moe_block.rs:93-98` e `:674`; `engine/crates/gpu/src/harness.rs:68-75` rotula qualquer `TierKind::Linear` como `T1`.
- **Evidência:** `BLOCK_TIER.max_ulp_bf16 = u32::MAX`; um elemento em 1.310.720 valores diverge 2 ULP bf16 do oráculo CPU, embora o `rel_l2` do bloco seja apenas `1,744848e-4`. O plano V1 §2 impõe ao bloco apenas `rel_l2 ≤ 2e-3`, e o valor máximo de ULP está registrado; portanto o aceite numérico não foi violado.
- **Correção recomendada:** não apresentar essa linha como T1 completo; usar um rótulo explícito de “paridade de bloco por rel_l2” ou registrar separadamente o limite de ULP, para que um consumidor futuro do `compare_V2b.json` não interprete `tier: T1` como ULP ≤ 1.

### Observação não bloqueante

`MlxMoe::public_order` (`v2b_moe_block.rs:536`) não é usado e gera warning `dead_code`; pode ser removido numa limpeza futura.

## 7. Conclusão

Todos os gates atribuíveis à V2b passaram; a falha literal do workspace é exclusivamente da V5b e está coberta pela regra de fatias paralelas. Os critérios objetivos foram medidos por mim: pior GPU × CPU `1,744848e-4` contra `2e-3`, GPU × MLX bit-exato nas 7 camadas disponíveis, roteamento bit-exato, determinismo bit-exato, 18 dispatches em um command buffer, artefatos íntegros e ratchet pendente existente e igual ao medido. Não encontrei cópia de referência, stub, limiar de aceite afrouxado, peso copiado ou outra trapaça bloqueante. As ressalvas acima são de protocolo/documentação e não violam o aceite desta fatia.

VERDICT: PASS
