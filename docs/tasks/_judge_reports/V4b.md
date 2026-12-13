# Veredito do juiz — fatia V4b (HC read/write, top mixer e lm_head)

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash

Data: 2026-12-12 · Raiz: `/Users/shibuka/Projetos/llm-homelab` · Máquina: M3 Max 48 GB (`05f31e0b530b`), Apple GPU 40 núcleos, macOS 27, na tomada (`pmset -g batt` = **AC Power**).

Base do julgamento: `docs/tasks/_judge_specs/COMMON.md`, `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2, §3 V4b, §4 e §5.1), `docs/reviews/2026-12-12-juiz-plano-v1.md`, `docs/tasks/_worker_specs/V4b.md` + `COMMON.md`, `docs/tasks/_worker_reports/V4b.md`, `docs/reference/mlx-0.32.2-quantized-dispatch.md` e a referência MTPLX read-only `/tmp/mtplx-clean-v2/mtplx`.

**Não implementei nada.** Git foi usado somente para leitura (`git diff pre-V4b`, `git show`, `git status`, `git log`). Não houve commit/reset/checkout/stash nem `cargo clean`. A única edição manual deste julgamento é este relatório; o gate regenerou, como efeito colateral previsto, `bench_V4b.json` e `ratchet_pending/V4b.json`. `compare_V4b.json` permaneceu byte a byte idêntico.

## 1. Resumo

| item | resultado |
|---|---|
| Gate exato da V4b | **PASS**, exit 0; executado duas vezes pelo juiz |
| `cargo test --workspace` literal | **exit 101**, somente por um teste da V5b em paralelo; atribuído conforme o COMMON |
| Workspace em release, pulando apenas o teste alheio da V5b | **PASS**, exit 0 |
| `python3 docs/tasks/_runner/ratchet.py check` | **RATCHET OK**, exit 0 |
| HC × CPU, 80 blocos P3 | pior `rel_l2`: read **1,207394661e-4**, inject **4,012154433e-5**, write **9,436121106e-5**; decode `rows=1` = 0 — todos ≤ `2e-3` |
| Logits do topo a partir de `layer_39_out` × CPU | **NÃO ATINGE T1**: cadeia completa tem `max_ulp_bf16 = 214`; T1 exige ≤ 1 |
| Argmax GPU × CPU | **156/156**, `max_val` com diferença 0 |
| Determinismo | 0 diferenças em 248.321 valores (M=1) e 38.738.076 valores (M=156); `compare_V4b.json` byte-idêntico nas duas execuções do juiz |
| Artefatos/ratchet pendente | existem e batem com o medido |
| Bloqueios | **T1 da cadeia do topo foi relaxado no teste** e o HC “teacher-forced” não usa as entradas/saídas arquiteturais de todos os blocos |

**Veredito: FAIL.** O gate executável passou, mas o aceite literal “logits do top × CPU em T1, partindo de `layer_39_out`” não foi atingido, e o teste substituiu o T1 por uma exceção local não aprovada. Além disso, o laço HC não exercita o fluxo teacher-forced real do MLP em todas as camadas.

## 2. Ambiente e precondições

```text
$ pmset -g batt
Now drawing from 'AC Power'

$ ollama ps
NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL
(vazio)
```

Variáveis usadas nos comandos:

```bash
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned"
export LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
```

Todos os comandos que tocaram pack/GPU foram executados sob `lockf -k /tmp/llmh-pack.lock`; os testes Rust de gate usaram `--release`. O `ratchet.py check` é somente leitura.

## 3. Comandos rodados + saídas (trechos)

### 3.1 Gate obrigatório da fatia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p gpu --test v4b_hc_top -- --ignored --nocapture
```

Primeira execução do juiz:

```text
=== V4b HC × CPU-Bf16Emu (40 camadas × attn/mlp, P3 teacher-forced, 156 linhas) ===
HC × CPU: 80 blocos, pior read 1.207e-4 (camada 25 attn), pior inject 4.012e-5, pior write 9.436e-5 (camada 25 attn), decode(rows=1) 0.000e0

mixer × CPU: rel_l2=3.330e-6 mismatch_frac=3.130e-6 ulp=4
mixer × CPU (rows=1): rel_l2=0.000e0

lm_head rows=1   (k_qmv_fast_q8): rel_l2=0 mismatch=0 ulp=0 pass=true
lm_head rows=2   (k_qmv_wide_q8_m2): rel_l2=0 mismatch=0 ulp=0 pass=true
lm_head rows=3   (k_qmv_wide_q8_m3): rel_l2=0 mismatch=0 ulp=0 pass=true
lm_head rows=12  (k_qmv_wide_q8_m12): rel_l2=0 mismatch=0 ulp=0 pass=true
lm_head rows=13  (k_qsa_qmm): rel_l2=0 mismatch=0 ulp=0 pass=true
lm_head rows=156 (k_qsa_qmm): rel_l2=0 mismatch=0 ulp=0 pass=true

cadeia topo (GPU) × CPU: rel_l2=2.727e-5 mismatch_frac=8.650e-5 ulp=214
  (máx ulp fora de cancelamento: 1)
argmax: GPU == CPU em 156/156 posições; |max_val GPU - CPU| = 0.000e0
informativo × MLX: logits rel_l2=2.727e-5, argmax GPU == MLX em 156/156

determinismo topo M=1: 0 diferenças de 248321 valores
determinismo topo M=156: 0 diferenças de 38738076 valores

=== V4b gate (N = 3 processos, mediana) ===
HC × CPU     : 80 blocos (156 linhas), pior read 1.207e-4, pior write 9.436e-5 (limiar 2.0e-3); decode(rows=1) 0.000e0
mixer × CPU  : 3.330e-6 (decode 0.000e0)
logits × CPU : pior rel_l2 0.000e0 em rows=1 (mismatch 0.000e0, ulp 0); cadeia 2.727e-5
argmax       : 156/156 posições iguais à CPU (× MLX 156/156)
determinismo : bit-idêntico = true
topo decode  : 1415.6 µs/passo (mixer 47.7, lm_head 1354.4, argmax 20.5)
V4b gate: PASS em 41.5s
test result: ok. 1 passed; 0 failed; ... finished in 41.53s
__V4B_GATE_EXIT=0__
```

Segunda execução do juiz, exigida para a parcela T0/determinismo:

```text
cadeia topo (GPU) × CPU: rel_l2=2.727e-5 mismatch_frac=8.650e-5 ulp=214
argmax: GPU == CPU em 156/156 posições
determinismo topo M=1: 0 diferenças de 248321 valores
determinismo topo M=156: 0 diferenças de 38738076 valores
V4b gate: PASS em 40.4s
__V4B_GATE_RUN2_EXIT=0__
COMPARE_SHA_BEFORE=20fdf4d3a527622dbb6a6034cb770b713ec0b0e3d5fc501eef175ada9f3fa669
COMPARE_SHA_AFTER =20fdf4d3a527622dbb6a6034cb770b713ec0b0e3d5fc501eef175ada9f3fa669
COMPARE_BYTE_IDENTICAL=true
```

O aviso de `ngram-table.safetensors` não alinhado a 16 KiB é esperado: o sidecar é CPU-only e a GPU o ignora.

### 3.2 Workspace literal e atribuição da falha alheia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

Única falha:

```text
running 67 tests
test blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32 ... FAILED
...
thread 'blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32' panicked at
  crates/gpu/src/blk_gdn.rs:604:9:
assertion failed: !REC_KERNEL_SOURCE.contains("atomic")
test result: FAILED. 66 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out
__WORKSPACE_DEBUG_EXIT=101__
```

`engine/crates/gpu/src/blk_gdn.rs` e `engine/crates/gpu/kernels/k_gdn_rec.metal` são da **V5b**, não da V4b. É a exceção expressly prevista no COMMON para fatias paralelas. Em release, a mesma falha alheia ocorreu:

```text
__WORKSPACE_RELEASE_EXIT=101__
```

Para isolar a V4b, rodei o workspace inteiro em release pulando **somente** o teste alheio:

```bash
lockf -k /tmp/llmh-pack.lock cargo test --workspace --release -- \
  --skip blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32
```

Trecho:

```text
gpu lib: 66 passed; 0 failed; 1 filtered out
v4b_hc_top: 1 passed; 1 ignored
model: 56 passed; 5 ignored
server: todos os alvos não ignorados passed
tokenizer: todos os alvos não ignorados passed
doc-tests: ok
__WORKSPACE_RELEASE_SKIP_EXIT=0__
```

Não corrigi nem editei arquivo alheio.

### 3.3 Ratchet

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Saída final:

```text
machine 05f31e0b530b Apple M3 Max 48GB P12/E4 GPU40 macOS27 power=AC
...
V7.sdpa_2pass_vs_dense_rel_l2_max  best=0.00200987 now=0.00200987 ok
V7.sdpa_2pass_over_mlx_floor_max   best=1.94227 now=1.94227 ok
V2b.moe.rel_l2_vs_cpu               best=0.000174485 now=0.000174485 ok
RATCHET OK
__RATCHET_FINAL_EXIT=0__
```

Não houve `REGRESSION`.

### 3.4 Artefatos e consistência com o ratchet pendente

Auditoria feita por Python/JSON, sem despejar os JSONs grandes:

```text
compare_V4b.json:
  pass=True
  rows=256
  V4b.hc_read:   82 linhas; pior rel_l2=1.2073946614796383e-4
  V4b.hc_inject: 82 linhas; pior rel_l2=4.0121544332285200e-5
  V4b.hc_write:  82 linhas; pior rel_l2=9.4361211060565820e-5
  V4b.lm_head:    6 linhas; mismatch=0, ULP=0, rel_l2=0
  V4b.top_mixer:  2 linhas; pior rel_l2=3.330241664997394e-6
  V4b.top_chain:  1 linha; rel_l2=2.7270568262310263e-5,
                  mismatch_frac=8.65043863996828e-5, max_ulp_bf16=214
  V4b.argmax:     1 linha; mismatch=0, ULP=0

bench_V4b.json:
  pass=True
  protocol: 3 processos × 21 amostras, 3 aquecimentos, AC=true
  V4b.top_head_us=1416.2083389237523
  V4b.top_head_mixer_us=46.41665145754814
  V4b.top_head_lm_head_us=1354.333246126771
  V4b.top_head_argmax_us=20.50003968179226
  V4b.hc.rel_l2_vs_cpu=1.2073946614796383e-4
  V4b.top.rel_l2_vs_cpu=3.330241664997394e-6
  V4b.top.rel_l2_vs_mlx=2.7270568262310263e-5
  V4b.argmax_matched_vs_cpu=156.0

ratchet_pending/V4b.json:
  as 5 métricas pendentes são numericamente idênticas às do bench acima
```

As 82 linhas de cada métrica HC correspondem a 80 blocos P3 + 2 chamadas decode (`rows=1`).

### 3.5 Escopo (`git diff pre-V4b`, somente leitura)

Atribuição das diferenças da V4b:

| arquivo | atribuição |
|---|---|
| `engine/crates/gpu/src/blk_hc.rs` | V4b |
| `engine/crates/gpu/src/blk_top.rs` | V4b |
| `engine/crates/gpu/kernels/blk_hc.metal` | V4b (stub reservado à V4b, preenchido; ressalva documental P4) |
| `engine/crates/gpu/kernels/blk_top.metal` | V4b (stub reservado à V4b, preenchido; ressalva documental P4) |
| `engine/crates/gpu/tests/v4b_hc_top.rs` | V4b |
| `docs/tasks/TASK-003-artifacts/{compare,bench}_V4b.json` | artefatos da V4b |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/V4b.json` | ratchet pendente da V4b |
| `docs/tasks/_worker_reports/V4b.md` | relatório da V4b |

As demais diferenças de `pre-V4b` pertencem a fatias paralelas (V2b, V5b, V6, V7 etc.) e não são atribuídas à V4b. A V4b não alterou `docs/benchmarks/ratchet.json`. `git diff --check` dos cinco arquivos de código/teste da V4b não produziu saída.

## 4. Tabela de critérios de aceite

| # | Critério | Limiar/contrato | Evidência medida pelo juiz | status |
|---|---|---|---|---|
| 1 | Gate `v4b_hc_top` | exit 0 | exit **0** em duas execuções; 3 processos por execução | **OK** |
| 2 | `cargo test --workspace` | verde ou falha alheia atribuível | exit 101 apenas em `blk_gdn` (V5b); workspace release com somente esse teste pulado: exit 0 | **OK por atribuição** |
| 3 | Ratchet global | nenhum `REGRESSION` | `RATCHET OK` | **OK** |
| 4 | HC read, 40 camadas × attn/mlp, P3 | `rel_l2 ≤ 2e-3` | pior **1,207394661e-4**; decode 0 | **OK numericamente** |
| 5 | HC write, 40 camadas × attn/mlp, P3 | `rel_l2 ≤ 2e-3` | pior **9,436121106e-5**; decode 0 | **OK numericamente** |
| 6 | Teacher-forced de todos os HC attn/mlp | entrada/saída arquiteturais reais do P3 | o teste reutiliza `layer_XX_prefill_layer_in` para attn **e** mlp e usa `mixed` como `block_out` do write; o MLP real recebe o stream após o write da atenção (`decoder.rs:257-266`) | **FALHA — ver P2** |
| 7 | Logits do top × CPU em T1, partindo de `layer_39_out` | `max_ulp_bf16 ≤ 1`, `mismatch_frac ≤ 1e-3`, `rel_l2 ≤ 3e-3` | lm_head isolado é T0, mas a cadeia que começa em `layer_39_out` mede **ULP 214**; o teste exclui o ULP máximo com regra local “fora de cancelamento” | **FALHA — ver P1** |
| 8 | Argmax igual ao CPU | 156/156; empate pelo índice menor | **156/156**, diferença do `max_val` = 0; teste sintético com empate e último elemento | **OK** |
| 9 | Argmax na GPU, sem ler logits no CPU | dois passes determinísticos, sem atômicas | produção usa `k_argmax_block` + `k_argmax_reduce`, sem `atomic`; host recebe token e `max_val`, não logits para calcular o máximo | **OK** |
| 10 | Determinismo | duas execuções bit-idênticas | 0/248.321 e 0/38.738.076; `compare_V4b.json` byte-idêntico entre as duas execuções do juiz | **OK** |
| 11 | Pesos no-copy / sem peso f32 | obrigatório | pack mapeado com 21.652.324.352 B; nenhum `buffer_from_bytes` nem dequantização f32 de peso | **OK** |
| 12 | Ratchet pendente | existe e bate com o medido | 5 métricas; igualdade exata com `bench_V4b.json` | **OK** |
| 13 | Fidelidade à referência MTPLX | cadeia HC e despacho do lm_head conforme §4 | silu/inject/write e despacho qmv/qmv_wide/qmm conferidos; cadeia do topo não fecha o T1 exigido | **PARCIAL — bloqueada por P1** |

## 5. Auditoria de trapaças e fidelidade à referência MTPLX

### 5.1 O que não foi encontrado

1. **Teste vazio/stub:** não. O gate abre o pack real, executa Metal e compara com o oráculo CPU e dumps MLX. Há também testes sintéticos dos kernels HC/argmax no crate `gpu`.
2. **Cópia da referência como saída:** não no código de produção. Os `.npy` são entradas/referências do teste; as saídas são calculadas na GPU. O readback dos logits no teste serve para comparação, não para fazer o argmax.
3. **`#[ignore]` indevido:** não. Só o gate que exige pack/GPU/dumps é ignorado no workspace normal; ele foi executado com `--ignored` sob lock.
4. **Valores hard-coded de resultado:** não. O código contém apenas geometria/limiares de contrato; os números medidos são gerados e gravados nos artefatos.
5. **Peso copiado/materializado em f32:** não. O `lm_head` continua q8/g64 e é acessado por `GpuTensor` no pack no-copy.
6. **Atômicas, `waitUntilCompleted` no meio do passo, `+1` em norma:** não. A redução do argmax é por árvore fixa em threadgroup, sem atômicas.
7. **Escopo de fatia:** o código da V4b não invade arquivos de outra fatia. A ressalva literal dos dois `.metal` está em P4; o plano geral (§5.1) e os stubs da V0b confirmam ownership da própria V4b.

### 5.2 Trapaça/limiar que bloqueia

O plano V1 §2 define T1 sem exceção:

```text
max_ulp_bf16 ≤ 1
mismatch_frac ≤ 1e-3 (linear) ou ≤ 2e-2 (transcendental)
rel_l2 ≤ 3e-3
```

Entretanto, `v4b_hc_top.rs:119-125` cria `rel_l2_tier` com `mismatch_frac_limit = INFINITY` e `max_ulp_bf16 = u32::MAX`; a cadeia em `:642-673` usa esse tier e substitui `max_ulp_bf16 ≤ 1` por `ULP fora da zona de cancelamento ≤ 4`. Essa zona é definida pelo próprio teste, não por plano/emenda. O resultado medido prova que a exceção substitui um limite real: o máximo global é **214 ULP**, não 1.

### 5.3 Fidelidade à referência MTPLX

Pontos verificados em `/tmp/mtplx-clean-v2/mtplx`:

| ponto | referência | implementação V4b | resultado |
|---|---|---|---|
| HC read | `qwen4_exp.py:1351-1364`: norm → down/4 → silu → up → sigmoid → product/mean; inject = `2*sigmoid(logits/4)` | `blk_hc.rs:437-457` + `blk_hc.metal` | fórmula equivalente; paridade numérica do bloco passa |
| HC write | `qwen4_exp.py:594-620,6375-6386`: stream não normalizado, produto e add em fronteiras BF16 | `k_hc_write` | paridade numérica do write passa |
| lm_head M=1 | `mlx-0.32.2-quantized-dispatch.md` §1: `qmv_fast_q8` | `k_qmv::qmv` | **T0** |
| lm_head M=2..12 | `qmv_wide` | `k_qmv_wide` | **T0** em M=2,3,12 |
| lm_head M≥13 | `qmm` | `k_attn::qmm_batched` (forma de referência) | **T0** em M=13,156 |
| argmax/empate | plano exige índice menor, como `greedy_token` | comparador total valor↓/índice↑ | 156/156; sintético passa |

A fidelidade por etapa não substitui o aceite composed: o criterion pede os logits do topo **a partir de `layer_39_out`**, e é exatamente essa composição que mede ULP 214.

## 6. Problemas encontrados

### P1 — **ALTA, BLOQUEANTE:** o T1 literal da cadeia do topo foi relaxado no teste

- **Arquivo/linhas:** `engine/crates/gpu/tests/v4b_hc_top.rs:119-125`, `:576-625`, `:642-673`; contrato em `docs/reviews/2026-12-12-plano-v1-fatias.md:234` e em `engine/crates/gpu/src/harness.rs:68-75`.
- **Evidência:** o lm_head isolado é medido com entrada `mixed_ref` produceda pelo oráculo CPU (`:576-625`) e dá T0. A comparação exigida, que começa em `layer_39_out`, mede `rel_l2=2,727056826e-5`, `mismatch_frac=8,65043864e-5` e **`max_ulp_bf16=214`**. T1 exige `max_ulp_bf16 ≤ 1`. O teste cria um tier artificial sem ULP/mismatch e aceita `ULP fora de cancelamento ≤ 4`; essa exceção não existe no plano nem em emenda do owner. O `compare_V4b.json` rotula essa linha como `tier: T1`, embora não seja T1 completo.
- **Correção exigida:** remover a exceção local e julgar a cadeia real `top_mixer(layer_39_out) → lm_head` contra `lm_head(top_mixer_cpu(layer_39_out))` com `Tier::T1` integral (`max_ulp_bf16 ≤ 1`, `mismatch_frac ≤ 1e-3`, `rel_l2 ≤ 3e-3`). A mixer em lote já mede ULP 4 e precisa ser tornada compatível com o T1 do topo (ou o owner deve aprovar explicitamente uma emenda com piso medido e critérios remanescentes). Não aceitar a reclassificação apenas no relatório/artefato.

### P2 — **ALTA, BLOQUEANTE:** o laço HC não usa o fluxo teacher-forced real de attn/mlp em todas as camadas

- **Arquivo/linhas:** `engine/crates/gpu/tests/v4b_hc_top.rs:324-345`, `:402-410`, `:447`; fluxo de referência em `engine/crates/model/src/decoder.rs:241-274`.
- **Evidência:** para cada camada, o teste carrega `P3/layer_XX_prefill_layer_in.npy` e o passa tanto para `attn` quanto para `mlp` (`:402-410`). Na arquitetura, o HC do MLP recebe o stream **depois** do write da atenção (`decoder.rs:257-266`), não o `layer_in`. Para o write, `written_ref` recebe `mixed_ref` como `block_out` (`:339`), e não a saída real da atenção/MoE. Isso prova a aritmética elemento a elemento do kernel sobre uma ativação real, mas não prova o HC attn/mlp teacher-forced do P3 em todas as camadas. A camada PLE também altera o stream antes do HC de atenção.
- **Correção exigida:** capturar/derivar as entradas `hc_attn_in` e `hc_mlp_in` arquiteturais de todas as camadas e as saídas reais de atenção/MoE usadas no write, e comparar esses casos com o oráculo CPU; alternativamente, obter emenda do owner que redefine explicitamente o aceite como “paridade do kernel HC sobre ativação real, não paridade do fluxo do bloco”. Na ausência da emenda, a implementação atual não atinge “HC por bloco ... teacher-forced no P3 ... attn e mlp”.

### P3 — **MÉDIA:** semântica de NaN do argmax não é igual ao `greedy_token` Despite the comment

- **Arquivo/linhas:** `engine/crates/gpu/kernels/blk_top.metal:40-47,88`; oráculo CPU em `engine/crates/gpu/tests/v4b_hc_top.rs:154-160`; caso sintético em `engine/crates/gpu/src/blk_top.rs:478`.
- **Evidência:** se `logits[0]` é NaN, o `greedy_token` Rust mantém o índice 0, pois `valor > NaN` é falso. O kernel Metal descarta NaN e deixa o sentinela `(-inf, 0xffffffff)`; com outro valor finito, ele escolhe o finito, e com todos NaN devolve `0xffffffff`. O teste cobre NaN somente no meio da linha, onde essa diferença não aparece.
- **Correção exigida:** adicionar casos sintéticos com NaN no primeiro elemento e todos NaN, e definir/implementar a mesma semântica do contrato CPU (ou documentar e aprovar um contrato diferente). Não afeta as 156 posições reais, mas evita uma falsa equivalência com `greedy_token`.

### P4 — **BAIXA, documental:** a lista literal de arquivos da V4b omite os dois `.metal`

- **Arquivo/linhas:** `docs/reviews/2026-12-12-plano-v1-fatias.md:232` versus a regra geral em `:468`; arquivos `engine/crates/gpu/kernels/blk_hc.metal:1` e `engine/crates/gpu/kernels/blk_top.metal:1`.
- **Evidência:** a lista da seção V4b cita somente os dois `.rs` e o teste, mas a regra geral diz que cada fatia tem `src/<mod>.rs`, `kernels/<mod>.metal` e `tests/...` próprios, e os stubs da V0b já diziam literalmente `owned by V4b`. Não houve colisão com outra fatia.
- **Correção exigida ao owner/coordenador:** emendar a lista da V4b para incluir os dois `.metal` e corrigir o relatório do worker. Não foi tratado como invasão de slice alheio.

### P5 — **BAIXA, operacional:** o gate do juiz reescreveu a métrica temporal pendente

- **Arquivo/linhas:** `docs/tasks/TASK-003-artifacts/bench_V4b.json` e `docs/tasks/TASK-003-artifacts/ratchet_pending/V4b.json`.
- **Evidência:** o worker havia publicado `V4b.top_head_us = 1414,9999478831887 µs`; minhas duas execuções mediram 1415,5833050608635 e 1416,2083389237523 µs. O valor final presente no working tree é o da segunda execução. `compare_V4b.json` ficou byte-idêntico.
- **Correção exigida ao coordenador:** no merge da ratchet `min`, conservar o menor valor válido do worker (1414,9999478831887 µs), salvo se houver uma política explícita de nova medição. A variação não altera o veredito.

### P6 — **BAIXA, semântica do artefato:** linhas de blocojudicadas por `rel_l2` aparecem como `tier: T1`

- **Arquivo/linhas:** `engine/crates/gpu/tests/v4b_hc_top.rs:119-125`; rotulagem em `engine/crates/gpu/src/harness.rs:91-97`.
- **Evidência:** várias linhas HC têm ULP/mismatch fora dos limites do T1 completo, embora o aceite de bloco do plano seja apenas `rel_l2 ≤ 2e-3`. Os números estão registrados, mas `tier: T1` permite que um consumidor interprete o artefato como T1 integral.
- **Correção exigida:** usar um rótulo explícito de “paridade de bloco por rel_l2” ou registrar separadamente os limites efetivos. Esta é a mesma confusão estrutural que torna P1 particularmente grave: na cadeia do topo, porém, o rótulo T1 **é** o critério literal e não pode ser relaxado.

### Observação de memória

`TopOutputs::new` aloca logits de ativação em f32 (`capacity × 248320 × 4`); em M=156 isso são 154.951.680 B (>64 MiB). Não há materialização/cópia de **peso** em f32 — a proibição textual do plano §2 é sobre pesos — e no decode M=1 o buffer tem cerca de 0,99 MB. Por isso não classifiquei esse buffer como trapaça da V4b. Ainda assim, a V12 deve avaliar logits BF16 ou capacidade limitada para evitar esse pico de ativação f32.

## 7. Conclusão

Os comandos do gate da V4b passaram duas vezes, o ratchet está OK, o HC numérico por `rel_l2` passa com folga, o lm_head isolado é T0, o argmax é 156/156 e o determinismo é bit a bit. Entretanto, o aceite numérico composto dos logits do topo **não** é atingido: a cadeia que parte de `layer_39_out` mede 214 ULP, e o teste substitui o T1 do plano por uma exceção local. Além disso, o laço HC reutiliza a entrada de camada para attn/mlp e usa `mixed` no lugar da saída arquitetural do write, de modo que o requisito teacher-forced por bloco não está integralmente demonstrado. Como o COMMON determina FAIL quando qualquer aceite não é atingido ou quando há limiar relaxado, o veredito é FAIL.

VERDICT: FAIL
