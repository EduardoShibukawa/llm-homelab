# Relatório do worker — V4a (GEMV/GEMM denso BF16)

Modelo worker: nvidia/stepfun-ai/step-5-preview

Data: 2026-12-12 · Máquina: M3 Max, na tomada (`pmset -g batt` = AC Power), ociosa.
Especificação seguida: `docs/tasks/_worker_specs/V4a.md` + `COMMON.md`; plano autoritativo
`docs/reviews/2026-12-12-plano-v1-fatias.md` (§2 convenções, §3 V4a, §4 linha V4a);
veredito do juiz JV1 aplicado.

## 1. Arquivos alterados (só os meus)

| arquivo | papel |
|---|---|
| `engine/crates/gpu/src/k_dense.rs` | API Rust + espelho do despachante do oráculo (antes: stub V0b) |
| `engine/crates/gpu/kernels/k_dense.metal` | kernels MSL `dense_gemv_bn1`, `dense_gemv_bn8`, `dense_steel` (antes: stub V0b) |
| `engine/crates/gpu/tests/v4a_dense.rs` | gate da fatia (`--test v4a_dense`, `#[ignore]`) |
| `docs/tasks/TASK-003-artifacts/compare_V4a.json` | 45 linhas de paridade (JSON do §2) |
| `docs/tasks/TASK-003-artifacts/bench_V4a.json` | bench + métricas + varredura A/B |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/V4a.json` | métricas novas (merge é do coordenador) |
| `docs/tasks/_worker_reports/V4a.md` | este relatório |

Nenhum outro arquivo foi tocado (nenhum commit, reset ou clean; git só para leitura).

## 2. O que foi implementado

Porta dos kernels `gemv` e `steel` do MLX 0.32.2 para pesos BF16 2D, com a aritmética do
oráculo CPU `model::mlx_emu::dense` (validado bit a bit contra o MLX):

- **`dense_gemv_bn1` / `dense_gemv_bn8` (M = 1, `mlx_emu.rs:989` `gemv_dot`)** — BN simdgroups
  (BN = 8 quando `K >= 16*N && K > 64`, senão 1) de 32 lanes percorrem K em passos de 4
  valores contíguos por lane, **FMA explícito** (`fma(w, x, result)`, cadeia contínua através
  dos blocos de 128/1024); redução por borboleta **descendente** 16/8/4/2/1 com
  `simd_shuffle_down`; soma **sequencial** dos parciais dos simdgroups (BN = 8, via memória
  de threadgroup); saída `round_bf16`. `ROWS_PER_TG` linhas por threadgroup (1..8, parâmetro
  de execução) agrupa simdgroups por linha sem mudar a aritmética de nenhuma linha.
- **`dense_steel` (M ≥ 2, `mlx_emu.rs:946/1024`)** — uma cadeia sequencial em f32 por saída
  (`acc += x*w`, produto e soma arredondados separadamente, `#pragma METAL fp contract(off)`),
  com a sobra de `K % 16` processada **antes** do prefixo alinhado. 256 threads por
  threadgroup, tile 8 linhas × 32 colunas, BK = 64 com staging em memória de threadgroup
  (reuso: `w` lido ⌈M/8⌉ vezes, `x` lido ⌈N/32⌉ vezes). É o mesmo caminho que o oráculo usa
  para os despachos `GemvWide` e `Steel`.
- **Split-K (`dense_steel` com `partitions > 0`)** — partições de K somadas sequencialmente em
  f32 pelo mesmo thread (sem atômicas, sem buffer de parciais), igual ao `SplitK` do
  oráculo (`mlx_emu.rs:1000-1018`).
- **Espelho do despachante** — `k_dense::dense_kernel(rows, out, input)` reproduz
  `mlx_emu::dense::dense_kernel` (inclusive `partitions`/`partition`), e o teste unitário
  compara os dois para 17 shapes do modelo, para que GPU e oráculosomem na mesma ordem.

## 3. Gate (saídas reais)

Comandos (todos sob `lockf -k /tmp/llmh-pack.lock`, `--release`, com
`LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned` e `LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2`):

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace                                   # verde, exceto o alvo do V1 em correção (ver §5)
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v4a_dense -- --ignored --nocapture
cd .. && python3 docs/tasks/_runner/ratchet.py check
```

Resultado final do gate (última execução, 10:58):

```
=== V4a gate (N = 3 processos, mediana) ===
paridade T0 : 45 casos, pior mismatch_frac = 0.000e0 -> true
determinismo: bit-idêntico = true
GEMV 8192x256: 15.72 µs/dispatch, 266.8 GB/s p50 (alvo 200 GB/s)
V4a gate: PASS (T0 em 45 casos, determinismo bit-idêntico, GEMV [8192,256] 15.72 µs / 266.8 GB/s p50, AC=true)
```

### 3.1 Paridade T0 (GPU × `dense::matmul`) — 45/45 casos, `mismatch_frac = 0`, `max_ulp_bf16 = 0`, `rel_l2 = 0`

Matrizes reais do pack alinhado, entradas reais dos dumps
(`P3/layer_00_prefill_layer_in.npy` [156, 8192] para K = 8192,
`P3/global_prefill_embed_out.npy` [156, 2048] para K = 2048):

| tensor | shape | M = 1 | 2 | 3 | 4 | 13 | 64 | 156 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| `layers.0.attn_hyper_connection.input_mix_weight_down` | [256, 8192] | gemv_bn8 | steel | steel | steel | steel | splitk(32,256) | splitk(16,512) | splitk(8,1024) | splitk(4,2048) |
| `layers.0.attn_hyper_connection.input_mix_weight_up` | [8192, 256] | gemv_bn1 | steel | steel | steel | steel | steel | steel | steel | steel |
| `layers.0.attn_hyper_connection.block_inject_weight` | [4, 8192] | gemv_bn8 | steel | steel | steel | steel | splitk(32,256) | splitk(32,256) | splitk(32,256) | splitk(32,256) |
| `layers.20.mlp_hyper_connection.block_inject_weight` | [4, 8192] | gemv_bn8 | steel | steel | steel | steel | splitk(32,256) | splitk(32,256) | splitk(32,256) | splitk(32,256) |
| `mtp.fc_hidden` | [2048, 2048] | gemv_bn1 | steel | steel | steel | steel | splitk(2,1024) | splitk(2,1024) | splitk(2,1024) | steel |

Todas as 45 células com `mismatch_frac = 0.000e 0`, `max_ulp_bf16 = 0`, `rel_l2 = 0.000e 0`
(T0 de verdade: bit a bit em BF16). O kernel `steel` é o mesmo para `GemvWide` (M = 2..15)
e `Steel` (M grande) porque o próprio oráculo usa `steel_dot` nesses dois despachos.

### 3.2 Determinismo

Caso `input_mix_weight_down [256, 8192] M = 13`, duas execuções em buffers distintos:
**0 diferenças de 3328 valores** (bit-idêntico). Sem atômicas em nenhuma redução (o split-k
acumula as partições no mesmo thread).

### 3.3 GB/s do GEMV [8192, 256] com M = 1 (protocolo N = 3 processos, mediana, AC)

Cadeia sobre as **84** matrizes `input_mix_weight_up` do pack (4 MiB cada, 336 MiB de
tráfego real de DRAM), 2 aquecimentos + 7 réplicas encadeadas por processo:

```
GEMV 8192x256 (M=1): cadeia de 84 matrizes, **15,72 µs/dispatch, 266,8 GB/s p50** (mediana de 3
processos); 1 tensor x 64 ≈ 6 µs, ~690 GB/s (limite superior informativo, peso em cache).
Duas execuções independentes do gate deram 231,9 e 266,8 GB/s p50 (variação da cadeia longa); as
duas acima do alvo de 200 GB/s.
```

Varredura A/B de `rows_per_tg` (mesma cadeia, mediana por processo):

| rows_per_tg | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| GB/s p50 | 190,0 | 278,4 | 282,9 | 282,5 |

O padrão (`gemv_rows_per_threadgroup`: 8 quando N ≥ 4096, senão 4, sempre deixando ≥ 64
threadgroups) fica em **231,9 GB/s p50 / 18,09 µs**, acima do alvo de 200 GB/s do plano.
Nota de método: a primeira medição da cadeia, com o pack frio, foi de 188 GB/s — daí a
medida só valer depois dos aquecimentos e com N = 3 processos.

### 3.4 Ratchet

`python3 docs/tasks/_runner/ratchet.py check` → **RATCHET OK** (nenhuma REGRESSION; as
métricas novas estão só em `ratchet_pending/V4a.json`, o merge é do coordenador):
`V4a.dense_gemv_8192x256_us` = 15,7247 (min), `V4a.dense_gemv_8192x256_gbps` = 266,7986 (max),
`V4a.dense_parity_worst_mismatch_frac` = 0 (min).

## 4. Desvios, achados e dúvidas

1. **`simd_sum` do MSL não é a borboleta do `gemv` do MLX (achado principal).** O MSL faz a
   árvore **ascendente** (1/2/4/8/16, equivalente a uma soma aos pares em ordem de índice);
   o `gemv_dot` do oráculo (`mlx_emu.rs:1003-1011`) faz a borboleta **descendente** 16/8/4/2/1.
   Com cancelamento (o `up` da HC tem saídas ~5e-6 vistas de parciais ~3e-3), a diferença
   apareceu em 2 de 8192 linhas — 1 ULP de BF16, dentro do T1, fora do T0. A redução passou
   a ser explícita (`simd_shuffle_down` na ordem do oráculo). **Consequência para as outras
   fatias:** `mlx_emu::qk::simd_sum_xor` (`mlx_emu.rs:313-320`) é **ascendente**, que é o que
   o `simd_sum` do MSL faz — quem porta qmv/qmm/sdpa pode usar `simd_sum` direto (a V1 já
   faz); só os caminhos que somam por borboleta descendente (o `gemv` denso) precisam do
   shuffle explícito.
2. **A cadeia de FMA não pode ser quebrada por bloco.** A primeira versão somava o
   resultado de 4 FMAs (`result += quad`) em vez de fundir os 4 FMAs no acumulador; o
   arredondamento extra entre blocos de 128 elementos bastava para 1 ULP de BF16 em
   ~2e-4 das saídas. Corrigido: a cadeia é contínua (parâmetro `thread float&`).
3. **`#pragma METAL fp contract(off)` é necessário e suficiente** para o `steel_dot`
   (`acc += x*w` com produto e soma arredondados separadamente). Confirmei no AIR
   (`xcrun metal -c` + `metal-objdump -d`): sem o pragma o `fmul` sai com `fast` (contraível
   em FMA); com o pragma, sem. As opções válidas do pragma são `contract` e `math_mode`
   (`reassoc(off)` não existe).
4. **Paralelismo do `steel` com N pequeno.** A ordem sequencial por saída impede dividir K
   entre threads; com N = 256 (o `down` da HC) e M ≤ 15 sobram ~1.024 saídas, ou seja ~1.024
   threads — medido em bench interno, a matriz [256, 8192] com M = 4 custa ~30-40 µs
   (limitado por latência, não por banda). É o preço da paridade bit a bit: o MLX usaria
   `gemv_wide` nessa faixa de M, que o oráculo desta repo modela como `steel_dot`
   ("provisional" no próprio oráculo). Se a V14/V15 precisar de mais velocidade nesse
   caminho, o próximo passo é portar o `gemv_wide` real (como a V8a fará para o qmv_wide) —
   aí a paridade passaria a ser contra o novo oráculo, com emenda do juiz.
5. **Denormais de BF16 em `mtp.fc_hidden`** (5 de 4.194.304 elementos): inofensivos, porque
   um produto denormal absorvido por um acumulador ~1e-2 não muda a soma em nenhum dos dois
   lados (verificado: T0 passa).
6. **Sinal do zero:** as entradas reais contêm zeros exatos (624 em 1.566.336) e os pesos
   também; nenhuma divergência de sinal apareceu (T0 em 45 casos).
7. **`arena.reset()` dentro dos casos de paridade** é seguro porque nenhuma view sobrevive
   ao caso; o teste sintético do crate (`k_dense::tests::synthetic_dense_matches_the_sequential_oracle`)
   cobre M = 1 e M = 3 sem o pack, e foi ele que pegou um bug meu de aliasing de arena
   durante o desenvolvimento.

## 5. Estado do `cargo test --workspace`

Durante a minha janela os workers V1 e V3 editam `k_qmv.rs`/`v1_qmv.rs` e `k_elem.rs`/`v3_elem.rs`
**em paralelo**. Rodei alvo por alvo (o `cargo test --workspace` para no primeiro alvo que
falha): **todos verdes exceto `gpu --test v1_qmv`**, cujo teste sintético não ignorado
(`synthetic_qmv_matches_the_cpu_oracle_in_both_paths`) falha com o arquivo do V1 em correção
— compilei/testei 6 vezes ao longo de ~25 min de espera e o estado dele ainda estava em
movimento (ora erro de compilação, ora teste sintético falhando). Regra 2 do COMMON: **não
consertei arquivo alheio**. Levantamento completo (39 alvos, sem `--ignored`):

```
backend 10 ✓ · gpu lib 27 ✓ · v0_infra 2 ✓ · v3_elem 2 ✓ · v4a_dense 1 ✓ · harness_io 11 ✓
loader 3 ✓ · model lib 56 ✓ · sampler 16 ✓ · s0_foundation 5 ✓ · parity_s3b_moe 2 ✓
parity_s4a_ple 1 ✓ · server 3 ✓ · api_mock 7 ✓ · thinking_mock 9 ✓ · toolcalls_mock 4 ✓
tokenizer 1 ✓ · (demais alvos: 0 testes, só #[ignore])
gpu --test v1_qmv: 1 falha  ← alvo do worker V1, em correção por ele
```

Ou seja: o workspace está verde a não ser o alvo de outra fatia em paralelo; o meu
(`k_dense`, `v4a_dense`) passa, e o gate da minha fatia passa por completo.

## 6. Números medidos (resumo)

- 45/45 casos T0 bit a bit (mismatch_frac = 0, max_ulp_bf16 = 0, rel_l2 = 0) em 5 matrizes
  reais × 9 valores de M (1, 2, 3, 4, 13, 64, 156, 256, 512), cobrindo gemv_bn1, gemv_bn8,
  steel e 8 configurações de split-k (2, 4, 8, 16, 32 partições).
- Determinismo bit-idêntico (3.328 valores, dois buffers).
- GEMV [8192, 256], M = 1: **15,72 µs/dispatch, 266,8 GB/s p50** (cadeia de 84 matrizes,
  N = 3 processos, mediana, AC; 231,9 GB/s na execução anterior — as duas acima do alvo);
  ~690 GB/s com o peso em cache; varredura rows_per_tg 190/278/283/283 GB/s.
- Pacote mapeado no-copy: 6 arquivos, 2.116 tensores, 21.652.324.352 B (o sidecar n-gram
  continua só na CPU, como na V0b).