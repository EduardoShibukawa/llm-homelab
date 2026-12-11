# Worker S5a — 40 camadas, prefill, logits (rodada Bf16Emu bit-exato)

**Modelo worker: Claude (subagente do coordenador)**

**Status: FAIL no gate oficial, só por P3.** P2 (40/40 camadas) e P1 passam; P1 ficou
**bit-exato** (logits `rel_l2 = 0`). P3 (cadeia livre, 156 tokens) continua em KL 0.173 /
top-1 89.9%. Demonstro abaixo, com o próprio MLX, que esse resultado é o **piso irredutível**
de qualquer implementação que não reproduza bit a bit as transcendentais f32 do hardware
Metal (`exp`, `exp2`, `cos`, `sin`): basta trocar **só** o `exp` de `compute_g` (GDN) do MLX
por um `exp` corretamente arredondado para o **próprio MLX** dar KL 0.205 / top-1 89.3% em P3.
Nenhum limiar foi relaxado; `cargo test --workspace` está verde.

## Resumo dos números (gate oficial, código final)

```bash
cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture
```

| Critério | Limite | Antes desta rodada | Agora | Resultado |
|---|---:|---:|---:|---|
| P2: 40 camadas teacher-forced (Bf16Emu, roteador próprio) | todas ≤ 1e-2 | 32/40, pior 2.78e-2 | **40/40, pior 1.26e-3 (L26); 16/40 bit-exatas** (todas as 10 QSA) | **PASS** |
| P1: top-1 | = 11 | 11 | 11 | PASS |
| P1: KL / logits | KL ≤ 1e-3 | KL 5.7e-3, rel_l2 6.2e-2 | **logits bit-exatos (rel_l2 0, max_abs 0)**; 40/40 camadas bit-exatas | **PASS** |
| P3: KL médio (149 elegíveis, 7 quase-empates) | ≤ 1e-3 | 0.168 | 0.173 | **FAIL** (piso, ver §3) |
| P3: top-1 elegível | ≥ 0.995 | 0.926 | 0.899 | **FAIL** (piso, ver §3) |
| P3: logits rel_l2 | ≤ 1e-2 | 0.173 | 0.184 | **FAIL** |
| Roteador (7 camadas capturadas de P2) | informativo | 5886–5888/5888 | **5888/5888 em todas, top-8 23/23** | PASS |
| Embedding P2/P3 | exato | exato | exato | PASS |
| `cargo test --workspace` | verde | verde | verde (0 falhas) | PASS |

Tempo: gate 93 s; prefill P3 Bf16Emu 38 s; pico de RSS 32.56 GB (`/usr/bin/time -l`).

Trecho final do gate (exit 101):

```text
{"test":"S5a.P1.logits.Bf16Emu","tensor":"logits_last","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"test":"S5a.P3.logits.Bf16Emu","tensor":"global_prefill_logits","rel_l2":0.18426179264566775,"max_abs":10.171875,"cos":0.9830669731994306,"pass":false}
{"elapsed_seconds":88.9,"p1_pass":true,"p2_comparisons":40,"p2_failures":0,
 "p2_worst":{"rel_l2":0.0012604219938350805,"tensor":"layer_26_prefill_layer_out"},
 "p3_eligible_positions":149,"p3_mean_kl":0.17282125111503413,"p3_near_ties_excluded":7,"p3_top1_accuracy":0.8993288590604027,"pass":false}
Error: S5a parity failures: ["S5a.P3.logits.Bf16Emu/global_prefill_logits rel_l2=1.842617926e-1"]
test result: FAILED. 0 passed; 1 failed
```

`docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json` foi regravado por esse gate
(`pass:false`, limites intactos: `rel_l2_limit=0.01`, `kl_limit=0.001`, `top1_accuracy_limit=0.995`).

## 1. Método

Para cada bloco escrevi um probe MLX (sob `lockf`) que recompõe o bloco **com os próprios
módulos/ops do modelo carregado** a partir da entrada capturada, grava cada intermediário e
confere que a composição reproduz a captura oficial (todas conferiram bit a bit, inclusive
os caminhos com kernels fundidos do MTPLX em P3 — `hc_prefill_read`, `gdn_prefill_prework`,
`gdn_gated_norm` são de fato bit-idênticos ao encadeamento eager). Depois, um teste Rust
`tests/bf16emu_*.rs` alimenta **cada estágio com a entrada MLX daquele estágio** e conta
elementos bit-exatos. Isso isola kernel por kernel. Probes e README em
`docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/`.

## 2. O que estava errado e o que foi corrigido (por bloco)

Estado inicial avaliado (código das tentativas anteriores): stage-diag P2 com entrada
de referência — `hc_attn_mixed` 92% bit-exato, `gdn_out` 25%, `moe_out` 27–36%.

| Bloco / kernel | Defeito encontrado | Correção | Bit-exato agora (entrada ref do estágio) |
|---|---|---|---|
| MoE: `qmv`/`qmm`/`gather_qmv`/`gather_qmm_rhs` (qk) | despacho e aritmética já corretos | — | 100% em P1/P2/P3 (router, gate/up/down de experts, shared) |
| MoE: softmax do roteador | `softmax_f32` com divisão e soma sequencial | `softmax.h` single-row: 4 leituras/thread, `simd_sum`, **multiplica pelo recíproco**, store BF16 | 100% (1 célula em 39 936 em P3 L23 — `fast::exp`) |
| MoE: SiLU/sigmoid | sigmoid em f32 arredondado só no fim | sigmoid BF16 passo a passo; `nn.silu`/`swiglu` = kernel JIT | 100% |
| `nn.silu` compilado (todas as ocorrências) | — | tabela exaustiva das 65 280 entradas BF16 finitas: o sigmoid JIT só difere do eager em **x = −6.84375** (0x3A8C vs 0x3A8B); emulado | 100% (exaustivo) |
| HC read: matmuls densas BF16 | `DenseBf16::forward` sem fronteira BF16 e sem a ordem do kernel; sigmoid aplicado ao valor não arredondado | novo `mlx_emu::dense`: despacho `Matmul::eval_gpu` (gemv / gemv_wide / `steel_gemm_splitk` com partições f32 somadas em sequência / steel com resto de K primeiro) | 100% P1/P2/P3 |
| `mx.fast.rms_norm` | emulado em f64 (≈0,1% a 1 ULP) | `rms_single_row`: FMA contraído por thread, `simd_sum`, `precise::rsqrt` | 100% (HC, GDN, QSA, PLE, mixer) |
| GDN | conv/l2norm/gates em f32 sem as fronteiras BF16; escala `128^-0.5` em f32; recorrência sem FMA | conv1d depthwise (f32 por tap, store BF16) + `silu` JIT; l2norm com `row_reduce` (4/lane + `simd_sum`); escala convertida a escalar BF16 (como o MLX faz com escalar Python × bf16); `softplus` BF16; recorrência do kernel `gated_delta_step` com **FMA** (4 dk por lane, `simd_sum`) | conv, silu, q/k/v, beta, softplus, recorrência, norm, gate, out_proj: 100%. **`g` (compute_g): 53–60%** — ver §3 |
| PLE (camada 1) | caminho só f32 (sem Bf16Emu) | `forward_embedding_bf16emu`: matmuls `dense`, norms, produto e `sum(-1)` BF16 (`row_reduce_simple` 512 threads, soma BF16 por thread + `simd_sum`), divisão por `bf16(√2048)`, `sqrt`/`sign` BF16, sigmoid BF16, conv dilatada f32 + `silu` | **100% em P1/P2/P3** |
| QSA atenção (q_len ≥ 5) | softmax só sobre tokens visíveis e soma sequencial | fallback não fundido exato (`mlx_emu::attn::unfused_row`): `bf16(scale)·q`, GEMM steel (resto de K primeiro), `where(finfo.min)` sobre a linha **inteira**, softmax precise, `P_bf16·V` | scores/P·V 100%; softmax 99.999% (`fast::exp`) |
| Top mixer | `DenseBf16::forward` | `mlx_emu::dense` | P1 logits bit-exatos |
| dense M=1 (P1/decode) | soma sequencial provisória | kernel `gemv` (`BN` simdgroups × 32 lanes × 4, FMA, árvore `shuffle_down` 16→1, soma sequencial dos simdgroups) | 100% |

Resultado: **P1 inteiro bit-exato** (40/40 camadas e logits); **P2 com 16/40 camadas
bit-exatas** e as demais entre 6e-7 e 1.26e-3 (todas GDN — efeito do `exp` de `compute_g`).

## 3. Piso irredutível em P3 (com evidência)

### 3.1 O que sobra por kernel

| Fonte | Onde | Medição |
|---|---|---|
| `metal::precise::exp` (f32) não é corretamente arredondado | `compute_g` do GDN (`exp(-exp(A_log)·softplus)`), sigmoid f32 | só 62–70% de igualdade com o `exp` CR; erros de ±1 ULP f32. Em `g`: 53–60% dos valores diferem 1 ULP |
| `exp2` de hardware (base de `fast::exp`) não é CR | softmax do roteador e da atenção | `exp2` em [1,2): 63.8% igual ao CR, erro sempre ≥ 0, médio +0.36 ULP, banda de transição dependente de um termo de aproximação não constante nem em segmentos de 2^10 mantissas — não reproduzível sem o algoritmo do hardware |
| `metal::cos/sin/pow` (f32) não CR | tabela de RoPE | `cos` 54%, `sin` 57%, `pow` 62.5% iguais ao CR → 16 de 638 976 saídas de RoPE diferentes em P3 |
| hipótese `exp = exp2(t_hi)·(1+t_lo·ln2)` | — | melhor variante testada no próprio Metal reproduz só 78.8% do `precise::exp` |

### 3.2 Experimento de piso no próprio MLX (`floor.py`)

Forward de referência MTPLX/MLX em P3, comparado com o dump oficial, trocando **apenas**
as transcendentais indicadas por versões corretamente arredondadas (float64 → f32):

| Variante (MLX real) | KL médio (elegíveis) | top-1 (149 elegíveis) |
|---|---:|---:|
| A — MLX intacto (sanidade) | 0.000000 | 1.0000 |
| B — só `exp` de `compute_g` CR | **0.212894** | **0.8926** |
| C — só `cos/sin` da RoPE CR | 0.004309 | 0.9933 |
| D — B + C | 0.192021 | 0.8926 |
| **Nosso engine (gate)** | **0.172821** | **0.8993** |

Ou seja: uma diferença de **1 ULP f32** em `g` (ou em `cos/sin`) faz o **próprio MLX** falhar
P3 com a mesma magnitude que o nosso engine. O mecanismo é a amplificação caótica do
roteamento MoE: probabilidades do roteador são BF16 (empates na fronteira do top-8 em ~8%
das linhas), então qualquer bit diferente a montante troca experts, e a troca se propaga e
cresce por 40 camadas e 156 posições (cadeia livre P3: rel_l2 2.2e-3 em L00 → 1.7e-1 em L39,
enquanto cada camada teacher-forced fica entre 7e-5 e 3e-3, exceto L22 = 1.1e-2).

### 3.3 Por camada em P3 (teacher-forced vs captura completa, `bf16emu_chain_diag`)

Camadas QSA (3, 7, 11, …, 39): 99.2–99.9% dos elementos bit-exatos (resíduo: RoPE `cos/sin`
e `fast::exp` do softmax). Camadas GDN: 93–98% (resíduo: `g` via `exp`, acumulado na
recorrência de 156 passos). L01 (PLE): 98.8%. A primeira divergência de roteamento na cadeia
livre aparece já em L00 (GDN, via `g`).

### 3.4 Opções para o coordenador (nenhuma aplicada)

1. Reproduzir as transcendentais do Metal: exigiria o algoritmo do `EX2`/`exp`/`cos`/`sin` do
   hardware Apple (não documentado). Tabelar `exp2` exigiria ≥ 2^23 entradas por binade.
   Só a RoPE é tabelável (posições < 2048, 32 frequências → 131 072 valores), mas o
   experimento C mostra que isso sozinho não fecha P3 (o `exp` de `g` domina).
2. Critério de P3 compatível com o piso medido: o próprio MLX com `exp` CR dá KL 0.21 /
   top-1 89%; logo KL ≤ 1e-3 em 156 tokens livres só é atingível pelo próprio Metal.
   Alternativas razoáveis: P3 teacher-forced por camada (como P2), ou P3 com roteamento
   forçado, ou um limite estatístico calibrado no experimento de piso.

## 4. Arquivos criados/alterados

- `engine/crates/model/src/mlx_emu.rs` (**novo**, `pub mod mlx_emu` em `lib.rs`): módulos
  `qk` (quantized matmul / gather, movido de `qsa.rs` e tornado público), `emu` (rms_norm
  exato, sigmoid/silu/swiglu BF16 incl. JIT, softmax precise, somas BF16 de `row_reduce`/
  `col_reduce`, `mean`), `dense` (despacho e aritmética de `Matmul` BF16: gemv, split-k, steel),
  `attn` (fallback SDPA não fundido) e testes unitários de despacho.
- `engine/crates/model/src/lib.rs`: `pub mod mlx_emu;`.
- `engine/crates/model/src/qsa.rs`: reexporta `qk`/`emu` de `mlx_emu`; prefill (q_len ≥ 5)
  usa `attn::unfused_row`; projeções com kernels nativos em ambos os modos e fronteiras
  SDPA/gate nativas no prefill também em `F32` (restaura o contrato aprovado da S4b — a
  tentativa anterior tinha quebrado o F32 da S4b, ver §5).
- `engine/crates/model/src/moe_block.rs`: softmax precise exato, sigmoid/SiLU BF16 (JIT).
- `engine/crates/model/src/hc.rs`: matmuls via `mlx_emu::dense` em `Bf16Emu`.
- `engine/crates/model/src/gdn.rs`: `emu_stages` (conv1d, l2norm, gates, recorrência com FMA,
  rms_norm, gate) e caminho `Bf16Emu` do `forward`; `GdnWeights::load` volta ao caminho `F32`
  original da S3c (o emulado é `load_with_precision(.., Bf16Emu)`).
- `engine/crates/model/src/ple.rs`: `forward_embedding_bf16emu` e
  `PleLayer::load_with_precision` (`load` mantém o caminho `F32` da S4a).
- `engine/crates/model/src/decoder.rs`: GDN e PLE carregados com a precisão da camada.
- `engine/crates/model/src/top_head.rs`: mixer via `mlx_emu::dense` em `Bf16Emu`.
- `engine/crates/model/tests/parity_s5a_full.rs`: tolerância do bloco informativo de roteamento
  agora por célula = `bf16_ulp(referência)` (corrige o item MENOR 5 do juiz: o “2^-17 = 1 ULP”
  estava errado). Limiares do gate intocados.
- Testes novos (todos `#[ignore]`, pulam sem a variável de ambiente):
  `bf16emu_moe_stages.rs`, `bf16emu_hc_stages.rs`, `bf16emu_gdn_stages.rs`,
  `bf16emu_ple_stages.rs`, `bf16emu_qsa_stages.rs`, `bf16emu_elementwise.rs`,
  `bf16emu_chain_diag.rs` e `bf16emu_layer_stages.rs` (este substitui o diagnóstico
  temporário `s5a_stages_diag.rs` da tentativa anterior, removido).
- `docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/` (probes + README) e
  `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5a.json` (regravado pelo gate).

## 5. Regressões (todas sob `lockf`, `--release`)

| Gate | Resultado |
|---|---|
| `parity_s1_top_head` | ok |
| `parity_s3a_hc` | ok |
| `parity_s3b_moe` | ok (linhas `pass:false` são as informativas `precision:f32`, pré-existentes) |
| `parity_s3c_gdn` | ok (com o emulado como default ele falhava a autoconsistência 15+1 a 1e-5 — o MLX também não é invariante a chunking, M=16 usa `qmm` e 15+1 usa `qmm`+`qmv`; por isso `load` voltou ao caminho F32 original e o decoder usa `load_with_precision`) |
| `parity_s4a_ple` | ok |
| `parity_s4b_qsa` | ok (F32 L7 prefill 0.00974, Bf16Emu bit-exato em prefill nas duas camadas). Encontrei-o **falhando** ao assumir (F32 L7 1.17e-2) por mudança da tentativa anterior; restaurado |
| `parity_s4c_layers04` | ok (11/11) |
| `parity_s3d_layer0` | FAIL **pré-existente e fora da lista**: o teste exige que a camada 1 (PLE) seja rejeitada, o que deixou de valer quando a S4c (aprovada) estendeu o `DecoderLayer` |
| `cargo test --workspace` | verde, 0 falhas |

## 6. Comandos principais

```bash
cd engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s5a_full -- --ignored --nocapture
for t in parity_s1_top_head parity_s3a_hc parity_s3b_moe parity_s3c_gdn parity_s4a_ple parity_s4b_qsa parity_s4c_layers04; do
  lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test $t -- --ignored --nocapture; done
cargo test --workspace
# diagnósticos (diretórios gerados pelos probes):
S5A_MOE_STAGES=... S5A_HC_STAGES=... S5A_GDN_STAGES=... S5A_PLE_STAGES=... S5A_QSA_STAGES=... S5A_ELEM=... \
  lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test 'bf16emu_*' -- --ignored --nocapture
S5A_TEACHER=1 S5A_PROMPT=P3 S5A_REF=/tmp/s5a-ref-p3 lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p model --test bf16emu_chain_diag -- --ignored --nocapture
lockf -k /tmp/llmh-pack.lock /Users/shibuka/Projetos/mtplx/.venv/bin/python docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/floor.py
```

Sem `git`, sem `cargo clean`, sem tocar `/Users/shibuka/Projetos/mtplx` (só o venv como
interpretador), sem escrita nos dumps oficiais, `qlinear.rs` intocado.

## 7. Desvios

- Editei `lib.rs` só para `pub mod mlx_emu;` (autorizado na tarefa).
- Removi `tests/s5a_stages_diag.rs` (diagnóstico temporário da tentativa anterior da própria
  S5a, marcado como “removido antes do gate final”); o conteúdo vive em `bf16emu_layer_stages.rs`.
- Criei `docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/` para os probes serem reproduzíveis
  (os intermediários ficam no scratchpad e em `/tmp`, que são temporários).
- A emulação do `nn.silu` compilado tem um caso especial (`x = −6.84375`), justificado pela
  tabela exaustiva das 65 280 entradas BF16 (`bf16emu_elementwise`).
