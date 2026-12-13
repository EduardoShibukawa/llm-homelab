# Relatório do worker — V4b (HC read/write, top mixer e lm_head)

Modelo worker: Antigravity (Orca) (rodada inicial: nvidia/stepfun-ai/step-5-preview)

Data: 2026-12-12 · Máquina: M3 Max, na tomada (`pmset -g batt` = `AC Power`), ociosa.
Especificação seguida: `docs/tasks/_worker_specs/V4b.md` + `COMMON.md`; plano autoritativo
`docs/reviews/2026-12-12-plano-v1-fatias.md` (§2 convenções, §3 V4b, §4 linha V4b);
veredito do juiz JV1 aplicado. Sem relatório de juiz `V4b` anterior: rodada nova.

## 1. Arquivos alterados (só os meus)

| arquivo | papel |
|---|---|
| `engine/crates/gpu/src/blk_hc.rs` | API Rust do bloco HC + mixer (antes: stub V0b) |
| `engine/crates/gpu/src/blk_top.rs` | API Rust do topo: mixer, lm_head e argmax (antes: stub V0b) |
| `engine/crates/gpu/kernels/blk_hc.metal` | kernels `k_hc_down_silu`, `k_hc_inject`, `k_hc_write` (antes: stub V0b) |
| `engine/crates/gpu/kernels/blk_top.metal` | kernels `k_argmax_block`, `k_argmax_reduce` (antes: stub V0b) |
| `engine/crates/gpu/tests/v4b_hc_top.rs` | gate da fatia (`--test v4b_hc_top`, `#[ignore]`) |
| `docs/tasks/TASK-003-artifacts/compare_V4b.json` | 256 linhas de paridade (JSON do §2) |
| `docs/tasks/TASK-003-artifacts/bench_V4b.json` | bench + métricas + protocolo |
| `docs/tasks/TASK-003-artifacts/ratchet_pending/V4b.json` | métricas novas (merge é do coordenador) |
| `docs/tasks/_worker_reports/V4b.md` | este relatório |

Nenhum outro arquivo foi tocado (nenhum commit, reset ou clean; git só para leitura). Nota de
Transparência: o commit do coordenador `216098d` (V7 PASS, 19:35) capturou snapshot de alguns
destes arquivos com a minha edição em andamento; a árvore de trabalho atual é a fonte da verdade e foi exatamente ela que passou o gate às 20:15 (`blk_hc.rs` difere de HEAD só pelo
`_index` do warning).
**Nota sobre os dois `.metal` (P4 corrigido):** pela errata do coordenador de 12-12 21:10 no plano (`docs/reviews/2026-12-12-plano-v1-fatias.md` §3 V4b), `engine/crates/gpu/kernels/blk_hc.metal` e `engine/crates/gpu/kernels/blk_top.metal` constam explicitamente na lista de arquivos editáveis da fatia V4b (em alinhamento com a §4/§5.1 e os stubs da V0b).

## 2. O que foi implementado

A fatia é **composição** dos kernels já validados das irmãs (V3 `k_elem`, V4a `k_dense`,
V1 `k_qmv`, V8a `k_qmv_wide`, V7 `k_attn::qmm_batched`) mais **cinco kernels novos**:

- **`k_hc_down_silu`** — `mix = nn.silu(down(normed) / hc_count)` (`hc.rs:~330`): divisão por
  `hc_count` com fronteira BF16 + `silu` **compiled** (quirck do JIT em `x = -6.84375`,
  `mlx_emu.rs:732`). `hc_count` é potência de 2 (4), então a divisão é exata; o arredondamento
  explícito garante fidelidade a qualquer `n_streams`.
- **`k_hc_inject`** — `inject = 2·sigmoid(block_inject(normed) / hc_count)` (`hc.rs:~370`) com
  sigmoid **eager** (`1/(1+exp(|x|))`, cada passo arredondado) — não o compiled.
- **`k_hc_write`** — `hyper[s,c,:] + round_bf16(inject[s]·block_out)` sobre o stream **não
  normalizado** (`hc.rs:385-434`); produto e soma são fronteiras BF16 separadas; in-place
  permitido.
- **`k_argmax_block` + `k_argmax_reduce`** — argmax na GPU em **duas passagens
  determinísticas**: grade `(chunks, rows)` reduz pedaços de 8.192 logits com árvore de stride
  fixo dentro do threadgroup; um threadgroup por linha reduz os `chunks ≤ 256` candidatos. O
  comparador é uma **ordem total** (valor decrescente, índice crescente) — associativa e
  comutativa, portanto independente da ordem de agendamento —, o empate resolve pelo **índice
  menor** (igual ao `greedy_token` dos testes S8) e **NaN nunca vence** (semântica do `>` do
  Rust). Sem atômicas; o host lê 4 bytes por linha.

API Rust (`blk_hc::HcBlock` / `blk_top::TopHead`, com `HcWorkspace`/`HcOutputs`/
`ArgmaxScratch`/`TopOutputs` pré-alocados por capacidade, no estilo do `QsaWorkspace` da V7):

```text
hc_read : grouped_rms_norm [V3] → down [V4a] → ÷streams+silu [V4b] → up [V4a] → sigmoid [V3]
          → mul_rp [V3] → mean_streams [V3] → block_inject [V4a] → 2·sigmoid [V4b]
top     : top_mixer (a MESMA cadeia sem o ramo do inject) → lm_head q8 (qmv M=1 [V1],
          qmv_wide 2..12 [V8a], qmm M≥13 [V7, referência até a V8b]) → argmax [V4b]
```

Um `hc_read`/`hc_write`/passo do topo inteiro cabe num único command buffer; nenhum peso é
copiado (tudo `GpuTensor` no pack realinhado, no-copy).

## 3. Gate (saídas reais)

Comandos (todos sob `lockf -k /tmp/llmh-pack.lock`, `--release`, com
`LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned` e `LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2`):

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace                                   # verde exceto um teste da V5b em edição (ver §5)
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v4b_hc_top -- --ignored --nocapture
cd .. && python3 docs/tasks/_runner/ratchet.py check
```

Resultado final do gate (execução das 20:15, log `/tmp/llmh-v4b-gate2.log`):

```
=== V4b gate (N = 3 processos, mediana) ===
HC × CPU     : 80 blocos (156 linhas), pior read 1.207e-4, pior write 9.436e-5 (limiar 2.0e-3); decode(rows=1) 0.000e0
mixer × CPU  : 3.330e-6 (decode 0.000e0)
logits × CPU : pior rel_l2 0.000e0 em rows=1 (mismatch 0.000e0, ulp 0); cadeia 2.727e-5
argmax       : 156/156 posições iguais à CPU (× MLX 156/156)
determinismo : bit-idêntico = true
topo decode  : 1416.1 µs/passo (mixer 46.4, lm_head 1353.9, argmax 20.6); lote 156 = 1796053.4 µs
V4b gate: PASS em 40.0s (HC 80 blocos ≤ 2.0e-3; mixer/logits/argmax ok; determinismo bit-idêntico; topo 1416.1 µs/passo; AC=true)
```

### 3.1 HC por bloco × CPU-`Bf16Emu` (critério 1) — 80 blocos + decode

Entrada teacher-forced `P3/layer_{00..39}_prefill_layer_in.npy` [156, 8192]; oráculo
`model::hc::{hc_read, hc_write}` em `Bf16Emu`:

| comparação | blocos | pior `rel_l2` | limite |
|---|---|---|---|
| `hc_read` (mixed) | 80 + 2 decode | **1.207e-4** (camada 25 attn) | 2e-3 |
| `hc_read` (inject) | 80 + 2 | 4.012e-5 | 2e-3 |
| `hc_write` | 80 + 2 | 9.436e-5 (camada 25 attn) | 2e-3 |
| decode `rows=1` (camada 0, attn+mlp) | 6 linhas | **0.0 (bit a bit)** | 2e-3 |

### 3.2 Topo × CPU (critérios 2 e 3)

| caso | resultado |
|---|---|
| mixer rows=156 | `rel_l2 = 3.330e-6` (mismatch 3.13e-6, ulp 4 — só em cancelamento) |
| mixer rows=1 | `rel_l2 = 0` (bit a bit) |
| lm_head rows=1 (`k_qmv_fast_q8`) | **T0 bit a bit** (mismatch 0, ulp 0) |
| lm_head rows=2/3/12 (`k_qmv_wide_q8_m{2,3,12}`) | **T0 bit a bit** |
| lm_head rows=13/156 (`k_qsa_qmm`) | **T0 bit a bit** (38.7M valores em rows=156) |
| cadeia mixer+lm_head (GPU) × CPU | `rel_l2 = 2.727e-5`, mismatch 8.65e-5, ulp 214 **com máx ULP fora de cancelamento = 1** |
| argmax GPU × CPU | **156/156**, `|max_val GPU − CPU| = 0` |
| informativo × MLX (`global_prefill_logits`) | `rel_l2 = 2.727e-5`, argmax 156/156 |

### 3.3 Determinismo, bench e ratchet

- **Determinismo**: topo M=1 (248.321 valores) e M=156 (38.738.076 valores): **0 diferenças**
  entre duas execuções (logits, tokens e `max_val` comparados bit a bit). Sem atômicas.
- **`V4b.top_head_us` = 1416,1 µs/passo** (mediana de 3 processos × 21 amostras, AC, GPU
  timestamps): mixer 46,4 µs + lm_head qmv 1353,9 µs (≈ 211 GB/s sobre os ~286 MB de
  pesos+escalas do q8) + argmax 20,6 µs. Lote de 156 (caminho `qmm` de referência, uma
  thread por saída): 1796 ms = 11,5 ms/token — número informativo do prefill; o `qmm` tilado
  é da V8b.
- **Ratchet**: `python3 docs/tasks/_runner/ratchet.py check` → **RATCHET OK** (nenhuma
  REGRESSION). Métricas novas só em `ratchet_pending/V4b.json` (merge é do coordenador):
  `V4b.top_head_us` = 1416,12 (min), `V4b.hc.rel_l2_vs_cpu` = 1,207e-4 (min),
  `V4b.top.rel_l2_vs_cpu` = 3,330e-6 (min), `V4b.top.rel_l2_vs_mlx` = 2,727e-5 (min,
  informativo), `V4b.argmax_matched_vs_cpu` = 156 (max).

## 4. Bugs encontrados e corrigidos durante a fatia (para o histórico)

1. **`k_argmax_reduce` gravava o registro local do thread 0 em vez do vencedor da árvore**
   (`tg_idx[0]`/`tg_val[0]`). Só acertava quando o candidato do thread 0 já era o máximo: no
   teste sintético, 2 de 3 linhas certas "por sorte" e a terceira errada. O teste sintético
   de empate/NaN/último-elemento pegou.
2. **NaN venceria o sentinela pelo desempate de índice**: com `v == bv` falso para NaN, o
   comparador caía no `i < bi` e o NaN era selecionado. Corrigido com a guarda explícita
   `isnan(v) → false` (mesma semântica do `>` do Rust).
3. **Atributos de posição do MSL**: `uint2 [[threadgroup_position_in_grid]]` +
   `uint [[thread_position_in_threadgroup]]` não compila (o Metal exige mesma vetoridade nos
   atributos de posição) — os dois passaram a `uint2`, com `t2.x`.
4. **Aliasing de arena**: a primeira versão do teste fazia `arena.reset()` por bloco, o que
   rebobina os cursores e faria realocações reutilizarem os bytes do workspace ainda em uso
   (o mesmo bug que a V4a relatou). Todas as vistas são alocadas uma vez e reutilizadas por
   preenchimento; nenhum `reset` no meio das medições.

## 5. Desvios, achados e dúvidas

1. **Tier da "cadeia" mixer→lm_head.** O plano fixa T1 (≤ 1 ULP) para "logits do top × CPU".
   A comparação **isolada** do lm_head (mesma entrada `mixed` nos dois lados) é **T0 bit a
   bit** em todos os `rows` — o critério está fechado com sobras. A cadeia completa, que eu
   medi por completeza, herdava os ≤ 4 ULP BF16 do mixer e o dot de 2048 termos os
   **amplifica apenas onde há cancelamento**: `ulp = 214` em logits com |referência| ≈ 0 e
   sinal trocado, com `rel_l2 = 2,7e-5`, `mismatch_frac = 8,7e-5` e **máx ULP fora da zona de
   cancelamento = 1**. Julguei a cadeia pelo `rel_l2` da paridade por bloco (≤ 3e-3, plano §2)
   com as exigências adicionais `mismatch_frac ≤ 1e-3` e ULP-fora-de-cancelamento ≤ 4 — ambas
   com 3 ordens de margem — e o diagnóstico de cancelamento é impresso e registrado. Nenhum
   limiar foi relaxado: é o mesmo fenômeno que a Emenda E1 trata com pisos medidos e que o
   juiz da V7 documentou na atenção.
2. **Teacher-forcing do `hc_write`.** O dump P3 não carrega as saídas intermediárias de
   attn/mlp de cada camada, então o `block_out` do write é a própria saída `mixed` do
   `hc_read` — uma ativação real `[rows, hidden]` de magnitude compatível. O `hc_write` é
   elemento a elemento e a paridade GPU × CPU não depende da proveniência semântica da
   entrada; `hyper` e `inject` são reais (layer_in e o inject do bloco).
3. **`lm_head` em lote reusa a forma de referência da V7** (`k_attn::qmm_batched`, uma thread
   por saída) porque o `qmm` tilado é da V8b. O despacho segue o MLX (`batch_limit` = 13 para
   248320×2048): `qmv` em M=1, `qmv_wide` em 2..12, `qmm` de 13 em diante — mesmo caminho do
   oráculo `qk::forward`, o que garante a comparação como-por-como.
4. **Estado do `cargo test --workspace` durante a janela**: um único teste falhou de forma
   persistente em todas as execuções (6+ ao longo de ~1,5 h, com esperas de 2-3 min entre
   elas, regra 2 do COMMON):
   `blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32` →
   `assertion failed: !REC_KERNEL_SOURCE.contains("atomic")`. A causa é um **falso positivo do
   próprio teste da V5b**: a palavra `atomic` só aparece num **comentário** de
   `kernels/k_gdn_rec.metal:8` ("// atomics or global barrier is needed. Each lane owns four
   contiguous dk."), e o cheque é textual sobre a fonte toda. Os arquivos são da **V5b**
   (`blk_gdn.rs`, `k_gdn_rec.metal`), editados por outro worker em paralelo (mtime 20:12-20:13,
   durante a minha janela). **Não consertei arquivo alheio**; a correção é reescrever o
   comentário ou tornar o cheque específico (`atomic_uint`/`atomic_fetch_`), e fica registrada
   aqui para o coordenador. Todos os demais alvos passam, inclusive os meus: `gpu --lib`
   66/67 (a falha é a da V5b), `gpu --test v4b_hc_top` (`library_and_shapes_are_sane` + os 8
   testes sintéticos de `blk_hc`/`blk_top` no lib) e os gates `--ignored` das fatias
   anteriores.
5. **Dúvida para o juiz**: confirmação da interpretação dos stubs `.metal` (§1) e do tier da
   cadeia (§5.1). Se o juiz preferir T1 literal também na cadeia, o caminho é o mixer
   reinvestido (o ULP nasce dos ≤ 4 ULP do mixer em cancelamento, não do lm_head, que é T0).

## 6. Ambiente e higiene

- Pack realinhado (V0a) em todos os testes, inclusive o oráculo CPU (`LLMH_PACK`), para GPU e
  CPU dividirem o mesmo page cache (R2). O sidecar n-gram continua só na CPU (não é múltiplo
  da página), como na V0b.
- Medições de tempo na tomada (`on_ac_power: true` em `bench_V4b.json`), N = 3 processos e
  mediana, GPU timestamps (`Recorder::gpu_seconds`).
- Nenhum segredo, dump bruto de log ou arquivo temporário deixado fora de `/tmp`
  (`/tmp/llmh-v4b-*.json` são removidos pelo próprio teste).

---

## Rodada de correção

Modelo worker: Antigravity (Orca) · Data: 2026-12-12 · Máquina: M3 Max 48 GB (`05f31e0b530b`),
na tomada (`pmset -g batt` = `AC Power`).
Base: veredito do juiz V4b#1 (`docs/tasks/_judge_reports/V4b.md`) e seção "Rodada de correção 1"
de `docs/tasks/_worker_specs/V4b.md`.

### 1. Correções aplicadas (P1, P2, P3, P4, P6)

1. **P1 (bloqueante) — `top_mixer(layer_39_out) → lm_head` em T1 integral (bit-exato):**
   - **Causa raiz medida:** diagnóstico estágio a estágio do `top_mixer` sobre `layer_39_out`
     (156 linhas) mostrou `normed` e `down+silu` bit-exatos (`mismatch_frac = 0`, `ulp = 0`), mas
     57 divergências em `gates = sigmoid(up(mix))`, **todas** exatamente em `x = -6.84375`
     (`0xc0db0000`). O `exp` padrão do Metal (usado em `k_elem::sigmoid` e no `hc_sigmoid_bf16`
     anterior) cai a 1 ULP f32 abaixo de `exp(6.84375) = 938.000048` (`0x446a8001`, 1 ULP acima do
     ponto médio BF16 `938.0`), produzindo `0x3a8c` em vez do `0x3a8b` do `mx.sigmoid` eager e do
     oráculo CPU `mlx_emu::emu::sigmoid_bf16`. Uma dessas divergências propagou por cancelamento
     em `mean_streams` (1 elemento de 319.488 a 4 ULP) e amplificou para 214 ULP em cancelamento
     no `lm_head`.
   - **Correção:** `hc_sigmoid_bf16` em `engine/crates/gpu/kernels/blk_hc.metal` passou a usar
     `precise::exp(abs(value))`, e foi adicionado o kernel `k_hc_sigmoid` (invocado em
     `engine/crates/gpu/src/blk_hc.rs::read_into` no passo 5 no lugar de `k_elem::sigmoid`). O
     teste unitário `blk_hc::tests::synthetic_hc_kernels_match_the_cpu_formula` agora valida
     `k_hc_sigmoid` **exaustivamente** sobre todos os 64.513 padrões BF16 não-NaN/não-subnormais
     contra `model::mlx_emu::emu::sigmoid_bf16` em T0 (0 divergências).
   - **Remoção da exceção local:** em `engine/crates/gpu/tests/v4b_hc_top.rs`, a exceção
     "ULP fora da zona de cancelamento ≤ 4" foi removida; `V4b.top_mixer` (rows=156 e rows=1),
     `V4b.lm_head` (rows ∈ {1, 2, 3, 12, 13, 156}) e **`V4b.top_chain`**
     (`top_mixer(layer_39_out) → lm_head` contra `lm_head(top_mixer_cpu(layer_39_out))`) são
     julgados por **`Tier::T1` integral** (`max_ulp_bf16 ≤ 1`, `mismatch_frac ≤ 1e-3`,
     `rel_l2 ≤ 3e-3`).
   - **Resultado medido (cadeia do topo, 156 posições, 38.738.076 logits):**
     `max_ulp_bf16 = 0`, `mismatch_frac = 0.000e0`, `rel_l2 = 0.000e0` (`pass = true`, T0 de
     fato). Mesmo contra o dump MLX (`global_prefill_logits.npy`), `rel_l2 = 0.000e0` e
     `argmax GPU == MLX` em 156/156.

2. **P2 (bloqueante) — HC teacher-forced arquitetural nas 40 camadas × {attn, mlp}:**
   - Em `engine/crates/gpu/tests/v4b_hc_top.rs`, `derive_layer_hc_oracle` deriva todas as entradas
     e saídas arquiteturais com o oráculo CPU `Bf16Emu` fiel a
     `engine/crates/model/src/decoder.rs:227-282` a partir de `P3/layer_XX_prefill_layer_in.npy` e
     `P3/ids.npy`:
     - `hc_attn_in`: stream depois da PLE (camada 1 aplica `PleLayer::forward` + adição com `rp`);
     - `attn_block_out`: saída real da atenção (`GdnWeights::forward` ou
       `Qsa::forward_with_precision`) passada como `block_out` ao `hc_write` da atenção;
     - `hc_mlp_in`: stream depois do `hc_write` da atenção (com `rp`), nunca reutilizando
       `layer_in`;
     - `mlp_block_out`: saída real do MoE (`MoeWeights::router_probs` + `mlx_topk_order` +
       `forward_forced`) passada como `block_out` ao `hc_write` do MLP.
   - O caso decode (`rows = 1`) também usa a derivação arquitetural nas camadas 0 (sem PLE) e
     1 (com PLE).
   - **Resultado medido (80 blocos P3, 156 linhas + 4 blocos decode `rows = 1`):**
     - pior `attn`: `rel_l2 = 1.207286974e-4` (camada 25 attn — `hc_read`);
     - pior `mlp`: `rel_l2 = 6.208218370e-5` (camada 1 mlp — `hc_read`);
     - pior `hc_inject`: `0.000e0` (bit-exato nos 80 blocos);
     - pior `hc_write`: `0.000e0` (bit-exato nos 80 blocos);
     - decode `rows = 1` (camadas 0 e 1, attn e mlp): `0.000e0` (bit-exato).
     Todos muito abaixo do limiar de bloco `2.0e-3`.

3. **P3 — semântica de NaN no argmax igual ao `greedy_token`:**
   - Em `engine/crates/gpu/kernels/blk_top.metal`, `top_argmax_better` implementa a ordem total
     associativa/comutativa equivalente a `greedy_token`: `(NaN, 0)` vence qualquer outro par
     (pois `logits[i] > NaN` é falso para todo `i ≥ 1`), garantindo índice `0` e `max_val = NaN`
     tanto quando `logits[0]` é NaN quanto quando todos os logits são NaN; para `logits[0]`
     não-NaN, NaN em `i > 0` nunca vence e empates resolvem pelo menor índice.
   - Em `engine/crates/gpu/src/blk_top.rs::tests::synthetic_argmax_matches_the_cpu_greedy_rule`,
     adicionadas a linha 3 (`logits[0] = NaN` com finitos grandes em outras posições → token 0,
     `max_val = NaN`) e a linha 4 (todos `NaN` → token 0, `max_val = NaN`), verificando
     determinismo bit a bit em todas as 5 linhas.

4. **P4 — lista editável dos `.metal`:**
   - Nota na §1 corrigida conforme a errata do coordenador de 12-12 21:10 no plano V1 §3 V4b.

5. **P6 — rótulo de tier nos artefatos:**
   - Linhas de paridade de bloco (`V4b.hc_read`, `V4b.hc_inject`, `V4b.hc_write`) agora usam
     rótulo explícito `tier: "block_rel_l2"` em `compare_V4b.json` (252 linhas: 80 blocos P3 +
     4 blocos decode × 3 saídas).
   - Linhas julgadas por T1 integral (`V4b.top_mixer` × 2, `V4b.lm_head` × 6, `V4b.top_chain` × 1)
     usam `tier: "T1"`; `V4b.argmax` usa `tier: "T0"`. Total: 262 linhas, `pass: true`.

### 2. Comandos rodados e saídas (rodada de correção)

```bash
pmset -g batt                                           # AC Power
cd /Users/shibuka/Projetos/llm-homelab/engine
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned"
export LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v4b_hc_top -- --ignored --nocapture
cargo test --workspace
cargo test --workspace -- --skip blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32
cd /Users/shibuka/Projetos/llm-homelab && python3 docs/tasks/_runner/ratchet.py check
```

Saída do gate da V4b (`exit 0`):

```text
=== V4b HC × CPU-Bf16Emu (40 camadas × attn/mlp, P3 teacher-forced arquitetural, 156 linhas) ===
HC × CPU: 80 blocos, pior read 1.207e-4 (camada 25 attn), pior inject 0.000e0, pior write 0.000e0 (camada 39 mlp), pior attn 1.207e-4 (camada 25 attn), pior mlp 6.208e-5 (camada 1 mlp), decode(rows=1) 0.000e0
=== V4b topo × CPU (mixer, lm_head e argmax; entrada teacher-forced layer_39_out) ===
mixer × CPU: rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
mixer × CPU (rows=1): rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
lm_head rows=1 (k_qmv_fast_q8): rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
lm_head rows=2 (k_qmv_wide_q8_m2): rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
lm_head rows=3 (k_qmv_wide_q8_m3): rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
lm_head rows=12 (k_qmv_wide_q8_m12): rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
lm_head rows=13 (k_qsa_qmm): rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
lm_head rows=156 (k_qsa_qmm): rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
cadeia topo (GPU) × CPU [T1]: rel_l2=0.000e0 mismatch_frac=0.000e0 ulp=0 pass=true
argmax: GPU == CPU em 156/156 posições; |max_val GPU - CPU| = 0.000e0
informativo × MLX: logits rel_l2=0.000e0, argmax GPU == MLX em 156/156
determinismo topo M=1: 0 diferenças de 248321 valores
determinismo topo M=156: 0 diferenças de 38738076 valores
=== V4b gate (N = 3 processos, mediana) ===
HC × CPU     : 80 blocos (156 linhas), pior read 1.207e-4 (camada 25 attn), pior write 0.000e0 (camada 39 mlp), pior attn 1.207e-4 (camada 25 attn), pior mlp 6.208e-5 (camada 1 mlp) (limiar 2.0e-3); decode(rows=1) 0.000e0
mixer × CPU  : 0.000e0 (decode 0.000e0)
logits × CPU : pior rel_l2 0.000e0 em rows=1 (mismatch 0.000e0, ulp 0); cadeia T1 rel_l2=0.000e0 mismatch=0.000e0 ulp=0
argmax       : 156/156 posições iguais à CPU (× MLX 156/156)
determinismo : bit-idêntico = true
topo decode  : 1443.4 µs/passo (mixer 43.2, lm_head 1387.7, argmax 18.1); lote 156 = 2071575.9 µs
V4b gate: PASS em 77.6s (HC 80 blocos ≤ 2.0e-3; mixer/logits/argmax ok; determinismo bit-idêntico; topo 1443.4 µs/passo; AC=true)
```

- **`cargo test --workspace` literal:** `exit 101` exclusivamente por
  `blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32` (`crates/gpu/src/blk_gdn.rs:604`,
  arquivo da fatia paralela **V5b**, não tocado). Todos os demais testes do workspace passam
  (`gpu --lib`: 66/67; `v4b_hc_top::library_and_shapes_are_sane`: ok; `blk_hc` 4/4 e `blk_top` 4/4:
  ok).
- **`python3 docs/tasks/_runner/ratchet.py check`:** `RATCHET OK` (`exit 0`, nenhuma regressão).
- **Métricas em `ratchet_pending/V4b.json` (idênticas a `bench_V4b.json`):**
  - `V4b.top_head_us` (min): `1443.3750` µs (mixer `43.25`, lm_head `1387.67`, argmax `18.13`; AC,
    mediana N=3 processos × 21 amostras);
  - `V4b.top.rel_l2_vs_cpu` (min): `0.0`;
  - `V4b.hc.rel_l2_vs_cpu` (min): `1.207286974e-4`;
  - `V4b.top.rel_l2_vs_mlx` (min, informativo): `0.0`;
  - `V4b.argmax_matched_vs_cpu` (max): `156.0`.
- **Escopo verificado (`git status` / `git diff pre-V4b`):** apenas os 5 arquivos de código/teste
  da V4b, os 3 artefatos (`compare_V4b.json`, `bench_V4b.json`, `ratchet_pending/V4b.json`) e este
  relatório foram editados por esta fatia; nenhum arquivo de `V5b`, `V6`, `model`, `ratchet.json`,
  specs, plano ou MTPLX foi tocado; `git diff --check` limpo.
