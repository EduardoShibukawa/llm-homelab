# Relatório do worker — V4b (HC read/write, top mixer e lm_head)

Modelo worker: nvidia/stepfun-ai/step-5-preview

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
**Nota sobre os dois `.metal`:** a lista de "arquivos editáveis" da fatia no plano nomeia só os
três arquivos Rust, mas os stubs que a V0b criou em `kernels/blk_hc.metal` e
`kernels/blk_top.metal` dizem literalmente *"owned by V4b — kernel Metal da fatia V4b
(preenchido por ela)"*. O argmax na GPU (exigência explícita da fatia: "redução determinística
em 2 passes", "NÃO ler os logits na CPU") é impossível sem MSL novo, e nenhuma outra fatia
toca esses dois arquivos. Preenchi os stubs e documento a interpretação aqui para o juiz.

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