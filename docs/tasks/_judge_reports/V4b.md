# Veredito do juiz — fatia V4b (HC read/write, top mixer e lm_head) — rodada de correção

Modelo juiz: nvidia/stepfun-ai/step-5-preview

Data: 2026-12-12 · Raiz: `/Users/shibuka/Projetos/llm-homelab` · Máquina: M3 Max 48 GB (`05f31e0b530b`), Apple GPU 40 núcleos, macOS 27, na tomada (`pmset -g batt` = **AC Power**), `ollama ps` vazio.

Base do julgamento: `docs/tasks/_judge_specs/COMMON.md`, `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2, §3 V4b com errata 21:10, §4), `docs/reviews/2026-12-12-juiz-plano-v1.md`, `docs/tasks/_worker_specs/V4b.md` + `COMMON.md`, `docs/tasks/_worker_reports/V4b.md` (com "Rodada de correção"), o veredito anterior `docs/tasks/_judge_reports/V4b.attempt2.prev.md` (FAIL, P1–P6) e a referência MTPLX read-only `/tmp/mtplx-clean-v2/mtplx`.

**Não implementei nada.** Git somente para leitura (`git diff pre-V4b`, `git status`, `git log`); sem commit/reset/checkout/clean. A única edição minha é este relatório; o gate regenerou, como efeito colateral previsto (mesmo fenômeno registrado pelo juiz anterior), `bench_V4b.json` e `ratchet_pending/V4b.json`. `compare_V4b.json` permaneceu **byte a byte idêntico** entre minhas execuções (sha256 conferido).

## 1. Resumo

| item | resultado |
|---|---|
| Gate exato da V4b (`v4b_hc_top`, lock + `--release` + `--ignored`) | **PASS**, exit 0, em 2 execuções independentes minhas |
| `cargo test --workspace` literal | exit **101** só por `blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32` (arquivo da **V5b**, paralela); atribuído conforme o COMMON |
| Workspace (debug e release) pulando **só** o teste alheio da V5b | **PASS**, exit 0 |
| `python3 docs/tasks/_runner/ratchet.py check` | **RATCHET OK**, exit 0, nenhuma REGRESSION |
| HC por bloco × CPU, 80 blocos (40 camadas × attn/mlp, teacher-forced arquitetural) | pior `rel_l2` = **1,207e-4** (camada 25 attn, leitura); inject/write **bit-exatos (0)**; decode `rows=1` **bit-exato** — todos ≤ 2e-3 |
| Top mixer × CPU (rows=156 e rows=1) | **T1 com sobra**: `ulp = 0`, `mismatch = 0`, `rel_l2 = 0` (bit-exato de fato) |
| `lm_head` isolado × CPU (rows ∈ {1,2,3,12,13,156}) | **T1 integral**: `ulp = 0` em todos (T0 de fato) |
| **Cadeia** `top_mixer(layer_39_out) → lm_head` × `lm_head(top_mixer_cpu(layer_39_out))` | **T1 integral medido**: `max_ulp_bf16 = 0`, `mismatch_frac = 0`, `rel_l2 = 0` — **P1 resolvido** |
| Argmax GPU × CPU | **156/156**, `|max_val GPU − CPU| = 0`; × MLX 156/156 |
| Determinismo | 0 diferenças em 248.321 (M=1) e 38.738.076 (M=156) valores; `compare_V4b.json` byte-idêntico entre execuções |
| P2 (HC teacher-forced arquitetural) | **implementado** (`derive_layer_hc_oracle`, fiel a `decoder.rs:227-282`) |
| P3 (NaN no argmax) | **implementado** (comparador `top_argmax_better` + 2 novos casos sintéticos) |
| P6 (rótulo de tier) | **corrigido**: blocos em `block_rel_l2`; só as 9 linhas T1 + argmax T0 carregam T1/T0 |
| Artefatos / ratchet pendente | existem e batem com o medido (5 métricas) |
| Bloqueios | **nenhum** |

**Veredito: PASS.** Todos os gates rodados por mim passaram, os critérios numéricos do plano foram atingidos com medida própria, os bloqueios P1/P2 do veredito anterior foram efetivamente corrigidos no código (não só no relatório) e não encontrei trapaça, limiar relaxado nem alteração fora da lista editável atribuível à V4b.

## 2. Ambiente e precondições

```text
$ pmset -g batt
Now drawing from 'AC Power'

$ ollama ps
(vazio)
```

Variáveis usadas em todos os comandos que tocam pack/GPU:

```bash
export LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned"
export LLMH_DUMPS="$HOME/.cache/llm-homelab/dumps/v2"
```

Todo comando com pack/GPU levou `lockf -k /tmp/llmh-pack.lock` e `--release` onde exigido; o `ratchet.py check` é somente leitura.

## 3. Comandos rodados + saídas (trechos)

### 3.1 Gate obrigatório da fatia (execução 1 do juiz)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v4b_hc_top -- --ignored --nocapture
```

```text
=== V4b HC × CPU-Bf16Emu (40 camadas × attn/mlp, P3 teacher-forced arquitetural, 156 linhas) ===
HC × CPU: 80 blocos, pior read 1.207e-4 (camada 25 attn), pior inject 0.000e0, pior write 0.000e0 (camada 39 mlp), pior attn 1.207e-4 (camada 25 attn), pior mlp 6.208e-5 (camada 1 mlp), decode(rows=1) 0.000e0
=== V4b topo × CPU (mixer, lm_head e argmax; entrada teacher-forced layer_39_out) ===
topo: mixer language_model.model.hyper_connection_mixer + lm_head [248320 x 2048] q8/g64 (vocab 248320)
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
=== V4b determinismo (duas execuções bit-idênticas) ===
determinismo topo M=1: 0 diferenças de 248321 valores
determinismo topo M=156: 0 diferenças de 38738076 valores
=== V4b gate (N = 3 processos, mediana) ===
HC × CPU     : 80 blocos (156 linhas), pior read 1.207e-4 (camada 25 attn), pior write 0.000e0 (camada 39 mlp), pior attn 1.207e-4 (camada 25 attn), pior mlp 6.208e-5 (camada 1 mlp) (limiar 2.0e-3); decode(rows=1) 0.000e0
mixer × CPU  : 0.000e0 (decode 0.000e0)
logits × CPU : pior rel_l2 0.000e0 em rows=1 (mismatch 0.000e0, ulp 0); cadeia T1 rel_l2=0.000e0 mismatch=0.000e0 ulp=0
argmax       : 156/156 posições iguais à CPU (× MLX 156/156)
determinismo : bit-idêntico = true
topo decode  : 1425.6 µs/passo (mixer 47.4, lm_head 1361.0, argmax 21.1); lote 156 = 2114692.0 µs
V4b gate: PASS em 74.7s (HC 80 blocos ≤ 2.0e-3; mixer/logits/argmax ok; determinismo bit-idêntico; topo 1425.6 µs/passo; AC=true)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 74.82s
__V4B_GATE_EXIT=0__
```

### 3.2 Gate obrigatório (execução 2 do juiz — reproducibilidade)

```text
... (mesmas linhas de paridade: mixer 0.000e0/ulp 0; lm_head 0/0/0 em todos os rows;
     cadeia [T1] rel_l2=0.000e0 mismatch=0.000e0 ulp=0 pass=true; argmax 156/156)
topo decode  : 1429.2 µs/passo (mixer 47.6, lm_head 1363.0, argmax 21.2); lote 156 = 2897148.0 µs
V4b gate: PASS em 77.1s (...)
__V4B_GATE_RUN2_EXIT=0__
```

Determinismo entre processos conferida pelo hash do artefato de paridade:

```text
$ sha256sum docs/tasks/TASK-003-artifacts/compare_V4b.json   # antes das minhas execuções
d3098939457dfb46ef159ed65970b6e3c1f306c5b69fe6e3c3dc59c9873e4d52
$ sha256sum docs/tasks/TASK-003-artifacts/compare_V4b.json   # depois de 2 gates completos
d3098939457dfb46ef159ed65970b6e3c1f306c5b69fe6e3c3dc59c9873e4d52  (idêntico)
```

O aviso de `ngram-table.safetensors` não alinhado a 16 KiB é esperado: o sidecar é CPU-only (a GPU o ignora), como documentado pela V0a/V0b.

### 3.3 Workspace literal e atribuição da falha alheia

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --workspace
```

Única falha (repete o achado do veredito anterior):

```text
---- blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32 stdout ----
thread '...' panicked at crates/gpu/src/blk_gdn.rs:642:9:
assertion failed: !REC_KERNEL_SOURCE.contains("atomic")
__WORKSPACE_DEBUG_EXIT=101__
```

Investiguei a atribuição: a palavra `atomic` só aparece em **comentário** de `engine/crates/gpu/kernels/k_gdn_rec.metal:8` ("// atomics or global barrier is needed...") e o cheque é textual sobre a fonte toda — falso positivo do próprio teste da **V5b**, em arquivos editados por ela (`blk_gdn.rs` +38, `k_gdn_rec.metal` +49, `v5b_gdn_block.rs` +47 no `git diff pre-V4b`). Não corrigi arquivo alheio.

Isolando a V4b (debug **e** release), pulando apenas esse teste:

```bash
lockf -k /tmp/llmh-pack.lock cargo test --workspace -- --skip blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32
# exit 0; gpu lib: todos os meus testes ok, incluindo:
#   blk_hc::tests::synthetic_hc_kernels_match_the_cpu_formula ... ok
#   blk_top::tests::synthetic_argmax_matches_the_cpu_greedy_rule ... ok
#   v4b_hc_top::library_and_shapes_are_sane ... ok (gate #[ignore] como esperado)
lockf -k /tmp/llmh-pack.lock cargo test --workspace --release -- --skip blk_gdn::tests::source_contains_every_stage_and_keeps_state_f32
# exit 0
```

### 3.4 Ratchet

```bash
cd /Users/shibuka/Projetos/llm-homelab && python3 docs/tasks/_runner/ratchet.py check
...
V6.ple_decode_us      best=534.708   now=534.708   ok
RATCHET OK
__RATCHET_FINAL_EXIT=0__
```

Nenhuma `REGRESSION`. As métricas da V4b ainda não estão em `docs/benchmarks/ratchet.json` (merge é do coordenador) — consistente com o plano.

### 3.5 Artefatos (auditoria por Python/JSON, sem despejar conteúdo bruto)

```text
compare_V4b.json: pass=True, 262 linhas
  V4b.hc_read:    84 linhas (80 blocos P3 + 4 decode), pior rel_l2=1.207287e-4 (camada 25 attn, ulp 64, mismatch 6.4e-4 — julga só rel_l2)
  V4b.hc_inject:  84 linhas, pior rel_l2=0.0 (bit-exato)
  V4b.hc_write:   84 linhas, pior rel_l2=0.0 (bit-exato)
  V4b.top_mixer:  2 linhas (rows 156 e 1), rel_l2=0, ulp=0, tier=T1
  V4b.lm_head:    6 linhas (rows 1,2,3,12,13,156), rel_l2=0, ulp=0, tier=T1
  V4b.top_chain:  1 linha, rel_l2=0, mismatch_frac=0, max_ulp_bf16=0, tier=T1
  V4b.argmax:     1 linha, mismatch=0, ulp=0, tier=T0
  rótulos: block_rel_l2 × 252, T1 × 9, T0 × 1  (P6 corrigido)

bench_V4b.json: pass=True; protocolo 3 processos × 21 reps, 3 warmups, on_ac_power=true
  V4b.top_head_us=1429.25 (após minhas execuções; worker publicara 1443.375)
  V4b.top_head_mixer_us=47.6, V4b.top_head_lm_head_us=1363.0, V4b.top_head_argmax_us=21.2
  V4b.hc.rel_l2_vs_cpu=1.207286974e-4; V4b.top.rel_l2_vs_cpu=0.0; V4b.top.rel_l2_vs_mlx=0.0 (informativo)
  V4b.argmax_matched_vs_cpu=156.0
  blocks: 80 blocos, worst_read=1.207e-4, worst_attn=1.207e-4, worst_mlp=6.208e-5, decode=0, pass=true
  determinism: topo M=156, 2 runs, bit_identical=true, 38.738.076 valores

ratchet_pending/V4b.json: as 5 métricas pendentes existem e são numericamente idênticas às do bench
  (top_head_us min, top.rel_l2_vs_cpu min, hc.rel_l2_vs_cpu min, top.rel_l2_vs_mlx min informativo,
   argmax_matched_vs_cpu max)
```

### 3.6 Escopo (`git diff pre-V4b`, somente leitura)

Atribuíveis à V4b (todos na lista editável do plano §3 V4b, já com a errata 21:10 dos `.metal`):

| arquivo | atribuição |
|---|---|
| `engine/crates/gpu/src/blk_hc.rs` (+68) | V4b |
| `engine/crates/gpu/src/blk_top.rs` (+37) | V4b |
| `engine/crates/gpu/kernels/blk_hc.metal` (+18) | V4b |
| `engine/crates/gpu/kernels/blk_top.metal` (+33) | V4b |
| `engine/crates/gpu/tests/v4b_hc_top.rs` (+510) | V4b |
| `docs/tasks/TASK-003-artifacts/{compare,bench}_V4b.json`, `ratchet_pending/V4b.json` | artefatos V4b |
| `docs/tasks/_worker_reports/V4b.md` | relatório V4b |

As demais diferenças (`blk_gdn.rs`, `k_gdn_rec.metal`, `v5b_gdn_block.rs` = V5b; `ratchet.json` = merge da V6 pelo coordenador; `_judge_reports/V6.md`) pertencem a outras fatias. Nenhum arquivo fora da lista foi tocado pela V4b; `gpu/src/lib.rs` e `harness.rs` **não** aparecem no diff (os módulos já existiam pelos stubs da V0b). A V4b não alterou `docs/benchmarks/ratchet.json`.

## 4. Verificação dos bloqueios do veredito anterior (P1–P6)

| # | Exigência do juiz anterior | Evidência de correção (medida por mim) | status |
|---|---|---|---|
| **P1** | cadeia `top_mixer(layer_39_out) → lm_head` julgada por **T1 integral** (`ulp ≤ 1`, `mismatch ≤ 1e-3`, `rel_l2 ≤ 3e-3`) contra `lm_head(top_mixer_cpu(layer_39_out))`, **sem exceção local** | `v4b_hc_top.rs:912-933` usa `Tier::T1` (`harness.rs:62-67`: `mismatch_frac_limit=1e-3`, `rel_l2_limit=3e-3`, `max_ulp_bf16=1`) com `ensure!(chain_row.pass, ...)`; referência = `lm_head_with_precision(top_mixer_with_precision(layer_39_out))`. **Medido pelo juiz: ulp=0, mismatch=0, rel_l2=0** (2 execuções). O mixer agora é bit-exato: `hc_sigmoid_bf16` com `precise::exp` (`blk_hc.metal:48-49`), kernel `k_hc_sigmoid` (`blk_hc.metal:79`) invocado em `blk_hc.rs:473`. Causa raiz documentada (exp não-precise em `x=-6.84375`, `exp(6.84375)=938.000048` cruza a fronteira BF16). Grep: **não restou** nenhuma menção a "cancelamento"/exceção nos arquivos V4b | **RESOLVIDO** |
| **P2** | HC teacher-forced com entradas/saídas **arquiteturais** (`hc_attn_in` pós-PLE; `attn_block_out` real; `hc_mlp_in` pós-write da atenção; `mlp_block_out` real) | `derive_layer_hc_oracle` (`v4b_hc_top.rs:401-500`) replica `decoder.rs:227-282` passo a passo (PLE quando `ple_layer_ids` contém `layer+1`, `rp` nas fronteiras, GDN/QSA real, `hc_write` real, MoE `router_probs`+`mlx_topk_order`+`forward_forced`); `hc_parity` (`:573-781`) alimenta a GPU com esses streams reais (attn usa `hc_attn_in`/`attn_block_out`; mlp usa `hc_mlp_in`/`mlp_block_out`) e inclui decode `rows=1` nas camadas 0 e 1. Medido: pior read 1,207e-4 ≤ 2e-3 em 80 blocos; inject/write e decode bit-exatos | **RESOLVIDO** |
| **P3** | argmax com NaN igual ao `greedy_token` (NaN em `logits[0]` → índice 0; todos NaN → 0) | comparador `top_argmax_better` (`blk_top.metal:45-56`) implementa a ordem total associativa/comutativa equivalente ao `>` do Rust; teste sintético (`blk_top.rs:486-490` e asserções `:558-570`) cobre as 5 linhas: empate triplo, todos iguais, máximo na última posição, **NaN em `logits[0]`** e **todos NaN**, com `max_val` NaN conferido e determinismo bit a bit. Rodei o teste: ok | **RESOLVIDO** |
| **P4** | relatório/plano sobre os dois `.metal` | errata 21:10 aplicada no plano §3 V4b (os dois `.metal` constam na lista editável); relatório do worker corrigido | **RESOLVIDO (documental)** |
| **P6** | linhas de bloco não podem carregar `tier: T1` | `compare_block_rel_l2` (`v4b_hc_top.rs:132-147`) força `tier="block_rel_l2"`; artefato confirma: 252 × `block_rel_l2`, 9 × `T1`, 1 × `T0` | **RESOLVIDO** |

## 5. Tabela de critérios de aceite (medição própria)

| # | Critério (plano §3 V4b) | Limiar | Medido pelo juiz | status |
|---|---|---|---|---|
| 1 | Gate `v4b_hc_top` sob lock/`--release`/`--ignored` | exit 0 | exit **0** em 2 execuções (74,7 s e 77,1 s; N=3 processos por execução) | **OK** |
| 2 | `cargo test --workspace` | verde ou falha alheia atribuível | exit 101 só em `blk_gdn` (V5b, falso positivo de comentário); workspace debug e release sem esse teste: exit 0 | **OK por atribuição** |
| 3 | Ratchet global | nenhuma REGRESSION | `RATCHET OK` | **OK** |
| 4 | HC × CPU nas 40 camadas × {attn, mlp}, teacher-forced arquitetural no P3 | `rel_l2 ≤ 2e-3` | pior read **1,207e-4**; worst attn 1,207e-4; worst mlp 6,208e-5; decode `rows=1` **0** (bit-exato) | **OK** |
| 5 | HC inject/write | `rel_l2 ≤ 2e-3` | **0.0 (bit-exato)** nos 80 blocos e no decode | **OK** |
| 6 | top mixer × CPU a partir de `layer_39_out` | T1 (`ulp ≤ 1`, `mismatch ≤ 1e-3`, `rel_l2 ≤ 3e-3`) | rows=156 e rows=1: `ulp=0`, `mismatch=0`, `rel_l2=0` | **OK** |
| 7 | logits do top × CPU em T1, partindo de `layer_39_out` (lm_head isolado, rows 1/2/3/12/13/156) | T1 integral | `ulp=0`, `mismatch=0`, `rel_l2=0` em todos os 6 `rows` (T0 de fato) | **OK** |
| 8 | **cadeia** `top_mixer(layer_39_out) → lm_head` × `lm_head(top_mixer_cpu(layer_39_out))` | T1 integral, sem exceção local | `max_ulp_bf16=0`, `mismatch_frac=0`, `rel_l2=0` (2 execuções) | **OK** |
| 9 | argmax GPU = CPU | 156/156; empate pelo índice menor | **156/156**, `|max_val GPU−CPU| = 0`; × MLX 156/156 | **OK** |
| 10 | argmax na GPU (não ler logits na CPU para argmax) | 2 passes determinísticos, sem atômicas | `k_argmax_block`+`k_argmax_reduce`, sem `atomic` (asservado por teste); host lê token + `max_val` | **OK** |
| 11 | Determinismo | 2 execuções bit-idênticas | 0/248.321 (M=1) e 0/38.738.076 (M=156); `compare_V4b.json` byte-idêntico entre execuções do juiz | **OK** |
| 12 | Pesos no-copy, sem peso f32 materializado, sem `MTLBuffer` de peso por cópia | obrigatório (§2) | pack mapeado no-copy (mesmo aviso do ngram CPU-only); `lm_head` segue q8/g64 via `GpuTensor`; nenhum `buffer_from_bytes` de peso | **OK** |
| 13 | `ratchet_pending/V4b.json` | existe e bate com o medido | 5 métricas, idênticas ao bench | **OK** |

## 6. Auditoria de trapaças — nada encontrado

1. **Exceção de tier remanescente:** não. O único construtor de tier frouxo (`v4b_hc_top.rs:132-147`) é usado **exclusivamente** nas linhas de bloco, que o plano julga por `rel_l2 ≤ 2e-3` e agora levam rótulo explícito `block_rel_l2`. Mixer, lm_head e cadeia usam `Tier::T1` do `harness.rs` (constantes do plano, inalteradas).
2. **Teste que não testa nada:** não. O gate abre o pack real, roda Metal e compara contra o oráculo CPU; os sintéticos (`blk_hc.rs:657` e `blk_top.rs:451`) reimplementam o oráculo passo a passo e incluem grade **exaustiva** dos padrões BF16 para `k_hc_sigmoid` (todos os 65.536 padrões, com skips documentados de NaN e subnormais FTZ/DAZ) em **T0** — passei os dois no meu run do workspace.
3. **`#[ignore]` indevido:** só o gate (precisa de pack/GPU/dumps). Os sintéticos rodam sem ignore.
4. **Valores hard-coded de resultado:** não. As constantes são geometria do pack e limiares do plano; o `0x3A8C0000` do `hc_sigmoid_compiled` replica o quirk do JIT documentado no oráculo aprovado (`mlx_emu.rs:732`).
5. **Cópia da referência como saída:** não. Os `.npy` são entradas (P3) ou referências informativas (MLX); as saídas são calculadas na GPU.
6. **Atômicas em redução / `waitUntilCompleted` no passo:** não (asserções de fonte nos testes; `commit_and_wait` só no harness de teste).
7. **`+1` em normas:** não; `k_elem`/`k_dense` da V3/V4a foram reusados sem alteração (não estão no diff).
8. **f32 materializado > 64 MB:** o único buffer grande é a ativação de logits em f32 (`TopOutputs::new`, 156 × 248.320 × 4 B ≈ 155 MB em capacidade 156; ≈ 1 MB em M=1). É **ativação**, não peso — a proibição do §2 é sobre peso. Registro como recomendação para V9/V12 (ver R1).

## 7. Fidelidade à referência MTPLX (`/tmp/mtplx-clean-v2/mtplx`, read-only)

| ponto | referência | implementação V4b | resultado |
|---|---|---|---|
| HC write | `models/qwen4_exp.py:680-685` `_hc_compiled_write`: `unflatten(hyper) + block_out[..., None, :] * inject[..., :, None]` sobre o stream não normalizado | `k_hc_write` (produto e soma em fronteiras BF16 separadas, gate por stream) | bit-exato vs oráculo (0.0) |
| inject | `qwen4_exp.py:1155-1162` `_verify_inject`: `2.0 * mx.sigmoid(logits / hc_count)` | `k_hc_inject` | bit-exato (0.0) |
| HC read / mixer | `kernels/hyper_connection_v3.py:112-122`: `÷hc_count` + silu; sigmoid; hc-mean de `sigmoid × normed` | `read_into`/`read_mixed_only`: grouped_rms_norm [V3] → down [V4a] → `k_hc_down_silu` → up [V4a] → `k_hc_sigmoid` → `mul_rp` → `mean_streams` | mixer 156 e 1 bit-exatos; cadeia bit-exata |
| lm_head M=1 / 2..12 / ≥13 | receita `docs/reference/mlx-0.32.2-quantized-dispatch.md` (`batch_limit`) | `qmv` / `qmv_wide` / `qmm_batched` (forma de referência da V7; tilado é V8b) | T0 em todos os rows |
| argmax/empate | contrato interno: `greedy_token` dos testes S8 (índice menor; NaN nunca vence) | `top_argmax_better` | 156/156 + sintéticos |

## 8. Problemas encontrados

Nenhum bloqueante. Recomendações (não impedem o PASS):

- **R1 — baixa, memória de ativação:** `engine/crates/gpu/src/blk_top.rs:336-352` aloca `logits` em f32 com `capacity × 248.320 × 4` B (≈ 155 MB em capacidade 156). Não viola o §2 (proibição é sobre peso), mas a V9/V12 deve avaliar logits em BF16 ou capacidade limitada para não materializar 155 MB por passo em lote. (Mesma observação do juiz anterior, mantida.)
- **R2 — baixa, operacional:** minhas execuções do gate reescreveram `bench_V4b.json`/`ratchet_pending/V4b.json` (`V4b.top_head_us` 1443.375 → 1429.25 µs; as métricas de paridade ficaram idênticas). Efeito colateral previsto do protocolo; no merge `min`, o coordenador decide qual medição válida conservar (as três — worker 1443.4, juiz anterior 1416.2, juiz atual 1429.25 — estão na mesma banda).
- **R3 — informativa, outra fatia:** a falha residual do workspace é o falso positivo da V5b (`blk_gdn.rs:642` vs comentário em `k_gdn_rec.metal:8`); a correção é da V5b (regex `atomic_uint`/`atomic_fetch_` ou reescrever o comentário).
- **R4 — informativa:** o lote 156 do topo usa o `qmm` de referência da V7 (uma thread por saída); o `qmm` tilado é da V8b. O tempo de lote é registrado como informativo, não é métrica de gate.

## 9. Conclusão

Os comandos de gate da fatia passaram duas vezes sob lock com `--release`, o workspace falha apenas em teste atribuível à V5b paralela (exceção prevista no COMMON, com escopo conferido por `git diff pre-V4b`), o ratchet está OK e todos os critérios numéricos do plano foram medidos por mim e atingidos: HC 80 blocos ≤ 1,207e-4 (limite 2e-3) teacher-forced arquitetural em todas as camadas attn/mlp, mixer e lm_head em T1 (de fato bit-exatos), cadeia do topo em **T1 integral com ULP 0** (bloqueio P1 do veredito anterior resolvido no código, sem exceção local), argmax 156/156 com a semântica NaN/empate do `greedy_token` (P3 resolvido), determinismo bit a bit, artefatos e ratchet pendente consistentes. Nenhuma trapaça, limiar relaxado ou arquivo fora da lista editável foi encontrado. Os problemas remanescentes são recomendações de memória/operação de outras etapas (V9/V12) e a correção alheia da V5b.

VERDICT: PASS
