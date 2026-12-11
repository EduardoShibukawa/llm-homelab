# Juiz S3b — Bloco MoE (3ª rodada: correção pós-FAIL)

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**

Fontes lidas: `docs/tasks/_judge_specs/COMMON.md`, plano `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (convenções ≈97-109, seção `### S3b`, linha S3b da tabela da seção 3), `docs/tasks/_worker_specs/S3b.md` (incl. as duas corrigendas do coordenador) + `COMMON.md`, relatório `docs/tasks/_worker_reports/S3b.md`, os dois vereditos anteriores (`docs/tasks/_judge_reports/S3b.attempt{1,2}.prev.md`), o código `engine/crates/model/src/moe_block.rs` e `engine/crates/model/tests/parity_s3b_moe.rs`, a fundação reusada (`qlinear.rs`, `precision.rs`, `harness_io/src/metrics.rs`), os dumps `~/.cache/llm-homelab/dumps/v2/P2` e `docs/tasks/TASK-002-artifacts/dumps/v2/{CAPTURE_MANIFEST.json,compare_S3b.json}`, e a referência `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py:1382-1475` + `$V/qwen3_next.py:327-353`, `$V/switch_layers.py` (`SwitchGLU`, `QuantizedSwitchLinear`, `_gather_sort`, `do_sort`) e `$V/activations.py:10` (`swiglu`), com `V=/Users/shibuka/Projetos/mtplx/.venv/lib/python3.13/site-packages/mlx_lm/models`, mais os headers Metal do venv (`mlx/include/mlx/backend/metal/kernels/quantized.h:486-500, 570-660`).

Não editei nenhum arquivo além deste relatório. Não usei git, não rodei `cargo clean`, não toquei `/Users/shibuka/Projetos/mtplx`. Todos os comandos que tocam o pack foram prefixados com `lockf -k /tmp/llmh-pack.lock` e `--release`.

---

## 1. Comandos de gate rodados por mim (e saídas)

### 1.1 Gate da fatia — **PASSOU**

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3b_moe -- --ignored --nocapture
```

Trechos (modo asserted `bf16_emu`; `rows=23` = prefill P2, `rows=1` = P2+decode):

```text
{"layer":0,"rel_l2":0.000059003132727287044,"max_abs":1.52587890625e-05,"cos":0.9999999982595228,"pass":true,"tensor":"moe_router_probs","tolerance":0.01}
{"layer":0,"matched_rows":17,"match_rate":0.7391,"divergent_rows":6,"max_divergent_gap_prob8_minus_prob9":0.0,"pass":true,"tensor":"moe_topk_idx"}
{"layer":0,"rel_l2":0.006563617679625375,"max_abs":0.0078125,"cos":0.9999785669543456,"pass":true,"tensor":"moe_out_forced","tolerance":0.01}
{"layer":3,"rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true,"tensor":"moe_router_probs","rows":23}
{"layer":3,"matched_rows":16,"match_rate":0.6957,"divergent_rows":7,"max_divergent_gap_prob8_minus_prob9":0.0,"pass":true,"tensor":"moe_topk_idx"}
{"layer":3,"rel_l2":0.009915556242954461,"max_abs":0.001953125,"cos":0.9999508453701663,"pass":true,"tensor":"moe_out_forced","tolerance":0.01}
{"layer":39,"rel_l2":0.0,"max_abs":0.0,"cos":0.9999999999999998,"pass":true,"tensor":"moe_router_probs","rows":23}
{"layer":39,"matched_rows":14,"match_rate":0.6087,"divergent_rows":9,"max_divergent_gap_prob8_minus_prob9":0.0,"pass":true,"tensor":"moe_topk_idx"}
{"layer":39,"rel_l2":0.007124727544759554,"max_abs":0.125,"cos":0.9999750038184548,"pass":true,"tensor":"moe_out_forced","tolerance":0.01}
{"layer":3,"rel_l2":0.009232028106819126,"max_abs":0.0009765625,"cos":0.9999574298954144,"pass":true,"tensor":"moe_out_forced","rows":1}   # decode
{"test":"parity_s3b_moe","compare_json":".../compare_S3b.json","pass":true}
test moe_parity_p2_layers_0_3_39 ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 1.75s
```

Efeito colateral esperado (mandado pela convenção da fatia): a execução regravou `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3b.json` com `"pass": true, "failures": []` e 96 entradas — mesmo conteúdo do worker, com os números acima.

### 1.2 `cd engine && cargo test --workspace` (sem `--ignored`) — **VERDE**

```text
CARGO_EXIT=0 · "test result: FAILED" → 0 ocorrências
harness-io 11 passed · tokenizer 16 passed (77.71s) · server 3 passed
model (lib) 39 passed; 0 failed; 5 ignored
parity_s3b_moe: 2 passed; 0 failed; 1 ignored  (só o teste que toca o pack é #[ignore])
sampler 7 passed · demais alvos ok · 8× doc-tests "0 passed; 0 failed"
```

Os dois warnings de build (`unused_parens`, em `real_forward.rs:251`/`:510`) são de arquivo de outra fatia, não alterados.

### 1.3 Ambiente

```text
pgrep -fl "ollama|llama-server|mtplx serve" → só o app Ollama ocioso (ollama ps: nenhum modelo carregado)
/tmp/llmh-pack.lock: livre antes de cada execução · lockf usado em todos os comandos com pack
```

---

## 2. Critérios de aceite (números medidos por mim, modo `Bf16Emu` = modo asserted)

| # | Critério (plano S3b) | Limite | Medido por mim | Status |
|---|---|---|---|---|
| 1 | `router_probs` — L0 / L3 / L39 prefill | `rel_l2 ≤ 1e-2` | **5.9003e-5 / 0.0 (bit-exato) / 0.0 (bit-exato)** | **ok** |
| 1b | `router_probs` no decode (extra) | `rel_l2 ≤ 1e-2` | 0.0 / 0.0 / 0.0 (bit-exato, 3/3) | **ok** |
| 2 | Conjunto top-8 = `topk_idx` em ≥ 99% das linhas | ≥ 99% | **17/23 (73,9%) · 16/23 (69,6%) · 14/23 (60,9%)**; decode 1/1 | **literal NÃO atingido — escape clause ok** (ver P2) |
| 2b | Linhas divergentes aceitas só com `gap prob8−prob9 < 1e-3` (listadas) | < 1e-3 | **todas as divergências com gap = 0.0** (empate exato bf16), 22 linhas listadas em `compare_S3b.json` | **ok** |
| 3 | `moe_out` com roteamento **forçado** por `topk_idx` | `rel_l2 ≤ 1e-2` | **L0 6.5636e-3 · L3 9.9156e-3 · L39 7.1247e-3** (prefill); decode 4.0087e-3 / 9.2320e-3 / 6.9542e-3 | **ok** (era o bloqueador: L3 1.0692e-2 → 9.9156e-3) |
| 4 | `moe_out` com roteamento próprio (linhas não ambíguas) | `rel_l2 ≤ 1e-2` | L0 6.6620e-3 (17) · **L3 9.9080e-3 (16)** · L39 6.6721e-3 (14) | **ok** (era 1.0811e-2) |
| 5 | Teacher-forcing total (índices **e** pesos da ref) — evidência | ≤ 1e-2 | L0 6.5636e-3 · L3 9.9156e-3 · L39 7.1247e-3 | ok |
| 6 | `moe_out` próprio no tensor completo | informativo | L3 prefill 8.82e-2 (f32) / 3.53e-2 (bf16) por causa das 7 linhas empatadas | informativo, previsto pelo plano |
| 7 | Tempo do teste | — | 1.75 s em release | ok |
| 8 | `cargo test --workspace` verde | — | 0 falhas | **ok** |

**Modo `F32` (informativo, não asserted, conforme a corrigenda do coordenador):** `moe_out_forced` L3 prefill 1.0946e-2 e `own_unambig` 1.0992e-2 continuam acima de 1e-2; L3 decode 1.2689e-2. O plano foi emendado pelo coordenador para aceitar o gate em `Bf16Emu` — os números F32 estão registrados no JSON, sem relaxar limiar algum.

---

## 3. Fidelidade à referência MTPLX (linha S3b da tabela da seção 3)

| Ponto da referência | Comportamento da referência | `moe_block.rs` | Status |
|---|---|---|---|
| `$V/qwen3_next.py:334-337` | `softmax(gate(x), axis=-1, precise=True)` sobre os 256 experts **antes** do top-k | `softmax_row` (`:66-78`) sobre 256, aplicado em `router_probs` (`:425-440`) | ok |
| `$V/qwen3_next.py:338-343` | `argpartition(kth=-k)[..., -k:]`, `scores/scores.sum()` (`norm_topk_prob=True`) | `select_topk` desc/empate→menor índice (`:83-98`); `normalize_weights_with` (`:107-138`) com soma e divisão arredondadas em bf16 | ok |
| `$V/switch_layers.py` + `$V/activations.py:10` | `SwiGLU.__call__(x_up, x_gate) = swiglu(gate, x) = nn.silu(gate) * x`, com `x_up` calculado **antes** de `x_gate` | `combine` (`:582-600`): `silu_at(gate) * up`, na mesma ordem | ok |
| `switch_layers.py:181` | `do_sort = indices.size >= 64` (P2: 23×8 = 184 → sorted) | `gather_forward` (`:196-210`): `sorted = total_pairs >= 64` | ok (ver P1) |
| `$V/qwen3_next.py:345-348`, `attention_math.py:39-45` | `shared = sigmoid(shared_expert_gate(x)) * shared_expert(x)` | `:624-641` | ok |
| `qwen4_exp.py:1467,1539-1543` | com `rows=23` (< `_MOE_PREFILL_COMBINE_MIN_ROWS=32`) e S=1 no decode, vale o caminho stock | teste compara o caminho stock — correto para P2 e P2+decode | ok |
| `qwen4_exp.py:1475` | `astype(x.dtype)` (bf16) | `round_scalar`/`rp` nas fronteiras (`:60-96`, `:440-641`) | ok |
| Manifesto/quantização | experts 4-bit g64 `[256,512,256]`/`[256,2048,64]`; roteador/shared 8-bit g64 (`gate [256,512]`, `shared_expert_gate [1,512]`) | `QLinear` infere bits do shape; `expect_dims` valida 8/4 e g64 (`:171-200`, `:735-750`) | ok |
| Causa-raiz MLX (`quantized.h:580-650`, `QuantizedBlockLoader<T>` com `dequantize<T,...>`) | no caminho **qmm** os pesos são desquantizados para `T`=**bf16** e gravados em threadgroup bf16; no **qmv** a desquantização é em float | `MoeLinear::forward_qmm` (`:218-263`) aplica bf16 em peso+x, acumula f32, faz store bf16 por partição split-K; `base.forward` (f32) para `rows < 13` e para os experts | ok — confirmado pelos meus probes (§4) |

Nenhum `+1` em norm (o bloco não tem norms), nenhum uso do campo `bits` do manifest, nenhum expert materializado inteiro, nenhum `RealEmbedLmHead::load`.

---

## 4. Probes independentes que rodei (fora do repo, sob `lockf`; nenhum toca o pack salvo o indicado)

1. **`silu` bf16** (sintético, MLX, 200k amostras): `nn.silu(bf16)` bate bit-a-bit em **81,6%** com `round_bf16(round_bf16(sigmoid(x)) * x)` (a escolha do Rust, `silu_at`) e em apenas **69,9%** com `round_bf16(sigmoid(x)*x)` (sigmoide fundida em f32). A escolha do worker é a mais fiel das duas.
2. **`gather_qmm` dos experts** (sintético, E=256, OUT=64, K=256, g64, 4-bit, com a mesmaforma de chamada do `SwitchGLU`: lhs `[S,1,1,K]`, `rhs_indices [S,8]`): em S=23 (equivalente a P2), S=1 e S=4, a emulação com pesos **f32** dá `rel_l2` 2.36e-3 / 2.42e-3 / 2.28e-3 contra o MLX, e com pesos **bf16** dá 2.89e-3 / 2.92e-3 / 2.78e-3 — o efeito bf16 vale ~2.5e-3. **Confirma** que o MLX usa pesos f32 nos experts nesta forma de chamada, exatamente o que `gather_forward` faz para P2.
3. **Roteador da camada 3 prefill** (numpy lendo o pack direto, read-only, dequant 8-bit g64 + bf16 nos pesos): `router_probs` com `rel_l2 = 1.645e-3` (split-K 64). O Rust, com a mesma matemática, entrega **0.0 (bit-exato)** contra o dump — ou seja, a emulação do `qmm` do roteador é mais fiel que a minha: reproduz 23×256 = 5.888 valores bf16 idênticos ao MLX. Consequência secundária: como os pesos normalizados pelos dois caminhos coincidem, `moe_out_forced` e `moe_out_forced_ref_weights` têm `rel_l2` idêntico a 16 dígitos (6.5636e-3 / 9.9156e-3 / 7.1247e-3) — os pesos normalizados do Rust_now coincidem com os do dump.
4. **Consequência de 3:** o ganho da rodada de correção (L3 1.0692e-2 → 9.9156e-3) veio de reproduzir melhor a aritmética do MLX, não de afrouxar Medida: os limiares no teste seguem exatos (`1e-2`, `1e-3`) e o teste não foi alterado para acomodar o número.

---

## 5. Checklist anti-trapaça

| Item | Status | Evidência |
|---|---|---|
| Gate rodado por mim, sob `lockf` e `--release` | ok | §1.1 — passou |
| Limiares exatos do plano (`1e-2`, gap `1e-3`) | ok | `parity_s3b_moe.rs:28-30`; nenhum relaxado; `failures` do JSON vazio |
| Teste que não testa nada / stub / valor hard-coded | ok | o teste abre `Pack::open` real, lê os dumps, roda `route`/`forward`/`forward_forced`/`forward_with_weights` e calcula `rel_l2`/`max_abs`/`cos` com `harness_io::metrics`; `pass` vem da comparação |
| Cópia da referência como saída | ok | `moe_out` é saída do Rust; `topk_idx`/`topk_probs` do dump entram só como roteamento forçado/verificação (`forward_forced` usa **nossas** probabilidades, `:481-497`; o caminho com pesos do dump é o `forward_with_weights`, informativo) |
| `#[ignore]` indevido | ok | 1 `#[ignore]` (linha 285), só no teste que toca o pack; `moe_open_reports_missing_tensors` e `router_helpers_follow_reference_contract` rodam no workspace |
| `unwrap` em caminho de erro de usuário | ok | `unwrap` apenas em `#[cfg(test)] mod tests` de `moe_block.rs` (l. 807-833); a biblioteca usa `bail!`/`with_context`/`?` |
| f32 materializado > 64 MB | ok | maior transitório: `terms [23,8,2048]` ≈ 1,5 MB; cada peso é dequantizado linha a linha (≤ 2048 f32 = 8 KB por linha); experts acessados por fatias de mmap (`linear_bytes`, `:766-806`) |
| Arquivos fora da lista editáveis alterados | ok | logs `docs/tasks/_logs/S3b-worker-*.log`: as únicas escritas no repo são `src/moe_block.rs`, `tests/parity_s3b_moe.rs` e `docs/tasks/_worker_reports/S3b.md` (mais probes em `/tmp`, removidos). `qlinear.rs`, `precision.rs`, `moe.rs`, `lib.rs` intactos |
| Dumps regravados para "bater" | ok | 539/539 arquivos do `CAPTURE_MANIFEST.json` conferem sha256 (mismatch = 0); os 30 arquivos MoE de P2 usados pelo teste têm mtime 02:56, anterior ao código (07:53) |
| Ollama / modelo concorrente / `cargo clean` | ok | `ollama ps` vazio; nenhum `cargo clean` nos logs do worker |

---

## 6. Problemas encontrados

| # | Sev. | Onde | Descrição / correção exigida |
|---|---|---|---|
| **P1** | **Média (latente, bloqueia fatias futuras)** | `engine/crates/model/src/moe_block.rs:196-210` (`gather_forward`) | A condição `qmm_rhs = total_pairs >= 16 && sorted && total_pairs / NUM_EXPERTS >= 4` **omite o requisito `M == 1`** do caminho `gather_qmm_rhs` do MLX (regra que o próprio worker cita no relatório). Com `top_k=8` e `E=256`, `B/E ≥ 4` exige `total_pairs ≥ 1024`, isto é, **S ≥ 128 tokens**: a partir daí o Rust passaria a arredondar os pesos dos experts para bf16 enquanto o MLX usa f32 (confirmado pelo meu probe §4.2; o efeito vale ~2,5e-3 em `rel_l2`). P2 (S=23 e S=1) não dispara o ramo — por isso o gate passa —, mas **P3 (S≈100–200 tokens) dispara**, e P3 é entrada da S3d/S4c/S5a. **Correção exigida antes de reutilizar o bloco em P3:** incluir `rows == 1 &&` na condição (ou eliminar o ramo, já que com `top_k=8` ele é inalcançável: `M==1` ⇒ `B=8 < 16`). |
| **P2** | Média (waiver do dono do plano) | critério 2 do plano S3b / `parity_s3b_moe.rs:186-215` | O critério literal "conjunto top-8 igual em ≥ 99% das linhas" **não é atingido**: 73,9% / 69,6% / 60,9% em prefill. O teste implementa a *escape clause* e ela cobre 100% das divergências: todas as 22 linhas divergentes têm `gap prob8−prob9 = 0.0` (empate **exato** em bf16 — 7/23 linhas da camada 3 têm `prob8 == prob9` bit a bit) e estão listadas em `compare_S3b.json`. Como as probabilidades empatadas são iguais, os pesos também são, e a escolha entre os dois experts não altera a saída de forma material. Leitura defensável (o plano diz "informativo se houver empate" no critério 4), reinscrito aqui para o dono do plano confirmar/waiver. Não é trapaça: não há `#[ignore]`, nem limiar afrouxado, nem dado forjado. |
| **P3** | Baixa (qualidade do artefato) | `parity_s3b_moe.rs:271/280, 350/360, 367/377, 390/397, 446, 484, 505/512, 524/530` | Em `compare_S3b.json` a chave `pass` é sobrecarregada: nas entradas geradas por `report()` sobrevive apenas o booleano (o rótulo `"prefill"`/`"decode"` é perdido pela chave duplicada no `json!`), e nas entradas `moe_out_own`/`moe_out_forced_per_row` sobrevive a string da fase sem booleano. Consequência: 68 entradas com `pass` booleano, 12 `prefill`, 12 `decode`, 4 `false`. A fase ainda é recuperável por `rows` (23 = prefill, 1 = decode). **Recomendação:** renomear para `"phase"` + `"pass"`. |
| **P4** | Baixa (latente, mesmo do P1) | `moe_block.rs:44-46` (`MLX_QMM_MIN_ROWS = 13`) | O limiar foi medido empiricamente em MLX 0.32.2/M3 Max (worker). Não consegui reproduzi-lo no meu probe sintético (minha emulação numpy não é bit-exata por causa da ordem de acumulação do kernel), mas a direção está confirmada pelo header Metal e pelo `router_probs` bit-exato em `rows=23`. Registrar a procedência no comentário já existe; manter sob observação se o MLX for atualizado. |
| **P5** | Informativo | `real_forward.rs:251`, `:510` | 2 warnings de build em arquivo de outra fatia; não alterados. |
| **P6** | Informativo | modo `f32` | L3 prefill `forced` 1.0946e-2 e `own_unambig` 1.0992e-2 acima de 1e-2; aceite coberto pelo `Bf16Emu` conforme a emenda do coordenador. |

O relatório do worker é honesto e corresponde ao que medi: mesmo gate, mesmos números, mesmos arquivos, nenhum limiar alterado.

---

## 7. Conclusão

A rodada de correção funcionou e por um motivo legítimo: ela passou a reproduzir as fronteiras bf16 do MLX nos pontos certos (qmm do roteador/shared com store split-K em bf16; f32 nos experts do `gather_qmm`; soma e normalização dos scores com arredondamento por adição). As evidências independentes sustentam isso: `router_probs` **bit-exato** contra o dump nas camadas 3 e 39 (prefill e decode), meus probes confirmando o silu e a escolha de precisão dos experts, e o ganho concentrado exatamente onde o critério falhava. Os limiares do plano estão intactos, os dumps conferem com o manifest, e só os dois arquivos da fatia foram escritos.

Restam duas questões não bloqueantes: o critério literal de top-8 ≥ 99% (coberto pela escape clause com empates exatos, todas as divergências listadas — registro para waiver do dono do plano) e o dispatch `gather_forward` sem o `M == 1` do MLX, que é inofensivo em P2 mas **precisa ser corrigido antes de usar este bloco com P3 (S ≥ 128 tokens) nas camadas seguintes**.

VERDICT: PASS
