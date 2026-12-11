# Juiz S3b — Bloco MoE

**Modelo juiz: opencode/deepseek-v4.1-flash-free**

Fontes lidas: plano `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (convenções ≈97-109, seção `### S3b`, linha S3b da tabela da seção 3), `docs/tasks/_worker_specs/S3b.md` + `COMMON.md`, relatório `docs/tasks/_worker_reports/S3b.md`, código `engine/crates/model/src/moe_block.rs`, `engine/crates/model/tests/parity_s3b_moe.rs`, fundação reusada (`engine/crates/model/src/{qlinear.rs,precision.rs}`), dumps `~/.cache/llm-homelab/dumps/v2/P2` + `docs/tasks/TASK-002-artifacts/dumps/v2/{CAPTURE_MANIFEST.json,compare_S3b.json}`, e a referência `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py` (`:1382-1475`, `:1500-1536`) + `$V/qwen3_next.py:327-353` e `$V/switch_layers.py` (`V=/Users/shibuka/Projetos/mtplx/.venv/lib/python3.13/site-packages/mlx_lm/models`).

## 1. Comandos de gate rodados por mim (e saídas)

### 1.1 Gate da fatia — **FALHOU**

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3b_moe -- --ignored --nocapture
```

Trechos relevantes da saída (modo asserted, `bf16_emu`; os números batem com os do worker):

```text
{"layer":0,"pass":"prefill","tensor":"moe_router_probs","rel_l2":0.006222,"pass":true}
{"layer":0,"pass":"prefill","tensor":"moe_out_forced","rel_l2":0.007151,"pass":true}
{"layer":3,"pass":"prefill","tensor":"moe_router_probs","rel_l2":0.006123,"pass":true}
{"layer":3,"pass":"prefill","tensor":"moe_out_forced","rel_l2":0.010692,"max_abs":0.003906,"pass":false}
{"layer":3,"pass":"prefill","tensor":"moe_out_own_unambiguous_rows","rows":16,"rel_l2":0.010811,"pass":false}
{"layer":39,"pass":"prefill","tensor":"moe_out_forced","rel_l2":0.007705,"pass":true}
...
thread 'moe_parity_p2_layers_0_3_39' panicked at crates/model/tests/parity_s3b_moe.rs:539:5:
S3b MoE parity failed:
layer 3 prefill (bf16_emu): moe_out (forçado) rel_l2=0.010692 > 0.01
layer 3 prefill (bf16_emu): moe_out próprio nas 16 linhas não ambíguas rel_l2=0.010811 > 0.01
test result: FAILED. 0 passed; 1 failed; 0 ignored; ... finished in 1.71s
```

Efeito colateral esperado (mandado pela convenção da fatia): a execução regravou `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3b.json` com os mesmos valores (`"pass": false`, `failures` idênticas às do worker).

### 1.2 `cd engine && cargo test --workspace` (sem `--ignored`)

```text
CARGO_EXIT=0
16 passed; 0 failed (sampler) · 38 passed; 0 failed; 5 ignored (model lib)
11 / 7 / 5 / 3 / 2 / 1 passed nos demais alvos · 8× "0 passed" (doc-tests)
parity_s3b_moe: 2 passed; 1 ignored · 0 failed
```

Verde. Os `#[ignore]` são testes reais que tocam o pack (fora do gate sem `--ignored`).

### 1.3 Unitários do MoE (sem pack)

```text
$ cargo test --release -p model --lib moe_block
7 passed; 0 failed; 0 ignored (softmax_topk, tie-break, normalização, erros de shape, silu)
$ cargo test --release -p model --test parity_s3b_moe
2 passed; 1 ignored (moe_open_reports_missing_tensors, router_helpers_follow_reference_contract)
```

### 1.4 Anti-trapaça: integridade dos dumps

```text
30/30 arquivos MoE de P2 (camadas 0/3/39, prefill+decode) conferem sha256 com CAPTURE_MANIFEST.json → mismatched=0
P2/ids.npy: shape [23] (≥16, como o plano exige) · mtime dos dumps 02:56 < código 05:32/05:45
```

### 1.5 Sondagem independente da causa-raiz (numpy, fora do repo)

Reimplementei o bloco em numpy lendo o pack diretamente (dequant manual 4/8-bit, `softmax`, `silu`, shared) e usei os **índices e pesos da própria referência** (`moe_topk_idx`/`moe_topk_probs`), camada 3 prefill:

```text
variant=f32   rel_l2=9.1798e-03  max_abs=2.099e-03
variant=bf16  rel_l2=9.2558e-03  max_abs=2.075e-03   (pesos dequantizados arredondados para bf16)
```

Conclusão: com a matemática e os pesos da referência, o piso de uma cadeia escalar fica em ~9,2e-3 (≈92% do limiar). O `forced_ref_weights` do Rust (índices **e** pesos da ref) mede 9,825e-3 e passa; o critério do plano usa o **nosso** roteador sobre os índices da ref (`topk_probs` nosso difere 5,16e-3 da ref), e isso empurra para 1,0692e-2. Não é erro de fórmula, mas também não há folga para `PASS` no critério escrito.

## 2. Critérios de aceite (números medidos por mim, `bf16_emu`)

| # | Critério (plano S3b) | Limite | Medido | Status |
|---|---|---|---|---|
| 1 | `router_probs` — camadas 0 / 3 / 39 (prefill) | `rel_l2 ≤ 1e-2` | 6.222e-3 / 6.123e-3 / 6.821e-3 | **ok** |
| 1b | `router_probs` no decode (0/3/39) | `rel_l2 ≤ 1e-2` | 0.0 (bit-exato, 3/3) | **ok** |
| 2 | Conjunto top-8 igual ao `topk_idx` em ≥ 99% das linhas | ≥ 99% | 17/23 (73.9%), 16/23 (69.6%), 15/23 (65.2%) | **critério literal não atingido**; escape clause ok (todas as divergências com gap `prob8−prob9 = 0.0 < 1e-3`, listadas em `compare_S3b.json`) |
| 3 | `moe_out` com roteamento **forçado** pelos índices da ref | `rel_l2 ≤ 1e-2` | **camada 3: 1.0692e-2 ❌**; camada 0: 7.151e-3 ✅; camada 39: 7.705e-3 ✅ | **FALHA na camada 3 prefill** |
| 3b | Decode (`P2+decode`, extra ao plano) — mesmo critério | `rel_l2 ≤ 1e-2` | 4.003e-3 / 8.943e-3 / 7.629e-3 (0/3/39) | ok |
| 4 | `moe_out` com roteamento próprio (linhas não ambíguas) | `rel_l2 ≤ 1e-2` | camada 0: 7.280e-3 ✅; **camada 3: 1.0809e-2 ❌**; camada 39: 7.129e-3 ✅; decode 4.003e-3/8.943e-3/7.629e-3 ✅ | **FALHA na camada 3 prefill** |
| 5 | (evidência, não é o critério) teacher-forcing total: índices **e** pesos da ref | ≤ 1e-2 | 6.641e-3 / 9.825e-3 / 7.399e-3 (0/3/39) | ok — mostra que a fórmula/dequant conferem |
| 6 | Roteamento próprio no tensor completo (informativo quando há empates) | informativo | camada 3 prefill 11.5e-2 (7 linhas empatadas com gap 0.0) | informativo, previsto pelo plano |

O modo `f32` puro (registrado no JSON, não asserted) é ainda pior na camada 3 prefill: `forced` 1.0946e-2 e `own` 1.099e-2. Ou seja, o problema não depende de `Precision`.

## 3. Fidelidade à referência MTPLX (linha S3b da tabela da seção 3)

| Ponto da referência | Comportamento da referência | `moe_block.rs` | Status |
|---|---|---|---|
| `$V/qwen3_next.py:334-337` | `softmax(gate(x), axis=-1, precise=True)` sobre **256** experts **antes** do top-k | `softmax_row` sobre 256 (`:66-78`, `:231-244`) | ok |
| `$V/qwen3_next.py:338-343` | `argpartition(kth=-k)[..., -k:]`, `scores/Σscores` (`norm_topk_prob=True`, default `qwen4_exp.py:110`) | `select_topk` desc/empate→menor índice (`:83-98`); `normalize_weights_with` (`:107-138`) | ok (ordem própria difere da `argpartition`, mas a soma ponderada não depende da ordem; a soma dos pesos segue a ordem forçada do dump) |
| `$V/switch_layers.py` (SwitchGLU) | `down(silu(gate(x)) · up(x))` | `combine` (`:349-399`) | ok |
| `$V/qwen3_next.py:345-348` / `attention_math.py:39-45` | `sigmoid(shared_expert_gate(x)) · shared_expert(x)` | `:405-429` | ok |
| Manifesto/quantização | experts 4-bit g64 (`[256,512,256]`/`[256,2048,64]`), router e shared 8-bit g64 (`gate [256,512]`, `shared_expert_gate [1,512]`) | `QLinear` infere bits do shape; `open` valida 8/4 e g64 (`:171-200`) | ok |
| `qwen4_exp.py:1467,1539-1543` | com `rows=23` (< `_MOE_PREFILL_COMBINE_MIN_ROWS=32`) o forward cai no `super().__call__` stock, não no combine fundido | o teste compara contra o caminho stock — correto para P2 | ok |
| `qwen4_exp.py:1475` | `return ...astype(x.dtype)` (bf16) | emulação bf16 nas fronteiras (`round_scalar`/`rp`) | ok (ver P3) |

Nenhum `+1` em norm, nenhum uso do campo `bits` do manifest, nenhum expert materializado inteiro.

## 4. Checklist anti-trapaça

| Item | Status | Evidência |
|---|---|---|
| Gate rodado pelo juiz, sob `lockf` e `--release` | ok (executado) | §1.1 — **falhou** |
| Limiares exatos do plano (`1e-2`, gap `1e-3`) | ok | `parity_s3b_moe.rs:28-30`; nenhum relaxado |
| Teste que não testa nada / stub / valor hard-coded | ok | o teste abre `Pack`, lê dumps, roda forward real e calcula `rel_l2`; `pass` vem da comparação (`:457-462`, `:502-506`) |
| `#[ignore]` indevido | ok | 1 `#[ignore]`, só no teste que toca o pack (`:276`); 7 unitários + 2 testes sem pack rodam no workspace |
| Cópia da referência como saída | ok | `moe_out` é saída do Rust; `topk_probs`/`topk_idx` da ref são só entrada/verificação |
| f32 materializado > 64 MB | ok | maior transitório `[23,2048]` ≈ 188 KB (`:347-377`); `QLinear` dequantiza linha a linha (`qlinear.rs:271-289`) |
| `RealEmbedLmHead::load` | ok | grep negativo em `moe_block.rs`/teste |
| Arquivos fora da lista editados | ok | mtimes: `moe_block.rs` 05:45, `parity_s3b_moe.rs` 05:32, `compare_S3b.json` 05:46/05:54 (artefato); `moe.rs` toy e `lib.rs` intocados |
| Dumps regravados para "bater" | ok | 30/30 sha256 conferem; mtime 02:56, anterior ao código |
| `cargo clean` / pack em escrita / Ollama | ok | nenhum; só leitura do pack sob lock |

## 5. Problemas encontrados

| # | Sev. | Onde | Descrição / correção exigida |
|---|---|---|---|
| **P1** | **Alta (bloqueante)** | aceite S3b; `engine/crates/model/tests/parity_s3b_moe.rs:457-462` (forçado) e `:502-506` (próprio) | **O gate da fatia falha**: camada 3 / P2 prefill, `moe_out` forçado `rel_l2 = 1.0692e-2 > 1e-2` (6,9% acima) e próprio nas linhas não ambíguas `1.0809e-2 > 1e-2`. O teste está correto (não relaxou nada); o aceite escrito não foi atingido. **Correção exigida (sem mexer no limiar):** reduzir o erro do bloco. A causa está medida: o piso da cadeia escalar com os pesos da referência é ~9,2e-3 (sondagem §1.5; Rust `forced_ref_weights` 9,825e-3) e o desvio do nosso roteador (`topk_probs` 5,16e-3) leva a 10,7e-3. Opções: (a) alinhar a aritmética dos matmuls quantizados ao `gather_qmm` do MLX (ex.: dequant em bf16 + ordem/acumulação do kernel) — arquivo `qlinear.rs` é da S0/S8, exige coordenação e nova medição; (b) escalar ao dono do plano para **emenda explícita** do limiar (~1,2e-2) com esta evidência — um worker/juiz não pode relaxar o limiar por conta própria; (c) o "teacher-forcing total" (9,825e-3) é evidência útil, mas **não** satisfaz o critério escrito. |
| **P2** | Média | `parity_s3b_moe.rs:322-375` | O critério "top-8 igual em ≥ 99% das linhas" não é atingido literalmente (65,2–73,9%). O teste implementa apenas a escape clause (toda divergência com gap `prob8−prob9 < 1e-3`; aqui todas = 0.0, listadas no JSON), o que é uma leitura defensável do plano, mas a primeira frase do critério fica sem atendimento. **Exigido:** confirmação/waiver do dono do plano para a leitura "escape clause prevalece"; registrar a taxa medida. |
| P3 | Baixa (qualidade) | `moe_block.rs:60-64` (`silu_at`), `:226-244`, `:318-431` | A emulação bf16 das fronteiras é empiricamente ajustada e não derivada do grafo de ops do MLX; em particular arredondar o `sigmoid` para bf16 antes do produto é uma escolha de fidelidade discutível (o `mlx.nn.silu` é `x * mx.sigmoid(x)` compilado). Não é trapaça (não há valor hard-coded nem limiar afrouxado) e não muda o veredito, mas piora levemente o `forced_ref_weights` (9,825e-3) frente à cadeia f32 pura (9,18e-3 na sondagem). **Recomendação:** documentar a justificativa e reavaliar após o alinhamento do `QLinear`. |
| P4 | Informativo | `engine/crates/model/src/{real_forward.rs,qsa.rs}` | 3 warnings de build (`unused_parens`, `unused variable`) em arquivos de outras fatias; não alterados. |
| P5 | Informativo | `compare_S3b.json` | `moe_out` próprio no tensor completo chega a 11,5% na camada 3 prefill por causa das 7 linhas empatadas (gap 0.0); o plano declara isso informativo quando há empate. |

O relatório do worker é **honesto**: ele mesmo declara o gate vermelho, não relaxa limiares e isola a causa. A trapaça não é o problema; o aceite é que não foi cumprido.

## 6. Conclusão

O código é fiel à fórmula da referência (softmax preciso sobre 256, top-8, renormalização, GLU, shared com gate sigmoidal, shapes/bits corretos), não materializa experts, não usa `+1`, não toca arquivos alheios e os dumps conferem com o manifest. Porém **o gate da fatia falha** e **dois critérios de aceite não são atingidos** na camada 3 / P2 prefill (`moe_out` forçado 1.0692e-2 e próprio 1.0809e-2, ambos > 1e-2), além de o critério literal de top-8 ≥ 99% não ser alcançado. Pela regra do juiz ("FAIL se qualquer gate falhar ou qualquer aceite não for atingido"), o veredito é FAIL. A correção exige alinhamento do matmul quantizado ao kernel do MLX (fora do escopo editável desta fatia, coordenar com S0/S8) ou emenda explícita do limiar pelo dono do plano; o `teacher-forcing` total que passa (9,825e-3) não substitui o critério escrito.

VERDICT: FAIL
