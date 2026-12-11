# Juiz S3d — Camada 0 completa (composição)

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**

Fontes lidas: `docs/tasks/_judge_specs/COMMON.md`, plano `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (convenções ≈97-109, seção `### S3d` ≈288-311, linhas "Todas" + "S3c" da tabela da seção 3), `docs/tasks/_worker_specs/S3d.md` + `COMMON.md` (itens 1-10, inclusive a emenda "CAUSA RAIZ CONFIRMADA" de S3b), relatório `docs/tasks/_worker_reports/S3d.md`, o código `engine/crates/model/src/decoder.rs` e `engine/crates/model/tests/parity_s3d_layer0.rs`, as APIs reusadas (`hc.rs` S3a, `gdn.rs` S3c, `moe_block.rs` S3b, `precision.rs`/`qlinear.rs` S0, `harness_io/src/metrics.rs` S0), os dumps `~/.cache/llm-homelab/dumps/v2/{P1,P2}`, `docs/tasks/TASK-002-artifacts/dumps/v2/{CAPTURE_MANIFEST.json,compare_S3d.json}`, os compares das fatias de que depende (`compare_S3a/S3b/S3c.json`), e a referência `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py:6353-6387` (`DecoderLayer`), `:594-627`/`:1165-1177`/`:1300-1366` (`GatedResidual`, `_hyper_residual_write`), `:6563-6580` (`h = mx.tile(embed, (1,1,hc_count))`).

Não editei nenhum arquivo além deste relatório. Não usei git, não rodei `cargo clean`, não toquei `/Users/shibuka/Projetos/mtplx`. Todos os comandos que tocam o pack foram prefixados com `lockf -k /tmp/llmh-pack.lock` e `--release`.

---

## 1. Comandos de gate rodados por mim (e saídas)

### 1.1 Testes unitários da fatia (debug, sem pack) — **VERDE**

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test -p model --lib decoder::
```

```text
running 2 tests
test decoder::tests::decoder_input_validation_checks_rows_and_flat_width ... ok
test decoder::tests::tile_embed_repeats_each_row_consecutively ... ok
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 44 filtered out
```

### 1.2 Gate real S3d (pack + `--release` + lock) — **PASSOU**

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3d_layer0 -- --ignored --nocapture
```

```text
{"test":"S3d_P2_bf16_emu","tensor":"layer_00_prefill_layer_out","rel_l2":0.009008398316103413,"max_abs":0.01171875,"cos":0.9999595265518205,"pass":true}
{"test":"S3d_P1_bf16_emu","tensor":"layer_00_out_v1","rel_l2":0.0058526133925554304,"max_abs":0.005859375,"cos":0.9999833951280399,"pass":true}
{"test":"S3d_P2_f32","tensor":"layer_00_prefill_layer_out","rel_l2":0.007837402831634071,"max_abs":0.011438250541687012,"cos":0.9999694574269129,"pass":true}
{"test":"S3d_P1_f32","tensor":"layer_00_out_v1","rel_l2":0.0062510316012220355,"max_abs":0.010807037353515625,"cos":0.99998452965207785,"pass":true}
{"comparisons":4,"elapsed_seconds":0.377712167,"failures":0,"output":".../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3d.json","pass":true,"test":"S3d"}
test parity_s3d_layer0_p2_teacher_forced_and_p1_from_embed ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.38s
```

Reprodução **bit a bit** dos números do relatório do worker (mesmo `rel_l2`, `max_abs` e `cos` nos 4 casos) e do `compare_S3d.json` regravado pela minha execução (`pass: true`, `failures: []`, 4 resultados, `rel_l2_limit: 0.01`). P2 usa S=23 (≥16 tokens, atende à C1), P1 usa S=1 (`[9419]`, verificado pelo `ensure!(p1_ids == [9419])` do próprio teste).

### 1.3 `cd engine && cargo test --workspace` (sem `--ignored`) — **VERDE**

```text
CARGO_EXIT=0 · "test result: ok" × 28 · "test result: FAILED" → 0 ocorrências
stack total: 98 passed; 0 failed; 18 ignored
model (lib) 41 passed; 0 failed; 5 ignored
parity_s3d_layer0: 0 passed; 0 failed; 1 ignored  (só o teste real de pack é #[ignore])
sampler 16 passed (79.5s em debug) · parity_s3b_moe 2 passed; 1 ignored
parity_s4a_ple 1 passed; 1 ignored · s0_foundation 5 passed; 1 ignored
server lib 3 passed · harness-io 11 passed · loader 1 passed; 2 ignored · doc-tests ok
```

### 1.4 Ambiente

```text
pgrep -fl "ollama|llama-server|mtplx serve" → só o app Ollama ocioso (ollama ps: nenhum modelo carregado; 93% de RAM livre)
/tmp/llmh-pack.lock livre antes de cada execução · lockf -k usado em todos os comandos com pack
```

### 1.5 Verificação independente da composição (fora do Rust, só dumps + numpy)

Rodei no venv do MTPLX (read-only) a reconstrução da cadeia da referência **a partir dos próprios dumps da camada 0**, sem tocar no Rust:

```text
P1: v1 embed_out == v2 P1 global_prefill_embed_out (bit-exato, max_abs=0)
P1: v1 layer_00_out.npy == v2 P2 layer_00_prefill_layer_out.npy (bit-exato, max_abs=0)
P2: gdn_in == hc_attn_mixed (bit-exato) · moe_in == hc_mlp_mixed (bit-exato) · hc_attn_in == layer_in (bit-exato)
P2: write1(layer_in, gdn_out, inject_attn) vs hc_mlp_in          → rel_l2 = 2.333e-03
P2: write2(hc_mlp_in, moe_out, inject_mlp) vs layer_out          → rel_l2 = 2.178e-03
P2: cadeia composta write2(write1(...)) vs layer_out            → rel_l2 = 2.455e-03, cos = 0.999997614
P2+decode (S=1): cadeia composta vs layer_out                   → rel_l2 = 2.231e-03, cos = 0.999997603
todos os tensores de P2/P1 inspecionados são exatamente representáveis em bf16 (low 16 bits = 0)
```

Conclusão dessa probe: a **ordem e os pontos de fronteira** usados pelo `decoder.rs` (`read attn → GDN → write → read mlp → MoE → write`) são exatamente os do `DecoderLayer.__call__` da referência, e o piso de erro imposto pelo arredondamento bf16 da própria referência é ~2,2–2,5e-3.

---

## 2. Fidelidade à referência (pontos da seção 3)

| Ponto do plano | Referência | Rust | Situação |
|---|---|---|---|
| `DecoderLayer` sem PLE/QSA | `qwen4_exp.py:6369-6387` (`ple` só se `layer_idx in args.ple_layer_ids`; `is_linear`) | `decoder.rs:52-61` (`ensure!` em `layer_types` + PLE, `bail!` implícito) | ok |
| Ordem read→block→write→read→block→write | `:6378-6385` | `decoder.rs:129-161` | ok |
| Write sobre o `hyper` **não normalizado** | `_hyper_residual_write:594-627` | `decoder.rs:137/154` → `hc_write` (`hc.rs:291-341`) | ok |
| `pending=(block_out, inject)` do write passa a ser a entrada do read do MLP | `:6377-6381` | `hc_write` antes de `hc_read(mlp_hc)` (`decoder.rs:137-146`) | ok |
| `h = mx.tile(embed(ids), (1,1,hc_count))` = `[e,e,e,e]` | `:6576` | `tile_embed` (`decoder.rs:166-187`) + teste unitário | ok |
| Stream em bf16 nas fronteiras | dumps bf16-exatos (§1.5) | `rp()` nas 7 fronteiras (`decoder.rs:127-161`) | ok |
| Norm do pack já vem +1 (não somar 1) | E5 do plano | `hc.rs:203-220` lê o peso cru do pack | ok |
| Camada com PLE é a interna 1 (`ple_layer_ids=[2]` 1-based) | `:124-177` | `decoder.rs:56-61` + teste (`parity_s3d_layer0.rs:98-105`) | ok |

---

## 3. Critérios de aceite, um a um (números medidos por mim)

| # | Critério do plano | Limite | Medido (juiz) | Veredicto |
|---|---|---|---|---|
| 1 | Gate da fatia (`lockf … cargo test --release -p model --test parity_s3d_layer0 -- --ignored --nocapture`) | passa | `1 passed; 0 failed`, exit 0 | **ok** |
| 2 | `cd engine && cargo test --workspace` verde sem `--ignored` | verde | `CARGO_EXIT=0`, 98 passed / 0 failed | **ok** |
| 3 | P2 camada 0 teacher-forced (`layer_in[0]` → `layer_out[0]`) `rel_l2 ≤ 1e-2` | ≤ 1e-2 | Bf16Emu **9.0084e-3** (`max_abs` 1.172e-2, `cos` 0.9999595); F32 **7.8374e-3** | **ok** |
| 4 | P1 a partir de `tile(embed)` vs `layer_00_out.npy` v1 `rel_l2 ≤ 1e-2` | ≤ 1e-2 | Bf16Emu **5.8526e-3** (`max_abs` 5.859e-3, `cos` 0.9999834); F32 **6.2510e-3** | **ok** |
| 5 | Reportar os dois modos de `Precision` | 2 modos | 4 comparações (`S3d_{P2,P1}_{bf16_emu,f32}`), `ensure!(reports.len()==4)` | **ok** |
| 6 | Linha JSON `{"test","tensor","rel_l2","max_abs","cos","pass"}` por comparação + `compare_S3d.json` | convenção | `ParityReport` (`metrics.rs`) serializa os 6 campos; gravado em `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3d.json` com `pass:true`,`failures:[]` | **ok** |
| 7 | `bail!` nas camadas que não são GDN sem PLE | rejeita 1 e 3 | camada 1 → erro contém "PLE"; camada 3 → erro contém "only GDN" (asserções reais em `parity_s3d_layer0.rs:96-106`) | **ok** |
| 8 | Não implementar PLE/QSA nesta fatia | — | `decoder.rs` só tem `LayerState::Gdn`; `ple.rs`/`qsa.rs` intactos (mtimes de outras fatias) | **ok** |
| 9 | Reusar as APIs de S3a/S3b/S3c sem reimplementar | — | `hc_read/hc_write`, `GdnWeights::forward`, `MoeWeights::open_with_precision/forward` | **ok** |

**Todos os critérios de aceite numéricos foram atingidos**, com margem de ~10% no caso mais apertado (critério 3 em Bf16Emu).

---

## 4. Caça a trapaças — o que verifiquei

| Suspeita | Resultado |
|---|---|
| Teste que não testa nada / `assert!(true)` | Não. O teste lê 3 dumps `.npy` reais, valida shapes, roda `forward` duas vezes por modo e compara com `rel_l2` (`metrics.rs:11-31`, fórmula `‖ref−cand‖/‖ref‖` em f64, igual à do `compare_logits_activations.py:127`) |
| Limiar relaxado | Não. `REL_L2_LIMIT = 1e-2` (`parity_s3d_layer0.rs:12`), igual ao do plano; nada de 2e-2/5e-2 |
| Stub que finge passar | Não. `gdn.rs`, `moe_block.rs`, `hc.rs` são implementações checadas por juiz em S3a/S3b/S3c; `forward_stub.rs` e `model40.rs` continuam stubs intactos |
| `#[ignore]` indevido | Só o teste de pack (`parity_s3d_layer0.rs:86`), que é a convenção do plano; os 2 testes unitários de `decoder.rs` rodam sem ignore |
| Valores hard-coded | Nenhum em `decoder.rs`; o teste só usa constantes de caminho e o limite do plano |
| Cópia da ref como saída | Não: `rel_l2` 5.9e-3…9.0e-3 e `cos` < 1 em todos os casos; se copiasse a referência daria 0.0/1.0 |
| `+1` em pesos de norm | Não: `load_bf16_vector` (`hc.rs:203`) lê o BF16 cru do pack |
| `RealEmbedLmHead::load` | Não usado (só em `real_forward.rs`, legado, não tocado) |
| f32 materializado > 64 MB | Não: `decoder.rs` só faz `h.to_vec()` (77 KB em S=23); os pesos ficam em mmap (`DenseBf16`/`QLinear`) |
| Arquivos fora da lista editável | Não. `find -newermt` pós-08:42 (início do worker) mostra apenas `decoder.rs`, `tests/parity_s3d_layer0.rs`, `dumps/v2/compare_S3d.json` e o relatório do worker; `gdn.rs`/`hc.rs`/`moe_block.rs`/`qsa.rs`/`precision.rs`/`metrics.rs` com mtimes anteriores |
| Dumps fora do repo / manifest corrompido | Os `.npy` ficam em `~/.cache/llm-homelab/dumps/v2`; no repo só o JSON de comparação, como manda a convenção |
| Estado vazando entre P2 e P1 | `LayerState::gdn()` novo por caso (`parity_s3d_layer0.rs:113/124`); GDN recomeça do zero em cada um |
| Rodei Ollama/llama-server | Não; só o app Ollama ocioso, já presente antes da sessão |

---

## 5. Problemas encontrados

| # | Sev. | Onde | Descrição / correção exigida |
|---|---|---|---|
| **P1** | **Baixa (latente, afeta S4c/S5a, não a S3d)** | `engine/crates/model/tests/parity_s3d_layer0.rs:12` + medição do critério 3 | A margem é apertada: Bf16Emu **9.008e-3** contra o limite **1e-2** (~10% de folga). O piso da própria referência é 2,2–2,5e-3 (§1.5), ou seja, ~6,5e-3 vêm da deriva dos blocos constituintes já visível nos compares aprovados: S3a `write` 4.96e-3, S3c `gdn_out` 6.01e-3, S3b `moe_out` 6.56e-3/7.12e-3 (camadas 0/3). Em cadeia os erros se compensam parcialmente (RSS ingênuo daria ~12,5e-3), mas **S4c e S5a precisam monitorar `rel_l2` por camada**: teacher-forced por camada mantém a entrada fixa, então cada camada deve ficar nessa mesma faixa; se a deriva se acumular acima de 1e-2, a correção é refinar as fronteiras bf16 (não mexer no limite). Nenhuma ação exigida em S3d. |
| **P2** | Baixa (informativo) | `engine/crates/model/src/decoder.rs:126-127` | Em `Bf16Emu` o `rp` de entrada é aplicado ao `h` recebido. Nos dois casos do gate os dumps já são bf16-exatos, então é no-op; a fronteira é correta e necessária para o caminho P3/40 camadas. Nada a corrigir. |
| **P3** | Baixa (cobertura opcional) | `parity_s3d_layer0.rs` | O gate não exercita o **P2+decode no nível da camada** (existem `layer_00_decode_layer_in/out` em `~/.cache/llm-homelab/dumps/v2/P2`), só prefill + P1. O aceite do plano não pede esse caso e a S3c já prova o estado do GDN; minha probe §1.5 mostra que a cadeia de decode fecha com o mesmo piso (~2,2e-3). **Recomendação** para S4c/S5a: adicionar o caso decode por camada (custo ~0, reusa o mesmo `forward` com o estado carregado). |
| **P4** | Informativo | warnings de build | Os 2 warnings (`unused_parens` em `real_forward.rs:251/510`, `unused variable groups` em `real_forward.rs:748`) são de arquivo de outra fatia e não foram alterados. |

Nenhuma trapaça, nenhum `#[ignore]` indevido, nenhum limiar alterado, nenhum arquivo fora da lista. O relatório do worker é honesto e corresponde ao que medi: mesmo gate, mesmos números, mesmos arquivos.

---

## 6. Conclusão

A fatia S3d faz exatamente o que o plano pede: compõe `read attn → GDN → write → read MLP → MoE → write` reusando as APIs já aprovadas de S3a/S3b/S3c, rejeita PLE e QSA com `bail!`, implementa `tile(embed)` (`[e,e,e,e]`), e reporta os dois modos de `Precision` nas fronteiras bf16 em que a referência materializa. O gate real passou **reproduzido por mim**, `cargo test --workspace` está verde sem `--ignored`, e a verificação independente da cadeia a partir dos dumps confirma que a ordem e os pontos de fronteira são os do `DecoderLayer` de `qwen4_exp.py:6369-6387`. Os quatro `rel_l2` ficam entre 5.9e-3 e 9.0e-3, todos abaixo de 1e-2, com o piso da própria referência em ~2,4e-3.

Restam apenas recomendações não bloqueantes: a margem de ~10% no caso mais apertado (a observar em S4c/S5a) e a cobertura opcional do decode por camada.

VERDICT: PASS
