# Juiz S4c — Camadas 0–4 (GDN, PLE+GDN, GDN, QSA, GDN)

**Modelo juiz: nvidia/stepfun-ai/step-5-preview**

Raiz: `/Users/shibuka/Projetos/llm-homelab`
Lidos: plano (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` — convenções §97-107, seção "### S4c" §369-386, riscos R9, tabela §3), specs (`docs/tasks/_worker_specs/S4c.md` + `COMMON.md`), relatório do worker (`docs/tasks/_worker_reports/S4c.md`), veredictos anteriores das fatias de que depende (`_judge_reports/S3b.md`, `S4b.md`), código (`engine/crates/model/src/{decoder.rs,model40.rs}`, `engine/crates/model/tests/parity_s4c_layers04.rs`), `compare_S4c.json`, log `docs/tasks/_logs/S4c-worker-092705.log` (1.387 eventos, 59 `edit`/15 `write`) e a referência MTPLX (`/tmp/mtplx-clean-v2/mtplx`, read-only; venv em `/Users/shibuka/Projetos/mtplx/.venv`).

---

## 1. Comandos de gate rodados por mim (com saídas)

### 1.1 Gate de paridade (pack + `--release` + lock)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4c_layers04 -- --ignored --nocapture
```

Cauda (11 linhas de gate, todas `pass:true`, mais 6 informacionais — reproduzi os mesmos números do worker):

```text
{"test":"S4c.P2.teacher_forced.layer_00.Bf16Emu.moe_ref_indices","tensor":"layer_00_prefill_layer_out","rel_l2":0.00796443395495732,"max_abs":0.01171875,"cos":0.9999684032697073,"pass":true}
{"test":"S4c.P2.teacher_forced.layer_01.Bf16Emu.moe_ref_indices","tensor":"layer_01_prefill_layer_out","rel_l2":0.0032373586014334097,"max_abs":0.0078125,"cos":0.9999947597866865,"pass":true}
{"test":"S4c.P2.teacher_forced.layer_02.Bf16Emu.moe_ref_indices","tensor":"layer_02_prefill_layer_out","rel_l2":0.0038436330461944406,"max_abs":0.0078125,"cos":0.9999926286817895,"pass":true}
{"test":"S4c.P2.teacher_forced.layer_03.Bf16Emu.moe_ref_indices","tensor":"layer_03_prefill_layer_out","rel_l2":0.003659139375522728,"max_abs":0.005859375,"cos":0.9999933330474384,"pass":true}
{"test":"S4c.P2.teacher_forced.layer_04.Bf16Emu.moe_ref_indices","tensor":"layer_04_prefill_layer_out","rel_l2":0.006982117248436681,"max_abs":0.0234375,"cos":0.9999756316960847,"pass":true}
{"test":"S4c.P2.free_running_activations.Bf16Emu.moe_ref_indices","tensor":"layer_04_prefill_layer_out","rel_l2":0.010136539780230467,"max_abs":0.0234375,"cos":0.9999493706969518,"pass":true}
{"test":"S4c.P1.free_running.layer_00.Bf16Emu.own_routing","tensor":"layer_00_out_v1","rel_l2":0.0058526133925554304,...,"pass":true}
{"test":"S4c.P1.free_running.layer_04.Bf16Emu.own_routing","tensor":"layer_04_out_v1","rel_l2":0.00831191954993695,"max_abs":0.015625,"cos":0.9999657913765436,"pass":true}
{"comparisons":11,"elapsed_seconds":3.202002,...,"own_routing_informational_failures":2,"pass":true,"test":"S4c"}
test parity_s4c_layers_0_through_4 ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.21s
```

### 1.2 Workspace (sem `--ignored`)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

```text
model (lib):            test result: ok. 43 passed; 0 failed; 5 ignored
harness-io:             test result: ok. 11 passed; 0 failed; 0 ignored
loader (lib):           test result: ok. 1 passed; 0 failed; 2 ignored
parity_s4c_layers04:    test result: ok. 0 passed; 0 failed; 1 ignored   (o teste real de pack)
sampler: 16 passed; server lib: 3 passed; api_mock: 7 passed; thinking_mock: 9 passed
...nenhum "FAILED", nenhum "failures:"; exit code 0; Doc-tests ok
```

### 1.3 Unidades da fatia (sem `#[ignore]`, dentro do workspace)

```bash
cargo test -p model --lib
```

```text
test decoder::tests::tile_embed_repeats_each_row_consecutively ... ok
test decoder::tests::decoder_input_validation_checks_rows_and_flat_width ... ok
test decoder::tests::mlx_topk_order_selects_higher_indices_at_a_tied_boundary ... ok
test model40::tests::empty_layer_range_is_rejected ... ok
test result: ok. 43 passed; 0 failed; 5 ignored
```

### 1.4 JSON gravado pelo teste (reconciliado por mim)

```bash
python3 -c "import json;r=json.load(open('docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4c.json'));print(len(r['results']),sum(x['pass'] for x in r['results']),r['failures'])"
```

```text
11 11 []
```

11 resultados de gate, todos `pass:true`, `failures: []`, `teacher_forced_rel_l2_limit=0.01`, `free_running_rel_l2_limit=0.02` (limiares **não** alterados), mais `own_routing_informational` com 6 resultados, `gate:false`, `failures:2`.

### 1.5 Verificação independente da semântica de empate do roteador (minha, read-only sobre os dumps)

```bash
python3 - <<'PY'   # sobre P2/layer_0*_prefill_moe_router_probs.npy vs ..._moe_topk_idx.npy
asc_prob_asc_idx  = sorted(range(256), key=lambda i:(p[i], i))[-8:]   # decoder::mlx_topk_order
desc_prob_asc_idx = sorted(range(256), key=lambda i:(-p[i], i))[:8]   # moe_block::select_topk (S3b)
PY
```

```text
asc_prob_asc_idx : exact=115/115 sets=115/115 por camada=['23/23','23/23','23/23','23/23','23/23']
desc_prob_asc_idx: exact=0/115   sets=79/115  por camada=['0/23','0/23','0/23','0/23','0/23']
linhas com empate EXATO prob8==prob9 (probs ref): 36/115
```

---

## 2. Tabela de critérios de aceite (plano S4c + spec)

| Critério (limiar) | Resultado | Evidência (medida por mim) |
|---|---|---|
| Gate `lockf … parity_s4c_layers04 -- --ignored --nocapture` verde | **OK** | `test result: ok. 1 passed; 0 failed` (§1.1) |
| P2 teacher-forced, camadas 0–4 uma a uma: `rel_l2 ≤ 1e-2` cada | **OK** | 5/5 PASS: 0.00796443 (L0), 0.00323736 (L1/PLE), 0.00384363 (L2), 0.00365914 (L3/QSA), 0.00698212 (L4). Pior = L0 com 20% de margem |
| Free-running de `tile(embed)` até a camada 4: `layer_04_out` `rel_l2 ≤ 2e-2` | **OK** | `0.010136540` (limite 0.02 → 49% de margem); `ensure!(p2_input == p2_layer0_input)` no teste confirma que `tile(embed)` = `layer_00_prefill_layer_in` |
| P1 vs `layer_0{0..4}_out.npy` v1: `rel_l2 ≤ 2e-2` | **OK** | 5/5 PASS, totalmente free-running (roteador próprio incluído): 0.00585261 / 0.00609329 / 0.00706417 / 0.00713314 / 0.00831192 (pior = 0.0083, 58% de margem) |
| `cargo test --workspace` verde (sem `--ignored`) | **OK** | §1.2: todos `ok`, 0 failed; o teste de pack fica `1 ignored` e não executa fora do gate |
| `decoder.rs` aceita os três tipos (GDN, PLE+GDN, QSA) consumindo S3d/S4a/S4b | **OK** | `AttentionWeights::{Gdn,Qsa}` + `ple: Option<PleLayer>` (`decoder.rs:34-49`), `LayerState::{Gdn,Qsa}` com `initial_state()` correto por tipo; paridade L1 (PLE) e L3 (QSA) fecha |
| `model40.rs::forward_layers(range)` | **OK** | `model40.rs:14-30` + `forward_layers_with_trace{,_and_routing}`; `validate_layer_range` rejeita range vazio (unitário verde) |
| JSON `compare_S4c.json` com 1 linha JSON por tensor | **OK** | 11 gate + 6 informacionais (`gate:false`); §1.4 |
| PLE somada em `h` **antes** do HC de atenção | **OK** | `decoder.rs:196-203` antes de `hc_read(&self.attn_hc, …)` (`:205`); fiel a `qwen4_exp.py:6371-6373` |
| Ordem do `argpartition` do roteador | **OK** | `mlx_topk_order` (`decoder.rs:275-294`) = `(prob, idx)` ascendente, últimos 8; **115/115** linhas exatas nas probabilidades de referência (§1.5) |
| Registro dos gaps de roteamento próprio (R9) | **OK** | 6 comparações `gate:false` com as 2 falhas medidas: L3 `0.01513516` (limite 0.01) e P2 free-running `0.02948311` (limite 0.02) — gravadas no JSON e no relatório, não ocultadas |

---

## 3. Trapaças — procuradas e não encontradas

- **Limiar relaxado?** Não. `TEACHER_FORCED_LIMIT = 1e-2` e `FREE_RUNNING_LIMIT = 2e-2` (`parity_s4c_layers04.rs:15-16`), exatamente os do plano. O `pass` de cada linha vem de `error <= limit` (`:87-91`) e o teste termina com `ensure!(failures.is_empty(), …)` (`:283`).
- **Teste que não testa nada / stub?** Não. O teste abre `Pack::open` real, lê `layer_0X_prefill_layer_in/out`, `moe_topk_idx`, `global_prefill_embed_out`, `P1/ids.npy` e os `layer_0X_out.npy` v1, valida **shapes** (`read_f32` com `expected_shape`, `:41-49`), valida que `tile(embed)` = `layer_00_prefill_layer_in` (`:203-206`), e compara campo a campo com `harness_io::metrics::rel_l2`.
- **Cópia de referência como saída / hard-code?** Não. `grep` por `npy|LLMH_|dump|compare_` em `decoder.rs` e `model40.rs` → **zero ocorrências**. Nenhum valor de ativação embutido no código. Os únicos `.npy` lidos ficam no teste, para comparação/roteamento forçado.
- **`#[ignore]` indevido?** Não. Só em `parity_s4c_layers04.rs:123`, exigido pelo gate; as 4 unidades da fatia rodam no workspace sem ignore.
- **Valores "mágicos" que fingem resultado?** Não. Os únicos `unwrap()/expect()` de `decoder.rs`/`model40.rs` estão todos após `#[cfg(test)] mod tests` (`:335`); o `unreachable!` em `:216` é guarda de enum já validada acima (`:169-178`).
- **f32 materializado > 64 MB?** Não. O decoder materializa, por chamada, `hyper`/`mixed`/`inject`/`block_out`/`output` em `[S,8192]` f32 = 23×8192×4 ≈ 753 KB cada; `tile_embed` = 754 KB; `order[NUM_EXPERTS-TOP_K..]` = 8 usizes. Pesos seguem como mmap tomado por empréstimo (`GdnWeights<'a>`, `Qsa<'a>`, `MoeWeights<'a>`), nunca copiados para f32.
- **+1 em norms?** Não. O decoder não toca em pesos de norm; apenas reusa `hc_read/hc_write`, `GdnWeights`, `Qsa`, `MoeWeights`, `PleLayer` das fatias aprovadas.
- **Usar `RealEmbedLmHead::load` / campo `bits` do manifest?** Não.
- **Arquivos fora da lista editável?** **Não, pela S4c.** Lista da fatia = `decoder.rs`, `model40.rs`, `tests/parity_s4c_layers04.rs`. Varredura do log (`tool_execution_start` com `edit`/`write`) → só `model40.rs`, `parity_s4c_layers04.rs`, um script em `/tmp` (`/tmp/s4c_hc_probe.py`, já removido). `find crates -newermt "2026-12-11 09:00"` → apenas `decoder.rs` (10:52), `model40.rs` (10:53), `parity_s4c_layers04.rs` (11:07); os `.rs` de `crates/server` foram tocados às 09:05–09:15, **antes** do início do worker S4c (log 09:27), portanto da S6c.
- **`cargo clean`, git, toque em `/Users/shibuka/Projetos/mtplx`?** Nenhum. Só leitura de `/tmp/mtplx-clean-v2` e do venv (leitura).
- **Ollama/llama-server ativo (convenção)?** `pgrep` acha `ollama serve` (PID 88800, app de menu), mas `ollama ps` → **nenhum modelo carregado**. Impacto de RAM desprezível; não iniciado pela S4c.

---

## 4. Fidelidade à referência MTPLX

Conferido por mim em `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py` e no `config.json` do pack:

| Ponto | Referência | Implementado | OK? |
|---|---|---|---|
| Tipos das camadas 0–4 | `layer_types = ['linear_attention','linear_attention','linear_attention','full_attention','linear_attention']` | `GDN, PLE+GDN, GDN, QSA, GDN`; dispatch por `LayerType` em `DecoderLayer::load` (`decoder.rs:74-92`) | OK |
| PLE na camada 1 (1-indexed no config) | `:125` `# ONE-indexed, per the HF config`; `:171-173` `max(0,int(x)-1)`; `:6366-6368` uso 0-indexed. Pack `ple_layer_ids=[2]`, tensores em `layers.1.ple.*` | `has_ple = text.ple_layer_ids.iter().any(\|&ple\| ple == layer + 1)` (`decoder.rs:63-64`) com o comentário explicando a conversão | OK |
| `mx.tile(h,(1,1,hc_count))` na entrada | `_forward` `:6574` `h = mx.tile(h, (1, 1, self.args.hc_count))`, `hc_count=4` | `tile_embed` repete cada linha 2048 quatro vezes (`decoder.rs:297-313`); teste ainda compara o resultado com `layer_00_prefill_layer_in` | OK |
| PLE antes do HC de atenção | `:6371-6373` `hidden = hidden + self.ple(...)` antes de `attn_hyper_connection(hidden)` | `decoder.rs:196-203` antes de `hc_read(attn_hc)` (`:205`) | OK |
| Sem `model.norm`, sem tie | `:6868-6895` `→ hyper_connection_mixer (sem combine) → lm_head` | a fatia não adiciona norm nem mixer | OK |
| Semântica do `argpartition` do roteador | `$V/qwen3_next.py:338` e `qwen4_exp.py:1406/1447/1491` `mx.argpartition(gates, kth=-k)[..., -k:]` | `mlx_topk_order` (`decoder.rs:275-294`) `(prob, idx)` ascendente, mantém os últimos 8 — **115/115** linhas exatas e 23/23 por camada (§1.5) | OK |
| Pesos normalizados vindos do nosso roteador | `norm_topk_prob=True` → `scores/scores.sum()` | `forward_forced` (`moe_block.rs:469-497`) normaliza sobre os índices forçados usando nossas `router_probs`; nenhum peso do dump entra no caminho | OK |
| `rp` nas fronteiras bf16 | referência materializa bf16 entre blocos | `rp(&mut …, self.precision)` em 11 pontos de `forward_inner` (`decoder.rs:192-245`), todos condicionados a `self.precision`, portanto no-op em `Precision::F32` | OK |

---

## 5. Problemas encontrados

1. **MAIOR (não bloqueante, passivo para S5a) — o roteamento MoE próprio em P2 não fecha o aceite.**
   Com seleção inteiramente própria, `S4c.P2.teacher_forced.layer_03` fica em `0.01513516` (limite `1e-2`) e `S4c.P2.free_running` em `0.02948311` (limite `2e-2`). O gate passa porque os índices top-8 vêm dos dumps (`forward_with_moe_indices`, `decoder.rs:157-165`), prática autorizada pelo **R9** do plano ("roteamento teacher-forced separado do teste de seleção, e registro dos gaps") e já consagrada pelo veredito `PASS` do S3b (`moe_out_forced`). Diagniquei a causa e **não é bug**: 36 das 115 linhas de P2 têm empate **exato** `prob8 == prob9` nas probabilidades de referência, e a regra `(prob, idx)` ascendente reproduz 115/115 enquanto `select_topk` da S3b acerta só 79/115 no conjunto (§1.5); a deriva do nosso `router_probs` na camada 3 (medida pelo worker em `9.09e-3`, log `S4c-worker-054907`) inverte esses empates. *Correção exigida:* nenhuma para o aceite da S4c. **Exigido ao coordenador/S5a:** registrar esse passivo e, antes do S5a, reduzir a deriva de `moe_in`/`router_probs` da camada 3 — com 40 camadas e P3 (~100–200 tokens) a fração de empates cresce e o aceite `KL ≤ 1e-3`/`top-1 ≥ 99.5%` do S5a fica em risco.

2. **MENOR (recomendação) — `mlx_topk_order` duplica a seleção da S3b, e as duas divergem em empate.**
   `decoder.rs:275-294` reimplementa o top-8 em vez de reusar `MoeWeights::route`/`forward` (`moe_block.rs:419-457`), contra a instrução "REUSE as APIs … não reimplemente blocos" da spec. A duplicação não é inóciva: `moe_block::select_topk` (`moe_block.rs:85-98`) ordena por probabilidade **descendente** e, em empate na fronteira, fica com o **menor** índice — que nas minhas medições dá 0/115 em ordem e 79/115 em conjunto contra o `argpartition`. Ou seja, `moe.forward(x, rows)` (caminho da S3b) e `moe_forward_mlx_order(…, None)` (caminho normal do decoder) **não** são equivalentes em empates. O decoder acerta; a S3b mantém a rota latente. *Correção exigida:* nenhuma para o aceite. Recomendação ao coordenador: mover `mlx_topk_order` para `moe_block` e fazer `select_topk`/`route` usá-lo, eliminando a rota divergente (isso pertence ao dono do `moe_block.rs`, não à S4c).

3. **MENOR (recomendação) — `forward_layers_impl` recarrega os pesos a cada camada.**
   `model40.rs:76` chama `DecoderLayer::load(pack, layer_index, precision)` **dentro** do laço, e `:84` faz `trace.push(current.clone())`. Para 5 camadas são ~10 carregamentos em 3.2 s; para as 40 camadas da S5a isso multiplica o tempo de prefill por algo próximo de 40. *Correção exigida:* nenhuma para o aceite. Recomendação para a S5a: carregar as `DecoderLayer` uma única vez e manter estados persistentes (evitando também o `clone` do trace).

4. **MENOR (recomendação) — o estado da PLE vive dentro da `DecoderLayer`.**
   `LayerState` só tem `Gdn`/`Qsa` (`decoder.rs:23-27`) e a PLE guarda estado em `self.ple` (`Option<PleLayer>`), documentado no comentário `:17-19`. Consequência: resetar a recorrência PLE exige recarregar a camada; a S5b (decode incremental com `reset`) vai precisar de `DecoderLayer::reset()` ou da separação `PleWeights`/`PleState`. *Correção exigida:* nenhuma na S4c; sugestão de registro para a S5b.

5. **INFORMATIVO — só `Bf16Emu` é medido.** O gate da S4c não exige os dois modos (diferente da S4b/S5a), e o relatório registra apenas `Bf16Emu`. Como o próprio plano permite "Se F32 falhar e Bf16Emu passar, o gate passa em Bf16Emu", não é falha; sugestão de medir também F32 quando a S5a ligar os dois modos.

6. **INFORMATIVO — `layer_types` da camada 2 não tem paridade de bloco direta.** As cinco camadas fecham por composição, mas apenas as camadas 0/3/39 tinham paridade de bloco MoE na S3b e 0/2 de GDN na S3c. As camadas 1 (PLE+GDN) e 4 (GDN) fecham aqui pela primeira vez — ambas dentro do limite, o que reforça o resultado.

---

## 6. Conclusão

O gate de paridade passa **11/11** nos três grupos de aceite (P2 teacher-forced camada a camada ≤ 1e-2, P2 free-running de `tile(embed)` até a camada 4 = 0.01014 ≤ 2e-2, P1 totalmente free-running vs v1 = 0.00585–0.00831 ≤ 2e-2), `cargo test --workspace` está verde sem `--ignored`, as quatro unidades da fatia rodam fora do gate, os limiares seguem 1e-2/2e-2, nenhum arquivo fora da lista editável foi tocado pela S4c, e não encontrei nenhuma trapaça: sem `#[ignore]` indevido, sem threshold relaxado, sem valor hard-cado, sem leitura de `.npy` no caminho de forward, sem f32 de peso > 64 MB e sem +1 em norms. A fidelidade à referência MTPLX foi confirmada ponto a ponto, incluindo a conversão 1-indexed → 0-indexed de `ple_layer_ids` (`qwen4_exp.py:125,171-173`), o `tile` de `hc_count=4`, a PLE somada antes do HC de atenção e a semântica de empate do `argpartition`, que verifiquei de forma independente em 115/115 linhas. O ponto de atenção é o roteamento MoE próprio em P2 (camada 3 = 0.0151, free-running = 0.0295), contornado pelo teacher-forcing autorizado pelo R9 do plano e já praticado no S3b aprovado, com os gaps medidos e gravados no JSON em vez de ocultados; a causa são empates exatos do roteador (36/115 linhas), não um bug, mas é um passivo que a S5a precisa enfrentar. Nada disso viola um critério de aceite da fatia.

VERDICT: PASS