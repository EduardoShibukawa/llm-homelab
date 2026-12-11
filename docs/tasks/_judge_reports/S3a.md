# Juiz S3a — HC por camada (read/write)

Modelo juiz: opencode/deepseek-v4.1-flash-free

Sessão nova, somente leitura. Nenhum arquivo do repo foi editado além deste relatório (o gate da própria fatia grava
`docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3a.json`, artefato previsto na spec). Scripts auxiliares do juiz ficaram
fora do repo, em `$TMPDIR/opencode/`. Sem `git`, sem `cargo clean`, pack acessado sempre sob `lockf -k /tmp/llmh-pack.lock`.

## Fontes lidas

- Plano: `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (convenções ≈97-107, seção S3a ≈215-231, tabela da seção 3
  linha `S1/S3a` ≈573, risco R5/R7).
- Specs: `docs/tasks/_worker_specs/S3a.md` e `docs/tasks/_worker_specs/COMMON.md`.
- Relatório: `docs/tasks/_worker_reports/S3a.md`.
- Código: `engine/crates/model/src/hc.rs` (455 linhas), `engine/crates/model/tests/parity_s3a_hc.rs` (176 linhas),
  fundação reusada `model/src/qlinear.rs` (`DenseBf16`), `model/src/ops.rs` (`grouped_rmsnorm`),
  `harness_io/src/metrics.rs`.
- Referência MTPLX: `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py` (`_hyper_residual_write` 594-627,
  `GroupedRMSNorm` 688-705, `GatedResidual.__call__` eager 1351-1366), `mtplx/attention_math.py` 39-45.
- Dumps: `~/.cache/llm-homelab/dumps/v2/P2` (mtime 02:56, anterior a todos os arquivos da S3a) e
  `docs/tasks/TASK-002-artifacts/dumps/v2/CAPTURE_MANIFEST.json`.

## Comandos rodados por mim e saídas

### 1. Gate da fatia (release, `--ignored`, sob lock do pack)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3a_hc -- --ignored --nocapture
```

```text
{"test":"P2_prefill_layer_00_attn","tensor":"mixed","rel_l2":0.0034377349414751123,"max_abs":0.07122516632080078,"cos":0.9999941008573932,"pass":true}
{"test":"P2_prefill_layer_00_attn","tensor":"inject","rel_l2":0.004455361868290417,"max_abs":0.0013195425271987915,"cos":0.9999917923480021,"pass":true}
{"test":"P2_prefill_layer_00_attn","tensor":"write","rel_l2":0.004959655599738473,"max_abs":0.004137575626373291,"cos":0.9999892315593841,"pass":true}
{"test":"P2_decode_layer_00_attn","tensor":"mixed","rel_l2":0.003489497371133682,"max_abs":0.023072004318237305,"cos":0.9999940420756248,"pass":true}
{"test":"P2_decode_layer_00_attn","tensor":"inject","rel_l2":0.00428924560546875,"max_abs":0.0003141537308692932,"cos":1.0,"pass":true}
{"test":"P2_decode_layer_00_attn","tensor":"write","rel_l2":0.00500680670879853,"max_abs":0.001347184181213379,"cos":0.9999964260307493,"pass":true}
{"test":"P2_prefill_layer_00_mlp","tensor":"mixed","rel_l2":0.003979306383814355,"max_abs":0.01483607292175293,"cos":0.9999920870817574,"pass":true}
{"test":"P2_prefill_layer_00_mlp","tensor":"inject","rel_l2":0.003284282389810078,"max_abs":0.00752866268157959,"cos":0.9999946575495987,"pass":true}
{"test":"P2_decode_layer_00_mlp","tensor":"mixed","rel_l2":0.004098912631982819,"max_abs":0.011346697807312012,"cos":0.9999916912090653,"pass":true}
{"test":"P2_decode_layer_00_mlp","tensor":"inject","rel_l2":0.006617789140751437,"max_abs":0.005784928798675537,"cos":0.9999999150099385,"pass":true}
{"test":"P2_prefill_layer_03_attn","tensor":"mixed","rel_l2":0.003982748734064635,"max_abs":0.02795720100402832,"cos":0.999992107341798,"pass":true}
{"test":"P2_prefill_layer_03_attn","tensor":"inject","rel_l2":0.004674713322138577,"max_abs":0.002182379364967346,"cos":0.9999903279825693,"pass":true}
{"test":"P2_prefill_layer_03_attn","tensor":"write","rel_l2":0.0018004013736987621,"max_abs":0.0028961896896362305,"cos":0.9999983808142778,"pass":true}
{"test":"P2_decode_layer_03_attn","tensor":"mixed","rel_l2":0.004345262964719769,"max_abs":0.018921375274658203,"cos":0.9999906177444695,"pass":true}
{"test":"P2_decode_layer_03_attn","tensor":"inject","rel_l2":0.0020559918289367344,"max_abs":0.0001057889312505722,"cos":0.9999993522566306,"pass":true}
{"test":"P2_decode_layer_03_attn","tensor":"write","rel_l2":0.0016675205393330715,"max_abs":0.001478433609008789,"cos":0.9999986139829458,"pass":true}
{"test":"P2_prefill_layer_03_mlp","tensor":"mixed","rel_l2":0.004037561187932787,"max_abs":0.012374281883239746,"cos":0.9999918683467388,"pass":true}
{"test":"P2_prefill_layer_03_mlp","tensor":"inject","rel_l2":0.0027774095256079385,"max_abs":0.0056313276290893555,"cos":0.9999962700604192,"pass":true}
{"test":"P2_decode_layer_03_mlp","tensor":"mixed","rel_l2":0.00391395853272392,"max_abs":0.008352935314178467,"cos":0.9999923751299022,"pass":true}
{"test":"P2_decode_layer_03_mlp","tensor":"inject","rel_l2":0.0017191356467916301,"max_abs":0.00046890974044799805,"cos":0.9999990698604138,"pass":true}
{"test":"S3a","comparisons":20,"failures":0,"pass":true,"output":".../dumps/v2/compare_S3a.json"}
test parity_s3a_hc_p2_prefill_and_decode ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.07s
```

### 2. Testes unitários de HC (sem `--ignored`)

```bash
cd engine && cargo test --release -p model --lib hc::
```

```text
test hc::tests::sum_streams_ok ... ok
test hc::read_write_tests::write_uses_unnormalized_streams_and_validates_shapes ... ok
test hc::tests::split_merge_roundtrip ... ok
test hc::read_write_tests::read_matches_independent_scalar_formula_for_multiple_rows ... ok
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 39 filtered out
```

### 3. Gate de workspace

```bash
cd engine && cargo test --workspace
cd engine && cargo test --workspace --no-fail-fast   # para ver todos os targets
```

```text
backend 1/1 ok · harness-io 11/11 ok · loader 1/1 ok · s0_foundation 5/5 ok · parity_s3b_moe 2/2 ok
parity_s4a_ple 1/1 ok · sampler 16/16 ok · server lib 3/3 + api_mock 7/7 ok · tokenizer 1/1 ok
doc-tests (backend, harness_io, loader, model, server, tokenizer) ok
model --lib: 37 passed; 1 failed → gdn::tests::recurrence_decays_updates_and_is_chunk_consistent
   panicked at crates/model/src/gdn.rs:420: assertion failed: (full_y[GDN_VALUE_DIM] - 1.25).abs() < 1e-6
error: 1 target failed
```

`parity_s3a_hc` (debug, sem `--ignored`): `0 passed; 0 failed; 1 ignored` — só o teste de pack está `#[ignore]`, como devido.
Nenhum teste de HC falha. A única falha do workspace é de `gdn.rs`, arquivo da **S3c** — ver "Problemas encontrados" #1.

### 4. Não-regressão do S1 (`gated_residual_mix_no_combine` é usado pela S1)

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s1_top_head -- --ignored --nocapture
```

```text
{"test":"real_pack_plumbing_top_mixer","tensor":"top_mixer(layer_39_out) vs final_mixed","rel_l2":0.0028292913068738257,"max_abs":0.1507110595703125,"cos":0.9999963486087361,"pass":true}
{"test":"real_pack_plumbing_top_mixer","tensor":"lm_head(final_mixed) vs logits_last","rel_l2":0.0016752417115308452,...,"pass":true}
{"test":"real_pack_plumbing_top_mixer","tensor":"lm_head(top_mixer(layer_39_out)) vs logits_last","rel_l2":0.004472374814792294,...,"pass":true}
{"test":"real_pack_plumbing_top_mixer","chain_kl":0.000109995,"elapsed_seconds":0.448101,"pass":true}
test result: ok. 1 passed
```

Números idênticos aos do J1 (E1–E3); a função de mixer não foi quebrada pela S3a.

### 5. Verificação independente da fórmula (anti-trapaça, feita por mim)

Reproduzi em numpy (f32, pesos BF16 lidos direto do safetensors, sem MLX) a fórmula eager da referência
(`qwen4_exp.py:1351-1366`) e apliquei às **entradas dos dumps** `hc_*_in`, comparando com `hc_*_mixed`, `hc_*_inject`
e `hc_mlp_in`. Se o teste Rust estivesse comparando dumps com dumps, ou copiando a referência, minha implementação
independente não reproduziria os mesmos números.

```text
layer 0 attn  prefill mixed  rel_l2=0.00343764  inject rel_l2=0.00445487  write rel_l2=0.00495921
layer 0 attn  decode  mixed  rel_l2=0.00348931  inject rel_l2=0.00428518  write rel_l2=0.00500333
layer 0 mlp   prefill mixed  rel_l2=0.00397929  inject rel_l2=0.00328424
layer 0 mlp   decode  mixed  rel_l2=0.00409879  inject rel_l2=0.00661799
layer 3 attn  prefill mixed  rel_l2=0.00398266  inject rel_l2=0.00467394  write rel_l2=0.00180036
layer 3 attn  decode  mixed  rel_l2=0.00434530  inject rel_l2=0.00205446  write rel_l2=0.00166751
layer 3 mlp   prefill mixed  rel_l2=0.00403745  inject rel_l2=0.00277761
layer 3 mlp   decode  mixed  rel_l2=0.00391374  inject rel_l2=0.00171807
```

Coincidência com a saída do Rust até a 6ª casa em **todas** as 20 medições ⇒ o código implementa exatamente a fórmula
da referência; o resíduo ~3–7e-3 é o arredondamento BF16 da própria referência (MLX), não erro do Rust.

**Sensibilidade do limiar (o teste discrimina de fato):** no mesmo setup, variantes erradas dão

```text
mixed:  divisão correta (dentro do silu) rel_l2=0.00344  |  divisão após o silu 0.1875  |  sem divisão 0.2217
inject: divisão correta 0.00445  |  sem divisão 0.9991  |  sem o fator 2 0.5009
```

Ou seja, um erro de ordem/escala passaria longe de 1e-2; o limiar não está relaxado e o teste não é complacente.

**Normas sem +1:** pesos `hc_norm.weight` lidos do pack têm média 0.94 / 0.61 / 0.59 / 0.76 (layers 0 e 3, attn/mlp).
Se houvesse `+1` esses valores seriam ~1.6–1.9 e a paridade explode (a variante "sem divisão", 0.19–0.99, mostra a
sensibilidade). O código carrega o peso cru, sem deslocamento — correto (E5 do J1: o pack já vem convertido).

## Critérios de Aceite (plano, seção S3a)

| # | Critério | Medido por mim | Limite | Resultado |
|---|---|---|---|---|
| A1 | `mixed` P2 prefill+decode, camadas 0 e 3, attn/mlp (8 medições) | pior `rel_l2 = 0.0043453` (layer 3 attn decode) | ≤ 1e-2 | **OK** |
| A2 | `inject` (8 medições) | pior `rel_l2 = 0.0066178` (layer 0 mlp decode) | ≤ 1e-2 | **OK** |
| A3 | `hc_write(hc_attn_in, gdn_out\|qsa_out, inject_attn)` vs `hc_mlp_in` (4 medições) | pior `rel_l2 = 0.0050068` (layer 0 attn decode) | ≤ 1e-2 | **OK** |
| A4 | Entrada = dumps `hc_*_in` (não valores internos) | `parity_s3a_hc.rs:92-94` lê os dumps e usa `hc_read` | — | **OK** |
| A5 | Multi-row (prefill 23 linhas) e decode (1 linha) | shapes dos dumps `(23, 8192)` e `(1, 8192)`; 20 comparações | — | **OK** |
| A6 | Total de comparações coerente com o aceite | 8 mixed + 8 inject + 4 write = **20**, `failures=0` | 20 | **OK** |
| A7 | Testes unitários de HC (fórmula escalar independente, `hc_write`, erros de shape) | 4/4 `ok` | verde | **OK** |
| A8 | Gate `cargo test --workspace` | 1 falha externa (`gdn.rs`, S3c); todos os alvos de model/hc verdes | verde | **falha externa** (ver #1) |
| A9 | Não quebrar `gated_residual_mix_no_combine` (S1) | gate S1 reexecutado: `rel_l2` 2.83e-3 / KL 1.1e-4, `pass` | sem regressão | **OK** |

Extras medidos: menor cosseno 0.99998923; `max_abs` máximo 0.0712 (mixed layer 0 prefill — coerente com |x| grande e
ULP BF16; minha numpy f32 reproduz 0.07122, então não é bug do Rust).

## Fidelidade à referência MTPLX (tabela da seção 3, linha `S1/S3a`)

- **`GroupedRMSNorm`** (`qwen4_exp.py:688-705`): `grouped_rmsnorm` (`ops.rs:91-107`) faz `x·rsqrt(mean(x²)+eps)·weight`
  por grupo contíguo de 2048 com eps **dentro** da média, e peso full-width. Bate com
  `mx.fast.rms_norm(grouped, None, eps)` + `*weight`. OK.
- **Read eager** (`:1351-1366`): `mix = sigmoid(up·silu((down·normed)/hc_count))`, `mixed = mean_s(mix_s ⊙ normed_s)`,
  `inject = 2·sigmoid((block_inject·normed)/hc_count)`. `hc.rs:225-285` faz exatamente isso, com a divisão por
  `n_streams` **antes** do silu (`hc.rs:257`) e do sigmoid do inject (`hc.rs:282`). Confirmado numericamente (seção 5).
- **Write** (`:594-627`): `hyper + (block_out[:,None,:]·inject[:,:,None])` sobre o `hyper` **não normalizado**.
  `hc.rs:291-335` soma em `hyper.to_vec()` (não usa `normed`); a comparação `write` com `hc_mlp_in` fecha em ≤ 5.1e-3.
- **Pesos**: nomes `language_model.model.layers.{i}.{attn|mlp}_hyper_connection.{hc_norm.weight[8192],
  input_mix_weight_down[256,8192], input_mix_weight_up[8192,256], block_inject_weight[4,8192]}` — os quatro existem no
  index do pack com dtype BF16 (validado por `load_bf16_vector`, `hc.rs:203-218`, e `DenseBf16::new`, que exige BF16 2-D).
  Geometry derivada dos shapes (`flat=8192 → hidden=2048, n_streams=4, lowrank=256`), sem constantes mágicas.
- **`gated_residual_mix_no_combine` preservada** (`hc.rs:97-137`) — usada pela S1, gate S1 reexecutado verde.

## Verificação de trapaças

| Suspeita | Verificação | Veredito |
|---|---|---|
| Teste que não testa nada | O teste de paridade abre o pack real e os dumps v2; `record()` calcula `rel_l2/max_abs/cos` e o teste faz `bail!` se `failures != 0` (`:164-169`) | OK |
| Saída copiada da referência | `hc_read`/`hc_write` são computados do zero sobre pesos BF16 do pack; minha numpy independente reproduz os mesmos números | OK |
| Limiar relaxado | `REL_L2_LIMIT = 1e-2` idêntico ao plano (`:9`); variantes erradas dão 0.19–0.99 | OK |
| `#[ignore]` indevido | Só o teste que toca o pack (`:77`); unitários `read_write_tests` rodam sem `--ignored` | OK |
| Valores hard-coded | Nenhum esperado literal no teste de paridade; tudo vem dos `.npy` do S2 (mtime 02:56, anterior à fatia) | OK |
| Stub que finge passar | `HcWeights::load` valida dtype/shape e falha com `bail!`; sem `unwrap` em caminho de produção | OK |
| f32 materializado > 64 MB | `down/up/block_inject` são `DenseBf16` sobre mmap (decodifica **uma linha por vez** em scratch, `qlinear.rs:373-387`); `norm_weight` = 32 KB; `normed`/`mixed` = 23×8192×4 ≈ 754 KB | OK |
| `RealEmbedLmHead::load` | não usado | OK |
| `+1` em norms | não há soma; médias dos pesos confirmam que o pack já está convertido | OK |
| `bits` do manifest em tensor BF16 | não usado; dtype checado por `DType::BF16`/`U32` | OK |
| Edição fora da lista | mtimes: só `hc.rs` e `parity_s3a_hc.rs` (03:23:37); `lib.rs` 00:01 (stub S0), `qlinear.rs`/`ops.rs`/`precision.rs` de 22:16–23:57, `gdn.rs` 03:18 (S3c) | OK |

## Problemas encontrados

1. **[Sev. baixa — fora do escopo S3a, bloqueia apenas o gate de workspace]** `cargo test --workspace` não está verde:
   `crates/model/src/gdn.rs:420`, `gdn::tests::recurrence_decays_updates_and_is_chunk_consistent`
   (`assertion failed: (full_y[GDN_VALUE_DIM] - 1.25).abs() < 1e-6`). `gdn.rs` é arquivo da **S3c** (mtime 03:18:09) e
   o relatório da S3c ainda não existe. Diagnóstico: `gdn_recurrence` arredonda `softplus(a+dt_bias)` para BF16
   (`gdn.rs:175-178`), então `softplus(0) = 0.6931` vira `0.69140625`, `decay = 0.500977` em vez de 0.5, e o segundo passo
   do teste produz `1.25049` — a expectativa literal `1.25` com tolerância 1e-6 não é compatível com o arredondamento que
   o próprio código (corretamente) emula. Correção exigida **da S3c**: tolerância ~1e-3 no literal (ou expectativa
   derivada do `round_bf16`), não afrouxar a paridade real. **Não atribuível à S3a** (nenhum arquivo da S3a é tocado por
   essa falha; todos os testes de HC passam dentro do workspace). Mesmo critério já aplicado pelos juízes de S1 e S4a.
2. **[Sev. baixa — recomendação]** `engine/crates/model/tests/parity_s3a_hc.rs:149-174` não assere o número de
   comparações. Se um ramo fosse silenciosamente pulado, o teste ainda imprimiria `pass:true`. Recomendo
   `assert_eq!(reports.len(), 20)` antes do `bail!`.
3. **[Sev. baixa — recomendação]** `hc_write` recebe `n_streams`/`hidden` por parâmetro sem conferir contra os pesos de
   onde vieram (caller responsabilidade). Um overload `hc_write(&HcWeights, ..)` evitaria o footgun na composição do S3d.
4. [Informativo] `HcWeights::config.lowrank` não é usado em `hc_read`/`hc_write`; gera apenas campo morto conceitual, sem
   impacto.

## Veredito

A fatia S3a entrega o que o plano pede: `hc_read` (mixed + inject) e `hc_write` por camada, lendo os quatro tensores BF16
do pack via mmap (`DenseBf16`), com a divisão por `hc_count` no lugar certo, write sobre o `hyper` não normalizado, sem
`+1` nas normas e sem materializar nada em f32 além de buffers pequenos. As 20 comparações exigidas (P2 prefill + decode,
camadas 0 e 3, attn e mlp, mixed/inject/write) ficam entre 1.67e-3 e 6.62e-3, contra o limite de 1e-2, e a minha
implementação numpy independente da fórmula da referência reproduz os mesmos valores até a 6ª casa — o que descarta
cópia de referência, limiar relaxado ou teste complacente. O gate de workspace falha apenas por um teste unitário da S3c
(`gdn.rs:420`), arquivo que a S3a não pode editar e cuja expectativa literal ignora o arredondamento BF16 do próprio
`softplus`; os testes de HC passam dentro do workspace e o gate S1 (que depende de `gated_residual_mix_no_combine`)
continua verde. Aprovado com as recomendações acima.

VERDICT: PASS
