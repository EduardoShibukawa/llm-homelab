# Juiz S3c — Bloco GDN (linear attention) com estado

**Modelo juiz: opencode/mimo-v2.6-flash-free**

Fontes lidas: plano `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (convenções ≈97-109, seção `### S3c`, linha S3c da tabela da seção 3), `docs/tasks/_worker_specs/S3c.md` + `COMMON.md`, relatório `docs/tasks/_worker_reports/S3c.md`, código `engine/crates/model/src/gdn.rs`, `engine/crates/model/tests/parity_s3c_gdn.rs`, `engine/crates/model/src/qlinear.rs`, `engine/crates/harness_io/src/metrics.rs`, referência `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py` e `$V/{gated_delta,qwen3_5}.py` (`V=…/mtplx/.venv/…/mlx_lm/models`), dumps `~/.cache/llm-homelab/dumps/v2/P2` e `docs/tasks/TASK-002-artifacts/dumps/v2/{CAPTURE_MANIFEST.json,compare_S3c.json}`.

## 1. Comandos de gate rodados por mim (e saídas)

### 1.1 `cd engine && cargo test --workspace`

```text
$ cargo test --workspace        # exit code: PIPESTATUS=0 (verde)
   16 passed; 0 failed … finished in 88.78s      # tests/sampler.rs
   38 passed; 0 failed; 5 ignored …              # model lib (inclui os 2 unitários do gdn)
   11 passed; 0 failed … / 7 passed / 5 passed / 3 passed / 2 passed / 1 passed (vários alvos)
    8× "test result: ok. 0 passed; 0 failed; 0 ignored"  (doc-tests)
    7× "… 0 passed; 0 failed; 1 ignored"                 (testes reais de pack, corretamente ignorados)
```

Nenhum `failures:`, nenhum `error:`; exit code 0. Os `#[ignore]` restantes são testes de outros alvos que tocam o pack (fora do escopo da S3c) e são pulados por padrão, como exige a convenção.

### 1.2 Gate da fatia (paridade real, sob lock, release)

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3c_gdn -- --ignored --nocapture
```

```text
{"test":"S3c_P2_prefill_isolated_recurrence","tensor":"layer_00_gdn_rec_state","rel_l2":2.0994048674092767e-7,"max_abs":2.682209014892578e-7,"cos":0.9999999999999536,"pass":true}
{"test":"S3c_P2_prefill_isolated_recurrence","tensor":"layer_00_gdn_y","rel_l2":0.0017034964690857907,"max_abs":0.00022502243518829346,"cos":0.999998549050953,"pass":true}
{"test":"S3c_P2_prefill_full_block","tensor":"layer_00_gdn_out","rel_l2":0.006013751600281361,"max_abs":0.0334930419921875,"cos":0.9999819286078219,"pass":true}
{"test":"S3c_P2_prefill_full_block","tensor":"layer_00_gdn_conv_state","rel_l2":0.0023641426321236608,"max_abs":0.11104774475097656,"cos":0.9999972054533164,"pass":true}
{"test":"S3c_P2_decode_from_prefill_state","tensor":"layer_00_gdn_out","rel_l2":0.00594091830179516,"max_abs":0.019971907138824463,"cos":0.9999825022768077,"pass":true}
{"test":"S3c_P2_self_consistency_15_plus_1","tensor":"layer_00_gdn_out_first_16","rel_l2":0.0,"max_abs":0.0,"pass":true}
{"test":"S3c_P2_self_consistency_15_plus_1","tensor":"layer_00_gdn_conv_state_first_16","rel_l2":0.0,"max_abs":0.0,"pass":true}
{"test":"S3c_P2_self_consistency_15_plus_1","tensor":"layer_00_gdn_rec_state_first_16","rel_l2":0.0,"max_abs":0.0,"pass":true}
… (idem para layer_02: rec_state 2.1811611478608086e-7, y 0.0016952072916461523,
    gdn_out 0.006031418370428755, conv_state 0.0024592175461781926,
    decode 0.0060082615097736556, 3× self_consistency 0.0)
{"elapsed_seconds":0.542818666,"pass":true,"report":"…/docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3c.json","test":"S3c"}
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.54s
```

16/16 métricas com `pass=true`, idênticas (bit a bit) às do relatório do worker. Efeito colateral esperado: a execução do gate regravou `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3c.json` com os mesmos valores (arquivo mandado pela convenção da fatia; não foi edição manual).

### 1.3 Unitários do GDN (sem pack)

```text
$ cargo test -p model --lib gdn
test gdn::tests::state_has_reference_shapes_and_zero_initialization ... ok
test gdn::tests::recurrence_decays_updates_and_is_chunk_consistent ... ok
test result: ok. 2 passed; 0 failed; 0 ignored
```

O segundo teste é real: deriva `decay = exp(−round_bf16(ln2))` à mão e confere `y[0]=1`, `y[1]=1+decay/2`, além de igualdade **exata** (`assert_eq!`) entre forward em 1 chunk e em 2 chunks.

### 1.4 Anti-trapaça: integridade dos dumps vs manifest

```text
539/539 arquivos de ~/.cache/llm-homelab/dumps/v2 conferem sha256 com CAPTURE_MANIFEST.json → mismatched=0
P2/ids.npy sha ok (shape [23] ≥ 16 exigido pelo teste)
```

Os dumps de GDN (prefill e decode, camadas 0 e 2) têm mtime 02:56, anterior ao início do trabalho da fatia (gdn.rs 03:49, parity 03:15) — não foram regravados para "bater" com a saída.

## 2. Critérios de aceite (números medidos por mim)

| # | Critério (plano S3c) | Limite | Camada 0 | Camada 2 | Status |
|---|---|---|---:|---:|---|
| 1 | Recorrência isolada, `rec_state` final (f32 puro) | `rel_l2 ≤ 1e-4` | 2.099e-7 | 2.181e-7 | **ok** |
| 2 | Recorrência isolada, `y` (ref sai bf16) | `rel_l2 ≤ 1e-2` | 1.703e-3 | 1.695e-3 | **ok** |
| 3 | Bloco completo `gdn_in → gdn_out` | `rel_l2 ≤ 1e-2` | 6.014e-3 | 6.031e-3 | **ok** |
| 4 | `conv_state` do bloco completo | `rel_l2 ≤ 1e-2` | 2.364e-3 | 2.459e-3 | **ok** |
| 5 | Decode (estado do prefill P2 + 1 token) vs dump `P2+decode` | `rel_l2 ≤ 1e-2` | 5.941e-3 | 6.008e-3 | **ok** |
| 6 | Auto-consistência `prefill[0..16] == prefill[0..15]+decode[15]` (out, conv, rec) | `rel_l2 ≤ 1e-5` | 0.0 (3/3) | 0.0 (3/3) | **ok** |

Camadas corretas: **0 e 2**, como manda a seção da fatia (`for layer in [0usize, 2usize]`, `parity_s3c_gdn.rs:83`). Entradas teacher-forced: recorrência isolada usa os dumps `q,k,v,a,b`; bloco completo usa `gdn_in`. Decode usa **nosso** estado de prefill (mais estrito que usar o estado da ref) — aceitação cumprida sob qualquer das duas leituras.

## 3. Gates e convenções

| Item | Status | Evidência |
|---|---|---|
| Gate `lockf … --release … parity_s3c_gdn -- --ignored --nocapture` | ok | 1 passed / 0 failed, 0.54 s |
| `cd engine && cargo test --workspace` verde (sem `--ignored`) | ok | exit 0, todos os alvos `ok` |
| Linha JSON por métrica + `compare_S3c.json` | ok | 16 linhas `{"test","tensor","rel_l2","max_abs","cos","pass"}` e artefato com `"pass": true` |
| Limiares exatos do plano (1e-4 / 1e-2 / 1e-2 / 1e-2 / 1e-5) | ok | `parity_s3c_gdn.rs:133,141,165,173,185,201,210,216` — nenhum relaxado |
| Só arquivos da lista editados | ok | mtimes: `gdn.rs` 03:49, `parity_s3c_gdn.rs` 03:15, `compare_S3c.json` 03:51; demais arquivos modificados na janela pertencem a outras fatias (`qsa.rs` 03:58, `hc.rs`/`moe_block.rs` 03:35, `ple.rs`/`parity_s4a` 03:21…). Sem `git` para diff, mas não há indício de edição alheia |
| `#[ignore]` indevido | ok | 1 `#[ignore]` no arquivo de paridade (obrigatório: toca o pack); unitários do `gdn.rs` **não** ignorados |
| Teste que não testa nada / stub / valor hard-coded | ok | o teste abre o `Pack`, carrega pesos reais e calcula o forward; `pass` vem de `rel <= limite` (`parity_s3c_gdn.rs:65`); nenhum `if` que pule comparação |
| f32 materializado > 64 MB | ok | maior tensor f32 carregado: `conv1d.weight` 8192×4 = 128 KB; `GdnWeights` carrega só a camada pedida; `QLinear` dequantiza por linha (`qlinear.rs:295-312`). `rec` (2 MB) é estado de ativação, não peso |
| `RealEmbedLmHead::load` | ok | ausente de `gdn.rs` e do teste (grep negativo) |
| +1 em pesos de norm | ok | `read_bf16_tensor` devolve o valor cru (`gdn.rs:223-242`); `SigmoidRMSNormGated` da ref é "Stored one-centered; NOT +1-shifted" (`qwen4_exp.py:707-709`) |
| Campo `bits` do manifest | ok | bits inferidos do shape (`qlinear.rs:89-99`, `total_bits/input ∈ {4,8}`); `group_size=64` passado explicitamente (`gdn.rs:71-75`) |
| Kernels fused / snapshot-rollback (proibidos) | ok | ausentes de `gdn.rs` (grep) |
| Lock e `--release` | ok | gate rodado com `lockf -k /tmp/llmh-pack.lock` e `--release` |
| MLX/Ollama concorrentes | parcial | `pgrep` achou `ollama serve` (PID 88800), mas `curl 127.0.0.1:11434/api/ps` → `{"models":[]}` (nenhum modelo em RAM); nenhum processo MLX. Ver §5 |

## 4. Fidelidade à referência MTPLX (linha S3c da tabela da seção 3)

| Ponto da ref. | Comportamento da referência | `gdn.rs` | Status |
|---|---|---|---|
| `qwen4_exp.py:780-795` (docstring l2norm) | `x·rsqrt(Σx² + 1e-6)` em f32, eps **dentro** da soma (não rms_norm) | `:336-341` `(s²+1e-6).sqrt().recip()` | ok |
| `qwen4_exp.py:896-931` (ramo eager) | `conv_input = concat(conv_state, qkv)`; cache = últimas 3 linhas do stream **pré-conv**; `silu(conv1d)`; split `[2048\|2048\|4096]`; `inv_scale = k_dim**-0.5` só em q | `:268-307` (cache pós-loop, `rows..rows+2` do concat, correta inclusive p/ `rows<3`), `:309-345` | ok |
| `qwen4_exp.py:797+`, `qwen3_5.py:86-130` | shapes `conv_dim = 2·key + value`, `in_proj_{qkv,z,b,a}`, `out_proj [2048,1024]U32 q8` (in=4096) | `validate_projection` `:77-81` exige 4-bit g64 nos 4 projs e 8-bit g64 no out | ok |
| repeat de cabeças (`gated_delta.py:242-245`) | `mx.repeat(q, Hv//Hk, -2)` → consecutivo 0,0,1,1,… | `qk_head = head / (32/16)` `:168` | ok |
| `gated_delta.py:9-11` `compute_g` | `exp(−exp(A_log.astype(f32))·softplus(a+dt_bias))` | `:175-177` (A_log lido em bf16→f32, `softplus` com emulação bf16) | ok |
| `gated_delta.py:127-169` (passo) | `state*=g` → `kv=Σ state·k` → `δ=(v−kv)·beta` → `state+=δ⊗k` → `y=state·q` (após update) | `:180-196`, mesma ordem | ok |
| `qwen4_exp.py:705-719` `SigmoidRMSNormGated` | `rms_norm(x, weight, eps)` e depois `sigmoid(gate)·x` (gate em f32, sem +1) | `:347-369` `y·(mean(y²)+1e-6)^-½·weight · sigmoid(z)` | ok |
| Norms e dtypes | `y.astype(q.dtype)` → a ref sai bf16; `A_log/dt_bias` BF16→f32 | sem +1; saída em f32 (ver §5, recomendação) | ok |

A emulação bf16 de `softplus`/`sigmoid` (`gdn.rs:384-402`) reproduz a semântica do MLX (cada etapa arredondada no dtype de entrada) e **não** é encaixe numérico: sem ela o `rec_state` isolado ficava ~2e-3 e caiu para ~2.1e-7 (relato do worker, condizente com a magnitude das etapas bf16). Nenhum limiar foi afrouxado para acomodar isso.

## 5. Problemas encontrados

| # | Severidade | Onde | Descrição / correção exigida |
|---|---|---|---|
| P1 | Baixa (ambiente) | processo `ollama serve` PID 88800 (`pgrep -fl`), API `{"models":[]}` | A convenção proíbe Ollama ativo durante as ondas. Hoje nenhum modelo está carregado (impacto de RAM ~nulo) e os gates passaram. **Recomendação (não bloqueia):** encerrar o Ollama antes das ondas C/D, em especial S5a/S5b/S8, que medem RSS e tempo. |
| P2 | Baixa (qualidade) | `gdn.rs:132-135` (`forward`) | O caminho completo mantém `q/k/v/y` em f32 puro, enquanto a ref arredonda `l2norm → x.dtype`, `y → q.dtype` e o resultado do `SigmoidRMSNormGated → hidden_states.dtype`. É provável que isso explique boa parte do `rel_l2≈6e-3` do `gdn_out`. **Recomendação:** expor o caminho completo por `Precision::{F32,Bf16Emu}` (S0 já fornece `round_bf16`) e reportar os dois modos; tende a baixar o `gdn_out` para ~1e-3. Não viola o aceite (limite 1e-2 cumprido). |
| P3 | Informativo | `engine/crates/model/src/real_forward.rs:290,337,468` | 3 warnings de build (`unused_parens`, `unused variable`) em arquivo **fora** da lista da S3c; não alterados, conforme exigido. Encaminhar ao dono do arquivo. |
| P4 | Informativo | `parity_s3c_gdn.rs:194-217` | A auto-consistência deu exatamente `0.0` porque o caminho é determinístico e o conv usa só linhas ≤ t (esperado, não é trapaça); o teste continua válido para detectar bugs de estado, pois `split` reaproveita o mesmo `GdnState`. |

Nenhum item de severidade média/alta; nenhum aceite violado.

## 6. Conclusão

Todos os comandos de gate rodados por mim passaram, os 6 critérios numéricos do aceite foram atingidos com folga (pior número: `gdn_out` 6.03e-3 vs 1e-2), os limiares estão exatos aos do plano, os dumps conferem com o manifest e não há trapaça. Os achados são recomendações e observações de ambiente.

VERDICT: PASS
