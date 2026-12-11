# Juiz S4b — QSA denso + RoPE parcial + KV cache (rodada 2 / pós-correção)

**Modelo juiz: opencode/mimo-v2.6-flash-free**

Raiz: `/Users/shibuka/Projetos/llm-homelab`
Lidos: plano (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, convenções §linhas 97-107, seção "### S4b" linhas 344-365, tabela §3 linha S4b), specs (`docs/tasks/_worker_specs/S4b.md` + `COMMON.md`), relatório do worker (`docs/tasks/_worker_reports/S4b.md`), veredito anterior (`docs/tasks/_judge_reports/S4b.attempt1.prev.md`), código (`engine/crates/model/src/{qsa.rs,kvcache.rs}`, `tests/parity_s4b_qsa.rs`), `compare_S4b.json`, logs `docs/tasks/_logs/S4b-worker-*.log` e a referência MTPLX (`/tmp/mtplx-clean-v2/mtplx`, MLX 0.32.2 no venv).

---

## 1. Comandos de gate rodados por mim (com saídas)

### 1.1 Gate de paridade (pack + `--release` + lock)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4b_qsa -- --ignored --nocapture
```

Cauda (24 linhas JSON; só as de maior erro + final — **todas** `pass:true`):

```text
{"test":"S4b.P2.layer_03.prefill.F32","tensor":"q_post_rope","rel_l2":0.002430101499085918,...,"pass":true}
{"test":"S4b.P2.layer_03.decode.F32","tensor":"qsa_out","rel_l2":0.0058156965675451415,...,"pass":true}
{"test":"S4b.P2.layer_03.prefill.Bf16Emu","tensor":"k_post_rope","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S4b.P2.layer_07.prefill.F32","tensor":"q_post_rope","rel_l2":0.0024512904136020437,...,"pass":true}
{"test":"S4b.P2.layer_07.prefill.F32","tensor":"qsa_out","rel_l2":0.009703208922485721,"max_abs":0.01416015625,"cos":0.9999530265874416,"pass":true}
{"test":"S4b.P2.layer_07.prefill.Bf16Emu","tensor":"qsa_out","rel_l2":0.009298806003608912,"max_abs":0.014404296875,"cos":0.9999567797437965,"pass":true}
{"test":"S4b.P2.layer_07.decode.Bf16Emu","tensor":"qsa_out","rel_l2":0.0012428063778645668,...,"pass":true}
test parity_s4b_qsa_p2_prefill_and_decode_layers_3_and_7 ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.16s
```

### 1.2 Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

```text
model (lib):            test result: ok. 39 passed; 0 failed; 5 ignored
parity_s4b_qsa:         test result: ok. 0 passed; 0 failed; 1 ignored   (roda só com --ignored, como manda o gate)
sampler:                test result: ok. 16 passed; 0 failed; 0 ignored
server api_mock:        test result: ok. 7 passed; 0 failed; 0 ignored
... (todos os demais binários/testes: ok, 0 failed; nenhum teste ignorado executado)
Doc-tests: todos ok
```

### 1.3 Unidades da fatia (sem `#[ignore]`, dentro do workspace)

```bash
cargo test -p model --lib
```

```text
test kvcache::tests::append_is_contiguous_and_head_major_view_matches_reference ... ok
test kvcache::tests::append_rejects_bad_shapes_and_context_overflow ... ok
test qsa::tests::rope_at_zero_is_identity_and_rotation_preserves_norm ... ok
test qsa::tests::mlx_qmm_dispatch_matches_the_m3_qsa_shapes ... ok
test result: ok. 39 passed; 0 failed; 5 ignored; finished in 0.07s
```

### 1.4 JSON gravado pelo teste (reconciliado por mim)

```bash
python3 -c "import json;r=json.load(open('docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4b.json'));print(len(r),sum(x['pass'] for x in r),sum(not x['pass'] for x in r))"
```

```text
24 24 0
```

Piores valores medidos por mim no JSON/regenerated pelo meu gate:

| tensor | pior caso | rel_l2 | max_abs | cos |
|---|---|---:|---:|---:|
| `q_post_rope` | `S4b.P2.layer_03.decode.F32` | 0.00311299 | 0.04203319 | 0.99999516 |
| `k_post_rope` | `S4b.P2.layer_03.decode.F32` | 0.00246272 | 0.02308177 | 0.99999697 |
| `qsa_out` | `S4b.P2.layer_07.prefill.F32` | **0.00970321** | 0.01416016 | 0.99995303 |

---

## 2. Tabela de critérios de aceite (plano S4b + spec da correção)

| Critério (limiar) | Resultado | Evidência (medida por mim) |
|---|---|---|
| Gate `lockf … parity_s4b_qsa -- --ignored --nocapture` verde | **OK** | `test result: ok. 1 passed; 0 failed` (§1.1) |
| q/k pós-RoPE vs dumps `_verify_sdpa`, `rel_l2 ≤ 1e-2` (camadas 3 e 7, prefill P2 e decode, F32 e Bf16Emu) | **OK** | 8/8 PASS; pior `q_post_rope` = 0.00311299, pior `k_post_rope` = 0.00246272 |
| `qsa_out` (entrada = dump `qsa_in`) `rel_l2 ≤ 1e-2` | **OK** | 8/8 PASS; pior `layer_07.prefill.F32` = 0.00970321, `layer_07.prefill.Bf16Emu` = 0.00929881 (era 0.01107/0.01095 na tentativa 1) |
| Decode com cache de P2 (prefill 23 + 1 token) `rel_l2 ≤ 1e-2` | **OK** | 8/8 PASS nos dois layers/modos; pior `qsa_out` decode F32 = 0.00581570; `total_tokens` conferido = 24 (`shape [1,2,24,256]`) |
| Unitário: RoPE posição 0 identidade; norma preservada ±1e-6 na posição p | **OK** | `rope_at_zero_is_identity_and_rotation_preserves_norm ... ok` (identidade por `assert_eq!`; norma em f64 com tol relativa 1e-6; trecho ≥64 intacto) |
| Unitário KV cache (contiguidade, visão head-major, estouro de 2048 → erro) | **OK** | 2 testes `kvcache::tests::* ... ok` |
| `cargo test --workspace` verde (sem `--ignored`) | **OK** | §1.2: todos `ok`, 0 failed |
| JSON `compare_S4b.json` com 1 linha JSON por tensor | **OK** | 24 relatórios, 24 `pass:true`, 0 `pass:false` |
| `bail!` para contexto > 2048 (indexer não implementado) | **OK** | `kvcache.rs:86-91` (`check_append`) + teste de overflow verde |
| Não relaxar limiar nem alterar o teste na correção | **OK** | `parity_s4b_qsa.rs:12` continua `REL_L2_LIMIT: f64 = 1e-2`; `record()` usa `harness_io::metrics::rel_l2` (`:58`); `ensure!` sobre `failures` (`:183-192`). A **única** edição do teste na rodada de correção foi um bloco opt-in de debug (`LLMH_QSA_DEBUG`, linhas 88-107), extraído do log `S4b-worker-054907.log` (`oldText` → `newText`), sem tocar em limiar, forma do tensor ou assert |

---

## 3. Trapaças — procuradas e não encontradas

- **Limiar relaxado?** Não. `1e-2` exatamente como no plano; as passagens de `qsa_out` em `layer_07.prefill` ficaram em 0.0097/0.0093 — margem pequena, mas obtida **mudando a emulação numérica**, não o corte.
- **Teste que não testa nada / stub fingindo passar?** Não. O teste carrega `qsa_in`, `qsa_*_post_rope` e `qsa_out` dos dumps v2 reais (arquivos existentes com tamanhos coerentes: `layer_0X_prefill_qsa_in.npy` = 188 544 B = 23×2048×4+128; `*_decode_qsa_k_post_rope.npy` = 49 280 B = 24×2×256×4+128), valida shapes (`check_shape`) e compara campo a campo.
- **Cópia da ref como saída / hard-coded?** Não. `qsa.rs` não referencia `.npy`, dumps ou `LLMH_*` (grep negativo); tudo sai dos pesos do pack via `QLinear`/`read_f32_tensor`. Os únicos `.npy` lidos são no teste, para comparação.
- **`#[ignore]` indevido?** Não. `#[ignore]` só no teste de paridade (`parity_s4b_qsa.rs:128`), exigido pelo gate; as unidades de RoPE/KV cache/dispatch **não** têm ignore e rodam no workspace.
- **f32 materializado > 64 MB?** Não. Maiores vetores f32 do QSA: `rounded_x` 23×2048 (188 KB), `columns` 8192×23 (752 KB), `q_post_rope` 23×16×256 (376 KB), `decoded` 2048 f32 por linha reutilizado (8 KB). Pesos quantizados entram como `&[u8]` de mmap (`pack_tensor_bytes`, `qsa.rs:383-394`), nunca copiados para f32.
- **+1 em norms?** Não. `rms_norm_in_place` (`qsa.rs:422-438`) aplica o peso do pack como está; `read_f32_tensor` (`real_forward.rs:16-41`) só desserializa bytes. Correto: o pack já vem sanitizado (E5 do plano).
- **Usar `RealEmbedLmHead::load` / campo `bits` do manifest?** Não.
- **Arquivos fora da lista editável?** **Não atribuída à S4b.** Varredura dos logs das três rodadas (`S4b-worker-025910/054907/063617.log`, eventos `edit`/`write`): só `engine/crates/model/src/qsa.rs`, `engine/crates/model/tests/parity_s4b_qsa.rs`, `docs/tasks/_worker_reports/S4b.md` e scripts em `/tmp`. A S4b usou `rustfmt --edition 2021 crates/model/src/qsa.rs` (arquivo único) justamente para não formatar o workspace (raciocínio registrado no log).
  - **Observação (fora do escopo da S4b):** há um toque em massa às **06:51:54** em dezenas de `.rs` de todos os crates (`qlinear.rs`, `lib.rs`, `gdn.rs`, `tokenizer/src/*`, `backend/src/*`, …) com *birth time* preservado. A evidência aponta para o **S3b**: `S3b-worker-063617.log` contém `cargo fmt -- crates/model/src/moe_block.rs …` com `message_end` em 06:51:21 (execução ~06:51:54), e nenhum log da S4b tem `cargo fmt` executado. Workspace segue verde; fica para o coordenador.
- **`cargo clean`, git, toque em `/Users/shibuka/Projetos/mtplx`?** Nenhum. Só leitura da referência limpa em `/tmp/mtplx-clean-v2` e dos headers/fonte do MLX (venv e `spike/…/mlx-src`, todos leitura).
- **Ollama/llama-server ativo (convenção):** `pgrep` encontrou `ollama serve` (PID 88800, app de menu), mas `ollama ps` mostra **nenhum modelo carregado** — impacto de RAM desprezível. Não iniciado pela S4b; sinalizo ao coordenador.

---

## 4. Fidelidade à referência MTPLX (tabela §3, linha S4b)

Verificado por mim em `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py`, `attention_math.py` e `config.json` do pack:

| Ponto | Referência | Implementado | OK? |
|---|---|---|---|
| `rot=64`, θ=1e7, `attention_scaling=1.0` | `head_dim**-0.5` = 1/16 (`:4893`); `_rope_inv_freq_and_scaling` com `positions=arange(0,rotary,2)`, `base**(positions/rotary)` (`:191-213`); `_rope_cos_sin` = `concat(ang,ang)` (`:299-311`) | `ROTARY_DIM=64`, `ROPE_THETA=10_000_000`, `rope_tables` com `freq_index = index % 32` e `exponent = 2*freq/64` (`qsa.rs:468-480`) | OK |
| RoPE parcial rotate_half | `rotated = concat(-x2, x1)`, só as `rot` primeiras features (`:442-457`) | `apply_partial_rope_at`: `index<32 → -x[i+32]`, `≥32 → x[i-32]`, resto intacto (`qsa.rs:453-466`) | OK |
| split q/gate por cabeça | `q, gate = mx.split(q.reshape(B,S,n_heads,-1), 2, axis=-1)` (`:4978`) | primeiros 256 = q, seguintes 256 = gate, por linha/cabeça (`qsa.rs:155-166`) | OK |
| q/k RMSNorm por cabeça antes do RoPE | `q = self.q_norm(q); k = self.k_norm(k)` após o split (`:4985-4986`) | `rms_norm_in_place` com `RMS_NORM_EPS=1e-6` (`qsa.rs:422-438`) | OK |
| GQA 16/2, kv = `h/8` | `n_heads=16`, `n_kv_heads=2` | `NUM_HEADS=16`, `NUM_KV_HEADS=2`, `KV_GROUP_SIZE=8` (`qsa.rs:11-12,19`) | OK |
| Máscara causal / decode | `tpos <= qpos` se `S>1`, senão `mask=None` (`:5219-5231`) | `visible_tokens = pos_start + row + 1` (`qsa.rs:204`) | OK |
| Denso ≤ 2048 | `if last_nb <= self.block_topk: return None` (`:4589-4590`) | `bail!` em `check_append` se `> 2048` (`kvcache.rs:86-91`) | OK |
| gate no output + o_proj | `return _linear(self.o_proj, attention_gate(out, gate))` (`:5244`; `attention_math.py:39-45`) | `attended · sigmoid(gate)` antes do `o_proj` (`qsa.rs:211-224`) | OK |
| q8 g64 nas 4 projeções | manifest `q/k/v/o_proj` q8 g64 | `GROUP_SIZE=64`, shapes validados em `Qsa::new` (`qsa.rs:18,59-85`) | OK |
| **Causa raiz da correção:** qmm desquantiza p/ bf16, qmv em float | `quantized.cpp` (fonte baixada `/tmp/mlx_quantized.cpp`) + `QuantizedBlockLoader` (`quantized.h:486-500,580-650`) | `quantized_projection` usa qmv (`rows < limite`) ou qmm com pesos `round_bf16(q*scale+bias)`, x bf16, acumulação f32, saída bf16 (`qsa.rs:279-381`) | OK |
| Limite qmv/qmm = 13 (K,N≤2048) e 15 (≤4096) em gen 15 | `get_qmv_batch_limit` em `/tmp/mlx_quantized.cpp:85-100`: `arch_gen>=15 && !='d'` → 13/15/13; **máquina = `Apple M3 Max`** (confirmado por `sysctl`) | `qmv_batch_limit` (`qsa.rs:256-265`) idêntico | OK |
| split-K alvo ~512 threadgroups | `qmm_splitk`: `bm=bn=32`, `n_tiles=ceil(N/32)`, `m_tiles=ceil(M/32)`, `split_k=max(1,512/tgs)`, `k_align=max(group,32)`, `min(K/k_align)`, `while K%(split_k*k_align)!=0 → --` (`/tmp/mlx_quantized.cpp:1120-1152`) | `qmm_split_k` (`qsa.rs:267-277`) idêntico, linha a linha | OK |
| Partials materializados em bf16 antes da redução | `array intermediate(..., x.dtype())` (`:1167`) | `total += round_bf16(accumulator)` por partição (`qsa.rs:364`) | OK |

---

## 5. Problemas encontrados

1. **MENOR (recomendação, não bloqueia) — `Precision::F32` deixou de ser f32 puro.**
   `engine/crates/model/src/qsa.rs:211` (`bf16_output_gate = precision == Bf16Emu || rows > 8`) e `qsa.rs:514` (`steel_prefill = query_rows > 8`) aplicam fronteiras bf16 **também no modo F32**; o caminho qmm (`qsa.rs:289-381`) também é bf16 nos dois modos. É fisicamente defensável (a referência MLX opera em bf16) e está documentado no comentário `qsa.rs:252-255`, mas o modo chamado "F32" já não isola a deriva f32 pura — e a S5a usa justamente F32 vs Bf16Emu para decidir o gate.
   *Correção exigida:* nenhuma para o aceite. Recomendação: registrar no relatório/plano que `F32` = "f32 com fronteiras físicas bf16 do MLX" (ou renomear), para as fatias S4c/S5a não interpretarem mal o número informativo.

2. **MENOR (imprecisão documental) — o relatório do worker diz que o teste estava "inalterado".**
   `docs/tasks/_worker_reports/S4b.md:10` afirma `tests/parity_s4b_qsa.rs … **inalterado**`, mas o arquivo tem mtime 05:54:49 (após o veredito anterior às 05:48) e o log `S4b-worker-054907.log` mostra 1 `edit` nele. Extraí o conteúdo: só o bloco opt-in `LLMH_QSA_DEBUG` (linhas 88-107) foi acrescentado — limiar, shapes e asserts intactos (verificado item a item em §2).
   *Correção exigida:* nenhuma no código; corrigir a frase do relatório para "sem alteração de limiar/asserções (apenas bloco de debug opt-in)".

3. **MENOR (recomendação) — teste de dispatch auto-referente.**
   `qsa.rs:559-567` (`mlx_qmm_dispatch_matches_the_m3_qsa_shapes`) só congita as constantes que o próprio arquivo calcula. Eu validei as constantes **contra a fonte do MLX** (§4), então não é trapaça, mas o teste sozinho não protege contra divergência futura.
   *Correção exigida:* nenhuma; sugerir citar no comentário `qsa.rs:256-257` o caminho da fonte usada (`/tmp/mlx_quantized.cpp:85-100, 1120-1152`) — o comentário já cita "MLX 0.32.2 / gen 15".

4. **MENOR (fora do escopo da fatia) — toque em massa de `.rs` às 06:51:54.**
   Várias dezenas de arquivos de outros crates tiveram mtime alterado no mesmo segundo; a evidência dos logs aponta para o `cargo fmt -- …` do **S3b** (`S3b-worker-063617.log`), não da S4b.
   *Correção exigida:* nenhuma na S4b; coordenador verificar se o `cargo fmt` do S3b reformatou arquivos alheios.

5. **INFORMATIVO — `v_post_rope` não é comparado**, embora os dumps existam (`layer_0X_{prefill,decode}_qsa_v_post_rope.npy`) e o `QsaOutput` já exponha `v`. Fora do aceite do plano; sugestão de cobertura extra.

---

## 6. Conclusão

O gate de paridade **passa 24/24** nos dois modos de precisão e nas quatro condições (prefill/decode × camadas 3/7), o workspace está **verde**, as unidades de RoPE/KV cache/dispatch rodam sem `#[ignore]`, e o único tensor que falhava na rodada anterior (`layer_07.prefill.qsa_out`, 0.01107/0.01095) caiu para **0.00970/0.00930** por emulação fiel dos kernels MLX (limite qmv 13/15 e split-K 512, ambos conferidos por mim na fonte do MLX 0.32.2 numa Apple M3 Max), e não por relaxamento de limiar ou alteração de assert — o limiar continua 1e-2 e a única edição do teste foi um bloco de debug opt-in. Não encontrei trapaça, f32 de peso >64 MB, +1 em norms, leitura de dumps no caminho de forward nem edição de arquivos alheios pela S4b. Restam apenas quatro problemas menores de documentação/cobertura, que não violam nenhum critério de aceite.

VERDICT: PASS
