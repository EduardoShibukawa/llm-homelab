# Juiz S4b — QSA denso + RoPE parcial + KV cache

**Modelo juiz: opencode/mimo-v2.6-flash-free**

Raiz: `/Users/shibuka/Projetos/llm-homelab`
Leidos: plano (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, convenções §linhas 97-107, seção S4b linhas 344-365, tabela §3 linha S4b), spec (`docs/tasks/_worker_specs/S4b.md` + `COMMON.md`), relatório do worker (`docs/tasks/_worker_reports/S4b.md`), código (`qsa.rs`, `kvcache.rs`, `tests/parity_s4b_qsa.rs`), `compare_S4b.json` e a referência MTPLX (`/tmp/mtplx-clean-v2/mtplx`).

## Comandos rodados (pelo juiz) e saídas

### 1. Gate de paridade (falha)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4b_qsa -- --ignored --nocapture
```

Cauda relevante (24 linhas JSON, só as falhas + final):

```text
{"test":"S4b.P2.layer_07.prefill.F32","tensor":"qsa_out","rel_l2":0.01107448032663754,"max_abs":0.014703452587127686,"cos":0.9999388469864434,"pass":false}
{"test":"S4b.P2.layer_07.prefill.Bf16Emu","tensor":"qsa_out","rel_l2":0.010951397446169414,"max_abs":0.015380859375,"cos":0.999940057432838,"pass":false}
Error: S4b parity failed for 2 tensor(s): [...]
test parity_s4b_qsa_p2_prefill_and_decode_layers_3_and_7 ... FAILED
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.18s
error: test failed, to rerun pass `-p model --test parity_s4b_qsa`
```

### 2. Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace
```

```text
model (lib): test result: ok. 38 passed; 0 failed; 5 ignored
parity_s4b_qsa: test result: ok. 0 passed; 0 failed; 1 ignored
... (todos os demais binários: ok, 0 failed; nenhum teste --ignored executado)
```

### 3. Unidades da fatia (sem ignore, dentro do workspace)

```bash
cargo test -p model --lib
```

```text
test kvcache::tests::append_is_contiguous_and_head_major_view_matches_reference ... ok
test kvcache::tests::append_rejects_bad_shapes_and_context_overflow ... ok
test qsa::tests::rope_at_zero_is_identity_and_rotation_preserves_norm ... ok
test result: ok. 38 passed; 0 failed; 5 ignored; finished in 0.05s
```

### 4. JSON de paridade gerado pelo teste (reexecutado por mim)

```bash
python3 -c "import json; r=json.load(open('docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4b.json')); print(len(r), sum(x['pass'] for x in r), sum(not x['pass'] for x in r))"
```

```text
24 22 2
```

## Tabela de critérios de aceite (plano S4b)

| Critério (limiar) | Resultado | Evidência (medida por mim) |
|---|---|---|
| Gate `parity_s4b_qsa -- --ignored` verde | **FALHA** | `test result: FAILED. 0 passed; 1 failed` |
| q/k pós-RoPE `rel_l2 ≤ 1e-2` (camadas 3 e 7, prefill e decode, F32 e Bf16Emu) | OK | 8/8 PASS; pior caso `layer_07.prefill.Bf16Emu q_post_rope = 0.0037719771` |
| `qsa_out` (entrada = `qsa_in`) `rel_l2 ≤ 1e-2` | **FALHA** | camada 3 ok (pior 0.0083302230); **camada 7 prefill: F32 0.0110744803 e Bf16Emu 0.0109513974 (> 1e-2)**; decode camada 7 ok (0.0070812034 / 0.0050566519) |
| Decode com cache de P2 `rel_l2 ≤ 1e-2` | OK | 8/8 PASS (q, k e qsa_out dos dois layers/modos); pior `qsa_out` decode = 0.0070812034 |
| Unitário: RoPE pos 0 identidade; norma preservada ±1e-6 na posição p | OK | `rope_at_zero_is_identity_and_rotation_preserves_norm ... ok` (identidade por `assert_eq!`; norma em f64 com tol relativa 1e-6; trecho ≥64 intacto) |
| Unitário KV cache (contiguidade, head-major, estouro de 2048) | OK | 2 testes `kvcache::tests::* ... ok` |
| `cargo test --workspace` verde (sem `--ignored`) | OK | todos os `test result: ok`, 0 failed |
| JSON `compare_S4b.json` gravado com linha JSON por tensor | OK | 24 relatórios, 22 `pass:true`, 2 `pass:false` (nada maquiado) |

## Trapaças — procuradas e não encontradas

- **Limiar relaxado?** Não. `parity_s4b_qsa.rs:12` → `REL_L2_LIMIT: f64 = 1e-2`, exatamente o do plano; o cálculo usa `harness_io::metrics::rel_l2` oficial (`:58`).
- **Resultado forçado a passar?** Não. O teste falha de verdade (`ensure!` sobre `failures`, `:166-171`) e o worker reportou o FAIL honestamente no `worker_done`.
- **`#[ignore]` indevido?** Não. `#[ignore]` só no teste de paridade (`:107`), exigido pelo gate (`-- --ignored`); as unidades de RoPE/KV cache **não** têm ignore e rodam no workspace.
- **Cópia da ref como saída / valores hard-coded?** Não. `qsa.rs` calcula a partir dos pesos do pack via `QLinear`/`read_f32_tensor`; nenhum `.npy` de referência é lido no caminho de forward (só no teste, para comparação).
- **f32 de peso >64 MB?** Não. Dequant é por linha (`QLinear::forward`); os maiores vetores f32 do QSA são ativações (`q/gate/attended`, `qsa.rs:153-154,189`) e normas de 256 elems (`:55-56`).
- **+1 em norms?** Não. `rms_norm_in_place` usa o peso do pack como está (`qsa.rs:267`) — correto, o pack já foi sanitizado no E5 (convenção §3 linha "Todas").
- **Arquivos fora da lista editável?** Não detectado. Janela da S4b (03:23–05:19): só `engine/crates/model/src/qsa.rs`, `src/kvcache.rs`, `tests/parity_s4b_qsa.rs`, o relatório e o JSON. Fundação (`lib.rs` 00:01, `qlinear.rs` 23:57, `precision.rs` 23:55, `real_forward.rs` 22:27, `Cargo.toml` 00:01, `harness_io/*` ≤00:24) intocada; demais arquivos recentes pertencem a outras fatias (S3a/S3b/S3c/S4a/S6b).
- **`cargo clean` / toques proibidos?** Nenhum indício; `/Users/shibuka/Projetos/mtplx` intocado (só leitura da referência limpa em `/tmp/mtplx-clean-v2`).

## Fidelidade à referência MTPLX (tabela §3, linha S4b)

Verificado contra `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py`, `attention_math.py` e `config.json` do pack:

| Ponto | Referência | Implementado | OK? |
|---|---|---|---|
| `rot=64` | `partial_rotary_factor: 0.25` × `head_dim: 256` (config:2388,2304) | `ROTARY_DIM = 64` (`qsa.rs:14`) | OK |
| θ=1e7, `attention_scaling=1.0` | `rope_theta: 10000000`, `rope_type: "default"` (config:2403,2405; `qwen4_exp.py:191-213` → `1.0/freq, 1.0`) | `ROPE_THETA = 10_000_000` (`qsa.rs:16`) | OK |
| RoPE parcial não-interleaved | `emb=concat(ang,ang)`; `rotated=concat(-x2,x1)` (`qwen4_exp.py:299-311,442-457`) | `rope_tables` concat implícito + `rotate_half` (`qsa.rs:285-312`) | OK |
| mRoPE intercalado ≡ RoPE simples em texto | `qwen4_exp.py:26-29` | caminho de texto puro | OK |
| GQA 16/2 | `num_attention_heads: 16`, `num_key_value_heads: 2` (config:2380,2384) | `NUM_HEADS=16`, `NUM_KV_HEADS=2`, kv = `h/8` (`qsa.rs:12-13,196`) | OK |
| scale 1/16 | `self.scale = head_dim**-0.5` (`qwen4_exp.py:4893`) | `ATTENTION_SCALE = 1.0/16.0` (`qsa.rs:17`) | OK |
| split q/gate por cabeça | `q, gate = mx.split(q.reshape(B,S,n_heads,-1), 2, axis=-1)` (`:4978`) | primeiros 256 = q, seguintes 256 = gate por cabeça (`qsa.rs:152-164`) | OK |
| q/k RMSNorm por cabeça, eps 1e-6, antes do RoPE | `self.q_norm(q)`/`k_norm(k)` depois do split, antes do rope (`:4985-4994`); `rms_norm_eps: 1e-06` | `rms_norm_in_place` com `RMS_NORM_EPS=1e-6` (`qsa.rs:254-270`) | OK |
| Máscara causal / decode | `S>1: tpos<=qpos`; decode `mask=None` (`:5219-5231`) | `visible_tokens = pos_start+row+1` (`qsa.rs:202`) | OK |
| gate no output | `return _linear(self.o_proj, attention_gate(out, gate))` (`:5244`; `attention_math.py:39-45` = `output * sigmoid(gate)`) | `attended·sigmoid(gate)` antes do `o_proj` (`qsa.rs:208-218`) | OK |
| denso ≤2048 / indexer não computar | `qwen4_exp.py:4589-4590` | `bail!` em `check_append` se >2048 (`kvcache.rs:86-91`) | OK |
| KV cache contíguo | `cache.kv.update_and_fetch` (`:5226-5243` contexto; `QSACache` `:3087-3170`) | `KvCache` append contíguo `[token, kv_head, head_dim]` + visões head-major | OK |

## Problemas encontrados

1. **CRÍTICO (bloqueia) — gate de paridade falha em 2 tensores.**
   `engine/crates/model/tests/parity_s4b_qsa.rs` / origem numérica em `engine/crates/model/src/qsa.rs` (via de prefill multi-token da camada 7).
   - `S4b.P2.layer_07.prefill.F32` `qsa_out` `rel_l2 = 0.0110744803` > 1e-2.
   - `S4b.P2.layer_07.prefill.Bf16Emu` `qsa_out` `rel_l2 = 0.0109513974` > 1e-2.
   - Correção exigida: achar e eliminar o residual do prefill da camada 7 (q/k pós-RoPE já ficam em ≤3.8e-3, então o erro está em softmax/SDPA em f32, gate sigmoid ou o_proj no regime multi-token) até `rel_l2 ≤ 1e-2` nos dois modos, sem relaxar limiar nem alterar o teste.
2. **MENOR (recomendação, não bloqueia) — avisos de compilação no workspace**: `real_forward.rs:290,337` (parênteses desnecessários) e imports/variáveis não usados em outros crates. Não são arquivos da S4b; ficam para o dono correspondente.

O relatório do worker está **correto e honesto**: ele mesmo declarou `Status: FAIL`, preservou os números e não maquiou nada.

## Conclusão

O workspace está verde e a maioria dos aceites numéricos passa (q/k pós-RoPE, decode com cache, unidades de RoPE/KV cache, JSON completo), mas **o gate principal de paridade falha** e o critério `qsa_out rel_l2 ≤ 1e-2` **não é atingido** em `layer_07.prefill` nos dois modos de precisão. Pela regra do COMMON ("FAIL se qualquer gate falhar, qualquer aceite não for atingido"), a fatia precisa de uma rodada de correção.

VERDICT: FAIL
