# Juiz S4a — PLE (camada 1) + gather do sidecar n-gram

Modelo juiz: opencode-go/deepseek-v4-pro

## Fontes lidas

- Plano: `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (seção S4a, seção 3 linha S4a, convenções comuns).
- Specs: `docs/tasks/_worker_specs/S4a.md` e `_worker_specs/COMMON.md`.
- Relatório: `docs/tasks/_worker_reports/S4a.md`.
- Código: `engine/crates/model/src/ple.rs`, `engine/crates/model/tests/parity_s4a_ple.rs`, e fundação S0 reusada (`ops.rs::grouped_rmsnorm`, `qlinear.rs::DenseBf16`, `precision.rs::round_bf16`, `loader/src/lib.rs`).
- Referência: `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py` (`_ngram_rows_np` 5808-5851, `NGramTable`/`_SidecarGather` 5298-5439, `gather_np`/`mx.dequantize` 5738-5776, `PLELayer` 6256-6351, `GroupedRMSNorm` 688-705) e `mtplx/attention_math.py` 39-45.

## Comandos rodados (por mim)

### Gate de paridade (da fatia)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s4a_ple -- --ignored --nocapture
```

Saída relevante:

```text
{"test":"S4a","tensor":"P1/ple_rows","rel_l2":0.0,"max_abs":0.0,"cos":1.0000000000000002,"pass":true}
{"test":"S4a","tensor":"P2/prefill/ple_rows","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S4a","tensor":"P2/prefill/ple_emb","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S4a","tensor":"P2/prefill/ple_out","rel_l2":0.0066003547900007585,"max_abs":0.007923871278762817,"cos":0.9999783291660171,"pass":true}
{"test":"S4a","tensor":"P2/decode/ple_rows","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"test":"S4a","tensor":"P2/decode/ple_emb","rel_l2":0.0,"max_abs":0.0,"cos":0.9999999999999998,"pass":true}
{"test":"S4a","tensor":"P2/decode/ple_out","rel_l2":0.005116753782568661,"max_abs":0.0021852850914001465,"cos":0.9999889873245194,"pass":true}
S4a: 7 parity checks passed; report=.../compare_S4a.json
test parity_p1_p2_and_decode_against_v2 ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.07s
```

### Teste unitário (EOS no meio do prompt)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --release -p model --test parity_s4a_ple
```

```text
test ngram_rows_eos_in_the_middle_matches_numpy_reference ... ok
test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
cargo test --workspace --no-fail-fast
```

Resultado: **1 falha em `model --lib`** (`gdn::tests::recurrence_decays_updates_and_is_chunk_consistent`, `crates/model/src/gdn.rs:420`). Todos os demais targets (incluindo doc-tests de todos os crates) passam. A falha é **fora do escopo da S4a** (ver "Problemas encontrados").

## Verificação independente dos vetores esperados hard-coded

Como a captura v2 de P1 não contém `ple_rows/ple_emb/ple_out`, o teste usa um vetor esperado fixo para P1 (e outro para o teste unitário). Para descartar a trapaça "esperado copiado da própria implementação", reproduzi a função de referência `_ngram_rows_np` (cópia verbatim de `qwen4_exp.py:5808-5851`) em numpy e comparei:

- **Teste unitário sintético** (constantes `mult=[3,5,7]`, primos, ids `[11,EOS,22,33]`, prev `[EOS,10]`): o vetor de 64 linhas hard-coded no teste **bate exatamente** com a fórmula de referência (`match: True`).
- **P1** (constantes I64 reais do pack na camada 1 + `ids=[9419]`, prev `[EOS,EOS]`): o vetor de 16 linhas hard-coded bate exatamente com a fórmula (`P1 match: True`). Constantes lidas do pack: `mult=[23703573157769, 20109073645365, 8052911324071]`, `sizes` = 16 primos a partir de 10000019, `offsets` = prefixos acumulados.
- **P2 prefill** (23 tokens): a fórmula de referência reproduz `layer_01_prefill_ple_rows.npy` bit a bit (`np.array_equal == True`).

Ou seja, os valores esperados fixados no teste são genuínos (derivados da referência), não uma cópia da saída da implementação.

## Tabela de critérios de Aceite (S4a)

| # | Critério | Medido (eu) | Limite | Resultado |
|---|---|---|---|---|
| A1 | `ple_rows` P1 idêntico | rel_l2 = 0.0 (igualdade exata) | inteiro a inteiro | OK |
| A2 | `ple_rows` P2 prefill idêntico | rel_l2 = 0.0 | inteiro a inteiro | OK |
| A3 | `ple_rows` P2 decode idêntico | rel_l2 = 0.0 | inteiro a inteiro | OK |
| A4 | `ple_emb` P2 prefill | 0.0 | ≤ 1e-3 | OK |
| A5 | `ple_emb` P2 decode | 0.0 | ≤ 1e-3 | OK |
| A6 | `ple_out` P2 prefill (entrada = `ple_in`) | 0.0066003548 | ≤ 1e-2 | OK |
| A7 | `ple_out` P2 decode | 0.0051167538 | ≤ 1e-2 | OK |
| A8 | Unitário EOS no meio do prompt (sintético vs fórmula numpy) | `... ok` | igualdade exata | OK |

Todos os critérios medidos por mim; os números batem com os do relatório do worker.

## Fidelidade à referência (tabela seção 3)

- **Hash n-gram** (`_ngram_rows_np`): `ple.rs:58-102` replica `shift` (segmentação por EOS estrito antes da posição), `wrapping_mul` i64, XOR e `rem_euclid` (≡ `%` numpy para módulo positivo). Ordem das 16 cabeças (8 de n=2 seguidas das 8 de n=3), `context_len=2`, histórico `[eos,eos]`, `eos=248044`. Verificado bit a bit (A1–A3 + verificação independente acima). OK.
- **Gather/dequant do sidecar** (`ple.rs:160-189`): `ngram.weight [160003584,16]U32`, `scales/biases [160003584,4]BF16`, q4 g32 (4 words por grupo, nibble low-first), `mx.dequantize` devolve BF16 → cada valor passa por `round_bf16`. A igualdade bit a bit de `ple_emb` (rel_l2=0.0) confirma packing e arredondamento. mmap via `file.view_bytes` (loader `lib.rs:86-104`), só 64+8 bytes por linha tocados — **nunca materializa o sidecar de 12.8 GB**. OK.
- **Projeções** (`ple.rs:300-301`): `key_proj [8192,2048]` e `value_proj [2048,2048]` BF16 via `DenseBf16` (mmap, sem materializar). OK.
- **Norm** (`ple.rs:307-314`): `norm_key`/`norm_query`/`norm_conv` = `GroupedRMSNorm(8192, group 2048, eps 1e-6)` (`qwen4_exp.py:688-705`), i.e. `rms_norm(grouped,None,eps) * weight`. `grouped_rmsnorm` faz `x·rsqrt(mean(x²)+eps)·weight` por grupo de 2048. **Sem +1** nos pesos (o pack já está convertido, E5 do J1). OK.
- **Gate** (`ple.rs:316-330`): `gate = Σ(key·query)/√2048`, depois `√(max(|gate|,1e-6))·sign(gate)` e `value·sigmoid(gate)` (equivale a `attention_gate` no caminho eager, `attention_math.py:45`). OK.
- **Conv dilatada** (`ple.rs:340-357`): depthwise k=4 d=3, `conv_weight [8192,4,1]`, estado 9 (`(k-1)·d`), `silu`; `ple_out = gated + conv`. Indexação `window[t + k·3]` e estado = últimas 9 linhas reproduzem `mx.conv1d(dilation=3) + out[:, -S:]` e `cache[CONV_IDX] = window[:,-9:]` (`qwen4_exp.py:6281-6311`). Continuidade de estado validada pelo teste de decode (estado do prefill reusado, ple_out 0.0051). OK.
- **Composição**: `h = h + ple_out` antes do `attn_hc.read` é responsabilidade do `decoder.rs` (S4c); o contrato está documentado em `PleLayer::forward_with_intermediates` sem editar `decoder.rs`. OK.

## Verificação de trapaças

- **Teste real, não stub**: `parity_s4a_ple.rs` abre o pack real e os dumps v2; `ple_rows/emb/out` são computados pelo código Rust e comparados. Os únicos literais (vetor do teste unitário e vetor P1) foram **verificados por mim** contra a fórmula numpy de referência — genuínos, não copiados da implementação. OK.
- **`#[ignore]` devido**: só o teste de paridade (toca o pack), executado com `--ignored --release` sob `lockf`. O unitário roda sem `--ignored`. OK.
- **Limiares não relaxados**: exatamente os do plano (1e-3, 1e-2, igualdade exata). OK.
- **Sem cópia de ref como saída**: as entradas de comparação vêm dos dumps; a saída é do Rust. OK.
- **f32 materializado > 64 MB**: nenhum. `key_proj`/`value_proj` são `DenseBf16` (mmap); normas e `conv_weight` somam < 1 MB em f32; o sidecar é mmap e só 16 linhas são dequantizadas por token. OK.
- **Sem `RealEmbedLmHead::load`**: não usado. OK.
- **Sem `bits` do manifest em tensor BF16**: dtypes inferidos por `DType::BF16`/`U32`/`I64`. OK.
- **Sem editar arquivos fora da lista**: mtimes — `ple.rs` 03:15:56 e `parity_s4a_ple.rs` 03:15 (S4a); `lib.rs` e `Cargo.toml` em 00:01:25 (stubs S0, não tocados); `gdn.rs` 03:18:09 é de outra fatia (S3c). Nenhum acessor do loader foi editado. OK.

## Problemas encontrados

1. **[Sev. baixa — fora do escopo S4a]** `cd engine && cargo test --workspace` não está verde no momento da avaliação por causa de **outra fatia**:
   - `crates/model/src/gdn.rs:420` — `gdn::tests::recurrence_decays_updates_and_is_chunk_consistent` falha (assert `(full_y[GDN_VALUE_DIM] - 1.25).abs() < 1e-6`). `gdn.rs` é arquivo da **S3c**, modificado em 03:18:09, **após** os arquivos da S4a (03:15). Não há relatório de worker da S3c ainda (em andamento). A falha decorre do arredondamento bf16 de `softplus(a+dt_bias)` no `gdn_recurrence` (decay ≈ 0.49997 em vez de 0.5), tornando a expectativa literal `1.25` do teste inexata.
   - **Não atribuível à S4a.** Nenhum arquivo da S4a é tocado por essa falha. A correção pertence à fatia S3c (juiz da S3c deve registrar).

## Veredito

A fatia S4a fecha todos os critérios de aceite: `ple_rows` idênticos inteiro a inteiro (P1/P2/P2+decode), `ple_emb` bit-exato (dequant determinística com arredondamento bf16), `ple_out` dentro de 1e-2 (prefill e decode com continuidade de estado), e o unitário de EOS bate com a fórmula numpy de referência (que reproduzi de forma independente). O código é fiel à referência MTPLX, o sidecar é mmap (nunca materializado), sem `+1` em normas e sem edições fora do escopo. O único ponto vermelho (`cargo test --workspace`) é causado por `gdn.rs` (S3c), alterado depois da S4a e fora do seu escopo editável; não constitui falha da fatia S4a.

VERDICT: PASS
