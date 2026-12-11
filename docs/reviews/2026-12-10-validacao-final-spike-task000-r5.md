---
id: REVIEW-2026-12-10-r5
title: "Validação final (judge): Spike Fase −1 + TASK-000 (r5)"
type: review
updated: 2026-12-10
---

# Validação final (judge) — Spike Fase −1 e TASK-000, r5

Auditoria independente. Não editei código nem artefatos. Rodei os comandos de verificação, li o código-fonte e conferi os números contra os JSONs, contra o `config.json` do pack (conforme registrado no inventário) e contra o MTPLX em `/Users/shibuka/Projetos/mtplx`, commit `3e6782b2` (é o HEAD atual; extraí os arquivos com `git show 3e6782b2:<path>`).

## Veredito geral

| Entrega | Veredito | Resumo |
|---|---|---|
| **validate_results.py** | **PASS** (ferramenta corrigida) | Agora usa bytes em half, reprova acima do roofline e aceita o schema do Rust v2. O exit 1 vem só dos JSONs legados, do inválido e do mlx-c, e isso é o comportamento esperado. |
| **Spike: braços Metal (Zig / Obj-C / Rust v2)** | **PASS c/ ressalvas** | O sha bate nos 3 braços, a corretude foi gerada pelo código e os GB/s batem com o recálculo (319,8 / 319,7 / 314,5). Ressalvas: no Rust v2 os campos de schema foram acrescentados depois da execução, e o Obj-C ainda grava `0` em vez de `null`. |
| **Spike: `rust_metal_gemv_opt.json`** | **PASS** | Está marcado `invalid: true`, com `invalid_reason` correto. |
| **Spike: `rust_mlx_c_gemv_4bit.json`** | **PASS** (erro honesto) | `kernel_sha256: null`, `correctness_passed: false`, `gpu_us: null`, e uma `note` diz que o arquivo foi escrito à mão e não pelo programa. Não é benchmark. |
| **ADR-002** | **RESSALVAS** | Os números da tabela agora vêm do v2 e o mlx-c está descrito como SIGSEGV. Ainda há 2 erros factuais: a coluna "Arquivo" do Rust aponta para o JSON inválido, e o "protocolo splitmix64" não existe no `shared/README.md` nem é usado pelo Rust. |
| **TASK-000 item 19 (inventário)** | **RESSALVAS** | O JSON está corrigido nos 5 itens do r4 e no dtype `gdn_in_proj`. **O MD diverge do JSON**: o dtype continua errado e a duplicata continua lá. O gerador (`gen_ops_inventory.py`) não foi atualizado e, se for rodado de novo, reintroduz os erros. Só 14/56 têm `arquivo:linha`. |
| **TASK-000 item 20 (reestimativa)** | **RESSALVAS** | A contradição de escopo foi resolvida (fusão vai para a Fase 4) e não há semanas inventadas. Porém a tabela por componente não bate com o inventário: dá 25 por coincidência, ao incluir "Infra 2" e "MTP 1" que o próprio texto diz excluir. A rota "do zero" tem as mesmas 96 unidades que a mlx-c, mesmo somando dispatch e memory management. |
| **TASK-000 itens 7–12 (golden)** | **PASS (honestidade) / BLOQUEADO (paridade real)** | O claim falso foi removido e o `PYTHONPATH` está documentado. Continuam sendo apenas smoke tests. |
| **TASK-000 itens 13–14 (compares)** | **PASS** (sintético) | 9/9 e 8/8. |
| **VALIDATION_REPORT.md** | **RESSALVAS** | Tem contagens erradas e contradições internas (ver §5). |

---

## 1. `python3 spike/phase_minus_1/validate_results.py` (exit 1)

```
shared kernel sha256: 257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767
roofline peak_gbps_gpu: 354.23790389855105

[FAIL] mlx_c_proper.json
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - kernel_sha256 absent
[FAIL] mlx_c_proper_v2.json
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - kernel_sha256 absent
[FAIL] mlx_gemv_4bit.json
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - kernel_sha256 absent
[OK] objc_metal_gemv_opt.json
  gbps=319.75 (90.3% roofline)
  gpu_us_p50=2365.2500240132213
  kernel_sha256=257d4656b56dd110.. MATCH
[FAIL] rust_metal_chained.json
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - kernel_sha256 absent
[OK] rust_metal_chained_v2.json
  gbps=314.49 (88.8% roofline)
  gpu_us_p50=2404.833328910172
  kernel_sha256=257d4656b56dd110.. MATCH
[FAIL] rust_metal_chained_v2.prev.json
  gbps=12.72 (3.6% roofline)
  gpu_us_p50=59463.66669377312
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - kernel_sha256 absent
  - gbps missing (calc 12.72)
[FAIL] rust_metal_gemv_4bit.json
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - kernel_sha256 absent
[FAIL] rust_metal_gemv_opt.json
  gbps=574.00 (162.0% roofline)
  gpu_us_p50=1317.1249884180725
  kernel_sha256=257d4656b56dd110.. MATCH
  - gbps above roofline (162.0%) - likely measurement bug
  - correctness passed but max_err is 0.0 (suspicious)
[FAIL] rust_mlx_c_gemv_4bit.json
  - kernel_sha256 absent
  - correctness_passed=false
[FAIL] zig_metal_chained_v2.json
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - missing:timestamp
  - kernel_sha256 absent
[FAIL] zig_metal_chained_v2_naive.json
  - missing:kernel_sha256
  - missing:correctness_passed
  - missing:max_rel_err
  - missing:timestamp
  - kernel_sha256 absent
[OK] zig_metal_opt.json
  gbps=319.79 (90.3% roofline)
  gpu_us_p50=2364.917
  kernel_sha256=257d4656b56dd110.. MATCH

10 file(s) with issues
```

**Leitura:** os 3 braços válidos (Zig, Obj-C, Rust v2) saem **OK**. O validador agora pega o `rust_metal_gemv_opt.json` (>roofline) e não gera mais falso positivo de GB/s no Zig/Obj-C. Os 10 FAIL são 8 JSONs legados ou obsoletos, o inválido marcado e o erro do mlx-c. O validador ainda não lê `invalid: true` para pular o arquivo, e os legados continuam em `results/` (não foram para `results/legacy/`). Isso é cosmético, mas mantém o exit em 1 de forma permanente.

---

## 2. Spike

### 2.1 SHA do kernel

`shasum -a 256 spike/phase_minus_1/shared/gemv_4bit.metal` → `257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767`.

| Arquivo | `kernel_sha256` | Bate? |
|---|---|---|
| `zig_metal_opt.json` | `257d4656…5e767` | ✅ |
| `objc_metal_gemv_opt.json` | `257d4656…5e767` | ✅ |
| `rust_metal_chained_v2.json` | `257d4656…5e767` (`include_str!("../../shared/gemv_4bit.metal")`, `bench_chained_v2.rs:31`) | ✅ |
| `rust_metal_gemv_opt.json` | `257d4656…5e767` (mas `invalid: true`) | ✅ / inválido |
| `rust_mlx_c_gemv_4bit.json` | `null` | ✅ correto: o braço não usa o shared kernel |

### 2.2 Corretude e GB/s (bytes/kernel = 9 453 568; 80 kernels; roofline 354,24 GB/s)

| Braço | correctness / max_abs / max_rel | gpu p50 (µs) | `gbps_gpu_p50` JSON | Recalc. | % roofline | Veredito |
|---|---|---|---|---|---|---|
| Zig `zig_metal_opt.json` | true / 6,73e-4 / 2,93e-4 | 2364,9 | 319,794 | 319,79 | 90,3% | **PASS** |
| Obj-C `objc_metal_gemv_opt.json` | true / 6,01e-4 / 2,63e-4 | 2365,3 | 319,749 | 319,75 | 90,3% | **PASS c/ ressalva**: `encode_cpu_us` e `commit_wait_us` = `{p10:0,p50:0,p90:0}` e `marginal_cost_gpu_us = 0`. Continuam `0`, não `null`, para métricas não medidas (pendência do r4 não resolvida). |
| Rust v2 `rust_metal_chained_v2.json` | true / 0,2497 / 3,20e-4 (calculado no código, `bench_chained_v2.rs:293-344`, ref CPU) | 2404,8 | 314,486 | 314,49 | 88,8% | **PASS c/ ressalvas** (abaixo) |

Ressalvas do Rust v2:
- `gbps_gpu_p50`, `pct_of_roofline_gpu_p50`, `gpu_us{}`, `wall_us{}`, `bytes_per_kernel` e `note` **não existem no struct serializado** (`bench_chained_v2.rs:40-90`; o `serde_json` em `:684` só grava os campos do struct). Foram **acrescentados depois da execução**. Os valores são derivados corretamente dos dados brutos do próprio JSON (`chained_gpu_median_us`), mas não seriam reproduzidos se o programa fosse rodado de novo.
- O nome do campo é `pct_of_roofline_gpu_p50`. Zig e Obj-C usam `pct_roofline_gpu_p50`, então o schema não está unificado.
- `marginal_cost_gpu_us = 0.0` é uma constante no código (`:601`), não uma medição.
- Os dados são ChaCha8 (`:167`, `:184`, `:461`) e não splitmix64, por isso o `max_abs_err` (0,25) não é comparável com Zig/Obj-C. O `max_rel_err` é comparável.
- O host encode leva 1718 µs para 80 dispatches, contra 49 µs no Zig (~35×), e isso continua sem investigação. O wall p50 é 4792 µs, contra 2708 µs no Zig.

### 2.3 `rust_metal_gemv_opt.json`: está marcado como inválido? **Sim.**

Tem `invalid: true` e `invalid_reason: "Dispatch computes 512/4096 rows (128 TGs x 32 threads instead of N/8 x 64). GBps 574 is above roofline (impossible). Correctness fields were hand-inserted (program does not compute them). Do not use for comparison."` O motivo está correto. Os campos falsos (`correctness_passed: true`, `max_*_err: 0.0`, 574/162%) continuam no arquivo, mas ficam neutralizados pela flag e o validador reprova o arquivo.

### 2.4 `rust_mlx_c_gemv_4bit.json`: é um erro honesto? **Sim.**

- `kernel_sha256: null` (o sha enganoso do r4 foi removido), `correctness_passed: false`, `gpu_us: null` e `error` descreve o SIGSEGV.
- A `note` diz de forma explícita: "Hand-recorded after reproducing SIGSEGV (exit 139)…; not produced by the bench program. The arm uses mlx_quantized_matmul (no shared MSL kernel)."
- Ressalvas menores: (a) `gbps_gpu_p50`, `max_*_err`, `encode_cpu_us` e outros estão como `0.0` em vez de `null`. A flag `correctness_passed:false` e o `error` impedem o uso como benchmark, mas o mais limpo seria `null`. (b) O `error` ainda diz "Likely MLX C++ library bug". A causa não foi isolada e há suspeitos no próprio binding. (c) O programa (`mlx_c/src/main.rs:455,479`) ainda tem `correctness_passed = true` como placeholder e `error: None`. Se ele um dia terminar sem crash, vai gravar uma corretude falsa.

### 2.5 ADR-002 contra os artefatos

| Afirmação no ADR | Artefato | Bate? |
|---|---|---|
| sha `257d4656…` em todos os braços Metal | §2.1 | ✅ |
| Zig 319,8 GB/s, 90,3%, 2364,9 µs, wall 2708,0, encode 49,1, 100 iterações | `zig_metal_opt.json` (wall recalc. 2707,2) | ✅ |
| Obj-C 319,7 GB/s, 90,3%, 2365,3 µs | JSON | ✅ |
| Obj-C wall p50 2634,7 µs | recalc. a partir de `gbps_wall_p50` = 2627,6 µs | ≈ (diferença de 0,3%, menor) |
| **Rust 314,5 GB/s, 88,8%, 2404,8 µs, wall 4792,2, encode 1718, max_abs 0,25, max_rel 3,20e-4** | `rust_metal_chained_v2.json` | ✅ |
| **Linha "Arquivo de resultado" da coluna Rust = `rust_metal_gemv_opt.json`** | Os números da coluna vêm de `rust_metal_chained_v2.json`; o arquivo citado é o inválido | ❌ (a nota abaixo da tabela corrige, mas a célula está errada) |
| Single kernel Rust 17,8 µs / 531 GB/s* | v2: 17,62 µs → 536 GB/s* | ≈ (menor; o * para SLC é adequado) |
| **"Protocolo de dados: `shared/README.md` splitmix64 w_seed=…"** | `shared/README.md` **não menciona** splitmix64 e continua desatualizado ("tg_x[4096]", "32 outputs por simdgroup"). O Obj-C implementa splitmix64 (`objc/bench_gemv.m:104-118`); o Rust usa ChaCha8 | ❌ (pendência do r4 não resolvida) |
| MLX Python: 278 GB/s (78,5%), 80 matrizes distintas, "não é mlx-c" | `chained_avg_gbps` = 278,1; wall p50 → 280,3 (79,1%) | ✅ (caveat corrigido) |
| mlx-c: "linka e compila, SIGSEGV exit 139, nenhum benchmark válido" | JSON e r4 (reproduzido) | ✅ (corrigido) |
| Headers `fast.h:161`, `ops.h:539`, `ops.h:925`; mlx-c `3a68346` | reverificado: as 3 linhas batem e o HEAD de `third_party/mlx-c` = `3a68346` | ✅ |
| Decisão: diferença entre braços Metal < 10% → Rust | 314,5 vs 319,8 = 1,7% | ✅. O texto ainda diz "Rust … **alcançaria** performance equivalente", no condicional, quando isso já foi medido. Redação desatualizada. |
| "Próximo passo: compilar mlx-c com Xcode completo" | O binário já compila e linka; o bloqueio é o SIGSEGV | ⚠ desatualizado (o passo certo é o exemplo C mínimo, que o próprio ADR já cita em "Braço Rust + mlx-c") |

---

## 3. TASK-000

### 3.1 Compares (`--test`)

```
compare_logits_activations.py --test → 9 testes ✓, "✅ All tests passed!" (exit 0)
compare_greedy_decode.py --test     → 8 testes ✓, "✅ All tests passed!"
```
**PASS** (apenas sintético).

### 3.2 Inventário (item 19)

| Checagem | Resultado | Veredito |
|---|---|---|
| `?` = 0 | 0 no MD (`grep -c '?'` = 0) e 0 valores `"?"` no JSON | **PASS** |
| Flags/thresholds listados | JSON: `total_flags 53`, `total_thresholds 3`, listas com 53 e 3 itens, sem duplicatas | **PASS (JSON)** |
| Idem no MD | O cabeçalho diz 53 flags, mas a seção `## Flags` tem **54 linhas** `| MTPLX_…`. `MTPLX_QSA_GATHER_MAX_ROWS` continua **duplicado** no MD (MD:86 na seção Flags, com a anotação "threshold, não flag", e MD:96 em Thresholds) | **FAIL (MD)** |
| dtype `gdn_in_proj` / `gdn_in_proj_fused` | **JSON ✅**: "4-bit g64 default; linear_attn.in_proj_* NÃO está nos overrides 8-bit". `target_config.quantization` também está correto. **MD ❌**: as linhas 110-111 ainda dizem "k/v/index_qk 8-bit g64 in pack-alvo" e "k/v/index_qk_proj 8-bit g64 no pack". Isso contradiz o próprio cabeçalho do MD (linha 12), o JSON e o VALIDATION_REPORT, que afirma que foi corrigido | **FAIL (MD)** |
| `arquivo:linha` nos defaults | 14 de 56 (flags + thresholds) têm `*.py:N`. Os outros continuam genéricos | **RESSALVA** (não mudou desde o r4) |
| Gerador × artefato | `gen_ops_inventory.py` (mtime 16:15) é mais antigo que o JSON/MD (17:56). Ele **ainda contém** `MTPLX_QWEN4_HC_PREFILL_MIN_ROWS` (`:1249`), `PREFILL_DIRECT_MIN_CONTEXT = "2049"` (`:1248`) e a duplicata MAX_ROWS (`:1206` e `:1246`). As correções foram feitas à mão no JSON/MD; **regenerar desfaz as correções** | **RESSALVA** |

### 3.3 Os 5 itens do judge r4: corrigidos ou só removidos?

Conferido em `3e6782b2`:

| Item r4 | Estado agora (JSON) | Fonte MTPLX `3e6782b2` | Veredito |
|---|---|---|---|
| `MTPLX_FAMILY_CAPTURE_COMMIT` ("0 hardcoded") | **Corrigido**: default `1`, fonte `openai.py:1082` | `openai.py:1061-1082`: loop `for key in ("MTPLX_FAMILY_CAPTURE_COMMIT", …)` com `overrides.setdefault(key, "1")` na **linha 1082** | ✅ **corrigido** (valor e linha corretos; o r4 citava 1062, a linha da chave, e 1082 é a linha do `setdefault`; as duas são válidas) |
| `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` (2049) | **Corrigido**: default `32768`, com nota de que 2049 é o piso | `qwen4_exp.py:2403-2406`: `max(2049, int(os.environ.get(...) or 32768))` | ✅ **corrigido** (no JSON/MD; o gerador ainda tem 2049) |
| `MTPLX_QWEN4_HC_PREFILL_MIN_ROWS` (inventado) | **Removido** do JSON e do MD | `git grep HC_PREFILL_MIN_ROWS 3e6782b2` → vazio | ✅ **removido, que é a ação correta** (a var não existe; o gerador ainda tem a entrada) |
| `MTPLX_SKIP_VERIFY_SNAPSHOT` ("0 hardcoded") | **Corrigido**: "perfil-dependente (geração False, perfil 1)" | `generation.py:1539` `env_bool(..., default=False)`; `profiles.py:237` `"MTPLX_SKIP_VERIFY_SNAPSHOT": "1"` | ✅ **corrigido** |
| Duplicata `MTPLX_QSA_GATHER_MAX_ROWS` | **JSON**: só em thresholds (default 32), sem flag duplicada. **MD**: ainda aparece 2× | `openai.py:1180-1181` `setdefault("MTPLX_QSA_GATHER_MAX_ROWS", "32")` ✅. A entrada no JSON diz só "openai.py: setdefault" **sem linha** (o MD cita 1181) | ⚠ **corrigido no JSON, não no MD** |

Conclusão: 4 dos 5 foram **corrigidos com valor real**. Só o HC_PREFILL_MIN_ROWS foi removido, e isso está correto porque a variável é inexistente. A duplicata persiste no MD.

Achado lateral: `MTPLX_QSA_GATHER_MIN_CONTEXT` cita `qwen4_exp.py:2014`, mas em `3e6782b2` a leitura da env var está em `:2022`. O valor 16384 está correto.

---

## 4. Reestimativa (item 20)

| Checagem | Resultado | Veredito |
|---|---|---|
| Contradição de escopo | **Resolvida.** A Fase 0 tem 96 unidades (91 ops + 5 integrações) e os 25 kernels fundidos foram para a "Fase 4" com essa marcação explícita. Está coerente com `PLANO_ENGINE.md:275-288` ("kernels corretos e lentos") | **PASS** |
| Semanas inventadas | `semanas_estimadas: null` nas duas rotas. 6–10, 14–22, 23 e 54 aparecem só na tabela "REJEITADAS" | **PASS** |
| Total 25 contra o inventário | O inventário (`kernel_mtplx` ∋ `mtplx.kernels`) dá **QSA 11 + GDN 6 + HC 5 + MoE 3 = 25**. A tabela da reestimativa dá **QSA 10 + GDN 4 + HC 4 + MoE 4 + MTP 1 + Infra 2 = 25**. O total bate por coincidência, mas a decomposição não bate em nenhum componente. A tabela soma "Infra 2" (quantized_matmul/gather_qmm, que são mlx.core) e "MTP 1", e a frase logo abaixo diz que **exclui** Infra. Sem Infra, a tabela dá 23. Além disso, o texto diz que `fused_selector` (3 variantes) = 1 kernel, mas o inventário citado como fonte conta 3 | **FAIL (soma incoerente com a fonte)** |
| 96 unidades da Fase 0 | 91 ops **inclui** as 25 linhas fundidas (ex.: `hc_fused_read_v3`, `moe_fused_verify`), que o próprio documento coloca na Fase 4. Elas ficam contadas duas vezes, em Fase 0 e em Fase 4. A lista de integrações no JSON/MD tem 4 bullets (loader, tokenizer/encoder, sampling/API, paridade); a recomendação lista 5 | **RESSALVA** |
| Rota do zero | A Fase 0 do zero = **96**, igual à mlx-c, mas a rota soma "dispatch pipeline" e "memory management" como unidades adicionais da Fase 0. Devia dar ≥ 98 | **RESSALVA** |
| Premissa "MLX cobre ~80%" | Não há derivação (fonte: "qwen4_exp.py imports"). É um percentual sem base, no mesmo espírito das semanas rejeitadas | **RESSALVA** |
| Plano | `PLANO_ENGINE.md:274` ainda diz "Fase 0 … (6-10 semanas mlx-c / 14-22 semanas do zero, provisória até TASK-000 item 20)". O item 20 rejeitou esses números, mas o plano não foi atualizado | **RESSALVA** |

---

## 5. Golden 7–12

| Checagem | Resultado | Veredito |
|---|---|---|
| Claim falso "pre-existing bug in MTPLX" (`take_boundary_captures`) | Removido. O código e os prints dizem "by design … intersection empty (synthetic setup)". Confere com `qwen4_exp.py:2976-2984` em `3e6782b2` (`complete` exige `gdn` e, se `slots > 2`, `ple`; interseção entre entradas) | **PASS** |
| `PYTHONPATH` documentado | A docstring (linhas 26-27) e o VALIDATION_REPORT:30 documentam. A linha "Run:" (29) **não** inclui o prefixo `PYTHONPATH=` e o `TASK-000-harness.md` não menciona | **PASS c/ ressalva** |
| Execução | Sem PYTHONPATH: **exit 1**, `ModuleNotFoundError: No module named 'mtplx'` (item 8). Com `PYTHONPATH=/Users/shibuka/Projetos/MTPLX`: **exit 0**, 18 ✓, "ALL SMOKE TESTS PASSED! … Golden parity (items 7-12) is NOT verified. Items 9-12 are BLOCKED" | **PASS (smoke)** |
| Paridade real | Os itens 7–8 usam MockTokenizer (o tiktoken e o encoder do pack não são testados). Os itens 9–12 rodam com pesos aleatórios e sem `array_equal`/`allclose` contra referência | **BLOQUEADO** (honestamente declarado) |

**VALIDATION_REPORT.md: inconsistências que ainda existem**
- Linha 124: "17/17 compare_logits". A execução dá **9/9**.
- Linha 15: "8 Bloqueadores – 0 resolvidos, 3 parciais, 5 não resolvidos". As linhas 120-122 dizem "4 resolvidos, 1 parcial, 3 não resolvidos". O documento se contradiz.
- Linhas 12 e 40: afirmam que o dtype `gdn_in_proj` foi corrigido e que a duplicata MAX_ROWS foi removida. Isso é verdade só no JSON; o MD não foi corrigido (§3.2).
- Linha 12: "defaults de flags com linhas reais". São só 14/56.
- Linha 94: atribui a falha de `test_fixed_m4_capacity_grows…` a um "bug pré-existente no repo MTPLX". Não verifiquei nesta rodada; fica como claim sem evidência anexada.

---

## 6. O que falta (curto)

1. **Inventário MD:** corrigir as linhas 110-111 (dtype `gdn_in_proj*` = 4-bit g64) e remover a linha 86 (MAX_ROWS na seção Flags) para alinhar com o JSON. Pôr `openai.py:1181` no JSON do MAX_ROWS.
2. **`gen_ops_inventory.py`:** aplicar as mesmas correções no gerador (remover HC_PREFILL_MIN_ROWS, 2049→32768, duplicata, dtype). Sem isso, regenerar reintroduz os erros do r4.
3. **Reestimativa:** refazer a tabela por componente a partir do inventário (QSA 11 / GDN 6 / HC 5 / MoE 3), tirar Infra/MTP ou deixar de dizer que foram excluídos, separar das 91 ops as 25 fundidas (sem contagem dupla Fase 0/Fase 4), somar dispatch e memória na rota do zero e atualizar `PLANO_ENGINE.md:274`.
4. **ADR-002:** trocar a célula "Arquivo de resultado" do Rust para `rust_metal_chained_v2.json`, corrigir o "protocolo de dados" (atualizar `shared/README.md` com splitmix64 ou declarar ChaCha8 no Rust) e atualizar a redação condicional e o "compilar com Xcode".
5. **Rust v2:** emitir `gbps_gpu_p50`, `pct_roofline_gpu_p50` (mesmo nome do Zig/Obj-C), `gpu_us{}` e `wall_us{}` pelo próprio programa, em vez de acrescentar depois. Investigar os 1718 µs de encode.
6. **Obj-C / mlx-c:** usar `null` (não `0`) nas métricas não medidas. Trocar o placeholder `correctness_passed = true` em `mlx_c/src/main.rs:455`.
7. **validate_results.py / results:** pular arquivos `invalid: true` e mover os legados para `results/legacy/`.
8. **VALIDATION_REPORT.md:** corrigir "17/17" para 9/9, unificar a contagem de bloqueadores e não declarar como corrigido o que só foi corrigido no JSON.
9. **Golden 7–12:** continua pendente a paridade real (tiktoken/encoder do pack e estados de referência com `array_equal`). Pôr o `PYTHONPATH=` na linha "Run:".
