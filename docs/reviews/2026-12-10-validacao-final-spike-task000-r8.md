---
id: REVIEW-2026-12-10-r8
title: "Validação final (judge): Spike Fase −1 + TASK-000 (r8)"
type: review
updated: 2026-12-10
---

# Validação final (judge): Spike Fase −1 e TASK-000, r8

Esta é uma auditoria independente. Não editei código nem artefatos. Rodei os comandos de verificação e conferi o conteúdo contra o MTPLX em `/Users/shibuka/Projetos/mtplx`, commit `3e6782b2` (HEAD). Para isso usei `git show 3e6782b2:<path>`, porque o working tree tem modificações locais, de 14:23, em `graphbank.py`, `models/qwen4_exp.py`, `server/openai.py` e `server/request_policy.py`.

Também testei o MTPLX **limpo**. Extraí `git archive 3e6782b2 mtplx tests` para o scratchpad e apontei o `PYTHONPATH` para essa cópia. Confirmei que `mtplx.__file__` resolvia para ela.

Desde o r7 (18:37) mudaram estes arquivos: `gen_ops_inventory.py`, `op_inventory_qwen4_exp.{json,md}` (18:42), `golden_tests_task000_7_12.py` (18:38), `VALIDATION_REPORT.md` (18:39), `ADR-002` e `shared/README.md` (18:41). Os arquivos `phase0_reestimate_by_route.{md,json}` (18:26/18:27), `results/*.json` e `validate_results.py` **não mudaram**.

## Veredito geral

| # | Entrega | Veredito | Resumo |
|---|---|---|---|
| 1 | `validate_results.py` | **PASS** | A saída é idêntica à do r7. Os 3 braços válidos saem OK. O exit 1 vem de 8 legados, do braço inválido e do mlx-c. |
| 2 | Spike: Zig, Obj-C, Rust v2 | **PASS** | O sha bate nos 3. Corretude true. GB/s: 319,79 / 319,75 / 314,49. |
| 2 | `gemv_opt` inválido e mlx-c | **PASS** | `invalid: true` com motivo correto. O mlx-c registra SIGSEGV de forma honesta. |
| 2 | ADR-002 e `shared/README.md` | **PASS c/ ressalvas** | O "alcançaria" foi corrigido e as iterações (Zig 100 / Rust e Obj-C 50) estão corretas. Continuam o "Xcode" (l.131/135), a geometria antiga do kernel no README e os single-kernel GB/s levemente errados. |
| 3 | Compares `--test` | **PASS** | 9/9 e 8/8, exit 0. |
| 3 | Inventário: 4 campos-chave e `?`=0 | **PASS** | Todos os 4 conferidos @3e6782b2. `?`=0 e "desconhecido"=0. |
| 3 | Inventário: os 17 ex-"desconhecido" | **PASS c/ ressalvas** | Os 17 estão resolvidos com a linha correta, e `QSA_PREFILL_DIRECT` agora é True. Faltam a condição externa do loop da l.1061 e o `SKIP_VERIFY_SNAPSHOT="0"` forçado em openai.py:1001/1010. |
| 3 | Gerador × JSON × MD | **PASS** | A regeneração em cópia dá JSON e MD byte-idênticos. 56/56 flags e thresholds têm `arquivo:linha`. |
| 4 | Golden smoke | **PASS c/ ressalva forte** | No working tree do MTPLX: 18 ✓ e **exit 0**. No **3e6782b2 limpo**: 10 ✓ e depois **AssertionError, exit 1**. O "18/18" depende de modificações locais não commitadas. |
| 5 | Reestimativa | **FAIL (inalterada desde o r7)** | A tabela 24 = 11/6/4/3 bate com o inventário. Mas a reconciliação 24↔27 continua sem explicar nada, a frase "contagem dupla eliminada" continua falsa, e o texto fala em 5 integrações listando 4. |
| 6 | `VALIDATION_REPORT.md` | **FAIL** | Ainda diz que QSACache.state tem "5 elementos" e, no mesmo documento, "4-elementos". O "teste ajustado localmente" segue sem evidência. Os bloqueadores contam 5/1/2 contra 4/2/2 e 9 de 8. "20/56" está desatualizado (o real é 56/56). Continua o "perfil qwen4_moe". O 18/18 vale só fora do 3e6782b2. |
| 6 | `PLANO_ENGINE.md:275` | **PASS c/ ressalva** | A l.275 é coerente (96 / 24, semanas rejeitadas). Mas a **l.352** diz "Fase 0 é provisória (14–22 semanas) até o item 20", o que contradiz a l.275. O r7 deixou isso passar. |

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
EXIT=1
```

`shasum -a 256 shared/gemv_4bit.metal` dá `257d4656…5e767`, o mesmo valor. O exit 1 é cosmético: o validador não pula `invalid: true` e os legados continuam em `results/`.

## 2. Spike

| Braço | sha | correctness / max_rel | gpu p50 µs | GB/s | % roof | Veredito |
|---|---|---|---|---|---|---|
| Zig `zig_metal_opt.json` | ✅ | true / 2,93e-4 | 2364,9 | 319,79 | 90,3 | PASS |
| Obj-C `objc_metal_gemv_opt.json` | ✅ | true / 2,63e-4 | 2365,3 | 319,75 | 90,3 | PASS (encode e marginal com `0` em vez de `null`, menor) |
| Rust `rust_metal_chained_v2.json` | ✅ | true / 3,20e-4 | 2404,8 | 314,49 | 88,8 | PASS (o campo se chama `pct_of_roofline_gpu_p50`, diferente do dos outros braços, menor) |
| `rust_metal_gemv_opt.json` | ✅ | — | 1317 | 574 (162%) | — | PASS como **inválido**: o motivo (512/4096 linhas despachadas) está registrado |
| `rust_mlx_c_gemv_4bit.json` | `null` | false | — | — | — | PASS: SIGSEGV registrado como "hand-recorded" (usa `0.0` em vez de `null`, menor) |

**ADR-002** (alterado às 18:41):
- ✅ A l.77 aponta para `shared/README.md`, e o protocolo está lá: splitmix64 para Zig e Obj-C, ChaCha8 para Rust.
- ✅ A l.95 (319,8 / 314,5 / 319,7), a l.97 (% roofline) e a l.101 (iterações 100/50/50) batem com os JSONs.
- ✅ A l.125 já não diz "alcançaria". Agora cita os 88,8% / 314,5 GB/s medidos.
- ⚠️ A l.131 e a l.135 continuam com "compilar mlx-c com Xcode completo". O binário já compila; o bloqueio real é o SIGSEGV, que a própria l.113 descreve.
- ⚠️ As l.98-99 (single kernel) não batem com os JSONs. Calculei o tráfego por kernel a partir do chained do Zig: 9,4536 MB por kernel.

  | Braço | Single kernel no JSON | GB/s calculado | ADR |
  |---|---|---|---|
  | Rust | 17,62 µs | 536 GB/s | 17,8 µs / 531 |
  | Obj-C | 17,21 µs | 549 GB/s | 17,4 µs / 544 |

  A diferença é menor e todos os valores levam asterisco, mas não são os medidos.

**`shared/README.md`** (alterado às 18:41):
- ✅ "Iterações: Zig 100; Rust/Obj-C 50" está corrigido.
- ⚠️ A seção do kernel continua com a geometria antiga: "tg_x[4096]", "Simdgroup (32 lanes) per output tile" e "Each simdgroup computes 32 consecutive output elements". O `gemv_4bit.metal` não tem `tg_x`; usa `NUM_SIMDGROUPS = 2` e `ROWS_PER_SIMDGROUP = 4` (l.33-34). O layout "w_quant [N, K/2] bytes" também diverge do ADR l.75 ("w uint32 [N,K/8]"). O conteúdo é equivalente em bytes, mas a descrição é diferente.

## 3. TASK-000

### 3.1 Compares

```
compare_logits_activations.py --test → 9 ✓, "✅ All tests passed!", exit 0
compare_greedy_decode.py     --test → 8 ✓, "✅ All tests passed!", exit 0
```
**PASS.** As cópias em `scripts/compare_*.py` continuam diferentes das de `TASK-000-artifacts/`, e a cópia canônica ainda não foi definida (herdado).

### 3.2 Inventário: os campos-chave @3e6782b2

| Checagem | Fonte @3e6782b2 | Inventário | Veredito |
|---|---|---|---|
| `?` = 0 | — | JSON 0, MD 0. "desconhecido" também 0 | PASS |
| Contagens | — | 91 ops, 53 flags, 3 thresholds | PASS |
| `MTPLX_FAMILY_CAPTURE_COMMIT` | `openai.py:1061` `for key in (…)`, l.1082 `overrides.setdefault(key,"1")`. Módulo: `generation.py:423` `default=False` | `1` @1082 (loop l.1061); módulo `False @ generation.py:423` | PASS |
| `MTPLX_SKIP_VERIFY_SNAPSHOT` | `generation.py:1539` `env_bool(default=False)`; `profiles.py:237` `"1"` no dict `NATIVE_MTP_60_FAST_PATH_ENV` (l.219); `openai.py:407` `FAST_PATH_ENV = dict(...)` | "perfil-dependente", citando as três linhas e o dict correto | **PASS c/ ressalva**: o inventário omite que `openai.py:1001` e `openai.py:1010` forçam `overrides["MTPLX_SKIP_VERIFY_SNAPSHOT"] = "0"` (atribuição direta, não setdefault). A l.1001 vale para o modo mtp com estratégia fora da safe-list; a l.1010 vale para `generation_mode == "mtp" and _served_model_type_is_qwen4_exp(args)`. Ou seja, **para o alvo qwen4_exp em modo mtp o valor efetivo no servidor é `0`** |
| `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` | `qwen4_exp.py:2406` `int(env or 32768)` dentro de `max(2049, …)` | 32768 @2406 | PASS (no working tree a linha virou 2407, porque há um import local a mais; o inventário cita corretamente o 3e6782b2) |
| `MTPLX_QSA_GATHER_MAX_ROWS` | `openai.py:1181` `setdefault(…,"32")` | só threshold, 32 @1181 | PASS (ressalva menor: a condição `qwen4_ple_arch` não aparece no threshold) |
| `arquivo:linha` | — | **56/56** | PASS |

### 3.3 Inventário: os 17 ex-"desconhecido" do r7

Conferi cada linha em `git show 3e6782b2:mtplx/server/openai.py`:

| Grupo | Flags | Inventário | Fonte | Veredito |
|---|---|---|---|---|
| Loop l.1061-1082 | `FUSED_HC_V3`, `FUSED_GDN_INPROJ`, `FUSED_GATE_UP`, `FUSED_GDN_CONVNORM`, `FUSED_GDN_STEP`, `FUSED_CONVNORM_VERIFY`, `QSA_GATHER` | `1` @1082. O módulo `"0"` aparece em `default_modulo` (por exemplo `FUSED_HC_V3` @2654, `FUSED_GDN_INPROJ` @1980, `QSA_GATHER` @2005) | Igual | **PASS**. Ressalva: `default_condicao` é `null`, mas o loop está dentro de `if _served_model_type_is_qwen4_exp(args)` (l.1011) e depende de `os.environ.get(key) is None` |
| `lane_defaults` l.1095-1108 → loop l.1130/1132 | `BATCHED_TARGET_DISTRIBUTIONS`, `COMPILED_MTP_PREPARE`, `RELAXED_DRAFT_TIES`, `OPDIET`, `PLE_PREFILL_LOOKAHEAD`, `PLE_FIRST_GATHER_EARLY`, `SESSION_BANK_SHED_BOUNDARIES`, `SESSION_BANK_PROTECTED_TERMINAL` | `1` @1132, condição `qwen4_ple_arch` | Igual | **PASS**. Ressalva menor: `COMPILED_MTP_PREPARE` e `RELAXED_DRAFT_TIES` caem quando `load_mtp=False` (`_QWEN4_MTP_HEAD_LANE_KEYS`, l.1458; filtro l.1126-1128), e isso não é anotado |
| Append condicional l.1119 | `M4_STAGE3` | `1`, condição `qwen4_ple_arch ∧ opt_in(FUSED_GATE_UP) ∧ stage3_geometry` | Igual | PASS |
| setdefault multilinha l.1163 | `VERIFY_GLUE_ITEMS` | `qsa_rope,qsa_rope_idx`, condição `FIXED_M4_VERIFY` | Igual | PASS |
| Default do módulo | `QSA_PREFILL_DIRECT` | `True @ kernels/qsa_prefill_direct.py:310` | `_env_flag(…, default=True)` | **PASS** (o r7 viu `0`; agora está correto) |
| Condicionais (r7) | `M4_ROUTED_*` @1150, `ROUTE_KERNEL` @1155, `VERIFY_GLUE` @1161, `QSA_M4_FUSED_KV_GATHER` @1176, `FRSPEC_DRAFT` @1184, `FRSPEC_VOCAB` @1189, `DRAFT_K20_PRESCATTER` @1199 | Todas com `default_condicao` preenchida | Igual | PASS |

Também chequei por script todos os `arquivo:linha` de `default_source` e `default_modulo` contra o 3e6782b2. Todos apontam para a linha que lê a flag, seja pelo nome literal, seja por uma constante `ENV`/`ENV_FLAG` que conferi (`gdn_prefill_prework.py:50`, `gdn_gated_norm.py:33`, `hc_prefill.py:47`, `qwen4_moe_prefill_combine.py:41`, `ple_prefill_lookahead.py:96`, `ple_row_gather.py:87`, `session_bank.py:208/240`).

**Reprodutibilidade:** rodei uma cópia de `gen_ops_inventory.py` com a l.1451 apontando para o scratchpad. Exit 0, e `cmp` deu **JSON idêntico e MD idêntico**. **PASS.** O `op_inventory_qwen4_exp.py` antigo (13:54) continua na pasta, sem uso (herdado).

## 4. Golden smoke

```
$ PYTHONPATH=/Users/shibuka/Projetos/mtplx /Users/shibuka/Projetos/mtplx/.venv/bin/python \
    docs/tasks/TASK-000-artifacts/golden_tests_task000_7_12.py --test
… 18 linhas ✓ …
ALL SMOKE TESTS PASSED!
EXIT=0
```

O comando pedido passa: **18 ✓, exit 0**. O desempacotamento da l.968 foi corrigido para tratar os casos de 4 e 5 elementos (l.966-977).

**Ressalva forte: isso não é reprodutível no 3e6782b2.** O `PYTHONPATH` acima aponta para o working tree, e o `qwen4_exp.py` local troca `ArraysCache` por `OwnedRecurrentStateCache` nas camadas GDN/PLE (diff l.6974-6985, mais o suporte em `graphbank.py`). Esse diff não está commitado. Com o 3e6782b2 limpo:

```
$ PYTHONPATH=<scratch>/mtplx_3e …/.venv/bin/python golden_tests_task000_7_12.py --test
… 10 ✓ …
  File "golden_tests_task000_7_12.py", line 656, in test_qsa_mid_block_snapshot
    assert state is not None, f"QSA layer {idx} state not captured at boundary"
AssertionError: QSA layer 3 state not captured at boundary
EXIT=1
```

No 3e6782b2, `take_boundary_captures` **não** devolve vazio. O teste então entra no ramo `else` (l.650-657) e falha, porque o estado QSA da camada 3 é `None`. Com o working tree, a interseção vem vazia e o teste passa pelo caminho "by design". O resultado depende, portanto, das modificações locais. Isso contradiz o cabeçalho do VALIDATION_REPORT ("Commit MTPLX: 3e6782b2") e a nota "interseção vazia por design" da l.648.

Pytest do MTPLX (`tests/test_qwen4_exp_capture_commit.py`): **27 passed** tanto no working tree quanto no 3e6782b2 limpo.

## 5. Reestimativa (item 20)

Os `phase0_reestimate_by_route.{md,json}` **não mudaram desde o r7**.

| Checagem | Resultado | Veredito |
|---|---|---|
| Tabela × inventário | Recontei no JSON atual: `kernel_mtplx` começa com `mtplx.kernels` em 24 ops = QSA 11 + GDN 6 + HC 4 + MoE 3. **Bate.** | PASS |
| Semanas | `semanas_estimadas: null`. 6-10 / 14-22 / 23 / 54 aparecem só como REJEITADAS | PASS |
| **Reconciliação 24 vs 27** | O exemplo continua sendo "qsa_indexer_select: contagem por componente = 3, contagem por mtplx.kernels = 3", ou seja, diferença zero, que não explica nada. "Não agrupa variantes" contradiz a tese de que o 27 "contava variantes separadamente". A diferença real (HC 6→4, MTP 1→0, segundo o r6) não aparece | **FAIL (desonesta por omissão)** |
| **Contagem dupla** | O texto diz que "as 24 ops fundidas NÃO são contadas nas 91 ops da Fase 0". **É falso:** as 24 são linhas do mesmo JSON de 91 ops (24 ⊂ 91). O correto seria: "as 24 aparecem nas 91 como op não fundida; na Fase 4 a fusão é retrabalho" | **FAIL** |
| **4 vs 5 integrações** | O MD e o JSON listam 4 integrações (Loader, Tokenizer/Encoder, Sampling/API, Paridade), mas somam "91 + 5 = 96". O VALIDATION_REPORT lista outras 5 (loader, tokenizer, encoder, API, paridade, sem sampling). 91 + 4 = 95 | **FAIL (aritmética)** |
| Rota do zero | "Mesmas 96, esforço diferente" é coerente. O rótulo `unidades_trabalho_adicionais_fase_0` (dispatch e memory) contradiz o "não somadas" | RESSALVA menor |
| "MLX cobre ~80%" | Continua sem derivação | RESSALVA |

## 6. VALIDATION_REPORT.md e PLANO_ENGINE.md

### `VALIDATION_REPORT.md` (18:39): **FAIL**

| Problema | Evidência |
|---|---|
| **Contradição interna em QSACache.state** | Itens abertos 3 e 6 e a seção Evidências: "QSACache.state retorna **5 elementos** (keys, values, offset, raw_keys, pooled)". A Conclusão: "unpack QSACache.state **4-elementos** @3e6782b2". A fonte @3e6782b2 (`qwen4_exp.py:3345-3357`) devolve `(*self.kv.state, raw, pooled)`, e o setter exige `len(v) == 4`: **são 4** |
| "Teste `test_fixed_m4_capacity_grows…` ajustado localmente para aceitar 5" | Sem diff e sem evidência; o pytest passa 27/27 no 3e6782b2 limpo sem ajuste nenhum |
| **"18/18 golden smoke" com cabeçalho "Commit 3e6782b2"** | Vale só com o working tree modificado. No 3e6782b2 limpo dá exit 1 (§4) |
| Contagem de bloqueadores | O Resumo diz "5 resolvidos, 1 parcial, 2 não". A tabela dá 4 resolvidos (2, 3, 4, 8), 2 parciais (1, 7) e 2 não resolvidos (5, 6). A Conclusão soma 5 + 1 + 1 + 2 = 9 de 8 |
| "20/56 flags/thresholds com `arquivo:linha`" e "marca honestamente 'não encontrado…'" | Desatualizado: o inventário atual tem **56/56** e zero "desconhecido". O relatório subestima o trabalho feito e descreve um estado que já não existe |
| "profiles.py:237 define '1' no **perfil qwen4_moe**" | Errado. É o dict `NATIVE_MTP_60_FAST_PATH_ENV` (o inventário já corrigiu isso). A ressalva do `"0"` forçado em openai.py:1010 também não aparece |
| Bloqueador 4 RESOLVIDO ("contagem dupla eliminada", "24 vs 27 reconciliado", "5 integrações") | Ver §5: as três afirmações continuam falsas ou inconsistentes |

### `PLANO_ENGINE.md`

- **l.275: PASS.** "96 unidades trabalho; TASK-000 item 20 rejeitou semanas — 91 ops + 5 integrações = 96; Fase 4: 24 kernels fundidos" é coerente com a reestimativa. Herda o problema 4 vs 5 integrações.
- **l.352: contradição.** "Na rota do zero, a Fase 0 é provisória (14–22 semanas) até o item 20 da TASK-000." O item 20 já rejeitou essas semanas (l.275 e a própria reestimativa). A tabela "Cronograma por rota" (l.346-350: 12-18 / 20-30 sem…) é derivada "da soma das fases" e, portanto, ainda carrega semanas que o item 20 rejeitou. O r7 afirmou que não sobrava nenhum "14-22" no PLANO, o que estava errado.

## 7. O que falta (curto)

1. **Golden smoke reprodutível:** ou commitar (ou documentar como pré-requisito) o diff `OwnedRecurrentStateCache` do MTPLX, ou ajustar o teste do item 10 (l.650-657) para o comportamento do 3e6782b2. Depois rodar contra a cópia limpa e só então declarar 18/18 @3e6782b2.
2. **VALIDATION_REPORT:** QSACache.state → 4 elementos em todo o documento; remover o "teste ajustado localmente"; bloqueadores 4/2/2 de forma consistente; 20/56 → 56/56; "perfil qwen4_moe" → `NATIVE_MTP_60_FAST_PATH_ENV`; deixar explícita a dependência do working tree no 18/18.
3. **Reestimativa:** reescrever o 24↔27 com a diferença real (HC 6→4, MTP 1→0) ou tirar a seção; reformular a contagem dupla (24 ⊂ 91; Fase 4 = retrabalho de fusão); fechar 4 ou 5 integrações e propagar para o PLANO l.275 e o VALIDATION_REPORT.
4. **PLANO_ENGINE l.352 e o cronograma l.346-350:** remover "14–22 semanas provisórias" ou marcar como rejeitado, coerente com a l.275.
5. **Inventário (menor):** anotar em `SKIP_VERIFY_SNAPSHOT` o `"0"` forçado em openai.py:1001/1010 (efetivo para qwen4_exp em mtp); preencher `default_condicao` do loop l.1061 (`_served_model_type_is_qwen4_exp`, l.1011) e do threshold `GATHER_MAX_ROWS` (`qwen4_ple_arch`); anotar o filtro `load_mtp` (l.1126-1128).
6. **ADR-002 e README (menor):** trocar o "Xcode" (l.131/135) pelo bloqueio SIGSEGV; corrigir os single-kernel GB/s (Rust 17,6 µs / 536, Obj-C 17,2 µs / 549); atualizar a geometria do kernel no README (2 simdgroups/TG, 4 linhas/simdgroup, sem `tg_x`).
7. **Herdados:** fazer o validador pular `invalid: true` e mover os legados para `results/legacy/`; usar `null` em vez de `0` no Obj-C e no mlx-c; unificar `pct_roofline_gpu_p50` no Rust; definir a cópia canônica dos `compare_*.py`; arquivar o `op_inventory_qwen4_exp.py` antigo. A paridade golden real (itens 7-12) continua BLOQUEADA.
