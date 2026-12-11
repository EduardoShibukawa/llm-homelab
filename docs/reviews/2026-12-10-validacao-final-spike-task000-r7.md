---
id: REVIEW-2026-12-10-r7
title: "Validação final (judge): Spike Fase −1 + TASK-000 (r7)"
type: review
updated: 2026-12-10
---

# Validação final (judge) — Spike Fase −1 e TASK-000, r7

Auditoria independente. Não editei código nem artefatos. Rodei os comandos de verificação, li as fontes e conferi tudo contra o MTPLX em `/Users/shibuka/Projetos/mtplx`, commit `3e6782b2` (HEAD). Usei sempre `git show 3e6782b2:<path>`, porque o working tree tem modificações locais em `graphbank.py`, `qwen4_exp.py`, `openai.py` e `request_policy.py`.

Para testar a reprodutibilidade do inventário, rodei uma **cópia** de `gen_ops_inventory.py` com a saída redirecionada para o scratchpad. Os originais não foram tocados (mtime 18:31 preservado).

## Veredito geral

| Entrega | Veredito | Resumo |
|---|---|---|
| 1. `validate_results.py` | **PASS** | A saída é idêntica à do r6. Os 3 braços válidos saem OK. Os FAIL vêm de 8 legados, do braço inválido e do mlx-c. |
| 2. Spike: Zig / Obj-C / Rust v2 | **PASS c/ ressalvas** | O sha bate nos 3. Corretude true. GB/s: 319,79 / 319,75 / 314,49. Os resultados não mudaram desde o r6 (mesmas ressalvas de schema). |
| 2. `rust_metal_gemv_opt.json` | **PASS** | `invalid: true` com motivo correto. |
| 2. `rust_mlx_c_gemv_4bit.json` | **PASS** | Erro honesto: SIGSEGV, sha `null`, `correctness_passed: false`, "hand-recorded". |
| 2. ADR-002 | **PASS c/ ressalvas** | A remissão a `shared/README.md` agora é **verdadeira**. Continuam a redação "alcançaria" (l.125), o passo "Xcode" (l.131/135) e 531 vs ~536. |
| 2. `shared/README.md` protocolo | **PASS c/ ressalvas** | A seção "Protocolo de dados" existe e está correta (splitmix64, seeds, ChaCha8). Mas ela diz "iterações 100" (Rust e Obj-C usaram 50), e a seção do kernel continua com a geometria antiga. |
| 3. Compares `--test` | **PASS** | 9/9 e 8/8, exit 0. As cópias em `scripts/` ainda divergem das de `TASK-000-artifacts/`. |
| 3. Inventário: 4 campos-chave + `?`=0 | **PASS** | FAMILY_CAPTURE_COMMIT=1 @1082, SKIP_VERIFY_SNAPSHOT perfil-dependente, 32768 @2406, GATHER_MAX_ROWS=32 @1181 só como threshold. `?`=0. |
| 3. Inventário: restante dos defaults | **RESSALVAS (fortes)** | A heurística por prefixo saiu. Mas **17 flags marcadas "desconhecido / não encontrado em openai.py setdefault"** são definidas literalmente no `openai.py`, e `MTPLX_QSA_PREFILL_DIRECT` está com o default errado. |
| 4. Reestimativa | **RESSALVAS** | A tabela bate com o inventário (11/6/4/3 = 24). Mas a reconciliação 24↔27 se refuta sozinha, a frase "contagem dupla eliminada" é factualmente falsa e o texto fala em 5 integrações listando 4. |
| 5. `PLANO_ENGINE.md:275` | **PASS** | Coerente com a reestimativa (96 / 24, semanas rejeitadas). Não sobrou nenhum "6-10 / 14-22" no PLANO. |
| 5. `VALIDATION_REPORT.md` | **FAIL** | Diz **18/18 golden smoke**, mas o real é 17 ✓ seguido de **crash (exit 1)**. Diz que QSACache.state tem "5 elementos", mas @3e6782b2 são 4. A contagem de bloqueadores se contradiz em 3 lugares. O "teste ajustado localmente" não tem evidência. |
| 6. gerador × MD × JSON | **PASS (alinhamento)** / **RESSALVAS (conteúdo)** | A regeneração dá JSON e MD **byte-idênticos**. Os erros de conteúdo do item 3 vêm do gerador. |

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

`shasum -a 256 shared/gemv_4bit.metal` dá `257d4656…5e767`, o mesmo sha. Nenhum arquivo em `results/` mudou depois das 17:39, então as conclusões numéricas do r6 continuam valendo. O exit 1 é cosmético: vem dos legados e do inválido, porque o validador não pula arquivos com `invalid: true`.

## 2. Spike

| Braço | sha | correctness / max_rel | gpu p50 µs | GB/s | % roof | Veredito |
|---|---|---|---|---|---|---|
| Zig `zig_metal_opt.json` | ✅ | true / 2,93e-4 | 2364,9 | 319,79 | 90,3 | PASS |
| Obj-C `objc_metal_gemv_opt.json` | ✅ | true / 2,63e-4 | 2365,3 | 319,75 | 90,3 | PASS c/ ressalva (encode e marginal com `0` em vez de `null`) |
| Rust `rust_metal_chained_v2.json` | ✅ | true / 3,20e-4 | 2404,8 | 314,49 | 88,8 | PASS c/ ressalva (o campo se chama `pct_of_roofline_gpu_p50`, diferente do dos outros braços; gbps acrescentado depois da execução; encode de 1718 µs não investigado) |
| `rust_metal_gemv_opt.json` | ✅ | — | 1317 | 574 (162%) | — | PASS como **inválido** |
| `rust_mlx_c_gemv_4bit.json` | `null` | false | — | — | — | PASS (erro honesto; usa `0.0` em vez de `null`, o que é menor) |

**ADR-002:** a linha 77 diz "Protocolo de dados: documentado em `shared/README.md`", e **agora isso é verdade**. O README (18:22) tem a seção "Protocolo de dados", e conferi o código: splitmix64 com `w_seed=0xDEADBEEF` e `x_seed=0xBEEFDEAD` em `zig/src/main.zig:462,466` e `objc/bench_gemv.m:253,286`, e ChaCha8 com as mesmas seeds em `rust/examples/bench_chained_v2.rs:250-251`. Zig e Obj-C também gravam `data_protocol` no JSON. As linhas 78 e 101 (50/100 iterações) batem com os JSONs. Pendências do ADR:
- l.125: "Rust … **alcançaria** performance equivalente". Isso já foi medido (−1,7% em relação ao Zig).
- l.131 e l.135: "compilar mlx-c com Xcode completo". O binário já compila; o bloqueio real é o SIGSEGV, que a própria l.114 descreve.
- l.99: Rust single 531 GB/s, contra ~536 calculado a partir do v2 (diferença menor).

**`shared/README.md`:** a seção de protocolo está ok. Ressalvas:
- "Config padrão: … iterações 100" vale só para o Zig. Rust e Obj-C usaram 50.
- "tg_x[4096]", "Simdgroup (32 lanes) per output tile" e "Each simdgroup computes 32 consecutive output elements" estão desatualizados. O kernel usa `NUM_SIMDGROUPS = 2` e `ROWS_PER_SIMDGROUP = 4` (`gemv_4bit.metal:16,33-34`), e o próprio ADR l.75 já descreve isso corretamente.

## 3. TASK-000

### 3.1 Compares

```
TASK-000-artifacts/compare_logits_activations.py --test → 9 ✓, "✅ All tests passed!", exit 0
TASK-000-artifacts/compare_greedy_decode.py     --test → 8 ✓, "✅ All tests passed!", exit 0
```
**PASS.** As cópias em `scripts/compare_*.py` continuam diferentes (`cmp` difere na l.14/15). Elas também passam, mas `scripts/compare_logits_activations.py` imprime só 7 ✓. A cópia canônica continua indefinida.

### 3.2 Inventário: as checagens pedidas

| Checagem | Fonte @3e6782b2 | JSON / MD | Veredito |
|---|---|---|---|
| `?` = 0 | — | 0 no JSON e 0 no MD | PASS |
| Contagens e duplicatas | — | 91 ops, 53 flags, 3 thresholds; nenhum nome duplicado; nenhuma sobreposição flag × threshold | PASS |
| `MTPLX_FAMILY_CAPTURE_COMMIT` | `openai.py:1061-1082`, `for key in (…): overrides.setdefault(key,"1")`, dentro de `if _served_model_type_is_qwen4_exp(args)` (l.1011) | `1`, "openai.py:1082 (loop setdefault…)" (JSON; MD:38) | **PASS** (a regressão do r6 foi corrigida) |
| `MTPLX_SKIP_VERIFY_SNAPSHOT` | `generation.py:1539` `env_bool(…, default=False)`; `profiles.py:237` `"1"` | "perfil-dependente", com as duas linhas (JSON; MD:89) | **PASS c/ ressalva**: `profiles.py:237` fica no dict `NATIVE_MTP_60_FAST_PATH_ENV` (l.219), e não num "perfil qwen4_moe" como o texto afirma |
| `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` | `qwen4_exp.py:2406` `int(env or 32768)` dentro de `max(2049, …)` | 32768 @2406 (MD:97) | PASS |
| `MTPLX_QSA_GATHER_MAX_ROWS` | `openai.py:1181` `setdefault(…,"32")` | só threshold, 32 @1181 (MD:95); sem duplicata | PASS |
| `arquivo:linha` | — | 20/56, igual ao que o VALIDATION_REPORT declara | PASS |

### 3.3 Inventário: achados novos (os defaults que sobraram)

A heurística por prefixo foi removida, e as 17 atribuições falsas "on via openai.py" do r6 sumiram. Mas o fallback novo marca **35/53 flags** como `"desconhecido (não encontrado em openai.py setdefault)"`, e **pelo menos 17 delas estão, sim, no `openai.py@3e6782b2`**:

| Onde está na fonte | Flags que o inventário marca "desconhecido" |
|---|---|
| **O mesmo loop da l.1061-1082** que define FAMILY_CAPTURE_COMMIT=1 | `MTPLX_FUSED_HC_V3`, `MTPLX_FUSED_GDN_INPROJ`, `MTPLX_FUSED_GATE_UP`, `MTPLX_FUSED_GDN_CONVNORM`, `MTPLX_FUSED_GDN_STEP`, `MTPLX_FUSED_CONVNORM_VERIFY`, `MTPLX_QSA_GATHER` (as 7 recebem default **"1"**) |
| `lane_defaults` l.1095-1108, aplicado por `setdefault(key,"1")` na l.1132 (gate `qwen4_ple_arch`, l.1090) | `MTPLX_QWEN4_BATCHED_TARGET_DISTRIBUTIONS`, `…_COMPILED_MTP_PREPARE`, `…_RELAXED_DRAFT_TIES`, `…_OPDIET`, `…_PLE_PREFILL_LOOKAHEAD`, `…_PLE_FIRST_GATHER_EARLY`, `MTPLX_SESSION_BANK_SHED_BOUNDARIES`, `MTPLX_SESSION_BANK_PROTECTED_TERMINAL` |
| `lane_defaults.append` condicional (l.1119) | `MTPLX_QWEN4_M4_STAGE3` |
| `setdefault` em várias linhas (l.1162-1165) | `MTPLX_QWEN4_VERIFY_GLUE_ITEMS` = `"qsa_rope,qsa_rope_idx"` |

O gerador aparentemente reconhece só o loop da linha 1082 para FAMILY_CAPTURE_COMMIT, e não para os outros membros da mesma tupla. Ele também não lê listas `lane_defaults` nem `setdefault` em várias linhas.

Outros erros:
- **`MTPLX_QSA_PREFILL_DIRECT`**: o inventário diz `0` ("módulo default 0, qwen4_exp.py:2281 comment"). Na fonte, `kernels/qsa_prefill_direct.py:310` faz `_env_flag("MTPLX_QSA_PREFILL_DIRECT", default=True)`, então o default é **on**. A linha 2281 é uma docstring que fala de desligar a flag com `=0`.
- **Setdefaults condicionais apresentados como incondicionais:** `M4_ROUTED_*` (dependem de `M4_STAGE3`, l.1143), `ROUTE_KERNEL` (l.1152), `VERIFY_GLUE` (`FIXED_M4_VERIFY`, l.1159), `QSA_M4_FUSED_KV_GATHER` (l.1172-1176), `FRSPEC_DRAFT` (lm_head q8, l.1182), `DRAFT_K20_PRESCATTER`. O inventário mostra todos como `1` sem dizer de que dependem.
- Vários "desconhecido" que sobram se resolvem lendo `qwen4_exp.py`. Por exemplo, `FUSED_GDN_OUT` `or "0"` (1985), `FUSED_HC` (2649), `QSA_FLASH` (2038), `FUSED_MOE_DECODE` (2659), `QSA_DENSE_BAND_SDPA` (2198), `QSA_PREFILL` `or ""` (2315). No caso das flags do loop, o default do módulo (`or "0"`, por exemplo `FUSED_GDN_INPROJ` @1980 e `FUSED_HC_V3` @2654) é sobrescrito pelo setdefault "1" do servidor.

**Veredito do item 19:** os 4 campos-chave e o `?`=0 passam. O conteúdo geral fica com **RESSALVAS fortes**: os falsos positivos do r6 viraram falsos negativos. `?`=0 é verdade só formalmente, porque 35 flags dizem "desconhecido".

### 3.4 Gerador × MD × JSON

Rodei uma cópia do gerador (só o `output_dir` trocado para o scratchpad; ele lê `git show 3e6782b2`). Exit 0, e `cmp` dá **JSON idêntico e MD idêntico** aos artefatos. **Alinhamento: PASS.** O `op_inventory_qwen4_exp.py` antigo (13:54) continua na pasta de artefatos e em `scripts/`. Ele já não é listado como gerador, mas continua lá, o que confunde.

## 4. Reestimativa (item 20)

Recontagem a partir do JSON: `kernel_mtplx` começa com `mtplx.kernels` em **24 ops = QSA 11 + GDN 6 + HC 4 + MoE 3** (dá o mesmo resultado com `contains`, porque `_verify_inject` saiu). Distribuição total das 91 ops: QSA 23, HC 14, GDN 12, MoE 10, PLE 10, MTP 9, Infra 7, RoPE 6.

| Checagem | Resultado | Veredito |
|---|---|---|
| Tabela × inventário | MD e JSON: QSA 11 / GDN 6 / HC 4 / MoE 3 / MTP 0 / PLE 0 / RoPE 0 = 24. **Bate exatamente.** `mtplx_fused`, "Infra 2" e `swiglu_rows` sumiram | **PASS** |
| Escopo e semanas | Fusão = Fase 4. `semanas_estimadas: null`. 6-10 / 14-22 / 23 / 54 aparecem só como REJEITADAS | PASS |
| **Reconciliação 24 vs 27** | A explicação dá como exemplo o `qsa_indexer_select`, com "contagem por componente = 3, contagem por mtplx.kernels = 3 kernels distintos". Ou seja, o próprio exemplo mostra **diferença zero** e não explica nada. O critério declarado ("não agrupa variantes") contradiz a tese de que o 27 "contava variantes separadamente". Pelo r6, a diferença real entre 27 (QSA 11 + GDN 6 + HC 6 + MoE 3 + MTP 1) e 24 é **HC 6→4 e MTP 1→0**, e o texto não diz isso | **FAIL (desonesta por omissão)** |
| Contagem dupla Fase 0 / Fase 4 | O texto diz que "as 24 ops fundidas NÃO são contadas nas 91 ops da Fase 0". Isso é **falso**: as 24 são um subconjunto das 91 (é o mesmo JSON). Conceitualmente, a separação "Fase 0 implementa sem fusão, Fase 4 funde" é defensável, mas então o texto deveria dizer "as 24 aparecem nas 91 como op não fundida; na Fase 4 são retrabalho de fusão", e não negar a sobreposição | RESSALVA |
| "5 integrações" | A lista tem 4 itens (Loader, Tokenizer/Encoder, Sampling/API, Paridade). O VALIDATION_REPORT l.80 lista outros 5 (loader, tokenizer, encoder, API, paridade, sem sampling). 91 + 4 = 95 ≠ 96 | RESSALVA |
| Rota do zero | "Mesmas 96 unidades, esforço diferente" é coerente. Mas `unidades_trabalho_adicionais_fase_0` inclui dispatch e memory, que ficam fora das 96. O VALIDATION_REPORT diz "listada separadamente, não somada", o que é aceitável, mas o rótulo "unidades adicionais" contradiz isso | RESSALVA menor |
| "MLX cobre ~80%" | Continua sem derivação | RESSALVA |

## 5. VALIDATION_REPORT.md e PLANO_ENGINE.md:275

**`PLANO_ENGINE.md:275`**: "Fase 0: … (96 unidades trabalho; TASK-000 item 20 rejeitou semanas — 91 ops + 5 integrações = 96; Fase 4: 24 kernels fundidos)". Isso é coerente com a reestimativa e não sobrou nenhum "6-10 / 14-22 semanas" no PLANO. Ele herda só o problema 4 vs 5 integrações. **PASS.**

**`VALIDATION_REPORT.md`: FAIL**

| Problema | Evidência |
|---|---|
| **"18/18 golden smoke" (l.128) é falso** | `PYTHONPATH=…/mtplx …/mtplx/.venv/bin/python golden_tests_task000_7_12.py --test` → 17 ✓ e depois `ValueError: not enough values to unpack (expected 5, got 4)` em `test_mtp_snapshot_rollback` (l.968), **exit 1** |
| **"QSACache.state retorna 5 elementos (keys, values, offset, raw_keys, pooled)" (l.55, 97, 103) é falso @3e6782b2** | `qwen4_exp.py:3345-3357`: `return (*self.kv.state, raw, pooled)`. O setter exige `len(v) == 4` e a mensagem é "expects (keys, values, raw_keys, pooled)". Isso explica o crash acima |
| "Teste `test_fixed_m4_capacity_grows…` ajustado localmente" e "não se alterou o repo" (l.55, 97) | `git diff 3e6782b2 -- tests/test_qwen4_exp_capture_commit.py` está vazio e o arquivo passa como está. Reexecutei: **27 passed** (no working tree, que tem outras 4 modificações locais). A afirmação de ajuste não tem evidência |
| Contagem de bloqueadores contraditória | Resumo l.15: "5 resolvidos, 1 parcial, 2 não". Tabela: resolvidos 2, 3, 4, 8 = **4**; parciais 1, 7 = **2**; não resolvidos 5, 6 = **2**. Conclusão l.123-126: 5 + 1 + 1 + 2 = **9 de 8**, porque conta "item 19 dtypes/duplicata" como um 5º resolvido, mas isso já é o bloqueador 2/3 |
| Bloqueador 3 "RESOLVIDO" | Os 4 campos citados estão corretos ✅. Mas "removida heurística… agora marca honestamente" esconde 17 falsos "desconhecido" e um default errado (§3.3). "Profiles.py:237 no perfil qwen4_moe" está errado |
| Bloqueador 4 "contagem dupla eliminada" e "24 vs 27 reconciliado" | Ver §4: as duas afirmações estão erradas |
| "5 integrações (loader, tokenizer, encoder, API, paridade)" | Não coincide com as 4 listadas na reestimativa |
| Itens corrigidos desde o r6 | 20/56 ✅; `op_inventory_qwen4_exp.py` saiu da lista de geradores ✅; o gerador é descrito como "sem heurística por prefixo" ✅ |

## 6. O que falta (curto)

1. **Golden smoke (regressão):** corrigir `golden_tests_task000_7_12.py:968` para desempacotar os 4 elementos de `QSACache.state` `(keys, values, raw_keys, pooled)`, rodar de novo até exit 0 e só então declarar 18/18.
2. **VALIDATION_REPORT:** trocar 18/18 pelo resultado real, corrigir a descrição de QSACache.state (4 elementos), retirar o "teste ajustado localmente" (ou anexar o diff), unificar a contagem de bloqueadores em 4/2/2 e corrigir o "perfil qwen4_moe" para `NATIVE_MTP_60_FAST_PATH_ENV`.
3. **Gerador e inventário:** tratar a tupla inteira da l.1061-1082 (8 flags, não só FAMILY_CAPTURE_COMMIT), `lane_defaults` (l.1095-1132), `M4_STAGE3` (append l.1119) e o setdefault em várias linhas de `VERIFY_GLUE_ITEMS`. Corrigir `QSA_PREFILL_DIRECT` para default on (`kernels/qsa_prefill_direct.py:310`). Anotar a condição de cada setdefault condicional e ler `or "X"` em `qwen4_exp.py` para os "desconhecido" que sobrarem. Depois regenerar.
4. **Reestimativa:** reescrever a reconciliação 24↔27 com a diferença real (HC 6→4, MTP 1→0) ou tirá-la. Reformular a contagem dupla ("as 24 estão nas 91 como op não fundida; Fase 4 = retrabalho de fusão"). Fechar 4 ou 5 integrações e propagar para o PLANO e o VALIDATION_REPORT.
5. **ADR-002 e README:** atualizar "alcançaria" e o passo "Xcode" no ADR. No README, trocar "iterações 100" por "Zig 100 / Rust e Obj-C 50" e corrigir a geometria (2 simdgroups/TG, 4 rows/simdgroup).
6. **Menores herdados:** fazer o validador pular `invalid: true` e mover os legados para `results/legacy/`; usar `null` em vez de `0` no Obj-C e no mlx-c; unificar `pct_roofline_gpu_p50` no Rust; definir a cópia canônica dos `compare_*.py`; remover ou arquivar o `op_inventory_qwen4_exp.py` antigo. A paridade golden real (itens 7-12) continua BLOQUEADA.
