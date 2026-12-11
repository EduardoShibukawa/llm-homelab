---
id: REVIEW-2026-12-10-r6
title: "Validação final (judge): Spike Fase −1 + TASK-000 (r6)"
type: review
updated: 2026-12-10
---

# Validação final (judge) — Spike Fase −1 e TASK-000, r6

Auditoria independente. Não editei código nem artefatos. Rodei os comandos de verificação, li as fontes e conferi tudo contra o MTPLX em `/Users/shibuka/Projetos/mtplx`, commit `3e6782b2` (HEAD). Usei sempre `git show 3e6782b2:<path>`, porque o working tree do MTPLX tem modificações locais em `graphbank.py`, `qwen4_exp.py`, `openai.py` e `request_policy.py`.

Para testar a reprodutibilidade do inventário, rodei uma **cópia** de `gen_ops_inventory.py` com a saída redirecionada para o scratchpad. O original e os artefatos não foram tocados.

## Veredito geral

| Entrega | Veredito | Resumo |
|---|---|---|
| `validate_results.py` | **PASS** | A saída é idêntica à do r5: os 3 braços válidos saem OK e os FAIL vêm só de legados, do inválido e do mlx-c. |
| Spike: braços Metal (Zig / Obj-C / Rust v2) | **PASS c/ ressalvas** | O sha bate nos 3. Corretude ok. GB/s recalculados: 319,79 / 319,75 / 314,49. As ressalvas de schema do r5 continuam. |
| Spike: `rust_metal_gemv_opt.json` | **PASS** | Marcado `invalid: true`, com motivo correto. |
| Spike: `rust_mlx_c_gemv_4bit.json` | **PASS** | Erro honesto: sha `null`, `correctness_passed: false` e nota de "hand-recorded". |
| ADR-002 | **PASS c/ ressalvas** | A célula "Arquivo" do Rust agora aponta para `chained_v2` e a nota de RNG está correta (Zig/Obj-C usam splitmix64, Rust usa ChaCha8). Mas o ADR ainda diz que o protocolo está "documentado em `shared/README.md`", e isso é falso. Também ficam a redação condicional, o passo "Xcode" desatualizado e o 531 vs 536. |
| TASK-000 compares (13–14) | **PASS** | 9/9 e 8/8, exit 0. |
| **TASK-000 inventário (19)** | **FAIL** | **Regressão:** `MTPLX_FAMILY_CAPTURE_COMMIT` e `MTPLX_SKIP_VERIFY_SNAPSHOT` voltaram a "0 hardcoded" no JSON, no MD e no gerador. Além disso, ≥6 flags dizem "on via openai.py setdefault 1" mas têm default `"0"` no código. Os outros itens estão ok: `?`=0, dtype, duplicata, HC_PREFILL e 32768. |
| TASK-000 reestimativa (20) | **RESSALVAS** | O escopo e a rejeição de semanas estão ok. A reconciliação 27↔25 e a tabela por componente **não batem com o inventário**, e a premissa "mtplx_fused" não existe. A contagem dupla entre Fase 0 e Fase 4 continua. |
| MD × JSON × gerador | **PASS (alinhamento)** / **FAIL (conteúdo)** | A regeneração dá **JSON e MD byte-idênticos**. O problema é que o gerador reproduz os erros acima. |
| VALIDATION_REPORT.md | **FAIL** | O bloqueador 3 está declarado RESOLVIDO com valores que os artefatos não contêm. A contagem de bloqueadores se contradiz, o relatório diz 14/56 quando o real é 13/56, e cita o gerador antigo como "ATUALIZADO". |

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

**Leitura:** a saída é idêntica à do r5. Os 3 braços válidos saem OK. Os 10 FAIL são 8 legados, o inválido (que é corretamente reprovado) e o mlx-c (que é corretamente reprovado). O exit 1 é permanente enquanto os legados ficarem em `results/` e o validador não pular arquivos com `invalid: true`. Isso é cosmético.

---

## 2. Spike

`shasum -a 256 shared/gemv_4bit.metal` → `257d4656…5e767`.

| Braço | sha | correctness / max_abs / max_rel | gpu p50 µs | GB/s (JSON) | % roofline | Veredito |
|---|---|---|---|---|---|---|
| Zig `zig_metal_opt.json` | ✅ | true / 6,73e-4 / 2,93e-4 | 2364,9 | 319,79 | 90,3 | **PASS** |
| Obj-C `objc_metal_gemv_opt.json` | ✅ | true / 6,01e-4 / 2,63e-4 | 2365,3 | 319,75 | 90,3 | **PASS c/ ressalva**: `encode_cpu_us={0,0,0}` e `marginal_cost_gpu_us=0` em vez de `null` |
| Rust `rust_metal_chained_v2.json` | ✅ | true / 0,2497 / 3,20e-4 | 2404,8 | 314,49 | 88,8 | **PASS c/ ressalvas**: os campos `gbps_gpu_p50`/`gpu_us{}`/`wall_us{}`/`note` foram acrescentados depois da execução; o campo se chama `pct_of_roofline_gpu_p50` (os outros braços usam `pct_roofline_gpu_p50`); `marginal_cost_gpu_us=0.0` é constante; o encode de 1718 µs não foi investigado |
| `rust_metal_gemv_opt.json` | ✅ (mas inválido) | campos falsos neutralizados | 1317 | 574 (162%) | — | **PASS**: `invalid: true` e motivo correto |
| `rust_mlx_c_gemv_4bit.json` | `null` ✅ | false | `null` | 0.0 | — | **PASS (erro honesto)**. Menores: usa `0.0` em vez de `null`; "Likely MLX C++ library bug" é especulação |

### ADR-002 contra os artefatos

| Afirmação | Bate? |
|---|---|
| Números de Zig, Obj-C e Rust v2 (319,8 / 319,7 / 314,5; 2708 / 4792,2 / 2634,7 wall; encode 49,1 / 1718) | ✅ (o wall do Obj-C 2634,7 contra o recalculado 2627,6 é uma diferença menor) |
| Arquivo de resultado do Rust = `rust_metal_chained_v2.json`, com o gemv_opt marcado inválido (linhas 89 e 105) | ✅ **corrigido** |
| Nota de RNG: Zig/Obj-C splitmix64, Rust ChaCha8, `max_abs` não comparável (linha 77) | ✅ conferido: `zig/src/main.zig:262`, `objc/bench_gemv.m:104` e `rust/examples/bench_chained_v2.rs:25` |
| "Protocolo de dados: documentado em `shared/README.md`" (linha 77) | ❌ O README (mtime 13:46) não menciona RNG, seed nem protocolo. Ele também está desatualizado em relação ao kernel: fala em "tg_x[4096]" e "32 outputs por simdgroup", mas o kernel usa `ROWS_PER_SIMDGROUP = 4` e 2 simdgroups por TG |
| mlx-c SIGSEGV, sem benchmark (linha 113) | ✅ |
| MLX Python 278 GB/s, "não é mlx-c" | ✅ |
| Single kernel Rust 531 GB/s* (linha 99) | ≈ o v2 dá 17,62 µs → ~536 GB/s. A diferença é menor e o * para SLC está correto |
| "Rust … **alcançaria** performance equivalente" (linha 125) | ⚠ Isso já foi medido (1,7% abaixo do Zig). A redação ficou desatualizada |
| "Próximo passo: compilar mlx-c com Xcode completo" (linhas 131 e 135) | ⚠ Desatualizado: o binário já compila. O bloqueio é o SIGSEGV |

**Veredito ADR:** a nota de protocolo **existe e o conteúdo está correto**, mas a remissão ao `shared/README.md` aponta para um documento que não contém o protocolo. **PASS c/ ressalvas.**

---

## 3. TASK-000

### 3.1 Compares (`--test`)

```
compare_logits_activations.py --test → 9 ✓ "✅ All tests passed!" (exit 0)
compare_greedy_decode.py --test     → 8 ✓ "✅ All tests passed!" (exit 0)
```

**PASS** (apenas sintético). Observação: as cópias em `scripts/compare_*.py` (14:34 e 14:37) **diferem** das de `TASK-000-artifacts/` (16:17 e 16:20). As duas passam `--test`, mas fica ambíguo qual é a versão canônica.

### 3.2 Inventário: checagens pedidas

Fonte de referência: `git show 3e6782b2:…`.

| Checagem | Esperado (fonte) | JSON / MD / gerador | Veredito |
|---|---|---|---|
| `?` = 0 | — | 0 valores `"?"` no JSON e 0 `?` no MD | **PASS** |
| Contagens | — | 91 ops, 53 flags, 3 thresholds; sem duplicatas; sem sobreposição flag×threshold. A seção Flags do MD tem 53 linhas | **PASS** |
| dtype `gdn_in_proj` / `_fused` | 4-bit g64 (o `linear_attn.in_proj_*` não está nos overrides) | JSON, MD (linhas 109-110) e gerador dizem "4-bit g64 default" | **PASS** |
| Duplicata `MTPLX_QSA_GATHER_MAX_ROWS` | só threshold, `openai.py:1181` `setdefault("…","32")` | Só em thresholds, com `openai.py:1181` | **PASS** |
| **`MTPLX_FAMILY_CAPTURE_COMMIT`** | default **1**: `openai.py:1061-1082`, loop `for key in ("MTPLX_FAMILY_CAPTURE_COMMIT", …)` com `overrides.setdefault(key, "1")` na **linha 1082** | **`default: "0"`, `"hardcoded default (0)"`** (JSON; MD:38; gerador) | **FAIL (regressão)** |
| `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` | default **32768**: `qwen4_exp.py:2406` `int(env or 32768)`, dentro de `max(2049, …)` | 32768, `qwen4_exp.py:2406` (JSON; MD:97; gerador:1247) | **PASS** |
| **`MTPLX_SKIP_VERIFY_SNAPSHOT`** | perfil-dependente: `generation.py:1539` `env_bool(…, default=False)`; `profiles.py:237` `"1"` (e `openai.py:1001,1010` forçam `"0"` em ramos específicos) | **`default: "0"`, `"hardcoded default (0)"`** (JSON; MD:89; gerador) | **FAIL (regressão)** |
| `HC_PREFILL_MIN_ROWS` ausente | `git grep HC_PREFILL_MIN_ROWS 3e6782b2` → vazio | Ausente no JSON, no MD e no gerador | **PASS** |
| `arquivo:linha` | — | **13/56**, não 14. O 14º era o FAMILY_CAPTURE_COMMIT `openai.py:1082`, que se perdeu | **RESSALVA** |
| `MTPLX_QSA_GATHER_MIN_CONTEXT` linha | `qwen4_exp.py:2022` (env read), dentro da função em 2014 | cita `:2014` | menor |

**Causa da regressão:** o gerador regenerou os artefatos às 18:15, e a função `get_flag_defaults_from_openai()` (`gen_ops_inventory.py:1134-1147`) só reconhece `setdefault("KEY", "VAL")` literal em uma linha. O loop `setdefault(key, "1")` da linha 1082 não casa com esse padrão, então FAMILY_CAPTURE_COMMIT cai no fallback `"hardcoded default (0)"` (`:1213-1214`). SKIP_VERIFY_SNAPSHOT cai no mesmo fallback, porque o gerador não consulta `generation.py` nem `profiles.py`. As correções que o r5 tinha validado à mão no JSON foram sobrescritas.

**Achado novo, mais grave:** o ramo heurístico em `gen_ops_inventory.py:1227-1229` atribui `default "1"` e o texto "on via openai.py (setdefault "1" para qwen4_moe/qwen4_exp)" a **qualquer** flag cujo nome contenha `MTPLX_QWEN4/FUSED/COMPILED/QSA/SESSION/NGRAM/FRSPEC`. Das 53 flags, **17** recebem esse texto sem aparecer em `openai.py@3e6782b2`. Verifiquei 8 delas na fonte, e em 6 o default no código é `"0"`:

| Flag | Fonte real @3e6782b2 |
|---|---|
| `MTPLX_FUSED_GDN_OUT` | `qwen4_exp.py:1985` `os.environ.get(…) or "0"` |
| `MTPLX_FUSED_HC` | `qwen4_exp.py:2649` `or "0"` |
| `MTPLX_QSA_GATHER_DECODE` | `qwen4_exp.py:2010` `or "0"` |
| `MTPLX_QSA_FLASH` | `qwen4_exp.py:2038` `or "0"` |
| `MTPLX_FUSED_MOE_DECODE` | `qwen4_exp.py:2659` `or "0"` |
| `MTPLX_QSA_DENSE_BAND_SDPA` | `qwen4_exp.py:2198` `or "0"` |
| `MTPLX_QSA_PREFILL` | `qwen4_exp.py:2315` `or ""` (default vazio) |
| `MTPLX_QWEN4_HC_PREFILL_READ` | `kernels/hc_prefill.py:47` (não está no openai.py) |

`profiles.py:318+` lista algumas dessas flags apenas em `MODEL_RUNTIME_ENV_OVERRIDE_KEYS`, que é a allowlist de chaves que packs e perfis *podem* definir, e não um default. Elas podem estar ligadas pelo pack, mas o pack (`~/.mtplx/models/…Bare-Speed`) não estava acessível nesta rodada. Mesmo assim, "on via openai.py" é uma atribuição de fonte **falsa** para essas 17 flags.

### 3.3 MD e gerador × JSON

A regeneração (cópia do gerador, com saída no scratchpad) produz **JSON e MD byte-idênticos** aos artefatos (`cmp` sem diferença). O alinhamento está resolvido: duplicata, HC_PREFILL, 2049→32768 e dtype estão corretos nos três arquivos. Mas o gerador é a **fonte** das duas regressões e das 17 atribuições falsas, então o conteúdo continua **FAIL**.

O VALIDATION_REPORT também lista `op_inventory_qwen4_exp.py` (mtime 13:54) como "Script gerador — ATUALIZADO". Esse arquivo é um gerador antigo, paralelo, e não é o que produz os artefatos atuais.

---

## 4. Reestimativa (item 20)

Recontei a partir do JSON do inventário. Nenhum op tem a categoria `mtplx_fused` (0 ocorrências). Considerando ops com `kernel_mtplx` contendo `mtplx.kernels`, são **25 = QSA 11 + GDN 6 + HC 5 + MoE 3**. Um dos HC é `qwen4_exp._verify_inject`, marcado no próprio inventário como "não é kernel mtplx". Com `startswith('mtplx.kernels')` o total é **24**.

| Checagem | Resultado | Veredito |
|---|---|---|
| Escopo (Fase 0 = corretos e lentos; fusão = Fase 4) | Coerente com `PLANO_ENGINE.md:275-288` | **PASS** |
| Semanas | `semanas_estimadas: null`; 6–10 / 14–22 / 23 / 54 aparecem só como REJEITADAS | **PASS** |
| Soma da tabela | QSA 10 + GDN 4 + HC 4 + MoE 4 + MTP 1 = 23, mais Infra 2 = 25. Agora a aritmética fecha e o texto não diz mais que Infra foi excluída | **PASS (aritmética)** |
| Tabela × inventário | Não bate em nenhum componente. O inventário dá QSA 11, GDN 6 (inclui `gdn_prefill_prework` e `gdn_gated_norm`, ausentes da tabela), HC 5 e MoE 3. A tabela tem `swiglu_rows`, que não é `mtplx.kernels` no inventário, e "MTP 1 compiled draft tail", que também não é. "Infra 2 mlx.core categorizados como mtplx_fused": essa categoria não existe no inventário. O JSON da reestimativa (`reconciliacao.explicacao`) diz "25 ops com kernel_mtplx começando por mtplx.kernels", e a tabela do MD diz "23 mtplx.kernels + 2 mlx.core". **O documento se contradiz** | **FAIL** |
| 27 vs 25 | A explicação diz que "27 contava os 3 entry points do selector separadamente". Mas o próprio inventário conta os 3 selectors (`blocks`/`row_tokens`/`dense_mask`) como 3 ops e chega a QSA 11, o mesmo número de "27". A diferença real entre 27 (QSA 11 + GDN 6 + HC 6 + MoE 3 + MTP 1) e o inventário é **HC 6→5 e MTP 1→0**. Além disso, o critério declarado ("uma função exportada = 1 kernel") torna os 3 selectors 3 kernels, porque são 3 funções distintas `qsa_indexer_select_*_metal`. A reconciliação está **errada** | **FAIL** |
| Fase 0 = 96 | As 91 ops **incluem** as 24–25 ops fundidas, que o documento também conta na Fase 4. A contagem dupla continua. "5 integrações": a lista da rota tem 4 bullets (Loader, Tokenizer/Encoder, Sampling/API, Paridade), e a Recomendação lista outras 5 (loader, tokenizer, encoder, API, paridade), sem sampling | **RESSALVA** |
| Rota do zero | Agora justifica de forma explícita "mesmas 96 unidades, esforço diferente". Mas o JSON tem `unidades_trabalho_adicionais_fase_0` com 3 itens (dispatch e memory são novos) e mantém o total em 96. Há tensão interna; o melhor é separar "unidades" de "infra transversal" | **RESSALVA** |
| "MLX cobre ~80%" | Continua sem derivação (fonte: "imports") | **RESSALVA** |
| `PLANO_ENGINE.md:275` | Ainda traz "(6-10 semanas mlx-c / 14-22 semanas do zero, provisória até TASK-000 item 20)", números que o item 20 rejeitou | **RESSALVA** |

---

## 5. VALIDATION_REPORT.md

| Problema | Evidência |
|---|---|
| **Bloqueador 3 declarado RESOLVIDO com valores falsos** | Diz FAMILY_CAPTURE_COMMIT = 1 (openai.py:1082) e SKIP_VERIFY_SNAPSHOT perfil-dependente. O JSON e o MD atuais têm `0 / hardcoded` (§3.2) |
| Contagem de bloqueadores se contradiz | O resumo diz "4 resolvidos, 1 parcial, 3 não resolvidos". A tabela e a conclusão dão **4 resolvidos, 2 parciais (1 e 7), 2 não resolvidos (5 e 6)** |
| "14/56 com arquivo:linha" | Real: **13/56** |
| "gen_ops_inventory.py — ATUALIZADO para produzir JSON/MD corretos" | Produz JSON e MD idênticos, porém com as regressões e com 17 fontes falsas |
| `op_inventory_qwen4_exp.py` listado como gerador "ATUALIZADO" | O arquivo tem mtime 13:54 e não é o gerador em uso |
| Item 20: "27 vs 25 reconciliado" e decomposição QSA 10/GDN 4/HC 4/MoE 4/MTP 1/Infra 2 | Não bate com o inventário (§4) |
| MTPLX pytest 27/27 | **Reproduzido**: `tests/test_qwen4_exp_capture_commit.py` → 27 passed. Mas o relatório diz que o teste "foi ajustado localmente". O arquivo de teste **não** está modificado no git do MTPLX, e o working tree tem outras 4 modificações locais (`qwen4_exp.py`, `openai.py` e outros, sem relação com a tarefa). A frase "ajustado localmente / não se alterou o repo" não tem evidência e deve ser esclarecida |
| "9/9, 8/8, 18/18 golden smoke" | 9/9 e 8/8 reproduzidos. Os 18/18 não foram reexecutados nesta rodada (no r5 deram exit 0 com `PYTHONPATH`) |

**Veredito: FAIL.** O relatório declara resolvido o que os artefatos atuais desmentem.

---

## 6. O que falta (curto)

1. **Gerador e inventário (bloqueante):** em `gen_ops_inventory.py`, (a) reconhecer o loop `for key in (…): overrides.setdefault(key, "1")` em `openai.py:1061-1082`, ou fixar FAMILY_CAPTURE_COMMIT = 1 @ `openai.py:1082`; (b) fixar SKIP_VERIFY_SNAPSHOT como perfil-dependente (`generation.py:1539` False / `profiles.py:237` "1"); (c) **remover a heurística por prefixo** (`:1227-1229`) e ler o default real de cada flag (`os.environ.get(K) or "X"` em `qwen4_exp.py` ou nos kernels), marcando à parte o que o pack ou perfil define. Depois regenerar e voltar a conferir.
2. **VALIDATION_REPORT.md:** reescrever o bloqueador 3 de acordo com o que os artefatos realmente contêm, unificar a contagem (4/2/2), trocar 14/56 por 13/56, retirar `op_inventory_qwen4_exp.py` da lista de geradores ativos e esclarecer o "teste ajustado localmente".
3. **Reestimativa:** derivar a tabela por componente diretamente do inventário (11/6/5/3, ou 24 com `startswith`), retirar "mtplx_fused"/"Infra 2"/"MTP 1"/`swiglu_rows`, corrigir a explicação 27↔25 (HC 6→5, MTP 1→0), tirar das 91 ops as fundidas para eliminar a contagem dupla, unificar a lista de 5 integrações e atualizar `PLANO_ENGINE.md:275`.
4. **ADR-002 e `shared/README.md`:** documentar no README o protocolo (splitmix64 em Zig/Obj-C, ChaCha8 em Rust, seeds) e a geometria atual do kernel (4 rows/simdgroup, 2 simdgroups/TG). Atualizar o condicional "alcançaria" e o passo "Xcode".
5. **Menores, herdados do r5:** Rust v2 emitir `gbps`/`pct_roofline_gpu_p50` pelo próprio programa; usar `null` em vez de `0` nos campos do Obj-C e do mlx-c; o validador pular `invalid: true` e mover os legados para `results/legacy/`; definir a cópia canônica dos `compare_*.py` (`scripts/` vs `TASK-000-artifacts/`); paridade golden real (itens 7–12) continua BLOQUEADA.
