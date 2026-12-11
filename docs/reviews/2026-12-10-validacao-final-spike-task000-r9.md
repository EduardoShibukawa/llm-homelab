# Validação final Spike Fase -1 + TASK-000 — r9 (judge independente)

**Data:** 2026-12-10
**Escopo:** estado atual após o worker docs r8 (ctx_e300c129d858) e as correções pós-r8 da orquestradora.
**Referência MTPLX:** `/Users/shibuka/Projetos/mtplx` @ `3e6782b2`. O working tree tem 4 arquivos modificados (`graphbank.py`, `models/qwen4_exp.py`, `server/openai.py`, `server/request_policy.py`). Fiz uma extração limpa via `git archive 3e6782b2` no scratchpad.
**Modo:** somente leitura. Nenhum código ou artefato foi editado; este relatório é o único arquivo escrito.

---

## Resumo de vereditos

| # | Item | Veredito |
|---|---|---|
| C1 | `scripts/audit_task000_artifacts.py` | **PASS** (69/69, exit 0). Há pontos cegos, ver R1/R2/V1/V2 |
| C2 | `validate_results.py` | **PASS** (exit 1 esperado e explicado: só o mlx-c) |
| C3 | `compare_logits_activations.py --test` | **PASS** (9/9, exit 0) |
| C4 | `compare_greedy_decode.py --test` | **PASS** (8/8, exit 0) |
| C5 | Golden smoke (working tree MTPLX) | **PASS** (18/18, exit 0) |
| C6 | Golden smoke (3e6782b2 limpo) | **PASS** (18/18, exit 0). A ressalva forte do r8 foi resolvida |
| C7 | sha256 de `gemv_4bit.metal` | **PASS** (`257d4656…5767`, igual nos 3 braços válidos) |
| P1 | Reestimativa (item 20) | **RESSALVAS** |
| P2 | `VALIDATION_REPORT.md` | **RESSALVAS** |
| P3 | `PLANO_ENGINE.md` (l.275, l.352) | **PASS** (ressalva menor) |
| P4 | ADR-002 | **PASS** |
| P5 | README do spike (`shared/README.md`) | **PASS** |
| P6 | Inventário: ressalvas menores do r8, item 5 | **RESSALVAS** (1 de 4 resolvida no inventário) |
| P7 | Validador do spike (`invalid:true`, `legacy/`) | **PASS** |

**Bloqueante de verdade:** nenhum item de documentação. As ressalvas são textuais e não alteram números de decisão.

---

## Comandos executados

### C1. `python3 scripts/audit_task000_artifacts.py` → exit 0
```
PASS: 69  FAIL: 0  ALL CHECKS PASSED
```
Ele cobre o inventário (91/53/3, sem `?`, defaults e linhas conferidos contra `git show 3e6782b2`), o alinhamento MD×JSON, a reestimativa (24 = 11/6/4/3, 95, HC 6→4, MTP 1→0), o PLANO, o VALIDATION_REPORT, o ADR e o README.
**Pontos cegos:** o script não detecta o `96` residual (R1), não confere a nota de golden smoke (V2) e valida a frase "4/8 resolved", que é ela própria inconsistente (V1).

### C2. `python3 spike/phase_minus_1/validate_results.py` → exit 1
```
[OK]   objc_metal_gemv_opt.json    319.75 GB/s (90.3%)  sha MATCH
[OK]   rust_metal_chained_v2.json  314.49 GB/s (88.8%)  sha MATCH
[SKIP] rust_metal_gemv_opt.json    invalid:true (dispatch 512/4096 rows, 574 GB/s > roofline, corretude inserida à mão)
[FAIL] rust_mlx_c_gemv_4bit.json   kernel_sha256 absent; correctness_passed=false
[OK]   zig_metal_opt.json          319.79 GB/s (90.3%)  sha MATCH
1 file(s) with issues
```
O único FAIL restante é o braço mlx-c, que tem SIGSEGV registrado à mão. O FAIL é honesto e esperado, porque não existe benchmark mlx-c válido. Os 8 legados estão em `results/legacy/` e o glob não os lê.
*Sugestão não bloqueante:* marcar o arquivo como `"invalid": true` ou `"status": "crashed"` para o validador sair com exit 0. Hoje o exit 1 é ruído permanente.

### C3 / C4. Compares `--test` → exit 0 / exit 0
- `compare_logits_activations.py`: 9 testes ✓ e "All tests passed".
- `compare_greedy_decode.py`: 8 testes ✓ e "All tests passed".

### C5. Golden smoke, working tree → exit 0
18 ✓ e "ALL SMOKE TESTS PASSED". O próprio script avisa que são **SMOKE** e que a paridade dos itens 9-12 está **BLOQUEADA**.

### C6. Golden smoke, 3e6782b2 limpo → exit 0
- Extração: `git archive 3e6782b2 | tar -x` no scratchpad. Rodei com `PYTHONPATH=<extração>`.
- Confirmei que `mtplx.__file__` resolve para a extração.
- Resultado: **18 ✓ e exit 0**. A tolerância a `state None` no item 10 (`golden_tests_task000_7_12.py:394-395`, "QSA layers are trimmable → None in snapshot") elimina a falha do r8 (10 ✓ e depois AssertionError).

### C7. `shasum -a 256 spike/phase_minus_1/shared/gemv_4bit.metal`
```
257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767
```
Bate com o `kernel_sha256` de Zig, Obj-C e Rust v2.

---

## Pendências do r8, item a item

### P1. Reestimativa (`phase0_reestimate_by_route.md/.json`) — RESSALVAS

| Verificação | Resultado |
|---|---|
| 24 = QSA 11 + GDN 6 + HC 4 + MoE 3 bate com o inventário | ✅ Conferi no JSON: HC tem exatamente 4 ops com `mtplx.kernels` (`fused_hyper_read`, `fused_hyper_read_v3`, `hc_verify_read.read_rows`, `hc_prefill.hc_prefill_read`) |
| Diferença real HC 6→4 e MTP 1→0 explicada | ✅ Numericamente |
| Sem "contagem dupla eliminada" falsa | ✅ Agora diz "esclarecida": 24 ⊂ 91, e a Fase 4 é retrabalho de fusão |
| 24 ⊂ 91 explicado | ✅ (MD, seção Compatibilidade) |
| 91 + 4 = 95 nas duas rotas, JSON e PLANO | ✅ JSON 95/95; PLANO l.275 = 95 |
| **R1. Resíduo "96"** | ❌ `phase0_reestimate_by_route.md:50`: "Rota do zero… **Total unidades trabalho Fase 0: 96**". O JSON diz 95, e o próprio MD diz 95 logo abaixo (l.66) e na l.68. O `VALIDATION_REPORT.md:26` também diz "96 unid. Fase 0". |
| **R2. Itens nomeados na reconciliação** | ⚠️ A l.29 e a l.80 dizem que o r6 contava `hc_prefill_write` e `hc_fused_read_rows_v2`. **Nenhum dos dois nomes existe em mtplx@3e6782b2** (`grep -r` na extração limpa não acha nada). A frase "só `mtplx.kernels.hyper_connection*`" também é imprecisa: 2 dos 4 kernels HC são `hc_verify_read` e `hc_prefill`. O número está certo, mas a justificativa cita nomes que não existem. |
| R3. "Unidades adicionais Fase 0" da rota do zero | ⚠️ A rota do zero lista dispatch e memory management como "adicionais Fase 0", mas diz que o total é igual (95). O `VALIDATION_REPORT:85` explica: "infra transversal listada separadamente". Aceitável, mas seria bom deixar isso explícito no MD. |

### P2. `VALIDATION_REPORT.md` — RESSALVAS

| Verificação | Resultado |
|---|---|
| QSACache.state = 4 elementos em todo o doc | ✅ (l.55, l.97). Não há "5 elementos" |
| Sem "teste ajustado localmente" | ✅ ("passa sem ajustes locais") |
| 56/56 | ✅ (l.19, 38, 68). Não há "20/56" |
| `NATIVE_MTP_60_FAST_PATH_ENV`, não "perfil qwen4_moe" | ✅ (l.40, l.75). Cita openai.py:1001/1010 forçando "0" |
| **V1. Contagem de bloqueadores** | ❌ Pela tabela (l.36-45): RESOLVIDO = 1, 2, 3, 4, 8 (**5**); PARCIAL = 7 (**1**); NÃO = 5, 6 (**2**). O resumo da l.123 diz "**4** dos 8 resolvidos completamente (1, 2, 3, 4, 8 — 5 itens…)" e a l.124 diz "**2** parcialmente (7…)", listando um só. O correto é **5/1/2**. A checagem do script de auditoria ("4/8 resolved") reforça o erro. |
| **V2. Nota de golden smoke desatualizada** | ❌ A l.103 ("No 3e6782b2 limpo… falha no item 10… O 18/18 depende de working tree modificado") e a l.127 ("10/18 no 3e6782b2 limpo") ficaram **desatualizadas** depois da correção pós-r8. Hoje o resultado é 18/18 com exit 0 também no limpo (C6). O título da l.103 ("18/18 @3e6782b2") contradiz o corpo. Agora o doc é pessimista demais; não é desonesto, mas está incorreto. |

### P3. `PLANO_ENGINE.md` — PASS (ressalva menor)
- A l.275 é coerente: "95 unidades… 91 ops + 4 integrações = 95; Fase 4: 24 kernels fundidos", e as semanas foram rejeitadas.
- A l.352 não tem mais "14-22 semanas provisórias até item 20". Não há nenhuma ocorrência de "14-22 semanas" no arquivo.
- *Ressalva menor:* a l.352 diz que a tabela de cronograma (MVP 12-18 semanas etc.) "é a soma das fases", mas a Fase 0 não tem semanas (rejeitadas). Logo, a parcela da Fase 0 dentro dos 12-18 semanas não tem derivação declarada. Não bloqueia, porque a própria l.352 admite que a tabela não vem do item 20.

### P4. ADR-002 — PASS
- Não há "Xcode". O bloqueio é o SIGSEGV real em `mlx_matmul`/`mlx_quantized_matmul` (exit 139), citado nas l.113, 131 e 135.
- Os GB/s single-kernel estão corretos. Recalculei com 9,44 MB por kernel (pesos 4-bit + scales/biases bf16 + x/y) e `single_gpu` p50 do JSON:

  | Braço | ADR | Recalculado |
  |---|---|---|
  | Zig (17,833 µs) | 531 | 530 |
  | Rust (17,625 µs) | 536 | 536 |
  | Obj-C (17,208 µs) | 549 | 549 |

- Tem a nota "*SLC, não é banda DRAM" e a nota sobre o `rust_metal_gemv_opt.json` inválido.

### P5. README do spike (`shared/README.md`) — PASS
- A l.13-14 e a l.36 dizem "2 simdgroups per threadgroup (no threadgroup scratch buffer for x)", "4 rows per simdgroup" e `NUM_SIMDGROUPS = 2`, `ROWS_PER_SIMDGROUP = 4`.
- Conferi contra `gemv_4bit.metal:33-34`; o kernel não tem `threadgroup` scratch. Não há geometria antiga.

### P6. Inventário: ressalvas menores do r8, item 5 — RESSALVAS

| Ponto | No inventário (JSON/MD)? | Fonte @3e6782b2 |
|---|---|---|
| `SKIP_VERIFY_SNAPSHOT`: openai.py:1001/1010 forçam "0" | ❌ **Ausente do inventário.** A entrada cita só generation.py:1539, profiles.py:237/219 e openai.py:407, com `default_condicao: null`. A menção está **apenas** no VALIDATION_REPORT:75. O check do audit que diz "(noted)" confere só a fonte MTPLX, não o inventário. | openai.py:1001 e :1010 `overrides["MTPLX_SKIP_VERIFY_SNAPSHOT"] = "0"` (mtp + qwen4_exp) ✅ |
| `FAMILY_CAPTURE_COMMIT`: loop l.1061 | ⚠️ Parcial. `arquivo_fonte`/`default_source` citam "openai.py:1082 (loop … l.1061)", mas `default_condicao` continua `null`. A observação "lane qwen4_exp" cobre a condição só informalmente. | l.1061 `for key in (` / l.1081-1082 `setdefault(key, "1")` ✅ |
| `QSA_GATHER_MAX_ROWS`: condição `qwen4_ple_arch` | ❌ **Ausente.** O inventário diz só "openai.py:1181 (setdefault "32")". | l.1090-1091 `qwen4_ple_arch = fixed_m4 or qwen4_moe` / `if qwen4_ple_arch:` envolve a l.1180-1181 ✅ |
| `QSA_PREFILL_DIRECT` default True @ `kernels/qsa_prefill_direct.py:310` | ✅ **PASS** | l.310 `_env_flag("MTPLX_QSA_PREFILL_DIRECT", default=True)` ✅ |

São todas ressalvas de completude (condições de ativação); nenhum default está errado.

### P7. Validador do spike — PASS
- `validate_results.py:40-43` pula `invalid:true` e imprime o motivo.
- Há 8 JSONs legados em `results/legacy/`, fora do glob `results/*.json`.

---

## O que falta (lista curta, toda documental e não bloqueante)

1. `phase0_reestimate_by_route.md:50`: trocar 96 por 95. Também o `VALIDATION_REPORT.md:26`: "96 unid." → "95 unid.".
2. `phase0_reestimate_by_route.md:29/80`: remover os nomes inexistentes `hc_prefill_write`/`hc_fused_read_rows_v2` e listar os 4 HC reais (`fused_hyper_read`, `fused_hyper_read_v3`, `hc_verify_read.read_rows`, `hc_prefill.hc_prefill_read`). Trocar "`hyper_connection*`" por "HC em `mtplx.kernels`".
3. `VALIDATION_REPORT.md:123-124`: bloqueadores = **5 resolvidos / 1 parcial / 2 não resolvidos**. Ajustar também o check correspondente no `audit_task000_artifacts.py`.
4. `VALIDATION_REPORT.md:103/127`: atualizar o golden smoke para **18/18 também no 3e6782b2 limpo** (depois da tolerância a `state None` no item 10).
5. Inventário: adicionar `default_condicao` para `SKIP_VERIFY_SNAPSHOT` (forçado "0" em openai.py:1001/1010), `QSA_GATHER_MAX_ROWS` (`if qwen4_ple_arch`, l.1090-1091) e `FAMILY_CAPTURE_COMMIT` (condição do bloco da l.1061).
6. (Opcional) Marcar `rust_mlx_c_gemv_4bit.json` como crashed/invalid para o validador sair com exit 0.
7. (Opcional) PLANO l.352: dizer de onde vem a parcela da Fase 0 nas 12-18 semanas do MVP.

---

## Plano engine pronto para começar?

**SIM, com condições.** A Fase 0 pode começar. As condições abaixo são tarefas técnicas de entrada da Fase 0, não pendências de documentação.

Justificativa objetiva:
- **Decisão de linguagem fechada com evidência reprodutível.** Os 3 braços Metal direto usam o mesmo kernel (sha igual) e ficam a ≤ 1,7% entre si (319,8 / 319,7 / 314,5 GB/s, 88,8-90,3% do roofline). O validador confirma. Pela regra do ADR-002 (≤ 10% → produtividade), a escolha é Rust.
- **O harness da TASK-000 está utilizável.** O inventário (91/53/3, 56/56 com linha real) foi auditado contra 3e6782b2. A unidade de trabalho da Fase 0 está definida (95) e as semanas foram rejeitadas de forma explícita. Os compares passam (9/9, 8/8). O golden smoke passa 18/18 inclusive no 3e6782b2 limpo.
- **As ressalvas restantes são textuais** (o 96 residual, a contagem 5/1/2, a nota de golden smoke desatualizada, condições faltando no inventário). Nenhuma muda números de decisão.

Condições que precisam entrar como primeiras tarefas da Fase 0:
1. **mlx-c ainda não foi medido.** O braço está em SIGSEGV. Como o PLANO recomenda mlx-c como rota padrão, o critério de fallback ("overhead do mlx-c > 2× o do Metal direto") **não tem dado**. Resolver o SIGSEGV e medir esse braço é pré-requisito para fixar a rota. O Setup/Loader/Tokenizer da Fase 0 em Rust não depende disso e pode começar já.
2. **A paridade golden (bloqueadores 5 e 6) continua bloqueada.** Os testes atuais são smoke, com MockTokenizer e pesos aleatórios. Como a Fase 0 usa "paridade como método", capturar os dumps de referência com os pesos do pack (tokenizer real + estados GDN/QSA/PLE/MTP) precisa ser a primeira entrega de paridade, antes de declarar qualquer bloco pronto.
