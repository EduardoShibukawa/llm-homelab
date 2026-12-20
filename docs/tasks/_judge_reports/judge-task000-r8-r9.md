# Judge Report — TASK-000 / Spike r8 (rodada r9)

- **Modelo juiz:** Iceman Contributor Free (`opencode-go/iceman-contributor-free`)
- **Data:** 2026-12-10
- **Escopo:** validação independente (sem implementação). Sem benchmarks GPU novos; apenas `validate_results.py` (leitura de JSONs).
- **Restrições respeitadas:** único arquivo editado = este relatório; nenhum toque em `/Users/shibuka/Projetos/mtplx`; sem git mutation.

## 1) Audit script (`scripts/audit_task000_artifacts.py`)

Comando:
```bash
cd /Users/shibuka/Projetos/llm-homelab && python3 scripts/audit_task000_artifacts.py
```

Saída completa:
```text
== TASK-000 artifact audit ==
root: /Users/shibuka/Projetos/llm-homelab
mtplx: /Users/shibuka/Projetos/mtplx @ 3e6782b2

-- inventory --
[PASS] inventory ops count = 91 (matches total_ops)
[PASS] inventory flags count = 53
[PASS] inventory thresholds count = 3
[PASS] inventory has no '?' characters
[PASS] no duplicate ops
[PASS] no duplicate flags
[PASS] no duplicate thresholds
[PASS] all flags/thresholds have file:line in arquivo_fonte/default_source
[PASS] FAMILY_CAPTURE_COMMIT default == '1'
[PASS] FAMILY_CAPTURE_COMMIT default_source references openai.py:1082 and loop 1061
[PASS] mtplx@3e6782b2 openai.py:1061-1082 contains FAMILY_CAPTURE_COMMIT in loop
[PASS] mtplx@3e6782b2 openai.py:1082 sets default '1'
[PASS] FAMILY_CAPTURE_COMMIT module default references generation.py:423 False
[PASS] SKIP_VERIFY_SNAPSHOT default marked profile-dependent
[PASS] SKIP_VERIFY_SNAPSHOT references generation.py:1539
[PASS] SKIP_VERIFY_SNAPSHOT references profiles.py:237
[PASS] mtplx@3e6782b2 generation.py:1539 uses env_bool(default=False)
[PASS] mtplx@3e6782b2 profiles.py:237 sets SKIP_VERIFY_SNAPSHOT '1' in fast path
[PASS] mtplx@3e6782b2 openai.py:1001 forces SKIP_VERIFY_SNAPSHOT='0' (noted)
[PASS] mtplx@3e6782b2 openai.py:1010 forces SKIP_VERIFY_SNAPSHOT='0' for qwen4_exp mtp
[PASS] QSA_PREFILL_DIRECT_MIN_CONTEXT default == 32768
[PASS] QSA_PREFILL_DIRECT_MIN_CONTEXT references qwen4_exp.py:2406
[PASS] mtplx@3e6782b2 qwen4_exp.py:2406 contains min_context 32768
[PASS] QSA_GATHER_MAX_ROWS default == 32
[PASS] QSA_GATHER_MAX_ROWS references openai.py:1181
[PASS] mtplx@3e6782b2 openai.py:1181 setdefault '32'

-- md_json_alignment --
[PASS] inventory MD mentions count 91
[PASS] inventory MD mentions count 53
[PASS] inventory MD mentions count 3
[PASS] all flag names present in inventory MD
[PASS] all threshold names present in inventory MD
[PASS] inventory MD has no 'NÃO LOCALIZADO'
[PASS] inventory MD has no '?' unknown table cells

-- reestimate --
[PASS] reestimate basis: 24 ops with kernel_mtplx starting 'mtplx.kernels'
[PASS] fused component QSA == 11
[PASS] fused component GDN == 6
[PASS] fused component HC == 4
[PASS] fused component MoE == 3
[PASS] no unexpected fused components
[PASS] reestimate JSON detalhe QSA == 11
[PASS] reestimate JSON detalhe GDN == 6
[PASS] reestimate JSON detalhe HC == 4
[PASS] reestimate JSON detalhe MoE == 3
[PASS] reestimate JSON contains Fase 0 total 95
[PASS] reestimate JSON contains Fase 4 total 24
[PASS] reestimate MD mentions 91 ops + 4 integrações and 95
[PASS] reestimate MD has no '91 + 5 = 96'
[PASS] reestimate MD does not claim 24 are outside 91
[PASS] reestimate MD explains HC 6->4 and MTP 1->0

-- plano --
[PASS] PLANO_ENGINE.md:275 uses 91 ops + 4 integrações = 95
[PASS] PLANO_ENGINE.md has no '14-22 semanas'
[PASS] PLANO_ENGINE.md:352 has no 14-22 semanas provisional claim

-- validation_report --
[PASS] VALIDATION_REPORT has no 'QSACache.state ... 5 elementos'
[PASS] VALIDATION_REPORT mentions 4 elementos and 3e6782b2
[PASS] VALIDATION_REPORT has no 'ajustado localmente'
[PASS] VALIDATION_REPORT has no '20/56'
[PASS] VALIDATION_REPORT mentions 56/56
[PASS] VALIDATION_REPORT mentions SKIP_VERIFY_SNAPSHOT openai.py:1001/1010
[PASS] VALIDATION_REPORT blocker summary is consistent (5/1/2)
[PASS] VALIDATION_REPORT has no 'perfil qwen4_moe'
[PASS] VALIDATION_REPORT has no '9 de 8' contradiction

-- adr_readme --
[PASS] ADR-002 has no 'Xcode' mention
[PASS] ADR-002 mentions SIGSEGV
[PASS] shared/README.md has no stale geometry: Simdgroup (32 lanes) per output tile...
[PASS] shared/README.md has no stale geometry: Each simdgroup computes 32 consecutive o...
[PASS] shared/README.md has no stale positive tg_x[4096] claim
[PASS] shared/README.md mentions NUM_SIMDGROUPS = 2
[PASS] shared/README.md mentions ROWS_PER_SIMDGROUP = 4

== summary ==
PASS: 68
FAIL: 0
ALL CHECKS PASSED
```
Exit code: `0`.

## 2) Confirmação manual das pendências do r8

| Pendência r8 | Evidência | Status |
|---|---|---|
| Reestimativa: 24 vs 27 explicado de verdade (HC 6→4, MTP 1→0) | `phase0_reestimate_by_route.md` seção "Reconciliação 24 vs 27" explica: HC 6→4 (r6 contava 2 itens fora de `mtplx.kernels`; reais: `fused_hyper_read`, `fused_hyper_read_v3`, `hc_verify_read.read_rows`, `hc_prefill.hc_prefill_read`) e MTP 1→0 (`mtp_attention` usa `DecoderLayer`, não kernel `mtplx.kernels`). JSON `reconciliacao_24_vs_27.detalhe_por_componente` = QSA 11, GDN 6, HC 4, MoE 3, MTP 0 = 24. | OK |
| Sem "contagem dupla eliminada" falsa (24 ⊂ 91; Fase 4 = retrabalho) | MD: "As 24 ops fundidas do inventário **são um subconjunto das 91 ops** (24 ⊂ 91)... Fase 4 a fusão é retrabalho..." (l.130). JSON `compatibilidade_escopo.contagem_dupla_resolvida` idem. VALIDATION_REPORT também traz "24 ⊂ 91". Grep por "não são contadas nas 91" não retornou nada. | OK |
| 4 vs 5 integrações fechado e propagado (91+4=95) | Reestimate MD/JSON: "91 ops individuais + 4 integrações = 95"; `total_unidades_trabalho_fase_0: 95`; `total_kernels_fundidos_fase_4: 24`. PLANO:275: "95 unidades trabalho (TASK-000 item 20 rejeitou semanas — usa unidades Fase 0: 91 ops + 4 integrações = 95; Fase 4: 24 kernels fundidos)". Grep por `91 + 5`/`96 unidades` em PLANO/reestimate/VALIDATION_REPORT/JSON = vazio. | OK |
| VALIDATION_REPORT: `QSACache.state` = 4 elementos @3e6782b2; sem "teste ajustado localmente"; bloqueadores consistentes; 56/56; nota SKIP_VERIFY_SNAPSHOT openai.py:1001/1010 | L.56: "Retorna 4 elementos (keys, values, raw_keys, pooled) — o setter em qwen4_exp.py:3357 exige `len(v) == 4`. O pytest MTPLX passa 27/27 sem ajustes locais." L.103: "18/18 no 3e6782b2 limpo..." sem "ajustado localmente". L.109: "5 dos 8 bloqueadores resolvidos completamente" + "1 bloqueador parcialmente resolvido" + "2 bloqueadores não resolvidos" (consistente com tabela 5/1/2: 1,2,3,4,8 resolvidos; 7 parcial; 5,6 não). L.63: "56/56 flags+thresholds têm `arquivo_fonte`...". L.67 e 42 mencionam SKIP_VERIFY_SNAPSHOT e openai.py:1001/1010. Grep por "ajustado localmente", "20/56", "9 de 8", "perfil qwen4_moe", "5 elementos" = vazio. | OK |
| PLANO_ENGINE.md:275 coerente com integrações (91+4=95); l.352/cronograma sem “14-22 semanas provisórias” | L.275: contém `91 ops + 4 integrações = 95` e `Fase 4: 24 kernels fundidos`. L.277 repete o total coerente. L.352-362: cronograma por rota sem "14-22 semanas"; a única menção a "14-22" no repo está em `phase0_reestimate_by_route.{md,json}` como estimativa REJEITADA (contexto explícito), não no PLANO. | OK |
| ADR/README menores: ADR sem "Xcode" (SIGSEGV é o bloqueio real), README geometria coerente com kernel (NUM_SIMDGROUPS=2, ROWS_PER_SIMDGROUP=4, sem tg_x positivo) | `ADR-002` sem string "Xcode" (grep vazio); menciona SIGSEGV (l.14, 53, 98). `shared/README.md` l.33-36: "2 simdgroups per threadgroup...", "4 rows per simdgroup", "Total 512 TGs × 64 threads = 32768 threads. No tg_x[4096] scratch buffer.", "NUM_SIMDGROUPS = 2, ROWS_PER_SIMDGROUP = 4 (l.33-34)". Não há afirmação positiva de `tg_x[4096]`. | OK |

## 3) Gates mecânicos reproduzidos

| Gate | Comando | Resultado (observado) | Exit |
|---|---|---|---|
| compare_logits_activations | `cd /Users/shibuka/Projetos/llm-homelab && python3 docs/tasks/TASK-000-artifacts/compare_logits_activations.py --test` | `Running synthetic unit tests...` 9 checks ✓ (`kl_divergence`, `top1_agreement`, `topk_agreement`, `relative_error_per_model_block`, `compare_logits_full`, `compare_logits_only`, `activation_key_parsing`, `mlx_bf16_support`, `torch_compatibility`) + `✅ All tests passed!` | 0 |
| compare_greedy_decode | `cd /Users/shibuka/Projetos/llm-homelab && python3 docs/tasks/TASK-000-artifacts/compare_greedy_decode.py --test` | 8 checks ✓ (`bf16_ulp`, `greedy_decode_with_ties`, `autoregressive_greedy_decode`, `compare_autoregressive_sequences`, `compare_with_ties`, `divergence_analysis_autoregressive`, `compare_greedy_decode_autoregressive`, `mlx_compatibility`) + `✅ All tests passed!` | 0 |
| golden_tests_task000_7_12 (smoke) | `cd /Users/shibuka/Projetos/llm-homelab && PYTHONPATH=/Users/shibuka/Projetos/mtplx /Users/shibuka/Projetos/mtplx/.venv/bin/python docs/tasks/TASK-000-artifacts/golden_tests_task000_7_12.py --test` | 18 linhas `✓` (2 item 7 + 3 item 8 + 2 item 9 + 4 item 10 + 4 item 11 + 3 item 12) + `ALL SMOKE TESTS PASSED!` + lembrete explícito "SMOKE TESTS only / Golden parity NOT verified / Items 9-12 BLOCKED for golden parity". | 0 |
| mtplx working tree (evidência) | `git -C /Users/shibuka/Projetos/mtplx status --short` | ` M mtplx/graphbank.py`, ` M mtplx/models/qwen4_exp.py`, ` M mtplx/server/openai.py`, ` M mtplx/server/request_policy.py` (4 arquivos modificados). | 0 |

Observação: o smoke 7-12 passou no working tree sujo do mtplx (4 arquivos modificados listados acima). O VALIDATION_REPORT afirma também 18/18 em extração limpa de `3e6782b2`; não reproduzi a extração limpa (não pedido; exigiria copiar/arquivar código mtplx), mas o resultado observado aqui é consistente com o comportamento de smoke e o script declara explicitamente os limites (sem paridade golden).

## 4) Sanity spike

Comando:
```bash
cd /Users/shibuka/Projetos/llm-homelab && python3 spike/phase_minus_1/validate_results.py
```

Saída:
```text
shared kernel sha256: 257d4656b56dd1108cb9070d28771f21d6cffd4515dcd9e03bbe628ec41e5767
roofline peak_gbps_gpu: 354.23790389855105

[OK] objc_metal_gemv_opt.json
  gbps=319.75 (90.3% roofline)
  gpu_us_p50=2365.2500240132213
  kernel_sha256=257d4656b56dd110.. MATCH
[OK] rust_metal_chained_v2.json
  gbps=314.49 (88.8% roofline)
  gpu_us_p50=2404.833328910172
  kernel_sha256=257d4656b56dd110.. MATCH
[SKIP] rust_metal_gemv_opt.json
  - invalid:true (Dispatch computes 512/4096 rows (128 TGs x 32 threads instead of N/8 x 64). GBps 574 is above roofline (impossible). Correctness fields were hand-inserted (program does not compute them). Do not use for comparison.)
[FAIL] rust_mlx_c_gemv_4bit.json
  - kernel_sha256 absent
  - correctness_passed=false
[OK] zig_metal_opt.json
  gbps=319.79 (90.3% roofline)
  gpu_us_p50=2364.917
  kernel_sha256=257d4656b56dd110.. MATCH

1 file(s) with issues
```
Exit code: `1` (esperado).

Confirmação: os 3 braços válidos (Obj-C, Rust chained v2, Zig) = `[OK]` com `kernel_sha256 ... MATCH` contra o sha compartilhado `257d4656...`; `rust_metal_gemv_opt.json` marcado `[SKIP]` por `invalid:true` com motivo explícito (dispatch errado/GBps impossível/correctness hand-inserted); `rust_mlx_c_gemv_4bit.json` `[FAIL]` por ausência de sha e `correctness_passed=false` (braço mlx-c sem benchmark válido, consistente com ADR-002/SIGSEGV). Comportamento compatível com a expectativa do r8.

## 5) Avaliação do `scripts/audit_task000_artifacts.py` (fragilidade / falso PASS)

| Severidade | Achado | Evidência | Impacto |
|---|---|---|---|
| Média | Linhas do PLANO hardcoded (275/352 por índice) | `check_plano()` usa `lines[274]` e `lines[351]` (script l.426/l.456). | Se o PLANO ganhar/perder linhas, o script pode checar linha errada: falha pode ser espúria (fail-safe) ou, pior, passar checando linha que não é mais a alvo. Hoje as linhas conferem com o conteúdo esperado. |
| Média | Checagens de reestimativa baseadas em presença de strings/padrões, não semântica completa | `check_reestimate()` aceita total 95/24 por regex/substring no JSON e "91 ops" + "4 integrações" + "95" no MD (l.383-401). Não verifica que o total 95 está ligado à Fase 0 no mesmo objeto semântico além do padrão; não verifica soma aritmética de todos os campos. | Um JSON malformado semanticamente mas contendo esses tokens poderia passar. Mitigado pela confirmação manual feita nesta rodada. |
| Baixa | Heurística `tg_x[4096]` "negada" por substring `no tg_x` | `check_adr_readme()` aceita qualquer linha contendo `tg_x[4096]` se também contiver `no tg_x` (l.494-499). | Falso negativo/positivo em construções ambíguas (ex.: linha que negasse e depois afirmasse). No estado atual a linha é claramente negativa ("No tg_x[4096] scratch buffer."). |
| Baixa | Não valida contagem real de "4 integrações" nem prova que 24 ⊂ 91 além de texto | Script checa ausência da frase falsa e presença de HC/MTP/95/24, mas não calcula subconjunto 24⊂91 a partir de campos de componente no JSON/MD. | Poderia perder inconsistência textual sutil. Mitigado pela inspeção manual do MD/JSON. |
| Baixa | Não cobre spike/compares/golden/pytest | Script audita só artefatos textuais/JSON e alguns `git show` no mtplx. | Fora do escopo declarado; os gates mecânicos foram reproduzidos separadamente nesta rodada. |
| Info | Âncoras `git show` no mtplx@3e6782b2 são boas (fail-closed) | `git_show()` usa `check=True` e compara linhas específicas. | Positivo: evita "passou por string solta" nos defaults/thresholds checados. |

Nenhum falso PASS concreto identificado nos pontos r8 pedidos. As fragilidades são reais, mas no estado atual não mascaram as pendências verificadas.

## 6) Critérios de veredito

- Audit script passou (exit 0, 68 PASS / 0 FAIL): **sim**.
- Pendências r8 resolvidas com evidência: **sim** (reestimativa 24 vs 27 com HC 6→4/MTP 1→0; 24⊂91 retrabalho; 91+4=95 propagado; VALIDATION_REPORT coerente; PLANO 275/352 coerente; ADR sem Xcode/SIGSEGV presente; README geometria coerente).
- Compares passam: **sim** (9/9 e 8/8, exit 0).
- Golden smoke comportamento explicado honestamente: **sim** (18/18 checks smoke, exit 0, aviso explícito de SMOKE/BLOCKED para paridade; working tree mtplx sujo documentado; não reproduzi extração limpa mas não há alegação de paridade).
- Spike válidos OK + sha match: **sim** (3 OK com sha match; 1 SKIP invalid; 1 FAIL mlx-c esperado; exit 1 esperado).
- Script audit enganoso / falso PASS concreto: **não encontrado** (fragilidades médias/baixas registradas).

VERDICT: PASS
