# Juiz — TASK-000/Spike r8 (rodada r9, judge novo)

Siga `docs/tasks/_judge_specs/COMMON.md` no que se aplica (você NÃO implementa; só valida e escreve o veredito). Responda em português.
Escreva o relatório em `docs/tasks/_judge_reports/judge-task000-r8-r9.md`. Última linha exatamente `VERDICT: PASS` ou `VERDICT: FAIL`.

## Contexto
Rodada anterior: `docs/reviews/2026-12-10-validacao-final-spike-task000-r8.md` (FAIL em reestimativa/VALIDATION_REPORT/PLANO coerência; PASS no inventário/compares/spike/golden smoke com ressalvas). Worker de docs correu (ctx_e300c129d858, nvidia nemotron) e o orquestrador criou `scripts/audit_task000_artifacts.py`.

## O que julgar (evidência própria)
1. Rode `cd /Users/shibuka/Projetos/llm-homelab && python3 scripts/audit_task000_artifacts.py` e cole a saída completa. O script deve sair 0.
2. Confirme manualmente os pendências do r8:
   - Reestimativa: 24 vs 27 explicado de verdade (HC 6→4, MTP 1→0), sem "contagem dupla eliminada" falsa (24 ⊂ 91; Fase 4 = retrabalho), 4 vs 5 integrações fechado e propagado (91+4=95). Ver `docs/tasks/TASK-000-artifacts/phase0_reestimate_by_route.{md,json}`.
   - VALIDATION_REPORT: `QSACache.state` = 4 elementos @3e6782b2; sem "teste ajustado localmente"; bloqueadores consistentes; 56/56; nota SKIP_VERIFY_SNAPSHOT openai.py:1001/1010. Ver `docs/tasks/TASK-000-artifacts/VALIDATION_REPORT.md`.
   - PLANO_ENGINE.md:275 coerente com integrações (91+4=95); l.352/cronograma sem “14-22 semanas provisórias”.
   - ADR/README menores: ADR sem "Xcode" (SIGSEGV é o bloqueio real), README geometria coerente com kernel (NUM_SIMDGROUPS=2, ROWS_PER_SIMDGROUP=4, sem tg_x positivo).
3. Reproduza gates mecânicos do TASK-000 (números seus):
   - `cd /Users/shibuka/Projetos/llm-homelab && python3 docs/tasks/TASK-000-artifacts/compare_logits_activations.py --test`
   - `cd /Users/shibuka/Projetos/llm-homelab && python3 docs/tasks/TASK-000-artifacts/compare_greedy_decode.py --test`
   - `cd /Users/shibuka/Projetos/llm-homelab && PYTHONPATH=/Users/shibuka/Projetos/mtplx /Users/shibuka/Projetos/mtplx/.venv/bin/python docs/tasks/TASK-000-artifacts/golden_tests_task000_7_12.py --test` (registre PASS/FAIL e se depende de working tree sujo do mtplx; `git -C /Users/shibuka/Projetos/mtplx status --short` para evidência)
4. Sanity spike: `cd /Users/shibuka/Projetos/llm-homelab && python3 spike/phase_minus_1/validate_results.py` (exit 1 esperado por legados/invalid; confirme que os 3 braços válidos OK + sha match).
5. Verifique `scripts/audit_task000_artifacts.py` não é frágil/enganoso (falsos positivos como o tg_x negado, paths hardcoded errados, checks que passam por string solta). Aponte falhas por severidade.

## Critérios
- PASS: audit script passa, pendências r8 acima realmente resolvidas com evidência, compares passam, smoke test comportamento explicado honestamente, spike válidos OK. 
- FAIL: qualquer pendência r8 ainda falsa/inconsistente, script audit engana (falso PASS) ou falha em checagem real, ou regressão nos gates mecânicos.

## Restrições
- Não edite nada além de `docs/tasks/_judge_reports/judge-task000-r8-r9.md`.
- Não rode GPU benchmarks novos (só validate_results.py que lê JSONs). 
- Não toque /Users/shibuka/Projetos/mtplx.
