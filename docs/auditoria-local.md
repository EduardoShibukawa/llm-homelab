---
id: AUDIT-LOCAL
title: "Auditoria local (só leitura) — 2026-11-18"
type: review
status: archived
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-11-18
---

# Auditoria local (só leitura) — 2026-11-18

Verificação das 8 afirmações contra o repositório e serviços reais.

| # | Afirmação | Veredito | Evidência curta |
|---|---|---|---|
| 1 | bench/ contém REPORT.md, run.py, run_llama.py, run_mlx.py, run_tdd.py, plan_run.py, evalplus | **CONFIRMADO** | ls confirma os 6 scripts (.py), REPORT.md e a pasta evalplus_out/ + evalplus_run.py/evalplus_all.sh |
| 2 | kanban/ contém SPEC.md, check.js, test.js, orch.py, package.json | **CONFIRMADO** | ls confirma os 5 arquivos listados (também há runs/, node_modules/, etc.) |
| 3 | report/ existe com 'Modelos locais SLMs e fine tuning.md' | **ERRADO** | O arquivo existe em `reports/` (com s), não em `report/` — erro de digitação na afirmação |
| 4 | research_notes/ tem '4 arquivos' | **IMPRECISO** | São 5 arquivos .md: 4 em `Modelos locais SLMs e fine tuning/` + 1 em `Comunidade oMLX MLX quant/` |
| 5 | train/ tem adapters/, adapters_1.5b/, adapters_lr1e-4/, adapters_lr3e-4/, fused_0.5b/, fused_1.5b/, prep.py, data/ | **CONFIRMADO** | ls confirma todas as 6 pastas de pesos, prep.py e data/ |
| 6 | ornith-1.5:35b reporta família qwen35moe e Q4_K_M | **CONFIRMADO** | `ollama show`: `family: qwen35moe`, `quantization: Q4_K_M` |
| 7 | REPORT.md diz 14b=59, 30b=57, 35b=56 | **CONFIRMADO** | tabela Code (/60): qwen2.5-coder:14b 59, qwen3-coder:30b 57, ornith-1.5:35b 56 |
| 8 | MTPLX 127.0.0.1:8000 fora do ar e Docker 8 GB RAM | **CONFIRMADO** | curl à :8000 = falha (000); `docker system info`: Total Memory 7.747GiB (~8 GB) |

## Nota: 7/10

Dois erros mais graves: **(1)** a afirmação 3 cita o caminho incorreto `report/` (sem s), quando o arquivo real vive em `reports/` — muda o diretório e o nome do artefato-chave de decisão da Fase 2; **(2)** a afirmação 4 diz "4 arquivos" em research_notes/, mas são 5 (falta a pasta `Comunidade oMLX MLX quant/` com `comunidade.md`), o que altera a contagem e a cobertura de pesquisa listada. O resto confere: a estrutura de bench/kanban/train, os metadados do modelo (qwen35moe/Q4_K_M), os números do benchmark e o estado MTPLX/Docker estão todos de acordo com a realidade do repositório e dos serviços locais.
