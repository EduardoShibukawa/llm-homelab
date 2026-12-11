---
id: EVAL-ANALISE-LOCAL
title: "Avaliação da análise da thread local"
type: review
status: archived
layer: "7. Reviews, Audits & Model Validations"
updated: 2026-11-18
---

# Avaliação da análise da thread local

Data: 2026-11-18 · Avaliado: `docs/analise-thread-original.md` (produzido por `ornith-1.5:35b`
na thread `mcp:84e4cb12…`) · Auditor: `docs/auditoria-local.md` (mesmo modelo, thread
`mcp:8e9b78dc…`)

## Método

Duas camadas independentes:

1. **Auditoria local** — o próprio `ornith-1.5:35b` recebeu 8 afirmações e verificou contra o
   repo/serviços com ferramentas reais. Levou **2m53s** e escreveu `docs/auditoria-local.md`.
2. **Fact-check de ground truth** — conferência direta no filesystem/serviços, incluindo
   afirmações que **não** foram dadas ao auditor.

## Fact-check completo

| # | Afirmação do artefato | Veredito | Evidência |
|---|---|---|---|
| 1 | M3 Max, 48 GB, macOS 27.2.1 | ✅ | `sysctl`/`sw_vers` |
| 2 | `bench/` com REPORT, run*, plan_run, evalplus | ✅ | `ls bench` |
| 3 | `docs/` com os 4 arquivos citados | ✅ | `ls docs` |
| 4 | `kanban/` com SPEC, check.js, test.js, orch.py, package.json | ✅ | `ls kanban` |
| 5 | `reports/` com "Modelos locais SLMs e fine tuning.md" | ✅ | `ls reports` |
| 6 | `research_notes/` com **4 arquivos** | ❌ **errado** | são **5 .md em 2 pastas** (`comunidade.md` ficou de fora) |
| 7 | `scripts/` = "scripts de apoio" | ✅ | `orca-local.sh` |
| 8 | `train/` com 4 adapters + fused + prep + data | ✅ | `ls train` |
| 9 | ornith 35.5B `qwen35moe` Q4_K_M | ✅ | `/api/show` |
| 10 | `context_length: 32768` | ⚠️ **desatualizado** | agora **65536** (fix do incidente) |
| 11 | MTPLX `:8000` fora do ar | ✅ | `curl` falha |
| 12 | Docker 8 GB, sem GPU Apple | ✅ | `docker info` 7,75 GiB |
| 13 | "Docker 3–5× mais lento e incapaz de rodar 18–20 GB **nos 48 GB**" | ⚠️ **impreciso** | o número veio de um **proxy CPU-only**, não do Docker; e a incapacidade é da **VM de 8 GB**, não dos 48 GB do host |
| 14 | Bench: 14b=59, 30b=57, 35b=56 | ✅ | `REPORT.md` |
| 15 | LoRA sem ganho (5→6, 16→15); TDD 58/60 | ✅ | `REPORT.md` |
| 16 | "Fase 2 já tem docs, **mas falta validação runtime**" | ❌ **contraditório** | os próprios docs que ele listou (§2 GPU, §3 tool-call) **são** validação runtime, feita antes da análise |

**Placar: 12 confirmados, 1 errado, 3 imprecisos/desatualizados.**

## O que a auditoria local pegou

- ✅ O erro real de contagem (`research_notes`: 4 vs 5).
- ✅ Usou ferramentas de verdade (`ls`, `ollama show`, `curl`, `docker system info`) — não "achou".
- ✅ Formato estável, 8/8 linhas, evidência curta, nota justificada.

## O que a auditoria local **não** pegou

1. **Erro injetado por mim**: eu escrevi `report/` no prompt (o artefato diz `reports/`). Ela
   marcou como erro do artefato — não tinha como saber, mas mostra o risco de ancoragem.
2. **`context_length: 32768` desatualizado** — ela checou presença, não atualidade.
3. **"incapaz nos 48 GB"** — aceitou o enquadramento errado sem confrontar com a VM de 8 GB.
4. **"falta validação runtime"** — não cruzou com os docs que ela mesma listou.

Padrão: o modelo local é bom em **verificar existência/valor** (checklist objetivo) e fraco em
**coerência interna e atualidade** (o que exige comparar fontes, não só ler).

## Notas

| Objeto | Nota | Justificativa |
|---|---|---|
| Análise original (na época) | **7,0/10** | Estrutura e números corretos; erra contagem, enquadramento do Docker e se contradiz sobre validação |
| Análise como documento atual | **5,5/10** | `context_length` e status da Fase 2 já mudaram |
| Auditoria local | **6,5/10** | Precisa e com uso real de ferramentas, mas só valida o que foi perguntado |
| Custo dos dois | **~3 min, R$ 0** | 2m53s local, 100% GPU |

## Conclusão de uso

O resultado é **utilizável como síntese**, não como documento de estado. Para auditoria, o
local serve bem a um **checklist fechado de fatos verificáveis**; para julgar coerência e
atualidade, precisa de um segundo passo (diff com docs/`git log`) ou de um modelo mais forte.

Receita que funcionou: *checklist numerado + "não edite nada além de X" + pedido de evidência
curta por linha*. Tempo ~3 min, custo zero, e o erro mais grave (contagem) foi encontrado.
