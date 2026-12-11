---
id: TASK-AGENTSVIEW-ACTIONS
title: "Ações de melhoria — AgentsView"
type: task
status: active
layer: "6. Tasks & Execution Tracking"
updated: 2026-12-10
---

# Ações de melhoria — AgentsView

Artefato de planejamento: cada ação com **WHAT** (o que fazer), **WHY** (por que), **HOW** (como), prioridade e impacto esperado.

## P0 — Imediato

### A1. Chaves Anthropic detectadas (provável teste)
- **WHAT**: Investigar as 2 ocorrências `sk-ant-…eeff` na sessão antigravity (projeto tucupi); provavelmente chaves de teste.
- **WHY**: Evitar alarme falso; ainda assim manter higiene de segredos.
- **HOW**: Confirmar se são test keys; se forem, apenas redigir/mascarar nos artefatos. Se forem reais, revogar e substituir.
- **Impacto**: Baixo (se teste); manter scan preventivo.

### A2. Preflight de ambiente
- **WHAT**: Checagem pré-execução de cwd, venv, binários e env vars.
- **WHY**: 131 venv mismatch + 34 cwd inexistente + command not found.
- **HOW**: Criar função `preflight()` no harness que valida antes de rodar; usar `mise` para fixar versões de ferramentas e `bun` para runtime JS quando aplicável; retornar erro claro e sugestão de correção.
- **Impacto**: Alto; reduz falhas previsíveis.

### A3. Scan de segredos no CI (opcional/adiado)
- **WHAT**: Bloquear commit/PR com segredos (Anthropic, etc.).
- **WHY**: 2 chaves já vazadas; prevenção.
- **HOW**: (Adiado por decisão atual) Quando retomar: gitleaks/trufflehog no CI + hook pre-commit + redação automática em artefatos.
- **Impacto**: Crítico; previne novos vazamentos.

---

## P1 — Curto prazo

### A4. Circuit breaker para runaway loops
- **WHAT**: Bloquear tool idêntica chamada 3+ vezes com mesmos args.
- **WHY**: 16 padrões de retry loop; desperdício de tokens.
- **HOW**: **Não encontrado neste repositório**; implementar no harness/agent wrapper. Rastrear (tool, args) por sessão; após 3 repetições, abortar e pedir replanejamento.
- **Impacto**: Médio-alto; economiza tokens/tempo.

### A5. Checkpoints de contexto (complexo; sessão dedicada)
- **WHAT**: Resumo automático antes de 150k tokens.
- **WHY**: 133 sessões >200k; 0,71 compaction/sessão.
- **HOW**: Requer pesquisa e experimento. Definir métricas de sucesso antes: redução de compactions, custo por sucesso, taxa de intervenção humana. Ao atingir limiar, gerar sumário estruturado (decisões, arquivos, pendências) e compactar contexto.
- **Impacto**: Alto; melhora qualidade e custo.

### A6. Melhorar hints do hook hkit
- **WHAT**: Mensagens acionáveis + sugestão de comando.
- **WHY**: 97 bloqueios do hook; fricção alta.
- **HOW**: Incluir motivo, regra violada e comando sugerido na mensagem de erro.
- **Impacto**: Alto; reduz tentativas repetidas.

### A7. Segurança de edição (oldString)
- **WHAT**: Validar oldString antes de edit; exigir re-read; patch atômico.
- **WHY**: 17 mismatches + 596 edit churn.
- **HOW**: Verificar existência exata; se falhar, sugerir diff; aplicar todas as edits em transação.
- **Impacto**: Médio; reduz retrabalho.

---

## P2 — Médio prazo

### A8. Estender métricas para outros agentes
- **WHAT**: Instrumentar opencode, pi, freebuff (hoje claude-only).
- **WHY**: Baselines incompletos; decisões enviesadas.
- **HOW**: Adicionar coleta de custo/qualidade nesses agentes; normalizar schema.
- **Impacto**: Médio; melhora comparabilidade.

### A9. Popular Recall
- **WHAT**: Extrair conhecimento de sessões bem-sucedidas para Recall.
- **WHY**: Recall com 0 entradas; conhecimento não reutilizado.
- **HOW**: Pipeline pós-sessão que extrai decisões/padrões e salva em Recall.
- **Impacto**: Médio; acelera tarefas futuras.

### A10. Ajustar insights
- **WHAT**: Gerar insights por projeto ativo; evitar erros de limite.
- **WHY**: Insights inúteis (erros de limite/dados vazios).
- **HOW**: Filtrar por projeto com atividade recente; validar dados antes de gerar.
- **Impacto**: Baixo-médio; melhora observabilidade.

### A11. Consolidar modelos por archetype
- **WHAT**: Definir modelo padrão por tipo de tarefa (quick/standard/deep/marathon).
- **WHY**: Uso diversificado e custo variável.
- **HOW**: Matriz archetype → modelo (barato para exploração, caro para decisão); medir custo por sucesso.
- **Impacto**: Médio; otimiza custo.

---

## P3 — Longo prazo

### A12. Benchmark por custo por sucesso + UI em tempo real
- **WHAT**: Medir custo por tarefa concluída e exibir geração/métricas em tempo real.
- **WHY**: Tokens não refletem valor entregue; falta visibilidade do que está sendo gerado.
- **HOW**: Definir task set; registrar sucesso/custo; comparar variantes. Adicionar UI de benchmark ao vivo (código gerado, métricas, custo, contexto) para observabilidade.
- **Impacto**: Alto; decisões baseadas em valor + UX de benchmark.

### A13. Fixtures de regressão a partir de traces
- **WHAT**: Converter traces reais de fricção em testes.
- **WHY**: Prevenir regressões de padrões conhecidos.
- **HOW**: Selecionar sessões com padrões; criar casos reproduzíveis; rodar em CI.
- **Impacto**: Médio; aumenta confiabilidade.

### A14. Dashboards de custo
- **WHAT**: Visualizar custo por projeto/modelo/agent.
- **WHY**: Gasto concentrado em antigravity; falta visibilidade.
- **HOW**: Exportar métricas do AgentsView para dashboard (Grafana/etc.).
- **Impacto**: Médio; melhora gestão.

---

## Resumo de impacto esperado

| Prioridade | Ações | Impacto principal |
|---|---|---|
| P0 | A1, A2, A3 | Segurança + ambiente |
| P1 | A4–A7 | Fricção de execução/edição |
| P2 | A8–A11 | Observabilidade + custo |
| P3 | A12–A14 | Benchmarks + governança |
