---
id: SPEC-AGENTSVIEW-IMPROVEMENT
title: "Specs de implementação — AgentsView (llm-homelab)"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-10
---

# Specs de implementação — AgentsView (llm-homelab)

Base: `docs/agentsview-improvement-actions.md` e `docs/agentsview-metrics-deep-analysis.md`.

Cada spec abaixo é independente e pode ser delegada a um subagent.

---

## SPEC-A9 — Popular Recall com conhecimento de sessões bem-sucedidas

### Objetivo
Reutilizar conhecimento de sessões bem-sucedidas para acelerar tarefas futuras.

### Escopo
- Configurar extração de recall no AgentsView.
- Definir critérios de sessão elegível (sucesso, grade A/B, baixo churn).
- Validar qualidade das entradas extraídas.

### Requisitos
- Habilitar `[recall.extract]` com modelo e servidor.
- Criar recipe/filtro para sessões de alto valor.
- Rodar extração em lote controlado.
- Revisar amostra (precision/recall manual).

### Tarefas
1. Inspecionar configuração atual (`agentsview recall extract status/doctor`).
2. Escolher modelo de extração (local ou remoto) e servidor.
3. Ativar extração em dry-run/preview.
4. Definir filtro de sessões elegíveis.
5. Executar extração em lote pequeno.
6. Revisar 20 entradas manualmente.
7. Documentar recipe e métricas.

### Critérios de aceite
- Recall > 0 entradas aceitas.
- Amostra de 20 entradas com ≥80% úteis.
- Documentação de recipe e comando de reexecução.

### Métricas de sucesso
- Número de entradas aceitas.
- Taxa de utilidade manual.
- Tempo de extração por sessão.

### Riscos
- Custo de modelo.
- Ruído/entradas irrelevantes.

---

## SPEC-A10 — Ajustar insights para projetos ativos

### Objetivo
Fazer insights refletirem projetos ativos e evitar erros de limite/dados vazios.

### Escopo
- Filtrar insights por projeto com atividade recente.
- Validar dados antes de gerar.
- Reduzir erros de limite.

### Requisitos
- Identificar projeto ativo (últimos 7/30 dias).
- Gerar insights apenas para esses projetos.
- Tratar ausência de dados gracefully.

### Tarefas
1. Listar projetos ativos via AgentsView.
2. Ajustar comando/fluxo de insight para filtrar por projeto.
3. Testar geração para 1-2 projetos.
4. Documentar critérios e comandos.

### Critérios de aceite
- Insights gerados sem erro de limite para projetos ativos.
- Nenhum insight vazio publicado.

### Métricas de sucesso
- Insights úteis por projeto ativo.
- Taxa de erro de geração.

### Riscos
- Mudança de API/comando do AgentsView.

---

## SPEC-A11 — Matriz de modelos por archetype

### Objetivo
Definir modelo padrão por tipo de tarefa (quick/standard/deep/marathon) para otimizar custo/qualidade.

### Escopo
- Mapear archetypes para modelos locais/remotos.
- Documentar trade-offs.
- Criar recomendação de uso diário.

### Requisitos
- Usar dados de uso real (tokens, custo, latência).
- Separar exploração (barato) vs decisão (caro).
- Incluir modelos locais (Ollama/MLX) e remotos.

### Tarefas
1. Levantar modelos disponíveis e métricas.
2. Criar matriz archetype → modelo.
3. Definir fallback e critérios de troca.
4. Documentar em cheat-sheet.
5. Validar com 3 tarefas reais.

### Critérios de aceite
- Matriz documentada e usável.
- Pelo menos 3 tarefas validadas.

### Métricas de sucesso
- Custo por sucesso por modelo.
- Latência p90 por archetype.

### Riscos
- Overfit em tarefas específicas.

---

## SPEC-A12 — Benchmark por custo por sucesso + UI em tempo real

### Objetivo
Medir valor entregue (custo por sucesso) e visualizar geração/métricas ao vivo.

### Escopo
- Definir task set de benchmark.
- Registrar sucesso/custo/tokens.
- UI simples para acompanhar runs.

### Requisitos
- Task set reprodutível.
- Coleta de métricas por run.
- Visualização em tempo real (código, métricas, custo, contexto).

### Tarefas
1. Definir task set (5-10 tarefas).
2. Criar harness de execução e coleta.
3. Implementar UI mínima (terminal/web) para run ao vivo.
4. Rodar baseline com 2 modelos.
5. Documentar resultados.

### Critérios de aceite
- Baseline com ≥2 modelos.
- UI mostrando métricas ao vivo.
- Relatório de custo por sucesso.

### Métricas de sucesso
- cost_per_success.
- tokens_per_success.
- success_rate.

### Riscos
- Escopo de UI pode crescer.

---

## SPEC-A13 — Fixtures de regressão a partir de traces reais

### Objetivo
Prevenir regressões de padrões de fricção conhecidos.

### Escopo
- Selecionar traces representativos.
- Converter em casos reproduzíveis.
- Rodar em CI/manual.

### Requisitos
- Padrões: runaway loop, edit churn, compaction, venv/cwd, oldString, hook block.
- Casos mínimos reproduzíveis.

### Tarefas
1. Selecionar 1 trace por padrão.
2. Criar fixture (input + expected).
3. Implementar runner de verificação.
4. Documentar como adicionar novos casos.

### Critérios de aceite
- ≥6 padrões cobertos.
- Runner executável localmente.

### Métricas de sucesso
- Número de padrões cobertos.
- Tempo de execução do suite.

### Riscos
- Traces podem conter segredos (redigir).

---

## SPEC-A14 — Dashboards de custo

### Objetivo
Visualizar custo por projeto/modelo/agent para gestão.

### Escopo
- Exportar métricas do AgentsView.
- Gerar dashboard (script/HTML) ou integração.

### Requisitos
- Dados de 30 dias.
- Agrupamento por projeto/modelo/agent.
- Atualização simples.

### Tarefas
1. Definir formato de export (JSON/CSV).
2. Criar script de coleta.
3. Gerar visualização (tabela/HTML simples).
4. Documentar uso e agendamento.

### Critérios de aceite
- Dashboard executável com dados reais.
- Documentação de uso.

### Métricas de sucesso
- Tempo para gerar dashboard.
- Cobertura de dados.

### Riscos
- Dependência de ferramentas externas.

---

## Ordem sugerida de execução

1. SPEC-A11 (matriz) — baixo risco, alto valor diário.
2. SPEC-A13 (fixtures) — protege regressões.
3. SPEC-A14 (dashboards) — visibilidade.
4. SPEC-A9 (Recall) — requer configuração.
5. SPEC-A10 (insights) — depende de dados.
6. SPEC-A12 (benchmark UI) — maior escopo.
