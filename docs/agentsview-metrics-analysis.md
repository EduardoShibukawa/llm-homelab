---
id: RES-AGENTSVIEW-METRICS
title: "Análise das métricas do AgentsView"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-08
---

# Análise das métricas do AgentsView

Data de referência: 2026-12-08. Fonte: `agentsview report stats`, `report activity`, `report usage daily`, `friction patterns`, `project list`, `secrets list`.

## 1. Visão geral (90 dias)

- **396 sessões humanas**, 114.265 mensagens, 4.603 mensagens de usuário.
- Duração média: **467,8 min/sessão**.
- Archetypes: quick 248, standard 65, deep 63, marathon 20.
- **118 sessões > 120 min**; **0,71 compaction/sessão**.
- Velocidade: ciclo de turno p50 0,1 s, p90 7,6 s; primeira resposta p50 0 s, p90 4,7 s; 170 mensagens/hora ativa.
- Pico de concorrência: 3 agentes simultâneos.

## 2. Agentes, modelos e custo

### Portfólio (90d)
- Por sessões: opencode 201, claude 87, antigravity-cli 60, pi 28, freebuff 13, codex 6, zed 1.
- Por tokens: opencode 15,24M, claude 14,44M, antigravity-cli 9,91M, pi 5,40M, codex 1,14M.

### Semana (121 sessões)
- Custo total: US$ 36,36.
- llm_homelab: 1.044 min, US$ 36,36.
- ws: 472 min.
- agent_harness: 65 min.

### 30 dias
- Input: 516,9M; output: 79,9M; cache read: 13,97B.
- Custo: US$ 2.191,09; economia de cache: US$ 18.772,90.
- Cache hit ratio: 98,3%.

## 3. Ferramentas e contexto

- Tool mix (90d): Bash 47.389, Read 14.862, Edit 6.938, Write 2.858, Grep 1.632, Task 732, Glob 175; total 77.582.
- Contexto pico médio: 190.912 tokens; 133 sessões > 200k.
- Edit churn médio: 0,46.
- Taxa de retry de tool: 0,00036.

## 4. Resultado e qualidade

- Outcomes (claude): 85 sucesso, 2 falha.
- Grades: A39, B24, C16, D3, F5.

### Fricção recorrente (top padrões)
- `Read` com erro: 156 ocorrências / 67 sessões.
- Hook `hkit pre` bloqueando: 97 / 41 sessões.
- Venv mismatch: 50 + 50 / ~67 sessões.
- Working directory inexistente: 28 / 8.
- `oldString` não encontrado: 17 / 12.
- Runaway loop: 12 tool calls com falhas repetidas.
- Mid-task compaction e edit churn recorrentes.

## 5. Segurança e conhecimento

- Segredos: 2 chaves Anthropic definitivas em sessões antigravity (projeto tucupi).
- Recall: 0 entradas (conhecimento curado não utilizado).
- Insights: majoritariamente erros de limite/ausência de dados.

## 6. Recomendações

### Benchmarks
1. Reportar por run: grade, tool_retry_rate, compactions_per_session, avg_edit_churn, peak_context_tokens, archetype, messages_per_active_hour.
2. Comparar variantes por custo por sucesso e tokens por sucesso.
3. Usar padrões de fricção como casos de regressão.
4. Baselines por agente/modelo, não score global único.
5. Converter runs representativos em fixtures reproduzíveis.

### Harness
1. Preflight de ambiente (venv, cwd, binários).
2. Mensagens de erro acionáveis para hook blocks e oldString mismatch.
3. Circuit breakers para runaway loops e edit churn alto.
4. Checkpoints/sumários automáticos para contexto longo.
5. Integrar scan de segredos no CI e em artefatos.
6. Dashboards de custo por projeto/modelo/agent.

### Uso diário
1. Sessões mais curtas e focadas.
2. Escolher modelo por tarefa (barato para exploração, caro para decisão).
3. Preservar cache (contexto estável).
4. Popular Recall com conhecimento de sessões bem-sucedidas.
5. Rodar scan de segredos periodicamente.
6. Aproveitar paralelização (pico atual de 3 agentes).

## 7. Limitações
- Dados de uso real, não experimentos controlados.
- Custo nem sempre reportado para todos os agentes.
- Fricção é heurística; padrões precisam validação manual.
- Recall e insights subutilizados.
