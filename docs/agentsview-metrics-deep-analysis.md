---
id: RES-AGENTSVIEW-DEEP-ANALYSIS
title: "AgentsView — Análise acionável"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-08
---

# AgentsView — Análise acionável

Data de referência: 2026-12-08. Escopos: 90 dias (stats), 30 dias (usage), 7 dias (activity), fricção acumulada (1.518 padrões).

## 1. Resumo executivo

- 396 sessões humanas, 114.328 mensagens, 4.606 mensagens de usuário.
- Fricção dominante: shell/ambiente (883 ocorrências), edit churn (596 padrões), hook hkit (97), venv mismatch (131), cwd inexistente (34), retry loops (16), compaction mid-task (9).
- Contexto: pico médio 190.912 tokens; 133 sessões acima de 200k; 0,71 compaction/sessão.
- Custo: US$ 2.191 em 30 dias; economia de cache US$ 18.773 (hit ratio 98,3%).
- Qualidade (Claude): 85 sucessos, 2 falhas; grades A39 B24 C16 D3 F5.
- Segurança: 2 chaves Anthropic definitivas vazadas em sessões antigravity.
- Conhecimento: Recall com 0 entradas; insights majoritariamente inúteis.

### Top 5 ações de maior impacto

1. **Preflight de ambiente** (venv, cwd, binários) — elimina ~165 ocorrências diretas (venv+cwd) e reduz falhas de shell.
2. **Melhorar UX do hook hkit** (mensagens acionáveis, allowlist) — 97 ocorrências.
3. **Checkpoints de contexto** em sessões longas — reduz 0,71 compaction/sessão e custo.
4. **Segurança de edição** (validação de oldString, re-read, patch atômico) — 596 churn + 17 mismatches.
5. **Scan de segredos no CI** — 2 chaves já vazadas.

---

## 2. Métricas que importam (com limiares)

### 2.1 Volume e sessão

| Métrica | Valor | Leitura | Ação |
|---|---:|---|---|
| sessions_human | 397 | Todo uso é interativo | Separar baselines human vs. automação |
| messages_total | 114.328 | 24,8 msgs por msg de usuário | Reduzir ruído de tool calls |
| duration_minutes (média) | 466,65 | 29,7% marathon (>120 min) | Checkpoints >60 min |
| user_messages (média) | 11,60 | Maioria curta; 20 sessões >51 turnos | Replanejar quando >30 turnos |
| peak_context_tokens (média) | 190.912 | 33,5% >200k | Resumo antes de 150k |
| tools_per_turn (média) | 1,19 | Uso moderado | Alertar >4 tools/turno |

### 2.2 Velocidade

| Métrica | Valor | Leitura | Ação |
|---|---:|---|---|
| turn_cycle_seconds p50/p90 | 0,1 / 7,6 | Cauda longa | Investigar turnos >7s |
| first_response_seconds p50/p90 | 0 / 4,7 | Primeira resposta rápida | Benchmark por modelo |
| messages_per_active_hour | 170,24 | Throughput alto | KPI de produtividade |

### 2.3 Ferramentas

| Categoria | Calls | % | Leitura | Ação |
|---|---:|---:|---|---|
| Bash | 47.413 | 61,1 | Domina e concentra erros | Melhorar tools nativas |
| Read | 14.863 | 19,2 | Leitura intensiva | Cache de leitura |
| Edit | 6.938 | 8,9 | Edição frágil | Validação oldString |
| Write | 2.859 | 3,7 | Escrita moderada | Patch atômico |
| Grep | 1.633 | 2,1 | Pouco usado | Incentivar busca nativa |
| Task | 732 | 0,9 | Subagentes | Aumentar paralelismo |
| Glob | 175 | 0,2 | Quase não usado | Melhorar descoberta |

### 2.4 Modelos (top 5 por tokens)

| Modelo | Tokens | Leitura | Ação |
|---|---:|---|---|
| claude-opus-5-5 | 11.541.189 | Líder em tokens | Reservar para decisão |
| hy4-flash-free | 8.610.786 | Alto volume free | Exploração/barato |
| nvidia/nemotron-3-ultra | 3.621.539 | Médio | Avaliar custo-benefício |
| claude-fable-5-2 | 1.897.795 | Médio | Comparar com Opus |
| qwen3.8-flash-free | 1.742.052 | Alto volume free | Tarefas simples |

### 2.5 Adoção

| Métrica | Valor | Leitura | Ação |
|---|---:|---|---|
| plan_mode_rate | 0 | Plan mode não usado | Testar em deep/marathon |
| subagents_per_session | 0,425 | Subagentes em 42% | Aumentar paralelismo |
| distinct_skills | 12 | Bom reúso | Padronizar skills eficazes |
| claude_only | true | Métricas só Claude | Estender para opencode/pi/freebuff |

### 2.6 Agentes (sessões / tokens / mensagens)

| Agente | Sessões | Tokens | Mensagens | Leitura |
|---|---:|---:|---:|---|
| opencode | 201 | 15.243.714 | 34.101 | Principal por sessões |
| claude | 87 | 14.436.874 | 48.776 | Mais verbose |
| antigravity-cli | 60 | 9.910.410 | 13.330 | Concentra custo |
| pi | 28 | 5.400.822 | 9.634 | Uso moderado |
| freebuff | 14 | — | 5.296 | Uso leve |
| codex | 6 | 1.135.579 | 3.180 | Baixo volume |
| zed | 1 | 1.082 | 11 | Negligível |

### 2.7 Cache (Claude)

| Métrica | Valor | Leitura | Ação |
|---|---:|---|---|
| cache_hit_ratio | 0,9831 | Excelente | Preservar prefixo estável |
| saved_vs_uncached | US$ 16.324 | 9,6x o gasto | Priorizar cache em benchmarks |
| spent | US$ 1.698 | Custo real baixo | Monitorar regressões |

### 2.8 Outcomes (Claude)

| Métrica | Valor | Leitura | Ação |
|---|---:|---|---|
| success / failure | 85 / 2 | Alta taxa, amostra pequena | Ampliar cobertura |
| grades A/B/C/D/F | 39/24/16/3/5 | 72,4% A/B; 5 F graves | Analisar os 5 F |
| tool_retry_rate | 0,00036 | Raro globalmente | Reportar por sessão |
| compactions_per_session | 0,7126 | Frequente | Checkpoints |
| avg_edit_churn | 0,4598 | Edição repetida | Re-read antes de re-edit |

---

## 3. Taxonomia de fricção (evidência)

| Categoria | Ocorrências | Sessões | Exemplo | Correção proposta |
|---|---:|---:|---|---|
| Shell (geral) | 883 | 768 | Erros variados de shell | Preflight + mensagens claras |
| Edit churn | 596 padrões | 596 | Arquivo editado 3-4x em 10 msgs | Patch atômico + re-read |
| Hook hkit (bloqueio) | 97 | 41 | PreToolUse:Bash hook error | Melhorar hints/allowlist |
| Venv mismatch | 131 | 67 | VIRTUAL_ENV não corresponde | Ativar venv correto |
| CWD inexistente | 34 | 11 | Working directory does not exist | Validar cwd antes de executar |
| Retry loop | 16 padrões | 16 | Tool chamada 3-9x idêntica | Circuit breaker |
| Mid-task compaction | 9 padrões | 9 | 2 compactions durante trabalho | Checkpoints de contexto |
| Workaround/TODO | 186 | 186 | TODO, hack, temporary | Rastrear dívida técnica |
| Read error | 156 | 67 | read: (erro) | Validar path antes |
| Edit error | 106 | 68 | oldString não encontrado | Validação de patch |
| Write error | 21 | 20 | Falha de escrita | Verificar permissões |
| Run terminal error | 42 | 31 | Comando falhou | Mensagens acionáveis |
| Frustration | 2 | 2 | Texto de frustração | Alertar e replanejar |
| Deferral | 1 | 1 | "next session" | Rastrear adiamentos |

### 3.1 Detalhamento de erros de shell

| Subtipo | Ocorrências | Leitura |
|---|---:|---|
| Hook block (hkit pre) | 97 | Gate de segurança bloqueando |
| Venv mismatch | 131 | Ambiente Python inconsistente |
| CWD inexistente | 34 | Diretório temporário removido |
| Command not found | 9 | Binário ausente (ex.: ruff) |
| Outros erros de shell | 731 | Testes falhando, compilação, etc. |

### 3.2 Workarounds (186 padrões)

- TODO: 129
- temporary: 25
- hardcoded: 21
- workaround: 6
- hack: 2
- for now: 3

**Leitura**: dívida técnica explícita; muitos "TODO" em sessões de orquestração.

---

## 4. Benchmarks: como usar as métricas

### 4.1 Definição de tarefa padrão

- Separar por archetype: quick, standard, deep, marathon.
- Usar sessões reais como fixtures (traces de fricção).
- Medir por agente/modelo, não score global.

### 4.2 KPIs mínimos por run

1. success_rate
2. cost_per_success
3. tokens_per_success
4. tool_retry_rate
5. compactions_per_session
6. avg_edit_churn
7. peak_context_tokens
8. duration_minutes
9. messages_per_active_hour

### 4.3 Casos de regressão sugeridos

- Runaway loop (tool idêntica 3+ vezes).
- Edit churn (arquivo editado 3+ vezes em 10 msgs).
- Mid-task compaction.
- Venv mismatch.
- CWD inexistente.
- oldString not found.
- Hook block.

### 4.4 Baselines por agente

- Comparar opencode vs. claude vs. pi vs. freebuff.
- Normalizar por tokens e por sucesso.

---

## 5. Harness: backlog técnico

### P0 (imediato)

1. **Rotacionar chaves Anthropic vazadas** (2 findings).
2. **Preflight de ambiente**: verificar venv, cwd, binários antes de executar.
3. **Scan de segredos no CI** (bloquear commit com chave).

### P1 (curto prazo)

4. **Circuit breaker para runaway loops**: bloquear tool idêntica 3+ vezes.
5. **Checkpoints de contexto**: resumo automático antes de 150k tokens.
6. **Melhorar hints do hook hkit**: mensagem acionável + sugestão de comando.
7. **Validação de oldString**: exigir re-read antes de edit; patch atômico.

### P2 (médio prazo)

8. **Estender métricas** para opencode, pi, freebuff (hoje claude-only).
9. **Popular Recall** com conhecimento de sessões bem-sucedidas.
10. **Ajustar insights** para projetos ativos (evitar erros de limite).
11. **Consolidar modelos por archetype**: barato para exploração, caro para decisão.

### P3 (longo prazo)

12. **Benchmark por custo por sucesso** (não por tokens brutos).
13. **Fixtures de regressão** a partir de traces reais.
14. **Dashboards** de custo por projeto/modelo/agent.

---

## 6. Uso diário: playbook

1. **Sessões curtas e focadas**: evitar marathon; usar checkpoints.
2. **Escolher modelo por tarefa**: free para exploração, Claude para decisão.
3. **Preservar cache**: contexto estável; evitar mudar system prompt.
4. **Paralelizar**: pico atual de 3 agentes; há espaço para mais.
5. **Rodar scan de segredos** periodicamente.
6. **Popular Recall** com aprendizados de sessões bem-sucedidas.
7. **Monitorar fricção**: revisar top padrões semanalmente.

---

## 7. Limitações

- Dados de uso real, não experimentos controlados.
- Métricas de custo/qualidade são claude-only.
- Fricção é heurística; padrões precisam validação manual.
- Recall e insights subutilizados.
- Code attribution indisponível para Cursor.
- Atividade de 7 dias pode não representar padrão de longo prazo.
