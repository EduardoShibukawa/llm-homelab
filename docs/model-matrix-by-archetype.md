---
id: RES-MODEL-MATRIX
title: "Matriz de modelos por archetype (SPEC-A11)"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-12-10
---

# Matriz de modelos por archetype (SPEC-A11)

Base: AgentsView (90d) + uso local (Ollama/MLX). Objetivo: escolher modelo por tipo de tarefa.

## Archetypes observados

| Archetype | Sessões (90d) | Característica |
|---|---:|---|
| quick | 249 | Tarefas curtas, baixo contexto |
| standard | 65 | Tarefas médias, edição moderada |
| deep | 63 | Tarefas longas, alto contexto |
| marathon | 20 | Sessões >120 min, muito contexto |

## Matriz recomendada

| Archetype | Primário (remoto) | Alternativa (local) | Fallback | Racional |
|---|---|---|---|---|
| quick | hy4-flash-free / qwen3.8-flash-free | qwen2.5-coder:7b (Ollama) | deepseek-v4.1-flash-free | Custo baixo, latência baixa |
| standard | claude-sonnet-5-5 | qwen2.5-coder:14b (Ollama) | mistral-large-4 | Equilíbrio custo/qualidade |
| deep | claude-opus-5-5 | qwen2.5-coder:32b (Ollama/MLX) | nemotron-3-ultra | Qualidade alta, contexto longo |
| marathon | claude-opus-5-5 | qwen2.5-coder:32b (MLX) | claude-fable-5-2 | Estabilidade, contexto, reasoning |

## Regras de uso

1. **Exploração/barata**: usar modelos free ou locais 7B/14B.
2. **Decisão/edição crítica**: usar Claude Sonnet/Opus.
3. **Contexto >150k**: preferir Opus ou modelo local 32B com checkpoint.
4. **Latência sensível**: evitar modelos >30B remotos; usar local se possível.

## Fallback e troca

- Se custo por sucesso do modelo primário > 2x do fallback, trocar.
- Se p90 de latência > 10s em quick, trocar para modelo menor.
- Se edit churn > 0,6, usar modelo mais forte.

## Validação sugerida

- 3 tarefas reais por archetype.
- Medir: success_rate, cost_per_success, tokens_per_success, latency_p90, edit_churn.

## Próximo passo

Rodar baseline com 2 modelos por archetype e atualizar esta matriz.
