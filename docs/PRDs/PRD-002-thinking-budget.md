---
id: PRD-002
title: "PRD-002: Thinking Budget (Teto e Mínimo de Raciocínio)"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-002: Thinking Budget (Teto e Mínimo de Raciocínio)

## Contexto

O vídeo sobre otimização do Qwen 4 35B sugere definir um orçamento mínimo de tokens de raciocínio (ex: 25.000). No entanto, a convenção de mercado (Qwen, Anthropic, OpenAI) é que `thinking_budget` é um **teto**.

**Evidência contra a hipótese do mínimo em agente:** no LiveBench (144 runs), `xhigh` (mais raciocínio) passou 52% e `low` passou 73%, por timeouts. O mínimo só faz sentido para tarefas offline.

## Requisitos

### Teto (implementar primeiro)
1. **thinking_budget** / **reasoning.max_tokens**: teto de tokens de raciocínio
   - Default: null (sem teto explícito; o servidor aplica teto por effort apenas no braço MTPLX de referência com --agent-thinking-budget auto: low 1536 / high 6144 / xhigh 12288; no MTPLX de fábrica, sem teto). O Qwen4 mapeia `medium` → `low`; `high` recebe 6144 no caminho de request. No braço de referência o teto vem acompanhado do novelty-close do thinking guard (fecha o raciocínio quando um 24-grama se repete 3× em 4096 tokens, após 1024 tokens; ASR-001)
   - Quando definido, o modelo para de raciocinar após N tokens
   - Mecanismo de corte: injeção do token de fim de raciocínio ao atingir N (supressão do logit de continuação)
   - Convenção: Qwen, Anthropic, OpenAI
   - Implementar primeiro (caso útil para agentes)

### Mínimo (extensão, desligado por padrão)
2. **min_thinking_tokens**: mínimo de tokens de raciocínio
   - Default: null (sem mínimo)
   - Quando definido, o modelo deve usar pelo menos N tokens
   - Mecanismo "hard": suprimir token de fim de raciocínio (logit −∞) até N tokens
   - Mecanismo "soft": ao tentar fechar, injetar "Wait"/continuação (budget forcing do s1)
   - Desligado por padrão (experimental)

### Interação com outros parâmetros
- Se `max_tokens` < `min_thinking_tokens`: qual vence? (definir)
- `reasoning_effort` ∈ {xhigh, high, low, off} (encoder já tem)
- Risco de loop/repetição quando se força raciocínio (medir taxa de n-gramas repetidos)

## Trade-offs

| Config | Latência | Qualidade | Uso |
|---|---|---|---|
| thinking_budget=4096 (teto) | Limita a 4K tokens | Evita overthinking | Agentes com tool calls |
| min_thinking_tokens=25000 (mínimo) | ~4 min/turno (100 tok/s) | Mais raciocínio | Tarefas complexas offline |
| Sem teto nem mínimo | Padrão | Padrão | Chat |

## Critérios de aceite

- [ ] thinking_budget=4096 → modelo usa ≤ 4096 tokens de raciocínio
- [ ] thinking_budget=null → teto padrão por effort (L13)
- [ ] min_thinking_tokens=25000 → modelo usa ≥ 25.000 tokens (se habilitado)
- [ ] thinking="off" → thinking_budget e min_thinking_tokens ignorados
- [ ] pass@1 em eval definido (pendente: não existe eval de matemática no bench/) não piora com teto
- [ ] taxa de loop < Y% com mínimo (medir n-gramas repetidos) — pendente: definir Y

## Classificação

**Experimento** — testar no MTPLX antes de escrever no engine. Hipótese: forçar raciocínio melhora pass@1 em tarefas complexas. Eval: subconjunto de matemática + s2_kv_wal, N ≥ 3 seeds.