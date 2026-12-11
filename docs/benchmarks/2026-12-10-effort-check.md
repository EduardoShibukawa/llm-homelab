---
id: BENCH-2026-12-10-EFFORT-CHECK
title: "Item 23 — resolução de reasoning_effort em tempo de execução"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# Item 23 — resolução de `reasoning_effort` em tempo de execução

Confirmação feita contra o serviço congelado (plist sha256 `4cb1ee07…`, sessão de 2026-12-10 10:12Z), com `bench/effort_check.py`: cada request declara uma tool (`read_file`), `enable_thinking: true`, `temperature 0`, `max_tokens 48`. O resultado é lido do `~/.mtplx/logs/request-log-8010.jsonl`, onde o MTPLX grava o effort **resolvido** e o orçamento do thinking guard.

| Pedido | `request_reasoning_effort` | thinking | tools | `thinking_guard.budget_tokens` |
|---|---|---|---|---|
| `high` | `high` | on | 1 | **6144** |
| `medium` | `low` | on | 1 | 1536 |
| `minimal` | — | **off** | 1 | — |
| `low` | `low` | on | 1 | 1536 |
| `xhigh` | `xhigh` | on | 1 | 12288 |

JSON: `docs/benchmarks/effort_check_20261210T101248Z_mtplx-v12.json`.

## Conclusões

- As três previsões do item 23 se confirmam: `high` chega como `high` com teto de 6.144 tokens em request com tools, `medium` vira `low`, `minimal` desliga o raciocínio.
- O aviso do item 23 também se confirma: o `/health` anuncia `effort_levels = ["xhigh","medium","low"]` (codec do backend) e **não** lista `high`, mas `high` é aceito e resolvido como `high` com orçamento de 6.144. Ler o `/health` para decidir o effort do braço teria dado a resposta errada — por isso a confirmação é no `request-log`.
- Escopo do orçamento: `request_tool_count = 1` em todas as linhas. Sem tools, o orçamento não se aplica (`_agent_thinking_budget` sai cedo); o gate e o decode_bench, portanto, só têm teto quando o harness manda tools.
- `xhigh` tem teto 12.288: se um braço pedir `xhigh`, o teto dobra em relação ao `high`.
