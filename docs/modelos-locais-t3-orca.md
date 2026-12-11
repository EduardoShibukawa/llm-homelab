---
id: RES-MODELOS-LOCAIS-T3-ORCA
title: "Modelos locais no T3 e no Orca — plano e decisão"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-11-18
---

# Modelos locais no T3 e no Orca — plano e decisão

Data: 2026-11-18 · Máquina: MacBook Pro M3 Max, 48 GB, macOS 27.2.1

## 1. O que já existe (recon)

| Peça | Estado |
|---|---|
| Ollama nativo (`127.0.0.1:11434`) | **No ar**, 12 modelos, `100% GPU` (Metal) |
| MTPLX (`127.0.0.1:8000`) | Configurado no `~/.config/opencode/opencode.json`, mas **servidor down** |
| OpenCode CLI | Enxerga tudo: `mtplx/...` + 12 `ollama/<modelo>` |
| T3 | Provider `opencode` ativo; lista `omittedModels: 67` → locais já entram na lista |
| Orca | `agent-model-catalog.db` já contém `mtplx/mtplx-qwen38-27b-optimized-speed` para os agentes `opencode`/`opencode2` |
| Docker | Desktop, **8 GB de RAM**, overlayfs, **sem passthrough de GPU Apple** |

Conclusão do recon: **o caminho de integração não precisa ser inventado.** T3 e Orca herdam o catálogo do OpenCode. O trabalho é (a) escolher modelo, (b) garantir contexto/tools corretos, (c) validar ponta a ponta, (d) política de uso.

## 2. Local nativo vs Docker (medido, não estimado)

Simulei o teto do Docker no macOS rodando o **mesmo modelo, mesmo prompt, CPU-only** (`num_gpu=0`):

| Ornith 1.5 9B | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|
| Nativo GPU/Metal | 54,4 (média do bench) | 539 |
| CPU-only (≈ teto do Docker) | 18,7 | **98** |

Bench nativo confirma `100% GPU` em todos os modelos grandes; Ollama no Docker carrega `0 GB VRAM` porque **Docker Desktop no macOS não acessa a GPU Apple** (VM Linux, sem Metal).

Impacto real no uso agêntico: prefill é o gargalo. Um turno típico tem 10–20k tokens de contexto (system + tools + arquivos). A 98 tok/s de prefill, só *ler* o contexto leva ~100–200 s por turno; a 539 tok/s, ~20–37 s.

**Limite físico:** a VM tem 8 GB. `ornith-1.5:35b` (20 GB) não carrega. Nem `qwen3.8:27b` (18 GB).

### Veredito

**Inferência: local nativo, sempre.** Docker só se justifica para:
- servir modelo para *outros* containers (ex.: Langfuse, já em Docker) via host `host.docker.internal`;
- um futuro nó Linux com GPU (aí `ollama/ollama:rocm|cuda` faz sentido);
- isolar dependências de um server custom.

Para o seu caso (um único Mac, 48 GB, Metal): Docker é **3–5x mais lento**, perde prefill, e não roda os modelos bons. Não usar para inferência.

## 3. Escolha de modelos (base: `bench/REPORT.md` + `bench/speed_results.jsonl`)

| Papel | Modelo | Evidência | Custo |
|---|---|---|---|
| **Agente local padrão** | `ollama/ornith-1.5:35b` | 56/60 code, **20/20 com thinking**, planning 5,8, tools+thinking+vision, template com tools | 20 GB, 36–86 tok/s |
| **Edição em massa / rápido** | `ollama/qwen2.5-coder:14b` | **59/60 code** (melhor acerto), tools | 9 GB, 33 tok/s |
| **Raciocínio pesado** | `qwen3.8:27b` (via MTPLX) | planning 5,8, 20/20 think, vision; já tem provider + imagem | 18 GB, 53 tok/s no Ollama / 15 tok/s MTPLX |
| **Visão / screenshot→código** | `qwen3.8:27b` ou `ornith-1.5:35b` | ambos `vision` | — |
| **Evitar como agente** | `deepseek-r1:32b` (timeout 900 s), `qwen3.6:35b-a3b` (truncou no cap de 8k) | bench | — |

Decisão: **`ollama/ornith-1.5:35b` é o cavalo de batalha local**; `qwen2.5-coder:14b` para volume; `qwen3.8:27b` para planejamento/visão quando o MTPLX estiver de pé.

## 4. Quando usar local vs nuvem

| Situação | Use |
|---|---|
| Código offline, dado sensível, cliente/NDA | **Local** (ornith 35B) |
| Tarefa repetitiva em lote (renomear, docstrings, testes, migração mecânica) | **Local** (14B ou 35B) |
| Loop longo e não assistido onde custo por token importa | **Local 35B**, com orçamento de contexto |
| Planejamento/visão de um problema difícil | **Local qwen3.8 27B** ou nuvem se houver orçamento |
| Multi-arquivo, refactor grande, >100k tokens de contexto | **Nuvem** (local degrada: 32k útil, tool-call menos confiável) |
| Tarefa de alto risco (deploy, migração de dados, produção) | **Nuvem** + revisão humana |
| Paralelismo (2+ agentes) | **Um local + resto nuvem** — 2x35B = 40 GB+, estoura 48 GB com KV cache |

## 5. Plano de implementação

### Fase 0 — fundação (feito neste chat)
- [x] Recon de Ollama/MTPLX/OpenCode/T3/Orca/Docker
- [x] Bench local vs Docker
- [x] Decisão de modelo e política de uso

### Fase 1 — padronizar o provider (1 arquivo, fonte única) — ✅ APLICADA em 2026-11-18

`~/.config/opencode/opencode.json` agora tem os providers `mtplx` e `ollama` (backup em `~/.config/opencode/opencode.json.bak-20261118-101048`). Config aplicada:

```json
"ollama": {
  "npm": "@ai-sdk/openai-compatible",
  "name": "Ollama (local)",
  "options": { "baseURL": "http://127.0.0.1:11434/v1" },
  "models": {
    "ornith-1.5:35b": {
      "name": "Ornith 1.5 35B (local)",
      "tool_call": true,
      "reasoning": true,
      "limit": { "context": 32768, "output": 8192 }
    },
    "qwen2.5-coder:14b": {
      "name": "Qwen2.5 Coder 14B (local)",
      "tool_call": true,
      "limit": { "context": 32768, "output": 8192 }
    }
  }
}
```

Por que não 262k: KV cache de 35B em 256k consome dezenas de GB; 48 GB não comporta junto com o modelo.
Valor final: **64k de contexto e 16k de output** (ver incidente abaixo — 32k é apertado demais para a compactação do OpenCode).

**Achado importante:** o `limit.context` do provider é **cosmético**. O endpoint `/v1` do Ollama não aceita `num_ctx`, então o servidor continuou em 262 144 (`n_ctx_slot = 262144`) mesmo com o JSON declarando 32k. O cap real é do servidor, via app: `~/Library/Application Support/Ollama/db.sqlite`, `settings.context_length` (era 262144). Alterado para **32768** com o app parado, backup em `db.sqlite.bak-*`.

Evidência depois do restart (`serve` PID novo, `OLLAMA_CONTEXT_LENGTH=32768`):

| | Antes | Depois |
|---|---|---|
| `n_ctx_slot` no log | 262 144 | **32 768** |
| VRAM do 35B | 27,4 GB | **21,7 GB** (−5,7 GB) |
| `opencode run --model ollama/ornith-1.5:35b` | — | **FASE1-FINAL-OK** |

`OLLAMA_KEEP_ALIVE` **não** funciona aqui: o app monta o env do `serve` e não repassa a variável (só `NO_CLOUD`, `MODELS`, `CONTEXT_LENGTH`). O default é 5 min; para 30 min seria preciso rodar `ollama serve` fora do app. Fica como trade-off: 5 min de idle custa ~5 s de recarga.

### Incidente 2026-11-18 — compactação falhou com 32k

Sintoma: thread `mcp:84e4cb12…` (análise do repo inteiro) terminou `failed` com
`Session.StepFailedError: Compaction summary reached the output token limit`.

Cadeia de causa:

1. A sessão cresceu até **32.606 tokens** de prompt.
2. Com `context_length=32768`, o Ollama truncou: `n_tokens = 32767, truncated = 1`.
3. O OpenCode tentou **compactar** o histórico, mas o prompt de compactação contém a
   conversa inteira — ele mesmo não cabia mais no contexto.
4. Sem resumo válido, o run é marcado `failed` (a última chamada chegou a durar 2m40s).

Correção aplicada: `context_length` 32768 → **65536** (app Ollama) e `limit` do provider
`context: 65536, output: 16384`.

| Verificação | Antes | Depois |
|---|---|---|
| `truncated` em prompt de 28,8k | — | **0** |
| `truncated` em prompt de 45,6k | teto era 32.767 | **0** (45.664 tokens) |
| VRAM do 35B | 21,7 GB (32k) | **22,4 GB (64k)** |

Lição de operação: em local, **não deixe a sessão chegar perto do teto** — a compactação
precisa de espaço para ler o histórico *e* escrever o resumo. Para análise de repo inteiro,
o certo é nuvem; o local serve para tarefa delimitada.

### Fase 2 — janelas de validação (em paralelo, 1 local por vez)
- **Janela Orca**: confirmar catálogo, fixar `ornith-1.5:35b` como modelo de agente, lançar sessão de teste com `--model` e registrar receipt.
- **Janela T3**: confirmar que `ollama/ornith-1.5:35b` aparece/seleciona como provider `opencode`, rodar turno real, medir latência e tool-call.
- Saída de cada uma: `docs/orca-local-models.md` e `docs/t3-local-models.md`.

### Fase 3 — operação
- Subir MTPLX (`:8000`) só quando precisar de visão/qwen3.8; senão Ollama basta.
- `OLLAMA_KEEP_ALIVE=30m` para não recarregar 20 GB a cada turno.
- Healthcheck antes de sessão longa: `curl -s localhost:11434/api/ps`.
- Nunca 2 modelos grandes simultâneos: 2x20 GB + KV estoura.

## 6. Riscos

| Risco | Mitigação |
|---|---|
| `num_ctx` default alto → swap/morte | Fixar 32k no provider |
| Thinking come o cap de output e devolve conteúdo vazio (visto no bench) | `output: 8192` + prompt "responda direto" quando não precisar de raciocínio |
| Tool-call menos confiável que nuvem | Validar schema; preferir 35B ao 14B para tools |
| Docker 8 GB induzir a erro | Não usar Docker para inferência |
| Concorrência de sessões | 1 modelo local grande por vez |
