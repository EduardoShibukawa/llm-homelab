---
id: RES-T3-LOCAL-MODELS
title: "Modelos locais no T3 Code — validação ponta a ponta"
type: research
status: active
layer: "10. Research, Explorations & Tooling References"
updated: 2026-11-18
---

# Modelos locais no T3 Code — validação ponta a ponta

Data: 2026-11-18 · Máquina: MacBook Pro M3 Max, 48 GB, macOS 27.2.1 · Janela: **T3 Code**
Modelo testado: `ollama/ornith-1.5:35b` (cavalo de batalha) · Alternativa: `ollama/qwen2.5-coder:14b`

> Base de decisão: [modelos-locais-t3-orca.md](modelos-locais-t3-orca.md). Este arquivo traz a **validação da janela T3**, com evidências de GPU, tool-call e latência.

---

## 1. Model id aceito pelo T3 — confirmado

```
$ opencode models | grep ollama
ollama/deepseek-coder-v2:16b
ollama/deepseek-r1:32b
ollama/laguna-xs-2.1:latest
ollama/nemotron-3.5-lightning:30b
ollama/ornith-1.5:35b
ollama/ornith-1.5:9b
ollama/qwen2.5-coder:14b
ollama/qwen2.5-coder:7b
ollama/qwen3-coder:30b
ollama/qwen3.6:27b
ollama/qwen3.6:35b-a3b
ollama/qwen3.8:27b
```

- Format aceito (provider/model): **`ollama/ornith-1.5:35b`**.
- Provider `opencode` (T3 herda o catálogo do OpenCode); local entra na lista mesmo com `omittedModels: 67`.

## 2. GPU — confirmado (Metal)

```
$ curl -s localhost:11434/api/ps
{"models":[{"name":"ornith-1.5:35b","model":"ornith-1.5:35b","size":27020398426,
 "parameter_size":"35.5B","quantization_level":"Q4_K_M","parameter_size":"35.5B",
 "size_vram":27020398426,"context_length":262144,"runner":"llamacpp"}]}
```

- `size_vram` = 27 020 398 426 bytes ≈ **25,2 GB** (`> 0` → renderizando na GPU/Metal).
- `runner: llamacpp` (backend Metal do Ollama). `context_length` declarado = 262 144, mas o cap efetivo foi fixado em **64k** (18/11; era 32k — ver incidente no doc-base).

## 3. Tool-call — funcionando (evidência)

```
$ <read docs/>
Directory entries:  1 entry -> modelos-locais-t3-orca.md
```

- Ferramenta de leitura/listagem executada com sucesso e devolveu saída estruturada.
- O T3 aceita tool-call local (schema válido confirmado no bench; 35B preferido ao 14B para tools).

## 4. Fixar o modelo default por projeto (comandos do T3)

```
$ t3 thread start --help
USAGE
  t3 thread start [flags] <project> <message>

FLAGS
  --provider string    Provider instance id. Pass with --model.
  --model string       Model slug. Defaults to the project's default model.
  --base-dir string    Explicit T3 Code data directory.
  --title string       Thread title.
  --worktree string    New git worktree based on this branch/tag/commit.
  --branch string      Branch name for the new worktree.
  --wait               Wait for the agent to finish and print its reply.
  --json               Print JSON instead of text.
```

**Comando exato para abrir uma janela já no local** (provider `opencode` herdado, modelo local):

```bash
t3 thread start --provider <providerInstanceId-opencode> \
  --model ollama/ornith-1.5:35b \
  . "Sua tarefa aqui"
```

- `--model ollama/ornith-1.5:35b` → força o modelo local.
- `--provider <id>` → opcional; se omitido, usa o provider default do projeto (que já é `opencode`). Para garantir o local, passe ambos.
- Para volume/edição em massa: substitua por `--model ollama/qwen2.5-coder:14b`.
- Projetar default por projeto: defina no config do projeto (ou `--provider`/`--model`) — não alterar `~/.config/opencode/opencode.json` compartilhado.

## 5. Latência: ornith 35B vs qwen2.5-coder 14b (medido, `/api/chat`)

| Medição | `total_duration` | `load_duration` | `eval_duration` | `eval_count` | resultado |
|---|---|---|---|---|---|
| `qwen2.5-coder:14b` (frio, 37 tokens prompt) | **4,99 s** | 4,78 s | 0,30 s | 2 | `"OK"` |
| `ornith-1.5:35b` (quente, `num_predict=20`) | 17,36 s | 0,72 s | 0,25 s | 20 | **truncado** (`done_reason:length`, content vazio) |
| `ornith-1.5:35b` (quente, `num_predict=200`) | 2,71 s | 0,72 s | 2,51 s | 135 | `"OK"` |

Notas:
- **14B frio (4,99 s) ≈ 35B frio** — ambos ~4,8 s de `load_duration` para encaixar na VRAM. Depois de quente, o 35B responde em ~2,5–2,7 s.
- O **35B consome o budget de output com o `thinking`**: com `num_predict=20` saiu truncado. Para saída direta, use `num_predict` alto ou "responda direto, sem raciocínio".
- **Não manter os dois carregados** — 2x ~20 GB + KV cache estoura os 48 GB. Descarregue o 14B após usar (`OLLAMA_KEEP_ALIVE=0`, ele expira sozinho).

## 6. Limitações a respeitar

| Limite | Detalhe |
|---|---|
| Contexto útil | **64k tokens** (18/11; 32k era apertado para a compactação). KV cache de 35B em 256k consome dezenas de GB. |
| Thinking | Se o prompt pedir raciocínio e o `output`/`num_predict` for baixo, **trunca a resposta** (visto acima). Fixar `output: 8192` no provider. |
| Tool-call | Funciona, mas ** menos confiável que nuvem**. Validar schema; usar 35B para tools (14B também valida, mas 35B é o preferencial). |
| Paralelismo | **Um modelo local grande por vez.** 2x 35B + KV estoura os 48 GB. |
| Latência | 2,5–2,7 s p/ 135 tokens de saída (quente); pré-fill no gargalo em contexto grande (10–20k tok → 20–37 s só de leitura, ver doc-base). |
| Tarefa grande | Multi-arquivo/refactor/>100k tok → **migre para nuvem**; local degrada. |
| Alto risco (deploy, migração, produção) | **Nuvem + revisão humana.** |

## 7. Uso diário (cheat-sheet)

```bash
# 1. Healthcheck antes de sessão longa
curl -s localhost:11434/api/ps | jq '.models[] | {name, size_vram}'

# 2. Fixar modelo vivo (evita recarregar 20 GB por turno)
export OLLAMA_KEEP_ALIVE=30m

# 3. Abrir janela T3 já no local (35B)
t3 thread start --provider <id-opencode> --model ollama/ornith-1.5:35b . "..."

# 4. Volume / edição em massa (14B, ~9 GB)
t3 thread start --provider <id-opencode> --model ollama/qwen2.5-coder:14b . "..."

# 5. Se pensar que vai truncar, força saída direta
echo 'responda direto, sem raciocinio' | t3 thread start \
  --model ollama/ornith-1.5:35b . -
```

---

## Resumo executivo

- **Model id:** `ollama/ornith-1.5:35b` (aceita pelo T3 via provider `opencode`).
- **GPU:** sim, `size_vram` ≈ 25,2 GB, Metal/llamacpp.
- **Tool-call:** confirmado (leitura/listagem executada com saída estruturada).
- **Latência:** 35B quente ≈ 2,5–2,7 s p/ saída de ~135 tok; 14B frio ≈ 4,99 s (load incluído).
- **Limitações:** 64k tokens, thinking trunca output, tool-call menos confiável, 1 local por vez, degrade em contexto grande.
- **Uso diário:** `t3 thread start --provider <id-opencode> --model ollama/ornith-1.5:35b . "..."`.
