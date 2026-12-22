# llm-homelab

Laboratório local para **medir e usar LLMs de inteligência artificial** em máquina própria.

Máquina: MacBook Pro M3 Max, 48 GB · Backend: Ollama / llama.cpp / MLX · Agente: Orca + OpenCode/T3.

> Este repositório **não versiona pesos** (`models/`), venv, ou artefatos de run.
> Veja o [.gitignore](.gitignore). Os pesos são baixados de novo quando necessário.

## Propósito

Validar modelos locais (Ollama) como substitutos de nuvem para tarefas de
programação e trabalho de agente — medindo qualidade, latência, uso de GPU e
limitações — e documentar o uso diário (cheat-sheet) e o próximo ciclo de
experimentos.

## Estrutura (o que está versionado)

O `.gitignore` usa allowlist (`/*` e depois `!/engine/`, `!/docs/`, `!/ui/` ...). O
laboratório local tem mais pastas (`models/`, `train/`, `research_notes/`, `reports/`,
venvs), mas elas **não estão no git**.

| Caminho | O que é |
|---|---|
| `engine/` | Inference engine próprio em Rust + Metal/MSL para Qwen4-35B-A3B no M3 Max (workspace com 7 crates: `backend`, `loader`, `model`, `gpu`, `harness_io`, `tokenizer`, `server`). Mapa em [`engine/ARCHITECTURE.md`](engine/ARCHITECTURE.md). Só compila em macOS (Apple Silicon). |
| `ui/` | Dashboard local (Bun + Hono + Vite + React 19): sessões, métricas, benchmarks, playground. |
| `docs/` | Base de conhecimento (OKF): visão, ADRs, ASRs, PRDs, specs, tasks, benchmarks, reviews. Índice em [`docs/README.md`](docs/README.md). |
| `bench/` | Benchmarks versionados: `decode_bench/`, `greenfield/`, `tools/`. |
| `scripts/` | Scripts de bench, A/B, quality gate e `serve.ts` (start/stop do servidor). |
| `.claude/skills/` | Skills para agentes: `llmh-orchestrate`, `llmh-pr-verify`, `llmh-kernel-parity`, `llmh-bench`. |
| `Makefile`, `justfile`, `mise.toml` | Comandos nomeados (testes, gates de GPU, bench, ratchet, serve). |
| `HANDOFF.md`, `CONTRIBUTING.md` | Estado do plano do engine (snapshot de 2026-12-10 a 12-14) e checklist de PR. |

## Comandos do engine e da UI

```bash
mise run check          # cargo check do workspace (release, com testes)
mise run test           # testes de lib do workspace
make test               # suíte completa do workspace (serial, release)
make gate TEST=<teste>  # um gate de GPU (precisa do pack, AC e do lock da GPU)
make ratchet            # confere métricas contra docs/benchmarks/ratchet.json
mise run serve:start    # sobe o servidor local (scripts/serve.ts)
cd ui && bun install && bun test && bun run dev
```

Os gates de GPU exigem o pack de pesos local, energia na tomada e
`lockf -k /tmp/llmh-pack.lock`; veja [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Uso diário (local)

```bash
# Healthcheck do Ollama (modelo na GPU?)
curl -s localhost:11434/api/ps | jq '.models[] | {name, size_vram}'

# Lançar agente opencode no local (35B)
# scripts/orca-local.sh não está versionado (fica só na máquina local)
./scripts/orca-local.sh "Explique o módulo de auth"

# Ou na UI (chat)
ORCA_LOCAL_SURFACE=chat ./scripts/orca-local.sh "oi"

# Trocar de modelo via variável de ambiente
ORCA_LOCAL_MODEL=ollama/qwen2.5-coder:14b ./scripts/orca-local.sh
```

Ver `docs/orca-local-models.md` e `docs/t3-local-models.md` para detalhes,
limitações e o cheat-sheet completo.

## Não versionar

- `models/` (GGUF/safetensors)
- `.venv/`, `__pycache__/`
- `**/node_modules/`
- logs de run (`*.log` intermediários)

Ver [.gitignore](.gitignore).
