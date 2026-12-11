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

## Estrutura

| Diretório | O que é |
|---|---|
| `docs/` | Validação ponta-a-ponta de modelos locais no T3/Orca (GPU, tool-call, latência, limitações). **O núcleo de conhecimento.** |
| `bench/` | Baterias de benchmark: tarefas TDD, inferência (`run*.py`), avaliação de planejamento (`plan/`), EvalPlus (`evalplus_*`), app kanban (`kanban/`). Sintese em `bench/REPORT.md`. |
| `research_notes/` | Estudos citados: SLMs, fine-tuning (LoRA), quantização (oMLX), speculative decoding (MTP). |
| `train/` | Experimento de LoRA em bases Qwen2.5-Coder (0.5B/1.5B) com mlx. Base já fundida (`fused_*`) + checkpoints. |
| `models/` | Pesos GGUF (Ollama/llama.cpp) + safetensors (treino). **Ignorado pelo git.** |
| `scripts/` | `orca-local.sh` — wrapper versionado para lançar agente no modelo local ( workaround p/ falta de flag de modelo no CLI do Orca). |
| `reports/` | Síntese estratégica: próximos experimentos. |

## Uso diário (local)

```bash
# Healthcheck do Ollama (modelo na GPU?)
curl -s localhost:11434/api/ps | jq '.models[] | {name, size_vram}'

# Lançar agente opencode no local (35B)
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
