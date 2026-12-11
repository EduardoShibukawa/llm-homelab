# Análise consolidada — `llm-homelab`

> Artefato produzido pela thread local `mcp:84e4cb12…` (ornith-1.5:35b) em 2026-11-18,
> reproduzido fielmente para auditoria. Não editar.

## Propósito
Um laboratório local de LLMs rodando num **MacBook Pro M3 Max, 48 GB, macOS 27.2.1**, com dois objetivos entrelaçados:

1. **Medir e escolher** entre os modelos locais disponíveis (inferência, código, raciocínio, treinamento/fine-tuning).
2. **Integrar** esses modelos no stack de agentes (`T3 Code` / `Orca`) via provider `opencode`, garantindo contexto/tools corretos e uma política de uso sadia.

É um projeto de **investigação/decisão**, não um software a ser entregue — o artefato principal são os docs, os benchmarks e os experimentos de treinamento.

## Estrutura (`maxdepth 2`)
| Dir | O que tem |
|---|---|
| `bench/` | Benchmark consolidado (`REPORT.md`), scripts (`run.py`, `run_llama.py`, `run_mlx.py`, `run_tdd.py`, `speed_*`, `plan_run.py`), tarefas, `evalplus` |
| `docs/` | `local-smoke.md` (smoke test Ollama), `modelos-locais-t3-orca.md` (plano+decisão), `orca-local-models.md`, `t3-local-models.md` (deliverables da Fase 2) |
| `kanban/` | App JS (`SPEC.md` + `check.js`, `test.js`, `orch.py`, `package.json`); pastas `old_invalid/`, `ref/`, `runs/`, `tasks/`, `node_modules/` |
| `models/` | `bonsai2/`, `ornith-gguf/`, `qwen3.8-gguf/` (pesos GGUF) |
| `reports/` | `Modelos locais SLMs e fine tuning.md` (ranking MoE + conclusões LoRA) |
| `research_notes/` | 4 arquivos: comunidade oMLX/MLX, modelos locais/SLM/fine-tuning, inferência/benchmarks, treinamento local |
| `scripts/` | (scripts de apoio) |
| `train/` | Adaptadores LoRA (`adapters/`, `adapters_1.5b/`, `adapters_lr1e-4/`, `adapters_lr3e-4/`), `fused_0.5b/`, `fused_1.5b/`, `prep.py`, `data/` |

## Estado atual (o que já está decidido)
**Infra / modelos**
- Ollama nativo `127.0.0.1:11434` **no ar**, `ornith-1.5:35b` (35.5B qwen35moe, Q4_K_M), `context_length: 32768`, **100% Metal (GPU)**. Teste de fumaça (`docs/local-smoke.md`) → `status: ok`.
- MTPLX `127.0.0.1:8000` configurado, mas **servidor fora do ar**.
- Docker Desktop presente (8 GB RAM, overlayfs, **sem passthrough de GPU Apple**).

**Decisões tomadas**
- **Inferência local-nativa, nunca por Docker**: simulação mostrou o Docker 3–5× mais lento e incapaz de rodar os modelos de 18–20 GB nos 48 GB.
- **Cavalos de batalha**: `ollama/ornith-1.5:35b` (geral), `qwen2.5-coder:14b` (volume de código), `qwen3.8:27b` (planejamento pesado/visão via MTPLX quando subir). **Nunca dois modelos grandes ao mesmo tempo** (2×~20 GB + KV cache estoura os 48 GB).
- `OLLAMA_KEEP_ALIVE` não é repassado pelo app do Ollama → idle default ~5 min.

**Resultados do benchmark (`bench/REPORT.md`)**
- *Código* (/60): qwen2.5-coder:14b **59**, qwen3-coder:30b 57, ornith-1.5:35b 56.
- *Planejamento/raciocínio* (6 problems, /6): ornith-1.5:35b e qwen3.8:27b empatam em **5.8**; qwen3.6:27b 5.4.
- *LoRA*: **sem ganho significativo** (0.5B 5→6, 1.5B 16→15).
- *TDD (modelo escreve os testes)*: sem ganho vs one-shot (58/60 em ambos).

## O que ainda pode ser feito (próximos passos sugeridos)
1. **Validar ponta-a-ponta T3/Orca**: confirmar que a instância local responde com contexto/tools corretos nos dois agentes (a Fase 2 já tem docs, mas falta validação runtime).
2. **Decidir sobre o MTPLX**: reativar o servidor `127.0.0.1:8000` para liberar o `qwen3.8:27b` (ou aceitar que a visão/planejamento pesado fica limitado enquanto estiver down).
3. **Aprofundar o `train/`** — ainda não li os adaptadores/configs/logs em profundidade (próximo passo opcional do plano).
4. **`kanban/`** — app JS à parte; confirmar se é entregável independente ou vestígio de experimento.

---

Observações sobre a execução: este foi um trabalho **só de leitura/investigação** (sem alteração de arquivos), então não gerei nenhum artefato novo além desta síntese. O próximo passo real — leitura em profundidade de `train/` e `research_notes/*.md`, ou validação dos agentes T3/Orca — só deve ser acionado se você quiser que eu continue.
