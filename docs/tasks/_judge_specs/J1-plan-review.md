# Judge J1 — Revisão do plano de fatias para finalizar o MVP

Você é o JUIZ (sessão nova, somente leitura exceto o arquivo de saída). Responda em português.

## Contexto
Repo `/Users/shibuka/Projetos/llm-homelab`. Leia primeiro:
- `docs/handoffs/2026-12-10-mvp-engine-qwen4.md` (estado atual)
- `docs/vision/MVP.md`, `docs/PLANO_ENGINE.md` (Fases 0-2), `docs/specs/SPEC-001-api.md`, `docs/specs/SPEC-002-hybrid-state.md`
- `docs/tasks/TASK-002-fase-0-1-loader-tokenizer-encoder.md`, `docs/tasks/TASK-002-artifacts/SMOKE_VS_PARIDADE.md`
- Código: `engine/crates/**` (Rust), referência MTPLX limpa em `/tmp/mtplx-clean/mtplx` (principalmente `qwen4_exp.py` ou equivalente; use `grep -rl "hc_count"`), pack em `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`.
- Dumps de referência: `docs/tasks/TASK-002-artifacts/dumps/` (embed_out, layer_00..04, layer_39, final_mixed, logits_last para token 9419 "Hello").

## Objetivo do projeto
Finalizar o MVP do engine Rust (CPU-oracle primeiro, depois Metal quando preciso) do Qwen4-35B-A3B: forward de 40 camadas com paridade por bloco vs MTPLX, geração real via API OpenAI+SSE, sampling, thinking on/off, tool-calling, gates Fase 0-2.
Restrições: máquina Mac 48 GB RAM, pack 33 GB (quantizado q4/q8 affine), GPU em série, não tocar `/Users/shibuka/Projetos/mtplx`. Workers de execução são modelos NVIDIA via `pi` (capacidade média: precisam de specs pequenas, verificáveis, com comandos de teste exatos).

## Plano de fatias proposto pelo coordenador (valide, critique, reordene)
- S1: Fechar paridade `layer_39_out -> final_mixed -> logits_last` (mixer top + lm_head), investigando max_abs_diff 0.1508. Teste Rust `--ignored` lendo `.npy`.
- S2: Harness de captura com proveniência completa + dumps de blocos intermediários da camada 0 (GDN) e da camada 3 (QSA): entrada, HC read, norm, attn/GDN out, MoE out, HC write. (Python/MTPLX limpo, GPU série.)
- S3: Camada 0 em Rust CPU (HC + GDN + MoE com dequant on-the-fly) com paridade vs `layer_00_out` (entrada = embed tiled x4).
- S4: Camadas 1-2 (GDN) e camada 3 (QSA+indexer+RoPE), paridade vs `layer_01..04`.
- S5: Encadear 40 camadas + KV/GDN state; paridade `layer_39_out`, `logits_last` (KL/top-1), greedy N tokens vs MTPLX.
- S6: Ligar geração real ao server (SSE+non-stream, stop ids), sampler completo (temp/top_p/top_k/min_p/penalties/seed), thinking on/off+budget.
- S7: Tool-calling parser (golden) + e2e.
- S8: Baseline tok/s; decisão de otimização (Metal/rayon) necessária para atingir ≥40 tok/s do MVP; gates e documentação.

## Entregável
Escreva `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` com:
1. Veredito (GO / GO condicional / NO-GO) e riscos principais (inclua viabilidade de CPU 48 GB e latência por token do oracle).
2. Plano de fatias corrigido: ordem, dependências, e para CADA fatia: escopo exato, arquivos que o worker pode editar, comandos de teste/gate exatos, critérios de aceite numéricos, e o que o worker NÃO deve fazer.
3. Onde estão os detalhes arquiteturais críticos (nomes de tensores, fórmulas GDN/QSA/HC/MoE/PLE conforme o código MTPLX, com caminhos de arquivo e linhas) que os workers precisarão; liste-os por fatia para colocar nas specs.
4. Quais fatias podem ser paralelizadas sem conflito (cuidado: GPU/RAM série, 33 GB pack).
5. Definição realista de "MVP concluído" dado o orçamento de uma sessão longa: o que é must-have vs. deferível, com justificativa.
Não edite nenhum outro arquivo.
