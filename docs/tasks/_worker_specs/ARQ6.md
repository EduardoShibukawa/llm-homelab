# ARQ6 — Logs estruturados com `tracing`

Leia `ARQ-COMMON.md`. Recurso: GPU (medir overhead). Depende de ARQ0d.

## Alvo
- `tracing` + `tracing-subscriber` no lugar dos `eprintln!` (51) e das flags avulsas de log (`LLMH_SPEC_LOG`, `LLMH_HOST_PROF` e afins):
  - spans por request e por passo de spec;
  - campos com as mesmas métricas de hoje (`tokens/step`, `verify_gpu`, `draft`…);
  - saída JSON opcional para os juízes.
- Nível padrão sem custo no caminho quente: medir com G-perf, logs desligados contra ligados.
- Manter a compatibilidade dos campos que os scripts de bench leem, ou atualizar os scripts.

## Posse
`server`, chamadas de log no `gpu`, scripts de bench que leem logs.

## Gates
G-build, G-ident, G-perf (desligado: sem diferença; ligado: overhead reportado).
