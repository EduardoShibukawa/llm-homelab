# ARQ0d — Configuração única e ciclo de vida das variáveis `LLMH_*`

Leia `ARQ-COMMON.md`. Recurso: **janela exclusiva + GPU**. Depende de ARQ1 (tabela de variáveis) e ARQ2.

## Alvo
1. **Struct única de configuração** (ex.: `gpu::config::EngineConfig`):
   - lida uma vez no início (`from_env`) e passada adiante;
   - flags de caminho quente em `OnceLock` ou no próprio plano;
   - nenhum `std::env::var` fora desse módulo (exceto testes).
2. **Classificar as 111 variáveis** (a partir da tabela da ARQ1) em produção, diagnóstico e A/B.
3. **Variáveis de A/B já decididas** pelos juízes (ex.: `LLMH_IDXJ_*`, layouts forçados): propor remoção numa lista. **Não remova sem aprovação do coordenador.**
4. **Regra nova no `TIDX-COMMON.md`:** flag de experimento nasce com dono e prazo. Depois do veredito do juiz, ela vira padrão ou é apagada.

## Posse
Módulo `config` novo; as chamadas `env::var` substituídas; `TIDX-COMMON.md`.

## Gates
G-build, G-ident, G-pack, G-perf. Teste unitário de `from_env` com ambiente injetado.
