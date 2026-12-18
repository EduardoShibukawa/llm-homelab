# ARQ0c — Comandos nomeados (`justfile`)

Leia `ARQ-COMMON.md`. Recurso: compila. Depende de ARQ0b.

## Alvo
`justfile` na raiz com receitas que embutem lock, `--release`, `--test-threads=1`, pack e verificação de AC:
- `just test` (workspace);
- `just gate <teste>`;
- `just gates-pack` (todos os da regra comum);
- `just bench-server <porta> <ctx...>` (sobe, mede, mata o servidor; corrige o problema de servidor órfão visto no juiz IDXij);
- `just ab <ref-base> <ref-novo> <ctx...>` (alternado);
- `just ratchet`;
- `just judge-copy <tag>` (git archive + symlink de `bench/` + ratchet apontado).

Se `just` não estiver instalado, use `Makefile` e documente. Atualize `TIDX-COMMON.md`, `ARQ-COMMON.md` e as specs de juiz para citar as receitas.

## Posse
`justfile` (novo), scripts em `docs/tasks/_runner/` que ele chamar, docs citados.

## Gates
Cada receita executada uma vez, com a saída no relatório. Os resultados são iguais aos dos comandos longos equivalentes.

## Adendo do coordenador (2026-12-18)
- Base: commit `b103266` (padrões IDXr ligados; PIPE ligado). Sem commit, reset, checkout ou stash; o coordenador integra.
- Inclua `just ab-v14d <ref-base>` chamando `bench/tools/ab_v14d.py` e faça `bench-server` amostrar o clock com `bench/tools/gpufreq.py` (os campos de clock do `run_decode.py`).
- As receitas de GPU usam `lockf -k /tmp/llmh-pack.lock` e abortam fora de AC (mesma guarda da ARQ0b). Para provar "uma execução de cada", rode `gates-pack` uma vez e `bench-server` só com 1K, N=1; `ab` pode ser demonstrado com `ref-base = ref-novo = HEAD` em 1K, N=2.
- `bench/` é ignorado pelo git: arquivos novos nele precisam ser listados no relatório para o coordenador adicionar com `git add -f`.
- Relatório `docs/tasks/_worker_reports/ARQ0c.md`.
