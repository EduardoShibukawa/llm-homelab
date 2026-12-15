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
