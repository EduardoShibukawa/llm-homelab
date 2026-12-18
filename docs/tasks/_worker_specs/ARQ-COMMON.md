# Preâmbulo comum — fatias T-ARQ (estruturação do engine)

Responda e documente em português; código e comentários técnicos em inglês são ok.

## Leia antes

- `docs/ADRs/006-engine-layered-runtime.md` (camadas, invariantes, padrões).
- `docs/tasks/TASK-004-estruturacao.md` (backlog e prioridade).
- `docs/reference/rust-perf-conventions.md`.
- `docs/tasks/_worker_specs/TIDX-COMMON.md`: as regras de GPU, pack, paridade e ratchet valem iguais aqui.

## Regras

1. **Estrutura, não comportamento.** Nenhuma mudança de algoritmo, kernel, limiar ou resultado numérico. Uma fatia que precise mudar comportamento para de trabalhar e pergunta ao coordenador via `ask`.
2. **Mudança mecânica separada de qualquer outra.** Um diff de "mover código" não traz correção de bug junto. Se achar bug, registre no relatório e não corrija na mesma fatia.
3. **Workspace compartilhado** (Orca sem worktree neste projeto):
   - Edite só os arquivos da sua spec.
   - Sem commit, reset, checkout, stash, clean nem `cargo clean`; o coordenador integra.
   - Fatias de **janela exclusiva** só começam quando o coordenador confirmar que não há outra fatia aberta.
4. **GPU:** `lockf -k /tmp/llmh-pack.lock`, `--release`, `--test-threads=1`, em AC (confira `pmset -g batt` antes de cada medição e grave a saída).

## Comandos nomeados (ARQ0c)

As receitas abaixo ficam na raiz e implementam a regra de GPU em um único runner (`docs/tasks/_runner/arq0c.py`):

- `just test` — workspace em release e serial;
- `just gate <teste>` — um gate Rust de `-p gpu`;
- `just gates-pack` — todos os gates G-pack listados abaixo;
- `just bench-server <porta> <ctx...>` — sobe o servidor release, mede com `run_decode.py`/clock de `gpufreq.py`, mata o grupo inteiro e confere que a porta ficou fechada;
- `just ab <ref-base> <ref-novo> <ctx...>` — A/B alternado ABBA com servidores frescos e árvores por `git archive`;
- `just ab-v14d <ref-base>` — helper `bench/tools/ab_v14d.py`;
- `just ratchet` — ratchet em modo `check`;
- `just judge-copy <tag>` — `git archive` + symlink de `bench/` + ratchet apontado.

Variáveis para demonstrações reduzidas: `BENCH_RUNS`/`BENCH_WARMUP` no `bench-server`, `AB_RUNS` no `ab` e `AB_V14D_CYCLES` no `ab-v14d`. Os defaults são N=3, warmup=1, N=3 por braço e 4 ciclos, respectivamente.

Em hosts sem `just`, use o `Makefile` da raiz (mesmo runner e mesmos resultados): `make test`, `make gate TEST=<teste>`, `make gates-pack`, `make bench-server PORT=<porta> CTX='1k 8k'`, `make ab REF_BASE=<ref> REF_NEW=<ref> CTX='1k 8k'`, `make ab-v14d REF_BASE=<ref>`, `make ratchet` e `make judge-copy TAG=<tag>`. Ao reportar gates, execute a receita correspondente uma vez e inclua a saída.

## Gates (os que se aplicam à sua fatia)

**G-doc (só documentação)**
- O conteúdo confere com o código, com caminho e linha citados.
- Nenhum arquivo de código alterado.

**G-build**
- `cd engine && cargo test --workspace --release` → 0 falhas.

**G-ident (mudança de código)**
- Hash de `idxj_verify_identity` igual ao do checkpoint de partida.
- Saída greedy do servidor igual em 1K, depth 0 e depth 2, ≥ 64 tokens.

**G-pack (mudança em `gpu`)**
- `idxb_sparse`, `idxc_plan`, `v9_e2e`, `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `idxg_long_mtp`: os mesmos resultados do checkpoint.

**G-perf (mudança de código no caminho de execução)**
- A/B alternado de servidor 1K/8K, base × novo, N=3 cada (protocolo do TIDX-COMMON).
- Diferença dentro do ruído. Regressão além do ruído reprova.

**Ratchet**
- `python3 docs/tasks/_runner/ratchet.py check` sem regressão nova.
- Não edite `ratchet.json`.

## Entrega

- Relatório em `docs/tasks/_worker_reports/<FATIA>.md`: arquivos alterados, comandos com trechos de saída, gates, desvios, pendências.
- Depois, `worker_done` com resumo de 5–10 linhas.
