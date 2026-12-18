# ARQ0c2 — Nonce pareado no benchmark de servidor

Leia `docs/tasks/_worker_specs/ARQ-COMMON.md`, `docs/tasks/_worker_specs/TIDX-COMMON.md` e o achado 1 de `docs/tasks/_worker_reports/ARQ5.md` (nonce aleatório `uuid4` em `bench/decode_bench/run_decode.py:314` põe ~±15% de ruído no decode com MTP; A/A de servidor 1,17–1,41). Base: HEAD atual. Sem commit, reset, checkout ou stash.

## Alvo
1. `bench/decode_bench/run_decode.py`: opção `--nonce-seed <str>`; com ela, o nonce da requisição i do contexto c é determinístico (ex.: `f"[{seed}{c}{i}]"`, igual ao esquema `/tmp/arq5/ab_profiles2.py`) e o mesmo em qualquer processo. Sem a opção, o comportamento atual não muda. Grave `nonce_seed` no JSON de saída.
2. `docs/tasks/_runner/arq0c.py`: a receita `ab` (e `bench-server`, opcional `--nonce-seed`) passa a usar por padrão o mesmo `--nonce-seed` nos dois braços e no A/A, para que braços diferentes gerem o mesmo texto greedy. Exponha `NONCE_SEED` no `justfile`/`Makefile` sem quebrar as receitas existentes.
3. Documente em `TIDX-COMMON.md` (regra de medição de decode, edição pontual): A/B de servidor usa nonce pareado.

## Gate
- `python3 -m py_compile` nos dois scripts; a ajuda (`--help`) mostra a opção.
- Demonstração na GPU (sob `lockf`, em AC): `make ab REF_BASE=HEAD REF_NEW=HEAD` só 1K e 8K, N=3 por braço; relate o A/A de decode e TTFT e compare com o A/A 1,17 da ARQ5. Se a máquina estiver em bateria, espere AC.
- `bench/` é ignorado pelo git: liste os arquivos alterados no relatório. Relatório `docs/tasks/_worker_reports/ARQ0c2.md`, brutos em `/tmp/arq0c2/`.

## Posse
`bench/decode_bench/run_decode.py`, `docs/tasks/_runner/arq0c.py`, `justfile`, `Makefile`, `TIDX-COMMON.md` (pontual).
