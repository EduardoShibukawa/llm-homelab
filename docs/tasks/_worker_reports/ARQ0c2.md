# ARQ0c2 — Nonce pareado no benchmark de servidor

**Resultado: implementado e validado.** O cliente `run_decode.py` agora aceita `--nonce-seed`; com a opção, a requisição `i` do contexto `c` usa o nonce determinístico `[<seed><c><i>]`, sem a opção o comportamento aleatório anterior foi preservado. As receitas `ab` e `bench-server` recebem o mesmo seed por padrão, e `NONCE_SEED` pode ser sobrescrito pela raiz.

Base da demonstração: `HEAD` `dcdb64d76a2c9d998b1aea39e0f85d576044c381`, usado nos dois braços (`REF_BASE=HEAD REF_NEW=HEAD`).

## Arquivos alterados

- `bench/decode_bench/run_decode.py` — opção `--nonce-seed`, helper de nonce e metadados `nonce_seed`/`nonce` no JSON.
- `docs/tasks/_runner/arq0c.py` — propagação do seed ao cliente, default pareado do A/B e resumo de TTFT do A/B.
- `justfile` — variável `NONCE_SEED` (default `arq0c`) para `ab` e `bench-server`.
- `Makefile` — variável `NONCE_SEED` (default `arq0c`) para `ab` e `bench-server`.
- `docs/tasks/_worker_specs/TIDX-COMMON.md` — regra pontual de medição de decode: A/B de servidor usa nonce pareado.
- `docs/tasks/_worker_reports/ARQ0c2.md` — este relatório.

O arquivo de `bench/` foi listado explicitamente conforme a tarefa. Não houve alteração em código Rust do engine, commit, reset, checkout, stash, push ou deploy. As alterações concorrentes em `engine/` pertencem a outros workers e não foram tocadas.

## Implementação

### `run_decode.py`

- `--nonce-seed <str>` produz `request_nonce(seed, ctx, index) == f"[{seed}{ctx}{index}]"`.
- Sem `--nonce-seed`, continua sendo usado `f"[{uuid.uuid4().hex[:8]}]"`, isto é, o comportamento anterior não muda.
- O índice inclui o warmup; assim warmup e medição nunca reutilizam o mesmo prompt.
- O JSON de saída passou a gravar `nonce_seed` (`null` sem a opção), e cada requisição grava `nonce`.

### Runner e receitas de raiz

- `arq0c.py ab` tem default `arq0c` e passa o mesmo valor ao cliente em todos os slots, inclusive quando base e new são o mesmo commit (A/A).
- `arq0c.py bench-server` aceita `--nonce-seed` opcional.
- `Makefile` e `justfile` expõem `NONCE_SEED`; o default é `arq0c` e as formas antigas de chamar as receitas continuam válidas.

Comandos de propagação verificados por `make -n`:

```text
python3 docs/tasks/_runner/arq0c.py ab --base "HEAD" --new "HEAD" --ctx 1k 8k --nonce-seed "arq0c"
python3 docs/tasks/_runner/arq0c.py bench-server --port "8099" --ctx 1k --nonce-seed "arq0c"
```

## Gates rápidos

Comando:

```bash
PYTHONPYCACHEPREFIX=/tmp/arq0c2/pycache \
  python3 -m py_compile bench/decode_bench/run_decode.py docs/tasks/_runner/arq0c.py
```

Saída: vazia, exit 0.

Ajuda do cliente:

```text
$ python3 bench/decode_bench/run_decode.py --help
[--nonce-seed NONCE_SEED] [--out OUT]
  --nonce-seed NONCE_SEED
      use deterministic request nonces ([<seed><ctx><index>]); omit for the existing random
```

As ajudas de `arq0c.py ab --help` e `arq0c.py bench-server --help` também mostram `--nonce-seed NONCE_SEED`.

Teste pontual do helper:

```text
PASS deterministic [seed1k0], [seed8k2]; random remains per-request
```

Brutos: `/tmp/arq0c2/gates/`.

## Demonstração GPU: A/A de servidor, 1K e 8K, N=3 por braço

### Protocolo e energia

```bash
make ab REF_BASE=HEAD REF_NEW=HEAD CTX='1k 8k' AB_RUNS=3 \
  AB_WORK=/tmp/arq0c2/ab AB_OUT=/tmp/arq0c2/ab-summary.json
```

- AC confirmado antes de cada slot: `Now drawing from 'AC Power'`; `pmset -g batt` foi anexado ao log.
- Servidores release novos por slot, sob `lockf -k /tmp/llmh-pack.lock`; os JSONsregistram `power="AC Power"`, `valid=true` e `pack_lock_held=true`.
- N=3 por braço; ordem dos seis slots: `base, new, new, base, base, new`.
- Ambos os braços: commit `dcdb64d76a2c9d998b1aea39e0f85d576044c381`.
- Seed pareado: `arq0c`; nonces observados: `[arq0c1k0]` e `[arq0c8k0]`.
- Os seis `text_head` de cada contexto foram idênticos entre todos os slots (SHA-12 `fcf6be092e7d` em 1K e `524c60247e54` em 8K).

### Valores brutos e medianas

| contexto | braço | decode tok/s (3 valores) | mediana | TTFT s (3 valores) | mediana |
|---|---|---|---:|---|---:|
| 1K | base | 56,684 · 58,496 · 67,439 | 58,496 | 12,089 · 2,650 · 2,354 | 2,650 |
| 1K | new | 65,129 · 65,830 · 63,763 | 65,129 | 3,040 · 3,041 · 2,517 | 3,040 |
| 8K | base | 48,364 · 62,023 · 65,092 | 62,023 | 21,468 · 17,749 · 17,393 | 17,749 |
| 8K | new | 59,106 · 66,115 · 61,851 | 61,851 | 20,539 · 19,150 · 17,080 | 19,150 |

### Razões A/A

A razão principal abaixo usa as medianas por braço, igual ao campo `new_over_base` já existente no runner:

| contexto | decode new/base | TTFT new/base |
|---|---:|---:|
| 1K | **1,113** | **1,147** |
| 8K | **0,997** | **1,079** |

Para uma leitura pareada dos três pares de slots (`base/new`, `new/base`, `base/new`), as razões mediano por par foram:

| contexto | decode new/base por par | mediana pareada | TTFT new/base por par | mediana pareada |
|---|---|---:|---|---:|
| 1K | 1,149 · 0,889 · 0,945 | **0,945** | 0,252 · 0,871 · 1,069 | **0,871** |
| 8K | 1,222 · 0,938 · 0,950 | **0,950** | 0,957 · 0,927 · 0,982 | **0,957** |

Comparação com a ARQ5: o A/A com nonce aleatório da ARQ5 ficou em **1,17–1,41** no decode de parede. Com nonce pareado, a razão por medianas de braço ficou em **1,113 (1K)** e **0,997 (8K)**; a razão pareada por par ficou em **0,945 (1K)** e **0,950 (8K)**. Não há direção consistente entre os braços: o nonce remove a variação de texto/aceite do MTP, mas a medição de wall-clock ainda tem ruído de startup e clock.

O primeiro servidor (slot 0 base) foi uma amostra frio de 1K (TTFT 12,089 s), e o clock ativo subiu de 429,7 para 537,1 MHz ao longo da série. Isso explica parte da razão 1,113/1,147 por medianas de braço em 1K; a razão pareada não mostra regressão sistemática. Em 8K, decode e TTFT pareados ficaram dentro de ±5% e ±7%, respectivamente.

Brutos:

- `/tmp/arq0c2/make-ab.log`
- `/tmp/arq0c2/ab-summary.json`
- `/tmp/arq0c2/ab-analysis.txt`
- `/tmp/arq0c2/ab/decode-slot-*.json`
- `/tmp/arq0c2/ab/server-slot-*.log`
- `/tmp/arq0c2/ab/base_src/` e `target_base/` (build e servidor do A/A).

## Gates e escopo

- **G-build/G-pack/identidade do engine:** não se aplicam a esta fatia; nenhum arquivo Rust foi alterado. O binário do A/A foi compilado em release a partir de `HEAD` e executado com sucesso.
- **G-ident no escopo do benchmark:** os braços A/A produziram o mesmo texto nos dois contextos e o mesmo nonce em todos os slots.
- **G-perf:** a demonstração A/A pedida foi executada; não houve mudança no caminho de execução do engine.
- **Ratchet:** não executado; a fatia não altera artefato, binário ou métrica de performance do engine.
- `just` não está instalado neste host; a validação operacional usou o `Makefile`, que chama o mesmo runner.

## Desvios e pendências

- O nonce aleatório do cliente continua disponível quando `--nonce-seed` é omitido, conforme o alvo.
- Nenhuma pendência funcional. A razão A/A por mediana de braço em 1K permaneceu 1,113 por causa da amostra fria e da subida do clock, embora o texto tenha sido idêntico e a razão pareada tenha ficado em 0,945.
