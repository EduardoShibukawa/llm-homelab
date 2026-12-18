# ARQ0c — Comandos nomeados (`justfile`)

**Status:** implementação concluída; duas medições de gate ficaram pendentes por condição ambiental (V15 (e) e A/A do `ab_v14d`), detalhadas abaixo.  
**Modelo worker:** `nvidia/minimaxai/minimax-m3.1-flash` (effort `high`)  
**Base pedida:** `b103266`  
**HEAD observado:** `788c8d4` no fim (o coordenador integrou o juiz da IDXr2 durante a execução; `b103266` é ancestral). Não fiz commit, reset, checkout, stash ou clean.

## Entrega

### Arquivos novos

- `justfile` — recipes `test`, `gate`, `gates-pack`, `bench-server`, `ab`, `ab-v14d`, `ratchet` e `judge-copy`;
- `Makefile` — fallback exigido porque `just` não está instalado no `PATH` deste host; todas as targets chamam o mesmo runner e têm os mesmos resultados;
- `docs/tasks/_runner/arq0c.py` — implementação única por trás do `justfile` e do `Makefile`.

### Arquivos alterados

- `docs/tasks/_worker_specs/TIDX-COMMON.md` — seção “Comandos nomeados (ARQ0c)”;
- `docs/tasks/_worker_specs/ARQ-COMMON.md` — receitas e fallback `make`;
- `docs/tasks/_judge_specs/COMMON.md` — receitas que o juiz deve preferir e como registrar a saída;
- `docs/tasks/_worker_reports/ARQ0c.md` — este relatório.

**Integração:** `justfile` e `Makefile` são cobertos pela allowlist `/*` do `.gitignore`; foram marcados com `git add -N -f` para aparecer no diff. O coordenador deve integrá-los com `git add -f justfile Makefile`. Não criei arquivos novos em `bench/`; `bench/decode_bench/run_decode.py`, `bench/tools/gpufreq.py` e `bench/tools/ab_v14d.py` já eram versionados.

## Implementação

### Garantias comuns

O runner faz, para toda receita de GPU:

1. `pmset -g batt` e aborto **antes** de abrir o pack se não houver `AC Power` (sem respeitar `LLMH_ALLOW_BATTERY`);
2. `lockf -k /tmp/llmh-pack.lock`;
3. `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`;
4. build/test em `--release`;
5. `--test-threads=1` nos testes Rust.

`just gate <teste>` detecta no fonte se o target usa `#[ignore]`; assim não há falso verde de `cargo test --ignored` com zero testes. `gates-pack` contém os oito gates do ARQ-COMMON e, na versão final, registra falhas e continua até o último gate antes de retornar erro.

### `bench-server` e servidor órfão

- builda `engine/target/release/serve`;
- inicia `lockf ... env LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768 ... LLMH_BIND=127.0.0.1:<porta> serve` em um grupo de processos próprio;
- espera `/health`;
- chama `bench/decode_bench/run_decode.py`, que amostra `bench/tools/gpufreq.py` e grava `gpu_mhz_active_mean`/`gpu_active_frac`;
- no `finally`, envia `SIGTERM` ao **grupo inteiro** (`lockf` + servidor), escala para `SIGKILL` se necessário, aguarda o reaping e confirma que a porta ficou fechada.

Essa é a correção direta do servidor órfão observado no juiz IDXij: o cleanup não fica apenas no PID do `serve`, mas cobre o grupo inteiro.

### `ab` e `ab-v14d`

- `ab` extrai base/novo por `git archive`, cria symlink de `bench/`, compila servidores release em `CARGO_TARGET_DIR` próprios e mede servidores frescos na ordem ABBA (`base,new,new,base` para N=2), com uma requisição medida por amostra;
- `ab-v14d` chama diretamente `bench/tools/ab_v14d.py --base <ref> --cycles 4`; o helper preserva seu lock de série inteira, release, serial e amostragem de clock.

### `judge-copy`

`git archive <tag>` é extraído em `/tmp/arq0c/judge-copy/<tag>`. A cópia recebe symlinks para `bench/`, `docs/benchmarks/ratchet.json`, `docs/tasks/_runner/ratchet.py`, o runner ARQ0c, o `justfile` e o `Makefile` atuais. Um manifest `.arq0c-judge-copy.json` registra tag, commit e destinos.

## `just` ausente e fallback

No início, `command -v just` não encontrou o executável no `PATH`. Por isso, os gates foram executados pelo `Makefile`, que é o fallback autorizado e chama exatamente o mesmo runner. Para validar a sintaxe do arquivo sem alterar o host, compilei `just 1.59.0` temporariamente em `/tmp/arq0c-just`:

```text
$ /tmp/arq0c-just/bin/just --list
Available recipes:
    ab ref-base ref-new *ctx
    ab-v14d ref-base
    bench-server port *ctx
    default
    gate test
    gates-pack
    judge-copy tag
    ratchet
    test

$ /tmp/arq0c-just/bin/just --fmt --check
PASS
```

Os `--dry-run` de todas as recipes produziram os comandos esperados, por exemplo:

```text
python3 docs/tasks/_runner/arq0c.py bench-server --port "8199" --ctx 1k 8k
python3 docs/tasks/_runner/arq0c.py ab --base "b103266" --new "HEAD" --ctx 1k
```

## Evidência dos gates

### `test` — PASS

Executado uma vez pelo fallback:

```sh
make test
```

Equivalente interno:

```sh
cd engine && lockf -k /tmp/llmh-pack.lock env \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  cargo test --workspace --release -- --test-threads=1
```

Saída resumida:

```text
96 blocos de test result
288 passed; 0 failed; 113 ignored
MAKE_TEST_EXIT=0
```

### `gate` — PASS

Executado uma vez com o target V14:

```sh
make gate TEST=v14_verify
```

Comando interno:

```sh
cd engine && lockf -k /tmp/llmh-pack.lock env \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  cargo test --release -p gpu --test v14_verify -- \
  --ignored --nocapture --test-threads=1
```

Trechos:

```text
Crit(a)=true Crit(b)=true MTP=true Det=true
paired verify(3)/decode(1)=1.3325x (N=8)
test result: ok. 2 passed; 0 failed; ... finished in 367.19s
MAKE_GATE_EXIT=0
```

### `gates-pack` — 7/8 verdes; V15 (e) reprovou por throughput

Executado uma vez:

```sh
make gates-pack
```

Cada gate repetiu a guarda de AC e o comando sob `lockf`, release e serial. Resultados:

| Gate | Resultado | Evidência |
|---|---|---|
| `idxb_sparse` | PASS | esparsa×densa `rel_l2=3.633e-3`; pooling GPU×CPU `3.987e-6` |
| `idxc_plan` | PASS | unfused `rel_l2=0`, `bit_diffs=0`; fused `2.865e-7`; 946 dispatches |
| `v9_e2e` | PASS | P1 KL `0`; P3 KL `0.1484887`, top1 `0.906040`; determinismo bit-idêntico |
| `v11b_fused` | PASS | `B_eff=192.56 GB/s`; `parity_ok=true`, `bit_identical=true`, `topk_exact=true` |
| `v13b_mtp` | PASS | draft mediano `2.271 ms`; logits `rel_l2=0`, `max_ulp=0`; top1 `156/156` |
| `v14_verify` | PASS | `Crit(a)=true`, `Crit(b)=true`, MTP/determinismo true; paired `1.3534x` (teto 1,35 é informativo; bloqueio é `ab_v14d`) |
| `v15_spec` | **FAIL** | critérios (a)–(d) verdes, mas (e) `87.52 tok/s < 96` |
| `idxg_long_mtp` | PASS (execução longa equivalente) | 4/4; E1(b) `first_diff=16`, margem AR `0.25` = 2 ULP bf16 |

Trecho da falha V15:

```text
=== V15 Gate Summary (N=3, median, AC=true) ===
  (a) Greedy parity ... -> true
  (b) Sampling chi2 ... -> true
  (c) Thinking budget ... -> true
  (d) Acceptance ... -> true
  (e) Decode speed: spec=87.52 tok/s (>= 96) ... -> false
V15 gate: FAIL
MAKE_GATES_PACK_EXIT=2
```

A execução única da receita parou no V15 (a versão final agora continua para registrar também os gates posteriores). Para não deixar o oitavo gate sem evidência, rodei uma vez o comando longo equivalente, que passou:

```sh
cd engine && lockf -k /tmp/llmh-pack.lock env \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  cargo test --release -p gpu --test idxg_long_mtp -- \
  --ignored --nocapture --test-threads=1
```

```text
IDXg verdict exact=false e1b_pass=true
test result: ok. 4 passed; 0 failed; ... finished in 50.35s
```

Repeti o comando longo do V15 depois, sem alterar limiar, para distinguir regressão de condição térmica/ambiental; o criterion (e) continuou vermelho e piorou (`82.72 tok/s < 96`), com (a)–(d) verdes. O `bench-server` na mesma janela chegou a `109.96 tok/s`, e o clock observado no helper `ab_v14d` caiu para 839 MHz. Logo, há evidência de throughput dependente do clock/estado térmico nesta janela, mas **não há evidência de regressão de código introduzida pela ARQ0c** (esta fatia não tocou `engine/`). O checkpoint `b103266` contém `V15.spec.decode_tok_s_off=112.4429`; o ratchet, executado sobre os artefatos restaurados, continua `RATCHET OK`.

### `bench-server` — PASS e sem órfão

Demonstração reduzida pedida (1K, N=1):

```sh
BENCH_RUNS=1 BENCH_WARMUP=0 \
  make bench-server PORT=18190 CTX='1k'
```

Saída:

```text
server healthy on 127.0.0.1:18190
GPU clock sampler: .../bench/tools/gpufreq.py
# 1k: median decode 109.96487583747644 tok/s
ARQ0c bench-server 1k: median decode 109.96487583747644 tok/s; all_ok=True;
  clock=1258.3677841373672 MHz (active=0.8735714285714286)
MAKE_BENCH_SERVER_EXIT=0
```

Metadados do JSON:

```text
power=AC Power
valid=true
gpu_mhz_active_mean=1258.3677841373672
gpu_active_frac=0.8735714285714286
pack_lock_held=true
pack_lock.holder_pids=[72530]
```

Após a receita: `lsof` não encontrou processo/porta 18190, nem detentor de `/tmp/llmh-pack.lock`, nem `serve` órfão.

### `ab` — PASS (demonstração A/A)

Executado uma vez com base=novo=HEAD, 1K e N=2:

```sh
AB_RUNS=2 make ab REF_BASE=HEAD REF_NEW=HEAD CTX='1k'
```

Ordem e valores:

```text
slot 0 base: 98.01266989676188 tok/s
slot 1 new: 104.40732883874344 tok/s
slot 2 new: 105.78547922911824 tok/s
slot 3 base: 107.62082097511944 tok/s
base median=102.81674543594066
new median=105.09640403393084
new/base=1.0221720556153036
MAKE_AB_EXIT=0
```

É uma demonstração A/A, sem limiar de regressão; a purpose foi provar archive/build/release, ordem alternada, clock e cleanup. As quatro portas/servidores foram encerrados e não restaram órfãos.

### `ab-v14d` — recipe executada; helper foi INVALID no retry

Execução única da recipe:

```sh
make ab-v14d REF_BASE=b103266
```

O helper iniciou a série e falhou no quinto processo porque uma leitura isolada do `pmset` do subprocesso reportou `Battery Power`, embora o host estivesse ligado à tomada:

```text
[ab_v14d] cycle 0 slot 0 new paired=1.2618
[ab_v14d] cycle 0 slot 1 base paired=1.2601
[ab_v14d] cycle 0 slot 2 aa paired=1.2807
[ab_v14d] cycle 0 slot 3 aa paired=1.2993
probe failed (.../v14_base)
Error: benchmark requires AC power (pmset -g batt reported "Battery Power")
MAKE_AB_V14D_EXIT=2
```

Como diagnóstico (sem repetir a receita), chamei o mesmo helper diretamente. A série completa terminou, mas o controle A/A ficou fora da tolerância de 1%:

```text
[ab_v14d] new/base=1.0033 (medians 1.0129) A/A=0.9803 N=8/arm window=839 MHz 631s
[ab_v14d] INVALID (new/base <= 1.01 with |A/A - 1| <= 0.01)
AB_V14D_RETRY_EXIT=2
```

A razão blocking novo/base ficou verde (`1.0033 <= 1.01`); o veredito INVALID veio exclusivamente do A/A (`|0.9803-1|=1.97%`) em uma janela com clock médio de 839 MHz. Não alterei o helper nem o limiar. Um juiz deve repetir `just ab-v14d b103266` em janela fria/estável.

### `ratchet` — PASS

Executado uma vez sobre os artefatos versionados restaurados:

```sh
make ratchet
```

```text
RATCHET OK
MAKE_RATCHET_EXIT=0
```

As quatro linhas marcadas `REGRESSION` no stdout são métricas informativas já conhecidas; o runner oficial retornou zero e `RATCHET OK`.

### `judge-copy` — PASS

Executado uma vez:

```sh
make judge-copy TAG=judge-IDXr2
```

```text
commit=b103266d5346d4a94386acd2a0d9052fc6906d71
destination=/tmp/arq0c/judge-copy/judge-IDXr2
bench -> /Users/shibuka/Projetos/llm-homelab/bench
ratchet -> /Users/shibuka/Projetos/llm-homelab/docs/benchmarks/ratchet.json
tooling -> .../docs/tasks/_runner/arq0c.py
MAKE_JUDGE_COPY_EXIT=0
```

Verifiquei os symlinks, o manifest JSON e a presença de `engine/Cargo.toml` na cópia.

## Higiene e restauração

- `python3 -m py_compile docs/tasks/_runner/arq0c.py` — PASS;
- `just --fmt --check` com o binário temporário 1.59.0 — PASS;
- `git diff --check` — PASS;
- os 12 artefatos alterados pelo `gates-pack` e os 3 pelo retry do V15 foram restaurados byte a byte do snapshot pré-gate; `git status` final não mostra `docs/tasks/TASK-003-artifacts/`;
- `docs/tasks/_runner/status.txt` foi modificado pelo coordenador durante a tarefa e não foi tocado por mim;
- nenhum arquivo de `engine/` foi alterado; nenhum `cargo clean`, commit, reset, checkout, stash, push ou deploy.

## Pendências para o coordenador

1. Integrar `justfile` e `Makefile` com `git add -f` (o allowlist do `.gitignore` os oculta).
2. Repetir `just gate v15_spec` e `just ab-v14d b103266` em janela estável/clock alto para fechar as duas pendências ambientais; não relaxar limiares.
3. O parser do `justfile` foi validado com 1.59.0 em `/tmp`; no host de execução, use o `Makefile` enquanto `just` não estiver instalado.

## Conclusão

As receitas nomeadas e o fallback `Makefile` foram implementados, documentação e judge foram atualizados, e todas as capacidades pedidas foram exercitadas uma vez: workspace, gate, G-pack, servidor com cleanup, A/B alternado, helper V14(d), ratchet e cópia de juiz. Não houve alteração do motor nem dos limiares. Restam somente duas revalidações numéricas dependentes do estado térmico/clock da máquina: V15 (e) e o A/A de `ab_v14d`; todas as demais evidências estão verdes.

## Revalidação do coordenador (2026-12-18)
- `make gate TEST=v15_spec` a 1301 MHz (média ativa, `bench/tools/gpufreq.py`): PASS; critério (e) spec_off 102,64 tok/s (≥ 96). Artefatos regravados descartados (referência a 1366 MHz mantida).
- `make ab-v14d REF_BASE=b103266` (código de motor idêntico ao HEAD): PASS, novo/base 1,0092, A/A 0,9957, N=8 por braço, janela 865 MHz. Com código idêntico a razão ficou a 0,08 ponto do teto de 1,01: o teto é apertado em janela estrangulada.
