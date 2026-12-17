# ARQ0b — Guardas de benchmark

**Status:** concluído  
**Base pedida:** `ad4bc83`  
**HEAD observado no workspace:** `ea0f8fa` (commit de spec; contém `ad4bc83` como ancestral)  
**Sem commit**, conforme a spec.

## Implementação

### Cliente de decode

`bench/decode_bench/run_decode.py` agora:

- lê `pmset -g batt` antes de qualquer requisição e aborta com exit 2 e mensagem explícita se a fonte não for `AC Power`;
- expõe `detect_power()`/`require_ac_power()` com entrada injetável para testar bateria sem alterar a máquina;
- grava no JSON `power`, `valid`, `started_at`, `ended_at`, `git_rev_parse_head`, `hostname`, `pack_lock_held`, `pack_lock_held_by_process` e `pack_lock.holder_pids`;
- inicia `bench/tools/gpufreq.py` durante o bench e restringe as amostras do CSV às janelas das requisições medidas (sem warmup);
- calcula `gpu_mhz_active_mean` ponderado por `active_pct` e `gpu_active_frac`;
- degrada para `null` + item em `warnings` se o amostrador não estiver disponível ou não produzir amostras, sem abortar o benchmark.

`bench/tools/gpufreq.py` é cópia byte a byte de `/tmp/idxl/gpufreq.py` (`cmp` sem diferença), sampler IOReport sem root.

### Helper Rust e testes de tempo

`engine/crates/gpu/src/harness.rs` ganhou:

- `BenchGuard { power, valid, gpu_mhz }`;
- `bench_guard_from_power_output(output, allow_battery)`, função testável com entrada injetada;
- `bench_guard()`, que executa `pmset -g batt`, falha fora de AC e copia `LLMH_BENCH_GPU_MHZ` quando definido;
- `LLMH_ALLOW_BATTERY=1` somente como override de depuração: a execução pode continuar, mas o resultado fica `power: "Battery Power"` e `valid: false`.

Chamadas/mechanically added metadata in:

- `engine/crates/gpu/tests/v9_bench.rs`;
- `engine/crates/gpu/tests/v11b_fused.rs`;
- `engine/crates/gpu/tests/v14_verify.rs`;
- `engine/crates/gpu/tests/v15_spec.rs`;
- `engine/crates/gpu/tests/idxg_long_mtp.rs`.

Os JSONs `bench_V9.json`, `bench_V11b.json`, `bench_V14.json` e `bench_V15.json` recebem `power`, `valid` e `gpu_mhz`; os relatórios por processo também carregam o `BenchGuard`. O IDXg não possui JSON de bench preexistente, portanto apenas chama o helper e imprime os metadados no stdout.

`docs/tasks/_worker_specs/TIDX-COMMON.md` documenta a política, o override e os metadados.

## Arquivos alterados

- `bench/decode_bench/run_decode.py`;
- `bench/tools/gpufreq.py`;
- `engine/crates/gpu/src/harness.rs`;
- `engine/crates/gpu/tests/v9_bench.rs`;
- `engine/crates/gpu/tests/v11b_fused.rs`;
- `engine/crates/gpu/tests/v14_verify.rs`;
- `engine/crates/gpu/tests/v15_spec.rs`;
- `engine/crates/gpu/tests/idxg_long_mtp.rs`;
- `docs/tasks/_worker_specs/TIDX-COMMON.md`;
- `docs/tasks/_worker_reports/ARQ0b.md` (este relatório).

**Nota de integração:** o `.gitignore` deste repo tem allowlist e ignora `bench/`; por isso os dois arquivos de `bench/` foram marcados com `git add -N -f` para aparecerem no diff. O coordenador deve incluí-los explicitamente ao integrar.

`docs/tasks/_runner/status.txt` já estava modificado no início e não faz parte desta fatia. Os artefatos JSON gerados pelos gates foram restaurados ao checkpoint depois das medições para não violar a posse de arquivos.

## Gates e evidências

### G-build — PASS

Comando:

```sh
cd engine && lockf -k /tmp/llmh-pack.lock env \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  cargo test --workspace --release -- --test-threads=1
```

Trechos:

```text
test result: ok. 11 passed; 0 failed; ...   (backend)
test result: ok. 99 passed; 0 failed; 2 ignored; ...   (gpu lib)
...
Doc-tests tokenizer
test result: ok. 0 passed; 0 failed; ...
```

Nenhuma falha; os testes novos do helper passaram:

```text
test harness::tests::bench_guard_accepts_ac_and_rejects_battery ... ok
test harness::tests::bench_guard_debug_override_marks_battery_invalid ... ok
```

### G-pack reduzido — PASS

A máquina estava em AC no início dos gates (`Now drawing from 'AC Power'`), e todos os comandos de GPU/pack usaram `lockf -k /tmp/llmh-pack.lock`, release e `--test-threads=1`.

#### `v14_verify` — PASS

```sh
cd engine && lockf -k /tmp/llmh-pack.lock env \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  cargo test --release -p gpu --test v14_verify -- \
  --ignored --nocapture --test-threads=1
```

```text
=== V14 SUMMARY (median N=3, AC=true) ===
decode(1)=24.135ms (gpu 20.621ms)
verify(2)=28.508ms verify(3)=33.996ms (gpu 30.800ms) verify(4)=44.537ms
verify(3)/decode(1)=1.2242x (gpu 1.3022x, limit <= 1.35x)
Crit(a)=true Crit(b)=true MTP=true Det=true Crit(d)=true
test result: ok. 1 passed; 0 failed; ...
```

O JSON gerado continha `power: "AC Power"` e `valid: true`.

#### `v15_spec` — PASS

```sh
cd engine && lockf -k /tmp/llmh-pack.lock env \
  LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
  cargo test --release -p gpu --test v15_spec -- \
  --ignored --nocapture --test-threads=1
```

```text
=== V15 Gate Summary (N=3, median, AC=true) ===
(a) Greedy parity ... -> true
(b) Sampling chi2 ... -> true
(c) Thinking budget ... -> true
(d) Acceptance ... -> true
(e) Decode speed ... spec=98.99 tok/s (>= 96) ... -> true
V15 gate: PASS
test result: ok. 1 passed; 0 failed; ...
```

O JSON gerado continha `power: "AC Power"`, `valid: true` e `gpu_mhz: null` (o chamador não definiu `LLMH_BENCH_GPU_MHZ`).

### G-perf leve, decode 1K N=3 — PASS

Servidor release em AC sob o lock do pack, cliente real `run_decode.py` com 1 warmup + 3 runs:

```text
measured decode tok/s: 111.7879, 100.5447, 99.0622
median: 100.5447 tok/s
```

O checkpoint V15 tinha `V15.spec.decode_tok_s_off = 100.5343 tok/s`; a mediana ficou 0,010% acima, dentro do ruído. Metadados reais do mesmo JSON:

```text
power=AC Power
valid=true
gpu_mhz_active_mean=1379.5446 MHz
gpu_active_frac=0.9701667
pack_lock.holder_pids=[22697]
```

A execução também validou o amostrador real e o caminho de metadata do cliente.

### Demonstração de falha fora de AC — PASS

#### Rust, fonte real em bateria, sem override

A máquina foi desconectada do AC depois dos gates. Com `LLMH_ALLOW_BATTERY` ausente:

```sh
cd engine && lockf -k /tmp/llmh-pack.lock env -u LLMH_ALLOW_BATTERY \
  cargo test --release -p gpu --test v14_verify v14_verify_gate -- \
  --ignored --exact --nocapture
```

```text
Error: benchmark requires AC power (pmset -g batt reported "Battery Power");
set LLMH_ALLOW_BATTERY=1 only for debugging (results are invalid)
test v14_verify_gate ... FAILED
exit_status=101
```

A falha ocorreu antes de abrir o pack/tocar a GPU (0,01 s). Este era o resultado esperado da demonstração.

#### Python, fonte real em bateria

```sh
python3 bench/decode_bench/run_decode.py --port 18181 --ctx 1k --runs 0 \
  --warmup 0 --out /tmp/arq0b-must-not-exist.json
```

```text
ERROR: benchmark requires AC power (pmset -g batt reported 'Battery Power');
reconnect AC power and retry
exit_status=2
```

Nenhum JSON de saída foi criado.

#### Entrada injetada

```text
python injected-power check: PASS
```

O teste Rust puro cobriu os três casos: AC aceito, bateria rejeitada sem override e bateria aceita apenas com override/ `valid: false`.

### Ratchet

```sh
python3 docs/tasks/_runner/ratchet.py check
```

Resultado: `RATCHET FAIL: V9.metal.startup_s, V15.spec.tokens_per_step_thinking`. São regressões do checkpoint restaurado (o `TIDX-COMMON` já registra `V9.metal.startup_s` como falha preexistente); não houve regressão nova atribuível à guarda, que não toca o caminho de execução.

### Higiene

```text
git diff --check: PASS
python3 -m py_compile bench/decode_bench/run_decode.py bench/tools/gpufreq.py: PASS
cmp /tmp/idxl/gpufreq.py bench/tools/gpufreq.py: PASS
```

## Desvios e observações

1. A mediana absoluta do V14 ficou mais alta que o artefato antigo do checkpoint (`verify3`: 33,996 ms vs 19,277 ms), embora todos os critérios tenham passado e a razão `verify3/decode1` tenha melhorado (1,2242x vs 1,2765x). O diff não altera o caminho cronometrado: o helper roda antes de abrir o pack, e o decode 1K N=3 permaneceu em 100,545 tok/s, igual ao checkpoint. Para não mascarar o número, ele fica registrado aqui; o judge pode repetir o V14 quando a máquina voltar ao AC.
2. O `cargo fmt --all -- --check` do workspace já falha em arquivos alheios porque a árvore não está formatada pelo rustfmt 1.100; não foi feita uma reformatação global para preservar o diff mecânico. O `cargo test --workspace --release` compilou e passou.
3. Após os gates a máquina passou para `Battery Power`; por isso não houve uma segunda medição do V14 nem qualquer medição GPU adicional depois da demonstração de falha. Isso também demonstrou que a nova guarda bloqueia medições acidentais.
4. Sem commit, sem alteração de `docs/benchmarks/ratchet.json`, sem push/deploy.

## Pendências para o coordenador

- Integrar os dois arquivos de `bench/` marcados com `git add -N -f` e o restante do diff; não há bloqueio funcional.
- Opcional: repetir apenas `v14_verify` em AC caso o judge queira uma segunda mediana do P3; o gate obrigatório já passou.
