# IDXv — fatia de verificação (relatório do worker)

Worker: Claude Opus 5.5 (Orca, task_aa0492168bc3, dispatch ctx_3d738dab755c, `claude-opus-5-5`). Base `08b9ffe` (HEAD `a124550`). Sem commit, sem push, sem edição de `docs/benchmarks/ratchet.json`, `docs/reference/`, `AGENTS.md` ou kernels. Doc de benchmark: `docs/benchmarks/2026-12-17-idxv-verificacao.md` (números completos). Brutos: `/tmp/idxv/`. Porta 8122.

A máquina estava em bateria no início (18h32, horário local). Fiz só edições e builds até o AC voltar às 19h56 (checagem a cada 5 min). Não usei `LLMH_ALLOW_BATTERY`.

## 1. Resumo

| # | Item | Resultado |
|---|---|---|
| 1 | V9 `startup_s` | Mediana N=7 = **0,086 s** (0,049 0,088 0,089 0,085 0,091 0,084 0,086; 1369 MHz) > 0,081 s. **`bench_V9.json` não regravado.** O tempo é dominado por `MetalContext::new()` (criação do device Metal, 38–56 ms, código do sistema), que depende do estado da GPU. O 1º processo sai sempre em ~0,049 s; os seguintes, depois de um processo pesado, em ~0,085 s. Não há regressão no código de `open`. |
| 2 | `V15.spec.tokens_per_step_thinking` | Bisseção: best 2,1983 em `e919e59`. Muda para 2,1610 em **`a2d07ad` (V17, chunk do prefill 512 → 1024)**, o único commit de engine no intervalo. HEAD com `LLMH_PREFILL_CHUNK=512` reproduz 2,1983 **com o mesmo hash de tokens** do best. É mudança numérica aceita (V17 aprovada pelo juiz), não regressão. **Proposta: re-baseline para 2,1610** (não editei o ratchet). |
| 3 | 1K "4 ULP" | HEAD: 1ª divergência na pos. 27, margem AR 0,125 = **1 ULP bf16** (≤ 2 ULP). E1(b) estrita passa; não precisa de guarda. |
| 4 | `idxb_sparse` | Medido rel_l2 = **3,633e-3**; limiar apertado para `l2 <= 4e-3`; passa. |
| 5 | `k_index` timing | Os 2 asserts de custo foram para `bench_indexer_and_sparse_at_8192_blocks_timing` (`#[ignore = "GPU timing; lockf, AC"]`, `bench_guard`); os de paridade ficaram. Na 1ª passada do teste não ignorado, `score_bf16/score_f32` foi 0,94×, abaixo do limite de 1,05× do assert antigo. |
| 6 | V14 (d) pareado | Implementado: 8 pares ABBA no mesmo processo; mediana por processo e mediana entre processos; teto 1,35; `V14.verify3_over_decode1_paired` no JSON. Resultados: **1,2935 e 1,3020 PASS**; numa janela de 1014 MHz, **1,3755 FAIL**. No A/B PIPE=0/1, 1,361 FAIL / 1,315 / 1,321 / 1,308. O teto fica dentro do ruído em janelas de ~1000–1150 MHz (§4). |
| 7 | Memória por chunk (V16a, `footprint`) | Pico após 32K: **1024: 17,41 GB · 2048: 7,13 GB · 4096: 9,74–9,80 GB**. Após 8K: 5,83 / 4,87 / 6,64–6,70 GB. Base para a IDXr: o chunk 1024 tem ~10 GB a mais em 32K. |
| 8 | PIPE | 8K: B/A **0,978** com A/A 1,002 (parede). 32K: B/A 0,955 / 0,939 na parede, mas o A/A de parede falhou (0,976 / 0,954, clock de 960 a 1363 MHz); por ciclos, B/A **0,958** com A/A 1,003 / 1,004. Coordenador decidiu pelos ciclos em 32K (msg_5565f76785cc): **default ligado**, `LLMH_IDXP_PREFILL_PIPE=0` desliga. Pico de memória também cai: 8K 4,59 contra 5,77 GB; 32K 16,38 contra 17,41 GB. |

## 2. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/k_index.rs` (só testes) | O corpo do micro-bench virou `run_bench_indexer_and_sparse_8192(check_cost)`. `bench_indexer_and_sparse_at_8192_blocks` (paridade, sempre roda) e `..._timing` (`#[ignore]`, `bench_guard`, asserts de custo com os mesmos limiares). |
| `engine/crates/gpu/tests/idxb_sparse.rs` | `l2 < 1e-2` → `l2 <= 4e-3` (com comentário da decisão). |
| `engine/crates/gpu/tests/v14_verify.rs` | `PAIRED_N=8`, `PAIRED_BLOCK=4`, `PairedRatio`, `run_paired_ratio` (no filho, logo depois do `run_perf_sample` do P3). O critério (d) passa a ser a razão pareada com teto 1,35; a não pareada vira informativa. JSON: `V14.verify3_over_decode1_paired`, `criterion_d_metric`, `criterion_d_paired_n/_block` e `paired_p3` por processo. Teste de constantes: `PAIRED_N >= 5`. |
| `engine/crates/gpu/tests/v15_spec.rs` (instrumentação) | `idxv_tps_thinking_probe` (`#[ignore]`): reproduz só o caminho da métrica e imprime o hash dos tokens. |
| `engine/crates/gpu/tests/v9_bench.rs` | `LLMH_V9_REPETITIONS` (padrão 3, nunca abaixo de 3) para N ≥ 7. O protocolo padrão não muda. |
| `engine/crates/gpu/src/metal_engine.rs` | Só `idxp_prefill_pipe_default()` e o comentário: ligado salvo `LLMH_IDXP_PREFILL_PIPE=0`. |
| `engine/crates/gpu/tests/idxv_startup.rs` (novo) | `idxv_startup_breakdown`: tempo de `MetalContext::new`, `GpuPack::open`, `Pack::open` e `MetalEngine::open` em processo novo. |
| `docs/tasks/TASK-003-artifacts/bench_IDXv.json`, `ratchet_pending/IDXv.json` (novos) | Métricas informativas e duas propostas ao owner (re-baseline do tps_thinking; V9 startup sem re-baseline). |
| `docs/benchmarks/2026-12-17-idxv-verificacao.md` (novo) | Doc. |

`bench_V9/V14/V15.json` e `compare_V14.json` **não foram regravados**:
- V9: mediana acima de 0,081 s;
- V14 e V15: janelas abaixo de 1,2 GHz.

Todas as cópias geradas estão em `/tmp/idxv/gate_artifacts/` (`items2/`, `gates_pipe0/`, `tree_gates_pipe0/`, `gates_pipe1_and_v14ab/`). Os arquivos do repositório voltaram ao HEAD (`git show HEAD:<arquivo>`).

## 3. Evidência por item

### 3.1 V9 startup

`lockf … env LLMH_V9_REPETITIONS=7 cargo test --release -p gpu --test v9_bench -- --ignored --nocapture --test-threads=1`, log em `/tmp/idxv/items2/v9_startup_n7.log`:

```text
run 0: ... startup=0.049s   run 1: 0.088s   run 2: 0.089s   run 3: 0.085s
run 4: 0.091s   run 5: 0.084s   run 6: 0.086s
median: decode=67.147 tok/s (min 20), startup=0.086s, peak RSS=0.282GB
```

Perfil (`/tmp/idxv/startup.log`):
- `gap0` 0,065 / 0,056 / 0,043–0,045 s;
- `gap5` 0,050–0,088 s;
- estágios: `ctx=0.038–0.056 gpu_pack=0.004–0.008 cpu_pack=0.0025`.

A RSS fica em 0,282 GB (igual ao re-baseline).

### 3.2 Bisseção

Builds por `git archive` em `/tmp/idxv/bisect/src_<c>` com a sonda anexada; os prompts de `bench/` foram copiados (estão fora do git). Logs em `/tmp/idxv/items/probe_*.log` e `/tmp/idxv/items2/probe_*.log`.

```text
e919e59        IDXV_TPS_THINKING tokens_per_step=2.1982758621 steps=116 ... hash=270b045517642d72
a2d07ad        IDXV_TPS_THINKING tokens_per_step=2.1610169492 steps=118 ... hash=9ab7d051a839be4c
HEAD           IDXV_TPS_THINKING tokens_per_step=2.1610169492 steps=118 ... hash=9ab7d051a839be4c
HEAD chunk512  IDXV_TPS_THINKING tokens_per_step=2.1982758621 steps=116 ... hash=270b045517642d72
```

`git log e919e59..a2d07ad -- engine/` = só `a2d07ad`. A métrica não foi regravada entre `e919e59` e `641e117` (IDXj), por isso a mudança só apareceu no ratchet a partir da IDXj. Nenhum código de produção foi alterado por causa disso.

### 3.3 1K

`/tmp/idxv/items2/idxg_1k.log`:

```text
IDXg divergence pos=27 ar_tok=11 spec_tok=318 ar_margin=1.250000e-1 two_ulp_bf16=2.500000e-1 e1b_near_tie=true
IDXg verdict exact=false e1b_pass=true
```

### 3.4 idxb_sparse / k_index

```text
96 passos, cap 256: esparsa×densa rel_l2=3.633e-3; cursor do indexer 96
test k_index::tests::bench_indexer_and_sparse_at_8192_blocks ... score_f32=27.4 us score_bf16=29.3 us (0.94x, bit_diffs=0) ... ok
test k_index::tests::bench_indexer_and_sparse_at_8192_blocks_timing ... bench_guard: power=AC Power valid=true ... (1.16x) ... ok
```

**Pendência (fora do texto da spec):** o teste não ignorado ainda tem um assert de tempo, `pg_us < p1_us` (prefill `sparse_gqa` contra `sparse`, hoje 1,22×). A decisão 6 fala em "o assert de tempo"; se o coordenador quiser, é uma linha para mover para o teste ignorado.

### 3.5 V14 (d)

Detalhes no doc, §6 e §8.3. As razões por par estão nos logs `/tmp/idxv/{items2,gates,gates_pipe1,v14ab}/*v14*.log`.

- A razão pareada fica abaixo da não pareada (1,29–1,30 contra 1,43–1,44 nas mesmas execuções).
- Ela sobe com clock baixo (1,31–1,38 a ~1010–1130 MHz). Com o teto de 1,35 mantido, o critério reprovou 2 de 6 execuções, em janelas de 1014 e 1131 MHz: uma com PIPE ligado e outra com PIPE desligado.
- **Decisão do owner:** manter 1,35 (com rodadas em janela ≥ 1,2 GHz) ou ajustar o protocolo, por exemplo blocos maiores ou mais pares. Não mudei o limiar.

### 3.6 Memória e PIPE

Tabelas no doc, §7 e §8. CSV por requisição: `/tmp/idxv/pipe_ttft_clock_per_request.csv` (janela, rótulo, braço, ctx, TTFT, MHz ativo, Gciclos). Agregador: `/tmp/idxv/agg.py`.

## 4. Gates

Duas baterias completas (`/tmp/idxv/gates.sh`, AC, `lockf`, `--release`, `--test-threads=1`, `LLMH_BENCH_GPU_MHZ` = média dos 180 s anteriores):
- **default desligado** (`/tmp/idxv/gates/`, 1063 MHz): **27/27 PASS**;
- **default ligado** (`/tmp/idxv/gates_pipe1/`, 1038 MHz): **26/27 PASS**; `v14_verify` reprovou só o (d) pareado (1,3755).

Itens das baterias:
- identidade: `idxk_identity` com PIPE=1, PIPE=0, default, `IDXO_CHAIN=0` e `IDXP_DRAFT_CHAIN=0`; `idxk_legacy`; `idxj` padrão e legado;
- IDXp e IDXo: `idxp_ident`, `idxp_discard`, `idxp_pipe_ab` (bit a bit), `idxo_event_probe`, `idxo_abort`;
- `cargo test --workspace`, `idxb_sparse`;
- prefill: `idxc_plan`, `v12_prefill`, `idxm_prefill` (1K E1(b) estrita; guardas de 8K/32K PASS), `idxn_prefill_ab`;
- pack: `v9_e2e`, `v9_bench`, `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec` ((a) P3 26/256 e decode_1k 41/256 E1(b); (e) 98,9 e 99,8 tok/s), `kindex_timing`, `idxg_long_mtp`.

O A/B do v14 com PIPE=0/1 na mesma janela (§3.5) mostra que a falha não vem do PIPE.

Hashes (iguais nas duas baterias):

| Teste | Esperado | Obtido |
|---|---|---|
| `idxk_spec_identity` padrão, PIPE=0, PIPE=1, `IDXO_CHAIN=0`, `IDXP_DRAFT_CHAIN=0` | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| `idxk_spec_identity` legado | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` |
| `idxj_verify_identity` legado | `f04a2a63e7bba900` | `f04a2a63e7bba900` |

**Ratchet** (`python3 docs/tasks/_runner/ratchet.py check`), com os artefatos do HEAD restaurados:

```text
RATCHET FAIL: V9.metal.startup_s, V15.spec.tokens_per_step_thinking
```

- `startup_s`: medido 0,086 s, causa no §3.1; aguarda o owner.
- `tokens_per_step_thinking`: causa V17, re-baseline proposto para 2,1610.

Com os artefatos da bateria (janela de 1063 MHz) também aparecem métricas dependentes de clock: `V9.metal.decode_tok_s`, `V11b.*` e `V14.verify3_over_decode1/verify3_ms`. Pela decisão 4 elas são informativas e o bloqueio é o A/B pareado.

**Ainda no ratchet:** `V14.verify3_over_decode1` é a razão não pareada antiga; o owner pode trocá-la por `V14.verify3_over_decode1_paired`.

## 5. Desvios

- **A/A de parede em 32K:** não fechou em 1% (clock instável); a decisão por ciclos foi do coordenador.
- **Memória:** o pico é o do processo inteiro até cada requisição, com a sequência 1K → 8K → 32K no mesmo servidor e 2 lançamentos por chunk. O protocolo da V16a usa `footprint` por servidor, sem lançamento separado por contexto.
- **`cargo test --workspace` final** (depois de restaurar os artefatos): rodei uma vez sem `lockf`, com a GPU livre (nenhum outro processo meu e nenhum outro worker de GPU), 0 falhas. As execuções sob `lockf` estão nas duas baterias.
- **`ARCHITECTURE.md`** (fora da minha posse) ainda descreve `LLMH_IDXP_PREFILL_PIPE` como desligado por padrão; precisa ser atualizado na integração.

## 6. O que falta (para o coordenador/owner)

1. Re-baseline de `V15.spec.tokens_per_step_thinking` para 2,1610 (causa: V17).
2. `V9.metal.startup_s`: 0,086 s, sem re-baseline. Opções: aceitar a variância do driver, medir só o 1º processo, ou abrir o device uma vez antes de cronometrar. Decisão do owner.
3. V14 (d) pareado: o teto de 1,35 reprova às vezes em janelas abaixo de 1,2 GHz. Escolher entre exigir janela ≥ 1,2 GHz ou mudar N/bloco.
4. Trocar no ratchet `V14.verify3_over_decode1` pela métrica pareada, se o owner quiser.
5. Atualizar `ARCHITECTURE.md` (PIPE ligado por padrão).
6. Opcional: mover o assert `pg_us < p1_us` do `k_index` para o teste ignorado.
7. IDXr: investigar por que o chunk 1024 tem pico de 17,4 GB em 32K, contra 7,1 GB no 2048.
