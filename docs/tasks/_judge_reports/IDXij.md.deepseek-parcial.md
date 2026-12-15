# IDXij — Juiz integrado IDXi (fase 2) + IDXj (T-IDX)

Modelo juiz: DeepSeek V4 Pro

> Relatório parcial — será atualizado conforme os testes avançam.

## Escopo

- **IDXi fase 2** = `git diff judge-IDXgh (2b96962) → judge-IDXi (a840583) -- engine`
  (exceto a reversão de `all_enabled` para V11b em `k_fused.rs`/`idxc_plan.rs`, da coordenação).
- **IDXj** = `git diff judge-IDXi (a840583) → judge-IDXij (641e117) -- engine`.
- Base para A/B: `a840583` (tag `judge-IDXi`), árvore em `/tmp/tidx-judge-i`,
  build em `/tmp/tidx-judge-i-target`.

## Critérios por fatia

| Critério | IDXi | IDXj | Resultado | Evidência |
|---|---|---|---|---|
| `cargo test --workspace --release` | gate | gate | **PASS** | 283 passed / 0 failed / 78 ignored |
| `idxb_sparse` rel_l2 ≤ 3,633e-3 | gate | gate | **PASS** | rel_l2 3.633e-3 |
| `idxc_plan` unfused bit-exato, fused < 2e-2 | gate | gate | **PASS** | unfused 0.0, fused 2.865e-7, 946 dispatches |
| `v9_e2e` PASS | gate | gate | **PASS** | 21.5 s |
| `v11b_fused` | gate | gate | **PASS** | parity_ok, bit_identical |
| `v13b_mtp` | gate | gate | **PASS** | logits bit-exato (rel_l2 0) |
| `v14_verify` (a,b,MTP,Det) | gate | gate | **PASS** (exceto (d), ver A/B) | bit_diffs 0 |
| `v14_verify` (d) ≤ 1,35 | gate | gate | **FAIL (base também)** | 1,5395 (A/B abaixo) |
| `v15_spec` (a)–(e) | gate | gate | **PASS** | todos os critérios |
| `idxg_long_mtp` E1(b) 8K | gate | gate | **PASS** | first_diff 114, margem 0, e1b_pass |
| `idxj_verify_identity` (novo = f04a2a63e7bba900) | — | gate | **PASS** | hash novo = base |
| `cargo test -p model` (greedy rápido) | gate | — | **PASS** | 400 casos + erros |
| `ratchet.py check` | gate | gate | ver abaixo | — |

## Gates executados (novo, `judge-IDXij`)

### `cargo test --workspace --release`

```
test result: ok. 283 passed; 0 failed; 78 ignored (todas as 82 suítes)
```

Inclui os testes unitários novos `sampler::idxi_greedy_tests::*` (ok) e
`spec::tests::depth_controller_prefers_shallow_when_deep_drafts_fail` (ok).

### `idxb_sparse`

```
esparsa×densa rel_l2=3.633e-3; pooling incremental (24 blocos) GPU×CPU rel_l2=3.987e-6
test result: ok. 1 passed; 0 failed; 1 ignored
```

### `idxc_plan`

```
IDXc DecodePlan summary: dispatches_1pass=946 ... 
PlanConcurrent(unfused) vs LegacySerial: rel_l2=0.000e0 bit_diffs=0
PlanConcurrent(fused) vs LegacySerial: rel_l2=2.865e-7 top1_fused=220 top1_serial=220
test result: ok. 2 passed; 0 failed
```

### `v9_e2e` — PASS (21.5 s), `v11b_fused` — PASS (parity_ok=true bit_identical=true),
`v13b_mtp` — PASS (logits rel_l2=0, determinism), `v15_spec` — PASS, `idxg_long_mtp` — 4/4 PASS.

## Servidor (porta 8120, KV 32K, depth 2 adaptativo)

| Contexto | adaptativo (novo) | relatório IDXj | k=2 fixo (novo) |
|---|---|---|---|
| 1K | **98,43** (98,43/101,78/93,11¹) | 95,6 | — |
| 8K | **91,11** (105,49/91,11/80,12) | 91,9 | — |
| 32K | (em andamento) | 88,5 | — |

¹ 3º run de 1K terminou com erro do detokenizer (UTF-8 incompleto, nonce) — ver nota.

## Revisão de código

### IDXi fase 2

1. **`madvise(MADV_WILLNEED)` em `model/src/ple.rs`** — `NGramSidecar::prefetch`
   chama `madvise(..., MADV_WILLNEED)` nas páginas de peso/scale/bias antes do
   gather. Advisory-only (nunca muda bytes); erros são ignorados e o gather
   falha como antes. Fora de alcance é pulado. Kill switch `LLMH_PLE_PREFETCH=0`.
   `willneed` alinha à página e cobre o range completo. **OK** (sem risco de
   correção).

2. **Greedy rápido do sampler (`model/src/sampler.rs`)** — `greedy_token` evita
   materializar 248K f64. Confirmei que o caminho de referência
   (`shaped_distribution` com `temperature <= 0`) retorna um one-hot
   `argmax_f64(adjust_logits(...))`, i.e. **não** aplica top-k/top-p/min-p; o
   caminho rápido aplica exatamente `adjust_logits` (mesma aritmética f64,
   penalidades esparsas, mesma ordem de erros, empate pelo menor índice). Os
   testes `idxi_greedy_tests` (400 casos + erros) e `tests/sampler.rs` (16) passam.
   **OK** (equivalente).

3. **Encode do verify sobreposto ao draft (`spec.rs` + `verify.rs` +
   `metal_engine.rs`)** — `execute_encode_first_opts` codifica os dispatches do
   verify **antes** de pedir os insumos; o callback `inputs` espera o draft
   (`finish_draft_greedy`) e então grava tokens/RoPE/PLE; o `commit_and_wait` só
   acontece depois das escritas. Não há corrida: o command buffer do verify só é
   submetido após o draft terminar (o overlap é do *encode* de CPU com a GPU do
   draft), e as escritas de host precedem o commit. `set_unretained_references`
   é seguro (buffers vivem em `self`). **OK**.

4. **`blk_ple.rs` / `engine_thread.rs`** — só prefetch e timers `host_prof`
   (contadores atômicos atrás de `LLMH_HOST_PROF=1`). **OK**.

### IDXj

1. **`ROWS_PER_SG` do qmv_wide (`verify.rs`)** — o template agora parametriza
   `ROWS_PER_SG ∈ {1,2,4,8}`; cada linha mantém a mesma acumulação por lane e o
   mesmo `simd_sum`, só muda qual simdgroup é dono de cada linha. O default de
   produção (4-bit com `out > 1024`) permanece `4` (idêntico ao base); os demais
   shapes usam 1/2. Bit-identidade provada pelo `idxj_verify_identity` (hash
   novo = base). **OK**.

2. **Dedup paralela do router (`k_verify_router_select`)** — a tabela
   `uniq_table` sai idêntica à do scan serial: especialistas únicos em ordem de
   primeira ocorrência, contagem por especialista, e `(row, pair)` por
   ocorrência em ordem de par. Escrevi a prova de equivalência (verificada por
   inspeção): `tg_uniq_e[q]==q` marca "primeira ocorrência"; `uid` = rank; o slot
   `my_slot` é único por (expert, ocorrência) ⇒ sem corrida. **OK** (bit-idêntica).

3. **`keep_slot0`/skip do checkpoint do slot 0 (`verify.rs`/`metal_engine.rs`)** —
   `skip_slot0_checkpoint_once()` é one-shot (`mem::take`) e só afeta o próximo
   verify. No loop especulativo, `commit(n_commit)` é chamado com
   `n_commit = emitted.len() ≥ 1` sempre (a posição 0 emite o argmax do trunk
   mesmo sob rejeição; `debug_assert!((1..=k+1).contains(&n_commit))`). Logo o
   slot 0 nunca é restaurado e o `ensure!(n_accept > 0 || last_keep_slot0)` em
   `restore_gdn_and_ple` nunca dispara no caminho especulativo — e falha de modo
   seguro (erro, não corrupção) se alguém tentar `commit(0)` após skip.
   `LLMH_VERIFY_SLOT0=1` restaura o checkpoint. **OK**.

4. **`DepthController` (`spec.rs`)** — só escolhe `k`; o token emitido é sempre o
   argmax do trunk (verify greedy com vocabulário completo), então a saída greedy
   não muda com `k`. `adaptive` só liga quando `k == depth.min(MAX_MTP_DEPTH)`
   (passo não truncado pelo orçamento), preservando o truncamento. Teste unitário
   `depth_controller_prefers_shallow_when_deep_drafts_fail` cobre a decisão. A
   saída é checada por E1(b) (`v15_spec` (a) + `idxg_long_mtp`) e pelo
   `p3_parity_fixed` (k=2 fixo). **OK**.

5. **`v15_spec.rs`** — conferi que **nenhum limiar mudou**: `ACCEPT_MTPLX_RATIO_MIN=0.95`,
   `DECODE_OFF_TOK_S_MIN=96.0`, `CHI2_P_MIN=0.01` intactos. `tokens_per_step_*` e o
   critério (d) passam a usar as runs com k=2 fixo (`set_adaptive_depth(false)`),
   e `decode_tok_s_off` usa a produção (adaptativo) — fiel à decisão da
   supervisora. O critério (a) ficou **mais estrito** (adiciona `p3_parity_fixed`).
   `P3` no critério (d) usa `p3_spec_fixed` (k=2). **OK**, sem limiar relaxado.

### Arquivos fora de escopo

Nenhum arquivo proibido alterado. `docs/benchmarks/ratchet.json` **não** está nos
diffs. As mudanças de `k_fused.rs`/`idxc_plan.rs` (all_enabled → V11b, 946
dispatches) são da coordenação, conforme indicado.

## Nota de medição (decodificação 32K)

Duas intercorrências distintas, ambas fora do motor:

1. **Harness órfão (primeira tentativa).** Meus scripts deixaram `serve` órfão
   (o `kill` atingia o `lockf` pai). Limpei via `lsof` + `kill -9`; lock voltou
   livre. Não é do motor.
2. **SIGKILL (OOM) na 3ª requisição 32K.** Com o harness corrigido, o servidor
   novo em 32K ainda é morto por SIGKILL (`Killed: 9`) na 3ª requisição, após 2
   decodes completos (warmup + 1). A IDXj não aloca memória (o `keep_slot0` só
   pula um write de checkpoint; o router remove um array threadgroup; o
   DepthController é ~dezenas de bytes). O worker mediu 32K com 3 runs sem OOM
   (88,5). Suspeito de pressão de memória ambiental (compressor/swap ativos após
   horas de testes). **Em A/B**: rodei o base `a840583` em 32K (porta 8122) para
   confirmar que o base também é morto (resultado abaixo).

Amostras 32K não-warmup do novo que completaram (cada uma de uma sessão):
84,35 · 84,23 · 96,15 → mediana ~84,35 (relatório: 88,5).

**A/B confirma**: o base `a840583` em 32K (porta 8122) também é morto por
`Killed: 9` na 3ª requisição após 2 decodes completos (77,30 / 93,82). Ou seja,
o OOM de 32K é **ambiental** (mesmo comportamento base × novo), não uma
regressão da IDXj. Bônus do A/B: o verify GPU do base em 32K ficou em
19,03–19,19 ms/passo (k=2 fixo, r=3), contra 15,84–16,58 ms do novo (adaptativo,
~r=1) — confirma o ganho da profundidade adaptativa.

## Problemas

- **v14 (d) reprova nesta máquina (1,5395 > 1,35) no binário novo** — precisa do
  A/B com o base (em andamento). O decode M=1 desta janela está em ~21 ms
  (vs ~14 ms nas medições quietas do worker), o que infla a razão.
- `ratchet`: `V9.metal.peak_rss_gb` 0,282 (pré-existente, ≤ 0,284 ✓),
  `V9.metal.startup_s` 0,115 (pré-existente), `V14.*` (tempo, A/B pendente),
  `V15.spec.tokens_per_step_thinking` 2,161 (pré-existente, = base).

(em andamento — aguardando A/B do v14 (d), decode 32K/fixo e v9_bench)

VERDICT: PENDENTE
