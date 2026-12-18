# IDXr2 — alavancas da IDXr ligadas por padrão (relatório do worker)

Worker: Claude Opus 5.5 (Orca, task_df4d5f8e9e9f, dispatch ctx_9f6c964b2687, `claude-opus-5-5`). Base `8e15625` (HEAD `f52baa6` só com a spec). Decisão do owner 2026-12-18. Brutos em `/tmp/idxr2/`. AC em todas as execuções; sem commit, push ou deploy; `ratchet.json` intocado.

## 1. Resumo

- `LLMH_IDXR_MOE_BF16`, `LLMH_IDXR_GDN_SCAN` (`l16`) e `LLMH_IDXR_CHUNK` (2048) agora são ligados por padrão. Cada um desliga só com `=0`, no padrão do PIPE (`!matches!(..., Ok("0"))`). `LLMH_PREFILL_CHUNK` mantém precedência.
- Bateria do TIDX-COMMON com os novos padrões: **27/27 PASS**. Bloco com as três flags `=0`: **4/4 PASS**, e os hashes antigos voltam.
- Hashes: os padrões não mudaram. Os legados mudaram só como previsto. Nenhum outro hash observado mudou.
- `bench_V15.json` foi regravado numa janela de **1366 MHz**: `tokens_per_step_thinking = 2,2767857143` (hash `0521cc96a1684870`, o mesmo da IDXr com flags ligadas).
- `ratchet.py check`: **RATCHET OK**.

## 2. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/prefill.rs` | `idxr::on_env` passa a `!matches!(..., Ok("0"))`. `LLMH_IDXR_GDN_SCAN`: `0` desliga, `l8`/`l4` escolhem a variante e qualquer outro valor ou ausência dá `l16`. Constante nova `IDXR_PREFILL_CHUNK = 2048`, usada por `chunk_override()`. `PREFILL_CHUNK = 1024` fica como o chunk com `LLMH_IDXR_CHUNK=0`: o `teacher_forced_layer_batched` de diagnóstico em `metal_engine.rs:954` e o `v17_prefill` usam essa constante, e mantê-la reproduz exatamente a configuração "on" medida na IDXr. Docstrings de `PREFILL_CHUNK`, `prefill_chunk()` e do módulo `idxr` atualizadas. |
| `engine/crates/gpu/tests/idxk_spec_identity.rs` | O legado esperado depende do chunk efetivo (`gpu::prefill::prefill_chunk()`). Com o chunk 2048 padrão: `EXPECTED_IDENTITY_TOTAL_PRE_IDXM = 78efbe36f8e3ef38`. Com o chunk `PREFILL_CHUNK` (1024, isto é, `LLMH_IDXR_CHUNK=0` ou `LLMH_PREFILL_CHUNK=1024`): `EXPECTED_IDENTITY_TOTAL_PRE_IDXM_CHUNK1024 = 56e71f8c2d52a7a1`. O padrão `f3fdf74321a79fb7` não mudou. Comentário "IDXr2: chunk 2048 por padrão (decisão do owner 2026-12-18)". |
| `docs/tasks/_worker_specs/TIDX-COMMON.md` | Regra 5: item novo com os hashes de identidade atuais e os hashes com as flags `=0`, mais as flags e a precedência do chunk. |
| `engine/ARCHITECTURE.md` | Duas edições pontuais. Linha 9: o hash do idxk citado era o da época da IDXk; agora cita o padrão e os legados. Linha 372: `PREFILL_CHUNK` com a linha atual e menção ao 2048 padrão. O documento não citava as flags IDXr nem o PIPE desligado. |
| `docs/tasks/TASK-003-artifacts/bench_V15.json` | Regravado na janela válida (§5). |

`idxj_verify_identity.rs` não tem constante de hash: só imprime `IDXj ident prompt=… total=`. Nada a mudar no código; os hashes estão registrados no TIDX-COMMON.

Specs com hash antigo (IDXn, IDXo, IDXp, IDXq, IDXv, IDXv2, IDXm2) são de fatias concluídas. Ficaram como registro histórico; a referência viva é o TIDX-COMMON.

## 3. Hashes (`/tmp/idxr2/gates/*.log`)

| Gate | Padrões novos | Flags IDXr `=0` | Esperado |
|---|---|---|---|
| `idxk_spec_identity` padrão | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` | não muda |
| `idxk_spec_identity` legado (`LLMH_IDXM_LEGACY_QSA=1`) | `78efbe36f8e3ef38` | `56e71f8c2d52a7a1` | 56e7… → 78ef… |
| `idxj_verify_identity` padrão | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` | não muda |
| `idxj_verify_identity` legado | `b95de5c0ea1713b7` | `f04a2a63e7bba900` | f04a… → b95d… |
| `v15_spec` thinking | `0521cc96a1684870` | — | igual ao `idxr_on_v15_spec` da IDXr |

## 4. Bateria (`/tmp/idxr2/gates.sh`, `/tmp/idxr2/gates/status.txt`)

É o mesmo script da IDXr (`/tmp/idxr/gates.sh`). O bloco `idxr_on_*` foi trocado por um bloco `off_*` com `LLMH_IDXR_MOE_BF16=0 LLMH_IDXR_GDN_SCAN=0 LLMH_IDXR_CHUNK=0`. Cada comando roda sob `lockf -k /tmp/llmh-pack.lock`, `--release`, `--test-threads=1`. O idxm usa a referência M=1 em cache de `/tmp/idxr/refcache`; a chave é o hash dos ids e o caminho M=1 independe do chunk.

```text
06:44:33 idxk_identity_pipe1 PASS · idxk_identity_pipe0 PASS · idxk_identity PASS · idxk_identity_off PASS · idxk_identity_pOff PASS
idxp_ident PASS · idxp_discard PASS · idxp_pipe_ab PASS · idxk_legacy PASS · idxj_identity PASS · idxj_legacy PASS
idxo_event_probe PASS · idxo_abort PASS · workspace PASS · idxb_sparse PASS · idxc_plan PASS · v12_prefill PASS
idxm_prefill PASS · idxn_prefill_ab PASS · v9_e2e PASS · v9_bench PASS · v11b_fused PASS · v13b_mtp PASS
v14_verify PASS · v15_spec PASS · kindex_timing PASS · 07:18:07 idxg_long_mtp PASS          -> 27/27
07:18:25 off_idxk_identity PASS · off_idxk_legacy PASS · off_idxj_identity PASS · 07:19:55 off_idxj_legacy PASS   -> 4/4
```

O `idxm_prefill` com os padrões novos cobre E1(b) e a guarda `E1B_ACCEPTED_DIVERGENCE` (intocada). O JSON está em `/tmp/idxr2/gates/base_e1b.json`.

Os artefatos `bench_V*`/`compare_V*`/`ratchet_pending/V*` regravados pela bateria saíram de janelas de 1050–1280 MHz. Foram copiados para `/tmp/idxr2/gate_artifacts/` e restaurados do HEAD.

## 5. `bench_V15.json`

| Execução | Clock médio na janela (`gpufreq.py`, ponderado por atividade) | `tokens_per_step_thinking` | Uso |
|---|---|---|---|
| dentro da bateria | 1067 MHz | 2,2767857143 | descartado (< 1,2 GHz) |
| `/tmp/idxr2/v15_a` | 1098 MHz | 2,2767857143 | descartado |
| `/tmp/idxr2/v15_b` (após 10 min de pausa) | **1366,2 MHz** | **2,2767857143** | **gravado** |

O valor é determinístico (o mesmo nas três execuções). Na janela gravada, os outros V15: `tokens_per_step_off` 2,38318 e `decode_tok_s_off` 112,443.

Nessa execução `LLMH_BENCH_GPU_MHZ` não foi definido, então o campo `gpu_mhz` do JSON ficou `null`; o HEAD também não tinha o campo. O clock está em `/tmp/idxr2/v15_b/summary.txt` e `gf.csv`. Também gravaram `compare_V15.json` e `ratchet_pending/V15.json`, que não são meus: copiados para `/tmp/idxr2/v15_b/` e restaurados do HEAD.

## 6. Ratchet (`/tmp/idxr2/ratchet_check.txt`)

`RATCHET OK`. O V15 passa como `improved` contra o best atual: `thinking` 2,16102 → 2,27679, `off` 2,23333 → 2,38318. O re-baseline 2,1610 → 2,2768 fica com o coordenador.

As linhas `REGRESSION` informativas vêm dos artefatos do HEAD, que não regravei: `V13b.mtp_draft_ms`, `V14.rollback_ms` e `V12.batch_vs_decode_state_over_mlx_floor`. São pré-existentes e não vêm desta fatia.

## 7. Desvios

1. Para restaurar os artefatos depois da primeira execução solo do V15 (1098 MHz) usei `git checkout -- docs/tasks/TASK-003-artifacts`. A regra 1 do TIDX-COMMON proíbe `checkout`. O efeito foi o mesmo do `git show HEAD:<arquivo>` usado no resto: só havia saídas de gate nesse diretório, e o JSON daquela execução está em `/tmp/idxr2/v15_a/`.
2. Não remedi o TTFT nem a memória dos padrões novos: a spec não pede, e a IDXr já mediu.

## 8. O que falta (coordenador)

- Aplicar o re-baseline `V15.spec.tokens_per_step_thinking` 2,1610 → 2,2768 em `ratchet.json`.
- Juiz desta fatia.
