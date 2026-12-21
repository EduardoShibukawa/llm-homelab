# Handoff — `llm-homelab` (2026-12-21, pós-S8/S9/S10 + `main` 0 warnings)

**HEAD base:** `8358543` (`main`, **sem push/deploy**)
**Status de `main`:** **`cargo check --release --workspace --tests` → 0 warnings, 0 erros** · **`cargo test --release --workspace --lib -- --skip ignored` → 274 passed, 0 failed** · **`bench_coding_agent.py --mode quality` → 5/5 PASS**.
**Servidor vivo:** `serve` em `http://127.0.0.1:8011` (`LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`, `LLMH_PREFILL_PATH=batched`, `LLMH_PREFIX_CACHE=exact`, `LLMH_PREFIX_CACHE_MAX_MB=6144`, `LLMH_VERIFY_GDN_FUSE=1` **default ON**, `MTP_DEPTH=3`, `MTP_ADAPTIVE=1`, `LOOKUP_DRAFT=1`, `BF16` KV).
**Hardware / energia:** Apple M3 Max 48 GB, AC Power.

---

## 1. Fila da Próxima Sessão (Ordem Escolhida: `2 → 3 → 1`)

### Passo 1 — Trilha 2: Validação / Regressão Oficial Pós-S8/S9/S10 (+ S10c opcional)
1. Rodar benchmarks oficiais (AC Power, `lockf -k /tmp/llmh-pack.lock`, 1 processo GPU por vez):
   - `python3 scripts/bench_coding_agent.py --label post_s10 --mode session --mixed --base-tokens 8192`
   - `python3 scripts/bench_coding_agent.py --label post_s10_32k --mode session --mixed --base-tokens 32768`
   - `python3 scripts/greenfield_visual.py --max-rounds 2 --temperature 0.0` *(agora com visão **`>12×`** mais rápida!)*
   - *(Opcional)* `TEMP=0.0 python3 bench/run_llmh.py llmh_post_s10_t00 8011 1`
2. Atualizar os números finais consolidados em `docs/architecture/llm-homelab-engine-guide.md`.
3. *(Opcional)* **S10c**: portar `VisionEncoder::encode` (`~4.6s` em `1280×800`) para Metal (`<1s/img`), caso ainda valha o ROI após rodar `greenfield_visual.py`.

### Passo 2 — Trilha 3: AgentsView (`docs/specs/agentsview-improvement-specs.md`)
1. **`SPEC-A9`** — Popular Recall com sessões bem-sucedidas (usando o nosso `llmh` local em `:8011`, `$0` API):
   - `agentsview recall extract status/doctor`, configurar `[recall.extract]`, preview/dry-run, lote pequeno, revisar amostra manual de 20 entradas (`>= 80%` úteis), documentar recipe.
2. **`SPEC-A10`** — Ajustar insights para projetos ativos (últimos 7/30 dias, validar ausência de dados gracefully).

### Passo 3 — Trilha 1: Refatoração & Limpeza Estrutural
1. Revisar e enxugar caminhos legados (ex.: `serve` single vs batch).
2. Reconciliar checklists antigos (`docs/specs/SPEC-002-hybrid-state.md` e arquivar/marcar como superada `docs/specs/SPEC-003-context-long-and-perf.md`).
3. Consolidar índice `AGENTS.md` + `CONTRIBUTING.md` + criar skills locais do repo (`llmh-bench`, `llmh-kernel-parity`, `llmh-pr-verify`).

---

## 2. Tudo que foi entregue e verificado nesta sessão

| Fatia | Executor | Commit(s) | Resultado verificado |
|---|---|---|---|
| **S8b + S8c + Fix** | Coord + paridade GPU | `a7ae647`, `f20a291`, `3dacd00` | `topk` GPU bit-exact (`0.80s`); `ThinkingTokenPolicy` forwarding fix → `accept_host_ms` **`746.9 → 0.69 ms` (`1,082×`)**; `T=0.2` **`84.14 tok/s (+13.5%, 19/20)`**, `T=0.6` **`81.45 tok/s (+17.4%, 19/20)`** |
| **OPS-1** | Coord | `c2eb7ad` | `LLMH_PREFIX_CACHE_MAX_MB` **`2048 → 6144`** no `Makefile` (elimina cliff em `73,727` tok, TTFT `111.9s`) |
| **S8e-0** | Local **`pi/llmh`** (~1 min, `$0`) | `85b5446`, `c4d066e` | Telemetria `spec_prof:` por request (`ThinkingSpecCore` forwarding fix) |
| **S8e-1** | Local **`pi/llmh`** (`$0`) | `7381c8b` | `FastMtp::draft_one_topk` + `draft_probs` esparso (`160 B/draft`, `verify_topk_with_q` compartilhado); `gpu --lib` **157/157**, `server --lib` **16/16** |
| **S8e-2** | Local **`pi/llmh`** (~4.5 min, `$0`) | `10ac70d` | Fundiu `pending_mtp_history` + `draft_0` em 1 CB; `T=0.2` **`97.96`**, `T=0.6` **`99.97 tok/s`** |
| **S9** | Local **`pi/llmh`** (`$0`) | `bfd1ac8`, `4e7cc47`, **`4d66289`** | GDN `recurrence → norm+gate` bit-exact (`max_abs==0.0`, `OUTPUT_BIT_IDENTICAL=True`), A/B 3/3 **`+1.4%..+1.9%`** → **promovido default ON** |
| **S3-q** | Coord | `3a88302` | `u8 group-16`: `top1_exact=97.78%`, **`kl_mean=0.0135`** (> `0.005`, FAIL) → mantido **`bf16` default** |
| **S10a** | Local **`pi/llmh`** (~3.5 min, `$0`) | `b6c742b`, `0758eef` | `VisionEncoder::attn` via Accelerate `cblas_sgemm`; encode `1280×800` **`51–65s → ~4.6s` (`>11×`)** |
| **S10b** | Local **`pi/llmh`** (~3.5 min, `$0`) | `beedb65`, `f7f512c` | `prefill_vision` batched; **`vision_prefill_ms` `21,025 → 1,350 ms` (`15.6×`)**, E2E quente **`6.27s`** (`>12×`), frio **`7.59s`** |
| **S5 / S6** | Coord (design + profile) | `2c55523` | Fechados como **`NO-GO`** (`S5`: `<0.5%` ROI vs 24 especializações `qmv_wide`; `S6`: PLE `4.15%` < `5%` gate em prefill frio `9K`) |
| **0 Warnings** | Local **`pi/llmh`** (~1.5 min, `$0`) | `8358543` | 14 arq. (`+30/-55`): `[lints] workspace = true`, dead code removido, **`0` warnings / `0` erros / `0` `#[allow]` novos** |

---

## 3. Como Trabalhamos (Sweet Spot do `pi/llmh` + Regras)

- **Execução preferencial:** worker local **`pi` + `llmh/qwen4-mtplx` (`effort: medium`, `$0` API)**.
- **Sweet spot provado:** specs com **1–5 arquivos**, **contrato + invariantes + `file:line` + comandos de verificação**, **sem** proibir arquivos com campos privados e **sem** colar implementação pronta.
- **Regra de qualidade (`AGENTS.md`):** **nunca** mascarar warnings ou falhas com `#[allow(...)]` gratuito, `#[ignore]`/`--skip` ou supressão de lints — sempre resolver a **causa raiz**.
- **Restrições fixas:** sem `git push`/deploy; não tocar `docs/benchmarks/ratchet.json`, `docs/tasks/TASK-003-artifacts/compare_V12.json` nem `docs/tasks/_worker_reports/S3_design.md`; GPU serial sob `lockf -k /tmp/llmh-pack.lock` em AC Power; não rodar benchmarks GPU em paralelo com worker local `pi/llmh`.
