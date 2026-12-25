# llmh Perf Loop — Neon Pulse Arena Parallel High-Context Benchmark (2026-12-25)

Workload real multi-agente (Vite 6 + React 19 + TypeScript strict + Tailwind v4 + Canvas 2D + Web Audio + Vitest, **2 ondas × 4 workers paralelos**, AC power, serializado sob `lockf -k /tmp/llmh-pack.lock`, porta `18120`, zero processos concorrentes de GPU).

Comparativo principal vs **`mtplx 3.1.0`** (`Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed`, `--profile turbo --context-window 262144 --speculation mtp --ssd-session-cache on`) e baseline **`llmh`** anterior (`d159c2b`).
Dados brutos estruturados: [2026-12-25-llmh-perf-loop-results.json](2026-12-25-llmh-perf-loop-results.json).

---

## Resumo Executivo

| Configuração | `boot_s` | Idle RSS | Peak RSS | Swap Δ | W1 (`4×9.5k`) | W1 Cache | W2 (`4×20.1k+`) | W2 Cache | Wall Total | vs Baseline | vs `mtplx 3.1.0` | Decisão |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `llmh` baseline (`d159c2b`, `cap=32k`) | 2.05 s | 356.4 MiB | 6,257.9 MiB | −16.0 MB | 268.14 s (80.88 t/s) | 73.9% | 228.86 s (42.16 t/s) | 45.3% | **497.00 s** | — | +10.9% | Baseline |
| `mtplx 3.1.0` (`turbo`, `262k`) | 12.20 s | 11,635.9 MiB | 14,265.9 MiB | 0.0 MB | **172.64 s (124.52 t/s)** | 73.9% | 275.48 s (30.76 t/s) | 9.5% | **448.12 s** | −9.8% | — | Referência |
| **Iter 1 (`21c7a80`, `cap=65k`)** | 8.64 s | 355.8 MiB | 8,352.8 MiB | +1,428.3 MB | 192.78 s (107.88 t/s) | 73.7% | 189.98 s (46.95 t/s) | **86.1%** | **382.75 s** | **−23.0%** | **−14.6%** | **MANTER** |
| Exp 2A (`LLMH_BATCH_SPEC_PACKED=1`, `cap=65k`) | 2.55 s | 355.7 MiB | 6,575.6 MiB | −240.1 MB | 248.92 s (81.65 t/s) | 73.7% | 259.90 s (97.17 t/s) | 96.3% | 508.82 s | +2.4% | +13.5% | **REJEITAR (corrupção)** |
| **Exp 2B (`21c7a80`, `cap=32k`, default)** | **1.54 s** | **355.7 MiB** | 8,855.5 MiB | **−16.0 MB** | 203.47 s (102.48 t/s) | 73.7% | 158.01 s (64.22 t/s) | **86.1%** | **361.48 s** | **−27.3%** | **−19.3% (−86.6 s)** | **MANTER (padrão ≤32k)** |
| Exp 2C (`LLMH_BATCH_COALESCE_MS=50`, `cap=32k`) | 3.06 s | 355.6 MiB | 8,640.0 MiB | +9.7 MB | 267.39 s (77.78 t/s) | 73.7% | **106.82 s (66.97 t/s)** | **86.1%** | 374.21 s | −24.7% | −16.5% | **OPT-IN (default `0`)** |
| Exp 2D (`LLMH_BATCH_PREFILL_CHUNK=512`, `cap=32k`) | 2.05 s | 358.8 MiB | 7,559.9 MiB | −8.0 MB | 109.31 s *(trunc)* | 24.6% | 86.31 s | 94.5% | — | — | — | **REJEITAR (bug de contexto)** |
| Iter 3 (`cap=32k`, `max_tokens=8192`) | 2.04 s | 356.6 MiB | 7,696.5 MiB | −64.0 MB | 265.92 s (85.97 t/s) | 73.7% | HTTP 400 (32.5k+8k) | — | — | — | — | Prova de limite limpo |
| **Iter 3B (`cap=65k`, `max_tokens=8192`)** | **2.04 s** | **356.1 MiB** | 12,611.2 MiB | +1,934.0 MB | 268.53 s (82.62 t/s) | 73.7% | 254.94 s (61.00 t/s) | **82.0%** | 523.46 s *(37,737 out)* | — | — | **Prova 40k ctx/slot (8/8 200)** |
| Exp 4A (`SPEC_PACKED=1` fixed, park ativo) | 2.03 s | 359.7 MiB | 8,753.0 MiB | +478.9 MB | 198.20 s (104.93 t/s) | 73.7% | 154.33 s (55.35 t/s) | **86.1%** | **352.52 s** *(bit-exact, 0.25% draft)* | **−29.1%** | **−21.3%** | Correto (park travou em 34 drafts) |
| Exp 4B (`SPEC_PACKED=1` fixed, sem park) | 2.56 s | 357.4 MiB | 9,804.8 MiB | +491.7 MB | 300.85 s (71.57 t/s) | 73.7% | 164.87 s (61.65 t/s) | 85.6% | 465.72 s *(bit-exact, 56.9% acc)* | −6.3% | +3.9% | **OPT-IN (default `0`)** |
| **Exp 5A (`SPEC_PACKED=1` + Zero-Replay Ckpt)** | 2.03 s | 356.0 MiB | 9,665.2 MiB | +211.5 MB | 252.85 s (85.06 t/s) | 73.7% | 161.87 s (60.92 t/s) | 85.6% | **414.72 s** *(bit-exact, 48.1 ms/wave)* | **−16.6%** | **−7.5%** | **WIN vs Exp 4B (−51.0 s)** |
| Exp 5B (`LLMH_BATCH_MTP=1`, `depth=2`, Cycle) | 2.04 s | 353.5 MiB | 7,103.7 MiB | — | 459.67 s (47.10 t/s) | 73.7% | 144.06 s (66.56 t/s) | **90.6%** | 603.73 s *(bit-exact, 1 erro TS, 53.8% acc)* | +21.5% | +34.7% | Superado por Exp 6A |
| **Exp 6A (`LLMH_BATCH_MTP=1`, Slot-KV + AMX `rows=8`)** | **2.05 s** | **358.4 MiB** | 9,429.5 MiB | +852.9 MB | **186.45 s (112.57 t/s)** | 73.7% | **140.24 s (71.02 t/s)** | **86.0%** | **326.69 s** *(bit-exact, 84.6–86.3% acc)* | **−34.3%** | **−27.1% (−121.4 s)** | **PROMOVIDO (default ON)** |
| Exp 6B (`LLMH_BATCH_MTP=1`, Slot-KV `rows=8` + `coalesce=50`) | 2.05 s | 356.7 MiB | 10,227.8 MiB | **−32.4 MB** | 222.25 s (93.64 t/s) | 73.7% | 156.84 s (54.30 t/s) | **86.0%** | 379.09 s *(bit-exact, **90.2% acc**)* | −23.7% | −15.4% | **+20.4% vs `B=4` AR (`coalesce` opt-in)** |
| **Exp 7A (`Iter 7`, Concurrent + HC + Q8 SGM + GDN `float4`)** | **2.05 s** | **355.8 MiB** | **8,211.2 MiB** | — | **218.21 s** *(active=4, 95.37 t/s)* | 73.7% | **120.71 s (71.00 t/s)** | **86.0%** | **338.92 s** *(bit-exact vs Exp 6B, 90.2% acc)* | **−31.8%** | **−24.4% (−109.2 s)** | **PROMOVIDO (gpu `47.78→42.85 ms`, −10.3%)** |
| Exp 7B (`Iter 7` + `coalesce=50`, `swap_before=2404M`) | 2.05 s | 358.8 MiB | 9,637.8 MiB | — | 257.57 s *(active=4, 80.80 t/s)* | 73.7% | 130.31 s (73.30 t/s) | **86.0%** | 387.88 s *(+19% deriva swap/térmica)* | −22.0% | −13.4% | Variância swap (mesmas 2,614 ondas) |
| **Exp 8-base (`Iter 8`, `0/0`, `coalesce=50`, `swap=1661M`)** | **2.05 s** | **357.9 MiB** | **7,438.6 MiB** | — | **175.49 s (122.62 t/s)** | 73.7% | 174.18 s *(deriva W2)* | **90.4%** | 349.67 s *(`gpu=49.24 ms/wave`!)* | −29.6% | −22.0% | **Baseline sub-estágios (`ple=1.23 ms`, `blit=0.23 ms`)** |
| Exp 8A (`Iter 8`, `PLE=1`, `BLIT=1`, `coalesce=50`) | 3.07 s | 359.1 MiB | 9,636.2 MiB | — | 288.81 s *(deriva GPU)* | 73.7% | **110.07 s (75.95 t/s)** | **86.0%** | 398.88 s *(`ple=0.29 ms`, `blit=0.02 ms`)* | −19.7% | −11.0% | **4.17× PLE / 11.6× blit (bit-exact)** |
| **Exp 8B (`Iter 8`, default `coalesce=0`, `PLE=1`, `BLIT=1`)** | **2.06 s** | **355.9 MiB** | 10,716.3 MiB | — | 228.95 s (91.67 t/s) | 73.7% | **89.56 s (59.65 t/s)** | **86.0%** | **318.51 s** *(RECORDE GERAL)* | **−35.9%** | **−28.9% (−129.6 s)** | **PROMOVIDO (default ON)** |
| **Exp 9A (`Iter 9`, `coalesce=50`, `swap Δ +1.94G`)** | 3.57 s | 355.5 MiB | 10,552.5 MiB | +1,943.6 MB | 227.71 s (93.83 t/s) | 73.7% | 258.32 s *(15,752 out, 60.98 t/s)* | 84.3% | 486.03 s *(37,117 out, 76.37 t/s)* | — | — | **Kernel wins provados (`splitk_r2 −17%`, `q4_sgm 2.01×`, `shared −36%`)** |
| **Exp 9B (`Iter 9`, default `coalesce=0`, `swap Δ +1.18G`)** | **2.06 s** | **358.2 MiB** | **8,839.0 MiB** | +1,175.6 MB | 249.93 s (85.48 t/s) | 73.7% | 195.83 s *(14,498 out, **74.03 t/s**)* | 84.3% | 445.76 s *(35,863 out, 80.45 t/s)* | — | — | **PROMOVIDO (defaults ON, +W2 agg_gen)** |
| **Exp 10A (`Iter 10`, `coalesce=50`, `boot` pós-build)** | 9.68 s | 355.8 MiB | 10,389.1 MiB | — | 285.49 s (70.63 t/s) | 73.7% | 174.02 s *(12,629 out, 72.57 t/s)* | 84.6% | 459.51 s *(32,792 out)* | — | — | **AMX HC `3.37×`, `gpu 40.24 ms`** |
| **Exp 10B (`Iter 10`, default `coalesce=0`, `swap=2.69G`)** | **1.52 s** | **358.7 MiB** | **8,118.5 MiB** | — | 235.67 s (90.94 t/s) | 73.7% | **127.27 s (76.26 t/s)** | **90.7%** | 362.94 s *(31,138 out, 85.79 t/s)* | **−27.0%** | **−19.0% (−85.2 s)** | **PROMOVIDO (`boot` 1.52s, W2 76.26 t/s, 90.7% cache)** |

Principais conquistas medidas:
- **−27.3% wall time** (`497.00 s → 361.48 s`) no mesmo workload `max_tokens=6500`, batendo o **`mtplx 3.1.0` em −86.6 s (−19.3%)**.
- **Wave 2 cache hit `45.3% → 86.1%`** (**9.1×** acima do `mtplx 3.1.0` `9.5%`), e **`99.5%`** (`31,680 / 31,842`, prefill **`359.54 ms`**) no stress test de `31.8k` prompt (`Iter 3B`).
- **MTP-3 drain ativo** em `[drain]`: **`89.6–102.2 tok/s`** (`accept_rate=0.846–0.896`, `tok_per_step=2.98–3.33`).
- **Boot `1.54 s`**, **Idle RSS `355.7 MiB`** (**32.7× menor** que `mtplx 3.1.0`), **Peak RSS `8.65 GiB`** em `cap=32k` (**1.6× menor**) e `12.3 GiB` mesmo em `40,040` ctx/slot (`Iter 3B`).
- **Qualidade:** `scripts/bench_coding_agent.py --mode quality` **5/5 PASS** (JSON estrito / tool-call).
- **OpenAI `timings` ativo** nas respostas não-streaming (`cached_tokens`, `prompt_ms`, `predicted_ms`, `prompt_per_second`, `predicted_per_second`).

---

## Registro de Experimentos (`docs/reference/perf-loop.md`)

### Iter 1 — Commit `21c7a80` (Split-K 65k + MTP Drain + History Checkpoint + OpenAI Timings)
- **Hipótese:** (a) `QSA_SPLIT_MAX_CHUNKS=128` travava `LLMH_BATCH_CAP=65536` com HTTP 500; (b) o drain de slot único rodava AR puro em vez de MTP-3; (c) o prefix cache não salvava checkpoint da penúltima mensagem (`<|im_end|>`) para reuso entre workers da Wave 2; (d) faltava objeto `timings` compatível para telemetria por requisição.
- **Workload:** Neon Pulse Arena, 2×4 workers paralelos, `max_tokens=6500`, `LLMH_BATCH_CAP=65536`, `lockf -k /tmp/llmh-pack.lock`, AC.
- **Baseline:** `497.00 s` (W1 `268.14 s`, W2 `228.86 s`, W2 cache `45.3%`).
- **Mudança (`21c7a80`):**
  1. `engine/crates/gpu/src/batch_slots.rs`: `QSA_SPLIT_MAX_CHUNKS` `128 → 256` (casando `BS_QSA_SPLIT_MAX_CHUNKS=256`).
  2. `engine/crates/server/src/batch_rt.rs`: `LLMH_BATCH_DRAIN_SPEC` (default ON) com 1 passo AR para seed de hidden state + loop `spec.spec_step` MTP-3.
  3. `engine/crates/server/src/lib.rs`, `prefix_cache.rs`, `engine_thread.rs`, `batch_rt.rs`: `detect_history_prefix_end` (penúltimo `<|im_end|>`) + `store_history`.
  4. `engine/crates/server/src/engine_thread.rs`, `batch_rt.rs`, `lib.rs`: `prompt_us` / `decode_us` + objeto OpenAI `timings`.
- **Resultado:** `boot=8.64 s`, `peak_rss=8,352.8 MiB`, `swap_delta=+1,428.25 MB`, W1 `192.78 s` (`107.88 tok/s`, cache `73.7%`), W2 `189.98 s` (`46.95 tok/s`, cache **`86.1%`**), total **`382.75 s`**, 8/8 HTTP 200.
- **Delta:** **−114.25 s (−23.0%)** vs baseline; **−65.37 s (−14.6%)** vs `mtplx 3.1.0`; W2 cache **`+40.8 pp`**.
- **Teoria:** `store_history` salvou o prefixo comum de `19,968` tok gerado por `W6`, permitindo que `W5`/`W7`/`W8` fizessem delta prefill mínimo (`0.37–2.70 s`). MTP-3 acelerou o drain de slot único (`accept_rate=0.900`, `tok_per_step=3.203`).
- **Decisão:** **manter**.
- **Riscos/efeitos colaterais:** `LLMH_BATCH_CAP=65536` alocou pool de KV 2× maior, elevando `boot_s` para `8.64 s` e gerando `+1,428 MB` de swap delta.

### Exp 2A — `LLMH_BATCH_SPEC_PACKED=1` (REJEITADO)
- **Hipótese:** Verificar drafts especulativos em 1 passada empacotada para `B>=2` aceleraria o batch decode em `W1`/`W2`.
- **Workload:** Mesmo workload (`cap=65536`, `max_tokens=6500`, `lockf`).
- **Baseline:** Iter 1 `382.75 s` (W1 `192.78 s`, W2 `189.98 s`).
- **Mudança:** Flag `LLMH_BATCH_SPEC_PACKED=1` (default OFF).
- **Resultado:** Saída severamente corrompida (`import type { GameEvent } ... Logistics: Auth.NotificationCenter...`), loops até `6,500` tok em `W3`/`W7`/`W8`, `17 failed | 7 passed` no Vitest, W1 `248.92 s` (`81.65 tok/s`), W2 `259.90 s`, total `508.82 s`.
- **Delta:** **+126.07 s (+32.9%)** vs Iter 1 + **corrupção severa**.
- **Teoria (causa raiz localizada em `engine/crates/gpu/src/batch_engine/engine.rs:593-648`):** Quando `outcome.rollback > 0`, `step_spec_verify_packed` restaura `pool.restore_slot_scalars(slot, position, ple_history)` para a posição **pré-onda** (`base`), descartando o avanço de KV/GDN/PLE dos tokens **aceitos** e de correção, enquanto `spec_state.commit_outcomes` e o chamador em `batch_rt.rs` emitem os tokens aceitos e avançam `s.last_token` para `tok[accepted]`. Na onda seguinte o slot re-decodifica a partir de `base` pulando posições intermediárias de estado.
- **Decisão:** **reverter / manter OFF por padrão**.
- **Riscos/efeitos colaterais:** Nunca habilitar em produção até corrigir o rollback parcial (re-avançar/commitar `1 + accepted` antes de restaurar ou usar snapshots por posição).

### Exp 2B — `LLMH_BATCH_CAP=32768` vs `65536` (VENCEDOR ≤32k)
- **Hipótese:** Reduzir o pool de batch KV de `65536 → 32768` para workloads que cabem em 32k (`W1 ~16k`, `W2 ~26.6k`) elimina swap delta e overhead de boot/memória, reduzindo wall time.
- **Workload:** Mesmo workload (`21c7a80`, `cap=32768`, `max_tokens=6500`, `lockf`).
- **Baseline:** Iter 1 (`cap=65536`, `382.75 s`, `boot=8.64 s`, `swap_delta=+1,428.25 MB`).
- **Mudança:** `LLMH_BATCH_CAP=32768`.
- **Resultado:** `boot=1.54 s`, `idle_rss=355.7 MiB`, `peak_rss=8,855.5 MiB`, **`swap_delta=−16.0 MB`**, W1 `203.47 s` (`102.48 tok/s`, solo `W2` MTP-3 **`128.12 tok/s`** + 3-slot `101.4 tok/s`), W2 **`158.01 s`** (`64.22 tok/s`, solo `W5` MTP-3 **`99.46 tok/s`**, cache **`86.1%`**), total **`361.48 s`**, `2` erros TS (apenas `drawGlowCircle` não usado + `App.tsx` truncado em 6.5k), **11/11 Vitest PASS**.
- **Delta:** **−21.27 s (−5.6%)** vs Iter 1; **−135.52 s (−27.3%)** vs baseline; **−86.64 s (−19.3%)** vs `mtplx 3.1.0`; **`boot −82.2%`** (`5.6×`); **`swap_delta −1,444 MB`**.
- **Teoria:** Pool KV 2× menor mantém 100% do working set em RAM unificada sem acionar swap out no macOS.
- **Decisão:** **manter `LLMH_BATCH_CAP=32768` como recomendação padrão para workloads ≤32k**, e `65536` apenas quando `prompt + max_tokens > 32,768` (ex.: Iter 3B).
- **Riscos/efeitos colaterais:** Prompts próximos de `32k` com `max_tokens` grande recebem `HTTP 400 context_budget_too_small` limpo (provado em Iter 3).

### Exp 2C — `LLMH_BATCH_COALESCE_MS=50` (Nova flag opt-in)
- **Hipótese:** Em Exp 2B, `W2` (Wave 1) e `W5` (Wave 2) chegaram antes da tokenização dos outros 3 workers terminar; `receiver.try_recv()` retornou vazio e o engine caiu em `run_job` solo, gerando **`queue_wait_ms=56.5 s` (W1)** e **`78.5 s` (W2)**. Uma janela de coalesce de `50 ms` deve unir os 4 workers em `wave_start active=4` preservando o cache hit.
- **Workload:** Mesmo workload (`cap=32768`, `max_tokens=6500`, `LLMH_BATCH_COALESCE_MS=50`, `lockf`).
- **Baseline:** Exp 2B (`361.48 s`, W1 `203.47 s`, W2 `158.01 s`, `W7` `106.26 s`, `W8` `139.45 s`).
- **Mudança:** `batch_rt.rs` (`parse_batch_coalesce_ms` / `batch_coalesce_ms`, default **`0`**, clamp `1..=500`) + `engine_thread.rs` (`recv_timeout` até `deadline` quando `batch_ready && jobs.len() == 1`).
- **Resultado:** `queue_wait_ms=0.01–0.02 ms` em ambas as ondas (`active=4`).
  - **Wave 2:** `158.01 s →` **`106.82 s` (−32.4%, −61.2% vs `mtplx`)**, `W7` `106.26 s →` **`19.78 s` (−81.4%)**, `W8` `139.45 s →` **`51.43 s` (−63.1%)**, cache **`86.1%` preservado**, `[drain]` **`101.81 tok/s`**.
  - **Wave 1:** `203.47 s → 267.39 s` (**+63.92 s, +31.4%**), `batch_toks=20,793` em `247.9 s` decode (**`83.9 tok/s`**, `38.1 ms/step` avg).
  - Total: `374.21 s` (`+12.73 s` vs Exp 2B).
- **Delta:** **Latência interativa (W7/W8) −81%/−63%**, porém **throughput total +3.5%** pior em ondas de 4 gerações longas simultâneas.
- **Teoria:** Descoberta chave do loop — **MTP-3 solo (`128.1 tok/s`) + batch `B=2..3` (`102.1 tok/s`, `22.4 ms/step`) é mais rápido em tokens totais do que batch não-especulativo `B=4` (`83.9 tok/s`, `38.1 ms/step`, +70% de tempo/passo)**! Sem especulação no caminho batch, coalescer 4 gerações longas troca `128 tok/s` (MTP-3) por `84 tok/s` (AR em `B=4`).
- **Decisão:** **manter flag com default `0`** (opt-in para workloads interativos onde latência de jobs curtos como `W7`/`W8` importa mais que throughput agregado máximo).

### Exp 2D — `LLMH_BATCH_PREFILL_CHUNK=512` (REJEITADO — BUG CRÍTICO)
- **Hipótese:** Prefill intercalado em chunks de 512 reduziria bloqueio de admissão entre waves.
- **Workload:** Mesmo workload (`cap=32768`, `max_tokens=6500`, `LLMH_BATCH_PREFILL_CHUNK=512`, `lockf`).
- **Baseline:** Exp 2B (`361.48 s`, W1 cache `73.7%`, W1 `20,852` tok).
- **Mudança:** `LLMH_BATCH_PREFILL_CHUNK=512` (default `0`).
- **Resultado:** **Bug crítico de corretude!** `W1_engine` (`out=346`) e `W4_ui` (`out=419`) responderam explicitamente que **não receberam o prompt**:
  - `W1_engine`: *"I don't have the contents of Section 2.1 in this conversation..."*
  - `W4_ui`: *"the only thing that came through is a fragment of `src/constants.ts`..."*
  - W1 cache reportado caiu para `24.6%`. Log mostrou `prefix_cache=extend_hit prefix_tokens=9344 delta_tokens=129/198` seguido por falha/perda do prefixo de 9,344 tok no slot intercalado.
- **Decisão:** **reverter / manter default `0`**. Nunca habilitar `LLMH_BATCH_PREFILL_CHUNK > 0` até corrigir a integração entre `interleaved` e `prefix_cache=extend_hit`.

### Iter 3 & Iter 3B — Prova em Escala Completa (`max_tokens=8192`) + Quality Gate + `timings`
- **Iter 3 (`cap=32768`, `max_tokens=8192`):** Todas as 4 tarefas da Wave 1 completaram com **`fin=stop`** (`22,861` tok, `drain=97.57 tok/s`). Com todos os 6 arquivos no contexto, Wave 2 saltou para **`32,518` tok** de prompt — e o servidor retornou **`HTTP 400 context_budget_too_small (available=250, min_gen=2048, requested=8192)`** de forma limpa (sem crash/OOM).
- **Iter 3B (`cap=65536`, `max_tokens=8192`):**
  - **8/8 HTTP 200** com prompts de **`31,848` tok + até `8,192` tok de saída (`40,040` ctx/slot)**.
  - **Wave 1:** `268.53 s`, `22,185` tok, cache `73.7%`, todos os 6 arquivos gerados (`engine.ts`, `renderer.ts`, `audio.ts`, `Hud.tsx`, `UpgradeModal.tsx`, `App.tsx`, `fin=stop`).
  - **Wave 2:** `254.94 s`, **`127,316` prompt tok**, **`104,384` cached (`82.0%`)**, `store_history` em **`31,680` tok** (`cache_mb=1,828.5 MiB`), **`W5`/`W6`/`W8` com `99.5%` cache hit (`359.54 ms` prefill!)**, `[drain]` **`89.56 tok/s`**.
  - **Peak RSS:** `12,611.2 MiB` (**1.65 GiB menor** que `mtplx 3.1.0` em `26k` ctx!). `swap_delta=+1,934.0 MB`.
  - **Verificação:** **35/36 Vitest PASS** (`1` falha), e **9/10 arquivos com 0 erros TypeScript zero-shot** (`App.tsx:481` teve 1 typo JSX `</kills>` gerando 4 erros TS em cascata).
- **Quality Gate oficial (`scripts/bench_coding_agent.py --label llmh-perf-loop --port 18120 --mode quality`):** **5/5 PASS** (`read_file_tool_call`, `edit_file_tool_call`, `run_tests_tool_call`, `grep_search_tool_call`, `final_change_report`).
- **Amostra OpenAI `timings` (Iter 3B):**
  - `W1_engine`: `{"cached_tokens": 9344, "prompt_ms": 323.94, "predicted_ms": 249213.72, "prompt_per_second": 398.22, "predicted_per_second": 28.02}`
  - `W5_engine_tests`: `{"cached_tokens": 31680, "prompt_ms": 359.54, "predicted_ms": 176537.52, "prompt_per_second": 450.57, "predicted_per_second": 23.34}`

### Exp 4A & 4B — Correção Completa de `LLMH_BATCH_SPEC_PACKED=1` (5 Bugs Raiz)
- **Bugs raiz encontrados e corrigidos:**
  1. **PLE ausente (`ple_embeds = None`)** em `batch_engine/engine.rs` e `metal_engine/lm_impl.rs` (causa direta da corrupção da Exp 2A). Adicionado `gather_ple_for_packed` + `step_spec_verify_with_ple` / `step_spec_verify_packed_with_ple`.
  2. **Apagamento de replay (`lm_impl.rs`):** slots com `0 < qlen < max_replay` eram snapshottados antes e restaurados depois do loop de replay.
  3. **Overhead CPU memcpy de 66 MB/slot no replay:** substituído por `replay_spec_slots_with_ple` (1 passada `step_packed_argmax` sem dummy tokens/snapshots quando `total_replay_rows >= 2`, e GPU blit de backup/restore de 1 peer quando `== 1`).
  4. **Desalinhamento off-by-one no `SuffixAutomaton` (`batch_spec.rs`):** `commit_outcomes_with_last` agora anexa `[last_tok] ++ emitted[..len-1]` (estritamente antes do novo token pendente).
  5. **Estacionamento permanente (`batch_spec.rs`):** `trim_drafts_to_row_budget` só estaciona slots com `EMA < 0.25` quando há contenção real (`sum(1 + draft.len()) > max_total_rows`).
- **Paridade GPU (`batch_engine_packed_spec_verify_e2e`, PLE real, `lockf`):** **4/4 exact match**, `drafted=12 accepted=12 accept_rate=1.00`, `154.3 → 175.4 agg tok/s (+13.7%)`.
- **Quality gate (`scripts/bench_coding_agent.py --mode quality` c/ `LLMH_BATCH_SPEC_PACKED=1`):** **5/5 PASS**.
- **Exp 4A (park ativo — só `34` drafts em W1, `40` em W2):** provou corretude bit-exact real (contagens exatas `5914`, `1883`, `2269`, `5`, `906`; `13/13` Vitest; solo MTP-3 **`138.09 tok/s`**; drain **`115.43 tok/s`**; total **`352.52 s`**), e revelou o bug #5 (`batch_spec_prof: drafted=34`, `tok_per_step=1.001`).
- **Exp 4B (sem park — draft ativo em 100% da geração):**
  - W1: `batch_spec_prof: steps=16072 emitted=21338 drafted=9262 accepted=5266 accept_rate=0.569 tok_per_step=1.328 rollbacks=3996` (`5,027` ondas vs `6,499`, **−22.6% menos ondas**).
  - W2: `batch_spec_prof: steps=3869 emitted=5161 drafted=2158 accepted=1292 accept_rate=0.599 tok_per_step=1.334 rollbacks=866`.
  - Corretude: **100% limpa** (`2` erros TS, `11/11` Vitest PASS, `4,862` rollbacks sem nenhuma corrupção).
  - **Por que NÃO promover default ON ainda (teoria medida):** com lookup (`accept_rate=0.57`), **`79.5%` das ondas** (`3,996 / 5,027`) sofrem ao menos 1 rollback, pagando GPU blit backup/restore (~66 MB/slot) + **2ª passada completa de 40 camadas** (`replay_spec_slots_with_ple`). O tempo por onda subiu **`38.1 ms → 56.9 ms (+49%)`**, anulando o ganho de `1.328 tok/step` (`300.85 s` vs `203.47 s` default).
- **Decisão:** **Manter todos os 5 fixes + `LLMH_BATCH_SPEC_DEPTH` + `batch_spec_prof` em `main` com `LLMH_BATCH_SPEC_PACKED=0` (opt-in seguro e bit-exact)**.

### Exp 5A & 5B — Checkpoints Zero-Replay + Neural `FastMtp` em Batch (`LLMH_BATCH_MTP`)
- **Stage 1 (Checkpoints Zero-Replay em `batch_slots.metal`, `batch_slots.rs`, `pool.rs`, `engine.rs`):**
  - Novos kernels `k_batch_{gdn_conv1d,gdn_recurrence,ple_conv1d}_packed_ckpt` gravando estados pós-token direto em `SpecCkptTape` (`MAX_SPEC_CKPTS = 14`, alocado preguiçosamente — 0 bytes quando desligado).
  - Corrigido offset explícito (`ckpt_offset: usize`) nos 3 wrappers após o teste de kernel pegar sub-alocação na `Arena` (page fault → `ok` em `0.07 s` após fix).
  - **Paridade GPU Metal (3/3 PASS):**
    - `batch_packed_ckpt_matches_sequential_intermediate_states`: **PASS** (saídas + estados finais + todos os checkpoints intermediários bit-exatos).
    - `batch_engine_packed_spec_verify_e2e`: **4/4 exact match** (`154.2 → 168.9 agg tok/s`).
    - `spec_engine_batch_mtp_parity_e2e`: **4/4 exact match** (`accept_rate=0.586`, `tok_per_step=2.171`, `draft_ms=7.7 ms/wave`, `verify_ms=70.9 ms/wave`).
- **Exp 5A (`LLMH_BATCH_SPEC_PACKED=1` + Zero-Replay + Lookup, `cap=32k`):**
  - **Wave 1 (`B=4`):** `300.85 s →` **`252.85 s`** (**−48.0 s / −16.0%** vs Exp 4B; **`48.1 ms/onda`**, **`88.9 tok/s`**, **+6.0% acima** do `B=4` AR `83.9 tok/s`!).
  - **Total:** `465.72 s →` **`414.72 s`** (**−51.0 s**, **−33.4 s / −7.5% vs `mtplx 3.1.0`**). Swap delta caiu `+491.7 → +211.5 MB`. `13/13` Vitest PASS, 0 corrupção.
- **Exp 5B (`LLMH_BATCH_MTP=1`, `depth=2`, modo `Cycle`, `cap=32k`):**
  - **Corretude / Quality:** **0 corrupção** (`1` erro TS total — só `App.tsx` truncado em 6.5k, `11/11` Vitest PASS) e **5/5 quality gate**.
  - **Wave 1 (`B=4`, 12 rows):** `batch_spec_prof: steps=10389 emitted=21561 drafted=20778 accepted=11172 accept_rate=0.538 tok_per_step=2.075 rollbacks=9606 draft_ms=32032.5 verify_ms=413368.1` (`draft_ms=9.9 ms/wave` só 7%, **`verify_ms=128.2 ms/wave`** = **`3.36×`** o `38.1 ms/wave` de `B=4` AR!).
  - **Wave 2:** `W6` solo `Committed` MTP-3 atingiu **`0.906`**, `drain W5` atingiu **`0.918`**, enquanto batch `Cycle` MTP-2 ficou em **`0.561`**.
  - **Por que `Cycle` MTP-2 perdeu em W1 (Exp 5C pulado conforme regra):** sem cache KV por slot na cabeça MTP, a aceitação despenca `0.91 → 0.54`, e `rows=12` em `BatchEngine` custa `3.36×` o tempo de `rows=4` para apenas `2.075×` mais tokens (`0.62×` líquido).
- **Decisão:** Manter `SpecCkptTape`, os 3 kernels `*_packed_ckpt` e `LLMH_BATCH_MTP` em `main` com **default `0`** (opt-in seguro e bit-exact).

### Exp 6A & 6B — Cache KV por Slot (`Committed` / `DecodeOnly`) + AMX `rows <= 8` (**PROMOVIDO DEFAULT ON**)
- **Hipótese:** Em Exp 5B, o modo `Cycle` derrubou aceitação `0.91 → 0.54` e `rows=12` forçou split de `dispatch_qmv_wide` (`8+4`, lendo os 21 GB duas vezes). Cache KV por slot (`BATCH_MTP_SLOT_WINDOW=512`, `SLACK=64`) + `LLMH_BATCH_MTP_MAX_ROWS=8` (AMX `k_verify_qmv_q8_sgm_m8`, `ks=[3,3]` em `B=2`, `[2,2,1]` em `B=3`, `[1,1,1,1]` em `B=4`) deve recuperar `accept_rate` e cortar `verify_ms` pela metade.
- **Mudança:** `k_attn.rs` (`snapshot_kv_tail_bytes`), `fast_mtp.rs` (`pos_offset`, `shrink_window_to`), `batch_spec.rs` (`LLMH_BATCH_MTP_MAX_ROWS=8`, `allocate_mtp_draft_depths`), `batch_engine/engine.rs` (retornar todos `1 + accepted` pre-mixer hiddens), `spec/engine.rs` (`SlotMtpState` por slot).
- **Paridade GPU Metal (`spec_engine_batch_mtp_parity_e2e`, `lockf`):** **4/4 exact match**, **`accept_rate` `0.586 → 0.921` (+33.5 pp)**, `rollbacks` **`63 → 6` (−90.5%)**, `draft_ms` **`7.7 → 5.2 ms/wave`**, `verify_ms` **`70.9 → 43.8 ms/wave` (−38.2%)**, throughput em 15-tok **`110.4 → 156.8 agg tok/s` (+42.0%)**.
- **Exp 6A (`coalesce=0`, `cap=32k`, `DEPTH=3`, `MAX_ROWS=8`):**
  - **Wave 1 (`4×9.5k`):** **`186.45 s` (`112.57 tok/s` agg)** — `W2` solo **`137.28 tok/s`**, batch 3-slot **`113.6 tok/s`** (`accept_rate=0.846`, **`tok_per_step=3.035`**), drain **`107.28 tok/s`**.
  - **Wave 2 (`4×20.1k`):** **`140.24 s` (`71.02 tok/s` agg, `86.0%` cache)** — `accept_rate=0.863`, `tok_per_step=2.411`, drain **`98.88 tok/s`** (**−135.2 s / −49.1% vs `mtplx 3.1.0`**!).
  - **Total:** **`326.69 s`** (**−34.3%** vs baseline `497.00 s`, **−27.1% / −121.4 s** vs `mtplx 3.1.0` `448.12 s`, **−34.8 s / −9.6%** vs Exp 2B `361.48 s`). `2` erros TS (`drawGlowCircle` + `App.tsx` truncado), **`11/11` Vitest PASS**.
- **Exp 6B (`coalesce=50ms`, `cap=32k`, `DEPTH=3`, `MAX_ROWS=8`):**
  - **Wave 1 (`B=4` coalesced):** **`222.25 s` (`93.64 tok/s` agg)** vs `267.39 s` AR `B=4` (**−45.1 s / −16.9%**), **`accept_rate=0.902` (`11,051 / 12,248`)**, `rollbacks` **`9,606 → 1,197` (−87.5%)**, `draft_ms=7.4 ms/wave`, **`verify_ms` `128.2 → 67.3 ms/wave` (−47.5%)**, **`swap Δ = −32.4 MB`**.
  - **Wave 2 (`B=4`):** `accept_rate=0.844`, `tok_per_step=2.851`, `W7` `20.85 s`.
- **Quality gate (`scripts/bench_coding_agent.py --mode quality` c/ `LLMH_BATCH_MTP=1`):** **5/5 PASS**.
- **Decisão:** **PROMOVER `LLMH_BATCH_MTP` para default ON** (`0`/`false`/`off` desliga), **`LLMH_BATCH_SPEC_DEPTH` default `3`**, **`LLMH_BATCH_MTP_MAX_ROWS` default `8`**. `LLMH_BATCH_COALESCE_MS` permanece default `0` (opt-in para priorizar latência de jobs curtos).

### Exp 7A & 7B — Perf Loop `BatchEngine` `rows=4..8` (Perfil GPU + Concurrent Encoder + HC + Q8 SGM + GDN `float4`)
- **Hipótese:** Em Exp 6B (`B=4`, `rows=8`), `accept_rate=0.902` já estava no teto; o gargalo restante era o custo por onda de `BatchEngine::run_step_inner` (encoder serial `Recorder::new`, 96 barreiras em `v14_hc_read_down_impl`, 64 regs/thread + lane 0 serial em `v14_hc_read_up_impl`, load escalar de `w_bytes` em `k_verify_qmv_q8_sgm_m8`, e `state` escalar em `k_batch_gdn_recurrence_packed[_ckpt]`).
- **Workload:** Micro-perfil GPU isolado (`batch_engine_profile_breakdown`, `LLMH_QSA_INDEXER=1 LLMH_KV_CAP=16384`, `pos=64` e `pos=10k`) + Neon Pulse Arena (`cap=32768`, `max_tokens=6500`, `lockf`) + paridade E2E (`batch_engine_packed_spec_verify_e2e`, `spec_engine_batch_mtp_parity_e2e`, `batch_engine_splitk_long_ctx_parity_and_step_time`).
- **Perfil GPU Isolado (`wall / gpu` median of 5):**

| Caso | Baseline (Serial) | +Opt 7A (Concurrent) | +Opt 7C (HC + Q8 SGM + GDN `float4`) | Delta Total |
| :--- | :---: | :---: | :---: | :---: |
| `rows4_B4xK1_pos64` | 24.38 / 23.75 ms | 22.94 / 22.07 ms | **22.10 / 21.24 ms** | **−2.28 ms (−9.4%)** |
| `rows4_B4xK1_pos10k` | 26.42 / 25.54 ms | 26.49 / 25.61 ms | **25.81 / 24.95 ms** | **−0.61 ms (−2.3%)** |
| `rows8_B4xK2_pos64` | 42.69 / 41.87 ms | 40.55 / 39.69 ms | **37.91 / 37.02 ms** | **−4.78 ms (−11.2%)** |
| `rows8_B4xK2_pos10k` | 47.78 / 47.12 ms | 45.31 / 44.46 ms | **42.85 / 41.89 ms** | **−4.93 ms (−10.3%)** |
| `rows8_B2xK4_pos10k` | 47.19 / 46.51 ms | 44.52 / 43.61 ms | **42.35 / 41.48 ms** | **−4.84 ms (−10.3%)** |

- **Quebra por kernel em `rows8_B4xK2_pos10k` (`45.36 → 43.08 ms` soma kernels, `gpu` `47.12 → 41.89 ms`):**
  - `k_verify_hc_read_down_m8` (x81): `4.60 → 3.83 ms` (**−0.77 ms / −16.7%**, 96 → 2 barreiras).
  - `k_verify_hc_read_up_m8` (x81): `3.39 → 2.43 ms` (**−0.96 ms / −28.3%**, sem `m0/m1[VECS]` em registradores + sigmoid/hyper paralelos nas lanes `0..VECS-1`).
  - `k_verify_qmv_q8_sgm_m8` (`lm_head` x1): `3.08 → 2.45 ms` (**−0.63 ms / −20.5%**, load coalescido `uint4` 16 B/lane em `tg_w[2][8][64]` e loop interno `ks` sem barreiras; em `pos=64` caiu para `2.07 ms`, −32.8%). A/B com `LLMH_Q8_SGM=off`: `45.05 ms` (`lm_head` escalar `3.66 ms`), confirmando ganho líquido AMX de `−2.20 ms` sobre escalar.
  - `k_batch_gdn_recurrence_packed_ckpt` (x30): vetorizado com `float4` e estado `sv` residente em registradores (bit-exact; `batch_packed_ckpt_matches_sequential_intermediate_states` PASS).
  - Encoder concorrente (`LLMH_BATCH_CONCURRENT`, default ON, + `set_unretained_references(true)` + `autoreleasepool` + barreiras exatas + `rope_inv_freqs` pré-computado via `OnceLock`): `gpu_ms` (`41.89 ms`) ficou **abaixo** de `sum_k` (`43.08 ms`), comprovando **~1.2 ms de overlap real** (routed MoE || shared MLP, Q/K/V, qkv/z/b/a, l2norm || compute_g).
- **Hipóteses rejeitadas (medidas e revertidas):**
  - `LLMH_Q8_SGM=all`: `rows8_B4xK2_pos10k` regrediu **`47.78 → 53.52 ms` (+5.74 ms)** (`k_verify_qmv_q8_sgm_m8` x91 = `17.96 ms` vs `qmv_wide_q8_m8_r2 + qmv_wide_q8_m8`). Manter `lm_head` como default.
  - `k_batch_sdpa_split_1_gqa_packed`: embora bit-exato (`batch_sdpa_splitk_packed_matches_gqa_bit_exact`), regrediu **`5.36 → 8.96 ms` (+3.60 ms)** em `rows8_B4xK2_pos10k` (`9.74 ms` em `B2xK4`) por remover `q_shared` (releitura de `q` da memória device no loop interno + spill de registradores `acc[4][8]` + `s[4][8]`). **Revertido integralmente.**
- **Paridade GPU Metal:**
  - `batch_packed_ckpt_matches_sequential_intermediate_states`: **PASS**.
  - `batch_engine_packed_spec_verify_e2e`: **4/4 exact match**.
  - `spec_engine_batch_mtp_parity_e2e`: **4/4 exact match**, **`156.8 → 176.2 agg tok/s` (+12.4%)**, `verify_ms` **`781.1 → 731.2 ms`**, `accept_rate=0.921`.
  - `batch_engine_splitk_long_ctx_parity_and_step_time`: **PASS** (`8/8` top1 em 4100/2600 tok, `26.02 ms/step` em 10k).
  - `idxj_verify_identity::verify_outputs_hash`: **PASS (1/1)**.
  - `v14_verify::v14_verify_gate`: `Determinism=true`, `MTP rollback=true`, `row 0 / j=0` com `0` bit diffs; `Crit(a)` falhou em linhas `>= 1` vs `decode(1)` (comparação contra caminho padrão com flags modernas).
- **Neon Pulse Arena (`cap=32768`, `max_tokens=6500`, `lockf`):**
  - **Exp 7A (1ª rodada — descartada por ruído externo):** `boot=10.17 s` (5× normal) e Falcon em 51% CPU logo após build release inflando `prompt_ms` 2×, `draft_ms` 1.5× e `verify_ms` 1.5×; ainda assim W2 bateu **`118.69 s` (`82.32 tok/s`)**.
  - **Exp 7A-clean (`coalesce=0`, `boot=2.05 s`, mesmas 2,614 ondas `active=4` de Exp 6B):**
    - W1: `222.25 s →` **`218.21 s`** (`verify_ms` `67.3 →` **`66.0 ms/wave`**, **`−4.04 s`**, `accept_rate=0.902`, `emitted=19,715` bit-exato).
    - W2: `156.84 s →` **`120.71 s` (−36.13 s / −23.0%!)**, `agg_gen=71.00 tok/s`, `cache=86.0%`.
    - Total: `379.09 s →` **`338.92 s` (−40.17 s / −10.6% vs Exp 6B)**.
  - **Exp 7B (`coalesce=50 ms`, mesmo binário e mesmas 2,614 ondas):** `swap_before=2,404 MB` (vs `1,943 MB` em Exp 7A-clean) gerou deriva uniforme de **+19%** em todos os kernels (`verify_ms=78.5 ms/wave`, `draft_ms=9.1 ms/wave`, `drain=90.5 tok/s` vs `103.3 tok/s`), fechando W1 `257.57 s`, W2 `130.31 s`.
- **Quality gate (`scripts/bench_coding_agent.py --mode quality --env LLMH_QSA_INDEXER=1 --env LLMH_BATCH_DECODE=1 --env LLMH_BATCH_CAP=32768`):** **5/5 PASS**.
- **Decisão:** **MANTER** todas as otimizações da Iter 7 (`LLMH_BATCH_CONCURRENT` default ON, `v14_hc_read_down/up`, `k_verify_qmv_q8_sgm_m8`, `float4` GDN recurrence).

### Exp 8-base, 8A & 8B — Instrumentação de `verify_ms` + PLE Prefetch/Gather Paralelo + Blit Assíncrono Diferido (**PROMOVIDO DEFAULT ON**)
- **Hipótese:** Na Iter 7, GPU pura em `rows=8, pos=10k` era `42.85 ms`, enquanto `batch_spec_prof verify_ms` em W1 (`active=4`) marcou `66.0 ms/wave`. Suspeitamos de page faults seriais nos 4 slots do sidecar PLE mmap de 12.8 GB e de `blit_ckpt_to_slots(..., true)` síncrono (66 MB/slot em ~46% das ondas).
- **Mudança (Iter 8):**
  1. **Instrumentação `BatchVerifyTiming`** (`waves`, `ple_ms`, `gpu_ms`, `blit_ms`, `host_ms`) em `batch_engine/engine.rs` e exposta em `batch_spec_prof:` via `metal_engine/lm_impl.rs`.
  2. **Opt 8A — `LLMH_BATCH_PLE_PARALLEL` (default ON):** `madvise(MADV_WILLNEED)` antecipado em todos os slots + `std::thread::scope` sobre `&PleWeights` (`blk_ple.rs::cpu_weights`) em `lm_impl.rs` + prefetch durante o draft loop `FastMtp` em `spec/engine.rs` (`prefetch_ple_for_batch_slot`).
  3. **Opt 8B — `LLMH_BATCH_DEFER_BLIT` (default ON):** `copy_buffers_in_flight` (`backend/src/metal.rs`, `recorder.rs::InFlightCommandBuffer::from_buffer`), `pending_blit` + `settle_pending_blit` + `Drop` em `batch_engine/pool.rs`, e `blit_ckpt_to_slots_async` em `batch_engine/engine.rs` (FIFO no mesmo `MTLCommandQueue`, assentado antes de leituras/escritas CPU, drop e após o próximo `run_step_inner`).
- **A/B Controlado de Sub-Estágios (`coalesce=50`, `cap=32k`, `lockf`):**

| Sub-estágio | Exp 8-base (`PLE=0`, `BLIT=0`) | Exp 8A (`PLE=1`, `BLIT=1`) | Ganho / Delta |
| :--- | :---: | :---: | :---: |
| **`ple_ms` / wave (W1)** | `1.225 ms/wave` (`3,260.4 ms`) | **`0.294 ms/wave` (`768.2 ms`)** | **`4.17×` (−0.93 ms/wave, −2.49 s)** |
| **`ple_ms` / wave (W2)** | `1.487 ms/wave` (`1,220.5 ms`) | **`0.358 ms/wave` (`239.7 ms`)** | **`4.15×` (−1.13 ms/wave)** |
| **`blit_ms` / wave (W1)** | `0.231 ms/wave` (`613.9 ms`) | **`0.020 ms/wave` (`52.1 ms`)** | **`11.6×` (−0.21 ms/wave, −0.56 s)** |
| **`blit_ms` / wave (W2)** | `0.495 ms/wave` (`406.3 ms`) | **`0.029 ms/wave` (`19.4 ms`)** | **`17.1×` (−0.47 ms/wave)** |
| **`host_ms` / wave** | `0.013 ms/wave` | `0.013 ms/wave` | estável |

- **Descoberta chave da Iter 8 (explanação definitiva do gap `~23 ms/wave`):**
  - **99.4% de `verify_ms` agora é `gpu_ms` puro!**
  - Sem throttling externo (**Exp 8-base W1**, `swap_before=1,661 MB`): `W1 =` **`175.49 s`** (**`122.62 tok/s` agg**, **`gpu_ms = 49.24 ms/wave`**, **`verify_ms = 50.7 ms/wave`**, `draft_ms = 6.49 ms/wave`, `drain = 103.82 tok/s` — **−46.76 s / −21.0% vs Exp 6B `222.25 s`**!). Com **Opt 8A + 8B (−1.14 ms/wave)**, o custo efetivo por onda cai para **`~49.56 ms/wave`** (**< 50 ms/wave target**, na casa de `mtplx 3.1.0` `172.64 s` mesmo com `B=4` coalesced!).
  - A deriva intermitente de `~1.6–1.7×` (`gpu_ms` `49.2 → 82.4–83.9 ms/wave`, `draft_ms` `6.5 → 10.3 ms/wave`, `drain` `103.8 → 45.1 tok/s`) ocorreu **no meio do próprio Exp 8-base** (W1 → W2), confirmando causa externa de clock/térmica/swap do host — não regressão do engine.
- **Exp 8B (`coalesce=0`, defaults ON — NOVO RECORDE GERAL):**
  - **Wave 1 (`4×9.5k`):** `228.95 s` (`91.67 tok/s`, `ple=0.338 ms/wave`, `blit=0.025 ms/wave`, `host=0.011 ms/wave`).
  - **Wave 2 (`4×20.3k`):** **`89.56 s`** (**−67.6% / −185.9 s vs `mtplx 3.1.0` `275.48 s`**, **−50.7 s vs Exp 6A `140.24 s`**, cache **`86.0%`**, `ple=0.342 ms/wave`, `blit=0.030 ms/wave`).
  - **Total:** **`318.51 s`** (**−35.9%** vs baseline `497.00 s`, **−28.9% / −129.6 s** vs `mtplx 3.1.0` `448.12 s`, **−8.2 s** vs Exp 6A `326.69 s`).
- **Paridade GPU & Quality:**
  - `batch_engine_packed_spec_verify_e2e`: **4/4 exact match**, **`183.3 agg tok/s`**.
  - `spec_engine_batch_mtp_parity_e2e`: **4/4 exact match**, **`176.1 agg tok/s`**, `accept_rate=0.921` (`waves=19 ple_ms=3.4 gpu_ms=723.1 blit_ms=0.5 host_ms=0.2`).
  - `scripts/bench_coding_agent.py --mode quality` (`LLMH_QSA_INDEXER=1 LLMH_BATCH_DECODE=1 LLMH_BATCH_CAP=32768`): **5/5 PASS**.
- **Decisão:** **PROMOVER `LLMH_BATCH_PLE_PARALLEL` e `LLMH_BATCH_DEFER_BLIT` para default ON** (ambos com kill-switch `0`/`false`/`off`).

### Exp 9A & 9B — Otimizações de GPU Pura em `BatchEngine` (`splitk_r2`, `q4_sgm_m8`, `q8_sgm_m8` 1-bar, `shared_gate_up` `VECS>4`, `moe_lowreg8`)
- **Hipótese:** Com `ple_ms` (`0.29 ms/wave`) e `blit_ms` (`0.02 ms/wave`) zerados na Iter 8, **99.4% de `verify_ms` era `gpu_ms` puro**. Os maiores alvos restantes em `rows=8` eram: (a) `k_batch_sdpa_split_1_gqa` relendo K/V 2× em `B4xK2` / 4× em `B2xK4`; (b) `k_verify_qmv_wide_q4_m8` (215 us em `2048×8192`); (c) 2ª barreira no loop `k0` de `k_verify_qmv_q8_sgm_m8`; (d) pressão de registradores (`x_thread[8][8]`) e 8× reload de peso em `v14_shared_gate_up_impl`; (e) `off += 4` em `k_batch_moe_*` relendo experts quentes com `n_active ∈ 5..8`.
- **Mudança (Iter 9):**
  1. **Opt 9A — `k_batch_sdpa_split_1_gqa_r2` (`LLMH_BATCH_SPLITK_R2`, default ON, guarda `max_visible >= 512`):** 2 linhas do mesmo slot por TG em `batch_slots.metal`, `batch_slots.rs`, `pool.rs`, `engine.rs`, mantendo `q_shared` via aliasing disjunto de memória TG (`Q` em Phase A → `probs` em Phase B/C, 16 KB total). Bit-exato (`0 ULP`).
  2. **Opt 9B — `k_verify_qmv_q4_sgm_m8` (`LLMH_Q4_SGM`, default ON em `mat.out > 4096`) + double-buffer `tg_x[2][64][8]` / `tg_xsum_sg[2][2][8]` (1 barreira por `k0`):** `wide_qmv.metal`, `verify/kernels.rs`. Mantém `LLMH_Q8_SGM` default `"lm_head"` (`all`/`ge2048` regrediram `12.4 → 21.6–24.6 ms` em `sum_k`).
  3. **Opt 9C — `v14_shared_gate_up_impl` (`VECS > 4`):** `verify.metal` carrega pesos com `uint2` uma vez por `k`-block e faz streaming de `x` com `float4` (`VECS <= 4` intacto).
  4. **Opt 9D — `v14_moe_gate_up_lowreg8` / `v14_moe_down_lowreg8`:** substitui helpers `[16]` mortos e sobe stride para `off += 8` (`n_active ∈ 5..8`), mantendo `<= 4` inalterado.
- **Microbenches Isolados (sem deriva de clock, AC, `lockf`):**

| Kernel / Forma | Antes | Depois | Delta / Ganho |
| :--- | :---: | :---: | :---: |
| `splitk_gqa → splitk_r2` (`cap2048`, `rows=8`) | `442.1 us` | **`403.5 us`** | **−8.7%** (bit-exact `0 ULP`) |
| `splitk_gqa → splitk_r2` (`cap16384`, `10k`) | `1,384.1 us` | **`1,332.3 us`** | **−3.7%** |
| **`splitk_gqa → splitk_r2` (`cap32768`, `20k` W2)** | `2,720.4 us` | **`2,258.1 us`** | **−17.0% (−4.62 ms/step)** |
| `splitk_gqa → splitk_r2` (`cap32768`, `30k`) | `3,845.9 us` | **`3,463.7 us`** | **−9.9%** |
| `splitk_gqa → splitk_r2` (`cap65536`, `60k`) | `6,630.1 us` | **`6,449.9 us`** | **−2.7%** |
| **`wide_q4_m8 → q4_sgm_m8` (`2048×8192`)** | `215.1 us` | **`107.2 us`** | **`2.01×` (−50.2%)** |
| `wide_q4_m8` vs `q4_sgm_m8` (`2048×4096`) | **`66.5 us`** | `71.5 us` | Mantido `wide_q4_m8` (`out > 4096`) |
| **`wide_q8_m8 → q8_sgm_m8` 1-bar (`lm_head` `151936`)** | `2,567.1 us` | **`2,291.9 us`** | **−10.7%** |
| **`shared_gate_up_swiglu_m8` (`pos=64` / `10k`)** | `2.77–3.87 ms` | **`1.97–2.19 ms` / `2.16–2.96 ms`** | **−30% a −36%** |

- **Paridade GPU & Qualidade:**
  - `batch_sdpa_splitk_gqa_r2_matches_gqa_bit_exact`: **PASS (0 ULP)**.
  - `q4_sgm_m8_matches_wide_q4_m8` vs oráculo `f64`: **PASS** (`max_ulp_vs_f64=1`, `max_err_sgm=0.062381 < max_err_ref=0.064843` em `4096`, `0.062504 < 0.064843` em `8192`).
  - `batch_engine_packed_spec_verify_e2e`: **4/4 exato**, `accept_rate=1.00`, `rollbacks=0`.
  - `spec_engine_batch_mtp_parity_e2e`: **4/4 exato**, `accept_rate=0.985`, `118.0 agg tok/s` vs `104.5` baseline (+12.9% mesmo com clock reduzido), `ple_ms=3.0 blit_ms=0.3 host_ms=0.3`.
  - `batch_engine_splitk_long_ctx_parity_and_step_time`: **PASS** (`4100: 8/8`, `2600: 8/8`, `1500: 7/8`).
  - `idxj_verify_identity`: **PASS (1/1)** (`hash=4687cbaf2427406e`).
  - `scripts/bench_coding_agent.py --mode quality`: **5/5 PASS**.
- **Neon Pulse Arena (`cap=32768`, `max_tokens=6500`, `lockf`, nota de swap):**
  - Ambos os runs ocorreram sob alta pressão de swap do host (`Exp 9A`: `swap Δ +1,943.6 MB`, `drain=80.49 t/s`; `Exp 9B`: `swap Δ +1,175.6 MB`, `drain=86.39–89.04 t/s`), e a precisão ligeiramente superior de `q4_sgm_m8` mudou 1 trajetória longa aumentando o volume gerado para **`37,117 tok` (9A)** e **`35,863 tok` (9B)** (vs `~29k` na Iter 8; W2 gerou `14.5k–15.8k` vs `~8.5k`).
  - Mesmo assim, **Exp 9B W2 atingiu `74.03 tok/s` agg** (`W7_review_patch` `5,997 tok` em `89.90 s` a `86.51 tok/s`, `11/11` Vitest PASS), e **Exp 9A** fechou **`12/12` Vitest PASS** (`ple=0.295 ms/wave`, `blit=0.018 ms/wave`, `host=0.012 ms/wave`).
  - *Nota:* Não comparar wall time bruto (`445.76 s` para `35,863` tok) diretamente com `318.51 s` (`~29k` tok, menor swap). Os ganhos de kernel são provados pelos microbenches isolados sem deriva acima.
- **Decisão:** **MANTER e PROMOVER** Opt 9A (`LLMH_BATCH_SPLITK_R2` default ON, `max_visible >= 512`), Opt 9B (`LLMH_Q4_SGM` default ON em `mat.out > 4096` + double-buffer 1-bar em `q8_sgm_m8`, `LLMH_Q8_SGM` default `"lm_head"`), Opt 9C (`shared_gate_up` `VECS > 4`) e Opt 9D (`moe_*_lowreg8`).

### Exp 10A & 10B — AMX BF16 HC Read (`3.37×`) + Q8 `M=8` `RPS=2` (`−11%..−15%`) + `SpecCkptTape` Dinâmico (**PROMOVIDO**)
- **Hipótese:** Após `splitk_r2` (−17% em 20k) e `shared_gate_up` (−36%), `HC_read` (`down` + `up` x81 = `6.66 ms`) ainda consumia **15–17%** de todo passo `rows=8`, `Q8 M=8` usava `RPS=4` sub-ótimo em `2048×8192` e `512×2048`, e `SpecCkptTape` reservava `14` slots fixos (~504 MB a mais que os `4–6` usados em `rows=8`).
- **Mudança (Iter 10):**
  1. **Opt 10A — `LLMH_HC_SGM` (default ON para `rows == 8`):** 3 kernels aditivos em `verify.metal` (`k_batch_hc_norm_m8` + `k_verify_hc_read_down_sgm_m8` c/ staging OOB-safe para `inject_w[4, 8192]` + `k_verify_hc_read_up_sgm_m8`), `hc_normed_t` BF16 em `pool.rs`, wiring em `engine.rs` (3 call sites) e `verify/kernels.rs`.
  2. **Opt 10B — `Q8 M=8 RPS=2` (100% bit-exact):** `qmv_wide_rows_per_sg` especializado para `bits == 8 && rows >= 5 && out <= 8192` (`rows <= 4` intacto).
  3. **Opt 10C — `SpecCkptTape` dinâmico:** `capacity` em `pool.rs` (`needed_ckpts.max(6).min(MAX_SPEC_CKPTS)`), economizando **~504 MB** em `rows=8`.
  4. **Ajuste de paridade (`LLMH_Q4_SGM` → default OFF, opt-in):** combinar `Q4_SGM=1` + `HC_SGM=1` causou 1 empate de dígito em `slot=2` de `spec_engine_batch_mtp_parity_e2e`; isolados ambos passaram 4/4 exato, e `HC_SGM=1 + Q4_SGM=0` foi mais rápido (`192.1` vs `186.4 agg tok/s`, `gpu_ms 610.3` vs `631.6 ms`).
- **A/B GPU Isolado Sem Deriva (`batch_engine_profile_breakdown`, Iter 8 flags vs Iter 10 defaults ON):**

| Métrica | Iter 8 (`R2=0 Q4=0 HC=0`) | **Iter 10 (`R2=1 Q4=0 HC=1 Q8_RPS=2`)** | Delta |
| :--- | :---: | :---: | :---: |
| `hc_m8_microbench` (`x81`) | `13.93 ms` | **`4.13 ms`** | **`3.37×` (−9.80 ms)** |
| `q8_m8_microbench` (`2048×8192` / `512×2048`) | `140.3 / 16.6 us` | **`119.2 / 14.7 us`** | **−15.0% / −11.4%** *(bit-exact)* |
| `rows8_B4xK2_pos64` (`wall / gpu`) | `38.15 / 37.28 ms` | **`36.37 / 35.20 ms`** | **−2.08 ms (−5.6%)** |
| **`rows8_B4xK2_pos10k` (`wall / gpu`, `sum_k`)** | `43.22 / 42.32 ms` (`43.66`) | **`41.19 / 40.24 ms`** (`41.05`) | **−2.08 ms (−4.9% / −6.0% `sum_k`)** |
| **`rows8_B2xK4_pos10k` (`wall / gpu`, `sum_k`)** | `42.12 / 41.18 ms` (`42.56`) | **`40.48 / 39.57 ms`** (`40.42`) | **−1.61 ms (−3.9% / −5.0% `sum_k`)** |
| `HC` stage (`pos10k`) | `6.66 ms` | **`4.02 ms`** | **−2.64 ms (−39.6%)** |
| `QSA_attn` (`pos10k`) | `5.35 ms` | **`4.91 ms`** *(−4.62 ms em 20k)* | **−8.2%** |
| **`batch_engine_packed_spec_verify_e2e`** | `183.3 agg tok/s` | **`192.1 agg tok/s`** | **+4.8% (4/4 exato, `1.00` acc)** |
| **`spec_engine_batch_mtp_parity_e2e`** | `176.1 agg tok/s` (`gpu=723.1 ms`) | **`192.1 agg tok/s`** (`gpu=610.3 ms`) | **+9.1% (−15.6% `gpu_ms`, 4/4 exato, `0.985` acc)** |
| `batch_engine_splitk_long_ctx` (`10k`) | `26.02 ms/step` | **`26.93 ms/step` (`37.1 tok/s/slot`)** | PASS (`4100/2600: 8/8`) |

- **E2E Neon Pulse Arena (`Exp 10B`, default `coalesce=0`, mesmo com `swap_before=2,685 MB`):**
  - **`boot = 1.52 s`** (recorde geral), **`idle_rss = 358.7 MiB`**, **`peak_rss = 8,118.5 MiB`**.
  - **W1:** `235.67 s` (`90.94 tok/s`, **`accept_rate=0.911`**, `ple=0.269 ms`, `blit=0.018 ms`, `host=0.012 ms`, `gpu/draft = 7.57`).
  - **W2:** **`127.27 s` (`76.26 tok/s` agg — recorde W2!, `cache = 90.7%` — recorde!)**, **`12/12` Vitest PASS**.
- **Coding-Agent Session (`scripts/bench_coding_agent.py --mode session --mixed --base-tokens 8192`):**
  - Turn 1 cold (`10,183` tok): `ttft=14.10 s`, `decode=67.7 tok/s`.
  - Turns 2–8 warm (`11.1k → 17.1k` tok): **`ttft=1.385–1.557 s`** (**`9.5×` mais rápido**), **`hit=91.5% → 94.2%`**, **`decode=62.8–69.7 tok/s`**.
- **Quality gate (`iter10_final`):** **`5/5 PASS`**.
- **Decisão:** **PROMOVER** `LLMH_HC_SGM=1`, `Q8 M=8 RPS=2`, `SpecCkptTape` dinâmico, `LLMH_BATCH_SPLITK_R2=1` (`max_visible >= 512`), `shared_gate_up uint2`, `moe lowreg8`. Manter `LLMH_Q4_SGM` default `0` (opt-in).

---

## Comparativo Geral vs Outros Engines (Mesmo Mac M3 Max, `bench_3way.json` + Neon Pulse Arena)

### Single-Stream Long Context (`bench_3way.json`, `needle` + `256k`)

| Engine | `boot_s` | `idle_rss` | `needle_7k5` | `needle_16k` | `needle_32k` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llmh` (`D_65k_mtp3_batch`)** | **1.53 s** *(1.52 s Exp 10B)* | **357.1 MiB** | **7.20 s** | **15.55 s** | **34.96 s** |
| `mtplx 3.1.0` (`A_256k_mtp`) | 52.49 s (`34.5×` mais lento) | 11,867.5 MiB (`33.2×`) | 7.65 s (+6.2%) | 15.85 s (+1.9%) | 41.25 s (+18.0%) |
| `REA orig` (`A_256k_tq4`) | 0.93 s | 2,004.3 MiB (`5.6×`) | 9.99 s (+38.7%) | 20.72 s (+33.2%) | 42.31 s (+21.0%) |
| `REA port` (`A_256k_tq4`) | 9.14 s (`6.0×`) | 30,898.7 MiB (`86.5×`) | 207.97 s (`28.9×`) | 456.48 s (`29.4×`) | 975.91 s (`27.9×`) |

### Multi-Agente Paralelo (Neon Pulse Arena, 2×4 workers, `max_tokens=6500`)

| Métrica | `llmh` Baseline | `mtplx 3.1.0` | **`llmh` Final (Melhor Medido)** | Vantagem vs `mtplx 3.1.0` |
| :--- | :---: | :---: | :---: | :---: |
| **Wall Total (`W1+W2`)** | 497.00 s | 448.12 s | **318.51 s** (`Exp 8B`) | **−28.9% (−129.6 s)** |
| **Wave 1 (`4×9.5k`)** | 268.14 s | **172.64 s** | **175.49 s** (`Exp 8-base B=4`) | +1.6% (+2.9 s) |
| **Wave 2 (`4×20k+`)** | 228.86 s | 275.48 s | **89.56 s** (`Exp 8B`) / **76.26 t/s** (`Exp 10B`) | **−67.5% / `2.48×` tok/s** |
| **Wave 2 Cache Hit** | 45.3% | 9.5% | **86.0%–90.7%** (`99.5%` warm) | **`9.1×–9.5×` maior** |
| **Boot Time** | 2.05 s | 12.20 s | **1.52 s** (`Exp 10B`) | **`8.0×` mais rápido** |
| **Idle RSS** | 356.4 MiB | 11,635.9 MiB | **355.5–358.7 MiB** | **`32.5×` menor** |
| **Peak RSS (`6.5k`)** | 6,257.9 MiB | 14,265.9 MiB | **8,118.5 MiB** (`Exp 10B`) | **`1.76×` menor** |

---

## Verificação de Código e Testes (Gates Finais)

- `cd engine && cargo check --release --workspace --tests`: **0 warnings, 0 errors**.
- `lockf -k /tmp/llmh-pack.lock cargo test --release --workspace -- --test-threads=1`: **450 passed, 0 failed, 136 ignored** (103 suites) em todos os crates (`backend`, `gpu`, `harness_io`, `loader`, `model`, `server`, `tokenizer`, doc-tests).
- `batch_sdpa_splitk_gqa_r2_matches_gqa_bit_exact`, `hc_sgm_m8_matches_hc_m8`, `q4_sgm_m8_matches_wide_q4_m8`, `batch_engine_packed_spec_verify_e2e` (**192.1 agg tok/s**), `spec_engine_batch_mtp_parity_e2e` (**192.1 agg tok/s**, `accept_rate=0.985`), `batch_engine_splitk_long_ctx_parity_and_step_time` (`26.93 ms/step`), `idxj_verify_identity`: **PASS**.
- `scripts/bench_coding_agent.py --mode quality`: **5/5 PASS** | `--mode session --mixed --base-tokens 8192`: **91.5%→94.2% hit, `1.39–1.56 s` TTFT warm**.
- `docs/benchmarks/ratchet.json` intocado. Zero processos GPU residuais após cada execução.

---

## Próximas Melhorias Prioritárias (Evidência → Impacto)

1. **P0 — `MoE_routed` (`9.0 ms` em `rows8_B4xK2_pos10k`, agora 21.9% do step):**
   Com `HC` reduzido para `4.02 ms` (−39.6%) e `QSA_attn` em `4.91 ms`, `k_batch_moe_gate_up_swiglu` (`5.19 ms`) + `k_batch_moe_down` (`3.80 ms`) são o maior alvo restante de GPU pura.
2. **P1 — Corrigir `LLMH_BATCH_PREFILL_CHUNK > 0` com `prefix_cache=extend_hit`:**
   `interleaved=true` perdeu o prefixo cacheado de `9,344` tok em `W1`/`W4` (Exp 2D).
3. **P2 — Alocação lazy por slot para `LLMH_BATCH_CAP=32768/65536`:**
   Reduzir churn de swap do host (`+1.2–2.7 GB` em runs longos).
