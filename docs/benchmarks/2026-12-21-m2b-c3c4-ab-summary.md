# M2b ciclo 3 — A/B 4x8192 + sessão real (2026-12-21)

## Contexto
- Binário: rebuildado com fixes do ciclo 2b (watermark spill seguro, default-off) + parser SSE.
- Serve: 1 processo :8011, AC, lockf, qwen4, `LLMH_BATCH_DECODE=1`, fila drenada.
- Guard: `scripts/bench_real_batch.py` (lockf, recusa fila suja/swap>90%).

## A) Baseline (flags default, max_slots=8, admit_swap=0)
- cmd: `python3 scripts/bench_real_batch.py --base-url http://127.0.0.1:8011 --model qwen4 --concurrency 4 --sizes 8192 --max-tokens 64 --timeout 600 --out docs/benchmarks/2026-12-21-m2b-c3-4x8192-default.json`
- Resultado: **ok=4/4**, wall=41.90s, TTFT avg/max=25.47/41.17s (staircase 9.9/20.3/30.5/41.2s), decode avg=92.76 tok/s/req, swap_after=2792MB (delta -16MB), **zero_tok_delta=2**, last_zero_tok_wave_wall_ms=20884ms.
- Followup: ok, ttft=6.58s, cached_tokens=1536.

## B) A/B `LLMH_MAX_BATCH_SLOTS=2` (admit swap=0)
- cmd: mesmo, `--out docs/benchmarks/2026-12-21-m2b-c4-4x8192-maxslots2.json`
- Resultado: **ok=4/4**, wall=39.80s (-5.0%), TTFT avg/max=24.51/39.17s (9.4/20.0/29.5/39.2s), decode avg=102.49 tok/s/req (+10.5%), swap_after=2536MB, **zero_tok_delta=2**, last_zero_tok_wave_wall_ms=19169ms.
- Followup: ok, ttft=6.24s, cached_tokens=1536.

## Delta (B vs A)
- wall: 41.90s -> 39.80s (**-5.0%**, melhor)
- TTFT max: 41.17s -> 39.17s (**-4.9%**)
- decode avg: 92.76 -> 102.49 tok/s (**+10.5%**)
- zero-tok waves: 2 -> 2 (**sem melhora**)
- swap: 2792MB -> 2536MB (melhor)
- funcional: 4/4 em ambos, sem OOM, sem fila presa.

## Sessão real (default flags)
- cmd: `python3 scripts/bench_coding_agent.py --label c2-default --mode session --mixed --base-tokens 8192`
- Resultado: 8 turnos, 1 cold + 7 warm. turn1 TTFT=19.97s decode=86.2 tok/s out=151. warm TTFT 1.41-1.95s, decode 76.4-87.3 tok/s, cache hit 0.918-0.940, cached_tokens 9990..15673. Sem erros.
- `/metrics` pós-sessão: queue_depth=0 active=0, swap 2862/4096MB, waves 0/0, cache ram_hits=7 disk_hits=0 spill=0 cache_mb=3376/6144 (55%).

## Decisão
- **NÃO promover `LLMH_MAX_BATCH_SLOTS=2`**: melhora pequena (wall -5%, decode +10%) mas **não elimina 0-tok waves** (2->2) nem o staircase de TTFT (prefill serial domina). Não atinge critério "sem 0-tok".
- **Manter default (max_slots=8)**. Flags permanecem disponíveis para A/B futuro.
- **Causa provável restante (hipótese):** 0-tok waves decorrem do caminho de prefill/admissão em batch (onda conta como 0-tok quando nenhum token gerado durante janela de prefill longo) + prefill serial por request gera staircase; não é resolvido por cap de slots. Precisa inspeção do batch_rt wave accounting / prefill chunking vs emissão de métricas.
- **Riscos:** swap probe None fail-open no backpressure; sem histerese; 32k session não testada neste ciclo (swap já ~70%).

## Próximos passos
1. Testar `LLMH_ADMIT_MAX_SWAP_MB=3000` sob carga que eleve swap (8k/16k) para validar backpressure.
2. Instrumentar/confirmar se "0-tok wave" é wave de prefill-only (contabilidade) vs stall real (olhar `last_wave_steps`/batch_toks por fase).
3. Sessão real 32k com monitoramento de swap/pressure.
4. Se 0-tok for contabilidade de prefill: separar métrica "prefill_wave" de "decode_zero_tok_wave".

## C) 3 runs pareados 4x8192 (default, binário instrumentado) — 2026-12-21
- cmd (x3): `python3 scripts/bench_real_batch.py --base-url http://127.0.0.1:8011 --model qwen4 --concurrency 4 --sizes 8192 --max-tokens 64 --timeout 600 --out docs/benchmarks/2026-12-21-m2b-c5-4x8192-r{1,2,3}.json`
- Resultados:
  - r1 cold: ok=4/4 wall=52.79s TTFT max=51.94s decode=82.23 tok/s swap=4923MB zero_tok_delta=1 wave{prefill_ms=38777 admitted=0 steps=0 toks=0 prefill_only=1}
  - r2 warm: ok=4/4 wall=3.81s  TTFT max=3.05s  decode=77.87 tok/s swap=4883MB zero_tok_delta=1 wave{prefill_ms=2382 admitted=0 steps=0 toks=0 prefill_only=1}
  - r3 warm: ok=4/4 wall=3.69s  TTFT max=2.94s  decode=77.51 tok/s swap=4875MB zero_tok_delta=1 wave{prefill_ms=2259 admitted=0 steps=0 toks=0 prefill_only=1}
- Interpretação: 0-tok é prefill-only/contabilidade (confirma juiz). r1 mostra staircase por prefill serial (~12.6/11.7/11.9s por request no log). r2/r3 warm excelentes (cache). Anomalia: `admitted=0` e `steps=0` mesmo com decode/spec_prof ocorrido -> contabilidade não cobre o caminho real (slice em andamento).

## D) Causa raiz real (ciclo 3b) — cap mismatch
- Com contabilidade corrigida (worker `ctx_0344ba72658e`): r1 4x8192 default mostrou `last_wave_legacy_toks=192 admitted=0 batch_toks=0 steps=0 prefill_only_total=0` (`docs/benchmarks/2026-12-21-m2b-c6-4x8192-acctfix.json`).
- Causa raiz: `prompt+max_tokens` 8k (8256) > `LLMH_BATCH_CAP` default 2048 (`batch_rt.rs`), então `admit_batch_slot` caía no fallback `run_job` (legacy seq) e retornava `RanLegacy`; o wave não admitia no batch (0 batch steps). Isso explica staircase TTFT (serial) e os "0-tok waves" anteriores.
- Tentativa H1b (levantar cap para 9216, max_slots=2): `BatchSlotPool` rejeita `cap_tokens > 2048` ("cap_tokens 9216 must be 1..=2048") — limite estrutural do pool (não só do env). Serve voltou a default.
- Fix aplicado: teto do env `LLMH_BATCH_CAP` elevado para 32768 (default segue 2048) em `batch_rt.rs` (safe flag), mas inútil até o pool aceitar.
- Decisão: **não promover**. Bom resultado atual = warm 4x8192 (3.7s, 4/4) e 4x2048 (7.99s, 4/4, 0-tok). Cold 8k staircase é consequência de serial fallback por limite do pool. Próximo passo real: aumentar `BatchSlotPool` cap com budget de memória (cap*slots) atrás de flag, depois A/B 4x8192 batch real.

## E) Slice 2a (kernel tiled) — EXPERIMENTO FALHOU (não promover)
- Mudança: `k_batch_sdpa_vector` (batch_slots.metal) reescrito para 3-pass recompute sem `scores[2048]`; `QSA_MAX_KEYS` 2048->16384; serve com `LLMH_BATCH_CAP=11000 LLMH_MAX_BATCH_SLOTS=2`.
- Resultado 4x8192 cold: **ok=4/4 RanLegacy=0 batch_toks=126 steps=63 admitted=2** (BATCH REAL ENGajou, cliff removido) MAS wall=92.88s (pior que 52.8s), TTFT 9.6/19.5/56.1/66.7, **decode=2.09 tok/s** (vs 82 tok/s baseline) — regressão catastrófica. swap +616MB.
- Causa: 3-pass recomputa K/V por token (3x bandwidth) em 8k contexto = muito lento.
- Decisão: **REVERTER kernel/host** (revertido). Manter apenas flags host seguras (batch_decode_cap ceiling 32768, `LLMH_BATCH_REJECT_OVER_CAP`). 
- Lição: para suportar >2048 sem regressão precisa kernel 1-pass online-softmax (rescale accumulator) ou fast-path original <=2048 + tiled path >2048. O fast-path preserva default.

## F) Slice 2a v2 (tiled online-softmax 1-pass) — remove cliff, mas regride warm/decode (não promover)
- Kernel: tiled online-softmax (tile=256, running m/l/acc, sem `scores[2048]`) em `k_batch_sdpa_vector` + `QSA_MAX_KEYS=16384` + cap=11000 max_slots=2.
- 3 runs 4x8192:
  - r1 cold: ok=4/4 wall=44.40s TTFT max=43.72s decode=56.68 tok/s legacy_toks=0 batch_toks=126 steps=63 (BATCH REAL, cliff removido)
  - r2 warm: ok=4/4 wall=5.66s TTFT max=4.99s decode=46.61 tok/s legacy_toks=0
  - r3 warm: ok=4/4 wall=5.11s TTFT max=4.44s decode=47.65 tok/s legacy_toks=0
- vs baseline legacy (cap=2048): cold wall -15.9% (44.4 vs 52.8) TTFT max -15.8% — abaixo da meta >=20%. Warm regride (5.1-5.7s vs 3.7-3.8s, decode 46-48 vs 77-82 tok/s, ~-40%). 
- Decisão: **NÃO PROMOVER** (regressão warm/decode). Cliff removível confirmado.
- Próximo: dual kernel/fast-path (original para <=2048, tiled para >2048) ou especialização por cap no pipeline; manter default intacto. Revertido para preservar default.
