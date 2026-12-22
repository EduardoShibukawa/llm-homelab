# Proposta — 8x8k trava (0-tok wave 181s, queue=10 active=0)

## Diagnóstico (leitura de `batch_rt.rs` + `engine_thread.rs`)

1. `engine_thread.rs:596-612` drena a fila num *coalescing burst* e monta `initial_jobs`
   com até `max_slots` (8) requests. Com 8 agentes chegando juntos, **os 8 viram `initial_jobs`**.
2. `batch_rt.rs:509-526`: o loop de `initial_jobs` **ignora o modo interleaved** — ele chama
   `admit_batch_slot` (prefill completo e bloqueante no trunk) para cada job, em série.
   O caminho chunked (`pending` / `AdmissionScheduler`) só é usado para jobs que chegam via
   `receiver.try_recv()` (`batch_rt.rs:573`). Ou seja: o burst de 8 nunca é interleaved.
3. `batch_rt.rs:289-291`: se `prompt + max_tokens > batch_cap` (default `LLMH_BATCH_CAP=2048`),
   `admit_batch_slot` cai em `run_job` — prefill+decode **serial, um por vez**, ainda bloqueante.
   Com prompt 8k isso sempre dispara.
4. Resultado: 8 prefills de 8k **sequenciais no trunk antes do primeiro token decode** →
   `total_batch_toks=0` → onda 0-tok. 4x8k = 4 prefills (~9,5s cada → 39,3s, sobrevive);
   8x8k = 8 prefills + churn de snapshot/KV → swap 6,1GB → prefill p95 135s → wave 181s,
   `active=0`, e os 10 restantes presos na fila (`queue=10`).

## Correção proposta (1 flag, ~15 linhas, sem mudar default)

**Flag:** `LLMH_BATCH_INITIAL_INTERLEAVED` (default `0` = comportamento atual).

**Local:** `engine/crates/server/src/batch_rt.rs:509-526` (loop `for job in initial_jobs`).

**Lógica:**
- Ler a flag uma vez no topo de `run_batch_wave` (junto de `PrefillBudget::from_env()`).
- No loop de `initial_jobs`: se a flag está ligada **e** `budget.is_interleaved()`, admitir
  bloqueante apenas o **primeiro** job bem-sucedido (a wave sempre começa com batch populado) e
  empurrar os demais para `pending.push_back(PendingAdmission::new(slot_id, job))`, reservando o
  slot e deixando o prefill avançar chunk a chunk via `AdmissionScheduler` já existente.
- Jobs fora de `batch_cap` (`prompt+max_tokens > batch_cap`) continuam no caminho legacy
  `run_job` — a flag não os alcança (escopo fechado).
- Telemetria: estender o `eprintln` de `wave_start` (`batch_rt.rs:529`) com
  `initial_blocking=1 initial_chunked=N` para o A/B ser verificável no log do `serve`.

**Por que resolve:** transforma 8 prefills de 8k bloqueantes e sequenciais em 1 bloqueante +
7 chunked intercalados com decode. O primeiro token sai após ~1 prefill em vez de 8, a onda
deixa de ser 0-tok, e o pico de KV/swap simultâneo cai (chunks de 256 tokens em vez de 8k).

**Risco / validação:** default off → sem regressão em 4x2k e 8x2k. A/B obrigatório:
`LLMH_BATCH_INITIAL_INTERLEAVED=1` vs `0` em 8x8k com `lockf`, medindo
`waves_zero_tok_total`, `last_zero_tok_wave_wall_ms`, `prefill_p95_ms`, `swap_used_mb` e
`ttft_admit_ms` (mode=interleaved). Promover só com delta medido e `gpu_oom_errors == 0`.
