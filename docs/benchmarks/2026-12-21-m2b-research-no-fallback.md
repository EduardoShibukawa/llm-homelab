# M2b — Pesquisa: remover o cliff/fallback 8k+ (2026-12-21)

Problema (medido): 4x8k cold => staircase 13.3–51.9s (wall 52.8s) porque 8256 > cap 2048 => `admit_batch_slot` cai em `run_job` legacy serial (`RanLegacy`). Warm 3.7s (prefix cache). Batch real não roda para 8k. Teto estrutural: `QSA_MAX_KEYS=2048` (pool/kernels).

## Onde nasce
- `engine/crates/server/src/batch_rt.rs:305-315` fork `over cap => run_job` (degradação silenciosa).
- `engine/crates/gpu/src/batch_engine/pool.rs:164-171` rejeita `cap_tokens > QSA_MAX_KEYS`.
- `engine/crates/gpu/src/batch_slots.rs:36` + `engine/crates/gpu/kernels/batch_slots.metal:37,247` + `engine/crates/gpu/kernels/k_attn.metal:56-61,374,850` teto 2048 (`scores[2048]`).
- `batch_decode_cap()` já aceita até 32768 (`batch_rt.rs:261-271`) — incongruente.
- Chunked prefill existe só no batch path (`PrefillBudget`/`LLMH_BATCH_PREFILL_CHUNK`).

## Opções (elegantes, removem cliff)

1. **Cap fim-a-fim budgetado por memória (não constante fixa)** — escolher cap por flag e validar `slots*bytes_por_token_por_slot <= budget_mb`; default 2048. Over-budget => backpressure/fila/429, NUNCA `run_job` serial para text. (remove cliff comportamental)
2. **Kernel QSA sem teto fixo 2048** — (a) pragmático: pipelines especializados por cap suportado (2048/4096/8192) selecionados no startup; (b) definitivo: atenção tiled/online-softmax (buffer=tile, loop KV). Requer gate de paridade.
3. **Desacoplar "tamanho do prompt" de "cap KV fixo"** — cai de graça quando (1/2) permitem 8k no pool (chunked prefill existente passa a atuar). Não fingir decoupling mantendo cap físico 2048.
4. **Eliminar legacy para text normal** — `admit_batch_slot` não chama `run_job`; retorna OverBudget/queue. Legacy só para vision/explícito. Combinar com (1).
5. **Airbag (temporário):** chunked/yield no caminho legacy atrás de flag — mitiga staircase, não remove cliff.

## Refs (condição)
- vLLM PagedAttention (Kwon+ 2023, arXiv:2309.06180) + chunked prefill/Sarathi (Agrawal+ 2024, arXiv:2403.02310): KV paginado = admissão por blocos livres; chunked prefill intercalado com decode (stall-free); over-budget => fila/preempção, não caminho serial.
- SGLang RadixAttention (Zheng+ 2023, arXiv:2312.07104): reuse de prefixo (warm) — já análogo; não resolve cold longo.

## Recomendação / ordem
(1)+(4) juntos (cap real budgetado + sem fork serial para text) -> (2a) caps especializados no kernel (gate paridade) -> validar (3) com 4x8k interleaved `RanLegacy==0` -> (5) só airbag. Paged KV completo quando gargalo virar fragmentação.

## Critério
A/B 4x8k cold 3x (lockf, AC): `RanLegacy==0`, 4/4 ok, wall/TTFT p95 melhor >=20% vs 52.8s/51.9s, sem regredir warm/4x2048, `gpu_oom_errors==0`, swap estável. 0 warnings.
