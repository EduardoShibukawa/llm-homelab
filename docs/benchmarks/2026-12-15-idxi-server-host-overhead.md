# IDXi — overhead de host no decode do servidor (2026-12-15)

Relatório completo: `docs/tasks/_worker_reports/IDXi.md`, seção "Fase 2".

## Protocolo

- Comum T-IDX: `serve` release com `LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768`, pack alinhado e `lockf`.
- Cliente: `bench/decode_bench/run_decode.py --port 8113 --runs 3 --warmup 1`, 64 tokens, com nonce.
- Máquina quieta (MTPLX descarregado), em AC, com 60 s de pausa entre tomadas.
- Base `2b96962` e novo (IDXi fase 2) foram alternados.
- O sidecar PLE estava entre 4% e 13% residente no page cache.

## Resultado (mediana N=3, tok/s)

| Contexto | base `2b96962` | IDXi fase 2 |
|---|---:|---:|
| 1K depth 2 | 53,0 (51,8 / 53,0 / 63,0) | **84,0** (85,6 / 83,8 / 84,0) |
| 1K depth 0 | 52,3 (49,5 / 52,3 / 55,3) | **68,4** (69,0 / 68,4 / 67,6) |
| 8K depth 2 | 61,2 (78,8 / 61,2 / 36,9) | **79,0** (79,0 / 78,2 / 94,3) |
| 32K depth 2 | — | **74,3** (84,9 / 71,7 / 74,3) |

## Causa e correção

- **Causa:** o gather do sidecar n-gram PLE (12,8 GB via mmap) tocava em série páginas frias do SSD, a cerca de 0,19 ms cada. Isso dava 48 páginas por token AR e 144 por verify, ou 3 a 17 ms por passo.
- **Correção:** `madvise(MADV_WILLNEED)` de todas as páginas antes do gather. O gather caiu para 0,2–0,6 ms.
- **Ganhos menores:**
  - sampler greedy sem as linhas f64 do vocabulário: 1,0 → 0,35 ms/token;
  - encode do verify sobreposto ao draft: −0,57 ms/passo.

## Limite restante

- O verify de 3 linhas custa 18–21 ms de GPU.
- Com 1,8–2,1 tokens/passo, isso deixa o servidor em cerca de 97 tok/s mesmo com host zero.
- Para chegar a 100 (1K) e 95 (8K), é preciso:
  - verify ≤ 16 ms de GPU, ou
  - aceite ≥ 2,2 tokens/passo.
