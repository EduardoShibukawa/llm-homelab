# 2026-12-15 — IDXj: custo do verify e profundidade MTP adaptativa

Máquina: M3 Max, na tomada, janela quieta (09:43–11:47, −03), sem outro processo de GPU. Base: `a840583`. Relatório completo: `docs/tasks/_worker_reports/IDXj.md`.

## Servidor (protocolo comum, porta 8114, depth 2, N=3, mediana do cliente, tok/s)

| Config | 1K | 8K | 32K |
|---|---|---|---|
| base `a840583` (k=2) | 86,9 / 83,7 | 94,8 / 80,3 | — |
| IDXj, k=2 fixo (`LLMH_MTP_ADAPTIVE=0`) | 78,7 / 84,3 | 84,2 / 86,7 | — |
| **IDXj, adaptativo (produção)** | 67,5 ¹ / **95,6** | 92,2 / **91,9** | **88,5** |

As duas rodadas de cada célula (a / b) alternaram as configurações. ¹ Anomalia: verify GPU de 24–26 ms em todos os runs daquele processo; na rodada b, ~16 ms.

Custo por token emitido (ms/passo ÷ tokens/passo, logs do servidor, rodada b):

| ctx | Base | k=2 fixo | Adaptativo |
|---|---|---|---|
| 1K | 11,86 | 11,64 | **10,52** |
| 8K | 12,11 | 11,10 | **10,47** |
| 32K | — | — | 11,03 |

O alvo (1K ≥ 100, 8K ≥ 95) exige ≤ 10,0 e ≤ 10,5 ms por token. Ele não foi atingido.

## Verify r=3, 1K (soma dos kernels em replay isolado)

21,30 ms → 19,47 ms:
- router 1,04 → 0,58 ms;
- qmv_wide q8 5,67 → 4,45 ms;
- qmv_wide q4 3,24 → 2,68 ms.

No plano concorrente a diferença fica perto do ruído: verify3/decode1 de 1,347 para 1,362 entre manhã e tarde, com o decode também ~0,35 ms mais lento à tarde. A saída é bit-idêntica ao base (hash `f04a2a63e7bba900`).

## In-process 32K, adaptativo

| Prompt | Depth 0 | Adaptativo | Tokens/passo |
|---|---|---|---|
| `prefill_32k` | 63,0 | 101,2 | 1,97 |
| código (IDXg) | 63,2 | 95,1 | 1,75 |
