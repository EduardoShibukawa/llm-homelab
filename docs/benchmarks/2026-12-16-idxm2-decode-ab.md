# IDXm2 — decode depois do prefill em lote novo × legado (2026-12-16)

Máquina: M3 Max, 48 GiB, na tomada. Binário: HEAD `8fbc360` (`judge-IDXm`). Relatório completo: `docs/tasks/_worker_reports/IDXm2.md`.

## Resultado

Não há regressão de decode atribuível ao prefill novo. A × B (novo × `LLMH_IDXM_LEGACY_QSA=1`), pareados passo a passo no mesmo processo (`tests/idxm2_decode_ab.rs::decode_paired`), mediana da razão A/B:

| Ctx | decode M=1, tokens forçados | decode greedy | verify k=2 |
|---|---|---|---|
| 1K, controle A/A | 1,0145 | 0,995 | 0,989 |
| 1K, A × B (2 execuções) | 1,014–1,016 | 0,948–0,991 | 0,996–1,016 |
| 8K, A × B | 0,992 | 1,006 | 0,996 |

## Por que o A/B entre binários pareceu regressão

- **Clock da GPU:** 807–1261 MHz entre servidores na mesma tarde.
- **Profundidade efetiva do controlador adaptativo:** varia por processo.
- **DVFS logo após o prefill:** o prefill legado, mais longo, deixa a GPU num P-state mais alto quando o decode começa.
- **Texto greedy diferente:** a numérica do prefill muda o texto, e com ele o MoE e a aceitação.

Com `LLMH_MTP_DEPTH=1` no servidor, a aceitação é idêntica entre A e B.

## Protocolo recomendado para diferenças < 5% no decode

1. Pareado por passo no mesmo processo (`decode_paired`), com tokens forçados para custo puro.
2. Controle A/A na mesma janela.
3. No servidor, fixar `LLMH_MTP_DEPTH=1` e gravar o clock.
