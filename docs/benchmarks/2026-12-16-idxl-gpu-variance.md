# IDXl — variância do tempo de GPU no loop especulativo (2026-12-16)

Máquina: M3 Max, 48 GiB, na tomada; Ollama sem modelo carregado. Base `5140c27` (`judge-IDXk`). Relatório completo: `docs/tasks/_worker_reports/IDXl.md`.

## Causas

1. **Controlador de profundidade adaptativa travado (principal).** Nos requests do servidor, verify_gpu ≈ 11,6 + 4,7 × rascunhos/passo (ms), com r = 0,85: a profundidade explica ~72% da variância. O controlador não é resetado entre requests e só re-media a profundidade máxima, então ficava em k=2 (pior nos prompts do servidor) por um processo inteiro.
2. **DVFS da GPU (secundária, não controlável).** Sob carga contínua o governador mantém a GPU em P7/P9, não em P13. O verify fica ~10–17% mais lento em P7 que em P13. Com 2 ms ociosos por passo a GPU fica 87% em P13 e o p99 do decode cai de 17,7 para 14,7 ms, sem ganho na mediana.
3. **Descartadas:** pressão de memória (nível 1, 0 swapouts, pageins sem efeito no passo), térmica (sem aviso no pmset) e outros processos de GPU.

## Mitigação

O probe periódico do `DepthController` passa a rodar a profundidade não escolhida há mais tempo (`spec.rs`; `LLMH_MTP_PROBE_OTHER=0` volta ao antigo). Validado pelo E1(b) no `v15_spec`. A identidade com profundidade fixa continua bit a bit.

Servidor, porta 8115, mediana das 6 medições (2 rodadas alternadas × N=3), mesmo binário:

| | 1K | 8K | 32K |
|---|---|---|---|
| probe antigo | 96,84 | 89,89 | 92,23 |
| **probe novo** | **99,30** | **94,67** | **94,69** |
| dispersão do verify GPU entre rodadas, antigo / novo | 1,4% / 1,7% | 3,4% / 0,3% | 12,0% / 7,8% |

Requests travados em k≈2: 6 → 3 em 22. Gates: `v14_verify` PASS (1,278×), `v15_spec` PASS (103,26 tok/s).

## Protocolo

Registrar por request a profundidade efetiva (`drafted/steps`) e o verify GPU, e por rodada a residência de P-state e a potência da GPU (`gpufreq.py`, IOReport, sem sudo). Comparar só rodadas com profundidade e residência parecidas. A/B alternado no mesmo binário, com interruptor por env, para diferenças abaixo de 5%.
