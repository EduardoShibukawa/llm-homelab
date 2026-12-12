# S8 — baseline e otimização do engine CPU

Data: 2026-12-12  
Hardware: MacBook Pro M3 Max, 48 GB unificados  
Perfil: Rust `release`, pack real Qwen4, máquina ociosa e `lockf -k /tmp/llmh-pack.lock`

## Protocolo

O teste `engine/crates/model/tests/bench_s8.rs` executa cada repetição em um processo novo. Assim, somente um modelo fica carregado por vez e o RSS máximo de `/usr/bin/time -l` pertence a um único modo/repetição.

- Modos: `Precision::Bf16Emu` e `Precision::F32`.
- N=3 por modo; a ordem dos modos é alternada a cada repetição para reduzir viés de ordem/page cache.
- Prefill: P3 real, 156 tokens.
- Decode: um passo greedy de aquecimento, excluído da medição, seguido de exatamente 64 decodes cronometrados. O argmax fica fora da região cronometrada.
- Startup: `Qwen4Model::open_with_precision`; não inclui o primeiro forward.
- Agregação: mediana das três execuções para todas as métricas, inclusive RSS.
- RSS: `maximum resident set size` em bytes, convertido para GB decimal (`bytes / 1e9`).
- Artefato completo, com todas as execuções: `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S8.json`.

## Antes e depois do `QLinear`

“Antes” é o mesmo benchmark N=3 executado imediatamente antes da alteração, preservado durante o trabalho em `/tmp/compare_S8_before_qlinear.json`. Bf16Emu não usa o caminho escalar otimizado e serve como controle; diferenças pequenas nesse modo são ruído de medição.

| Modo | Métrica | Antes | Depois | Variação |
|---|---|---:|---:|---:|
| Bf16Emu | decode, tok/s | 1,597727 | **1,578166** | -1,22% |
| Bf16Emu | prefill P3, tok/s | 4,084319 | **4,080347** | -0,10% |
| Bf16Emu | startup, s | 0,005991 | **0,006049** | +0,96% |
| Bf16Emu | pico RSS, GB | 13,723304 | **13,724369** | +0,01% |
| Bf16Emu | startup+prefill+primeiro decode, s | 38,821842 | **38,857388** | +0,09% |
| F32 | decode, tok/s | 1,344123 | **2,055977** | **+52,96%** |
| F32 | prefill P3, tok/s | 1,479344 | **2,276620** | **+53,89%** |
| F32 | startup, s | 0,006733 | **0,006617** | -1,72% |
| F32 | pico RSS, GB | 13,853114 | **13,812498** | -0,29% |
| F32 | startup+prefill+primeiro decode, s | 106,170577 | **69,004030** | **-35,01%** |

### Execuções finais

| Modo | Repetição | Decode tok/s | Prefill tok/s | Startup s | Pico RSS GB |
|---|---:|---:|---:|---:|---:|
| Bf16Emu | 0 | 1,629392 | 4,072803 | 0,022639 | 13,723582 |
| Bf16Emu | 1 | 1,578166 | 4,080347 | 0,006049 | 13,724369 |
| Bf16Emu | 2 | 1,549694 | 4,085476 | 0,005323 | 13,724385 |
| **Bf16Emu** | **mediana** | **1,578166** | **4,080347** | **0,006049** | **13,724369** |
| F32 | 0 | 2,135155 | 2,289106 | 0,005946 | 13,812498 |
| F32 | 1 | 2,055977 | 2,276620 | 0,006617 | 13,780582 |
| F32 | 2 | 2,034582 | 2,212958 | 0,006946 | 13,817594 |
| **F32** | **mediana** | **2,055977** | **2,276620** | **0,006617** | **13,812498** |

O outlier de startup da repetição Bf16Emu 0 inclui faults iniciais do mmap; a mediana evita que ele domine o resultado. O startup até abrir o modelo é pequeno porque o mmap é preguiçoso. Por isso também medimos startup+prefill+primeiro decode: **38,857 s em Bf16Emu** e **69,004 s em F32**. Um `/health` que só faz bind não representa o tempo até o primeiro token.

## Otimização aplicada

`engine/crates/model/src/qlinear.rs`:

1. tarefas Rayon de 64 linhas de saída (com cauda menor apenas no último chunk), em vez de uma tarefa por linha;
2. scale/bias carregados uma vez por grupo;
3. uma leitura de `u32` para oito nibbles q4, com shifts fixos, e para quatro valores q8;
4. quatro acumuladores f32 no produto escalar;
5. fallback conservador para grupos sintéticos não alinhados ao word empacotado;
6. pesos continuam mmap e são desquantizados por linha, sem materializar tensores f32 grandes e sem pré-converter HC BF16.

Microbenchmark oficial existente, `qlinear_bench_lm_head`, no pack real:

| Versão | Tempo de 3 iterações | Banda | Speedup |
|---|---:|---:|---:|
| Antes | 0,248717 s | 6,517589 GB/s | — |
| Depois | 0,095316 s | **17,007001 GB/s** | **2,609×** |

A meta informativa do plano, ≥3 tok/s de decode CPU, **não foi atingida**: o melhor modo neste gate ficou em 2,056 tok/s. Isso não é critério bloqueador da S8 e nenhum limiar foi alterado.

## Paridade e interpretação dos modos

As regressões oficiais S5a/S5b passaram após a otimização:

- S5a Bf16Emu: P1 bit-exato; P2 40/40, pior `rel_l2=0,0012604219938350805`; P3 elegível `KL=0,1777126187962956`, top-1 `0,8993288590604027`, sete quase-empates excluídos. Os números de gate são idênticos aos aprovados.
- S5b: cache F32 `rel_l2=0`, `max_abs=0`; estados preservados; greedy Bf16Emu 32/32, `first_divergence=null`.

Os diagnósticos **F32 informacionais** da S5a mudaram porque quatro acumuladores alteram a ordem de redução e o roteamento MoE amplifica diferenças de arredondamento. Eles não participam do gate E1: o relatório F32 final teve P1 `rel_l2=0,0633051`, P3 `rel_l2=0,1866998` e 19 camadas P2 acima do limiar informacional de 0,01. Nenhum resultado Bf16Emu de gate mudou. A invariância estrutural F32 da S5b permaneceu exata. Essa distinção fica explícita para não confundir “F32” com paridade comprovada contra um oráculo de alta precisão (S9, deferida).

Comparação final F32 versus Bf16Emu:

- decode: **+30,28%** em F32;
- prefill P3: **-44,21%** em F32;
- tempo até o primeiro token: **+77,58%** em F32;
- RSS: +0,64% em F32.

Portanto, F32 tem vantagem no decode isolado, mas um custo relevante de prefill/latência inicial. A recomendação de produção e a rota GPU estão em `docs/ADRs/003-rota-gpu-mvp.md`.
