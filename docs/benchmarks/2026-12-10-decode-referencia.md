---
id: BENCH-2026-12-10-DECODE-REF
title: "decode_bench — referência MTPLX (item 16 da TASK-000)"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# decode_bench — referência MTPLX (item 16 da TASK-000)

Medição do item 16 com o lançamento congelado da ASR-001 (plist `bench/mtplx/local.mtplx.qwen4.plist`, sha256 `4cb1ee07…`), `--context-window 65536`, na tomada, sem outro servidor de modelo.
Este registro substitui o "110 tok/s" do plano e calibra a margem ε do gate da V1.

## Método

- `bench/decode_bench.py --mode all --variant both --runs 6` (1 descarte + 5 medidas, mediana).
- Servidor reiniciado pelo plist antes de cada sessão; session-bank isolado pelo procedimento da ASR-001 L87 (`bootout` → PID morto → `mv ~/.mtplx/session-bank` para backup datado → `mkdir` → sha256 do plist → `bootstrap` → `/health` com `entries = 0`).
- `thermal_pressure = nominal` e sem aviso térmico do `pmset` em todas as sessões.
- Prompts versionados com sha256 no JSON; prefill com nonce (`cached_tokens = 0` no `request-log`), decode sem nonce (TTFT do decode_1k não é referência de prefill).
- `peak_phys_gb` = pico de RSS do PID do servidor amostrado a 0,5 s; Δswap de `sysctl vm.swapusage` antes/depois de cada run.

## Sessões

| Sessão (UTC) | Estado | decode off | decode thinking (low) | TTFT 1K off/thk | TTFT 8K off/thk | TTFT 32K off/thk | peak_phys_gb | Δswap |
|---|---|---|---|---|---|---|---|---|
| 09:41:56 | servidor reiniciado, bank **não** esvaziado (37 entradas / 15 GB no SSD, reconcile rodando) | 93,83 | 100,38 | 0,886 / 0,888 | 6,860 / 6,917 | 35,375 / 41,081 | — | — |
| 09:55:59 | bank esvaziado (L87), máquina fria | **101,06** | **88,43** | 0,882 / 0,939 | 7,074 / 7,060 | 35,648 / 38,481 | 10,35 | 0 |
| 10:09:33 | bank esvaziado, rodada em seguida à anterior (carga sustentada) | 92,44 | 70,10 | 0,993 / 1,181 | 7,084 / 9,745 | 36,654 / 44,557 | 10,40 | 0 |
| 10:22:19 | mesmo servidor da 10:09, após 8 min ocioso, só decode | 101,32 | 89,36 | — | — | — | 14,25 | 0 |
| 10:25:54 | só decode, variante thinking com `--effort high` | — | 84,93 (high) | — | — | — | 13,60 | 0 |

Arquivos: `decode_bench_20261210T094156Z_referencia-mtplx.json`, `…T095559Z_referencia-mtplx.json`, `…T100933Z_referencia-mtplx-s3.json`, `…T102219Z_decode-pós-cooldown.json`, `…T102554Z_decode-thinking-high.json`.

## Números adotados

| Métrica | Referência |
|---|---|
| decode off (256 tokens, `temperature 0`) | **101,1 tok/s** |
| decode thinking (`reasoning_effort=low`, 256 tokens contando raciocínio) | **88,9 tok/s** |
| decode thinking (`reasoning_effort=high`, o que o gate usa) | **84,9 tok/s** |
| TTFT 1K | 0,88 s (off) / 0,94 s (thinking) |
| TTFT 8K | 7,07 s (off) / 7,06 s (thinking) |
| TTFT 32K | 35,6 s (off) / 38,5 s (thinking) |
| prefill 1K/8K/32K (derivado) | ~1.200 / ~1.150 / ~900 tok/s |
| `peak_phys_gb` (bateria) | 10,4 GB |
| Δswap | 0 na janela de cada sessão (swap inicial 1.846,94 MB) |

## Por que essas e não as outras

- As duas medições frias concordam: 101,06 e 101,32 tok/s no decode off (+0,3%) e 88,43 / 89,36 no thinking low (+1,1%). A sessão de 09:41 ficou 8 pontos abaixo no off porque mediu com o session-bank cheio e o reconcile de startup (5.577 arquivos órfãos apagados) rodando em paralelo; foi descartada como referência.
- A sessão de 10:09 rodou imediatamente após uma bateria completa e caiu para 92,4 / 70,1 (−9% / −21%): é carga sustentada, não configuração. A mesma máquina, 8 min ociosa, volta a 101,3 / 89,4. Contadores do servidor (`accepted_drafts`/`drafted_tokens`, 146/220 no off e 133/245 no thinking) são **idênticos** em todas as sessões, então a diferença é tempo por passo, não conteúdo gerado.
- Consequência de protocolo: a referência vale medida com a máquina fria e um braço de decode por vez; uma medição feita emendada a outra bateria não vale como referência (ver `CHECKLIST.md`).

## Margem ε do gate da V1

**ε = 5%.**

- A reprodutibilidade entre as duas medições frias é de 0,3% (off) e 1,1% (thinking); 5% cobre essa dispersão com folga e continua sendo uma margem com significado (não compra um engine 20% mais lento).
- O requisito da V1 passa a ser: `tok_s_engine ≥ 0,95 × tok_s_MTPLX` no mesmo decode_bench, com o braço MTPLX medido frio e com o mesmo `--effort`.
- O `tok_s_ref` usado no `timeout_engine` do gate (ASR-001) é o do esforço em que o gate roda. O gate usa `--thinking high`, então o número de referência para o timeout é **84,9 tok/s**, não 88,9.

## Limitações

- `reasoning_effort=low` é o que a ASR-001 fixa para o decode_bench; o gate roda `high`. Os dois números foram medidos e estão acima.
- Decode com thinking é sensível a carga sustentada (até −20% na mesma configuração). O gate roda dezenas de tarefas seguidas; o `tok_s_ref` medido frio torna o `timeout_engine` mais apertado do que um coeficiente medido a quente tornaria. O teto de 1.800 s da ASR-001 limita esse efeito.
- `peak_phys_gb` é RSS do processo (o `phys_footprint` do kernel é ligeiramente maior); serve para o protocolo de memória, não para atribuição fina.
- Nenhuma medição do oMLX oQ3e foi feita; a tabela de baseline da ASR-001 continua com esse braço pendente.
