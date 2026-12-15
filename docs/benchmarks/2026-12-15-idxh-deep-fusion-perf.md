# IDXh — ablação de fusões profundas e decode

**Data:** 2026-12-15  
**Fatia:** T-IDXh  
**Máquina:** Apple M3 Max, 48 GB, AC; GPU Metal sob `lockf -k /tmp/llmh-pack.lock`.

## Fusões e paridade

`idxc_plan` compara a saída após 32 tokens de prefill e 8 passos teacher-forced
com a referência `LegacySerial`. O plano de produção, com indexer, permanece em
946 dispatches/token: unfused bit-exato (`bit_diffs=0`) e fused
`rel_l2=2.865e-7`. A contagem V9 densa é 896 dispatches/token.

| Fusão profunda isolada sobre a produção | Dispatches | rel_l2 | Gate `<2e-2` |
|---|---:|---:|---|
| HC read otimizado | 946 | 2.865e-7 | PASS |
| QMV quad Q4 | 856 | 2.865e-7 | PASS |
| QSA prep-all | 856 | 2.957e-2 | FAIL |
| Atenção sparse 2-pass + gate | 936 | 2.865e-7 | PASS |
| GDN recurrence + norm + gate | 916 | 2.865e-7 | PASS |
| QMV Q8 + HC write | 906 | 3.127e-2 | FAIL |
| MoE deep | 866 | 2.865e-7 | PASS |
| Todas as fusões profundas | 606 | 2.065e-2 | FAIL |
| Todas exceto QSA prep-all e QMV Q8 + HC write | **736** | **2.865e-7** | **PASS** |

O erro não é explicado pelo piso de arredondamento observado: as variantes que
passaram têm `rel_l2=2.865e-7` (igual à referência fused de produção), enquanto
as duas fusões problemáticas isoladas excedem `2e-2`. A configuração de
produção não ativa nenhuma fusão profunda. O menor plano com paridade provada
nesta ablação é 736; o alvo `<500` continua não atendido.

## Decode

Protocolo: servidor release Metal, `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768`,
pack `pack-aligned`, porta 8112; cliente
`python3 bench/decode_bench/run_decode.py --port 8112 --ctx 1k 8k 32k --runs 3 --warmup 1`.
Cada resposta concluiu 64 tokens com `finish_reason=length` e `error=null`.

| Contexto | Decode anterior (IDXf, tok/s) | IDXh amostras (tok/s) | Mediana IDXh |
|---|---:|---|---:|
| 1K | 95.936 | 48.892 / 55.303 / 60.638 | 55.303 |
| 8K | 47.523 | 46.330 / 49.169 / 55.430 | 49.169 |
| 32K | 49.940 | 52.508 / 55.428 / 57.091 | 55.428 |

As referências anteriores vêm da rodada IDXf (cliente SSE, um descarte e três
medições); não são um A/B alternado com o cliente atual. As fusões de produção
não mudaram nesta fatia, então não atribuo diferenças de decode ao novo código.
JSON bruto IDXh: `/tmp/idxh-decode.json`.

## Gates

- `idxb_sparse`: PASS, sparse×dense `rel_l2=3.633e-3`; pooling `3.987e-6`.
- `idxc_plan`: PASS para produção e candidato de 736 dispatches; unfused
  bit-exato e fused dentro de `2e-2`.
- V9 E2E: PASS. Benchmark V9 N=3: dispatches 896; decode
  68.038 / 66.569 / 66.492 tok/s (mediana 66.569); RSS 0.282 GB,
  startup mediana 0.081 s.
- `cargo test --workspace` sob lock: exit 0.
- `ratchet.py check`: FAIL pré-existente em `V9.metal.peak_rss_gb` (0.282 vs
  0.265 GB) e `V9.metal.startup_s` (mediana 0.081 vs teto 0.052 s); nenhuma
  métrica nova foi alterada no ratchet.

## Rodada 2 — diagnóstico de tensores e seleção de produção

O replay `idxc_plan` confirmou a configuração candidata de 736 dispatches
(`rel_l2=2.865e-7`) e agora a imprime/asserta como produção via
`FusionConfig::all_enabled()`. A produção ativa HC read otimizado, QMV quad Q4,
atenção sparse + gate, GDN recurrence + norm + gate e MoE deep; deixa QSA prep-all
e QMV Q8 + HC write desligadas.

Medição A/B in-process, sem servidor: prefill idêntico fora do timer; 64 tokens
por replay; cinco pares alternados 946→736, após warmup de ambas as
configurações. Medianas de custo por token:

| Configuração | Dispatches | Wall (µs/token) | GPU (µs/token) |
|---|---:|---:|---:|
| V11b | 946 | 15.037,8 | 14.142,7 |
| Candidata de produção | 736 | 14.761,2 | 13.988,0 |

A candidata reduziu a mediana wall em 1,84% e GPU em 1,09% neste replay. Não
rodei decode pelo servidor nesta rodada; a medição integrada fica para a
coordenação.

Os diagnósticos por camada/tensor e os oráculos f64 estão registrados em
`docs/tasks/_worker_reports/IDXh.md`. Resumo: QSA (flag agrupa QMV quad Q8 e
prep-all) diverge primeiro em `q_proj` da camada 8, elemento 2255: serial
`-0.00093460083`, fundido `-0.00093078613`; oráculo BF16 `-0.00093460083`, com
erro absoluto f64 `1.84594e-6` serial e `1.96876e-6` fundido. Todos os tensores
anteriores e os caches KV/index comparados são bit-exatos. QMV Q8 + HC write
diverge primeiro na camada 15, saída QMV elemento 86 (`in=4096`, `out=2048`,
`group_size=64`), herdado por três streams HC; o oráculo fica na fronteira BF16
e o fundido é marginalmente mais próximo do f64. Não há evidência de erro de
stride/offset ou WAR: é uma diferença de arredondamento f32→BF16 de um elemento,
amplificada pela recorrência. Como ambas falham o gate end-to-end, permanecem
desligadas na produção. A combinação completa segue em 606 dispatches com
`rel_l2=2.065e-2`; 736 é a menor configuração aprovada e não foi achada paridade
abaixo de 500.
