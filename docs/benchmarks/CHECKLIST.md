---
id: BENCH-CHECKLIST
title: "Checklist de medição"
type: benchmark
status: active
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# Checklist de medição

Item 21 da TASK-000. Vale para o decode_bench (item 16) e para o gate (item 17).

## Antes de cada braço

- [ ] Na tomada: `pmset -g batt` mostra `AC Power`.
- [ ] Nenhum outro servidor de modelo: `lsof -nP -iTCP:8010 -sTCP:LISTEN` mostra só o PID do MTPLX.
- [ ] `thermal_pressure` e `fan_mode` do `/health` registrados; sem throttling.
- [ ] Contexto fixo: `--context-window 65536` (janela do servidor; 86.016 é o `contextWindow` do cliente).
- [ ] Servidor recém-iniciado para o número de referência. Se não for possível reiniciar, rotular a medição como **preliminar** e não usá-la no gate.
- [ ] Medir **frio**: nenhuma bateria de decode_bench nas ~10 min anteriores. O decode do MTPLX cai até −20% quando medido emendado a uma bateria anterior (item 16); uma medição quente não é referência.
- [ ] Session-bank: parte da referência no MTPLX. Isolar apenas na comparação entre braços, pelo procedimento do ASR-001 L87 (bootout → PID morto → backup → diretório vazio → sha256 do plist → bootstrap → `/health`).
- [ ] Nenhuma suíte LiveBench rodando durante a medição.

## decode_bench (item 15/16)

```bash
.venv/bin/python bench/decode_bench.py \
  --mode all --variant both --runs 6 \
  --label referencia-mtplx
```

- [ ] 1 descarte + 5 medidas por prompt/variante.
- [ ] `decode_1k.txt`, `prefill_8k.txt`, `prefill_32k.txt` com sha256 no JSON.
- [ ] `temperature 0`, 256 tokens no decode, `max_tokens=1` no prefill.
- [ ] TTFT e tok/s medidos no cliente; mediana reportada.
- [ ] `--effort` igual ao do braço comparado (o gate roda `high`; a ASR-001 fixa `low` para o decode_bench).
- [ ] `peak_phys_gb` e Δswap gravados (o script agora registra no bloco `memory` do JSON).
- [ ] `/health` gravado no JSON (contexto, depth, runtime, thermal, session-bank).
- [ ] Número de referência substitui o "110 tok/s" do plano.

## Gate (item 17)

```bash
.venv/bin/python bench/gate/run_gate.py run \
  --arm mtplx --tasks s2_kv_wal,e1_etl_pipeline \
  --n 36 --seed-start 1000 \
  --out bench/gate/runs/mtplx
```

- [ ] Seeds distintas por run, mesmas nos dois braços.
- [ ] Saída por run (sem sobrescrever `{harness}_{task}.json`).
- [ ] `timeout_ref` 600 s (s2/egd4) e 900 s (e1/c1); engine aplica `timeout_engine` post hoc.
- [ ] `steps = 0` excluído da mediana e listado.
- [ ] Δ`restore_hits`/`restore_misses`/`ram_hits`/`ssd_hits` por run e Δswap.
- [ ] `passed` é o critério; `graded` é diagnóstico.
- [ ] Tool-calling: `run_gate.py summarize` agrega N/4 por tarefa.

```bash
.venv/bin/python bench/gate/run_gate.py summarize \
  --baseline bench/gate/runs/mtplx/gate_runs.json \
  --candidate bench/gate/runs/engine/gate_runs.json
```
