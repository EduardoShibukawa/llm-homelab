---
id: BENCH-CHECKLIST
title: "Measurement checklist"
type: benchmark
status: active
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# Measurement checklist

Item 21 of TASK-000. Applies to the decode_bench (item 16) and to the gate (item 17).

## Before each arm

- [ ] On AC power: `pmset -g batt` shows `AC Power`.
- [ ] No other model server: `lsof -nP -iTCP:8010 -sTCP:LISTEN` shows only the MTPLX PID.
- [ ] `thermal_pressure` and `fan_mode` from `/health` recorded; no throttling.
- [ ] Fixed context: `--context-window 65536` (server window; 86,016 is the client's `contextWindow`).
- [ ] Server freshly restarted for the reference number. If restarting is not possible, label the measurement as **preliminary** and do not use it in the gate.
- [ ] Measure **cold**: no decode_bench battery in the previous ~10 min. MTPLX decode drops by up to −20% when measured right after a previous battery (item 16); a warm measurement is not a reference.
- [ ] Session-bank: part of the reference on MTPLX. Isolate it only in the comparison between arms, using the ASR-001 L87 procedure (bootout → dead PID → backup → empty directory → plist sha256 → bootstrap → `/health`).
- [ ] No LiveBench suite running during the measurement.

## decode_bench (item 15/16)

```bash
.venv/bin/python bench/decode_bench.py \
  --mode all --variant both --runs 6 \
  --label referencia-mtplx
```

- [ ] 1 discard + 5 measurements per prompt/variant.
- [ ] `decode_1k.txt`, `prefill_8k.txt`, `prefill_32k.txt` with sha256 in the JSON.
- [ ] `temperature 0`, 256 tokens in decode, `max_tokens=1` in prefill.
- [ ] TTFT and tok/s measured on the client; median reported.
- [ ] `--effort` equal to that of the compared arm (the gate runs `high`; ASR-001 fixes `low` for the decode_bench).
- [ ] `peak_phys_gb` and Δswap recorded (the script now records them in the JSON `memory` block).
- [ ] `/health` recorded in the JSON (context, depth, runtime, thermal, session-bank).
- [ ] Reference number replaces the plan's "110 tok/s".

## Gate (item 17)

```bash
.venv/bin/python bench/gate/run_gate.py run \
  --arm mtplx --tasks s2_kv_wal,e1_etl_pipeline \
  --n 36 --seed-start 1000 \
  --out bench/gate/runs/mtplx
```

- [ ] Distinct seeds per run, the same in both arms.
- [ ] Output per run (without overwriting `{harness}_{task}.json`).
- [ ] `timeout_ref` 600 s (s2/egd4) and 900 s (e1/c1); engine applies `timeout_engine` post hoc.
- [ ] `steps = 0` excluded from the median and listed.
- [ ] Δ`restore_hits`/`restore_misses`/`ram_hits`/`ssd_hits` per run and Δswap.
- [ ] `passed` is the criterion; `graded` is diagnostic.
- [ ] Tool-calling: `run_gate.py summarize` aggregates N/4 per task.

```bash
.venv/bin/python bench/gate/run_gate.py summarize \
  --baseline bench/gate/runs/mtplx/gate_runs.json \
  --candidate bench/gate/runs/engine/gate_runs.json
```
