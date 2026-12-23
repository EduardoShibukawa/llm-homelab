---
id: BENCH-2026-12-10-DECODE-REF
title: "decode_bench — MTPLX reference (item 16 of TASK-000)"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# decode_bench — MTPLX reference (item 16 of TASK-000)

Measurement for item 16 with the frozen ASR-001 launch (plist `bench/mtplx/local.mtplx.qwen4.plist`, sha256 `4cb1ee07…`), `--context-window 65536`, on AC power, with no other model server.
This record replaces the plan's "110 tok/s" and calibrates the ε margin of the V1 gate.

## Method

- `bench/decode_bench.py --mode all --variant both --runs 6` (1 discard + 5 measurements, median).
- Server restarted from the plist before each session; session-bank isolated with the ASR-001 L87 procedure (`bootout` → dead PID → `mv ~/.mtplx/session-bank` to a dated backup → `mkdir` → plist sha256 → `bootstrap` → `/health` with `entries = 0`).
- `thermal_pressure = nominal` and no `pmset` thermal warning in any session.
- Versioned prompts with sha256 in the JSON; prefill with nonce (`cached_tokens = 0` in the `request-log`), decode without nonce (decode_1k TTFT is not a prefill reference).
- `peak_phys_gb` = peak RSS of the server PID sampled every 0.5 s; Δswap from `sysctl vm.swapusage` before/after each run.

## Sessions

| Session (UTC) | State | decode off | decode thinking (low) | TTFT 1K off/thk | TTFT 8K off/thk | TTFT 32K off/thk | peak_phys_gb | Δswap |
|---|---|---|---|---|---|---|---|---|
| 09:41:56 | server restarted, bank **not** emptied (37 entries / 15 GB on SSD, reconcile running) | 93.83 | 100.38 | 0.886 / 0.888 | 6.860 / 6.917 | 35.375 / 41.081 | — | — |
| 09:55:59 | bank emptied (L87), cold machine | **101.06** | **88.43** | 0.882 / 0.939 | 7.074 / 7.060 | 35.648 / 38.481 | 10.35 | 0 |
| 10:09:33 | bank emptied, run right after the previous one (sustained load) | 92.44 | 70.10 | 0.993 / 1.181 | 7.084 / 9.745 | 36.654 / 44.557 | 10.40 | 0 |
| 10:22:19 | same server as 10:09, after 8 min idle, decode only | 101.32 | 89.36 | — | — | — | 14.25 | 0 |
| 10:25:54 | decode only, thinking variant with `--effort high` | — | 84.93 (high) | — | — | — | 13.60 | 0 |

Files: `decode_bench_20261210T094156Z_referencia-mtplx.json`, `…T095559Z_referencia-mtplx.json`, `…T100933Z_referencia-mtplx-s3.json`, `…T102219Z_decode-pós-cooldown.json`, `…T102554Z_decode-thinking-high.json`.

## Adopted numbers

| Metric | Reference |
|---|---|
| decode off (256 tokens, `temperature 0`) | **101.1 tok/s** |
| decode thinking (`reasoning_effort=low`, 256 tokens counting reasoning) | **88.9 tok/s** |
| decode thinking (`reasoning_effort=high`, what the gate uses) | **84.9 tok/s** |
| TTFT 1K | 0.88 s (off) / 0.94 s (thinking) |
| TTFT 8K | 7.07 s (off) / 7.06 s (thinking) |
| TTFT 32K | 35.6 s (off) / 38.5 s (thinking) |
| prefill 1K/8K/32K (derived) | ~1,200 / ~1,150 / ~900 tok/s |
| `peak_phys_gb` (battery) | 10.4 GB |
| Δswap | 0 within each session's window (initial swap 1,846.94 MB) |

## Why these and not the others

- The two cold measurements agree: 101.06 and 101.32 tok/s in decode off (+0.3%) and 88.43 / 89.36 in thinking low (+1.1%). The 09:41 session came in 8 points lower in off because it measured with the session-bank full and the startup reconcile (5,577 orphan files deleted) running in parallel; it was discarded as a reference.
- The 10:09 session ran immediately after a full battery and dropped to 92.4 / 70.1 (−9% / −21%): this is sustained load, not configuration. The same machine, after 8 min idle, goes back to 101.3 / 89.4. Server counters (`accepted_drafts`/`drafted_tokens`, 146/220 in off and 133/245 in thinking) are **identical** in all sessions, so the difference is time per step, not generated content.
- Protocol consequence: the reference counts when measured with a cold machine and one decode arm at a time; a measurement taken right after another battery does not count as a reference (see `CHECKLIST.md`).

## ε margin of the V1 gate

**ε = 5%.**

- Reproducibility between the two cold measurements is 0.3% (off) and 1.1% (thinking); 5% covers this spread with room to spare and is still a meaningful margin (it does not buy an engine 20% slower).
- The V1 requirement becomes: `tok_s_engine ≥ 0,95 × tok_s_MTPLX` on the same decode_bench, with the MTPLX arm measured cold and with the same `--effort`.
- The `tok_s_ref` used in the gate's `timeout_engine` (ASR-001) is the one for the effort the gate runs at. The gate uses `--thinking high`, so the reference number for the timeout is **84.9 tok/s**, not 88.9.

## Limitations

- `reasoning_effort=low` is what ASR-001 fixes for the decode_bench; the gate runs `high`. Both numbers were measured and are above.
- Decode with thinking is sensitive to sustained load (up to −20% in the same configuration). The gate runs dozens of tasks back to back; a cold-measured `tok_s_ref` makes the `timeout_engine` tighter than a warm-measured coefficient would. The ASR-001 ceiling of 1,800 s limits this effect.
- `peak_phys_gb` is the process RSS (the kernel's `phys_footprint` is slightly larger); it serves the memory protocol, not fine-grained attribution.
- No measurement of oMLX oQ3e was made; the ASR-001 baseline table still has that arm pending.
