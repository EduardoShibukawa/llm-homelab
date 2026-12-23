---
id: ASR-001
title: "ASR-001: Performance Requirements"
type: asr
status: approved
layer: "3. Architecturally Significant Requirements (ASRs)"
updated: 2026-12-10
---

# ASR-001: Performance Requirements

## Requirements

### Decode throughput
- MVP: ≥ 40 tok/s on decode_bench (MVP gate)
- V1: ≥ MTPLX on the same decode_bench, with **ε = 5%** (`tok_s_engine ≥ 0,95 × tok_s_MTPLX`), measured cold and with the same `--effort`; see `docs/benchmarks/2026-12-10-decode-referencia.md`
- Final: ≥ 130 tok/s (stretch, must not set dates)

### Prefill throughput
- Measure on decode_bench with prompts of 1K, 8K and 32K tokens. MTPLX reference (cold): TTFT 0.88/7.07/35.6 s in the off arm, ~1,200/~1,150/~900 tok/s of prefill

### Latency
- TTFT (time to first token): measure on decode_bench. MTPLX reference (cold): 1K 0.88 s (off) / 0.94 s (thinking), 8K 7.07/7.06 s, 32K 35.6/38.5 s
- Decode latency: consistent with tok/s (e.g. 40 tok/s = 25 ms/token)

### Memory
- Protocol context: the **server** window in the MTPLX reference launch (65,536; see "Reference launch command"). The 86,016 in `run_one.py` is the `contextWindow` declared by the **client**, not the server window.
- The engine's default context is the same value (65,536), configurable at load. 86,016 only comes in if the MTPLX measurement at that value has Δswap = 0 in the window (below) and `peak_phys_gb` below the memory guard.
- Client `contextWindow` = server window in both arms: `run_one.py --context-window 65536`.
- Protocol: `peak_phys_gb` on decode_bench and on s2 with the context above; Δswap = 0 in the measurement window (end swap − start swap), with the starting swap recorded. Do not require zero absolute swap: the `hw_peak_swap_mb` field measures **system** swap and does not go back to zero without a reboot; the service runs with `--allow-swap`.
- If Δswap > 0 in either arm, the memory comparison is invalid and the run is repeated after restarting the machine/service, with the starting swap reported.
- Page cache of the n-gram sidecar measured separately.
- MVP: MTPLX under the same protocol
- V1: MTPLX under the same protocol −2 GB
- Final: MTPLX under the same protocol −4 GB

### Startup
- MVP: < 30s (cold)
- V1: < 20s
- Final: < 15s

## How to measure

### decode_bench (fixed parameters)
- OpenAI client with SSE; time measured on the **client**
- 1 discarded + 5 measured (report the median)
- Freshly started server; on AC power; no other model server running
- Prompt: versioned file `bench/decode_bench/prompts/decode_1k.txt` (~1K tokens), with sha256 recorded in item 15 of TASK-000; no measurement counts before the file exists. The ε margin of the V1 gate is calibrated in item 16, not in 15.
- 256 tokens generated; fixed `max_tokens`; `temperature 0`
- "Thinking off" variant: `enable_thinking=false`
- "With thinking" variant: `reasoning_effort=low`, with the 256 tokens counting the reasoning
- Prefill/TTFT: versioned files in `bench/decode_bench/prompts/` (1K/8K/32K), same configuration and sha256 recorded in item 15
- Record `thermal_pressure` and the temperature at the start of each arm; wait for cool-down between arms (`REPORT_BY_EFFORT.md` records `heavy`/98.8 °C under sustained load)
- Also report the server context, the start/end swap and the fingerprint fields from the comparability list (`native_engine_sha256`, `venv_freeze_sha256`, `pack_*_sha256`), not just `mtplx_commit`/`diff_sha256`

### Other metrics
- TTFT: decode_bench (time to first token)
- Memory: peak_phys_gb + Δswap (sidecar separately)
- Startup: time until /health returns ok

## Non-inferiority gate (grade and tool-calling)

Applies to the `s2_kv_wal` and end-to-end tool-calling gates of the MVP and V1. The measurement in item 17 of TASK-000 uses exactly this rule.

### Hypothesis and statistics
- Gate null hypothesis: `p_engine ≤ p_MTPLX − δ`, with margin `δ = 20 pp`
- One-sided test, `α = 0,05`
- Statistic: **Newcombe** interval (hybrid score), **two-sided 90%**, for the difference of two independent proportions; the 90% lower bound is the one-sided 95% bound used in the decision. For a single proportion, a **Wilson** interval at the same level
- Approval: the lower bound of the Newcombe interval for `p_engine − p_MTPLX` is above `−δ`
- Do not compare raw counts, do not use Wald and do not report a p-value (the Newcombe interval does not produce one). Report both `p` values, the intervals and the decision

### Sample size (N)
- N = smallest N with power ≥ 80% for the `p` measured in the MTPLX arm, with `δ = 20 pp`, one-sided `α = 0,05` and a 90% Newcombe CI; **minimum 36**
- Power is computed under `p_engine = p_MTPLX` (non-inferiority scenario), not with the two arms differing
- Corrected reference, by exact binomial enumeration:

| p (both arms) | Power with N = 36 | Minimum N |
|---|---|---|
| 0.89 | 83.4% | 36 |
| 0.81 | 69.7% | 47 |
| 0.70 | 60.8% | 63 |
| 0.50 | 54.7% | 73 |

- With `p_MTPLX = 0,89` and `p_engine = 0,81` (different arms), the power with N = 36 is ~41%; that is not the scenario used to compute N.
- The p ≈ 0.89 of the historical `s2` **is not a reference**: it adds up 3 efforts, 12 harness arms and ≥5 hkit builds, with a 600 s cut-off and an old grader. The gate's p_ref is the one measured in item 17 under the configuration fixed below.
- Recompute N whenever p_ref or the protocol changes, before any comparison. Pilot N = 36; gate N by the rule above.

### Comparability
- **Fixed gate harness: `pi` (without hkit), `--thinking high`.** The `hkit` features varied between the historical runs and are not reproducible; they do not enter the reference arm. The harness is the same in both arms.
- Tasks: `s2_kv_wal` (gate) and `e1_etl_pipeline` (informative). End-to-end tool-calling: the 4 LiveBench tasks.
- Fixed sampling: `temperature 0.3`, `top_k 64`, `top_p 0.95`, `min_p 0.1`, `presence_penalty 0.0`, `repetition_penalty 1.0`
- **Distinct seeds per run**, with the same seed list in both arms; do not use a single seed for all N runs (the runs must be independent samples)
- Same `run_one.py` (record its sha256), same N, same prompts and same client `contextWindow`
- Same MTPLX launch command (below) and same server window
- Do not run the two arms in parallel on the same server; restart the server between arms
- **SSD session cache:** `~/.mtplx/session-bank` (16 GB) survives a restart and matches by token prefix across sessions, not by `session_id`. The cache is **part of the reference** and stays on. **Before each reference arm (pilot and gate):** `launchctl bootout gui/501/local.mtplx.qwen4` → note the PID beforehand and confirm that `kill -0 <PID>` fails and `lsof -nP -iTCP:8010 -sTCP:LISTEN` comes back empty → `mv ~/.mtplx/session-bank <dated backup>` → `mkdir ~/.mtplx/session-bank` → `shasum -a 256` of the active plist = `4cb1ee07…` → `launchctl bootstrap gui/501 ~/Library/LaunchAgents/local.mtplx.qwen4.plist` → wait for `/health`; record the initial entry count, which must be 0. The cache is not cleared between runs of the same arm; this is accepted as part of the comparator.
- **Fixed task order:** in the grade gate, all `s2_kv_wal` seeds, then all `e1_etl_pipeline` seeds; in tool-calling, `s2 → egd4 → c1 → e1`. Record the Δ of `cold_tier.restore_hits`/`restore_misses` and of `session_bank.ram_hits`/`ssd_hits` per run (process counters, reset on restart; read from `/health` before and after each run). The measured `p_ref` includes the cache benefit, and the bias is conservative against the engine (risk of a false "does not pass", not of a false "passes").
- **Primary comparator:** MTPLX **with** cache. The "SSD off" launch variant (`--ssd-session-cache off`, its own plist with sha256) is **diagnostic only**: it explains a timeout failure and feeds item 18 and Phase 3, but does not turn a failure into an approval. The in-RAM SessionBank stays active in that variant, so it is not "without cache". There is no second test.
- Record in each JSON: `run_one_sha256`, list of `seeds`, `thinking`, sampling, `context_window`, `plist_sha256`, `mtplx_commit`, `diff_sha256`, `native_engine_sha256`, `venv_freeze_sha256`, `pack_config_sha256`, `pack_runtime_sha256`, `pack_index_sha256`, `pack_source_sha256`, `tokenizer_config_sha256`, `generation_config_sha256`, `tokenizer_template_hash`, `timeout_s`, `pi_version`, `swap_start_mb`, `swap_end_mb`, `restore_hits_delta`, `restore_misses_delta`, `ram_hits_delta`, `ssd_hits_delta` and `graded`
- **Effort codec:** `--thinking high` arrives as `high` on the `qwen4_moe` request path (cap 6144 with tools); `medium` becomes `low` (cap 1536); `minimal`/`none`/`off` turn thinking off. `/health › model_controls` advertises the backend's codec (`QWEN4_EXP`), not the request's; do not use `/health` as the source of the effective effort. Confirm at runtime in item 23.

### Time and token budget (V6-1)
Decision of this revision: use the **scaled timeout** (runnable today, without changing the harness). The token budget remains a future improvement, conditional on a new item that implements per-task cumulative `max_response_tokens` in `run_one.py`.

- MTPLX arm: `timeout_ref = 600 s` for `s2_kv_wal` and `egd4_webhook_api`; `900 s` for `e1_etl_pipeline` and `c1_cli_query` (both "regularly hit 600 s mid-work" in `run_batch.py`). The same per-task value applies to the engine.
- Engine arm: `timeout_engine = timeout_ref × max(tok_s_ref / tok_s_engine, wall_step_engine / wall_step_ref)`, with `tok_s` measured on decode_bench and `wall_step` = median of `elapsed_s / steps` **per task and per arm** in the `run_one.py` JSONs; `timeout_engine` is computed per task; floor = the task's `timeout_ref` and a cap of 1,800 s. Both ratios are > 1 when the engine is slower. If only decode exists, only the decode ratio is used. Exclude runs with `steps = 0` from the median and record the exclusion.
- The engine runs with `--timeout 1800` (the cap) and `timeout_engine` is applied **post hoc**: a run passes only if `passed` and `elapsed_s ≤ timeout_engine`. `wall_step_engine` is computed on the same runs; it is not needed before fixing the timeout.
- The **gate rate** counts `passed` (timeout = failure); `graded` is diagnostic and does not enter the rate.
- Record `graded` (the real field name in `run_one.py`) next to `failure: timeout`, so that a timeout does not hide a pass.
- The factor uses the larger of the decode ratio and the wall-per-step ratio; the 1,800 s cap limits the compensation. Item 18 covers the risk of prefill without reuse.
- The reference measurement in item 17 of TASK-000 (s2/e1) uses this rule; if the rule changes, the reference is redone.

### End-to-end tool-calling
- Metric: fraction of runs that finish **without a tool call protocol failure** on the 4 LiveBench tasks: `s2_kv_wal`, `egd4_webhook_api`, `c1_cli_query` and `e1_etl_pipeline`.
- Classifier: parses the `pi` session; counts a run with at least one occurrence of invalid JSON, an unknown tool or an argument outside the schema. The `failure` taxonomy of `run_one.py` does not separate this and must not be used as a proxy.
- **Aggregate** rate over the 4 tasks, with the total N split equally among them (N/4 per task, rounded up) and the same seed list per task in both arms. Same non-inferiority gate.
- If the measured `p_ref` is < 0.3, the gate does not apply (informative metric): with a low p_ref the interval gets wide and an engine with 0 passes could "pass".

### Reference launch command (V6-2)
The gate's MTPLX arm runs exactly the `local.mtplx.qwen4` service. What counts is the **plist content**, not the `kickstart`: the plist changed at least three times in five days.

- Frozen plist: `bench/mtplx/local.mtplx.qwen4.plist` (literal copy; the active version is in `~/Library/LaunchAgents/local.mtplx.qwen4.plist`)
- sha256 of the active plist in this revision: `4cb1ee078ce7747493cdf5f87139b4175e649e4bb05450345864b7344fcea945`
- Label: `local.mtplx.qwen4`; port `8010`; window `65536`; `--depth 2`
- The client uses `--model mtplx/mtplx-qwen4-35b-a3b-bare-speed`; the server uses `--model <pack path>` + `--model-id mtplx-qwen4-35b-a3b-bare-speed` (details below)
- MTPLX commit: `3e6782b28173969eeedf4de7210e49edbb83d4b5`
- The server runs with an uncommitted diff in `mtplx/server/openai.py` and `mtplx/server/request_policy.py`; sha256 of the `git diff` in this revision: `9191a744f0a01bf42f8be4437bb483fb4fe2d0dc71e08ccd6f6fe6f53fcb64bf`. Record the commit **and** the diff hash; if the diff is committed, update the hash.

```xml
<key>ProgramArguments</key>
<array>
  <string>/opt/homebrew/var/mtplx/venv-2.13.3/bin/python</string>
  <string>-m</string>
  <string>mtplx.server.openai</string>
  <string>--model</string>
  <string>~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed</string>
  <string>--backend-id</string>
  <string>qwen4_exp</string>
  <string>--model-id</string>
  <string>mtplx-qwen4-35b-a3b-bare-speed</string>
  <string>--profile</string>
  <string>turbo</string>
  <string>--context-window</string>
  <string>65536</string>
  <string>--clear-cache-every</string>
  <string>1024</string>
  <string>--allow-swap</string>
  <string>--prefill-chunk-tokens</string>
  <string>2048</string>
  <string>--ssd-session-cache</string>
  <string>on</string>
  <string>--ssd-session-cache-max-size</string>
  <string>16G</string>
  <string>--warmup-tokens</string>
  <string>16</string>
  <string>--host</string>
  <string>127.0.0.1</string>
  <string>--port</string>
  <string>8010</string>
  <string>--default-temperature</string>
  <string>1.0</string>
  <string>--default-top-p</string>
  <string>0.95</string>
  <string>--no-auth</string>
  <string>--agent-thinking-budget</string>
  <string>auto</string>
  <string>--depth</string>
  <string>2</string>
</array>
<key>EnvironmentVariables</key>
<dict>
  <key>PYTHONPATH</key><string>~/Projetos/MTPLX</string>
  <key>MTPLX_SESSION_BANK_MAX_BYTES</key><string>auto</string>
  <key>MTPLX_IDLE_CLEAR_CACHE_AFTER_S</key><string>30</string>
  <key>MTPLX_PREFILL_CHUNK_SIZE_DENSE</key><string>2048</string>
  <key>MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY</key><string>1</string>
  <key>MTPLX_THINKING_NOVELTY_CLOSE</key><string>1</string>
  <key>MTPLX_QWEN4_MOE_FIXED_VERIFY</key><string>1</string>
  <key>MTPLX_QWEN4_FIXED_M_MIN_DEPTH</key><string>2</string>
  <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
</dict>
```

`WorkingDirectory` = `~/Projetos/MTPLX`. The diff sha256 was generated with `git -C ~/Projetos/MTPLX diff | shasum -a 256`.

`MTPLX_QWEN4_FIXED_M_MIN_DEPTH=2` and `MTPLX_QWEN4_MOE_FIXED_VERIFY=1` change the fixed-M verify path. `MTPLX_THINKING_NOVELTY_CLOSE=1` is read in `mtplx/thinking_guard.py:150,165`: with the guard active (tools + `auto`), MTPLX closes the reasoning when a 24-gram repeats 3× in a window of 4096, after ≥ 1024 tokens, injecting the bridge text `I have enough analysis — deciding now and acting.` and `</think>` (with a 64-token `reentry_ban`). This changes the **output**, not just the speed.

If the reference arm does **not** use `--agent-thinking-budget auto`, the engine default is **no cap** and the gate runs without a cap in both arms. The engine must reproduce four choices: the window, the per-effort cap (only in requests with tools), the depth (2) and the thinking guard's novelty-close/bridge/reentry-ban. If the engine does not reproduce the fourth, the difference is absorbed by the non-inferiority gate and this is recorded.

**Binary and runtime outside the commit:** the process loads `native/build/cpython-313-darwin/_engine.cpython-313-darwin.so` (ignored by git; sha256 `ce972b42bfe17ae3dd8d2023b3daa4ea98f51f82635821f8cbfb08559b1c1635`; module version `0.6.4`), `mlx`/`mlx-metal` 0.32.2 and `mlx-lm` 0.31.3 from the `2.13.3` venv. Venv fingerprint: `/opt/homebrew/var/mtplx/venv-2.13.3/bin/pip freeze | shasum -a 256` = `bdf481cbf805b492c158491331d7089ad31932bd6bb5123367d54aa9d50c03d7` (without `--all`; with `--all` the hash is different).

**Pack:** sha256 of `config.json` = `6124051a78cb815804851a9fad89e08dd6e0d2a1a6252386c8909d672f96fc5b`; of `mtplx_runtime.json` = `4ca00773085a238467274660d8bb418eb1b784467f813fa435c636e7090b8b6e`; of `model.safetensors.index.json` = `d7f0c1bfe4d8b53f666fcda5924831f41c2c25dce612b69e693d4dfb9dfb0a9d`; of `.mtplx-source.json` (carries the sha256 of each shard) = `49ebc2cf97efeef36da986cb0642df4dc71cbef09dc8aa7af6c1faefc13f8f32`; of `tokenizer_config.json` = `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15`; of `generation_config.json` = `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc`; of `encoding_qwen4.py` = `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`; of `tokenization_qwen4.py` = `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18`; of `tiktoken.model` = `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`. `/health › tokenizer_template_hash` is `fa5c7fb06ab489f8`, but it covers `sha256(chat_template)[:16]`/the tokenizer type, not the content of the Python encoder; it is the hashes above that cover the encoder.

Changing any flag, environment variable, commit, diff, native binary, mlx version, venv fingerprint or pack hash invalidates the reference. A native rebuild, a venv upgrade or a diff change also requires emptying `~/.mtplx/session-bank` before the arm: the cache's `policy_fingerprint` includes neither the commit, the diff nor the binary.

## Baseline (reference — to be measured)

| Engine | tok/s (decode_bench) | Memory (protocol) | Startup |
|---|---|---|---|
| MTPLX | 101.1 (off) / 88.9 (thinking low) / 84.9 (thinking high) | peak_phys ~10.4 GB; Δswap 0 | ~30s |
| oMLX oQ3e | to be measured | to be measured | ~20s |
| Target (Final) | 130 (stretch) | MTPLX −4 GB | 15s |

Note: MTPLX's 110 tok/s came from a source without a protocol; replaced by the item 16 measurement (`docs/benchmarks/2026-12-10-decode-referencia.md`). The MTPLX decode arm varies by up to −20% when measured right after a previous battery, which is why the reference is always measured cold.
