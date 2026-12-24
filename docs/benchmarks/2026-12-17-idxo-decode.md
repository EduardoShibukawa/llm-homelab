# IDXo — server decode: chained verify and A/B against MTPLX in the same window

Date: 2026-12-17, 01:30–04:45 (−03). Machine: M3 Max 48 GB, AC power for every measurement (`pmset` recorded before and after each server and each test). Base: `666fb42` (`judge-IDXn`). Binaries: base `/tmp/idxo/base/serve` (clean tree at `666fb42`); new `/tmp/idxo/new1/serve` (IDXo tree; chained verify on by default). Raw data and scripts: `/tmp/idxo/`.

## 1. Where the step's ms go (lever 1)

`idxk_spec_identity::spec_step_decomposition`, production (adaptive), server prompts with nonce (1K `idxj-p1k-nonce`, 8K `p8k-nonce` = `prefill_8k` with nonce), 128 tokens, 3 repetitions:

| Config | Clock | ctx | ms/step | draft (GPU) | verify (GPU) | outside the GPU/step | ms/token |
|---|---|---|---|---|---|---|---|
| base | 1301 MHz | 1K | 17.00–17.55 | 1.36–1.44 (1.06–1.14) | 15.3–15.9 (14.8–15.3) | 1.02–1.41 | 8.97–9.54 |
| base | 1301 MHz | 8K | 17.47–18.13 | 1.40–1.41 (1.10) | 16.1–16.7 (15.6–15.9) | 0.82–1.12 | 9.63–9.85 |
| new, `LLMH_IDXO_CHAIN=0` | 1284 MHz | 1K | 17.49–17.57 | 1.39–1.45 (1.09–1.15) | 15.8–15.9 (15.4) | 0.97–0.99 | 9.38–9.50 |
| new, `LLMH_IDXO_CHAIN=0` | 1284 MHz | 8K | 17.30–18.14 | 1.41–1.50 (1.07–1.20) | 15.6–16.6 (15.1–16.1) | 0.80–1.09 | 9.54–9.86 |
| **new (default)** | 1310 MHz | 1K | 16.49–17.12 | 1.35–1.71 (1.05) | 14.5–15.5 (14.3–15.5) ¹ | **0.58–1.18** | **8.70–9.30** |
| **new (default)** | 1310 MHz | 8K | 17.39–18.10 | 1.40–1.88 (1.09–1.21) | 16.0–16.2 (15.9–16.0) ¹ | **0.37–0.91** | **9.38–9.59** |

¹ In chained mode, "verify GPU" includes the CB's wait on the PLE event (measured separately at ~0.06 ms per step).

Host profile on the server (`LLMH_HOST_PROF=1`, base, 1278 MHz), per step:
- PLE gather on the CPU (`vf_ple_gather`): 200–490 µs. It sits on the critical path between the end of the draft and the verify's commit, because the rows of the 12.8 GB sidecar for the draft positions are cold (the prefetch only covers `last`).
- `vf_commit_wait − vf_gpu` (commit latency + wake-up): 600–960 µs.
- verify encode: 420–480 µs (already overlapped with the draft since IDXi).

Profile conclusion: ~1 ms of each 17–18 ms step stays outside the GPU, and ~0.3–0.5 ms of that is the cold PLE gather plus a whole CB round trip between the draft and the verify. The rest of the step is GPU (verify k=1 ≈ 1.13× an M=1 decode, see `IDXj`/`IDXn`).

## 2. The change: chained verify (`LLMH_IDXO_CHAIN`, on by default)

- The PLE only enters at layer 1 (`ple_layer_ids = [2]`, 1-indexed). The verify plan gains a "gated" variant (`plan::schedule_concurrent_gated`). In it, every dispatch that reads the PLE buffer, or depends on it through any RAW/WAW/WAR edge, goes to the end. Layer 0, the embedding and the rest of the independent prefix come first.
- In the greedy speculative loop, the verify CB is built and **committed right after the draft CB**, before the draft finishes. The CB's structure is: a GPU copy of the draft tokens into rows 1..k (`k_idxo_verify_copy_tokens`), the independent prefix, `encodeWaitForEvent(MTLSharedEvent, v)` and the PLE-dependent suffix.
- While the GPU finishes the draft and runs layer 0, the CPU waits for the draft, reads the tokens, does the PLE gather, writes the rows and signals the event. The CB round trip between the draft and the verify disappears, and the PLE gather is hidden behind layer 0.
- Every kernel reads exactly the same bytes, so the result is bit-exact (§4). IDXk had discarded a "gate" built with a spin on a shared buffer: the GPU did not see the CPU's write. `MTLSharedEvent` is the supported mechanism and was validated for coherence (`idxo_event_probe`, 0 of 200 repetitions with stale data).
- Safety: a guard signals the event on any exit (error or panic), so a CB is never left hanging. If the token source fails after the commit, the engine is reset (a new prefill is required) and the error propagates. The test `idxo_chain_abort_paths` covers that path.
- Waiting by status polling was **not** implemented. IDXk's probe (`wait_mode_probe`) showed no gain (blocking 16–17 µs against spin 19 µs), and the coordinator asked not to turn on spin without a winning A/B.

## 3. Paired same-process A/B (headline number)

`tests/idxo_decode_paired.rs::idxo_spec_paired`. Two engines in the same process make each step ~200 ms slower on this machine (weight residency alternates between them; measured and discarded). That is why the test uses **one engine** and alternates the variant step by step, with the runtime switch `set_chained_verify`, which does not change the output. The phase flips every round. The ratio is taken between neighbouring steps with the same number of drafts, which cancels clock drift. 6 rounds + 1 warm-up, 64 tokens. In all of them, the tokens were identical across rounds and variants.

| Case | Clock | pairs | per-step ratio new/base (p50) | ms/token new / base |
|---|---|---|---|---|
| 1K nonce, fixed k=1 | 1377 | 108 | **0.9856** | 9.548 / 9.725 (0.982) |
| 1K nonce, fixed k=2 | 1146 | 96 | **0.9873** | 10.874 / 10.953 (0.993) |
| 8K nonce, fixed k=1 | 1149 | 108 | **0.9762** | 9.847 / 10.094 (0.976) |
| 32K (`prefill_32k`), fixed k=1 | 1243 | 68 | **0.9826** | 9.958 / 10.184 (0.978) |
| 1K nonce, adaptive (production) | 989 | 85 | **0.9816** | ² |
| 1K code, adaptive | 1050 | 90 | **0.9832** | ² |
| 8K nonce, adaptive | 1051 | 87 | **0.9849** | ² |
| **A/A** 1K nonce, k=1 | 1377 | 108 | 0.9951 | 9.574 / 9.575 (1.000) |
| **A/A** 8K nonce, adaptive | 1144 | 81 | 1.0062 | 10.333 / 10.307 (1.003) |

² With the adaptive controller shared between the variants, the aggregated ms/token per variant depends on how many k=2 steps fell on each side. Only the per-pair ratio with the same k counts.

**Reading:** the chained verify cuts the wall cost per step by **1.3–2.4%** (p50 0.976–0.987) at 1K, 8K and 32K, with fixed and adaptive k. The A/A control stays at 0.995–1.006. In the decomposition, "outside the GPU" falls from ~0.8–1.0 ms to ~0.4–0.6 ms per step.

## 4. Identity

| Test | Expected | Measured |
|---|---|---|
| `idxk_spec_identity` default (chained) | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| `idxk_spec_identity` with `LLMH_IDXO_CHAIN=0` | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| legacy `idxk_spec_identity` (`LLMH_IDXM_LEGACY_QSA=1`) | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` default | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` |
| legacy `idxj_verify_identity` | `f04a2a63e7bba900` | `f04a2a63e7bba900` |

## 5. Alternated server: base × new × MTPLX (common protocol, port 8119; MTPLX 8120)

Servers running one at a time, under `lockf`. Client: `run_decode.py --ctx 1k 8k 32k --runs 3 --warmup 1`. Ours uses `LLMH_SPEC_LOG=1`. MTPLX is the checkout `/tmp/mtplx-clean-v2` (read-only), venv `venv-2.13.3`, with the arguments and environment of the LaunchAgent `local.mtplx.qwen4`, except: `--model-id qwen4`, port 8120, `--ssd-session-cache off` (the nonce already prevents reuse, and the disk cache would give TTFT an advantage) and cwd in `/tmp/idxo`. Clock: `gpufreq.py … 250` during the whole session; the mean is over the samples with the GPU > 50% active within each server (includes the prefill).

### Round r2 (03:55–04:32, 120 s pause between servers) — main

Order: base_c → new_c → mtplx_c → new_d → base_d → mtplx_d.

| | Clock (MHz) | 1K tok/s | 8K tok/s | 32K tok/s | TTFT 8K | TTFT 32K |
|---|---|---|---|---|---|---|
| base_c | 1100 | 92.0 / 83.5 / 89.4 | 96.9 / 85.3 / 102.4 | 82.9 / 91.3 / 83.3 | | |
| new_c | 1259 | 90.9 / 97.8 / 96.8 | 102.5 / 112.2 / 93.7 | 98.0 / 96.9 / 104.6 | | |
| mtplx_c | 1211 | 75.6 / 78.2 / 85.7 | 77.3 / 82.6 / 84.0 | 83.9 / 69.1 / 85.5 | | |
| new_d | 1276 | 98.9 / 103.2 / 99.3 | 97.8 / 100.8 / 106.9 | 92.9 / 95.1 / 95.2 | | |
| base_d | 1268 | 93.1 / 97.2 / 97.5 | 93.8 / 102.5 / 92.7 | 91.8 / 93.8 / 96.0 | | |
| mtplx_d | 1211 | 75.8 / 77.1 / 77.9 | 82.2 / 69.9 / 96.1 | 71.2 / 90.9 / 67.7 | | |
| **median of the 6, new** | | **98.37** | **101.68** | **96.08** | 8.05 s | 32.82 s |
| median of the 6, base | | 92.52 | 95.36 | 91.55 | 8.39 s | 34.63 s |
| median of the 6, MTPLX | | 77.47 | 82.42 | 77.56 | 6.93 s | 35.80 s |

TTFT 1K: new 1.06 s, base 1.12 s, MTPLX 0.86 s.

Per server (`spec:` lines, without the warm-up), ms/step and tokens/step:

| ctx | server | ms/step | ms/token | tok/step | drafted/step |
|---|---|---|---|---|---|
| 1K | base_d | 17.35 | 10.29 | 1.658 | 1.05 |
| 1K | new_d | 16.76 | 10.06 | 1.658 | 1.05 |
| 8K | base_d | 17.67 | 10.66 | 1.658 | 1.08 |
| 8K | new_d | 17.34 | 9.91 | 1.750 | 1.08 |
| 32K | base_d | 18.13 | 10.65 | 1.703 | 1.05 |
| 32K | new_c | 17.56 | 10.19 | 1.800 | 1.11 |

### Round r1 (02:03–02:24, no pauses; throttled window)

Order: new_a (1248 MHz) → base_a (948) → mtplx_a (1001) → base_b (1098) → new_b (1084) → mtplx_b (1033).

| median of the 6 | 1K | 8K | 32K | TTFT 8K | TTFT 32K |
|---|---|---|---|---|---|
| new | 93.83 | 92.07 | 92.99 | 8.47 s | 35.51 s |
| base | 94.18 | 86.84 | 86.91 | 9.22 s | 39.85 s |
| MTPLX | 77.56 | 77.03 | 72.06 | 7.93 s | 40.74 s |

### Server reading

- **Noise.** tok/s per request varies ±8% within the same server, because the nonce changes the text and the acceptance (tokens/step from 1.6 to 2.0). The clocks also varied from 948 to 1276 MHz between servers. That is why the headline number is the paired A/B ratio (§3). On the server, the expected effect (~2%) does not separate from the request-to-request noise.
- **Round r2, the coolest (~1.26 GHz):**
  - 8K ≥ 95 target: reached, median 101.7 with N=6 (servers 102.5 and 100.8).
  - 1K ≥ 100 target: not reached, median 98.4 (servers 96.8 and 99.3). The base came in at 92.5 / 95.4 / 91.6 in the same window.
- **Round r1, throttled (~0.95–1.25 GHz):** nobody reaches the targets.
- **MTPLX in the same window:** decode 16–22% below ours at 1K, 8K and 32K in both rounds. TTFT: MTPLX is faster at 1K (0.86 against 1.06 s) and at 8K (6.9 against 8.1 s); ours is faster at 32K (32.8 against 35.8 s in r2; 35.5 against 40.7 s in r1).

## 6. Commands

```sh
# alternated server (r2): base, new, MTPLX, 120 s pause
COOL=120 /tmp/idxo/ab.sh /tmp/idxo/srv/r2 "1k 8k 32k" 3 "base_c|/tmp/idxo/base/serve|" "new_c|/tmp/idxo/new1/serve|" \
  "mtplx_c|mtplx|" "new_d|/tmp/idxo/new1/serve|" "base_d|/tmp/idxo/base/serve|" "mtplx_d|mtplx|"
python3 /tmp/idxo/agg.py /tmp/idxo/srv/r2
# paired A/B (A = chained, B = off; LLMH_IDXO_AA=1 for A/A)
/tmp/idxo/paired.sh ad8k LLMH_IDXO_ADAPTIVE=1 LLMH_IDXO_DEPTH=2 LLMH_IDXO_PROMPT=/tmp/idxo/p8k-nonce.txt LLMH_KV_CAP=10240
# decomposition
/tmp/idxo/run_t.sh /tmp/idxo/prof/decomp_chain idxk_spec_identity spec_step_decomposition \
  LLMH_IDXK_PROMPTS=/tmp/idxk/idxj-p1k-nonce.txt,/tmp/idxo/p8k-nonce.txt LLMH_IDXK_TOKENS=128 LLMH_IDXK_REPS=3
```
