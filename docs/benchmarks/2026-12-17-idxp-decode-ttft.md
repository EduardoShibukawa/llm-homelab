# IDXp — chained draft (decode) and chained batched prefill (TTFT)

Date: 2026-12-17, 05:00–09:00 (−03). Machine: M3 Max 48 GB, AC power for every measurement (`pmset` recorded before and after each server and test). Base: `7f35a59` (code = `judge-IDXo`). Binaries: base `/tmp/idxp/serve_base` (`git archive 7f35a59`), new `/tmp/idxp/serve_new`. Raw data and scripts: `/tmp/idxp/`.

## 1. Changes

### 1.1 Chained draft (`LLMH_IDXP_DRAFT_CHAIN`, on by default)

- **Problem (IDXo §8):** the next draft was only committed after the host read the verify's acceptance. That cost a round trip of ~0.3–0.4 ms per step. The draft depended on the acceptance in three places: the number `h` of history rows, the drafts' position (`base_pos + h + d`, via `select_mut`) and the token `last`.
- **Observation:** `base_pos` (= `cycle_mtp_offset + 1`) does not depend on the acceptance. The history rows do not depend on one another either: each one only projects K/V and does the append.
- **The draft CB of step n+1 is committed right behind the verify of step n**, from inside the chained verify's token source, before draft n finishes. It contains:
  1. `k_idxp_resolve`: computes on the GPU `h` (the prefix of drafts equal to the verify's argmax, the greedy rule) and `last = argmax[h]`, and copies the tokens of the history rows.
  2. `k_idxp_copy_sel`: picks by `h` the hidden of draft 0 (row `h` of the verify's `hyper`), the RoPE rows and the **position parameters** of the draft plans. The host first writes a table with the `k_prev + 1` candidates.
  3. Always `k_prev` history rows. Rows `h..k_prev` are computed too; they land in cache rows that the draft overwrites or that lie beyond the length. Then the `k_next` drafts, with the position parameters bound by buffer (`Recorder::replay_resolved_param_buffers`: `setBuffer` instead of `setBytes` on a `constant uint&` argument).
- **Every kernel of the history and draft plans reads the same bytes as the host path.** Bit-exact result: the tokens, the per-depth acceptances, the trunk state and the **MTP head's KV cache after each step** are identical with chaining on and off (§3).
- **Validity:** after the acceptance, the host checks that the real acceptance (with policy, stop token and budget) equals the GPU's prediction. If the chained draft does not serve (stop, budget, different `k`, policy change, unchained verify, `Cycle`), the next step waits for that CB and discards it. An `ensure!` checks `sel`/`last` read from the GPU against the host.
  - No CB is left hanging: prefill, reset, AR decode, `set_depth`, `trunk_mut` and `Drop` wait for the pending draft.
  - The tables written by the host are doubled (ping-pong), because the previous draft may still be reading the other copy.
- **Adaptive depth:** the controller picks the next step's `k` at the moment the chained draft is committed, one step earlier. The probes and the EMAs do not change.
- Chaining is only used when the MTP window does not need to slide and the candidates fall in the same SDPA (1-pass or 2-pass); otherwise, it falls back to the previous path.

### 1.2 Chained batched prefill (`LLMH_IDXP_PREFILL_PIPE`, **off** by default)

- **Idea:** encode and commit chunk i+1 while the GPU runs chunk i. The host only writes tokens, the QSA RoPE tables and the PLE scratch; all three got a double copy. If the hidden rows of chunk i are needed (MTP seeding window), the commit of i+1 waits for the readback.
- **Result:** bit-exact with serial (logits, hidden, GDN/KV state, indexer cache and the returned hidden rows) at 1K, 8K and 32K, with `hidden_from` at P−1, a 1537-row window and 0.
- **No wall-time gain:** the gap between chunks falls from ~490 to ~90 ms at 8K, but each chunk's GPU time grows by the same amount. In the throttled window (~1.1 GHz) the GPU is power-limited.
  - 8K ABBA A/B with 6 rounds, server window: ratio 0.999 (`/tmp/idxp/pipe_ab8k.log`).
  - In the battery (1 round), the ratios spread from 0.88 to 1.08.
  - That is why it stays off by default.

## 2. Diagnosis

- **Decode:** with the chained draft, wall time per step ≈ draft GPU + verify GPU. The "outside the GPU" part falls from ~0.33 ms to ~0 (1K adaptive at 1377 MHz: A 16.25 ms/step with draft 0.97 + verify 15.14; B 16.59 with 0.98 + 15.28 + 0.33 outside the GPU). The step is now GPU-bound.
- **Verify k=1** (`/tmp/idxo/prof/vprof_r2_1k.log`): the router costs +0.25 ms in the select, but its projection is 0.2 ms cheaper in the verify; the net is +0.08 ms. The MoE expert union adds +1.1 ms (gate_up +0.63, down +0.53) and is inherent: the verify's `hc_read_down` is already 0.85 ms faster. I found no bit-exact lever > 1%.
- **TTFT 8K** (`LLMH_IDXM_PROFILE_QSA=1`, `/tmp/idxp/prof8k.log`; GPU shares with synchronization between stages):

  | Stage | % of GPU |
  |---|---|
  | moe.gate_up | 20.5 |
  | gdn.in_proj | 16.7 |
  | moe.down | 10.2 |
  | sparse_attn | 8.5 (~10 ms per QSA layer per chunk) |
  | gdn.scan | 6.1 |
  | gdn.out_proj | 6.0 |
  | hc.down | 5.3 |
  | qkv_proj | 4.2 |
  | hc.up | 4.1 |
  | moe.shared | 4.0 |

  - Outside the trunk: MTP seeding takes 85 ms (1%) and the encode ~20 ms per chunk.
  - TTFT is ~99% trunk prefill.
  - Even zeroing the sparse attention, 8K would go from ~8.5 to ~7.8 s, above MTPLX (7.0 s). Closing the gap requires ~15% less GPU work in the trunk (MoE and GDN).

## 3. Identity and robustness (`/tmp/idxp/gates/status.txt`, AC, `lockf`, `--release`, `--test-threads=1`, 1148 MHz)

| Test | Result |
|---|---|
| `idxk_spec_identity` default / `LLMH_IDXO_CHAIN=0` / `LLMH_IDXP_DRAFT_CHAIN=0` / `LLMH_IDXP_PREFILL_PIPE=1` | `f3fdf74321a79fb7` in all four |
| legacy `idxk_spec_identity` | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` default / legacy | `f33bb1fa13d4e76b` / `f04a2a63e7bba900` |
| `idxp_chain_identity` (3 prompts × k=1/2/3 and depth script `1,2,3,2,1,1,3,3,2`) | on = off bit for bit in everything, including the MTP cache at each step; chaining used in 88–98% of the steps |
| `idxp_chain_discard_paths` | stop (pending draft discarded at the next prefill), verify turned off midway, chaining turned off midway, policy reset, `set_depth`, `drop` with a pending draft (78 ms): output identical to the reference |
| `idxp_prefill_pipe_ab` 1K/8K/32K × 3 `hidden_from` | bit-exact |
| `idxn_prefill_ab` 1K/8K | bit-exact |
| E1(b) (v15) | P3 26/256, decode_1k 41/256, det: same as recorded |

## 4. Paired same-process A/B (`idxp_spec_paired`, headline number)

- **Method:** one engine and the IDXo method, with the variant switched **in blocks of 5 steps**. The cycle of 10 is out of phase with the controller's probe, which runs every 12 steps; with blocks of 3 (cycle 6), the k=2 probes always fell on the same variant. Only steps 2–5 of each block count, the steady state: A uses the chained draft and chains the next one; B does neither. The ratio is taken at the same position of neighbouring blocks, with the same number of drafts. 6 rounds + 1 warm-up, 96 tokens; identical tokens in all of them.
- **Window:** throttled, 944–1121 MHz.

| Case | Clock | pairs | per-step ratio new/base (p50) |
|---|---|---|---|
| 1K nonce, adaptive | 1118 | 182 | **0.9867** |
| 1K nonce, k=1 | 1121 | 228 | **0.9812** |
| 1K code, adaptive | 1042 | 177 | **0.9869** |
| 8K nonce, adaptive | 1099 | 181 | 0.9958 |
| 32K, k=1 | 944 | 148 | **0.9840** |
| A/A 1K adaptive | 1104 | 176 | 0.9949 |
| A/A 8K adaptive | 995 | 178 | 1.0067 |

- Gain of 1.3–1.9% per step at 1K and 32K.
- At 8K the effect (0.4%) stays within the A/A noise.
- An earlier round, at 1377 MHz with blocks of 3, gave 0.982 at 1K adaptive (`/tmp/idxp/paired/ad1k.csv` was overwritten; log in section 4 of the report).

## 5. Alternated server: base × new × MTPLX (common protocol, port 8120, 120 s pause)

- **Order:** base_a → new_a → mtplx_a → new_b → base_b → mtplx_b, one server at a time under `lockf`. Client: `run_decode.py --ctx 1k 8k 32k --runs 3 --warmup 1`.
- **MTPLX:** `/tmp/idxo/mtplx_server.sh` (checkout `/tmp/mtplx-clean-v2`, `--ssd-session-cache off`).
- **Clock:** `gpufreq` during the whole session; mean of the samples with the GPU > 50% active.

| Server | Clock (MHz) | 1K | 8K | 32K |
|---|---|---|---|---|
| base_a | 1020 | 89.5 / 85.5 / 86.6 | 85.3 / 89.2 / 88.1 | 94.6 / 76.8 / 91.9 |
| new_a | 1214 | 98.5 / 100.0 / 105.0 | 102.6 / 108.9 / 92.8 | 95.2 / 90.7 / 94.1 |
| mtplx_a | 1137 | 69.0 / 79.8 / 77.5 | 73.7 / 78.4 / 81.6 | 72.9 / 75.9 / 68.9 |
| new_b | 1214 | 85.2 / 98.7 / 97.7 | 100.7 / 100.9 / 108.3 | 84.3 / 101.0 / 90.4 |
| base_b | 1214 | 97.4 / 99.5 / 96.4 | 95.6 / 94.0 / 98.6 | 92.8 / 93.5 / 103.9 |
| mtplx_b | 1150 | 75.0 / 76.0 / 73.0 | 84.4 / 87.0 / 77.4 | 81.8 / 75.8 / 79.0 |
| **median N=6, new** | | **98.60** | **101.76** | **92.41** |
| median N=6, base | | 92.95 | 91.60 | 93.13 |
| median N=6, MTPLX | | 75.48 | 80.03 | 75.88 |

| TTFT p50 | 1K | 8K | 32K |
|---|---|---|---|
| new | 1.10 s | 8.51 s | 33.42 s |
| base | 1.20 s | 8.80 s | 36.56 s |
| MTPLX | 1.06 s | 7.01 s | 37.94 s |

**Reading:**
- The window (~1.21 GHz) was below IDXo's r2 (~1.26 GHz) and base_a ran at 1020 MHz.
- Comparing only servers at 1214 MHz (ms/token from `spec:`):

  | ctx | base_b | new_a / new_b |
  |---|---|---|
  | 1K | 10.26 | 10.00 / 10.23 |
  | 8K | 10.45 | 9.74 / 9.91 |
  | 32K | 10.78 | 10.76 / 10.88 |

- The per-request noise (±8%) is larger than the ~1.5% effect; the number that measures the change is the paired one (§4).
- **Targets:**
  - 1K ≥ 100 (aiming for ≥ 103): **not reached**; median 98.6, servers 100.0 and 97.7.
  - 8K/32K with no loss: 8K 101.8; at 32K the medians tied with the base (92.4 against 93.1, within the noise).
  - TTFT 8K ≤ MTPLX: **not reached** (8.51 against 7.01 s).
  - Our decode is 23–27% above MTPLX, and our 32K TTFT 12% below theirs.

## 6. Commands

```sh
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=10240 cargo test --release -p gpu --test idxp_draft_chain idxp_chain_identity -- --ignored --nocapture --test-threads=1
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=10240 cargo test --release -p gpu --test idxp_draft_chain idxp_chain_discard_paths -- --ignored --nocapture --test-threads=1
/tmp/idxp/paired.sh ad1k LLMH_IDXP_ADAPTIVE=1 LLMH_IDXP_DEPTH=2 LLMH_IDXP_PROMPT=/tmp/idxk/idxj-p1k-nonce.txt LLMH_KV_CAP=10240   # LLMH_IDXP_AA=1: A/A
lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=32768 LLMH_IDXP_PROMPTS=decode_1k,prefill_8k,prefill_32k cargo test --release -p gpu --test idxp_prefill_pipe -- --ignored --nocapture --test-threads=1
COOL=120 /tmp/idxp/ab.sh /tmp/idxp/srv/r1 "1k 8k 32k" 3 "base_a|/tmp/idxp/serve_base|" "new_a|/tmp/idxp/serve_new|" "mtplx_a|mtplx|" \
  "new_b|/tmp/idxp/serve_new|" "base_b|/tmp/idxp/serve_base|" "mtplx_b|mtplx|"; python3 /tmp/idxo/agg.py /tmp/idxp/srv/r1
/tmp/idxp/gates.sh; /tmp/idxp/abgates.sh; /tmp/idxp/abgates14.sh
```
