---
kind: spec
id: LH-I001-S05
intent: LH-I001
milestone: M2b
title: "Prefill throughput when several sessions start at once"
state: judging        # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: duet
priority: 1
depends_on: [LH-I001-S01]
needs_mac: true
draft: S05-concurrent-prefill.draft.md
# Earlier approval (spec_hash bb344abf16bd) fell: the verifier's log check was corrected.
approval:
  by: null
  at: null
  spec_hash: null
  evidence: null
  quote: null
judge:
  verdict: null
  family: null
  model: null
  rubric: null
  spec_hash: null
  at: null
  findings: null
owner_only: true   # adds a runner workflow and edits another; runs on the owner's Mac
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/51
updated: 2026-12-24
---

# LH-I001-S05 — Prefill throughput when several sessions start at once

## Why

S01 found that 98.5% of an 8x8k wave is prefill (170.9 of 173.4 s, job 51106486871).
Two requests are admitted with a blocking prefill at the wave start; the other six are
prefilled one at a time, one 256-token chunk every 4 decode steps
(`server/src/batch_rt.rs`, `AdmissionScheduler`, `advance_pending_admission`). That
interleaved prefill runs at about 450 tok/s, while a blocking prefill of the same prompt
runs at about 850 to 900 tok/s and the MTPLX reference reaches about 1,150 tok/s at 8K.
Admitted slots barely decode meanwhile (0.2 to 2 tok/s), so clients see their first token
near the end of the wave, and the wall varies 3x between runs (100 to 293 s).

The target table from S01, confirmed by the owner on 2026-12-22, sets 8x8k at <= 80 s (80K prompt tokens at the reference
rate is about 70 s, the hardware floor) and cold prefill at >= 1,150 tok/s at 8K. Sarathi-
Serve ([arXiv:2403.02310](https://arxiv.org/abs/2403.02310)) is the reference for chunked
prefill mixed with decode: chunks large enough to keep the GPU busy, scheduled so that
decode does not stall.

Not in the INTENT's original SPEC list; added from the S01 numbers (Q1).

## Scope

In:
0. **Gate tools used by every M2b SPEC** (this SPEC runs first, Q1):
   - `scripts/ab_gate.py <summary.json> --sha <commit> [rules]` reads a `llmh bench`
     summary and exits 0 only when every rule holds; it prints one line
     `LLMH_AB_GATE {json}`. Rules: `--reps N` (each side has N reps), `--all-ok` (every run
     is ok), `--max METRIC=V` / `--min METRIC=V` (bound on the median of side B, or of side
     A when the run has no B), `--max-spread METRIC=PCT` (max minus min over the median of
     that side's reps), `--no-worse METRIC` (B is not worse than A by more than the noise), `--max-delta METRIC=V`
     (B minus A at most V), and `--baseline FILE` (compare side A of this run with side A of
     a baseline run, such as `main`, instead of with side B).
     **Noise** is the spread of side A's reps in the same run. A missing metric, a summary
     of another commit or a bad rule is a failure, never a pass.
   - An `engine pack gate (Mac GPU)` job (`workflow_dispatch`: branch, test target, test
     filter, `LLMH_*` env) that runs one pack test with `--ignored` and the pack under the
     GPU lock, and prints `LLMH_PACK_GATE {"sha":...,"test":...,"filter":...,"env":...}`.
1. **Config sweep, right after item 6 and with no other code change:** A/B on the runner of `LLMH_BATCH_PREFILL_CHUNK`
   (0 = blocking, 256, 1024, 2048) and `LLMH_BATCH_ADMISSION_STRIDE` (1, 4) on batch8x8k,
   batch4x8k and session8k at cap 65536, 3 reps each. If a setting meets the targets with
   no regression, it becomes the preset and the code items below shrink.
2. **Prefill metrics:** tokens per second per mode (blocking, interleaved), decode steps
   lost to prefill, and the first decoded token per slot in the wave summary (S01 gaps 3, 4);
   the bench records the wave's prefill rate as `batch.prefill_tok_s`.
3. **Larger chunks when nobody decodes** (behind `LLMH_PREFILL_ADAPTIVE_CHUNK=1`): while no
   slot is decoding, pending prompts prefill in chunks of up to the full prompt; once a slot
   decodes, chunks drop back to the size that keeps the time between its tokens at or under
   100 ms (Q2).
4. **Batched prefill of several pending prompts** (behind `LLMH_PREFILL_MULTI=1`, Plain engine
   only; under the Spec engine admission stays one prompt at a time): one step
   prefills chunks of up to N pending prompts together, so the MoE experts see more tokens
   per weight read; needs a multi-sequence prefill entry in the engine (today the trunk
   prefills one sequence at a time).
5. **Fair first token:** with several pending prompts, each gets its first token within a
   bounded wait, then the rest go shortest-first (Q3).
6. **Interleaved admission keeps the prefix cache.** Since llm-homelab #5 (on `main`
   2026-12-22), a prompt admitted in chunks (`advance_pending_admission` in
   `server/src/batch_rt.rs`) restores a cached prefix but never stores one: a cache miss that
   arrives while other sessions decode leaves nothing for its next turn, unlike the blocking
   path. The chunked path stores what the blocking path stores, for each engine:
   - **Plain engine:** the checkpoints of `prefill_with_cache` (`choose_checkpoint_len`,
     `store_checkpoint`, `capture_lm_snapshot` in `server/src/prefix_cache.rs`);
   - **Spec engine:** only under the Exact policy, as `run_job` does: the system checkpoint
     at `prefix_checkpoint_len` when full snapshots are on, and the whole prompt at the end
     (`capture_spec_snapshot`, `store_after_reset`); under other policies nothing, as today.

   A chunk ends at each checkpoint length, so the snapshot holds exactly that prefix. This is
   slice 3 and comes before the sweep (item 1), because the sweep's 256-token chunk runs this
   path, so warm-cache numbers would otherwise measure the gap.

Out: KV memory (S02, S03); decode speed per slot; changes to the prefill kernels themselves.

## Done when

- [ ] **AC-1** `ab_gate.py` passes a good summary and fails, naming the rule, on: a run not
      ok, a missing rep, a missing metric, a bound crossed, a B worse than A beyond the
      noise, a delta over the limit, a spread over the limit, a regression against a
      baseline run, and a summary of another commit.
- [ ] **AC-2** The wave summary and `/metrics` report prefill tokens per second per mode,
      decode steps lost to prefill and the first decoded token per slot.
- [ ] **AC-3** With several pending prompts, no prompt waits more than the bound for its
      first token while shorter prompts keep arriving (fake engine).
- [ ] **AC-4** The config sweep (item 1) is in the S01 report's follow-up: one row per
      scenario and setting, 21 rows, each with its `run:<id>`, and the decision. Every listed
      run passes `ab_gate.py --reps 3 --all-ok`.
- [ ] **AC-5** Engine lib tests green on the Mac runner on the PR's code, including the named
      tests of the adaptive chunk and, if built, the multi-prompt prefill; 0 warnings.
- [ ] **AC-6** batch8x8k, A/B 3x, flags off against on: 8 of 8 ok in every rep, p95 time
      between tokens at most 100 ms while others prefill (Q2), and either
      the wall median is at most 80 s with a spread of at most 20%, or the measured prefill
      rate is at least 1,150 tok/s (the hardware floor, so the gap is the hardware).
- [ ] **AC-7** session8k at cap 65536, A/B 3x: cold TTFT for 10K at most 8.5 s; warm TTFT
      and decode no worse than the noise.
- [ ] **AC-8** batch4x8k, batch8x2k and quality, A/B 3x: wall, aggregate tok/s and p95 time
      between tokens no worse than the noise, p95 time between tokens at most 100 ms (Q2), and
      quality passed not lower.
- [ ] **AC-9** A prompt admitted in chunks after a cache miss stores what the blocking path
      stores, for the Plain engine and for the Spec engine under the Exact policy (nothing
      under other policies), and the same session's next turn restores it instead of
      prefilling it again (fake engines).
- [ ] **AC-10** The `engine pack gate (Mac GPU)` job on `main` runs an existing pack test
      (`batch_engine_splitk_long_ctx_parity_and_step_time`) and prints its `LLMH_PACK_GATE`
      line.
- [ ] **AC-11** The INTENT carries `S05 decision: <preset|adaptive|multi> (<reason>)`.
- [ ] **BC-1** Boundary check, real GPU and pack: the greedy tokens of a prompt prefilled
      through each new path (adaptive chunk; multi-prompt if built) equal the
      single-stream prefill, byte for byte, in the pack gate job on the runner.

## Verifier

Run from the repo root in bash, on the PR head. Every command must exit 0. A Mac run counts
for "the PR's code" when it ran the head or an earlier commit of the PR whose `engine/`,
`scripts/`, `bench/` and `.github/` equal the head's (`same_code`), so a later commit that only
touches docs or intents, like the closing one, does not void the runs. A missing run id,
a run of another commit, a skipped or missing named test, or an AC with no named test that
ran is a failure. Run ids are recorded in the PR body as the variables used below; bench
artifacts last 14 days, so the verifier runs within 14 days of the last bench. This SPEC
builds `scripts/ab_gate.py` and the `engine pack gate (Mac GPU)` job (slices 1 and 2).

```sh
head=$(git rev-parse HEAD)
t=$(mktemp -d) || exit 1
# ran <log> <test>...: each named Rust or unittest test ran and passed
ran() { f=$1; shift; for n in "$@"; do
  grep -Eq "^test (.*::)?$n \.\.\. ok\$|^$n \(.*\) \.\.\. ok\$" "$f" || return 1; done; }
# job <run id> <workflow name>: the run succeeded; prints the path of its private log
job() { d=$(mktemp -d); gh run view "$1" --json conclusion,workflowName \
  -q "select(.conclusion==\"success\" and .workflowName==\"$2\") | \"ok\"" | grep -qx ok || return 1
  # --log prefixes each line with "job<TAB>step<TAB>time "; drop it so `ran` can match "^test"
  gh run view "$1" --log > "$d/raw" && cut -f3- "$d/raw" | sed 's/^[^ ]* //' > "$d/log" && echo "$d/log"; }
# same_code <sha>: <sha> is this commit, or an ancestor whose engine, scripts, bench and CI
# code equal this commit's (later commits only touched docs or intents, like the closing one)
same_code() { git merge-base --is-ancestor "$1" "$head" \
  && git diff --quiet "$1" "$head" -- engine scripts bench .github; }
# lib <run id> <test>...: `engine (Mac GPU)` passed on this code, ran the named tests, no warning
lib() { r=$1; shift; l=$(job "$r" "engine (Mac GPU)") || return 1
  same_code "$(gh run view "$r" --json headSha -q .headSha)" || return 1
  ! grep -q 'warning: ' "$l" || return 1; ran "$l" "$@"; }
# summary <run id>: download a llmh bench run; prints the path of its summary.json
summary() { job "$1" "llmh bench (Mac GPU)" >/dev/null || return 1; d=$(mktemp -d)
  gh run download "$1" -D "$d" >/dev/null || return 1; find "$d" -name summary.json | head -1; }
# ab <run id> <rules>: a llmh bench run of this code passes ab_gate.py
ab() { f=$(summary "$1") || return 1; shift
  s=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["git_sha"])' "$f")
  same_code "$s" || return 1
  python3 scripts/ab_gate.py "$f" --sha "$s" "$@"; }
# ab_main <run id> <rules>: a run of an ancestor of this commit (a baseline of `main`)
ab_main() { f=$(summary "$1") || return 1; shift
  s=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["git_sha"])' "$f")
  git merge-base --is-ancestor "$s" "$head" || return 1
  python3 scripts/ab_gate.py "$f" --sha "$s" "$@"; }
# pack <run id> <test> <env>: the pack gate ran this test with this env on this code
pack() { l=$(job "$1" "engine pack gate (Mac GPU)") || return 1
  s=$(grep -o "LLMH_PACK_GATE {\"sha\":\"[0-9a-f]*\",\"test\":\"[a-z0-9_]*\",\"filter\":\"$2\",\"env\":\"$3\"}" "$l" \
    | head -n 1 | sed 's/.*"sha":"\([0-9a-f]*\)".*/\1/')
  [ -n "$s" ] && same_code "$s" && ran "$l" "$2"; }
# envs <run id> <side a|b> <KEY> <VALUE>: that side of the bench run had this env
envs() { f=$(summary "$1") || return 1
  python3 -c 'import json,sys;sys.exit((json.load(open(sys.argv[1]))["env_"+sys.argv[2]] or {}).get(sys.argv[3])!=sys.argv[4])' "$f" "$2" "$3" "$4"; }
# AC-1
TMPDIR=$t python3 -m unittest -v scripts/test_ab_gate.py > "$t/u.log" 2>&1 || exit 1
ran "$t/u.log" test_passes_good_summary test_fails_run_not_ok test_fails_missing_rep \
  test_fails_missing_metric test_fails_bound test_fails_worse_than_noise test_fails_delta \
  test_fails_spread test_fails_against_baseline test_fails_other_commit || exit 1
# AC-2 AC-3 AC-9 (the AC-3 fake-engine test is pending_order_bounds_first_token_wait): the `server` crate compiles empty on Linux, so its tests run on the Mac
lib "$RUN_LIB" wave_summary_reports_prefill_rate_per_mode wave_summary_reports_lost_decode_steps \
  wave_summary_reports_first_token_per_slot pending_order_bounds_first_token_wait \
  interleaved_admission_stores_prefix_checkpoint interleaved_next_turn_restores_stored_prefix \
  interleaved_spec_admission_stores_exact_prefix interleaved_spec_admission_stores_nothing_off_exact \
  interleaved_admission_stores_same_entries_as_blocking interleaved_spec_next_turn_restores_stored_prefix \
  || exit 1
# AC-4: one row per scenario and setting, each run with that env; measured after slice 3
# the helpers set `f`, so the report has its own name
report=docs/benchmarks/2026-12-22-m2b-s01-baseline.md
for sc in batch8x8k batch4x8k session8k; do
  for set in "0 1" "256 1" "256 4" "1024 1" "1024 4" "2048 1" "2048 4"; do
    read -r c st <<< "$set"
    r=$(grep "^| sweep | $sc | chunk=$c stride=$st | run:[0-9]* |" "$report" | grep -o 'run:[0-9]*' | cut -d: -f2)
    [ -n "$r" ] && ab_main "$r" --reps 3 --all-ok || exit 1
    envs "$r" a LLMH_BATCH_PREFILL_CHUNK "$c" && envs "$r" a LLMH_BATCH_ADMISSION_STRIDE "$st" || exit 1
    python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["scenario"]!=sys.argv[2])' \
      "$(summary "$r")" "$sc" || exit 1
    [ "$sc" != session8k ] || envs "$r" a LLMH_BATCH_CAP 65536 || exit 1
  done
done
grep -q '^Sweep decision: ' "$report" || exit 1
# AC-5
lib "$RUN_LIB" adaptive_chunk_grows_while_no_slot_decodes adaptive_chunk_bounds_step_time || exit 1
# AC-6
ab "$RUN_AB_8X8K" --reps 3 --all-ok --min batch.successes=8 --max batch.errors=0 \
  --max batch.tpot_p95_ms=100 \
  && { ab "$RUN_AB_8X8K" --max batch.batch_wall_s=80 --max-spread batch.batch_wall_s=20 \
       || ab "$RUN_AB_8X8K" --min batch.prefill_tok_s=1150; } || exit 1
# AC-7
envs "$RUN_AB_S8K" a LLMH_BATCH_CAP 65536 && envs "$RUN_AB_S8K" b LLMH_BATCH_CAP 65536 || exit 1
ab "$RUN_AB_S8K" --reps 3 --all-ok --max session.summary.cold_t1_ttft_s=8.5 \
  --no-worse session.summary.warm_ttft_s_median --no-worse session.summary.decode_tok_s_median \
  || exit 1
# AC-8
for r in "$RUN_AB_4X8K" "$RUN_AB_8X2K"; do
  ab "$r" --reps 3 --all-ok --no-worse batch.batch_wall_s --no-worse batch.tpot_p95_ms \
    --no-worse batch.agg_tok_s --max batch.tpot_p95_ms=100 || exit 1; done
ab "$RUN_AB_QUALITY" --reps 3 --all-ok --no-worse quality.passed || exit 1
# "quality passed not lower", with no noise margin
python3 -c 'import json,sys
m={r["metric"]:r for r in json.load(open(sys.argv[1]))["metrics"]}["quality.passed"]
sys.exit(not m["B"]>=m["A"])' "$(summary "$RUN_AB_QUALITY")" || exit 1
# BC-1: one pack gate run per new path, with its flag on
pack "$RUN_GATE_ADAPTIVE" prefill_identity_adaptive_chunk LLMH_PREFILL_ADAPTIVE_CHUNK=1 || exit 1
if [ -n "${RUN_GATE_MULTI:-}" ]; then
  pack "$RUN_GATE_MULTI" prefill_identity_multi_prompt LLMH_PREFILL_MULTI=1 || exit 1
else
  grep -q '^Multi-prompt prefill: not built (' "$report" || exit 1
  ! git grep -q LLMH_PREFILL_MULTI -- engine || exit 1
fi
# AC-10: the pack gate job itself, on main
[ "$(gh run view "$RUN_GATE_MAIN" --json headBranch -q .headBranch)" = main ] || exit 1
l=$(job "$RUN_GATE_MAIN" "engine pack gate (Mac GPU)") || exit 1
grep -q '^LLMH_PACK_GATE {"sha":"[0-9a-f]*","test":"batch_engine_smoke","filter":"batch_engine_splitk_long_ctx_parity_and_step_time"' "$l" || exit 1
# AC-11
grep -Eq '^S05 decision: (preset|adaptive|multi) \(.+\)$' intents/2026-12-22-m2b-prod-readiness/INTENT.md || exit 1
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud | every command exits 0 |
| Gate tools | `python3 -m unittest -v scripts/test_ab_gate.py` (`bench-scripts` CI) | cloud | AC-1 tests pass |
| Config sweep | `llmh bench (Mac GPU)` with `--env-a`/`--env-b` per setting | mac | AC-4 |
| Prefill identity | `engine pack gate (Mac GPU)`, one run per new path | mac | BC-1 |
| Server unit tests | `engine (Mac GPU)` (the `server` crate compiles empty on Linux) | mac | AC-2, AC-3, AC-9 |
| Lib tests | `engine (Mac GPU)` | mac | AC-5 |
| A/B | `llmh bench (Mac GPU)`, 3 reps per scenario | mac | AC-6 to AC-8 |

## Decision (A/B)

Take the simplest change that meets the targets: a preset change from item 1 if it is
enough; otherwise the adaptive chunk; the batched multi-prompt prefill only if the others
fall short.

## Dependencies and order

Front matter: depends_on: LH-I001-S01; needs_mac: true; priority: 1.

- **S01** (`running`, report in #20) gives the scenarios, the bench job and the targets.
- **Order (Q1):** this SPEC runs before S02. S02 does not list it in `depends_on`, so S02
  can start once this one is approved and started; the owner approves this one first.
- **Gate tools for S02, S03 and S04:** item 0 (`ab_gate.py`, the pack gate job) is slice 1
  and 2 of this SPEC; their verifiers call it, so it reaches `main` before their A/B.
- **Runner:** one GPU job at a time on the Mac; the sweep (21 runs) and the A/B queue there
  with S02's work and the qwen4 front, and M2b decides conflicts (`docs/INTENT.md`).
- **Open PRs (2026-12-24):** llm-homelab #26 (qwen4 on Colab), #58 (docs) and #61 (these
  SPEC texts) edit no file under `engine/`; #26 queues on the same Mac runner, one GPU job at a
  time. An engine PR that opens later and touches the prefill plan: whoever merges second merges
  `main` and runs the Mac gates again.
- **CUDA front:** item 4 touches the trunk engine's prefill plan in `engine/crates/gpu`,
  never `engine/crates/cuda`.

## Size and risk

- Risk class: **high (engine prefill path and a new runner workflow; behind flags)**.
- 10 slices, the DRAFT's 10 tasks (1 and 2 are delivered by #51), the largest about 280 diff lines (limit 300, tests included). A slice that grows
  past 300 is split, not squeezed.

Touch files:

- `scripts/ab_gate.py`
- `scripts/test_ab_gate.py`
- `.github/workflows/bench-scripts.yml`
- `.github/workflows/engine-pack-gate.yml`
- `scripts/bench_ab.py`
- `scripts/bench_coding_agent.py`
- `engine/crates/server/src/batch_rt.rs`
- `engine/crates/server/src/metrics.rs`
- `engine/crates/gpu/src/metal_engine/prefill_api.rs`
- `engine/crates/gpu/src/prefill/pipeline.rs`
- `engine/crates/gpu/tests/batch_engine_smoke.rs`
- `scripts/serve.ts` (preset, only if item 1 changes it)
- `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`
- `intents/2026-12-22-m2b-prod-readiness/INTENT.md` (decision line only)
- `intents/2026-12-22-m2b-prod-readiness/S05-concurrent-prefill.spec.md` (state and closing commit only)

What was left out on purpose: no new bench scenario, no new prefill kernel, no change to the
decode path.

## Risks and rollback

| Failure | Limit | Rollback |
|---|---|---|
| Larger chunks slow the sessions that are decoding | p95 time between tokens at most 100 ms (AC-6, AC-8) | unset `LLMH_PREFILL_ADAPTIVE_CHUNK`; revert the preset |
| The multi-prompt prefill disturbs output or decode | 0 differing greedy tokens (BC-1); wall and p95 no worse than the noise (AC-8) | unset `LLMH_PREFILL_MULTI` |
| Interleaved admissions fill the prefix cache | at most `LLMH_PREFIX_CACHE_MAX_MB` (6,144) with LRU eviction; memory pressure stays normal in the A/B | revert slice 3 (one commit) |
| The pack gate job or `ab_gate.py` misbehaves | 90 minutes per dispatch, under the GPU lock; a bad rule or missing metric fails | revert the tools PR (#51): it removes the workflow and the script |

## Questions for the owner

The owner answered Q1 and Q2 on 2026-12-22. Q3 was not in that list; it takes the recommendation under the owner's standing instruction of the same day. No question is open.

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| Q1 | Should this SPEC go before S02 (it is what makes 8x8k and cold starts slow), or after it? | (a) before S02; (b) after S02 | (a): prefill is 98% of the 8x8k wave, so it moves the most targets first | Yes: S05 runs before S02 | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 2; the order this SPEC recommends) | Dependencies and order |
| Q2 | How much may an already running session slow down while others prefill: time between tokens up to 100 ms, or another bound? | (a) up to 100 ms; (b) another bound the owner names | (a) | Yes: time between tokens of a running session up to 100 ms while others prefill | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 7; the bound proposed in the question) | Scope 3, AC-6, AC-8 |
| Q3 | Non-blocking. With several sessions starting together, is it more important that each gets its first token soon, or that the whole batch finishes first? | (a) each gets its first token within a bounded wait; (b) the whole batch finishes first (shortest-first, as today) | (a): an agent client waits on its first token, and the confirmed targets have TTFT rows | (a) each gets its first token within a bounded wait | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEMtwiDaWYccN2eckFNtyUwK, "Vamos com suas sugestõe sempre, nao me pergunte coisa que não tem haver com blocker real, ou decisões arquiteturais" (2026-12-22 17:15 UTC), and chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEV1KaGBY2LZW8YTDRqpk659, "responda tudo nao precisa de mim" (17:22 UTC); a standing instruction, not an answer to this question shown to the owner: the answer is the recommendation, for the owner to check at the final approval | Scope 5, AC-3 |
