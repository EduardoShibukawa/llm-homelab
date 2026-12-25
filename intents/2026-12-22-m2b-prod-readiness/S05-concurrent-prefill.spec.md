---
kind: spec
id: LH-I001-S05
intent: LH-I001
milestone: M2b
title: "Prefill throughput when several sessions start at once"
state: questions        # draft | questions | judging | aligned | approved | running | blocked | done | dropped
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

The gate tools the M2b SPECs use (`scripts/ab_gate.py`, the `engine pack gate (Mac GPU)` job)
are already on `main` (#51) and are not part of what is left.

In:
1. **Config sweep, right after item 4 and with no other code change:** A/B on the runner of `LLMH_BATCH_PREFILL_CHUNK`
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
4. **Interleaved admission keeps the prefix cache** (on by default;
   `LLMH_PREFIX_CACHE_CHUNKED_STORE=0` restores the behavior before it). Since llm-homelab #5 (on `main`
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
   slice 1 and comes before the sweep (item 1), because the sweep's 256-token chunk runs this
   path, so warm-cache numbers would otherwise measure the gap.
5. **Fair first token** (Q3): with several pending prompts, none waits more than 80 s from
   arrival for its first token (the confirmed 8x8k wall target, applied to the first token);
   inside that bound they go shortest-first. Behind `LLMH_PREFILL_FAIR=1`.

Out: KV memory (S02, S03); decode speed per slot; changes to the prefill kernels themselves;
batched prefill of several prompts in one step (a follow-up SPEC if the sweep and the adaptive
chunk miss the 8x8k target).

## Done when

- [ ] **AC-2** The wave summary and `/metrics` report prefill tokens per second per mode,
      decode steps lost to prefill and the first decoded token per slot.
- [ ] **AC-3** No pending prompt waits more than 80 s for its first token while shorter prompts
      keep arriving (fake engine and clock), and on batch8x8k with the flags on the p95 first
      token is at most 80 s.
- [ ] **AC-4** The config sweep (item 1) is in the S01 report's follow-up: one row per
      scenario and setting, 21 rows, each with its `run:<id>`, and the decision. Every listed
      run passes `ab_gate.py --reps 3 --all-ok`.
- [ ] **AC-5** Engine lib tests green on the Mac runner on the PR's code, including the named
      tests of the adaptive chunk; 0 warnings.
- [ ] **AC-6** batch8x8k, A/B 3x, flags off against on: 8 of 8 ok in every rep, p95 time
      between tokens at most 100 ms (Q2), memory pressure normal, no swap growth, and one
      report line: `S05 8x8k: met` (wall median at most 80 s, spread at most 20%) or
      `S05 8x8k: hardware` (measured prefill rate at least 1,150 tok/s, so the gap to 80 s is
      the hardware floor).
- [ ] **AC-7** session8k at cap 65536, A/B 3x: cold TTFT for 10K at most 8.5 s; warm TTFT
      and decode no worse than the noise.
- [ ] **AC-8** A/B 3x, flags off against on: batch4x8k and batch8x2k have wall, aggregate tok/s
      and p95 time between tokens no worse than the noise, with p95 at most 100 ms (Q2);
      quality has passed not lower.
- [ ] **AC-9** A prompt admitted in chunks after a cache miss stores what the blocking path
      stores, for the Plain engine and for the Spec engine under the Exact policy (nothing
      under other policies), and the same session's next turn restores it instead of
      prefilling it again (fake engines); with `LLMH_PREFIX_CACHE_CHUNKED_STORE=0` it stores
      nothing, as before.
- [ ] **AC-11** The INTENT carries `S05 decision: <preset|adaptive> (<reason>)`.
- [ ] **BC-1** Boundary check, real GPU and pack: the greedy tokens of a prompt prefilled with
      the adaptive chunk equal the single-stream prefill, byte for byte, in the pack gate job.

## Verifier

Run from the repo root in bash, on the PR head. Every command must exit 0. A Mac run counts
for "the PR's code" when it ran the head or an earlier commit of the PR whose `engine/`,
`scripts/`, `bench/` and `.github/` equal the head's (`same_code`), so a later commit that only
touches docs or intents, like the closing one, does not void the runs. A missing run id,
a run of another commit, a skipped or missing named test, or an AC with no named test that
ran is a failure. Run ids are recorded in the PR body as the variables used below; bench
artifacts last 14 days, so the verifier runs within 14 days of the last bench. `scripts/ab_gate.py`
and the `engine pack gate (Mac GPU)` job are on `main` (#51).

```sh
head=$(git rev-parse HEAD)
t=$(mktemp -d) || exit 1
# ran <log> <test>...: each named Rust or unittest test ran and passed
ran() { f=$1; shift; for n in "$@"; do
  grep -Eq "^test (.*::)?$n \.\.\. ok\$|^$n \(.*\) \.\.\. ok\$" "$f" || return 1
  ! grep -Eq "^test (.*::)?$n \.\.\. ignored|^$n \(.*\) \.\.\. skipped" "$f" || return 1; done; }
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
# ran_ab <run id> <scenario>: an A/B of that scenario, flags off on A and set on B
ran_ab() { f=$(summary "$1") || return 1
  python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));sys.exit(not(d["scenario"]==sys.argv[2] and not d["env_a"] and d["env_b"]))' "$f" "$2" \
  || python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));c={"LLMH_BATCH_CAP":"65536"};a=d["env_a"];b=d["env_b"];sys.exit(not(d["scenario"]==sys.argv[2]=="session8k" and a==c and b and b!=c))' "$f" "$2"; }
# envs <run id> <side a|b> <KEY> <VALUE>: that side of the bench run had this env
envs() { f=$(summary "$1") || return 1
  python3 -c 'import json,sys;sys.exit((json.load(open(sys.argv[1]))["env_"+sys.argv[2]] or {}).get(sys.argv[3])!=sys.argv[4])' "$f" "$2" "$3" "$4"; }
# AC-2 AC-3 AC-9: the `server` crate compiles empty on Linux, so its tests run on the Mac
lib "$RUN_LIB" wave_summary_reports_prefill_rate_per_mode wave_summary_reports_lost_decode_steps \
  wave_summary_reports_first_token_per_slot pending_order_bounds_first_token_wait \
  interleaved_admission_stores_prefix_checkpoint interleaved_next_turn_restores_stored_prefix \
  interleaved_spec_admission_stores_exact_prefix interleaved_spec_admission_stores_nothing_off_exact \
  interleaved_admission_stores_same_entries_as_blocking interleaved_spec_next_turn_restores_stored_prefix \
  interleaved_admission_stores_nothing_with_flag_off \
  || exit 1
# AC-4: one row per scenario and setting, each run with that env; measured after slice 1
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
# AC-6 AC-3
ran_ab "$RUN_AB_8X8K" batch8x8k || exit 1
ab "$RUN_AB_8X8K" --reps 3 --all-ok --min batch.successes=8 --max batch.errors=0 \
  --max batch.tpot_p95_ms=100 --max batch.ttft_admit_p95_ms=80000 \
  --max metrics.peak.memory_pressure_level=1 --max swap_delta_mb=0 || exit 1
case $(grep -E '^S05 8x8k: (met|hardware)' "$report") in
  "S05 8x8k: met"*) ab "$RUN_AB_8X8K" --max batch.batch_wall_s=80 --max-spread batch.batch_wall_s=20 || exit 1 ;;
  "S05 8x8k: hardware"*) ab "$RUN_AB_8X8K" --min batch.prefill_tok_s=1150 || exit 1 ;;
  *) exit 1 ;;
esac
# AC-7
ran_ab "$RUN_AB_S8K" session8k || exit 1
envs "$RUN_AB_S8K" a LLMH_BATCH_CAP 65536 && envs "$RUN_AB_S8K" b LLMH_BATCH_CAP 65536 || exit 1
ab "$RUN_AB_S8K" --reps 3 --all-ok --max session.summary.cold_t1_ttft_s=8.5 \
  --no-worse session.summary.warm_ttft_s_median --no-worse session.summary.decode_tok_s_median \
  || exit 1
# AC-8
ran_ab "$RUN_AB_4X8K" batch4x8k && ran_ab "$RUN_AB_8X2K" batch8x2k && ran_ab "$RUN_AB_QUALITY" quality || exit 1
for r in "$RUN_AB_4X8K" "$RUN_AB_8X2K"; do
  ab "$r" --reps 3 --all-ok --no-worse batch.batch_wall_s --no-worse batch.tpot_p95_ms \
    --no-worse batch.agg_tok_s --max batch.tpot_p95_ms=100 || exit 1; done
ab "$RUN_AB_QUALITY" --reps 3 --all-ok --no-worse quality.passed || exit 1
# "quality passed not lower", with no noise margin
python3 -c 'import json,sys
m={r["metric"]:r for r in json.load(open(sys.argv[1]))["metrics"]}["quality.passed"]
sys.exit(not m["B"]>=m["A"])' "$(summary "$RUN_AB_QUALITY")" || exit 1
# BC-1
pack "$RUN_GATE_ADAPTIVE" prefill_identity_adaptive_chunk LLMH_PREFILL_ADAPTIVE_CHUNK=1 || exit 1
# AC-11
grep -Eq '^S05 decision: (preset|adaptive) \(.+\)$' intents/2026-12-22-m2b-prod-readiness/INTENT.md || exit 1
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud | every command exits 0 |
| Config sweep | `llmh bench (Mac GPU)` with `--env-a`/`--env-b` per setting | mac | AC-4 |
| Prefill identity | `engine pack gate (Mac GPU)`, the adaptive chunk | mac | BC-1 |
| Server unit tests | `engine (Mac GPU)` (the `server` crate compiles empty on Linux) | mac | AC-2, AC-3, AC-9 |
| Lib tests | `engine (Mac GPU)` | mac | AC-5 |
| A/B | `llmh bench (Mac GPU)`, 3 reps per scenario | mac | AC-6 to AC-8 |

## Decision (A/B)

Take the simplest change that meets the targets: a preset change from item 1 if it is
enough; otherwise the adaptive chunk. If both fall short, `S05 8x8k: hardware` or a follow-up
SPEC records the gap.

## Dependencies and order

Front matter: depends_on: LH-I001-S01; needs_mac: true; priority: 1.

- **S01** gives the scenarios, the bench job and the targets; the gate tools are on `main` (#51).
- **Order with S02 (Q1, and the INTENT's order S05 then S02):** S02 does not wait for this SPEC
  in `depends_on`, and its bench slice is already on `main` (#62). Both edit `batch_rt.rs`, so
  S05's engine PRs merge first; an S02 engine PR merges after them and reruns its Mac gates.
- **Runner:** one GPU job at a time on the Mac; the sweep (21 runs) and the A/B queue there
  with S02's work and the qwen4 front, and M2b decides conflicts (`docs/INTENT.md`).
- **Open PRs (2026-12-24):** llm-homelab #26 (qwen4 on Colab), #58 (docs) and #61 (these
  SPEC texts) edit no file under `engine/`; #26 queues on the same Mac runner, one GPU job at a
  time. An engine PR that opens later and touches the prefill plan: whoever merges second merges
  `main` and runs the Mac gates again.
- **CUDA front:** nothing here touches `engine/crates/cuda`.

## Size and risk

- Risk class: **high (engine prefill path; behind flags)**.
- 6 slices (the DRAFT's 6 tasks), each useful alone, the largest about 260 diff lines (limit
  300, tests included). A slice that grows past 300 is split, not squeezed.

Touch files:

- `scripts/bench_ab.py`
- `scripts/bench_coding_agent.py`
- `engine/crates/server/src/batch_rt.rs`
- `engine/crates/server/src/metrics.rs`
- `engine/crates/gpu/tests/batch_engine_smoke.rs`
- `scripts/serve.ts` (preset, only if item 1 changes it)
- `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`
- `intents/2026-12-22-m2b-prod-readiness/INTENT.md` (decision line only)
- `intents/2026-12-22-m2b-prod-readiness/S05-concurrent-prefill.spec.md` (state and closing commit only)

What was left out on purpose: no batched multi-prompt prefill, no new bench scenario, no new prefill kernel, no change to the
decode path.

## Risks and rollback

| Failure | Limit | Rollback |
|---|---|---|
| Larger chunks slow the sessions that are decoding | p95 time between tokens at most 100 ms (AC-6, AC-8) | unset `LLMH_PREFILL_ADAPTIVE_CHUNK`; revert the preset |
| The fair order makes the whole batch finish later | wall no worse than the noise (AC-8) and the 8x8k line of AC-6 | unset `LLMH_PREFILL_FAIR` |
| Interleaved admissions fill the prefix cache and press memory | at most `LLMH_PREFIX_CACHE_MAX_MB` (6,144), memory pressure normal and no swap growth (AC-6) | `LLMH_PREFIX_CACHE_CHUNKED_STORE=0`, tested by AC-9 |
| A runner job hangs or fails | the job timeouts (90 and 240 minutes), one GPU job at a time; a failed run counts as missing | dispatch again; nothing on the Mac to undo |

## Questions for the owner

The owner answered Q1 and Q2 on 2026-12-22. **Q3 is open:** it was never put to the owner. The text
above assumes the recommendation (a); with (b), item 5 and AC-3 are removed.

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| Q1 | Should this SPEC go before S02 (it is what makes 8x8k and cold starts slow), or after it? | (a) before S02; (b) after S02 | (a): prefill is 98% of the 8x8k wave, so it moves the most targets first | Yes: S05 runs before S02 | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 2; the order this SPEC recommends) | Dependencies and order |
| Q2 | How much may an already running session slow down while others prefill: time between tokens up to 100 ms, or another bound? | (a) up to 100 ms; (b) another bound the owner names | (a) | Yes: time between tokens of a running session up to 100 ms while others prefill | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 7; the bound proposed in the question) | Scope 3, AC-6, AC-8 |
| Q3 | With several sessions starting together, is it more important that each gets its first token soon (at most 80 s), or that the whole batch finishes first? | (a) each gets its first token within 80 s; (b) the whole batch finishes first (shortest-first, as today) | (a): an agent client waits on its first token | open | — | Scope 5, AC-3 |
