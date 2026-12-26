---
kind: spec
id: LH-I001-S04
intent: LH-I001
milestone: M2b
title: "Real pi sessions: final A/B, the AGENTS.md gates and the decision"
state: approved        # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: antigravity
priority: 1
depends_on: [LH-I001-S02, LH-I001-S03, LH-I001-S05]
needs_mac: true
draft: S04-ab-final-e-gates.draft.md
# Earlier approval (spec_hash 0749c9abf210) fell: the verifier's log check was corrected.
approval:
  by: owner
  at: 2026-12-25T00:56:03Z
  spec_hash: d1975e36b0e9a2f4d41af16ca96514fc066f1b699d1a753a18fce4389f6e3c04
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEEwyq3sA8FvhHgJCRja7dSK
  quote: "Sim"   # reply to "Aprova as três?" (S03, S04 and S09; cmsg_01UxSukBWj4nVfUtqr2oC2zEBzLJgYiYCJLAe4H6i1p5Xp)
judge:
  verdict: ready_with_caveats
  family: openai
  model: codex-cli
  rubric: "RUBRIC v3 §C"
  spec_hash: d1975e36b0e9a2f4d41af16ca96514fc066f1b699d1a753a18fce4389f6e3c04
  at: 2026-12-24T23:52:37Z
  findings: https://github.com/EduardoShibukawa/llm-homelab/pull/61#issuecomment-8051477255
owner_only: true   # adds a runner workflow and changes the production preset; runs on the owner's Mac
pr: null
updated: 2026-12-26
---

# LH-I001-S04 — Real pi sessions: final A/B, the AGENTS.md gates and the decision

## Why

S02, S03 and S05 each promote or reject their own flags. M2b is ready for production only
when the combination holds on the scenario the owner cares about (`pi-real`, from S01) and
on the AGENTS.md gates, against the target table from S01, which the owner confirmed on 2026-12-22.
This SPEC runs that final check, writes the session limit the budget enforces, and decides.

## Scope

In:
1. **Final A/B on the runner**, on `main` after S02, S03 and S05: side A with their flags
   off (the behavior before them), side B with the production preset (item 4: the promoted
   flags and the session limit of item 3), 3 reps; it runs after items 3 and 4, so it
   measures what production runs: `pi-real3` (gate), `pi-real8` (stretch), session8k and session32k at cap 65536,
   batch8x8k, batch4x8k, batch8x2k, long44k, long44kx2, quality. Each row against the
   confirmed target table, which this SPEC writes as bench rules:

   | Scenario | Target (side B) | `ab_gate.py` rules |
   |---|---|---|
   | session8k at cap 65536 | decode 96 tok/s; cold TTFT for 10K 8.5 s; warm TTFT 1 s | `--min session.summary.decode_tok_s_median=96 --max session.summary.cold_t1_ttft_s=8.5 --max session.summary.warm_ttft_s_median=1` |
   | `pi-real3` | 40 tok/s per session; no stream error; no 400 under the cap; swap stable; pressure normal | `--min sessions.summary.decode_tok_s_median=40 --max sessions.summary.stream_errors=0 --max sessions.summary.http_400_under_cap=0 --max swap_delta_mb=0 --max metrics.peak.memory_pressure_level=1` |
   | `pi-real8` (stretch, Q2) | 150 tok/s in total | `--min sessions.summary.agg_tok_s=150` |
   | batch8x8k | wall 80 s, spread up to 20%; 8 of 8 ok | `--max batch.batch_wall_s=80 --max-spread batch.batch_wall_s=20 --min batch.successes=8` |
   | long44k | TTFT 49 s | `--max batch.ttft_admit_p95_ms=49000` |
   | session32k, batch4x8k, batch8x2k, long44kx2, quality | no errors; no metric worse than side A beyond the noise | `--max batch.errors=0` (batch rows), `--no-worse` on each metric of the row |
2. **AGENTS.md gates** on the runner: session 8192 and 32768 and quality (through
   `bench_ab.py`); 20-task coding run (`bench/run_llmh.py`, Q1); greenfield web with local
   vision (`scripts/greenfield_visual.py`, Q1); cold TTFT micro A/B (`scripts/ab_ttft.py`);
   `/metrics` telemetry checked against the bench (requests, admissions, memory ledger).
   The 20-task run, the greenfield run, the TTFT micro A/B and the telemetry check run in one
   new runner job, `llmh agent gates (Mac GPU)`, which prints
   `LLMH_AGENT_GATE {"gate":...,"sha":...,"passed":...,"result":{...}}` per gate, where
   `result` holds what was observed: `run_llmh` `{"tasks","completed","errors","solved"}`,
   `greenfield` `{"pages","vision_failures"}`, `ab_ttft` `{"reps","ttft_a_s","ttft_b_s"}`,
   `telemetry` `{"requests_bench","requests_metrics","admissions_bench","admissions_metrics",
   "ledger_sum_mb","ledger_total_mb"}`, and
   `LLMH_AGENT_GATE_SERVE preset=production fake=false` when it starts the real `serve`.
3. **The session limit:** how many `pi-real` sessions at 64K run without swap growth, and
   the budget setting that enforces it (new sessions wait in the queue instead of pushing
   the machine into swap). Written in the INTENT and in `docs/`. The bench records the
   sessions that waited as `metrics.final_admission.queued_total`.
4. **Production preset:** `scripts/serve.ts` and the `bench_ab.py` base preset get the
   promoted flags; one source for the preset if the review of #14 still asks for it.
5. **Report and decision:** `docs/benchmarks/` report with every row, the INTENT's criteria
   checked, and the decision: M2b ready, or the remaining gap with its reason.

Out: new engine features; any change that has not passed its own SPEC.

## Done when

- [ ] **AC-1** Every scenario of item 1 has a row `| final | <scenario> | run:<id> | met |`
      or `| final | <scenario> | run:<id> | gap: <reason> |` in the report. A `met` row
      passes the rules of its scenario in the table above. A `gap` row names a hardware limit
      with its arithmetic (`gap: hardware: ...`) or a follow-up SPEC (`gap: follow-up
      LH-Innn-Snn`); `pi-real8` is the only row that may miss without one of those (Q2).
- [ ] **AC-2** `llmh agent gates (Mac GPU)` passes on the PR's code, judged on its results:
      the 20-task run completes 20 of 20 with 0 errors (the number solved is reported); the
      greenfield run renders at least one page with 0 vision failures; the TTFT micro A/B has
      3 or more reps and the production preset's cold TTFT is at most 10% above the flags-off
      one; `/metrics` request and admission counts equal the bench's and the memory ledger
      sums to its total within 1 MB.
- [ ] **AC-3** The session limit is enforced by the budget: with one more session than the
      limit, new sessions queue (fake engine, and on the runner) and swap does not grow;
      the limit is written as `Session limit: <N> sessions at 64K` in the INTENT and in the
      report.
- [ ] **AC-4** `scripts/serve.ts` and the `bench_ab.py` base preset carry the promoted
      flags; `pi-real3` with the base preset alone has no 400 under the cap, no OOM and no
      stream error.
- [ ] **AC-5** Engine lib tests green on the Mac runner on the PR's code; 0 warnings.
- [ ] **AC-6** The INTENT's criteria are checked and it carries `M2b decision: ready` or
      `M2b decision: gap`, with the report link.
- [ ] **BC-1** Boundary check, real model and agent: the 20-task coding run of AC-2 drives
      the real `serve` with the production preset on the runner, not a fake server.

## Verifier

Run from the repo root in bash, on the PR head. Every command must exit 0. A Mac run counts
for "the PR's code" when it ran the head or an earlier commit of the PR whose `engine/`,
`scripts/`, `bench/` and `.github/` equal the head's (`same_code`), so a later commit that only
touches docs or intents, like the closing one, does not void the runs. A missing run id,
a run of another commit, a skipped or missing named test, or an AC with no named test that
ran is a failure. Run ids are recorded in the PR body as the variables used below; bench
artifacts last 14 days, so the verifier runs within 14 days of the last bench. The tools
`scripts/ab_gate.py` and the `engine pack gate (Mac GPU)` job come from S05 (slices 1 and 2).

```sh
head=$(git rev-parse HEAD)
t=$(mktemp -d)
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
rep=$(ls docs/benchmarks/*-m2b-s04-final.md) || exit 1
intent=intents/2026-12-22-m2b-prod-readiness/INTENT.md
# AC-1: rules per scenario, as in the Scope table
declare -A R=(
  [session8k]="--min session.summary.decode_tok_s_median=96 --max session.summary.cold_t1_ttft_s=8.5 --max session.summary.warm_ttft_s_median=1"
  [pi-real3]="--min sessions.summary.decode_tok_s_median=40 --max sessions.summary.stream_errors=0 --max sessions.summary.http_400_under_cap=0 --max swap_delta_mb=0 --max metrics.peak.memory_pressure_level=1"
  [pi-real8]="--min sessions.summary.agg_tok_s=150"
  [batch8x8k]="--max batch.batch_wall_s=80 --max-spread batch.batch_wall_s=20 --min batch.successes=8"
  [long44k]="--max batch.ttft_admit_p95_ms=49000"
  [session32k]="--no-worse session.summary.warm_ttft_s_median --no-worse session.summary.decode_tok_s_median"
  [batch4x8k]="--max batch.errors=0 --no-worse batch.batch_wall_s --no-worse batch.agg_tok_s"
  [batch8x2k]="--max batch.errors=0 --no-worse batch.batch_wall_s --no-worse batch.agg_tok_s"
  [long44kx2]="--max batch.errors=0 --no-worse batch.ttft_admit_p95_ms"
  [quality]="--no-worse quality.passed")
for sc in "${!R[@]}"; do
  row=$(grep "^| final | $sc | run:[0-9]* | " "$rep") || exit 1
  r=$(echo "$row" | grep -o 'run:[0-9]*' | cut -d: -f2)
  case $row in
    *"| met |"*) ab "$r" --reps 3 --all-ok ${R[$sc]} || exit 1 ;;
    *"| gap: hardware: "*|*"| gap: follow-up LH-I"[0-9][0-9][0-9]-S[0-9][0-9]*) ab "$r" --reps 3 || exit 1 ;;
    *"| gap: "*) [ "$sc" = pi-real8 ] && ab "$r" --reps 3 || exit 1 ;;
    *) exit 1 ;;
  esac
done
# AC-2 BC-1: one dispatch per gate on this code; the results are checked, not the flag alone
for g in run_llmh greenfield ab_ttft telemetry; do
  v=RUN_GATE_$(echo "$g" | tr a-z A-Z)
  l=$(job "${!v}" "llmh agent gates (Mac GPU)") || exit 1
  j=$(grep -o "LLMH_AGENT_GATE {\"gate\":\"$g\",.*}" "$l" | head -n 1 | sed 's/^LLMH_AGENT_GATE //')
  s=$(python3 - "$g" "$j" <<'PY'
import json, sys
g, d = sys.argv[1], json.loads(sys.argv[2])
r = d["result"]
ok = d["gate"] == g and d["passed"] is True and {
    "run_llmh": lambda: r["tasks"] == 20 and r["completed"] == 20 and r["errors"] == 0 and "solved" in r,
    "greenfield": lambda: r["pages"] >= 1 and r["vision_failures"] == 0,
    "ab_ttft": lambda: r["reps"] >= 3 and 0 < r["ttft_b_s"] <= r["ttft_a_s"] * 1.10,
    "telemetry": lambda: r["requests_bench"] == r["requests_metrics"] > 0
    and r["admissions_bench"] == r["admissions_metrics"]
    and abs(r["ledger_sum_mb"] - r["ledger_total_mb"]) <= 1,
}[g]()
if not ok:
    sys.exit(1)
print(d["sha"])
PY
  ) || exit 1
  same_code "$s" || exit 1
done
grep -q 'LLMH_AGENT_GATE_SERVE preset=production fake=false' "$(job "$RUN_GATE_RUN_LLMH" "llmh agent gates (Mac GPU)")" || exit 1
# AC-3 AC-4 (the `server` test runs on the Mac, in AC-5)
ab "$RUN_LIMIT" --reps 3 --all-ok --max swap_delta_mb=0 --min metrics.final_admission.queued_total=1 || exit 1
grep -Eq '^Session limit: [0-9]+ sessions at 64K' "$intent" || exit 1
grep -Eq '^Session limit: [0-9]+ sessions at 64K' "$rep" || exit 1
TMPDIR=$t python3 -m unittest -v scripts/test_bench_ab.py > "$t/u.log" 2>&1 || exit 1
ran "$t/u.log" test_base_preset_has_promoted_flags || exit 1
ab "$RUN_PRESET_PIREAL3" --reps 3 --all-ok --max sessions.summary.stream_errors=0 \
  --max sessions.summary.http_400_under_cap=0 || exit 1
# AC-5
lib "$RUN_LIB" session_limit_queues_new_sessions || exit 1
# AC-6
grep -Eq '^M2b decision: (ready|gap)' "$intent" || exit 1
grep -q "$(basename "$rep")" "$intent" || exit 1
```

`RUN_LIMIT` runs `pi-real8` with the limit set to fewer sessions; the report says which.

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud | every command exits 0 |
| Final A/B | `llmh bench (Mac GPU)`, scenarios of item 1, 3 reps | mac | AC-1 |
| AGENTS.md gates | `llmh agent gates (Mac GPU)`, one dispatch per gate | mac | AC-2, BC-1 |
| Session limit and preset | `llmh bench (Mac GPU)`, `pi-real8` over the limit and `pi-real3` with the base preset | mac | AC-3, AC-4 |
| Lib tests | `engine (Mac GPU)` | mac | AC-5 |

## Decision (A/B)

Ready when every gate passes and `pi-real3` meets its targets. If only the stretch
(`pi-real8`) misses, M2b is ready with the documented limit of sessions.

## Dependencies and order

Front matter: depends_on: LH-I001-S02, LH-I001-S03, LH-I001-S05; needs_mac: true; priority: 1.

- **S02, S03 and S05** must be `done`: this SPEC measures the flags they promoted.
- **S05** slices 1 and 2 give `ab_gate.py` and the pack gate job.
- **Q1** lets slice 1 version `bench/run_llmh.py`; the file is on the owner's Mac, so slice 1
  runs there or the owner pushes it.
- **Order inside this SPEC:** session limit (slice 3), then the production preset (slice 4),
  then the final A/B (slice 5) on that preset, then the AGENTS.md gates (slice 6) and the
  report (slice 7).
- **Runner:** the final A/B is about 11 runs of 3 reps per side; it queues behind any other
  GPU job (one at a time), and M2b decides conflicts with the qwen4 front.

## Size and risk

- Risk class: **high (a new runner workflow, the production preset and the session limit)**.
- 7 slices, the largest about 280 diff lines (limit 300, tests included); slice 1 splits by
  file if the versioned script passes 300 lines.

Touch files:

- `bench/run_llmh.py`
- `bench/run_llmh/` (task files, names known once read on the Mac)
- `.gitignore` (`!/bench/`, because the allowlist does not cover `bench/`)
- `.github/workflows/llmh-agent-gates.yml`
- `scripts/serve.ts`
- `scripts/bench_ab.py`
- `scripts/test_bench_ab.py`
- `engine/crates/server/src/batch_rt.rs`
- `docs/benchmarks/2026-12-XX-m2b-s04-final.md` (date of the run)
- `intents/2026-12-22-m2b-prod-readiness/INTENT.md`
- `intents/2026-12-22-m2b-prod-readiness/S04-ab-final-e-gates.spec.md` (state and closing commit only)

What was left out on purpose: new engine features; any flag that has not passed its own SPEC.

## Risks and rollback

| Failure | Limit | Rollback |
|---|---|---|
| The production preset makes a real session slower or fail | `pi-real3` with the base preset: 0 stream errors, 0 400 under the cap (AC-4); cold TTFT at most 10% above flags off (AC-2) | revert the preset commit |
| The session limit is too high and the Mac swaps | 0 MB of swap growth with one session over the limit (AC-3) | lower the limit by one and measure again; reverting the slice removes the queueing |
| The new runner job holds the GPU or fails to start | 240 minutes per dispatch; one gate per dispatch; it fails with a message when the vision model is missing | delete `llmh-agent-gates.yml` |
| `bench/run_llmh.py` is larger than expected | 300 diff lines per PR; above that it is split by file (1a, 1b) | revert the slice |

## Questions for the owner

The owner answered Q1 and Q2 on 2026-12-22. No question is open.

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| Q1 | May `bench/run_llmh.py` and its task files be versioned so the runner can run the 20-task gate, or does that gate stay manual on your Mac? | (a) version them, and the runner runs the gate; (b) the gate stays manual on the Mac | (a): the gate then runs with evidence and without the owner at the Mac | Yes: version `bench/run_llmh.py` and its task files so the runner runs the 20-task gate | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 8; yes/no question) | Scope 2, AC-2, DRAFT slice 1 |
| Q2 | If `pi-real8` misses its targets but `pi-real3` meets them, is M2b ready with "3 sessions at 64K" as the documented limit? | (a) yes, ready with that documented limit; (b) no, M2b waits for `pi-real8` | (a) | Yes: M2b is ready with "3 sessions at 64K" as the documented limit if only `pi-real8` misses | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 9; yes/no question) | Decision (A/B), AC-1 |
