---
kind: spec
id: LH-I001-S02
intent: LH-I001
milestone: M2b
title: "One KV budget: on-demand paged KV and a preempt that requeues"
state: running         # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: antigravity
priority: 1
depends_on: [LH-I001-S01]
needs_mac: true
draft: S02-kv-sob-demanda.draft.md
# Earlier approval (spec_hash f9b2ab4c48dd) fell: the verifier's log check was corrected.
approval:
  by: owner
  at: 2026-12-24T23:43:18Z
  spec_hash: 4690deaac1b8561b162c007c36302c60c190bb5830cc0478b3ed52cfab7dbcf7
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEDUU1WMuJBrtUU7VUdf8ass
  quote: "Ok"   # reply to "Aprova a S02 do M2b?" (cmsg_01UxSukBWj4nVfUtqr2oC2zE3xzr8CNymxPsKW8gESpXpX)
judge:
  verdict: ready_with_caveats
  family: openai
  model: codex-cli
  rubric: "RUBRIC v3 §C"
  spec_hash: 4690deaac1b8561b162c007c36302c60c190bb5830cc0478b3ed52cfab7dbcf7
  at: 2026-12-24T23:23:00Z
  findings: https://github.com/EduardoShibukawa/llm-homelab/pull/61#issuecomment-8049848527
owner_only: true   # its gates and benches run on the owner's Mac GPU runner
pr: null
updated: 2026-12-26
---

# LH-I001-S02 — One KV budget: on-demand paged KV and a preempt that requeues

## Why

The S01 baseline ([report](../../docs/benchmarks/2026-12-22-m2b-s01-baseline.md)) showed
that the 8x8k bench is slow because of prefill, not KV memory (the batch pool is 3.1 GB).
KV memory matters for the scenario the owner cares about, `pi-real`: 3 sessions (gate) to 8
(stretch) that grow to 64K tokens each. Today three KV stores are sized before any request
arrives:

| Store | Sized by | Size at today's defaults |
|---|---|---|
| Single-stream (trunk) KV and QSA indexer keys | `qsa_context_cap_for_model` (`gpu/src/plan/mod.rs`): `min(max_pos, LLMH_KV_BUDGET_MB / 27.5 KB)`, clamped to 262,144 | up to about 7.2 GB when `LLMH_KV_CAP` is unset |
| Batch pool contiguous KV | `num_slots x cap x 20 KB` (`gpu/src/batch_engine/pool.rs`) | 2.6 GB at 8 x 16K; 10.7 GB at 8 x 64K |
| Batch pool pages (`LLMH_PAGED_KV=1`) | up to `num_slots x cap` again, written next to the contiguous cache | same again, on top |

So 8 slots at cap 65,536 reserve the 8 x 64K case even when every session is at 9K, and
the trunk reserves 262K tokens it never uses while batch decode is on. The preempt that
exists today (`LLMH_PREEMPT_SWAP_MB`, `server/src/batch_rt.rs`) answers 429 to the last
active slot after swap has already grown.

Covers the INTENT criteria "structural C: paged KV on demand and preempt/retract tied to
the global KV budget" and, with S03, "memory under 3 x 64K sessions".

## Scope

In:
1. **Measure first (from the S01 metric gaps).** `/metrics` gets the process
   `phys_footprint` (`task_vm_info`, what macOS uses for memory pressure) and a per-store
   ledger: trunk KV and indexer, batch pool (contiguous and pages: reserved, used, free),
   prefix cache, prefill workspace, and the bytes of the transient snapshot copies
   (`export_snapshot`/`import_snapshot`). The bench records their peaks
   (`metrics.peak.phys_footprint_mb` and one `metrics.peak.ledger.<store>_mb` per store).
2. **A multi-session bench.** `bench_coding_agent.py --mode sessions --sessions N` runs N
   session clients at once, each with its own growing prefix (the S01 `pi-real` scenario);
   `bench_ab.py` gets the scenarios `pi-real3` (3 x 8K to 64K) and `pi-real8` (stretch),
   and records per run `sessions.summary.stream_errors`, `sessions.summary.http_400_under_cap`,
   `sessions.summary.warm_ttft_s_median`, `sessions.summary.warm_ttft_s_p95`,
   `sessions.summary.cache_hit_ratio_mean`, `sessions.summary.decode_tok_s_median` and
   `sessions.summary.agg_tok_s`.
3. **One KV budget.** `LLMH_KV_GLOBAL_BUDGET_MB` covers the trunk KV, the batch pages and
   (in S03) the prefix cache. Default (Q1): today's pool rule (`budget_bytes_from_env` in
   `gpu/src/batch_engine/pool.rs`) applied to the whole budget: 12 GiB stay free for macOS
   and other apps (`LLMH_BATCH_MEM_RESERVE_MB`, 12,288), the budget uses 80% of the rest
   (`LLMH_BATCH_BUDGET_SAFETY`, 0.80), and the measured weight footprint comes out of it.
   The budget and the page allocator stay in `engine/crates/gpu` until the CUDA backend
   needs them (Q5).
4. **Trunk KV sized to what it serves.** With batch decode on, the trunk only prefills
   prompts up to the batch cap; its KV cap follows `LLMH_BATCH_CAP` instead of 262,144
   (Q2). Behind `LLMH_TRUNK_KV_FOLLOWS_BATCH=1`.
5. **Batch KV on demand.** Behind `LLMH_KV_ONDEMAND=1` (implies `LLMH_PAGED_KV=1`): the
   pool stops allocating the contiguous `slots x cap` cache; a slot takes 64-token pages
   from the budget as it grows and returns them when it finishes or is preempted.
6. **Paged attention at full speed.** The paged read today is one dispatch per row with a
   simple kernel (one threadgroup of 32 per head, `paged_kv.rs` `sdpa_vector`). It gets the
   split-K GQA-fused kernel of `batch_slots.metal` with a page-table lookup (a 256-token
   chunk spans 4 pages), and one batched append dispatch per layer instead of one per row.
7. **Preempt that requeues.** When a step needs a page and the budget has none: pick a
   victim (most remaining work; never the only active slot), free its pages, and put its
   request back at the head of the queue with its prompt plus the tokens already streamed,
   so it resumes through the prefix cache. The client's stream stays open and resumes
   without an extra event; `/metrics` counts the requeue (Q3). 429 stays only for a
   full queue.
8. **Error message fix found in S01.** `context_cap_exceeded` says "prompt+max_tokens"
   even when the prompt alone exceeds the cap; it states the prompt size and the cap.

Out: the prefix cache inside the budget (S03); prefill throughput (S05); the final A/B and
the AGENTS.md gates (S04); 4-bit or 2-bit KV; the CUDA backend.

## Done when

- [ ] **AC-1** `/metrics` reports `phys_footprint` and the per-store ledger, the ledger sums
      to its stores, and the bench records their peaks.
- [ ] **AC-2** `bench_coding_agent.py --mode sessions --sessions N` runs N growing sessions
      against a fake server, and `bench_ab.py --list` shows `pi-real3` and `pi-real8`.
- [ ] **AC-3** A `pi-real3` baseline of `main` on the runner, 3 reps, every run ok, run id in
      the S01 report.
- [ ] **AC-4** `context_cap_exceeded` states the prompt size and the cap when the prompt
      alone exceeds the cap.
- [ ] **AC-5** The budget counts the trunk KV and the batch pages, and its default keeps
      12 GiB free and uses 80% of the rest, minus the weights (Q1).
- [ ] **AC-6** On the Mac runner, on the PR's code: the paged split-K kernel is bit-identical
      to the contiguous split-K kernel on the same K/V, the batched paged append equals the
      per-row append, and with `LLMH_TRUNK_KV_FOLLOWS_BATCH=1` the ledger shows the trunk KV
      at the batch cap (Q2); every engine lib test passes, 0 warnings, and the diff adds no
      `#[allow]`.
- [ ] **AC-7** With a 2-page budget every request is requeued and completes, and no 429 is
      sent while the queue has room (fake engine).
- [ ] **AC-8** Flags off, the PR head against `main`, 3 reps each: batch4x8k, batch8x2k,
      session8k at cap 65536 and quality do not move beyond the noise.
- [ ] **AC-9** Flags on against flags off, same commit, 3 reps: `pi-real3` has 0 stream
      errors, 0 400 under the cap, no swap growth, memory pressure normal, peak
      `phys_footprint` at least 5 GB lower (Q4), and warm TTFT and decode per session no
      worse than the noise; long44kx2 is 2 of 2 ok.
- [ ] **AC-10** `pi-real8`, flags on against off, 3 reps, is reported in the PR body as a
      `| pi-real8 |` table row, as the stretch; it does not gate (Q4).
- [ ] **BC-1** Boundary check, real GPU and pack: `batch_engine_splitk_long_ctx_parity_and_step_time` passes with
      `LLMH_KV_ONDEMAND=1` in the pack gate job, top-1 and KL within today's limits.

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
# AC-1 AC-4 AC-5 AC-7: `server` and `gpu` compile empty on Linux, so their tests run on the Mac
lib "$RUN_LIB" metrics_reports_phys_footprint memory_ledger_sums_its_stores \
  context_cap_exceeded_states_prompt_size_and_cap kv_budget_counts_trunk_and_pages \
  kv_budget_default_keeps_12gib_and_80pct preempt_requeues_with_two_page_budget \
  no_429_while_queue_has_room || exit 1
# AC-1 AC-2
TMPDIR=$t python3 -m unittest -v scripts/test_bench_ab.py > "$t/u.log" 2>&1 || exit 1
ran "$t/u.log" test_records_phys_footprint_and_ledger_peaks test_sessions_mode_runs_n_growing_sessions \
  test_lists_pi_real_scenarios || exit 1
python3 scripts/bench_ab.py --list | grep -qw pi-real3 || exit 1
python3 scripts/bench_ab.py --list | grep -qw pi-real8 || exit 1
# AC-3
grep -q "^| pi-real3 baseline | .*run:$RUN_BASE_PIREAL3" docs/benchmarks/2026-12-22-m2b-s01-baseline.md || exit 1
ab_main "$RUN_BASE_PIREAL3" --reps 3 --all-ok || exit 1
# AC-6
lib "$RUN_LIB" batch_sdpa_paged_splitk_matches_contiguous batch_paged_append_matches_per_row \
  trunk_kv_cap_follows_batch_cap || exit 1
! git diff "$(git merge-base origin/main HEAD)" HEAD -- engine | grep -Eq '^\+.*#!?\[allow' || exit 1
# AC-7: in the AC-1 block above
# AC-8: RUN_OFF_<scenario> ran the PR head with the flags off; RUN_MAIN_<scenario> ran `main`
for s in 4X8K 8X2K S8K QUALITY; do
  off=RUN_OFF_$s; base=RUN_MAIN_$s
  b=$(summary "${!base}") || exit 1
  python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["git_sha"])' "$b" \
    | xargs -I{} git merge-base --is-ancestor {} "$head" || exit 1
  case $s in
    QUALITY) rules=(--no-worse quality.passed) ;;
    S8K) rules=(--no-worse session.summary.warm_ttft_s_median --no-worse session.summary.decode_tok_s_median
                --no-worse session.summary.cold_t1_ttft_s) ;;
    *) rules=(--no-worse batch.batch_wall_s --no-worse batch.agg_tok_s --no-worse batch.tpot_p95_ms) ;;
  esac
  ab "${!off}" --reps 3 --all-ok --baseline "$b" "${rules[@]}" || exit 1
done
# AC-9
ab "$RUN_AB_PIREAL3" --reps 3 --all-ok --max sessions.summary.stream_errors=0 \
  --max sessions.summary.http_400_under_cap=0 --max swap_delta_mb=0 \
  --max metrics.peak.memory_pressure_level=1 --max-delta metrics.peak.phys_footprint_mb=-5120 \
  --no-worse sessions.summary.warm_ttft_s_median --no-worse sessions.summary.decode_tok_s_median \
  || exit 1
ab "$RUN_AB_LONG44KX2" --reps 3 --all-ok --min batch.successes=2 || exit 1
# AC-10
ab "$RUN_AB_PIREAL8" --reps 3 || exit 1
gh api "repos/{owner}/{repo}/pulls/$PR" --jq .body | grep -q "^| pi-real8 |" || exit 1
# BC-1
pack "$RUN_GATE_SPLITK" batch_engine_splitk_long_ctx_parity_and_step_time LLMH_KV_ONDEMAND=1 || exit 1
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud | every command exits 0 |
| Bench unit tests | `python3 -m unittest -v scripts/test_bench_ab.py` | cloud | AC-1, AC-2 |
| Server and gpu unit tests | `engine (Mac GPU)` (`server` and `gpu` compile empty on Linux) | mac | AC-1, AC-4, AC-5, AC-7 |
| Kernel parity and lib tests | `engine (Mac GPU)` | mac | AC-6 |
| Pack parity | `engine pack gate (Mac GPU)`, `batch_engine_splitk_long_ctx_parity_and_step_time` with `LLMH_KV_ONDEMAND=1` | mac | BC-1 |
| Baseline and A/B | `llmh bench (Mac GPU)`, `--env-b "LLMH_KV_ONDEMAND=1 LLMH_TRUNK_KV_FOLLOWS_BATCH=1"`, 3 reps | mac | AC-3, AC-8 to AC-10 |

## Decision (A/B)

Promote both flags to default only if every row of "Done when" holds. If memory improves
but decode per slot or warm TTFT drops beyond noise, keep the flags off and record why.

## Dependencies and order

Front matter: depends_on: LH-I001-S01; needs_mac: true; priority: 1.

- **S01** (`running`, report in #20) gives the scenarios, the bench job and the targets.
- **S05 goes first (Q1 of S05).** It is not in `depends_on`, so this SPEC does not wait for
  all of S05; the owner approves S05 first. This SPEC's verifier needs S05's slices 1 and 2
  (`ab_gate.py` and the pack gate job) on `main` before its A/B and pack gate.
- **S03** depends on this SPEC (shared pages need the budget and the page pool).
- **S04** checks the flags this SPEC promotes.
- **CUDA front:** this SPEC changes `engine/crates/gpu` and `engine/crates/server`, never
  `engine/crates/cuda`; the allocator stays in `engine/crates/gpu` (Q5).
- **Runner:** the A/B and the pack gate queue behind S05's runs (one GPU job at a time).

## Size and risk

- Risk class: **high (Metal kernels, the batch pool and the scheduler; behind flags)**.
- 12 slices, the largest about 280 diff lines (limit 300, tests included). A slice that
  grows past 300 is split, not squeezed.

Touch files:

- `engine/crates/server/src/metrics.rs`
- `engine/crates/server/src/batch_rt.rs`
- `engine/crates/gpu/src/batch_engine/pool.rs`
- `engine/crates/gpu/src/paged_kv.rs`
- `engine/crates/gpu/src/plan/mod.rs`
- `engine/crates/gpu/kernels/batch_slots.metal`
- `engine/crates/gpu/kernels/paged_kv.metal`
- `scripts/bench_coding_agent.py`
- `scripts/bench_ab.py`
- `scripts/test_bench_ab.py`
- `docs/benchmarks/2026-12-22-m2b-s01-baseline.md`
- `intents/2026-12-22-m2b-prod-readiness/INTENT.md` (decision line only)
- `intents/2026-12-22-m2b-prod-readiness/S02-kv-sob-demanda.spec.md` (state and closing commit only)

What was left out on purpose: 4-bit or 2-bit KV, a new kernel for the contiguous path, a
second preempt policy.

## Risks and rollback

- Paged attention reads scattered pages: if the kernel loses bandwidth against the
  contiguous one, 128-token pages are the fallback (one page table entry per half chunk).
- A requeued request pauses while its prefix is restored; the client sees a slower stream,
  not an error.
- The CUDA backend runs in parallel (owner, 2026-12-22: fronts in parallel; M2b decides
  conflicts). Its code is in `engine/crates/cuda`; this SPEC changes `engine/crates/gpu`
  (Metal kernels, batch pool) and `engine/crates/server`. The page allocator, the page
  tables and the budget are plain CPU code (`gpu/src/paged_kv.rs`); Q5 asks whether they
  move to a backend-neutral crate now.
- Rollback: the flags; the contiguous path stays until S04 decides.

## Questions for the owner

The owner answered Q1, Q2 and Q4 on 2026-12-22. Q3 and Q5 were not in that list; they take the recommendation under the owner's standing instruction of the same day. No question is open.

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| Q1 | How much memory should stay free for macOS and your other apps while `serve` runs? Today the pool budget keeps 12 GiB and uses 80% of the rest. | Free answer; none were proposed when asked | — (none was proposed when asked) | Keep today's rule: 12 GiB stay free and the budget uses 80% of the rest | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 3; no option was proposed, so the current default stands) | Scope 3, AC-5 |
| Q2 | With batch decode on, can the single-stream path drop its 262K context and follow the batch cap (65,536 for `pi-real`)? Longer single requests would get a 400. | (a) yes, follow the batch cap; (b) no, keep 262K | (a): with batch decode on, the trunk only prefills prompts up to the batch cap | Yes | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 4; yes/no question) | Scope 4, AC-6 |
| Q3 | Non-blocking. When a request is preempted, should it resume silently, or should the stream tell the client that it waited? | (a) resume silently, and `/metrics` counts the requeue; (b) the stream sends a comment line saying it waited | (a): `pi` and `opencode` do not read extra stream events, and the wait is visible in `/metrics` | (a) resume silently, and `/metrics` counts the requeue | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEMtwiDaWYccN2eckFNtyUwK, "Vamos com suas sugestõe sempre, nao me pergunte coisa que não tem haver com blocker real, ou decisões arquiteturais" (2026-12-22 17:15 UTC), and chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEV1KaGBY2LZW8YTDRqpk659, "responda tudo nao precisa de mim" (17:22 UTC); a standing instruction, not an answer to this question shown to the owner: the answer is the recommendation, for the owner to check at the final approval | Scope 7, DRAFT slice 10 |
| Q4 | Is "peak footprint at least 5 GB lower on `pi-real3`" the right bar, or do you prefer "fits 8 x 64K without swap growth"? | (a) peak footprint at least 5 GB lower on `pi-real3`; (b) fits 8 x 64K without swap growth | (a), with (b) reported as the stretch | Peak footprint at least 5 GB lower on `pi-real3` is the gate; 8 x 64K without swap growth is reported as the stretch | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 5; the first option, as written in "Done when") | AC-9, AC-10 |
| Q5 | Non-blocking. Should the budget and page allocator move to a backend-neutral crate now, so the CUDA backend shares them, or stay in the Metal crate until CUDA needs them? | (a) stay in `engine/crates/gpu` until CUDA needs them; (b) move now to a backend-neutral crate | (a): they are plain CPU code in `gpu/src/paged_kv.rs`, the CUDA front does not touch them today, and moving them later is a small change | (a) stay in `engine/crates/gpu` until CUDA needs them | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEMtwiDaWYccN2eckFNtyUwK, "Vamos com suas sugestõe sempre, nao me pergunte coisa que não tem haver com blocker real, ou decisões arquiteturais" (2026-12-22 17:15 UTC), and chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEV1KaGBY2LZW8YTDRqpk659, "responda tudo nao precisa de mim" (17:22 UTC); a standing instruction, not an answer to this question shown to the owner: the answer is the recommendation, for the owner to check at the final approval | Scope 3, DRAFT slice 5 |
