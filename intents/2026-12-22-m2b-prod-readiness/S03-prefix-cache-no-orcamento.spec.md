---
kind: spec
id: LH-I001-S03
intent: LH-I001
milestone: M2b
title: "Prefix cache inside the KV budget, sharing pages instead of copying them"
state: approved        # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: antigravity
priority: 1
depends_on: [LH-I001-S02]
needs_mac: true
draft: S03-prefix-cache-no-orcamento.draft.md
# Earlier approval (spec_hash b261465d97ea) fell: the verifier's log check was corrected.
approval:
  by: owner
  at: 2026-12-25T00:56:03Z
  spec_hash: 45965b481c257a2c7a9b277e2a243e1ef4c0eadbf7586c76b58b8f5d61f81959
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEEwyq3sA8FvhHgJCRja7dSK
  quote: "Sim"   # reply to "Aprova as três?" (S03, S04 and S09; cmsg_01UxSukBWj4nVfUtqr2oC2zEBzLJgYiYCJLAe4H6i1p5Xp)
judge:
  verdict: ready
  family: openai
  model: codex-cli
  rubric: "RUBRIC v3 §C"
  spec_hash: 45965b481c257a2c7a9b277e2a243e1ef4c0eadbf7586c76b58b8f5d61f81959
  at: 2026-12-24T23:52:22Z
  findings: https://github.com/EduardoShibukawa/llm-homelab/pull/61#issuecomment-8051477255
owner_only: true   # its gates and benches run on the owner's Mac GPU runner
pr: null
updated: 2026-12-26
---

# LH-I001-S03 — Prefix cache inside the KV budget, sharing pages instead of copying them

## Why

Warm turns are what keep a `pi` session fast: in S01 the session8k warm TTFT was 1.8 to
2.5 s with a 0.93 cache hit, against 13.7 to 25 s cold. With several sessions the prefix
cache decides whether a turn is warm or cold.

Today the prefix cache keeps each prefix as a host copy of its whole KV
(`PrefixSnapshot`, up to `LLMH_PREFIX_CACHE_MAX_MB`, 6,144 MB in the preset), separate from
the KV of the slot that uses it, and a restore copies it back into the slot
(`import_snapshot`, `gpu/src/batch_engine/pool.rs`). At 64K a prefix is about 1.3 GB of
batch KV (1.8 GB with the trunk's indexer keys), so 3 sessions at 64K hold about 4 to 5 GB
twice, and the 6 GB ceiling fits only three or four such prefixes before sessions evict
each other and go cold.

With S02's pages, a cached prefix can be the same pages the slot reads (copy-on-write
already exists in `SequencePageTable`), and the cache can live inside the one KV budget:
it grows into free memory and is the first thing reclaimed under pressure.

## Scope

In:
1. **Cached prefixes as shared pages** (behind `LLMH_PREFIX_PAGES=1`, needs
   `LLMH_KV_ONDEMAND=1`): a finished turn leaves its pages referenced by the cache; the
   next turn of the same session forks them instead of restoring a host copy.
2. **Cache inside the budget:** the cache holds pages only from the budget's free part;
   when a running slot needs pages, the least recently used cached prefixes go first,
   before any preempt.
3. **No spill to SSD** (Q2: RAM only): an evicted prefix is dropped, not written to the
   cold tier (`LLMH_PAGED_KV_COLD_DIR`); a spill can be a follow-up if `pi-real8` misses
   because of evictions.
4. **Metrics:** cache pages, hits by kind (shared pages, host copy, SSD), evictions caused
   by running slots.

Out: changing the cache key or the radix matching; lossy KV compression; the SSD spill
(Q2).

## Done when

- [ ] **AC-1** Restoring a cached prefix through shared pages gives the same tokens as the
      host-copy restore (greedy, byte-identical; fake engine).
- [ ] **AC-2** When a running slot needs pages, the least recently used cached prefixes are
      evicted before any preempt.
- [ ] **AC-3** `/metrics` reports cache pages, hits by kind (shared pages, host copy) and
      evictions caused by running slots, and the bench records them.
- [ ] **AC-4** Engine lib tests green on the Mac runner on the PR's code, including the named
      tests of the shared-page cache; 0 warnings.
- [ ] **AC-5** A/B 3x against S02's flags alone, same commit: `pi-real3` warm TTFT median
      and p95 no worse than the noise (Q1: no loss beyond run-to-run noise), cache hit not
      lower, peak `phys_footprint` lower, no swap growth.
- [ ] **AC-6** session8k at cap 65536 (`LLMH_BATCH_CAP=65536` on both sides) and quality, same
      A/B: no metric worse than the noise.
- [ ] **AC-7** `pi-real8`, same A/B, is reported in the PR body as a `| pi-real8 |` row, as
      the stretch; it does not gate.
- [ ] **AC-8** The INTENT carries the decision as `LLMH_PREFIX_PAGES: promoted` or
      `LLMH_PREFIX_PAGES: off (<reason>)`.
- [ ] **BC-1** Boundary check, real GPU and pack: the `prefix_pages_restore_identity` pack
      test passes with `LLMH_KV_ONDEMAND=1 LLMH_PREFIX_PAGES=1` in the pack gate job.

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
# envs <run id> <side a|b> <KEY> <VALUE>: that side of the bench run had this env
envs() { f=$(summary "$1") || return 1
  python3 -c 'import json,sys;sys.exit((json.load(open(sys.argv[1]))["env_"+sys.argv[2]] or {}).get(sys.argv[3])!=sys.argv[4])' "$f" "$2" "$3" "$4"; }
ENV_A="LLMH_KV_ONDEMAND=1"
# AC-1 AC-2 AC-3: `server` and `gpu` compile empty on Linux, so their tests run on the Mac
lib "$RUN_LIB" shared_page_restore_matches_host_copy \
  running_slot_evicts_cached_prefixes_before_preempt metrics_reports_prefix_pages_hits_and_evictions || exit 1
TMPDIR=$t python3 -m unittest -v scripts/test_bench_ab.py > "$t/u.log" 2>&1 || exit 1
ran "$t/u.log" test_records_prefix_cache_fields || exit 1
# AC-4
lib "$RUN_LIB" prefix_pages_fork_on_next_turn prefix_pages_release_with_last_owner || exit 1
# AC-5
ab "$RUN_AB_PIREAL3" --reps 3 --all-ok --no-worse sessions.summary.warm_ttft_s_median \
  --no-worse sessions.summary.warm_ttft_s_p95 --no-worse sessions.summary.cache_hit_ratio_mean \
  --max-delta metrics.peak.phys_footprint_mb=-1 --max swap_delta_mb=0 || exit 1
# AC-6
envs "$RUN_AB_S8K" a LLMH_BATCH_CAP 65536 && envs "$RUN_AB_S8K" b LLMH_BATCH_CAP 65536 || exit 1
ab "$RUN_AB_S8K" --reps 3 --all-ok --no-worse session.summary.warm_ttft_s_median \
  --no-worse session.summary.decode_tok_s_median --no-worse session.summary.cache_hit_ratio_mean || exit 1
ab "$RUN_AB_QUALITY" --reps 3 --all-ok --no-worse quality.passed || exit 1
# AC-7
ab "$RUN_AB_PIREAL8" --reps 3 || exit 1
gh api "repos/{owner}/{repo}/pulls/$PR" --jq .body | grep -q "^| pi-real8 |" || exit 1
# AC-8
grep -Eq '^LLMH_PREFIX_PAGES: (promoted|off \(.+\))$' intents/2026-12-22-m2b-prod-readiness/INTENT.md || exit 1
# BC-1
pack "$RUN_GATE_RESTORE" prefix_pages_restore_identity "LLMH_KV_ONDEMAND=1 LLMH_PREFIX_PAGES=1" || exit 1
```

Every A/B run above uses `--env-a "$ENV_A"` and `--env-b "$ENV_A LLMH_PREFIX_PAGES=1"`
(session8k adds `LLMH_BATCH_CAP=65536` to both); the PR body lists them next to the run ids.

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| AC verifier | block above | cloud | every command exits 0 |
| Bench unit tests | `python3 -m unittest -v scripts/test_bench_ab.py` | cloud | AC-3 |
| Server and gpu unit tests | `engine (Mac GPU)` (`server` and `gpu` compile empty on Linux) | mac | AC-1 to AC-3 |
| Lib tests | `engine (Mac GPU)` | mac | AC-4 |
| Restore identity | `engine pack gate (Mac GPU)`, `prefix_pages_restore_identity` | mac | BC-1 |
| A/B | `llmh bench (Mac GPU)`, `--env-a "LLMH_KV_ONDEMAND=1"`, `--env-b "LLMH_KV_ONDEMAND=1 LLMH_PREFIX_PAGES=1"`, 3 reps | mac | AC-5 to AC-7 |

## Decision (A/B)

Promote `LLMH_PREFIX_PAGES=1` when every row holds. If memory drops but warm TTFT gets
worse beyond the margin, keep it off and record why.

## Dependencies and order

Front matter: depends_on: LH-I001-S02; needs_mac: true; priority: 1.

- **S02** must be `done`: shared pages need its page pool, its budget and `LLMH_KV_ONDEMAND`.
- **S05** slices 1 and 2 (`ab_gate.py`, the pack gate job) are on `main` before S02 ends, so
  they are there for this SPEC.
- **S04** checks the flag this SPEC promotes.
- **CUDA front:** this SPEC changes `engine/crates/server` and the page tables in
  `engine/crates/gpu`, never `engine/crates/cuda`.

## Size and risk

- Risk class: **high (prefix cache and page lifetimes; behind a flag)**.
- 5 slices, the largest about 260 diff lines (limit 300, tests included). A slice that grows
  past 300 is split, not squeezed.

Touch files:

- `engine/crates/server/src/prefix_cache.rs`
- `engine/crates/server/src/radix_cache.rs`
- `engine/crates/server/src/batch_rt.rs`
- `engine/crates/server/src/metrics.rs`
- `engine/crates/gpu/src/paged_kv.rs`
- `engine/crates/gpu/src/batch_engine/pool.rs`
- `engine/crates/gpu/tests/batch_engine_smoke.rs`
- `scripts/bench_ab.py`
- `scripts/test_bench_ab.py`
- `intents/2026-12-22-m2b-prod-readiness/INTENT.md` (decision line only)
- `intents/2026-12-22-m2b-prod-readiness/S03-prefix-cache-no-orcamento.spec.md` (state and closing commit only)

What was left out on purpose: the SSD spill (Q2), a new cache key, any copy path besides the
one that exists.

## Risks and rollback

| Failure | Limit | Rollback |
|---|---|---|
| A shared page is freed or rewritten while another turn still reads it | 0 differing greedy tokens in `prefix_pages_restore_identity`; quality passed not lower than side A | unset `LLMH_PREFIX_PAGES`; the host-copy cache is used again |
| Cached pages starve running slots | a running slot evicts cached prefixes before any preempt (AC-2); no swap growth on `pi-real3` | unset `LLMH_PREFIX_PAGES` |
| Warm turns get slower or go cold | warm TTFT and cache hit no worse than side A beyond the noise (AC-5) | keep the flag off and record why (AC-8) |

Rollback of the code: revert the PR; the flag is off by default until the decision.

## Questions for the owner

The owner answered Q1 on 2026-12-22. Q2 was not in that list; it takes the recommendation under the owner's standing instruction of the same day. No question is open.

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| Q1 | How much warm TTFT may a turn lose for lower memory: none, or up to 10%? | (a) none beyond run-to-run noise; (b) up to 10% | — (both were offered; the record does not name a recommendation) | None beyond run-to-run noise | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" (2026-12-22 16:29 UTC, reply to the numbered list in chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEW8zeg1wHKAan6wW3okGe39, item 6; the stricter option) | AC-5 |
| Q2 | Non-blocking. May idle sessions' prefixes go to SSD (a few hundred MB to 2 GB each), or should they stay in RAM only? | (a) spill to the SSD cold tier; (b) RAM only | (b): it keeps this SPEC small and avoids SSD writes; a spill can follow if `pi-real8` misses because of evictions | (b) RAM only | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEMtwiDaWYccN2eckFNtyUwK, "Vamos com suas sugestõe sempre, nao me pergunte coisa que não tem haver com blocker real, ou decisões arquiteturais" (2026-12-22 17:15 UTC), and chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEV1KaGBY2LZW8YTDRqpk659, "responda tudo nao precisa de mim" (17:22 UTC); a standing instruction, not an answer to this question shown to the owner: the answer is the recommendation, for the owner to check at the final approval | Scope 3, Out |
