---
kind: draft
spec: LH-I004-S01
updated: 2026-12-24
---

# DRAFT of LH-I004-S01

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Report format README with an example, and `iteration_report.py` (`check`, `find`, `hash`, `check-run`) with tests | AC-3, AC-5, AC-7, AC-8, BC-1 | ~290 | cloud | none |
| 2 | `pr` mode with cutoff, its tests, and `iteration-report.yml` | AC-4, AC-6 | ~120 | cloud | 1 |
| 3 | "Autonomy" section and CI definition in `docs/INTENT.md`; note in `intents/README.md` | AC-1, AC-2 | ~50 | cloud | 2 |

## Report example (goes into the format README; numbers are made up)

```md
---
kind: iteration
spec: LH-I001-S02
n: 2
date: 2027-01-05
scenario: batch8x8k
env_a: ""
env_b: "LLMH_KV_ONDEMAND=1"
git_sha: 0000000
runs: [51000000000]
expected_hash: 1a2b3c4d
outcome: partly
decision: keep_behind_flag
---

## Change and why
KV pages on demand. Report 1 showed memory, not decode, as the limit at 8 sessions.

## Expected
| Metric | Expected |
|---|---|
| peak_memory_mb | <= -30% |
| agg_tok_s | >= -2% |

## Results
| Metric | A | B | Delta |
|---|---|---|---|
| peak_memory_mb | 20000 | 12000 | -40% |
| agg_tok_s | 100 | 92 | -8% |

## Expected vs got
Memory met; throughput missed: the paged kernel is slower than the contiguous one.

## Decision and why
Keep behind the flag until the paged kernel matches throughput.

## Next
Batch the append dispatch per layer and run the same scenario again.
```
