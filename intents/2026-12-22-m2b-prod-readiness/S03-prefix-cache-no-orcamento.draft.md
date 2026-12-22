---
kind: draft
spec: LH-I001-S03
updated: 2026-12-22
---

# DRAFT of LH-I001-S03

| # | Task | Acceptance | Where | Depends on |
|---|---|---|---|---|
| 1 | Cached prefix as shared pages, forked on the next turn (`LLMH_PREFIX_PAGES=1`) | restore identity test byte-identical | cloud, mac | S02 on `main` |
| 2 | Cache inside the budget; LRU prefixes reclaimed before any preempt | unit test: a running slot gets pages by evicting cached prefixes | cloud | 1 |
| 3 | Spill to the SSD cold tier, if Q2 says yes | spill and restore round trip test | mac | 2, Q2 |
| 4 | Metrics: cache pages, hits by kind, evictions by slots | fields present; bench records them | cloud | 1 |
| 5 | A/B 3x (`pi-real3`, `pi-real8` reported, session8k at cap 65536, quality) | rules of "Done when"; table in the PR | mac | 1–4 |
| 6 | Decision recorded in the INTENT | flag promoted or the reason it stays off | cloud | 5 |
