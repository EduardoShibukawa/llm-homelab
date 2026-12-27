---
kind: draft
spec: LH-I003-S04
updated: 2026-12-26
---

# DRAFT of LH-I003-S04

| # | Task | Acceptance | Size (diff lines) | Where | Depends on |
|---|---|---|---|---|---|
| 1 | Widen target surface to real spec-decode hotspots: split `engine/crates/gpu/src/verify/verify.metal` (70 KB) into <= 15 KB cohesive modules (`verify_moe.metal`, `verify_hc.metal`, `verify_gdn.metal`, preserving `include_str!` order and bit-identical `v14_verify` 0-bit-diff parity), widen `.github/workflows/autoresearch.yml` `target_file` regex to allow `engine/crates/gpu/(kernels|src/verify|src/spec)/[a-z0-9_]+\.metal$`, and update `bench/autoresearch/program-llm.md` target surface / frozen notes | AC-1 | ~140 (code move + regex) | mac (`v14_verify` parity) | — |
| 2 | Invert the evaluation funnel in `bench/autoresearch/ar.ts` + `bench/autoresearch/program-llm.md`: Stage 1 runs fast release compile + one targeted parity smoke (`v14_verify` or `v13b_mtp`) + in-process Metal GPU-timestamp paired micro-bench (`GPUStartTime`/`GPUEndTime`, noise floor ~0.5–1.0%, lowering `min_gain` to `0.015`); Stage 2 runs the remaining `PACK_GATES` (including `v15_spec`) only on Stage 1 winners | AC-2 | ~180 | cloud + mac (calibrate noise floor) | 1 |
| 3 | Tighten measurement hygiene and proposer contract: enforce intra-pair GPU clock match (`\|mhz_A - mhz_B\| / mhz_A <= 0.03`) in `bench/autoresearch/ar.ts`; remove misleading `float4`/`uint4` fixed-grid hints from `bench/autoresearch/program-llm.md`; persist exact forwarded proxy request payloads to `prompts_sent/*.json` in `ar.ts` (uploaded sanitized by workflow); evaluate function/patch-scoped proposals with bounded reasoning (`thinking_budget`) | AC-3 | ~120 | cloud | 2 |
| 4 | Run one bounded `local_proposer` GitHub Actions campaign on the Mac GPU runner (`>= 10` ledger rows) targeting `engine/crates/gpu/src/verify/wide_qmv.metal` (or `verify_moe.metal`), publish sanitized report under `docs/benchmarks/`; for any `KEEP`, run full `PACK_GATES` + fresh paired `main` vs branch confirmation (+ `quality_gate.py` if lossy), write `ratchet_pending/<slug>.json`, and open owner-only draft PR `autoresearch/<slug>-<date>` | AC-4, AC-5, AC-6, BC-1 | ~70 (report) | mac | 3 merged |
