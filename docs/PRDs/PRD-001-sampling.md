---
id: PRD-001
title: "PRD-001: Sampling Controls"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-001: Sampling Controls

## Goal
Implement sampling controls (temp, top_p, top_k, min_p, pp, rp, seed) in the engine.

## Requirements

1. **Temperature** (0.0-2.0): controls randomness
2. **Top-p** (0.0-1.0): nucleus sampling
3. **Top-k** (1-100): top-k sampling
4. **Min-p** (0.0-1.0): min-p sampling
5. **Presence penalty** (-2.0-2.0): penalizes tokens that are present
6. **Repetition penalty** (0.0-2.0): penalizes repeated tokens
7. **Seed**: determinism for tests

## Expected behavior

- Sampling applied to each generated token
- Fixed seed → deterministic output
- Parameters via the request (OpenAI-compatible)
- Defaults: temp=1.0, top_p=0.95, top_k=20, min_p=0.0, pp=0.0

## Acceptance criteria

- [ ] Temp 0.3 → more deterministic output than temp 1.0
- [ ] Fixed seed → identical output in 2 runs
- [ ] Top-k 1 → deterministic output (greedy)
- [ ] Min_p 0.1 → tokens with prob < 0.1 × p_max filtered out (relative, not absolute)
- [ ] pp 1.5 → present tokens penalized

## References

- Official Qwen4 recipe: temp=1.0, top_p=0.95, top_k=20
- Gate test config: see ASR-001 › Comparability (temp 0.3, distinct seeds per run, the same list in both arms)