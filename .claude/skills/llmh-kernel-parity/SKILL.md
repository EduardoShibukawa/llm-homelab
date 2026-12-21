---
name: llmh-kernel-parity
description: Metal kernel parity rules for llm-homelab — MSL arithmetic invariants, T0/T1/T2 parity tiers, the serial GPU gate list, and the KL/top1 quality gate for lossy changes. Use before writing or modifying any kernel.
---

# llmh-kernel-parity — kernel parity in llm-homelab

## MSL arithmetic rules (invariants)

- `#pragma METAL fp contract(off)` in every kernel.
- No `fast::` math functions.
- No `rsqrt`.
- A single `fma(` per expression where the reference uses one — do not hand-expand.
- `simd_sum` (xor tree) wherever MLX also uses a tree.
- **No atomics** in kernels (determinism invariant).
- Deterministic argmax: total order, tie → lowest index (`blk_top.rs:24-29`).

## Parity tiers

Defined in `engine/crates/gpu/src/harness.rs`:

- **T0** = bit-identical at BF16 granularity.
- **T1** = ≤1 ULP BF16.
- **T2** = recurrent f32 state (`rel_l2`).

Never relax thresholds; never `#[ignore]` a failing test.

## Serial GPU gates

Under the GPU lock, serial, release, ignored tests:

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release --ignored --test-threads=1 <gate>
```

Mandatory gates when the change touches those paths: `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `idxg_long_mtp`, `idxc_plan`, `idxj_verify_identity`, `idxk_spec_identity`.

Via Makefile: `make gate TEST=<test>` (one gate) or `make gates-pack` (full list).

## Quality gate (lossy changes only)

Any quantization/layout/numeric shortcut must pass the KL/top1 gate:

```bash
python3 scripts/quality_gate.py capture --out ref.jsonl --port 8011 --prompts prompts.txt
python3 scripts/quality_gate.py compare --ref ref.jsonl --cand cand.jsonl --max-kl 0.005 --min-top1 0.99
```
