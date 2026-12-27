# Local Qwen4 Delegation & Granularity Sweet Spot

Empirical benchmark of delegating real repository tasks to the local `qwen4-35b-a3b`
engine (`serve` on M3 Max, production preset: `LLMH_BATCH_CAP=65536`,
`LLMH_MAX_BATCH_SLOTS=4`, `LLMH_KV_ONDEMAND=1`, `LLMH_TRUNK_KV_FOLLOWS_BATCH=1`,
`LLMH_PREFIX_PAGES=1`, `LLMH_PREFILL_ADAPTIVE_CHUNK=1`, `LLMH_BATCH_MTP=1`).

Measured on 2026-12-26 (`enable_thinking: false`, `temperature: 0.0`).

## Empirical Results

| Tier | Task | Prompt | Output | TTFT | Wall | Decode | Result |
|---|---|---:|---:|---:|---:|---:|---|
| **1 — Micro** | 3 focused `unittest` methods | `836` tok | `328` tok | `0.838 s` | `3.121 s` | `143.7 tok/s` | AST valid (1st try) |
| **2 — Medium (`max=1800`)** | Full `test_run_agent_gate.py` | `4,379` tok | `1,800` tok (clipped) | `4.853 s` | `31.935 s` | `126.0 tok/s` | Clipped closing fence |
| **2 — Medium (`max=3072`)** | Full `test_run_agent_gate.py` (try 1) | `4,387` tok | `2,062` tok (`stop`) | — | `20.363 s` | `~101 tok/s` | **9/11** tests passed (82%) |
| **2 — Medium (`max=3072`)** | Repair turn (try 2) | `6,809` tok | `2,318` tok (`stop`) | — | `17.371 s` | `~133 tok/s` | **10/11** tests passed (91%) |
| **3 — Large (Audit)** | 3-file spec vs impl JSON audit | `13,686` tok | `1,038` tok | `12.656 s` | `23.004 s` | `100.3 tok/s` | Valid JSON, **9/9** real symbol citations |
| **4 — Parallel (4 slots)** | 4 distinct JSON/review tasks | `604–1,730` tok | `38–67` tok each | `0.667–5.181 s` | **`6.644 s`** (vs `20.526 s` serial) | `31.9 tok/s` agg | **4/4** valid JSON, **`3.09×` speedup** |

Memory profile (with promoted M2b preset, `slots=4, cap=65536`):
- Startup idle: `phys_footprint=2,630.0 MB`, `batch_pool_contiguous=0.0 MB`, `batch_pool_pages_reserved=5,120.0 MB`, `trunk_kv=1,720.0 MB`, `memory_pressure=1` (normal).
- End of 4-tier run (incl. 13.7k prompt + 4-slot wave): `phys_footprint=11,068.1 MB`, `memory_pressure=1` (normal), `swap_delta=0.0 MB`.

## Orchestration Rules (Sweet Spot)

1. **Best single-shot tasks (Tier 1 & Tier 3):**
   - **Micro code/test generation** (`<= 2k` prompt, `<= 600` out): `~140 tok/s`, `< 3.5 s` wall.
   - **Multi-file structured JSON audits / symbol extraction** (`8k–16k` prompt, `<= 1.2k` out): `100%` valid JSON and `9/9` grounded symbol citations with zero hallucinations.
2. **Best parallel fan-out (Tier 4):**
   - Batch **4 independent micro-tasks simultaneously** against `slots=4`: **`3.09×` wall-clock speedup** with normal memory pressure and `0.0 MB` swap delta.
3. **Output budget rule (learned from Tier 2):**
   - Full standalone Python test modules typically run **`2,000–2,400` tokens**. Always set `max_tokens >= 3072` (never `1800`) so closing markdown fences are not truncated.
   - Expect **80–90% pass rate on try 1–2** for full mocked test modules; verify with `unittest` and allow 1 repair turn or fix the single mock quirk directly.
4. **Keep on frontier models:**
   - Stateful multi-poll mock sequencing (e.g. `fetch_metrics` returning different `queue_depth` values across threads).
   - Cross-crate Rust/Metal invariants and root-cause concurrency bugs (such as `batch_rt.rs` / `MetalEngine::qsa_cap`).
5. **Do not overlap local `serve` with Mac GPU runner jobs:**
   - Always check `gh run list --status in_progress` before starting `serve`, and run `PORT=8011 bun run scripts/serve.ts stop` before pushing to `main` so `actions-runner-llmh` has exclusive access to `/tmp/llmh-pack.lock`.
