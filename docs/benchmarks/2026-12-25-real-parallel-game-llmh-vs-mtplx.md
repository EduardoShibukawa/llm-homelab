# Real-World Parallel High-Context Coding Test: `llmh` vs `mtplx 3.1.0` (2026-12-25)

**Workload:** Build **Neon Pulse Arena** (**Vite 6 + React 19 + TypeScript strict + Tailwind CSS v4 + HTML5 Canvas 2D + Web Audio API + Vitest**) using **2 waves × 4 parallel workers** (`ThreadPoolExecutor(max_workers=4)`), `temperature=0.0`, `max_tokens=6500`, thinking disabled.
- **Wave 1 (`4 × ~9.5k` tok):** shared architecture handbook + verbatim template contracts (`package.json`, `tsconfig.json`, `types.ts`, `constants.ts`, `index.css`, `main.tsx`) → disjoint core modules (`engine.ts`, `renderer.ts`, `audio.ts`, `Hud.tsx` + `UpgradeModal.tsx` + `App.tsx`).
- **Wave 2 (`4 × ~20.7–24.6k` tok):** exact Wave 1 prefix + all generated Wave 1 code → `engine.test.ts`, `achievements.ts` + `achievements.test.ts`, cross-module TS review/patch (`W7_review_patch`), and `README.md`.

**Best Configs Used (strictly serialized under `lockf -k /tmp/llmh-pack.lock`, port `18120`):**
- **`llmh` (`./engine/target/release/serve`):** `qwen4-hf-q4pack`, `LLMH_QSA_INDEXER=1`, `LLMH_BATCH_DECODE=1`, `LLMH_BATCH_CAP=32768`*, `LLMH_MAX_BATCH_SLOTS=8`, `LLMH_MAX_QUEUE=16`, `LLMH_MTP_DEPTH=3`, `LLMH_PREFIX_CACHE=exact`, `LLMH_PREFIX_CACHE_MAX_MB=4096`, `LLMH_PREFIX_DISK_DIR=<tmp>`.
- **`mtplx 3.1.0` (`/opt/homebrew/bin/mtplx`):** `Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed`, `--profile turbo --context-window 262144 --speculation mtp --ssd-session-cache on --yes --no-auth`.

> **\*Real bug discovered in `llmh`:** Running with `LLMH_BATCH_CAP=65536` passed startup and prefix caching (`9,374` tokens cached in `240–271 ms`), then failed all 4 parallel requests with HTTP 500:  
> `batch sdpa_vector_splitk: cap 65536 > 32768`.  
> Lowering `LLMH_BATCH_CAP=32768` completed both waves cleanly (8/8 HTTP 200, swap delta `-16.0 MB`).

---

## Side-by-Side Results

| Metric | **`llmh` (Rust/Metal)** | **`mtplx 3.1.0` (`turbo`)** | Winner |
| :--- | :---: | :---: | :--- |
| **Boot Time** | **`2.05 s`** | `12.20 s` | **`llmh` (6.0×)** |
| **Idle RSS** | **`356.4 MiB`** | `11,635.9 MiB` (`11.4 GiB`) | **`llmh` (32.6× smaller)** |
| **Peak RSS (4×21–25k)** | **`6,257.9 MiB`** (`6.1 GiB`) | `14,265.9 MiB` (`13.9 GiB`) | **`llmh` (2.3× smaller)** |
| **Swap Delta** | **`-16.0 MB`** | `0.0 MB` | Both clean |
| **Wave 1 (`4 × ~9.5k` tok)** | `268.14 s` · `4/4` OK · `21,686` out | **`172.64 s`** · `4/4` OK · `21,497` out | **`mtplx` (1.55×)** |
| **Wave 1 Prefix Cache** | `28,122 / 38,040` (**`73.9%`**, 3/4 hit) | `28,125 / 38,040` (**`73.9%`**, 3/4 hit) | Tie |
| **Wave 1 Agg Gen Tok/s** | `80.88 tok/s` | **`124.52 tok/s`** | **`mtplx` (+54%)** |
| **Wave 2 (`4 × ~21–25k` tok)** | **`228.86 s`** · `4/4` OK · `9,649` out | `275.48 s` · `4/4` OK · `8,474` out | **`llmh` (1.20×)** |
| **Wave 2 Prefix Cache** | **`37,496 / 82,768` (`45.3%`, 4/4 hit!)** | `9,375 / 98,524` (`9.5%`, 1/4 hit!) | **`llmh` (4.8× hit rate)** |
| **Wave 2 Agg Gen Tok/s** | **`42.16 tok/s`** | `30.76 tok/s` | **`llmh` (+37%)** |
| **Total Wall (W1 + W2)** | `497.00 s` (`8m17s`) | **`448.12 s`** (`7m28s`) | **`mtplx` (-9.8%)** |
| **Total Output Tokens** | **`31,335`** (`63.05 tok/s` avg) | `29,971` (`66.88 tok/s` avg) | Close parity |
| **Workers Hit `max_tokens=6500`** | 3/8 (`W1_engine`, `W4_ui`, `W5_engine_tests`) | **1/8** (`W1_engine`) | **`mtplx`** |
| **Zero-Shot `tsc --noEmit` Errors** | **`3`** (`createGain`, `drawGlowCircle`, missing `App.tsx`) | `8` (`TS2352` Window cast, 3 unused, missing `engine.ts`, 2 implicit-any) | **`llmh`** |
| **Vitest (`achievements.test.ts`)** | **`11/11 PASS`** | **`13/13 PASS`** | Both pass 100% |
| **W7 Audit Verdict** | `NO_PATCH_NEEDED` (5 tok) | `NO_PATCH_NEEDED` (323 tok w/ table) | Both clean |
| **Final `vite build` / Screenshot** | Blocked (truncated `engine.ts` at 6.5k) | Blocked (truncated `engine.ts` at 6.5k) | Both hit 6.5k cap |

---

## Per-Worker Breakdown

### `llmh`
| Worker | Wall | Prompt | Cached | Out | Finish | Parsed Files |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `W1_engine` | `267.8 s` | `9,473` | `0` | `6,500` | `length` | *(~30 lines short of END FILE)* |
| `W2_renderer` | `253.5 s` | `9,520` | `9,374` | `6,015` | `stop` | `src/game/renderer.ts` |
| `W3_audio` | `125.5 s` | `9,505` | `9,374` | `2,671` | `stop` | `src/game/audio.ts` |
| `W4_ui` | `267.8 s` | `9,542` | `9,374` | `6,500` | `length` | `src/components/Hud.tsx`, `UpgradeModal.tsx` |
| `W5_engine_tests` | `228.8 s` | `20,705` | `9,374` | `6,500` | `length` | *(truncated)* |
| `W6_achievements` | `142.3 s` | `20,681` | `9,374` | `2,181` | `stop` | `src/game/achievements.ts`, `achievements.test.ts` |
| `W7_review_patch` | `75.0 s` | `20,711` | `9,374` | `5` | `stop` | *(NO_PATCH_NEEDED)* |
| `W8_readme` | `28.5 s` | `20,671` | `9,374` | `963` | `stop` | `README.md` |

### `mtplx 3.1.0`
| Worker | Wall | Prompt | Cached | Out | Finish | Parsed Files |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `W1_engine` | `171.8 s` | `9,473` | `9,375` | `6,500` | `length` | *(~30 lines short of END FILE)* |
| `W2_renderer` | `172.5 s` | `9,520` | `9,375` | `6,378` | `stop` | `src/game/renderer.ts` |
| `W3_audio` | `83.6 s` | `9,505` | `9,375` | `2,454` | `stop` | `src/game/audio.ts` |
| `W4_ui` | `168.2 s` | `9,542` | `0` | `6,165` | `stop` | `Hud.tsx`, `UpgradeModal.tsx`, `App.tsx` |
| `W5_engine_tests` | `275.0 s` | `24,644` | `0` | `4,839` | `stop` | `src/game/engine.test.ts` |
| `W6_achievements` | `226.3 s` | `24,620` | `9,375` | `2,158` | `stop` | `src/game/achievements.ts`, `achievements.test.ts` |
| `W7_review_patch` | `171.5 s` | `24,650` | `0` | `323` | `stop` | *(NO_PATCH_NEEDED)* |
| `W8_readme` | `223.9 s` | `24,610` | `0` | `1,154` | `stop` | `README.md` |

*(Bonus observation from the earlier `max_tokens=3000` warmup run of `llmh`: when `W6_achievements` ran solo at `14,653` tokens context, `spec_prof` hit **`130.39 tok/s` decode** with **`90.2%` MTP accept rate** (`3.241 tok/step`) and **`6.26 s`** delta prefill for `5,279` tokens!)*

---

## Key Takeaways & Actionable Fixes for `llmh`

1. **Wave 1 vs Wave 2 crossover:** `mtplx 3.1.0` was **1.55× faster** in Wave 1 (`~9.5k` tok, `124.5` vs `80.9 tok/s`), while **`llmh` was 1.20× faster in Wave 2 (`~21–25k` tok, `42.2` vs `30.8 tok/s`)** because `llmh` preserved **4/4 exact prefix-cache hits (`45.3%`)** vs `mtplx` evicting/missing 3/4 workers (`9.5%`) under 4-way 24k concurrency!
2. **Memory efficiency:** `llmh` used **2.3× less peak RSS** (`6.1 GiB` vs `13.9 GiB`), **32.6× less idle RSS** (`356 MiB` vs `11.4 GiB`), and booted **6× faster** (`2.05 s` vs `12.2 s`).
3. **Actionable bugs/improvements caught in `llmh`:**
   - **Cap mismatch (`sdpa_vector_splitk`):** `BatchSlotPool` advertises `65536` in `supported_caps`, but `batch sdpa_vector_splitk` throws HTTP 500 `cap 65536 > 32768` at wave runtime.
   - **Short-job head-of-line delay in `llmh` Wave 2:** `W7_review_patch` (`5` tokens) finished in `75.0 s` while waiting behind longer decode drains; keeping batched decode fast with MTP/continuous scheduling will close the Wave 1 gap vs `mtplx 3.1.0`.
   - **Practical worker sizing note:** splitting large modules (`engine.ts`, `App.tsx`) or using `max_tokens >= 8192` prevents mid-file truncation on both engines.
