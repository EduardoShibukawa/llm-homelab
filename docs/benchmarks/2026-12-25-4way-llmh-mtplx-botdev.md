# 4-Way Comparison: `llmh` vs `mtplx 3.1.0` vs `botdev-port` vs `botdev-metal` v0.12.0 (2026-12-25)

**Hardware:** Apple M3 Max (48 GB unified memory), AC Power, port `18120`, strictly serialized (`lockf -k /tmp/llmh-pack.lock` / `/tmp/gpu.lock`).  
**Sampling:** `temperature=0.0`, `reasoning_effort="none"`, `chat_template_kwargs={"enable_thinking": false}`.  
**Swap telemetry:** Stable throughout (`744–856 MB / 2,048 MB`, zero OOMs).

---

## Executive Summary

| Engine | Checkpoint | Accuracy | Max Validated Prompt | Vision | Prefix Cache (`~4.3k` tok) | Boot | Idle RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llmh` (Rust/Metal)** | `qwen4-hf-q4pack` (`LLMH_BATCH_CAP=65536`, `MTP=3`) | **100% (7/7)** | **62,415 tok** (`ONYX-8841`)* | **OpenAI OK (`0.80 s` warm)** | **`4.10 s → 0.57 s`** (`4369/4398`, exact) | **`1.53 s`** | **`240–357 MiB`** |
| **`mtplx 3.1.0`** | `Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed`† | **100% (7/7)** | **70,521 tok** (`ONYX-8841`) | OpenAI OK (`0.80–1.37 s`) | `4.14 s → 0.60 s` (`4377/4398`, exact) | `12.8–52.5 s` | `11.6–12.1 GiB` |
| **`botdev-port` (`c841100`)** | `Qwen4-35B-A3B-MLX-32GB` (`tq4`, 64 slots) | **100% (6/6)** | **35,230 tok** (`QUARTZ-5518`) | **OpenAI + Anthropic + `--no-vision`** | `108.8 s → 1.05 s` (`4358/4385`)‡ | **`1.03 s`** | `517–787 MiB` |
| **`botdev-metal` v0.12.0** | `Qwen4-35B-A3B-MLX-32GB` (`tq4`, 64 slots) | **0% (0/5)** | 70,510 tok (garbled) | HTTP 400 | N/A | **`0.51–0.93 s`** | `299–410 MiB` (8k) |

> **Notes on checkpoints & caps:**
> - `*` `llmh` single-request `LONG_CONTEXT` is `262,144`, while `BatchSlotPool` defaults to `LLMH_BATCH_CAP=2048` and supports `[2048, 4096, 8192, 16384, 32768, 65536]`. With default `2048`, `llmh` rejected `>2048` prompts with HTTP 400 `context_cap_exceeded`; with `LLMH_BATCH_CAP=65536`, it passed every needle up to `62,415` tokens.
> - `†` `mtplx 3.1.0` could not load `Qwen4-35B-A3B-MLX-32GB` (`ValueError: Received 48 parameters not in model: layers.1.ple.ple_embedding.ngram_embedding.{0..15}.*`) and downgraded `--kv-quant q4` to `off` on QSA, so it ran on its native cached pack (`Bare-Speed`, 35.4 GB).
> - `‡` `botdev-port` SSD prefix cache hydrated `4,358/4,385` tokens (135× TTFT speedup), but Turn 2 replied `"104"` instead of `"CEDAR-9104"` (boundary restore quirk to investigate in `import_slot_state`).
> - `botdev-metal` v0.12.0 garbled/repeated output across all 4 tested configs (`tq4`/`bf16` × `dspark`/`--no-dspark`) on `Qwen4-35B-A3B-MLX-32GB`.

---

## 1. Prompt Size & Needle Sweep (Wall Latency & Effective Throughput)

*(Because `llmh` omits `timings` in OpenAI JSON, table shows **HTTP wall time** and **effective total tok/s = `(prompt+completion)/wall`** where relevant alongside engine-reported prefill/decode rates.)*

| Test (Expected) | `llmh` (`65k`, `MTP=3`, `bf16`) | `mtplx 3.1.0` (`Bare-Speed`, MTP on) | `botdev-port` (`tq4`, 64 slots) | `botdev-metal` v0.12.0 (`tq4`) |
| :--- | :--- | :--- | :--- | :--- |
| **`short`** (`2, 3, ..., 37`) | **PASS** · `1.85 s` (`44.8 eff`) | **PASS** · `2.25 s` (`102.3 / 32.0`) | **PASS** · `2.75 s` (`61.8 / 18.4`) | **FAIL** · `0.74 s` (`102.3 / 102.9`) |
| **`dspark_gen`** (`merge_sort`, 96 tok) | **PASS** · **`1.26 s`** (`76.3 wall gen`) | **PASS** · **`0.89 s`** (`135.4 decode`, 61/70 acc) | **PASS** · `5.65 s` (`53.8 / 19.2`) | **FAIL** · `1.09 s` (`145.2 / 112.5`) |
| **`needle_1k8`** (`MAPLE-402`) | **PASS** · **`1.75 s`** (`1,081.7 eff`, `726 MiB`) | **PASS** · `1.80 s` (`1,411.5 p`, `11.9 GiB`) | **PASS** · `41.5 s` (`45.9 p`) | **FAIL** · `2.92 s` (`717.7 p`) |
| **`needle_7k5`** (`COBALT-7419`) | **PASS** · **`7.20 s`** (`1,115.8 eff`, `1.35 GiB`) | **PASS** · `7.65 s` (`1,244.3 p`, `12.1 GiB`) | **PASS** · `208.0 s` (`38.6 p / 17.3 d`) | **FAIL** · `9.99 s` (`826.9 p`) |
| **`needle_16k`** (`AMBER-3852`) | **PASS** · **`15.55 s`** (`1,105.2 eff`, `2.16 GiB`) | **PASS** · `15.85 s` (`1,125.2 p`, `12.2 GiB`) | **PASS** · `456.5 s` (`37.6 p / 17.2 d`) | **FAIL** · `20.72 s` (`842.9 p`) |
| **`needle_32k`** (`QUARTZ-5518`) | **PASS** · **`34.96 s`** (`1,008.2 eff`, `3.77 GiB`) | **PASS** · `41.25 s` (`870.7 p`, `12.1 GiB`) | **PASS** · `975.9 s` (`36.1 p / 17.1 d`) | **FAIL** · `42.31 s` (`839.2 p`) |
| **`needle_60k/64k`** (`ONYX-8841`) | **PASS** · **`64.81 s`** (`963.2 eff`, 62,415 tok, `4.05 GiB`) | **PASS** · `110.44 s` (`644.7 p`, 70,521 tok, `9.33 GiB`) | Skipped (ETA ~32 min) | **FAIL** · `88.83 s` (`799.3 p`, 70,510 tok) |

---

## 2. Speculative Decoding & KV Quantization Matrix

| Engine & Config | Boot | Idle RSS | `short` | `dspark_gen` (96 tok) | `needle_1k8` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llmh`** `bf16, MTP=3, batch=1` | `8.63 s` | `355.6 MiB` | `1.85 s` | **`1.26 s`** (`76.3 wall gen`) | `1.84 s` (`1,029.6 eff`) |
| **`llmh`** `int8, MTP=3, batch=0` | `2.04 s` | `394.0 MiB` | **`0.81 s`** (`53.3 wall gen`) | — | `1.80 s` (`1,051.1 eff`) |
| **`llmh`** `bf16, MTP=0, batch=1` | `1.54 s` | **`239.5 MiB`** | `1.16 s` (`37.0 wall gen`) | `2.03 s` (`47.3 wall gen`) | — |
| **`mtplx 3.1.0`** `256k, MTP on` | `52.49 s` | `11.9 GiB` | `2.25 s` (`32.0 d`) | **`0.89 s`** (`135.4 d`) | `1.80 s` (`1,411.5 p`) |
| **`mtplx 3.1.0`** `256k, --no-mtp` | `46.80 s` | `11.7 GiB` | `1.86 s` (`43.8 d`) | `2.57 s` (`41.1 d`) | — |
| **`botdev-port`** `8k, f32, dspark` | `1.03 s` | `786.9 MiB` | `1.56 s` (`82.2 / 34.7`) | — | `35.9 s` (`53.6 p`) |
| **`botdev-port`** `8k, tq4, --no-dspark` | `1.03 s` | `516.6 MiB` | `1.79 s` (`92.2 / 28.4`) | `3.78 s` (`28.3 d`) | — |
| **`botdev-metal`** `8k, bf16, dspark` | `0.87 s` | `409.6 MiB` | `0.78 s` (garbled) | `1.08 s` (`112.6 d`, garbled) | `2.91 s` (garbled) |

---

## 3. Concurrency, Prefix Cache & Vision

### Concurrency
| Parallel Requests | `llmh` (`batch=1`) | `mtplx 3.1.0` | `botdev-port` (`tq4`, 64 slots) | `botdev-metal` v0.12.0 (`tq4`) |
| :---: | :---: | :---: | :---: | :---: |
| **4 parallel** | **4/4 · `2.59 s`** (`1.39 GiB`) | **4/4 · `2.86 s`** (`9.58 GiB`) | **4/4 · `1.51 s`** | 4/4 · `3.22 s` (garbled) |
| **8 parallel** | **8/8 · `4.33 s`** (`1.87 GiB`) | **8/8 · `1.34 s`** (`9.64 GiB`) | **8/8 · `3.09 s`** | 8/8 · `3.67 s` (garbled) |

### Multi-Turn Prefix Cache (`~4.3k` tok)
| Engine | Turn 1 Cold | Turn 2 Warm | `cached_tokens` | Turn 2 Answer |
| :--- | :---: | :---: | :---: | :---: |
| **`llmh`** (`exact` + disk) | `4.104 s` | **`0.572 s`** (`7,706.7 eff`) | `4,369 / 4,398` | **`CEDAR-9104`** |
| **`mtplx 3.1.0`** (`ssd-session-cache on`) | `4.143 s` | `0.595 s` (`10,816.8 eff`) | `4,377 / 4,398` | **`CEDAR-9104`** |
| **`botdev-port`** (`--prefix-cache-dir`) | `108.842 s` | `1.046 s` (`5,475.8 eff`) | `4,358 / 4,385` | `"104"` (partial restore quirk) |

### Vision (Qwen4-VL)
| Test | `llmh` | `mtplx 3.1.0` | `botdev-port` | `botdev-metal` v0.12.0 |
| :--- | :--- | :--- | :--- | :--- |
| **`red_blue`** (256×256) | **PASS** · `"I see a red square centered on a blue background."` (`3.77 s` cold load, `3.60 GiB`) | **PASS** · `"A red square centered on a blue background."` (`1.37 s`) | **PASS** · `"A red square centered on a blue background."` (`1.85 s`) | **HTTP 400** |
| **`HELLO 2026`** (512×256) | **PASS** · **`"HELLO 2026"`** (**`0.797 s`** warm, `3.63 GiB`) | **PASS** · `"hello 2026"` (`0.799 s`) | **PASS** · `"HELLO 2026"` (`2.72 s` OpenAI, `2.73 s` Anthropic) | **HTTP 400** |

---

## Takeaways

1. **`llmh` wins overall for long sessions on M3 Max:** fastest wall latency across **`1.8k` → `60k` tokens** (`1.75 s` → `64.81 s`, ~`963–1,116 eff tok/s`), fastest **warm prefix cache** (`0.572 s`), fastest **warm vision OCR** (`0.797 s`, exact uppercase), **33× lower idle RSS** than `mtplx 3.1.0` (`240–357 MiB` vs `11.6–12.1 GiB`), and **100% accuracy**.
2. **`mtplx 3.1.0` wins short burst MTP decode** (`135.4 tok/s`, `0.89 s` for 96 tokens vs `llmh` `1.26 s`) and 8-way short concurrency (`1.34 s`), at the cost of `12 GiB` idle RSS, `13–52 s` boot, and incompatibility with the `MLX-32GB` 16-head Q4 PLE checkpoint.
3. **`botdev-port` achieves 100% accuracy, working Qwen4-VL vision (OpenAI + Anthropic + `--no-vision`), `ctx=262144` dynamic TQ4-H32 KV cache, and 64 lazy slots** — clearly outperforming `botdev-metal` v0.12.0 on correctness and vision on `MLX-32GB`. Closing its prefill speed gap (`36–46` vs `1,000+ tok/s`) requires tiled `simdgroup_matrix` GEMM, grouped MoE, and chunked GDN prefill.
4. **Actionable improvement noted for `llmh`:** consider bumping/auto-sizing default `LLMH_BATCH_CAP` or exposing a clearer doc/default note since `BatchSlotPool` supports up to `65536` while defaulting to `2048`.
