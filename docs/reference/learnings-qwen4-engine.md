# Learnings — Qwen4 on our own engine

Short log of learnings from real use (feedback loop). It is not a spec.

## How to log
- Date + context (model/pack, cpu/metal backend, prompt/task)
- What happened (good/bad, a number if there is one)
- Action/hypothesis

## Entries
- 2026-12-18 — Setup: `serve` (Rust) comes up on `LLMH_BIND=127.0.0.1:8011` with compatible `/v1/models` and `/v1/chat/completions`; provider `llmh` configured in pi. Smoke OK (it answered, but the 8-token limit landed in reasoning_content — adjust `max_tokens`/thinking when testing).
- 2026-12-18 — Model: base `Qwen4-35B-A3B` (MTPLX pack) as the parity/metric default. Swift-Qwen4-35B-A3B is a candidate for a “fast executor” profile (same architecture/MTP/template), not a replacement for base on complex tasks.
- 2026-12-18 — Strategy: run Qwen4 on our engine first, collect feedback; only then generalize loader/profile to other models (HF FP8/base) via an HF→pack importer.
- 2026-12-18 — Pi + our engine: without `LLMH_QSA_INDEXER=1` serve comes up with context 2048 (DENSE_CONTEXT) and pi fails with "prompt tokens (6418) + max_tokens (256) exceeds context limit 2048". With `LLMH_QSA_INDEXER=1` serve comes up (32k) and answers. Learning: the local serve default should enable the indexer (or document it) for use with agents.
- 2026-12-18 — Pi tool use via our serve: plain curl and `pi -p` text ok; but a pi agent session with tools failed with "generation ended inside an incomplete tool-call block". Points to a tool-calling/streaming compatibility gap in the server for the agent loop. Next: test with tool calling disabled/simpler and inspect the response format.
- 2026-12-18 — Truncated tool calling: pi agent with tools failed with "generation ended inside an incomplete tool-call block" when max_tokens was 256. Fix: the server raises the minimum to 4096 when the request has tools. Learning: a low max_tokens default breaks the agent loop; tool use needs a larger output budget.
- 2026-12-18 — Restarting serve kills the active worker. When adjusting the server, restart only in a window with no worker, or relaunch the worker right after.
- 2026-12-18 — pi worker truncating: even with 4096 max_tokens, long answers with reasoning + tool calls get truncated. Mitigate: short instructions/"edit directly, no explanation", raise the limit when there are tools, or break the task into smaller steps.
- 2026-12-18 — Benchmark of our serve (metal, QSA 32k, mtp_depth=2, MTPLX pack): 52.12 tok/s (128 completion tokens, 39 prompt, 2.456s, 1 req). MTPLX:8010 did not answer the check (not running). Next: bring up MTPLX and compare the same prompt/config.
- 2026-12-18 — hf2pack: raw merge+rename ok, classifier for quantizable weights added. Missing: FP8/BF16 dequant + q4/q8 quant + test with a real HF model (Qwen4).
- 2026-12-18 — pi metrics (agentsview): recent qwen4-mtplx sessions ~8-24 tok/s end to end (includes thinking/tools/turns), far below the pure 53 tok/s measured by curl. Points to a large overhead in the agent loop (tool roundtrips, large context). Measure separately: pure generation vs agent session.
- 2026-12-18 — Framework bench (run_decode.py) on llmh 8011, 1k ctx, 1 run no-warmup: decode 95.41 tok/s, TTFT 7.39s, 64 completion tokens. Run with --runs 3 --warmup 1 for a stable number and compare with MTPLX in the same script.
- 2026-12-18 — Real-task bench (bench/run_llmh.py, 20 tasks, 1 sample, temp 0.2) on llmh serve 8011: 20/20 pass, 41.06 tok/s, avg_out 327 tok. Script adapted from run_llama.py for the OpenAI/usage endpoint of our server.
- 2026-12-18 — Attempted comparative MTPLX benchmark: mtplx serve came up on 8010 but loaded `mtplx-qwen38-27b-optimized-speed` (default), not Qwen4-35B-A3B; host under memory pressure (swap ~5.6GB). Comparison invalid. To compare: run mtplx with the same Qwen4-35B-A3B model and the same prompt, in a window with no other serve holding the GPU.
- 2026-12-18 — MTPLX benchmark blocked: the mtplx v2.13.3 venv (mlx_lm) failed with "Model type qwen4_moe not supported" when loading the Qwen4-35B-A3B-MTPLX-Bare-Speed pack. No side-by-side comparison on the same host via this path.
- 2026-12-18 — max_tokens ceiling: default 256 broke xhigh reasoning (the model spent the budget thinking and returned length). MTPLX uses remaining_context. Fix: default=max(context_limit) and engine_thread clamps to what is available. No artificially low ceiling.
- 2026-12-18 — Same-model comparison (Qwen4-35B-A3B-MTPLX-Bare-Speed, 1k, run_decode.py, 1 run no-warmup): MTPLX (repo ~/Projetos/MTPLX, port 8010) decode 70.77 tok/s, TTFT 0.995s. llmh (port 8011, QSA 32k, mtp_depth=2) decode 53.32 tok/s, TTFT 2.4-7.4s. Gap: decode ~25% lower on llmh, TTFT much higher on llmh. Investigate prefill/TTFT and the decode path.
- 2026-12-18 — 1k bench with warmup (3 runs, run_decode.py): decode 104-112 tok/s (median 110.65), warm TTFT 0.96-1.03s; first-run TTFT 8.69s. Steady-state decode better than the earlier no-warmup measurement; warm TTFT close to MTPLX (0.995s) but cold is high. Compare with MTPLX under the same conditions (warmup/runs).
- 2026-12-18 — FAIR warmup comparison (1k, 3 runs, same model Qwen4-35B-A3B-MTPLX-Bare-Speed): llmh median decode 110.65 tok/s, warm TTFT 0.97s (cold 8.69s). MTPLX median decode 61.85 tok/s, warm TTFT 0.92s. Steady-state llmh better at decode; warm TTFT similar; cold TTFT worse on llmh. Repeat at 8k/32k.
- 2026-12-18 — PREFILL_CHUNK=2048 test (8k): median TTFT 8.46s, decode 94.23 tok/s (worse than default). A larger chunk did not help here.
- 2026-12-18 — Real-task comparison (20 tasks, 1 sample, temp 0.2): llmh 20/20, 41.06 tok/s, avg_out 327. MTPLX 18/20, 84.89 tok/s, avg_out 543 (failed n_queens,rle). MTPLX faster per token but generated more tokens; llmh more accurate in this sample.
- 2026-12-18 — Real tasks temp=0 (20 tasks): llmh 20/20, 89.52 tok/s, avg_out 379. MTPLX 20/20, 93.83 tok/s, avg_out 474. Same quality; MTPLX slightly faster overall (generates more tokens). The difference in generated tokens suggests a residual template/sampling difference.
- 2026-12-18 — 8k TTFT breakdown: prefill_ms=7384ms (prompt 8090) ~ the whole TTFT. The bottleneck is GPU prefill, not host/decode.
- 2026-12-18 — Chunk 4096 (8k): TTFT 7.41s, decode 96.43 tok/s. No gain vs default. 8k prefill ~7.38s dominates TTFT.
- 2026-12-18 — MTP depth toggle: depth=1 -> 102.97 tok/s 1k; depth=2 -> 110.65 tok/s. Depth 2 better at decode.
- 2026-12-18 — MTP depth 3 toggle: 99.04 tok/s 1k (below depth 2). Best = depth 2.
- 2026-12-18 — Tasks temp=0 2 samples (40 tasks): llmh 40/40, 88.41 tok/s, avg_out 379. MTPLX 40/40, 87.58 tok/s, avg_out 494. llmh slightly ahead in tok/s; MTPLX generates more tokens.
- 2026-12-18 — IDXP prefill pipe toggle OFF (8k): TTFT 7.76s, decode 100.64 tok/s (worse TTFT than default 7.55s). Pipe ON helps.
- 2026-12-18 — Chunk 512 (8k): TTFT 8.64s, decode 99.59 tok/s. Worse than default 1024.
- 2026-12-18 — Chunk 8192 (8k, 1 chunk): TTFT 7.42s, decode 106.94 tok/s. No clear gain.
- 2026-12-18 — IDXR_MOE_BF16=0 toggle (8k): TTFT 7.95s, decode 92.06. Worse than default ON.
- 2026-12-18 — Warmup 1024 tokens: 8k TTFT 7.40s, decode 101.46. No gain vs warmup 256.
- 2026-12-18 — GDN TG=2 toggle (8k): 1st batch 7.06s/95.83 (good), confirmation 7.78s/100.58 (noise). Inconsistent.
- 2026-12-18 — GDN TG=8 toggle (8k): TTFT 7.55s, decode 100.90. No gain.
