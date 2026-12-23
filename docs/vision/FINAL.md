---
id: VISION-FINAL
title: "Final Vision — Our Own Inference Engine"
type: vision
status: active
layer: "1. Vision & Master Architecture"
updated: 2026-12-10
---

# Final Vision

## Goal
A maximum-performance, open-source inference engine with complete documentation.

## Success Criteria

| Metric | Target | How to measure |
|---|---|---|
| Decode tok/s (warm, no thinking) | ≥ 130 (stretch) | decode_bench |
| Decode tok/s (warm, with thinking) | ≥ 100 (stretch) | decode_bench (`reasoning_effort=low` variant; ASR-001) |
| Thinking off | 0 reasoning tokens | trace |
| Grade (s2_kv_wal) | non-inferiority (N ≥ 36, margin δ = 20 pp) | LiveBench matrix |
| Grade (e1_etl_pipeline) | informational metric | LiveBench matrix |
| Tool-calling | parser 100% golden + non-inferiority (N ≥ 36, margin δ = 20 pp) | LiveBench matrix |
| Startup (cold) | < 15s | health check |
| Peak memory | MTPLX −4 GB (ASR-001) | ASR-001 |
| Maximum context | ≥ 262K | test |

## Final Features (beyond V1)

1. **Expert streaming**: SSD → unified memory, prefetch (large models)
2. **n-gram drafting (prompt lookup)**: speculative drafting, optional (PLE is a model component, Phase 0)
3. **Conversation cache**: park cache in RAM + file
4. **Rope scaling**: yarn for contexts > 262K (KV memory ~25.5 GiB at 1M, requires KV q4)
5. **Persistent expert profile**: saves routing counts, restores them on the next start

Note: Multi-GPU, KV host registration and KV streaming were removed (not applicable on UMA/Apple Silicon).

## Final Stack

- **Language**: Zig or Rust (to be decided in Phase -1)
- **Compute**: Metal (shaders) + the chosen language
- **Model format**: Safetensors (mmap)
- **API**: the chosen language (neutral HTTP library)
- **Concurrency**: threads + kqueue (Zig) or tokio (Rust)

## Publication

- GitHub (open-source, MIT license)
- README with benchmarks
- Contribution guide
- Complete documentation (ADRs, PRDs, specs, learnings)