# Goal checklist — Qwen4 text + vision

## Text (S1) — IN PROGRESS
- [x] Download official Qwen4 HF
- [x] hf2pack q4 + align (3D/group_size/skip rules bug fixed)
- [x] GpuPack per-tensor load (not 1 giant buffer)
- [x] HF tokenizer in serve
- [x] HF profile/naming fallback
- [~] Smoke open+prefill+decode (automatic loop `/tmp/qwen4_fix_loop.sh`)
- [ ] Correct text generation (tokenizer decode)
- [ ] HTTP serve with Qwen4 responding
- [ ] Metrics (tok/s, TTFT)

## Vision (S2-S4) — PENDING
- [ ] S2: extract image embeddings (MLX sidecar or our own encoder) for the Qwen4 visual tower
- [ ] S3: prefill with embeddings injected in the engine (replace image_token_id positions)
- [ ] S4: OpenAI image_url/base64 endpoint in serve
- [ ] Smoke: question about an image -> coherent answer

## Notes
- N-gram/PLE/vision weights stay sidecar (not in the GPU hot path).
- MLX allowed as a vision sidecar; core decode in llmh.
