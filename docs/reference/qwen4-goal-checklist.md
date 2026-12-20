# Goal checklist — Qwen4 texto + visão

## Texto (S1) — EM ANDAMENTO
- [x] Download Qwen4 oficial HF
- [x] hf2pack q4 + align (bug 3D/group_size/skip rules corrigidos)
- [x] GpuPack per-tensor load (sem 1 buffer gigante)
- [x] Tokenizer HF no serve
- [x] Profile/naming HF fallback
- [~] Smoke open+prefill+decode (loop automático `/tmp/qwen4_fix_loop.sh`)
- [ ] Geração de texto correta (tokenizer decode)
- [ ] Serve HTTP com Qwen4 respondendo
- [ ] Métricas (tok/s, TTFT)

## Visão (S2-S4) — PENDENTE
- [ ] S2: extrair embeddings de imagem (MLX sidecar ou encoder próprio) para Qwen4 visual tower
- [ ] S3: prefill com embeddings injetados no engine (substituir posições image_token_id)
- [ ] S4: endpoint OpenAI image_url/base64 no serve
- [ ] Smoke: pergunta sobre imagem -> resposta coerente

## Notas
- N-gram/PLE/vision weights ficam sidecar (não GPU hot path).
- MLX permitido como sidecar de visão; core decode no llmh.
