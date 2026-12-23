# Spec — Qwen3.5 MoE VL (HF) support in llmh

## Target (downloaded model)
- HF cache: `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B` (snapshot present)
- `model_type=qwen3_5_moe`, `architectures=['Qwen3_5MoeForConditionalGeneration']`
- `vision_config`: hidden=1152, intermediate=4304, depth=27, patch=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=2048
- `text_config`: hidden=2048, layers=40, heads=16, kv_heads=2, head_dim=256, vocab=248320, experts=256, top_k=8, moe_intermediate=512, rope mrope interleaved [11,11,10], max_pos=262144, layer_types linear_attention/full_attention
- tokens: image=248056 video=248057 vision_start=248053 vision_end=248054

## What we already have
- Qwen3.5/Qwen4 MoE decoder (GDN + QSA) in the Metal engine (MTPLX pack).
- OpenAI-compat text serving.
- hf2pack skeleton.

## Required delta (vision)
1. **HF model profile/loader**: detect `Qwen3_5MoeForConditionalGeneration` (text_config + vision_config) and map weights.
2. **Vision encoder** (ViT): patch embed (conv3d temporal_patch_size=2), attention MLP blocks, norm, spatial merge.
3. **Projector/merger**: out_hidden_size=2048 -> text hidden.
4. **MM preprocess**: image -> patches/tokens (preprocessor_config), insert tokens <vision_start><image>...<vision_end> into the prompt.
5. **Serve API**: accept `messages[].content` with image_url/base64 (OpenAI compat) and produce image embeddings.
6. **Engine boundary**: prefill with mixed embeddings (text + vision) or injection of embeddings at the image token positions.

## Minimum slice (vertical)
- S0: HF profile detects the VL model and exposes capabilities (text-only vs vision). Without breaking MTPLX.
- S1: load decoder weights from HF safetensors (reuse the qwen3_5_moe path; watch the names). Prove text decode equal/acceptable.
- S2: image preprocess + vision encoder on CPU/Metal in isolation -> embeddings vector (shape [n,2048]). Shape/NaN test.
- S3: inject embeddings into prefill (replace image_token_id positions) and generate a short image description.
- S4: OpenAI image_url/base64 endpoint + bench/quality.

## Risks
- Tensor weight/name different from the MTPLX pack.
- mrope/visual positions.
- memory (vision encoder + decoder).
- bf16/fp16 precision.

## Proof/gates per slice
- S0: `cargo check` + existing tests.
- S1: G-ident/text parity on a text prompt.
- S2: shape/dtype/NaN + stable hash.
- S3: coherent answer for a test image.
- S4: OpenAI-compat request with an image.

## Architecture (extensible)
- **ModelProfile** (detects by `config.model_type`/`architectures`): `Qwen35MoeText`, `Qwen35MoeConditionalGeneration(VL)`. Same decoder, VL adds `vision_tower` + `mm_projector`.
- **Components**: `TextDecoder` (exists), `VisionEncoder` (new), `MMProjector/Merger` (new), `MMPreprocessor` (new).
- **HF weight mapper** per profile (Strategy): maps HF names (`model.language_model.*`, `model.visual.*`) -> internal/pack names. No scattered ifs.
- **Serve capability flag**: `supports_vision` in the profile; the endpoint accepts images only when true.
- **Prefill boundary**: existing `prefill_tokens(ids)` + `prefill_embeddings(mixed_embeddings, positions)`/replacement at image_token_id (slice S3).

## Concrete next step
S0: extend the detector/profile to recognize `Qwen3_5MoeForConditionalGeneration` and map HF decoder+visual names (mapping/shape only, without loading vision). Prove that the text decoder maps 1:1.

## Reference findings (subagent, 2026-12-19)
- **Transformers**: separate `vision tower + patch merger/projector + text model`; replace embeddings at the image tokens (`masked_scatter`); 3D MRoPE (`get_rope_index`); Qwen3-VL deepstack features injected into the early text layers.
- **mistral.rs (Rust)**: traits/components `MultimodalModel`/`InputsProcessor`/`ImagePreProcessor`; preprocess -> expand placeholders -> encode visual -> inject into `input_embeds` (slice_assign) -> prefill; encoder cache (LRU); MRoPE with delta for decode; Qwen3.5-MoE reuses Qwen3-VL vision + hybrid text.
- **llama.cpp**: separate mmproj (`mtmd`), text/image chunks, embeddings in the LLM decode, M-RoPE positions exposed in the API.
- Implication for llmh: implement by components (VisionEncoder, Merger, MMPreprocess, injector) and keep the text decoder intact; S3 = embedding injection in prefill (new boundary).

## Status
- S0: HF name mapping + loader fallback + spec ✅
- S1-S4: pending (S1 blocks text execution of the base HF model; vision depends on S1+S2+S3).
