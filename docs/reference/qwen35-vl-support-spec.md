# Spec — Suporte Qwen3.5 MoE VL (HF) no llmh

## Alvo (modelo baixado)
- HF cache: `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B` (snapshot presente)
- `model_type=qwen3_5_moe`, `architectures=['Qwen3_5MoeForConditionalGeneration']`
- `vision_config`: hidden=1152, intermediate=4304, depth=27, patch=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=2048
- `text_config`: hidden=2048, layers=40, heads=16, kv_heads=2, head_dim=256, vocab=248320, experts=256, top_k=8, moe_intermediate=512, rope mrope interleaved [11,11,10], max_pos=262144, layer_types linear_attention/full_attention
- tokens: image=248056 video=248057 vision_start=248053 vision_end=248054

## O que já temos
- Decoder Qwen3.5/Qwen4 MoE (GDN + QSA) no engine Metal (pack MTPLX).
- Serve OpenAI-compat texto.
- hf2pack esqueleto.

## Delta necessário (visão)
1. **Model profile/loader HF**: detectar `Qwen3_5MoeForConditionalGeneration` (text_config + vision_config) e mapear pesos.
2. **Vision encoder** (ViT): patch embed (conv3d temporal_patch_size=2), bloques attention MLP, norm, spatial merge.
3. **Projector/merger**: out_hidden_size=2048 -> hidden do texto.
4. **MM preprocess**: image -> patches/tokens (preprocessor_config), inserir tokens <vision_start><image>...<vision_end> no prompt.
5. **Serve API**: aceitar `messages[].content` com image_url/base64 (OpenAI compat) e produzir embeddings de imagem.
6. **Engine boundary**: prefill com embeddings mistos (texto + visão) ou injeção de embeddings nas posições de image tokens.

## Slice mínimo (vertical)
- S0: profile HF detecta modelo VL e expõe capacidades (text-only vs vision). Sem quebrar MTPLX.
- S1: carregar pesos do decoder a partir do HF safetensors (reusar caminho qwen3_5_moe; atenção a nomes). Provar decode texto igual/aceitável.
- S2: preprocess imagem + vision encoder em CPU/Metal isolado -> vetor embeddings (shape [n,2048]). Teste de shape/NaN.
- S3: injetar embeddings no prefill (substituir posições image_token_id) e gerar descrição curta de imagem.
- S4: endpoint OpenAI image_url/base64 + bench/qualidade.

## Riscos
- Peso/nome de tensor diferente do pack MTPLX.
- mrope/posições visuais.
- memória (encoder visão + decoder).
- precisão bf16/fp16.

## Prova/gates por slice
- S0: `cargo check` + testes existentes.
- S1: G-ident/text parity em prompt texto.
- S2: shape/dtype/NaN + hash estável.
- S3: resposta coerente para imagem de teste.
- S4: request OpenAI compat com imagem.

## Arquitetura (extensível)
- **ModelProfile** (detecta por `config.model_type`/`architectures`): `Qwen35MoeText`, `Qwen35MoeConditionalGeneration(VL)`. Mesmo decoder, VL adiciona `vision_tower` + `mm_projector`.
- **Componentes**: `TextDecoder` (existe), `VisionEncoder` (novo), `MMProjector/Merger` (novo), `MMPreprocessor` (novo).
- **HF weight mapper** por profile (Strategy): mapeia nomes HF (`model.language_model.*`, `model.visual.*`) -> nomes internos/pack. Sem if espalhado.
- **Serve capability flag**: `supports_vision` no profile; endpoint aceita image só quando true.
- **Prefill boundary**: `prefill_tokens(ids)` existente + `prefill_embeddings(mixed_embeddings, positions)`/substituição em image_token_id (slice S3).

## Próximo passo concreto
S0: estender detector/profile para reconhecer `Qwen3_5MoeForConditionalGeneration` e mapear nomes HF do decoder+visual (só mapeamento/shape, sem carregar visão). Provar que decoder texto mapeia 1:1.

## Achados de referência (subagent, 2026-12-19)
- **Transformers**: separar `vision tower + patch merger/projector + text model`; substituir embeddings nos tokens de imagem (`masked_scatter`); MRoPE 3D (`get_rope_index`); Qwen3-VL deepstack features injetadas nas camadas iniciais do texto.
- **mistral.rs (Rust)**: traits/componentes `MultimodalModel`/`InputsProcessor`/`ImagePreProcessor`; preprocess -> expand placeholders -> encode visual -> injetar em `input_embeds` (slice_assign) -> prefill; cache de encoder (LRU); MRoPE com delta para decode; Qwen3.5-MoE reutiliza visão Qwen3-VL + texto híbrido.
- **llama.cpp**: mmproj separado (`mtmd`), chunks texto/imagem, embeddings no decode do LLM, M-RoPE positions expostas na API.
- Implicação para llmh: implementar por componentes (VisionEncoder, Merger, MMPreprocess, injector) e manter decoder texto intacto; S3 = injeção de embeddings no prefill (boundary novo).

## Status
- S0: mapeamento HF nomes + loader fallback + spec ✅
- S1-S4: pendentes (S1 bloqueia execução texto do modelo HF base; visão depende de S1+S2+S3).
