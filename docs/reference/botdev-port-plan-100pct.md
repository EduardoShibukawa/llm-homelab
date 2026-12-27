# Plano: port botdev-metal 100% igual (validado por testes)

## Recursos disponíveis
- Binário original: `.tmp-botdev/botdev-metal-v0.12.0/bin/botdev-metal`
- Decompilação completa: `.tmp-botdev/kuna-full/botdev-metal.c` (1371 funções)
- Kernels Metal compilados: `.tmp-botdev/botdev-metal-v0.12.0/bin/qwen4.metallib`
- Golden: `gen_ids: 11751 13 561 6511 314 9338`
- Build: `cd botdev-port && make -j4`
- Self-test: `lockf /tmp/gpu.lock ./build/botdev-port --self-test`
- Teste serve: `lockf /tmp/gpu.lock ./build/botdev-port serve --model <dir> --port 8199 --ctx-size 8192 --max-concurrent 4 --batch-slots 4`

## Fase 0 — Baseline (CONCLUÍDA)
- [x] Golden passa
- [x] Self-test passa
- [x] Serve mode funciona (até 65536 ctx, 4 slots)
- [x] QSA batch path estável
- [x] SSD prefix cache
- [x] Iterações 1-17 documentadas

## Fase 1 — tq4 (KV quantization 4-bit) — PRIORIDADE ALTA
**Objectivo:** reduzir memória KV 4×, permitir mais slots em contexto longo.

### 1.1 Análise
- [x] Pesquisar decompilação para funções que usam `dsa_kv_store_tq4`, `dsa_indexer_score_tq4`, `dsa_flash_decode_p1_tq4`
- [x] Extrair nomes de kernels tq4 do qwen4.metallib (strings)
- [x] Identificar formato tq4: bits por valor, group size (32, `TQ4-H32`), scale/min em `half2` (20 bytes/grupo, `0xa0`/head-256)
- [x] Comparar com tq4 do MLX (se existir)

### 1.2 Implementação
- [x] Adicionar flag `--kv-quant tq4` ao CLI (main.cpp)
- [x] Adicionar parâmetro `kv_quant` ao config/engine
- [x] Implementar kernels Metal: `attn_k_prep_tq4`, `attn_decode_tq4`, `attn_decode_masked_tq4` (`fwht32` + `tq4_store_group32`)
- [x] Modificar `GpuLayerState` para alocar buffers tq4 (4-bit + `half2` scale/min)
- [x] Modificar k_prep/v_prep para quantizar antes de store
- [x] Modificar attn_decode para dequantizar ao ler (e aplicar `fwht32` inverso no output)
- [x] Atualizar `export_slot_state`/`import_slot_state` (versão 2 para TQ4)

### 1.3 Validação
- [x] Golden passa com `--kv-quant tq4` e `BOTDEV_KV_QUANT=tq4`
- [x] Self-test passa (`dense_cos=0.995691`, `masked_cos=0.995551`)
- [x] Comparar saída dense vs tq4 em prompt longo (~2400 tokens, 16/16 tokens idênticos)
- [x] Medir memória GPU (`816.0 MiB` → `127.5 MiB`, **6.4×** menor que f32 / **3.2×** menor que bf16)

### Critério de aceitação
- `BOTDEV_KV_QUANT=tq4` ou `--kv-quant tq4` produz mesma saída que f32/bf16
- Memória KV reduzida para 1/6.4 vs f32 (1/3.2 vs bf16)

## Fase 2 — Contexto 262144 — PRIORIDADE ALTA
**Objectivo:** suportar contexto até 262144 como o original.

### 2.1 Análise
- [x] Identificar como o original aloca KV para 262144 (TQ4-H32 + pool de slots)
- [x] Pesquisar decompilação por `slot_ctx`, `0xa0`, `max_concurrent`
- [x] Confirmar que TQ4-H32 reduz KV 6.4× vs f32 (3.2× vs bf16)

### 2.2 Implementação
- [x] Implementar alocação dinâmica e lazy de KV por sequência (`ensure_kv_cap`, arranca em 4096 e duplica sob demanda até `ctx_size`)
- [x] Auto-activar `tq4-h32` quando `ctx_size > 65536` sem override explícito
- [x] Remover tecto `65536` de `pctx` (suporta até `max_position_embeddings`, >= 262144)
- [x] Libertar KV sobredimensionado (`>16384`) em `slot_reset` e estado completo em idle release

### 2.3 Validação
- [x] Serve arranca com `ctx=262144` (`init_kv_mib=0.0`)
- [x] Prefill longo em `ctx=262144` sem OOM: `needle_16k` (17.168 tok → `AMBER-3852`) e `needle_32k` (35.230 tok → `QUARTZ-5518`), decode estável em `17.1–17.3 tok/s`
- [x] Golden passa com `--ctx-size 262144` (`43.0 tok/s` decode; `54.8 tok/s` após `c841100`)

### Critério de aceitação
- `--ctx-size 262144` funciona em serve mode

## Fase 3 — max-concurrent 64 — PRIORIDADE MÉDIA
**Objectivo:** suportar até 64 sequências concorrentes.

### 3.1 Análise
- [x] Identificar como o original gere 64 slots (`pool_slots=64`, `TQ4-H32`)
- [x] Pesquisar decompilação por `slot_ctx` / `q4_batch_state`

### 3.2 Implementação
- [x] Slot pool dinâmico até 64 slots lazy (`0 MiB` enquanto ociosos), micro-batches de decode até 8

### 3.3 Validação
- [x] Serve com `--max-concurrent 64` arranca (`max_batch_slots: 64`)
- [x] 8 pedidos concorrentes processam com HTTP 200 sem erro

## Fase 4 — QSA otimizado (radix sort, tile8) — PRIORIDADE MÉDIA
**Objectivo:** fechar gap de desempenho no prefill.

### 4.1 Análise
- [ ] Extrair `dsa_indexer_score_tile8`, `dsa_indexer_top2048`, `dsa_indexer_radix_top2048_batch` do .metallib
- [ ] Identificar algoritmo de top-k (radix sort vs serial)
- [ ] Comparar com implementação actual (serial single-thread)

### 4.2 Implementação
- [x] Implementar histogram top-k paralelo 128 threads (`qsa_select_list`)
- [x] Optimizar `qsa_score` (1 SIMD group/bloco, 4 blocos/TG, 0 barreiras)
- [x] Atenção esparsa compacta (`attn_decode_sparse`, `attn_decode_sparse_tq4`) sem scan O(seq) nem `idx_mask`
- [x] Prefill batch-8 (`affine_gemv_batch8_*`, `bf16_gemv_batch8`) + shared expert batched

### 4.3 Validação
- [x] Prefill melhora (`18.1 → 38.9 tok/s`, **2.15×** em 2400 tok) e decode (`4.3 → 20.6 tok/s`, **4.8×**!)
- [x] Golden passa (`11751 13 561 6511 314 9338`, `46.5 tok/s` decode)
- [x] Paridade de saída em prompt longo (16/16 tokens idênticos FP32 vs TQ4)

## Fase 5 — dspark (speculative decoding no serve) — PRIORIDADE BAIXA
**Objectivo:** speculative decoding com draft model no serve.

### 5.1 Análise
- [x] Reutilizar MTP nativo 1L (`mtp_step_gpu`) como drafter especulativo no `serve`
- [x] Flags CLI de paridade (`--dspark`/`--no-dspark`, `--dflash2`, `--no-vision`, `--model --serve`)

### 5.2 Implementação
- [x] `slot_spec_step` slot-aware com snapshot/verify/rollback
- [x] Integrado no `scheduler_loop` (greedy `temperature==0.0`, 1 job activo, estritamente lossless)

### 5.3 Validação
- [x] `--dspark` activa speculative decoding (`dspark:true` no `/health`)
- [x] Decode mais rápido com `--dspark` (`26.96 → 28.13 tok/s` em 64 tok)
- [x] Paridade exacta carácter-a-carácter vs `--no-dspark`

## Fase 6 — dflash2 (flash attention v2) — PRIORIDADE BAIXA
**Objectivo:** flash attention para reduzir memória de atenção.

### 6.1 Análise
- [ ] Pesquisar decompilação por "dflash2", "NemoChonk"
- [ ] Identificar modelo DFlash2 (separado)
- [ ] Entender tiling strategy

### 6.2 Implementação
- [ ] Implementar flash attention tiling
- [ ] Integrar no forward pass

## Fase 7 — Vision (Qwen4-VL) — CONCLUÍDA
**Objectivo:** suporte a imagens (vision encoder + 3D interleaved mRoPE + API multimodal).

### 7.1 Análise
- [x] Config Qwen4-VL (`vision_config`: 27L, `hidden_size=1152`, `intermediate_size=4304`, `num_heads=16`, `patch_size=16`, `spatial_merge_size=2`, `out_hidden_size=2048`)
- [x] Detectar layout Conv3D MLX `[O, T, H, W, C]` (`[1152, 2, 16, 16, 3]`) vs HF `[O, C, T, H, W]`
- [x] 3D interleaved mRoPE (`mrope_section=[11, 11, 10]`, `partial_rotary_factor=0.25`) e `rope_delta` após blocos visuais

### 7.2 Implementação
- [x] Carregador lazy `VisionEncoder` (`src/vision/vision.hpp`, `src/vision/vision.mm`) para os 333 tensores BF16 (`vision_tower.*` / `model.visual.*`)
- [x] Decode de imagem via ImageIO/CoreGraphics (`data:...;base64`, `file://`, base64 cru), `smart_resize` (factor 32), Conv3D, pos_embed bilinear, axial 2D RoPE, 27 blocos ViT (`cblas_sgemm`), merger 2×2
- [x] Kernels Metal actualizados para 3D interleaved mRoPE (`attn_q_prep`, `attn_k_prep`, `attn_k_prep_tq4`, `qsa_q_prep`, `qsa_k_update`) com `kv_pos` separado de `(rope_t, rope_h, rope_w)`
- [x] `embed_override` + `rope_delta` no `Qwen4Engine` (`forward_multimodal`, `slot_prefill_multimodal`)
- [x] CLI `--image <path>` em `qwen4 generate` e endpoints HTTP OpenAI `image_url` + Anthropic `image` base64 (rejeição HTTP 400 com `--no-vision`)

### 7.3 Validação
- [x] Build limpo `-Wall -Wextra -Wpedantic` (0 warnings, 0 errors)
- [x] `--self-test: OK` (`mrope 3d parity: eq_cos=1.000000 asym_cos=0.977504`)
- [x] CLI `--image` red/blue: `"I see a red square centered on a blue background."` (363.9 ms encode)
- [x] CLI `--image` OCR `HELLO 2026`: `"HELLO 2026"` (776.3 ms encode)
- [x] HTTP OpenAI `/v1/chat/completions` HTTP 200 (2.65 s), Anthropic `/v1/messages` HTTP 200 (3.89 s), `--no-vision` HTTP 400

## Ordem de execução recomendada
1. Fase 1 (tq4) — maior impacto em memória
2. Fase 2 (262144 ctx) — depende de tq4 para caber em memória
3. Fase 4 (QSA optimizado) — melhora desempenho
4. Fase 3 (64 concurrent) — depende de tq4
5. Fase 5 (dspark) — melhora decode
6. Fase 6 (dflash2) — melhora prefill
7. Fase 7 (vision) — feature adicional

## Validação final (3-way: `botdev-metal` v0.12.0 vs `botdev-port` vs `mtplx 3.1.0`)
- [x] Golden: `gen_ids: 11751 13 561 6511 314 9338` (`71.4 tok/s` prefill, `54.8 tok/s` decode após `c841100`)
- [x] Self-test: OK (`tq4-h32`, `qsa sparse`, `mrope 3d parity`, 0 warnings / 0 errors)
- [x] Serve: `ctx=262144`, `max-concurrent=64`, `tq4`, `dspark`, vision (OpenAI + Anthropic + `--no-vision` HTTP 400), SSD prefix cache (`cached_tokens=4358/4385`, **135×** TTFT speedup)
- [x] Exatidão/recuperação: **`botdev-port` 100%** (`short`, `dspark_gen`, `1.8k MAPLE-402`, `7.5k COBALT-7419`, `16k AMBER-3852`, `32k QUARTZ-5518`, visão `red/blue` e `HELLO 2026`); `botdev-metal` v0.12.0 corrompeu/repetiu texto neste checkpoint (0/5, HTTP 400 visão); `mtplx 3.1.0` falhou no checkpoint MLX-32GB (48 tensores PLE) mas acertou 100% no pack nativo `Bare-Speed` (até 70.521 tok)
- [x] Memória idle (`ctx=8192`): `botdev-port` `516.6–786.9 MiB` vs `mtplx 3.1.0` `11.6–12.1 GiB`
- [ ] Gap de throughput bruto pendente (próxima etapa opcional): prefill `36–46 tok/s` (`botdev-port`) vs `718–843 tok/s` (`botdev-metal`) / `645–1.412 tok/s` (`mtplx 3.1.0`) — requer GEMM tiled (`simdgroup_matrix` batch-32/64) e MoE agrupado
- [x] `--dflash2` drafter externo não portado (flag CLI aceita com aviso explícito; MTP nativo cobre `--dspark`)

## Notas
- Cada fase deve ser commitada separadamente
- Cada fase deve ter testes de regressão
- Usar decompilação como referência, não copiar código
- Manter C++20 + Obj-C++ + Metal, sem deps externas