# Task S10b — Batched `prefill_vision` (`21.0s → ~1.0s` para `1,043` tokens)

**Motivação (medida em `:8011` após S10a `b6c742b`):**
O encode `1280×800` caiu de **`51–65s → ~5.1s` (`10×`)**, mas `vision_prefill_ms` ainda leva **`21,025 ms`** para `1,043` tokens (texto normal de `1K` leva **`~0.8s`**!) porque `MetalEngine::prefill_vision` (`metal_engine.rs:706-729`) força `EncodeMode::LegacySerial` e roda `1,043` forward passes `M=1` seriais.

## Arquivo permitido (apenas este 1)
- `engine/crates/gpu/src/metal_engine.rs`

*(Não editar outros arquivos; não commitar/push; não reiniciar `serve` nem rodar testes GPU.)*

## Contrato e Invariantes

1. **Reusar `prefill_batched_chunk` / `PrefillWorkspace` em `MetalEngine::prefill_vision` (`metal_engine.rs:706-729`):**
   - Manter `self.settle_restore()?`, `validate_prefill_ids(ids, self.vocab_size)?`, `self.reset()`.
   - Se `ids.is_empty()`, retornar erro ou manter comportamento atual (`ensure!(img_offset == image_embeds.len())`).
   - Para chunks com `ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS`:
     - Alocar `Arena`, `scratch_arena` e `workspace = self.new_prefill_workspace(&mut arena, ids.len())?` uma única vez (fora do loop, igual a `prefill_batched` em `metal_engine.rs:755-771`).
     - Para cada chunk `chunk = &ids[offset..offset + rows]`:
       - Coletar os pares `(row_in_chunk, embed_offset_in_floats)` onde `chunk[row_in_chunk] == image_token_id` (validando `end <= image_embeds.len()`).
       - **Injeção de embeddings de visão (zero kernel MSL novo!):**
         - No helper `prefill_batched_chunk_encode` (linha `1552`), aceitar um parâmetro opcional de patch de visão `vision_patches: Option<&[(usize, &[f32])]>` (com `None` em todos os chamadores de texto existentes — **zero mudança no caminho de texto!**).
         - Quando `vision_patches` for `Some(patches)` e `!patches.is_empty()`:
           1. Encodar e rodar `k_elem::embed_rows(...)` em um `rec.commit_and_wait()?` curto (para materializar as embeddings de texto em `embedded` `StorageModeShared`).
           2. Sobrescrever cada linha `row` no `embedded.as_f32_mut()` com `patch_slice` (`GDN_HIDDEN` floats).
           3. Abrir novo `Recorder` para continuar normalmente com `k_elem::tile_embed` e as 40 camadas!
         - Quando `vision_patches` for `None` ou vazio, **exatamente o mesmo fluxo atual** (1 único command buffer, zero overhead!).
       - Atualizar `self.history.extend_from_slice(chunk)` e `offset += rows`.
   - **Cauda curta (`ids.len() - offset < MIN_BATCH_ROWS`):**
     - Manter o loop `forward_token` com `self.vision_embed_next` (com `EncodeMode::LegacySerial` restaurado depois, exatamente como antes).
   - No final: chamar `self.sync_qsa_cache_lengths()` e manter `ensure!(img_offset == image_embeds.len(), "unused vision embeddings: used {} of {}", img_offset, image_embeds.len())`.

2. **Atenção aos chamadores internos de `prefill_batched_chunk` / `prefill_batched_chunk_encode`:**
   - Adicionar um wrapper ou passar `None` nos chamadores existentes (prefill texto) para manter o diff mínimo e limpo.

## Verificação obrigatória (CPU-only)
1. `cd engine && cargo check --release --workspace --tests`
2. `cd engine && cargo test --release -p gpu --lib -- --skip ignored`
3. `cd engine && cargo test --release -p server --lib`

Reporte o resultado exato dos 3 comandos e o `git diff --stat`.
