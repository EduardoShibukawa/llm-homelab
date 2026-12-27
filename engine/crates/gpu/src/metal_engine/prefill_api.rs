//! Prefill entry points: M=1, batched (V12), vision, teacher-forced
//! diagnostics, and the double-buffered path.

use super::*;

use objc2::rc::autoreleasepool;

impl MetalEngine {
    /// Prefill with vision embeddings injected at image_token_id positions.
    ///
    /// S10b: chunks de até `MIN_BATCH_ROWS` tokens seguem pelo caminho em
    /// lote (`M=rows`, mesmo workspace de [`Self::prefill_batched`]) com as
    /// linhas de visão injetadas no buffer de embeddings compartilhado após
    /// materializar o embedding de texto; a cauda curta (< `MIN_BATCH_ROWS`)
    /// permanece no decode `M=1` já validado via `vision_embed_next`.
    pub fn prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        self.settle_restore()?;
        validate_prefill_ids_with_cap(ids, self.vocab_size, self.qsa_cap)?;
        self.reset();
        let saved_mode = self.encode_mode;
        self.encode_mode = EncodeMode::LegacySerial;
        let mut img_offset = 0usize;
        let mut result = Vec::new();
        let mut offset = 0usize;
        if ids.len() >= crate::prefill::MIN_BATCH_ROWS {
            let mut arena = Arena::new(&self.ctx.device);
            let mut scratch_arena = Arena::new(&self.ctx.device);
            let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;
            while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
                let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
                let chunk = &ids[offset..offset + rows];
                let mut patches: Vec<(usize, &[f32])> = Vec::new();
                for (row, &id) in chunk.iter().enumerate() {
                    if id == image_token_id {
                        let end = img_offset + GDN_HIDDEN;
                        ensure!(
                            end <= image_embeds.len(),
                            "vision embeddings too short: need {} have {}",
                            end,
                            image_embeds.len()
                        );
                        patches.push((row, &image_embeds[img_offset..end]));
                        img_offset = end;
                    }
                }
                result = self.prefill_batched_chunk_vision(
                    chunk,
                    &mut workspace,
                    &mut scratch_arena,
                    &patches,
                )?;
                self.history.extend_from_slice(chunk);
                offset += rows;
            }
        }
        // Cauda curta no regime M=1 aprovado.
        for &id in &ids[offset..] {
            if id == image_token_id {
                let end = img_offset + GDN_HIDDEN;
                ensure!(
                    end <= image_embeds.len(),
                    "vision embeddings too short: need {} have {}",
                    end,
                    image_embeds.len()
                );
                self.vision_embed_next = Some(image_embeds[img_offset..end].to_vec());
                img_offset = end;
            }
            let logits = self.forward_token(id)?;
            result = logits;
            self.history.push(id);
        }
        self.encode_mode = saved_mode;
        self.sync_qsa_cache_lengths();
        ensure!(
            img_offset == image_embeds.len(),
            "unused vision embeddings: used {} of {}",
            img_offset,
            image_embeds.len()
        );
        Ok(result)
    }

    /// Inherent prefill retaining logits for every position, used by E2E
    /// parity. The `LmEngine` trait intentionally returns only the last row.
    pub fn prefill_all(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let logits = self.prefill_impl(ids, true)?;
        self.sync_qsa_cache_lengths();
        Ok(logits)
    }

    /// Prefill em lote na GPU (V12, marco V-M2.5).
    ///
    /// O caminho padrão de [`LmEngine::prefill`] continua sendo M=1 para não
    /// alterar a paridade bit-exata aprovada pela V9/V11a.  Este entry point
    /// explícito usa `M=T` nos chunks de até `PREFILL_CHUNK` tokens (1024 na
    /// V17; era 512): projeções `qmm`,
    /// MoE por `gather_qmm_rhs`, GDN com scan sequencial no mesmo dispatch e
    /// atenção não fundida.  Uma cauda menor que 128 linhas cai no decode M=1
    /// já validado.
    pub fn prefill_batched(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        validate_prefill_ids_with_cap(ids, self.vocab_size, self.qsa_cap)?;
        self.reset();
        if ids.is_empty() {
            return Err(EngineError::EmptyPrefill.into());
        }

        let mut arena = Arena::new(&self.ctx.device);
        let mut scratch_arena = Arena::new(&self.ctx.device);
        let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;

        let mut offset = 0usize;
        let mut logits = Vec::new();
        while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
            let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
            let chunk = &ids[offset..offset + rows];
            logits = self.prefill_batched_chunk(chunk, &mut workspace, &mut scratch_arena)?;
            self.history.extend_from_slice(chunk);
            offset += rows;
        }

        // Cauda curta no regime M=1 aprovado.
        for &id in &ids[offset..] {
            logits = self.forward_token(id)?;
            self.history.push(id);
        }
        ensure!(!logits.is_empty(), "prefill batched produziu logits vazios");
        Ok(logits)
    }

    /// O caminho IDXm (indexer ligado, sem o modo legado) está ativo?
    fn idxm_sparse_prefill(&self) -> bool {
        !self.legacy_indexer_prefill
            && self.layers.iter().any(|layer| {
                matches!(&layer.attention, Attention::Qsa(block) if block.indexer_enabled())
            })
    }

    /// Workspace do prefill em lote para um prompt de `prompt_rows` tokens.
    ///
    /// Com o indexer (IDXm), um prompt de até `chunk + MIN_BATCH_ROWS - 1`
    /// linhas vira um único chunk (sem o chunk de cauda de 128 linhas, que
    /// custa ~2x por linha), e o scratch do indexer vem junto.
    pub(super) fn new_prefill_workspace(
        &self,
        arena: &mut Arena,
        prompt_rows: usize,
    ) -> Result<crate::prefill::PrefillWorkspace> {
        let single = self.prefill_cfg.chunk.max_rows() + crate::prefill::MIN_BATCH_ROWS - 1;
        if !self.idxm_sparse_prefill() {
            return crate::prefill::PrefillWorkspace::new(
                arena,
                crate::prefill::workspace_capacity(prompt_rows),
            );
        }
        let capacity = if prompt_rows <= single {
            prompt_rows.max(crate::prefill::MIN_BATCH_ROWS)
        } else {
            crate::prefill::workspace_capacity(prompt_rows)
        };
        let (cap_tokens, ratio, top_k) = self
            .layers
            .iter()
            .find_map(|layer| match &layer.attention {
                Attention::Qsa(block) => block
                    .indexer_refs()
                    .map(|refs| (refs.cache.cap_tokens(), refs.dims.ratio, refs.top_k)),
                Attention::Gdn { .. } => None,
            })
            .context("prefill IDXm sem camada QSA com indexer")?;
        crate::prefill::PrefillWorkspace::with_indexer(
            arena,
            capacity,
            cap_tokens.div_ceil(ratio).max(1),
            top_k,
        )
    }

    /// Linhas do próximo chunk do prefill em lote, dado o que falta.
    ///
    /// Nunca deixa uma cauda de 1..127 linhas: ou o restante cabe inteiro no
    /// workspace (IDXm, prompt curto), ou o chunk anterior cede linhas para
    /// a cauda ficar com `MIN_BATCH_ROWS`.
    ///
    /// Com `PrefillChunkStrategy::MemoryAdaptive` o pick também consulta o
    /// dispositivo e reduz o chunk quando o working set se aproxima do
    /// orçamento sugerido pelo OS; `Fixed` mantém exatamente o comportamento
    /// atual. O sizing de workspace continua no teto (`max_rows`), nunca no
    /// pick do momento.
    pub(super) fn next_chunk_rows(&self, remaining: usize, capacity: usize) -> usize {
        if remaining <= capacity {
            return remaining;
        }
        if matches!(
            self.prefill_cfg.chunk,
            crate::prefill::PrefillChunkStrategy::MemoryAdaptive { .. }
        ) {
            use objc2_metal::MTLDevice as _;
            let allocated = self.ctx.device.currentAllocatedSize() as u64;
            let recommended = self.ctx.device.recommendedMaxWorkingSetSize() as u64;
            let rows = self.prefill_cfg.chunk.pick_with_headroom(
                remaining,
                capacity,
                allocated,
                recommended,
            );
            eprintln!(
                "prefill_chunk_adaptive: rows={} remaining={} cap={} alloc_mb={:.0} rec_mb={:.0}",
                rows,
                remaining,
                capacity,
                allocated as f64 / (1024.0 * 1024.0),
                recommended as f64 / (1024.0 * 1024.0),
            );
            return rows;
        }
        self.prefill_cfg.chunk.pick(remaining, capacity)
    }

    /// M=1 prefill returning `(last_logits, all_pre_mixer_hiddens)` so V15 can
    /// seed the persistent MTP KV cache with `(h[0..P-1], ids[1..P])`.
    pub fn prefill_with_hidden(&mut self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.prefill_with_hidden_from(ids, 0)
    }

    /// Como [`Self::prefill_with_hidden`], retendo só os hiddens das posições
    /// `hidden_from..P` (IDXg: semeadura da janela da cabeça MTP).
    pub fn prefill_with_hidden_from(
        &mut self,
        ids: &[u32],
        hidden_from: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        validate_prefill_ids_with_cap(ids, self.vocab_size, self.qsa_cap)?;
        self.reset();
        let kept = ids.len().saturating_sub(hidden_from);
        let mut hiddens = Vec::with_capacity(kept * DECODER_FLAT_HIDDEN);
        let mut last_logits = Vec::new();
        for (pos, &id) in ids.iter().enumerate() {
            last_logits = self.forward_token(id)?;
            if pos >= hidden_from {
                hiddens.extend_from_slice(self.hyper.as_f32());
            }
            self.history.push(id);
        }
        self.sync_qsa_cache_lengths();
        Ok((last_logits, hiddens))
    }

    /// Batched prefill (V12) returning `(last_logits, all_pre_mixer_hiddens)`
    /// and syncing PLE/QSA state so decode/verify/MTP can immediately follow
    /// (V15 minimal wiring per Emenda E9).
    pub fn prefill_batched_with_hidden(&mut self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.prefill_batched_with_hidden_from(ids, 0)
    }

    /// Como [`Self::prefill_batched_with_hidden`], retendo só os hiddens das
    /// posições `hidden_from..P` (IDXg: semeadura da janela da cabeça MTP em
    /// contexto longo sem alocar `P * 32 KiB` no host).
    pub fn prefill_batched_with_hidden_from(
        &mut self,
        ids: &[u32],
        hidden_from: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        validate_prefill_ids_with_cap(ids, self.vocab_size, self.qsa_cap)?;
        self.reset();
        if ids.is_empty() {
            return Err(EngineError::EmptyPrefill.into());
        }
        if ids.len() < crate::prefill::MIN_BATCH_ROWS {
            return self.prefill_with_hidden_from(ids, hidden_from);
        }

        let mut arena = Arena::new(&self.ctx.device);
        let mut scratch_arena = Arena::new(&self.ctx.device);
        let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;
        let mut hiddens =
            Vec::with_capacity(ids.len().saturating_sub(hidden_from) * DECODER_FLAT_HIDDEN);
        let mut offset = 0usize;
        let mut logits = Vec::new();
        let prefill_cfg = self.prefill_cfg;
        let pipelined = prefill_cfg.pipe.enabled()
            && self.idxp_prefill_pipe
            && !self.legacy_indexer_prefill
            && !crate::blk_qsa::idxm_profile_enabled()
            && crate::config::v12_profile_layers_none()
            && ids.len() >= 2 * crate::prefill::MIN_BATCH_ROWS;
        if pipelined {
            logits = self.prefill_batched_pipelined(
                ids,
                hidden_from,
                &mut arena,
                &mut workspace,
                &mut scratch_arena,
                &mut hiddens,
                &mut offset,
            )?;
        }
        while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
            let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
            let chunk = &ids[offset..offset + rows];
            logits = self.prefill_batched_chunk(chunk, &mut workspace, &mut scratch_arena)?;
            if offset + rows > hidden_from {
                let skip = hidden_from.saturating_sub(offset);
                hiddens.extend_from_slice(
                    &workspace.hyper.as_f32()
                        [skip * DECODER_FLAT_HIDDEN..rows * DECODER_FLAT_HIDDEN],
                );
            }
            self.history.extend_from_slice(chunk);
            offset += rows;
        }

        // Sync PLE conv_state and n-gram history from the batched workspace back
        // into the live decode/verify layer and DecodePlan before any tail or decode.
        if offset > 0 {
            let ple_hist = workspace.ple_workspace.history;
            let ple_conv = workspace.ple_workspace.conv_state.as_f32();
            for layer in &mut self.layers {
                if let Some(ple) = layer.ple.as_mut() {
                    ple.conv_state_mut().as_f32_mut().copy_from_slice(ple_conv);
                    ple.set_history(ple_hist);
                }
            }
            if let Some(plan) = self.plan.as_mut() {
                plan.set_ple_history(ple_hist);
            }
            self.sync_qsa_cache_lengths();
        }

        for (i, &id) in ids[offset..].iter().enumerate() {
            logits = self.forward_token(id)?;
            if offset + i >= hidden_from {
                hiddens.extend_from_slice(self.hyper.as_f32());
            }
            self.history.push(id);
        }
        self.sync_qsa_cache_lengths();
        ensure!(!logits.is_empty(), "prefill batched produziu logits vazios");
        Ok((logits, hiddens))
    }

    /// Executa uma camada isolada no regime de prefill em lote.
    ///
    /// Auxiliar de diagnóstico da V12: usa as mesmas larguras e kernels do
    /// prefill, mas parte de uma entrada fornecida pelo teste.
    pub fn teacher_forced_layer_batched(
        &mut self,
        layer_index: usize,
        input: &[f32],
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.settle_restore()?;
        let rows = ids.len();
        ensure!(
            (crate::prefill::MIN_BATCH_ROWS..=crate::prefill::PREFILL_CHUNK).contains(&rows)
                && input.len() == rows * DECODER_FLAT_HIDDEN,
            "teacher forced batched: shape inválido"
        );
        self.reset();
        let mut arena = Arena::new(&self.ctx.device);
        let mut scratch_arena = Arena::new(&self.ctx.device);
        let mut workspace = crate::prefill::PrefillWorkspace::new(
            &mut arena,
            crate::prefill::workspace_capacity(rows),
        )?;
        let mut hyper = crate::prefill::slice_f32(&workspace.hyper, 0, rows * DECODER_FLAT_HIDDEN)?;
        hyper.fill_f32(input);
        let block_out = crate::prefill::slice_f32(&workspace.block_out, 0, rows * GDN_HIDDEN)?;
        let has_hc = layer_has_hc(&self.gpu_pack, layer_index);
        let attn_hc_weights = if has_hc {
            Some(crate::prefill::HcWeights::open(
                &self.gpu_pack,
                layer_index,
                true,
            )?)
        } else {
            None
        };
        let mlp_hc_weights = if has_hc {
            Some(crate::prefill::HcWeights::open(
                &self.gpu_pack,
                layer_index,
                false,
            )?)
        } else {
            None
        };
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        let layer = self
            .layers
            .get_mut(layer_index)
            .context("camada V12 inválida")?;
        if layer.ple.is_some() {
            let ple_output = crate::prefill::ple_layer(
                &mut rec,
                &mut scratch_arena,
                &self.cpu_pack,
                &self.gpu_pack,
                layer_index,
                &hyper,
                ids,
                &mut workspace.ple_workspace,
            )?;
            k_elem::add_rp(&mut rec, &hyper, &ple_output, &hyper)?;
        }
        let hc_outputs = HcOutputs {
            mixed: crate::prefill::slice_f32(&workspace.hc_outputs.mixed, 0, rows * GDN_HIDDEN)?,
            inject: crate::prefill::slice_f32(&workspace.hc_outputs.inject, 0, rows * 4)?,
        };
        let attn_in = if let Some(attn_hc_weights) = attn_hc_weights.as_ref() {
            crate::prefill::hc_read(
                &mut rec,
                attn_hc_weights,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        match &mut layer.attention {
            Attention::Gdn { block: _, state } => {
                let weights = crate::prefill::GdnWeights::open(&self.gpu_pack, layer_index)?;
                crate::prefill::gdn_layer(
                    &mut rec,
                    &weights,
                    &attn_in,
                    &block_out,
                    state,
                    &workspace.gdn_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
            Attention::Qsa(block) => {
                let weights = crate::prefill::QsaWeights::open(&self.gpu_pack, layer_index)?;
                crate::prefill::qsa_layer(
                    &mut rec,
                    &weights,
                    block.cache_mut(),
                    &attn_in,
                    &block_out,
                    &workspace.qsa_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
        }
        if let Some(attn_hc) = layer.attn_hc.as_ref() {
            attn_hc.write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                rows,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        let mlp_in = if let Some(mlp_hc_weights) = mlp_hc_weights.as_ref() {
            crate::prefill::hc_read(
                &mut rec,
                mlp_hc_weights,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        let weights = crate::prefill::MoeWeights::open(&self.gpu_pack, layer_index)?;
        crate::prefill::moe_layer(
            &mut rec,
            &weights,
            &mlp_in,
            &block_out,
            &workspace.moe_workspace,
            &workspace.qmm_partials,
            rows,
        )?;
        if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
            mlp_hc.write(
                &mut rec,
                &hyper,
                &block_out,
                &hc_outputs.inject,
                &hyper,
                rows,
            )?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        rec.commit_and_wait()?;
        Ok(hyper.as_f32().to_vec())
    }

    pub(super) fn prefill_batched_chunk(
        &mut self,
        ids: &[u32],
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
    ) -> Result<Vec<f32>> {
        let encoded = self.prefill_batched_chunk_encode(ids, workspace, scratch_arena, None)?;
        let in_flight = encoded.buffer.commit();
        let logits = self.prefill_batched_chunk_finish(
            ids.len(),
            workspace,
            in_flight,
            encoded.stats,
            encoded.started,
            encoded.encode_s,
            true,
        )?;
        scratch_arena.reset();
        Ok(logits)
    }

    /// S10b: chunk em lote com injeção de embeddings de visão. Mesmo fluxo de
    /// [`Self::prefill_batched_chunk`]; os pares `(linha_do_chunk, patch)`
    /// sobrescrevem as linhas correspondentes no buffer de embeddings após
    /// o `embed_rows` de texto materializar (lista vazia = caminho de texto
    /// idêntico, um único command buffer).
    fn prefill_batched_chunk_vision(
        &mut self,
        ids: &[u32],
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
        vision_patches: &[(usize, &[f32])],
    ) -> Result<Vec<f32>> {
        let encoded =
            self.prefill_batched_chunk_encode(ids, workspace, scratch_arena, Some(vision_patches))?;
        let in_flight = encoded.buffer.commit();
        let logits = self.prefill_batched_chunk_finish(
            ids.len(),
            workspace,
            in_flight,
            encoded.stats,
            encoded.started,
            encoded.encode_s,
            true,
        )?;
        scratch_arena.reset();
        Ok(logits)
    }

    /// IDXp: the batched chunk loop with chunk `i + 1` encoded while chunk
    /// `i` runs on the GPU, and committed right behind it unless chunk `i`'s
    /// hidden rows must be read first (MTP seed window; chunk `i + 1` would
    /// overwrite `workspace.hyper`). The host-written inputs (tokens, QSA
    /// RoPE rows, PLE scratch) alternate between two copies. Every kernel
    /// reads the same bytes as in the serial loop. Consumes every full chunk;
    /// returns the last chunk's logits.
    #[allow(clippy::too_many_arguments)]
    fn prefill_batched_pipelined(
        &mut self,
        ids: &[u32],
        hidden_from: usize,
        arena: &mut Arena,
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
        hiddens: &mut Vec<f32>,
        offset: &mut usize,
    ) -> Result<Vec<f32>> {
        let tokens = [
            workspace.tokens.clone(),
            arena.alloc(workspace.tokens.elements(), ElementType::U32)?,
        ];
        let rope = [
            workspace.qsa_workspace.rope_tables.clone(),
            arena.alloc_f32(workspace.qsa_workspace.rope_tables.elements())?,
        ];
        let mut scratch_b = Arena::new(&self.ctx.device);
        struct Running {
            in_flight: InFlightCommandBuffer,
            stats: RecorderStats,
            started: Instant,
            encode_s: f64,
            rows: usize,
            offset: usize,
            parity: usize,
        }
        let mut running: Option<Running> = None;
        let mut logits = Vec::new();
        let mut parity = 0usize;
        let result = (|| -> Result<()> {
            while ids.len() - *offset >= crate::prefill::MIN_BATCH_ROWS {
                let rows = self.next_chunk_rows(ids.len() - *offset, workspace.capacity);
                let chunk = &ids[*offset..*offset + rows];
                workspace.tokens = tokens[parity].clone();
                workspace.qsa_workspace.rope_tables = rope[parity].clone();
                let scratch = if parity == 0 {
                    &mut *scratch_arena
                } else {
                    &mut scratch_b
                };
                let encoded = self.prefill_batched_chunk_encode(chunk, workspace, scratch, None)?;
                let mut pending = Some(encoded.buffer);
                if let Some(prev) = running.take() {
                    let prev_last = false;
                    let needs_rows = prev.offset + prev.rows > hidden_from;
                    if !needs_rows {
                        // Nothing to read from `prev`: queue this chunk behind it.
                        let in_flight = pending.take().expect("pending chunk").commit();
                        self.prefill_batched_chunk_finish(
                            prev.rows,
                            workspace,
                            prev.in_flight,
                            prev.stats,
                            prev.started,
                            prev.encode_s,
                            prev_last,
                        )?;
                        running = Some(Running {
                            in_flight,
                            stats: encoded.stats,
                            started: encoded.started,
                            encode_s: encoded.encode_s,
                            rows,
                            offset: *offset,
                            parity,
                        });
                    } else {
                        self.prefill_batched_chunk_finish(
                            prev.rows,
                            workspace,
                            prev.in_flight,
                            prev.stats,
                            prev.started,
                            prev.encode_s,
                            prev_last,
                        )?;
                        let skip = hidden_from.saturating_sub(prev.offset);
                        hiddens.extend_from_slice(
                            &workspace.hyper.as_f32()
                                [skip * DECODER_FLAT_HIDDEN..prev.rows * DECODER_FLAT_HIDDEN],
                        );
                    }
                    if prev.parity == 0 {
                        scratch_arena.reset();
                    } else {
                        scratch_b.reset();
                    }
                }
                if let Some(buffer) = pending.take() {
                    running = Some(Running {
                        in_flight: buffer.commit(),
                        stats: encoded.stats,
                        started: encoded.started,
                        encode_s: encoded.encode_s,
                        rows,
                        offset: *offset,
                        parity,
                    });
                }
                self.history.extend_from_slice(chunk);
                *offset += rows;
                parity ^= 1;
            }
            if let Some(prev) = running.take() {
                logits = self.prefill_batched_chunk_finish(
                    prev.rows,
                    workspace,
                    prev.in_flight,
                    prev.stats,
                    prev.started,
                    prev.encode_s,
                    true,
                )?;
                if prev.offset + prev.rows > hidden_from {
                    let skip = hidden_from.saturating_sub(prev.offset);
                    hiddens.extend_from_slice(
                        &workspace.hyper.as_f32()
                            [skip * DECODER_FLAT_HIDDEN..prev.rows * DECODER_FLAT_HIDDEN],
                    );
                }
            }
            Ok(())
        })();
        // Never leave a chunk running on error (its buffers are freed below).
        if let Some(prev) = running.take() {
            let _ = prev.in_flight.wait();
        }
        workspace.tokens = tokens[0].clone();
        workspace.qsa_workspace.rope_tables = rope[0].clone();
        scratch_arena.reset();
        result?;
        Ok(logits)
    }

    /// IDXp: encode one batched prefill chunk into a command buffer that is
    /// not committed yet. Host writes go to `workspace.tokens`,
    /// `workspace.qsa_workspace.rope_tables` and `scratch_arena` (PLE): the
    /// pipelined loop double-buffers exactly those.
    fn prefill_batched_chunk_encode(
        &mut self,
        ids: &[u32],
        workspace: &mut crate::prefill::PrefillWorkspace,
        scratch_arena: &mut Arena,
        vision_patches: Option<&[(usize, &[f32])]>,
    ) -> Result<EncodedChunk> {
        self.settle_restore()?;
        let rows = ids.len();
        ensure!(
            rows >= crate::prefill::MIN_BATCH_ROWS && rows <= workspace.capacity,
            "prefill batched: chunk inválido ({rows})"
        );

        let mut tokens = crate::prefill::slice_f32(&workspace.tokens, 0, rows)?;
        crate::prefill::fill_u32(&mut tokens, ids)?;
        let mut embedded = crate::prefill::slice_f32(&workspace.embedded, 0, rows * GDN_HIDDEN)?;
        let hyper = crate::prefill::slice_f32(&workspace.hyper, 0, rows * DECODER_FLAT_HIDDEN)?;
        let block_out = crate::prefill::slice_f32(&workspace.block_out, 0, rows * GDN_HIDDEN)?;

        let chunk_started = std::time::Instant::now();
        crate::prefill::idxn::refresh_flags();
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        k_elem::embed_rows(
            &mut rec,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            &tokens,
            &embedded,
            GDN_HIDDEN,
        )?;
        // S10b: injeção de visão — materializa o embedding de texto num
        // commit curto (buffer `StorageModeShared`), sobrescreve as linhas de
        // imagem no host e continua as 40 camadas num recorder novo. Sem
        // patches, o fluxo é idêntico ao atual (um único command buffer).
        if let Some(patches) = vision_patches.filter(|patches| !patches.is_empty()) {
            rec.commit_and_wait()?;
            for &(row, patch) in patches {
                let start = row * GDN_HIDDEN;
                ensure!(
                    patch.len() == GDN_HIDDEN && start + GDN_HIDDEN <= embedded.elements(),
                    "vision patch inválido no chunk (row {row}, patch {} floats)",
                    patch.len()
                );
                embedded.as_f32_mut()[start..start + GDN_HIDDEN].copy_from_slice(patch);
            }
            rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
        }
        k_elem::tile_embed(&mut rec, &embedded, &hyper, GDN_HIDDEN, 4)?;

        let debug_layers = crate::config::v12_debug_layers()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(self.layers.len());
        let profile_layers = crate::config::v12_profile_layers();
        let legacy_indexer_prefill = self.legacy_indexer_prefill;
        if self.prefill_layer_weights.is_none() {
            self.prefill_layer_weights =
                Some(PrefillLayerWeights::open(&self.gpu_pack, &self.layers)?);
        }
        let prefill_weights = self
            .prefill_layer_weights
            .as_ref()
            .expect("prefill layer weights just initialized");
        for (layer_index, layer) in self.layers.iter_mut().enumerate().take(debug_layers) {
            let stage_started = std::time::Instant::now();
            if layer.ple.is_some() {
                let ple_output = crate::prefill::ple_layer(
                    &mut rec,
                    scratch_arena,
                    &self.cpu_pack,
                    &self.gpu_pack,
                    layer_index,
                    &hyper,
                    ids,
                    &mut workspace.ple_workspace,
                )?;
                k_elem::add_rp(&mut rec, &hyper, &ple_output, &hyper)?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "ple")?;
            }

            let hc_outputs = HcOutputs {
                mixed: crate::prefill::slice_f32(
                    &workspace.hc_outputs.mixed,
                    0,
                    rows * GDN_HIDDEN,
                )?,
                inject: crate::prefill::slice_f32(&workspace.hc_outputs.inject, 0, rows * 4)?,
            };
            let attn_in = if let Some(hc) = prefill_weights.hc[layer_index].as_ref() {
                crate::prefill::hc_read(
                    &mut rec,
                    &hc.0,
                    &hyper,
                    &workspace.hc_workspace,
                    &hc_outputs,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_read")?;
                hc_outputs.mixed.clone()
            } else {
                hyper.clone()
            };
            match &mut layer.attention {
                Attention::Gdn { block: _, state } => {
                    let weights = prefill_weights.gdn[layer_index]
                        .as_ref()
                        .expect("prefill: gdn weights ausente");
                    crate::prefill::gdn_layer(
                        &mut rec,
                        weights,
                        &attn_in,
                        &block_out,
                        state,
                        &workspace.gdn_workspace,
                        &workspace.qmm_partials,
                        rows,
                    )?;
                }
                Attention::Qsa(block) => {
                    if block.indexer_enabled() && !legacy_indexer_prefill {
                        // IDXm: projeções `qmm` da V12 + indexer + atenção
                        // esparsa (blocos escolhidos e cauda incompleta).
                        let weights = prefill_weights.qsa[layer_index]
                            .as_ref()
                            .expect("prefill: qsa weights ausente");
                        let indexer_ws = workspace
                            .indexer
                            .as_ref()
                            .context("prefill em lote: workspace sem scratch do indexer")?;
                        crate::prefill::qsa_layer_sparse(
                            &mut rec,
                            weights,
                            block,
                            &attn_in,
                            &block_out,
                            &workspace.qsa_workspace,
                            indexer_ws,
                            &workspace.qmm_partials,
                            rows,
                        )?;
                    } else if block.indexer_enabled() {
                        // Caminho pré-IDXm (A/B: `LLMH_IDXM_LEGACY_QSA=1`):
                        // `BlkQsa::forward_rows` com as projeções do MLX.
                        block.forward_rows(
                            &mut rec,
                            &attn_in,
                            &block_out,
                            &workspace.qsa_workspace,
                            rows,
                            crate::blk_qsa::AttnMode::Unfused,
                        )?;
                    } else {
                        let weights = prefill_weights.qsa[layer_index]
                            .as_ref()
                            .expect("prefill: qsa weights ausente");
                        crate::prefill::qsa_layer(
                            &mut rec,
                            weights,
                            block.cache_mut(),
                            &attn_in,
                            &block_out,
                            &workspace.qsa_workspace,
                            &workspace.qmm_partials,
                            rows,
                        )?;
                    }
                }
            }
            if let Some(attn_hc) = layer.attn_hc.as_ref() {
                attn_hc.write(
                    &mut rec,
                    &hyper,
                    &block_out,
                    &hc_outputs.inject,
                    &hyper,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_write")?;
            } else {
                k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
            }
            if profile_layers {
                rec.commit_and_wait()?;
                eprintln!(
                    "V12 layer {layer_index} attn: {:.3}s",
                    stage_started.elapsed().as_secs_f64()
                );
                rec = Recorder::new(&self.ctx, &self.pipelines);
                rec.begin_step()?;
            }

            let mlp_in = if let Some(hc) = prefill_weights.hc[layer_index].as_ref() {
                crate::prefill::hc_read(
                    &mut rec,
                    &hc.1,
                    &hyper,
                    &workspace.hc_workspace,
                    &hc_outputs,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_read")?;
                hc_outputs.mixed.clone()
            } else {
                hyper.clone()
            };
            let weights = &prefill_weights.moe[layer_index];
            crate::prefill::moe_layer(
                &mut rec,
                weights,
                &mlp_in,
                &block_out,
                &workspace.moe_workspace,
                &workspace.qmm_partials,
                rows,
            )?;
            if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
                mlp_hc.write(
                    &mut rec,
                    &hyper,
                    &block_out,
                    &hc_outputs.inject,
                    &hyper,
                    rows,
                )?;
                crate::blk_qsa::idxm_stage(&mut rec, layer_index, rows, "hc_write")?;
            } else {
                k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
            }
            if profile_layers {
                rec.commit_and_wait()?;
                eprintln!(
                    "V12 layer {layer_index} moe: {:.3}s",
                    stage_started.elapsed().as_secs_f64()
                );
                rec = Recorder::new(&self.ctx, &self.pipelines);
                rec.begin_step()?;
            }
        }

        // O lm_head é avaliado só na última linha do chunk: é o único ponto
        // observável do prefill e evita materializar T x vocab logits.
        let last = crate::prefill::slice_f32(
            &workspace.hyper,
            (rows - 1) * DECODER_FLAT_HIDDEN,
            DECODER_FLAT_HIDDEN,
        )?;
        self.top.step(
            &mut rec,
            &last,
            &self.hc_workspace,
            &self.top_outputs,
            &self.argmax,
            1,
        )?;
        let encode_s = chunk_started.elapsed().as_secs_f64();
        let buffer = rec.take_uncommitted()?;
        Ok(EncodedChunk {
            buffer,
            stats: rec.stats(),
            started: chunk_started,
            encode_s,
        })
    }

    /// IDXp: wait for a committed prefill chunk and record its stats. With
    /// `read_outputs`, copy its last hidden row and return its logits (only
    /// valid while no later chunk is running on the GPU).
    #[allow(clippy::too_many_arguments)]
    fn prefill_batched_chunk_finish(
        &mut self,
        rows: usize,
        workspace: &crate::prefill::PrefillWorkspace,
        in_flight: InFlightCommandBuffer,
        stats: RecorderStats,
        chunk_started: Instant,
        encode_s: f64,
        read_outputs: bool,
    ) -> Result<Vec<f32>> {
        let trace = crate::config::v17_trace();
        let (gpu_s, wait_ns) = in_flight.wait()?;
        let mut stats = stats;
        stats.commit_wait_ns += wait_ns;
        if trace {
            // IDXr: pico de memória por chunk (diagnóstico do chunk 1024 em 32K).
            let (fp, fp_peak) = crate::prefill::idxr::phys_footprint().unwrap_or((0, 0));
            eprintln!(
                "V17 chunk rows={rows} encode={:.1}ms wall={:.1}ms gpu={:.1}ms footprint={:.3}GiB peak={:.3}GiB",
                encode_s * 1e3,
                chunk_started.elapsed().as_secs_f64() * 1e3,
                gpu_s.unwrap_or(0.0) * 1e3,
                fp as f64 / (1u64 << 30) as f64,
                fp_peak as f64 / (1u64 << 30) as f64
            );
        }
        self.last_stats = stats;
        self.last_gpu_seconds = gpu_s;
        crate::prefill::idxn::record_chunk_gpu(gpu_s.unwrap_or(0.0));
        self.last_host_prep_ns = 0;
        ensure!(
            self.last_stats.command_buffers == 1 || crate::blk_qsa::idxm_profile_enabled(),
            "prefill batched usou {} command buffers",
            self.last_stats.command_buffers
        );
        if !read_outputs {
            return Ok(Vec::new());
        }
        let last_hidden = crate::prefill::slice_f32(
            &workspace.hyper,
            (rows - 1) * DECODER_FLAT_HIDDEN,
            DECODER_FLAT_HIDDEN,
        )?;
        self.hyper
            .as_f32_mut()
            .copy_from_slice(last_hidden.as_f32());
        Ok(self.top_outputs.logits.as_f32().to_vec())
    }

    /// Run one layer with fresh state and teacher-forced input rows. This is a
    /// parity/diagnostic entry point; normal generation uses `prefill/decode`.
    pub fn teacher_forced_layer(
        &mut self,
        layer_index: usize,
        input: &[f32],
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        validate_prefill_ids_with_cap(ids, self.vocab_size, self.qsa_cap)?;
        self.reset();
        self.teacher_forced_layer_impl(layer_index, input, ids)
    }

    /// Continue the state left by `teacher_forced_layer` with one decode row.
    /// Used to compare against the P2+decode MLX dumps in the native M=1 mode.
    pub fn teacher_forced_layer_continue(
        &mut self,
        layer_index: usize,
        input: &[f32],
        id: u32,
    ) -> Result<Vec<f32>> {
        validate_decode_id_with_cap(id, self.history.len(), self.vocab_size, self.qsa_cap)?;
        self.teacher_forced_layer_impl(layer_index, input, &[id])
    }

    fn teacher_forced_layer_impl(
        &mut self,
        layer_index: usize,
        input: &[f32],
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.settle_restore()?;
        ensure!(
            layer_index < self.layers.len(),
            "layer index {layer_index} is out of range"
        );
        ensure!(
            input.len() == ids.len() * DECODER_FLAT_HIDDEN,
            "teacher-forced input has {} values, expected [{}, {DECODER_FLAT_HIDDEN}]",
            input.len(),
            ids.len()
        );
        let mut output = Vec::with_capacity(input.len());
        for (row, &id) in ids.iter().enumerate() {
            let source = &input[row * DECODER_FLAT_HIDDEN..(row + 1) * DECODER_FLAT_HIDDEN];
            self.hyper.as_f32_mut().copy_from_slice(source);
            self.scratch_arena.reset();
            let mut rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
            encode_layer(
                &mut self.layers[layer_index],
                &mut rec,
                &mut self.scratch_arena,
                &self.hyper,
                &self.block_out,
                &self.hc_workspace,
                &self.hc_outputs,
                &self.gdn_workspace,
                &self.qsa_workspace,
                &mut self.moe_workspace,
                id,
            )?;
            rec.commit_and_wait()?;
            self.last_stats = rec.stats();
            self.last_gpu_seconds = rec.gpu_seconds();
            ensure!(
                self.last_stats.command_buffers == 1,
                "layer used more than one command buffer"
            );
            output.extend_from_slice(self.hyper.as_f32());
            self.history.push(id);
        }
        Ok(output)
    }

    pub(super) fn prefill_impl(&mut self, ids: &[u32], all_logits: bool) -> Result<Vec<f32>> {
        self.settle_restore()?;
        validate_prefill_ids_with_cap(ids, self.vocab_size, self.qsa_cap)?;
        self.reset();
        // A/B: batched prefill (V12) por config/env; default conserva token-a-token.
        if !all_logits
            && ids.len() >= crate::prefill::MIN_BATCH_ROWS
            && self.prefill_cfg.path == crate::prefill::PrefillPathStrategy::Batched
        {
            let (logits, _hiddens) = self.prefill_batched_with_hidden_from(ids, usize::MAX)?;
            return Ok(logits);
        }
        if !all_logits && ids.len() > 1 && self.encode_mode == EncodeMode::PlanConcurrent {
            return self.prefill_double_buffered(ids);
        }
        let mut result = Vec::with_capacity(if all_logits {
            ids.len() * self.vocab_size
        } else {
            self.vocab_size
        });
        for &id in ids {
            let logits = self.forward_token(id)?;
            if all_logits {
                result.extend_from_slice(&logits);
            } else {
                result = logits;
            }
            self.history.push(id);
        }
        Ok(result)
    }

    /// Double-buffered prefill: while the GPU executes token `n`, the CPU
    /// prepares host inputs (`token`, RoPE, PLE sidecar gather) and encodes
    /// token `n + 1` into the opposite buffer slot, eliminating the host-encode
    /// bubble between consecutive tokens.
    fn prefill_double_buffered(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.settle_restore()?;
        let mut in_flight: [Option<(InFlightCommandBuffer, RecorderStats, u128)>; 2] = [None, None];
        let mut last_slot = 0usize;

        for (pos0, &id) in ids.iter().enumerate() {
            let slot = pos0 & 1;
            if let Some((cb, _stats, _prep)) = in_flight[slot].take() {
                let _ = cb.wait()?;
            }
            let (cb, stats, prep_ns) = autoreleasepool(|_| -> Result<_> {
                let prep_started = Instant::now();
                let plan = self.plan.as_mut().context("decode plan missing")?;
                plan.prepare_inputs(id, pos0, slot)?;
                let prep_ns = prep_started.elapsed().as_nanos();

                let mut rec = Recorder::new_concurrent(&self.ctx, &self.pipelines);
                rec.set_unretained_references(true);
                rec.begin_step()?;
                plan.encode_step(&mut rec, pos0, slot)?;
                let cb = rec.commit_in_flight()?;
                let stats = rec.stats();
                ensure!(
                    stats.command_buffers == 1,
                    "token used {} command buffers instead of one",
                    stats.command_buffers
                );
                Ok((cb, stats, prep_ns))
            })?;
            in_flight[slot] = Some((cb, stats, prep_ns));
            last_slot = slot;
            self.history.push(id);
        }

        // Wait for the older in-flight token first, then the final token whose
        // logits and stats are returned.
        let prev_slot = 1 - last_slot;
        if let Some((cb, _, _)) = in_flight[prev_slot].take() {
            let _ = cb.wait()?;
        }
        if let Some((cb, mut stats, prep_ns)) = in_flight[last_slot].take() {
            let (gpu_s, wait_ns) = cb.wait()?;
            stats.commit_wait_ns += wait_ns;
            self.last_stats = stats;
            self.last_gpu_seconds = gpu_s;
            self.last_host_prep_ns = prep_ns;
        }
        Ok(self.top_outputs.logits.as_f32().to_vec())
    }
}
