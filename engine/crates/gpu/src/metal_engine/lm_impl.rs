//! [`LmEngine`] trait implementation and batch-engine wiring for
//! [`MetalEngine`].

use super::*;

use model::engine_api::LmEngine;

impl MetalEngine {
    /// Open a zero-copy 40-layer row-batched continuous batching engine and slot pool
    /// sharing this engine's `GpuPack` weights (zero extra weight memory).
    pub fn open_batch_engine(
        &self,
        num_slots: usize,
        cap_tokens: usize,
    ) -> Result<(
        crate::batch_engine::BatchEngine,
        crate::batch_engine::BatchSlotPool,
    )> {
        let ple_layer_id = self.layers.iter().position(|l| l.ple.is_some());
        let engine = crate::batch_engine::BatchEngine::open(
            MetalContext::new()?,
            &self.gpu_pack,
            self.layers.len(),
            ple_layer_id,
            self.vocab(),
        )?;
        let pool = crate::batch_engine::BatchSlotPool::new(
            &self.ctx,
            &self.gpu_pack,
            self.layers.len(),
            ple_layer_id,
            num_slots,
            cap_tokens,
        )?;
        Ok((engine, pool))
    }

    /// `LLMH_BATCH_PLE_PARALLEL`: upfront all-slot `MADV_WILLNEED` + parallel
    /// `std::thread::scope` gather over the mmap'd PLE sidecar. Default ON;
    /// `0`/`false`/`off` falls back to serial slot-by-slot gather.
    fn batch_ple_parallel_enabled() -> bool {
        match std::env::var("LLMH_BATCH_PLE_PARALLEL")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "false" | "off" | "no") => false,
            _ => true,
        }
    }

    fn gather_ple_packed_impl(
        ple_blk: &crate::blk_ple::PleBlock<'_>,
        row_lens: &[u32],
        packed_tokens: &[u32],
        slot_histories: &[[i64; model::ple::PLE_CONTEXT_LEN]],
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            row_lens.len() == slot_histories.len(),
            "gather_ple_for_packed: row_lens {} vs slot_histories {} must match",
            row_lens.len(),
            slot_histories.len()
        );
        let mut ranges: Vec<(usize, usize, [i64; model::ple::PLE_CONTEXT_LEN])> =
            Vec::with_capacity(row_lens.len());
        let mut offset = 0usize;
        for (&len, &hist) in row_lens.iter().zip(slot_histories.iter()) {
            let end = offset + len as usize;
            anyhow::ensure!(
                end <= packed_tokens.len(),
                "gather_ple_for_packed: slice {offset}..{end} out of bounds for {}",
                packed_tokens.len()
            );
            ranges.push((offset, end, hist));
            offset = end;
        }
        anyhow::ensure!(
            offset == packed_tokens.len(),
            "gather_ple_for_packed: offset {offset} != packed_tokens len {}",
            packed_tokens.len()
        );

        let dim = model::ple::PLE_EMBED_DIM;
        if !Self::batch_ple_parallel_enabled() || ranges.len() < 2 {
            if Self::batch_ple_parallel_enabled() {
                for &(start, end, hist) in &ranges {
                    ple_blk.prefetch_with_history(&packed_tokens[start..end], hist);
                }
            }
            let mut out = Vec::with_capacity(packed_tokens.len() * dim);
            for &(start, end, hist) in &ranges {
                let emb = ple_blk.embedding_with_history(&packed_tokens[start..end], hist)?;
                out.extend_from_slice(&emb.values);
            }
            return Ok(out);
        }

        // Pass 1: queue advisory SSD reads across ALL slots before faulting.
        let cpu = ple_blk.cpu_weights();
        for &(start, end, hist) in &ranges {
            cpu.prefetch(&packed_tokens[start..end], hist);
        }

        // Pass 2: fault & dequantize each slot concurrently into disjoint slices.
        let mut out = vec![0.0f32; packed_tokens.len() * dim];
        let mut rem = out.as_mut_slice();
        let mut slot_slices: Vec<&mut [f32]> = Vec::with_capacity(ranges.len());
        for &(start, end, _) in &ranges {
            let (head, tail) = rem.split_at_mut((end - start) * dim);
            slot_slices.push(head);
            rem = tail;
        }
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let handles: Vec<_> = ranges
                .iter()
                .zip(slot_slices.into_iter())
                .map(|(&(start, end, hist), dst)| {
                    s.spawn(move || {
                        let emb = cpu.embedding(&packed_tokens[start..end], hist)?;
                        dst.copy_from_slice(&emb.values);
                        Ok(())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("PLE gather thread panicked")))
                })
                .collect()
        });
        for r in results {
            r?;
        }
        Ok(out)
    }

    /// Advisory PLE sidecar prefetch for one batch slot using its current history.
    pub fn prefetch_ple_for_batch_slot(&self, slot: usize, tokens: &[u32]) {
        if !Self::batch_ple_parallel_enabled() || tokens.is_empty() {
            return;
        }
        let Some((_, pool)) = self.batch_rt.as_ref() else {
            return;
        };
        if slot >= pool.ple_histories.len() {
            return;
        }
        if let Some(ple_blk) = self.layers.iter().find_map(|l| l.ple.as_ref()) {
            ple_blk.prefetch_with_history(tokens, pool.ple_histories[slot]);
        }
    }

    /// Gather per-slot PLE n-gram embeddings for a row-batched decode step.
    pub fn gather_ple_for_batch(
        &self,
        token_ids: &[u32],
        histories: &[[i64; model::ple::PLE_CONTEXT_LEN]],
    ) -> Result<Option<Vec<f32>>> {
        let Some(ple_blk) = self.layers.iter().find_map(|l| l.ple.as_ref()) else {
            return Ok(None);
        };
        let one_lens = vec![1u32; token_ids.len()];
        Self::gather_ple_packed_impl(ple_blk, &one_lens, token_ids, histories).map(Some)
    }

    /// Gather per-token PLE n-gram embeddings for a packed multi-token step
    /// (`row_lens[s]` consecutive tokens belonging to slot `s`).
    pub fn gather_ple_for_packed(
        &self,
        row_lens: &[u32],
        packed_tokens: &[u32],
        slot_histories: &[[i64; model::ple::PLE_CONTEXT_LEN]],
    ) -> Result<Option<Vec<f32>>> {
        let Some(ple_blk) = self.layers.iter().find_map(|l| l.ple.as_ref()) else {
            return Ok(None);
        };
        Self::gather_ple_packed_impl(ple_blk, row_lens, packed_tokens, slot_histories).map(Some)
    }

    /// Verify caller-supplied drafts (e.g. neural `FastMtp` per slot) through
    /// the zero-replay packed checkpoint tape with real PLE embeddings.
    /// Returns `(outcomes, committed_pre_mixer_hiddens)`.
    pub fn batch_step_packed_verify_custom_drafts(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        drafts: Vec<Vec<u32>>,
    ) -> Result<(Vec<crate::batch_spec::BatchSpecOutcome>, Vec<Vec<f32>>)> {
        let Some((mut be, mut pool)) = self.batch_rt.take() else {
            anyhow::bail!("batch_step_packed_verify_custom_drafts: batch pool not initialized");
        };
        if self.batch_spec_state.is_none() {
            self.batch_spec_state = Some(crate::batch_spec::BatchSpecState::new(pool.num_slots));
        }
        let result = (|| {
            let ple_blk = self.layers.iter().find_map(|l| l.ple.as_ref());
            let gather_ple = |row_lens: &[u32],
                              packed_tokens: &[u32],
                              slot_histories: &[[i64; model::ple::PLE_CONTEXT_LEN]]|
             -> Result<Option<Vec<f32>>> {
                let Some(ple_blk) = ple_blk else {
                    return Ok(None);
                };
                Self::gather_ple_packed_impl(ple_blk, row_lens, packed_tokens, slot_histories)
                    .map(Some)
            };
            let (outcomes, hiddens) = be.step_spec_verify_packed_custom_drafts_with_ple(
                &mut pool,
                slot_ids,
                last_tokens,
                drafts,
                gather_ple,
            )?;
            if let Some(spec_state) = self.batch_spec_state.as_mut() {
                spec_state.commit_outcomes_with_last(&outcomes, last_tokens);
            }
            Ok((outcomes, hiddens))
        })();
        self.batch_rt = Some((be, pool));
        result
    }
}

impl LmEngine for MetalEngine {
    fn reset(&mut self) {
        MetalEngine::reset(self);
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let logits = self.prefill_impl(ids, false)?;
        self.sync_qsa_cache_lengths();
        Ok(logits)
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        validate_decode_id_with_cap(id, self.history.len(), self.vocab_size, self.qsa_cap)?;
        let logits = self.forward_token(id)?;
        self.history.push(id);
        if self.plan.is_some() {
            self.sync_qsa_cache_lengths_after_decode();
        } else {
            self.sync_qsa_cache_lengths();
        }
        Ok(logits)
    }

    fn vocab(&self) -> usize {
        self.vocab()
    }

    fn max_context(&self) -> usize {
        self.max_context()
    }

    fn take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        Some(Box::new(self.prefix_snapshot()))
    }

    fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        Some(Box::new(self.prefix_snapshot_full()))
    }

    fn prefix_snapshot_bytes(&self, snap: &dyn std::any::Any) -> usize {
        snap.downcast_ref::<PrefixSnapshot>()
            .map(PrefixSnapshot::byte_size)
            .unwrap_or(0)
    }

    fn prefix_snapshot_has_kv(&self, snap: &dyn std::any::Any) -> bool {
        snap.downcast_ref::<PrefixSnapshot>()
            .map(PrefixSnapshot::has_full_kv)
            .unwrap_or(false)
    }

    fn ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        if self.batch_rt.is_some() {
            return Ok(true);
        }
        let ple_layer_id = self.layers.iter().position(|l| l.ple.is_some());
        let num_layers = self.layers.len();
        let mut num_gdn_layers = 0usize;
        let mut num_qsa_layers = 0usize;
        for layer in 0..num_layers {
            let is_gdn = self
                .gpu_pack
                .tensor(&format!(
                    "language_model.model.layers.{layer}.linear_attn.in_proj_qkv.weight"
                ))
                .is_some();
            if is_gdn {
                num_gdn_layers += 1;
            } else {
                num_qsa_layers += 1;
            }
        }
        let paged_kv_enabled = crate::paged_kv::paged_kv_enabled();
        let kv_dtype_int8 = crate::config::kv_dtype() == crate::config::KvDtype::Int8;
        let budget = crate::batch_engine::BatchSlotPool::budget_bytes_from_env();
        let supported = crate::batch_engine::BatchSlotPool::supported_caps();
        // Spec: keep cap if it fits; else reduce slots (min 1) keeping cap; else clamp cap down (slots min 1).
        let mut chosen: Option<(usize, usize)> = None; // (cap, slots)
        let mut caps_desc: Vec<usize> = supported.to_vec();
        caps_desc.sort_unstable_by(|a, b| b.cmp(a));
        // First try requested cap (or largest <= requested) with decreasing slots.
        for &cap in &caps_desc {
            if cap > cap_tokens {
                continue;
            }
            let mut s = num_slots;
            loop {
                let est = if crate::paged_kv::kv_ondemand_enabled() {
                    crate::batch_engine::BatchSlotPool::estimate_ondemand_memory_bytes(
                        s,
                        cap,
                        num_gdn_layers,
                        num_qsa_layers,
                        ple_layer_id.is_some(),
                        budget,
                    )?
                } else {
                    crate::batch_engine::BatchSlotPool::estimate_memory_bytes(
                        s,
                        cap,
                        num_gdn_layers,
                        num_qsa_layers,
                        ple_layer_id.is_some(),
                        paged_kv_enabled,
                        kv_dtype_int8,
                    )?
                };
                if est <= budget {
                    chosen = Some((cap, s));
                    break;
                }
                eprintln!(
                    "batch_rt: cap_budget_reject cap={} est_mb={:.1} budget_mb={:.1} slots={} gdn={} qsa={} paged={} int8={}",
                    cap,
                    est as f64 / (1024.0 * 1024.0),
                    budget as f64 / (1024.0 * 1024.0),
                    s,
                    num_gdn_layers,
                    num_qsa_layers,
                    paged_kv_enabled,
                    kv_dtype_int8
                );
                if s <= 1 {
                    break;
                }
                s -= 1;
            }
            if chosen.is_some() {
                break;
            }
        }
        let (cap, slots_eff) = chosen.ok_or_else(|| anyhow::anyhow!(
            "no supported batch cap fits budget (requested_cap={cap_tokens} budget_mb={:.1} supported_caps={:?})",
            budget as f64/(1024.0*1024.0), supported
        ))?;
        if cap != cap_tokens || slots_eff != num_slots {
            eprintln!(
                "batch_rt: cap_clamped_by_budget requested_cap={} effective_cap={} requested_slots={} effective_slots={} budget_mb={:.1}",
                cap_tokens,
                cap,
                num_slots,
                slots_eff,
                budget as f64 / (1024.0 * 1024.0)
            );
        }
        let (be, pool) = self.open_batch_engine(slots_eff, cap)?;
        let kernel_variant = match (
            crate::batch_slots::splitk_used_for_cap(cap),
            crate::batch_slots::splitk_gqa_enabled(),
        ) {
            (false, _) => "sdpa_vector",
            (true, true) => "sdpa_split_k_gqa",
            (true, false) => "sdpa_split_k",
        };
        eprintln!(
            "batch_rt: initialized BatchSlotPool slots={} cap={} kernel_variant={} mem={:.1}MB budget_mb={:.1}",
            pool.num_slots,
            cap,
            kernel_variant,
            pool.memory_bytes() as f64 / (1024.0 * 1024.0),
            budget as f64 / (1024.0 * 1024.0)
        );
        self.batch_rt = Some((be, pool));
        Ok(true)
    }

    fn batch_import_snapshot(&mut self, slot: usize, snap: &dyn std::any::Any) -> Result<()> {
        let snap = snap
            .downcast_ref::<PrefixSnapshot>()
            .context("batch_import_snapshot: invalid snapshot type")?;
        let (_, pool) = self
            .batch_rt
            .as_mut()
            .context("batch_import_snapshot: batch pool not initialized")?;
        pool.import_snapshot(slot, snap)
    }

    fn batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        // Audit #2: re-seed the slot's suffix-automaton drafter from the new
        // request's prompt so stale lookup histories never carry over across
        // reused slots. Guarded by the packed/MTP flags so disabled features
        // add no per-admission CPU work.
        if !crate::batch_spec::batch_spec_packed_enabled()
            && !crate::batch_spec::batch_mtp_enabled()
        {
            return;
        }
        let Some((_, pool)) = self.batch_rt.as_ref() else {
            return;
        };
        if slot >= pool.num_slots {
            return;
        }
        let spec_state = self
            .batch_spec_state
            .get_or_insert_with(|| crate::batch_spec::BatchSpecState::new(pool.num_slots));
        spec_state.reset_slot(slot, prompt_tokens);
    }

    fn batch_pool_cap_tokens(&self) -> Option<usize> {
        self.batch_rt.as_ref().map(|(_, pool)| pool.cap_tokens)
    }

    fn batch_release_slot(&mut self, slot: usize) {
        if let Some((_, pool)) = self.batch_rt.as_mut() {
            pool.paged_release_slot(slot);
        }
    }

    fn batch_pool_num_slots(&self) -> Option<usize> {
        self.batch_rt.as_ref().map(|(_, pool)| pool.num_slots)
    }

    fn batch_export_snapshot(&self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        let (_, pool) = self.batch_rt.as_ref()?;
        pool.export_snapshot(slot)
            .ok()
            .map(|s| Box::new(s) as Box<dyn std::any::Any + Send>)
    }

    fn batch_step_logits(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let Some((mut be, mut pool)) = self.batch_rt.take() else {
            anyhow::bail!("batch_step_logits: batch pool not initialized");
        };
        let hists: Vec<_> = slot_ids
            .iter()
            .map(|&s| pool.ple_histories[s as usize])
            .collect();
        let ple = self.gather_ple_for_batch(token_ids, &hists);
        let res = ple.and_then(|p| be.step(&mut pool, slot_ids, token_ids, p.as_deref()));
        self.batch_rt = Some((be, pool));
        res
    }

    fn batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        let Some((mut be, mut pool)) = self.batch_rt.take() else {
            anyhow::bail!("batch_step_argmax: batch pool not initialized");
        };
        let hists: Vec<_> = slot_ids
            .iter()
            .map(|&s| pool.ple_histories[s as usize])
            .collect();
        let ple = self.gather_ple_for_batch(token_ids, &hists);
        let res = ple.and_then(|p| be.step_argmax(&mut pool, slot_ids, token_ids, p.as_deref()));
        self.batch_rt = Some((be, pool));
        res
    }

    fn batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let Some((mut be, mut pool)) = self.batch_rt.take() else {
            anyhow::bail!("batch_step_spec_verify: batch pool not initialized");
        };

        // Lazily create the per-pool speculative state (audit #2): per-slot
        // draft histories, suffix automata and stats. `BatchSpecState` is
        // structurally slot-isolated; a fresh prompt on a reused slot simply
        // stops drafting until the slot's own generated tokens repeat a
        // >= `BATCH_SPEC_MIN_MATCH` suffix (`reset_slot` is a clean follow-up).
        if self.batch_spec_state.is_none() {
            self.batch_spec_state = Some(crate::batch_spec::BatchSpecState::new(pool.num_slots));
        }
        let pre_pos: Vec<u32> = slot_ids
            .iter()
            .map(|&s| pool.position(s as usize))
            .collect();

        let result: Result<Vec<Vec<u32>>> = (|| {
            let ple_blk = self.layers.iter().find_map(|l| l.ple.as_ref());
            let gather_ple = |row_lens: &[u32],
                              packed_tokens: &[u32],
                              slot_histories: &[[i64; model::ple::PLE_CONTEXT_LEN]]|
             -> Result<Option<Vec<f32>>> {
                let Some(ple_blk) = ple_blk else {
                    return Ok(None);
                };
                Self::gather_ple_packed_impl(ple_blk, row_lens, packed_tokens, slot_histories)
                    .map(Some)
            };

            let spec_state = self
                .batch_spec_state
                .as_mut()
                .expect("batch_spec_state initialized above");
            let outcomes = be.step_spec_verify_with_ple(
                &mut pool,
                spec_state,
                slot_ids,
                last_tokens,
                max_depth,
                gather_ple,
            )?;

            // Replay only rolled-back slots using packed multi-token replay
            // (zero dummy tokens / snapshots when >= 2 replay rows, GPU-blit
            // backup/restore of 1 peer when exactly 1 replay row) with real
            // PLE embeddings.
            let _ = be.replay_spec_slots_with_ple(
                &mut pool,
                slot_ids,
                &pre_pos,
                last_tokens,
                &outcomes,
                gather_ple,
            )?;

            Ok(outcomes.into_iter().map(|o| o.emitted).collect())
        })();

        self.batch_rt = Some((be, pool));
        result
    }

    fn batch_spec_stats_summary(&mut self) -> Option<String> {
        let spec_state = self.batch_spec_state.as_mut()?;
        let st = spec_state.stats().clone();
        if st.steps == 0 {
            return None;
        }
        let tok_per_step = st.emitted as f64 / st.steps as f64;
        let mut summary = format!(
            "steps={} emitted={} drafted={} accepted={} accept_rate={:.3} tok_per_step={:.3} rollbacks={}",
            st.steps,
            st.emitted,
            st.drafted,
            st.accepted,
            st.accept_rate(),
            tok_per_step,
            st.rollbacks,
        );
        if let Some((be, _)) = self.batch_rt.as_mut() {
            let vt = be.take_verify_timing();
            if vt.waves > 0 {
                summary.push_str(&format!(
                    " waves={} ple_ms={:.1} gpu_ms={:.1} blit_ms={:.1} host_ms={:.1}",
                    vt.waves,
                    vt.ple_s * 1e3,
                    vt.gpu_step_s * 1e3,
                    vt.blit_s * 1e3,
                    vt.host_s * 1e3,
                ));
            }
        }
        spec_state.reset_stats();
        Some(summary)
    }

    fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        let snap = snap
            .downcast_ref::<PrefixSnapshot>()
            .context("prefix snapshot type mismatch")?;
        self.restore_prefix_snapshot(snap)
    }

    fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.settle_restore()?;
        validate_prefill_ids_with_cap(ids, self.vocab_size, self.qsa_cap)?;
        if ids.is_empty() {
            return Err(EngineError::EmptyPrefill.into());
        }
        if self.prefill_cfg.path == crate::prefill::PrefillPathStrategy::Batched
            && ids.len() >= crate::prefill::MIN_BATCH_ROWS
        {
            let mut arena = Arena::new(&self.ctx.device);
            let mut scratch_arena = Arena::new(&self.ctx.device);
            let mut workspace = self.new_prefill_workspace(&mut arena, ids.len())?;
            // Seed workspace PLE state from live engine state so the continuation matches fresh prefill.
            let ple_hist = self.current_ple_history();
            workspace.ple_workspace.history = ple_hist;
            if let Some(ple) = self.layers.iter().find_map(|l| l.ple.as_ref()) {
                workspace
                    .ple_workspace
                    .conv_state
                    .as_f32_mut()
                    .copy_from_slice(ple.conv_state().as_f32());
            }
            let mut offset = 0usize;
            let mut result = Vec::new();
            while ids.len() - offset >= crate::prefill::MIN_BATCH_ROWS {
                let rows = self.next_chunk_rows(ids.len() - offset, workspace.capacity);
                let chunk = &ids[offset..offset + rows];
                result = self.prefill_batched_chunk(chunk, &mut workspace, &mut scratch_arena)?;
                let last_start = (rows - 1) * DECODER_FLAT_HIDDEN;
                let last_end = rows * DECODER_FLAT_HIDDEN;
                self.hyper
                    .as_f32_mut()
                    .copy_from_slice(&workspace.hyper.as_f32()[last_start..last_end]);
                self.history.extend_from_slice(chunk);
                offset += rows;
            }
            // Sync PLE state back into live layer + DecodePlan before any tail or decode.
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
            for &id in &ids[offset..] {
                result = self.forward_token(id)?;
                self.history.push(id);
            }
            self.sync_qsa_cache_lengths();
            return Ok(result);
        }
        let mut result = Vec::new();
        for &id in ids {
            result = self.forward_token(id)?;
            self.history.push(id);
        }
        self.sync_qsa_cache_lengths();
        Ok(result)
    }

    fn prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        MetalEngine::prefill_vision(self, ids, image_token_id, image_embeds)
    }
}
