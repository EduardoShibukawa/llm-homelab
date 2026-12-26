//! Decode/verify/commit forward path: token encoding, speculative
//! verification windows, and rollback bookkeeping.

use super::*;

use objc2::rc::autoreleasepool;

impl MetalEngine {
    pub(super) fn forward_token(&mut self, id: u32) -> Result<Vec<f32>> {
        self.settle_restore()?;
        debug_assert!((id as usize) < self.vocab_size);
        ensure!(
            self.pending_verify.is_none(),
            "decode called while a verify window is still uncommitted; call commit() first"
        );
        match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => {
                self.forward_token_planned(id, crate::verify::CopyLogits::Yes)
            }
            EncodeMode::LegacySerial => {
                self.forward_token_legacy(id, crate::verify::CopyLogits::Yes)
            }
        }
    }

    /// Greedy AR/fallback decode: same forward pass and state transitions as
    /// [`Self::forward_token`], but skips the `[vocab]` host logits copy and
    /// returns only the GPU argmax already written to `top_outputs.tokens[0]`.
    fn forward_token_greedy(&mut self, id: u32) -> Result<u32> {
        self.settle_restore()?;
        debug_assert!((id as usize) < self.vocab_size);
        ensure!(
            self.pending_verify.is_none(),
            "decode called while a verify window is still uncommitted; call commit() first"
        );
        match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => {
                self.forward_token_planned(id, crate::verify::CopyLogits::No)?;
            }
            EncodeMode::LegacySerial => {
                self.forward_token_legacy(id, crate::verify::CopyLogits::No)?;
            }
        }
        Ok(self.top_outputs.tokens.as_u32()[0])
    }

    fn forward_token_planned(
        &mut self,
        id: u32,
        copy_logits: crate::verify::CopyLogits,
    ) -> Result<Vec<f32>> {
        let pos0 = self.history.len();
        let concurrent = self.encode_mode == EncodeMode::PlanConcurrent;
        autoreleasepool(|_| {
            let prep_started = Instant::now();
            let plan = self.plan.as_mut().context("decode plan missing")?;
            plan.prepare_inputs(id, pos0, 0)?;
            let prep_ns = prep_started.elapsed().as_nanos();
            host_prof::add_ns(host_prof::AR_PLE_PREP, prep_ns as u64);

            let encode_started = Instant::now();
            let mut rec = if concurrent {
                Recorder::new_concurrent(&self.ctx, &self.pipelines)
            } else {
                Recorder::new(&self.ctx, &self.pipelines)
            };
            rec.set_unretained_references(true);
            rec.begin_step()?;
            plan.encode_step(&mut rec, pos0, 0)?;
            host_prof::add_since(host_prof::AR_ENCODE, encode_started);
            let wait_started = Instant::now();
            rec.commit_and_wait()?;
            host_prof::add_since(host_prof::AR_COMMIT_WAIT, wait_started);
            self.last_stats = rec.stats();
            self.last_gpu_seconds = rec.gpu_seconds();
            if let Some(gpu) = self.last_gpu_seconds {
                host_prof::add_ns(host_prof::AR_GPU, (gpu * 1e9) as u64);
            }
            self.last_host_prep_ns = prep_ns;
            ensure!(
                self.last_stats.command_buffers == 1,
                "token used {} command buffers instead of one",
                self.last_stats.command_buffers
            );
            if copy_logits.yes() {
                let copy_started = Instant::now();
                let logits = self.top_outputs.logits.as_f32().to_vec();
                host_prof::add_since(host_prof::AR_LOGITS_COPY, copy_started);
                Ok(logits)
            } else {
                Ok(Vec::new())
            }
        })
    }

    fn forward_token_legacy(
        &mut self,
        id: u32,
        copy_logits: crate::verify::CopyLogits,
    ) -> Result<Vec<f32>> {
        autoreleasepool(|_| {
            self.scratch_arena.reset();
            self.token.as_bytes_mut()[..4].copy_from_slice(&id.to_le_bytes());
            let debug = llmh_debug_enabled() && self.history.is_empty();
            if debug {
                eprintln!(
                    "[LLMH_DEBUG] === forward_token_legacy token_id={} pos0={} ===",
                    id,
                    self.history.len()
                );
            }
            let mut rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
            if let Some(emb) = self.vision_embed_next.take() {
                ensure!(
                    emb.len() == GDN_HIDDEN,
                    "vision embed len {} != {GDN_HIDDEN}",
                    emb.len()
                );
                self.embedded.as_f32_mut()[..GDN_HIDDEN].copy_from_slice(&emb);
            } else {
                k_elem::embed_rows(
                    &mut rec,
                    &self.embed_weight,
                    &self.embed_scales,
                    &self.embed_biases,
                    &self.token,
                    &self.embedded,
                    GDN_HIDDEN,
                )?;
            }
            if debug {
                k_elem::tile_embed(&mut rec, &self.embedded, &self.hyper, GDN_HIDDEN, 4)?;
                rec.commit_and_wait()?;
                dump_f32_stats("embedding (embedded)", self.embedded.as_f32());
                let hyper0 = self.hyper.as_f32();
                let n = GDN_HIDDEN.min(hyper0.len());
                dump_f32_stats("embedding_tiled (hyper first block)", &hyper0[..n]);

                let mut rec2 = Recorder::new(&self.ctx, &self.pipelines);
                rec2.begin_step()?;
                let n_layers = self.layers.len();
                for li in 0..n_layers {
                    let layer = &mut self.layers[li];
                    encode_layer(
                        layer,
                        &mut rec2,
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
                    if li <= 3 {
                        rec2.commit_and_wait()?;
                        let h = self.hyper.as_f32();
                        let hn = GDN_HIDDEN.min(h.len());
                        dump_f32_stats(&format!("after layer {li} hyper[0..{hn}]"), &h[..hn]);
                        let kind = match &self.layers[li].attention {
                            Attention::Gdn { .. } => "gdn",
                            Attention::Qsa(_) => "qsa",
                        };
                        eprintln!("[LLMH_DEBUG] layer {li} kind={kind}");
                        dump_f32_stats(
                            &format!("layer {li} hc_mixed_in"),
                            self.hc_outputs.mixed.as_f32(),
                        );
                        dump_f32_stats(
                            &format!("layer {li} hc_inject"),
                            self.hc_outputs.inject.as_f32(),
                        );
                        if matches!(self.layers[li].attention, Attention::Gdn { .. }) {
                            dump_f32_stats(
                                &format!("layer {li} gdn.q"),
                                self.gdn_workspace.q.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.k"),
                                self.gdn_workspace.k.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.v"),
                                self.gdn_workspace.v.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.z"),
                                self.gdn_workspace.z.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.a"),
                                self.gdn_workspace.a.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.b"),
                                self.gdn_workspace.b.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.g"),
                                self.gdn_workspace.g.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.y"),
                                self.gdn_workspace.y.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.normed"),
                                self.gdn_workspace.normed.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} gdn.gated"),
                                self.gdn_workspace.gated.as_f32(),
                            );
                        } else {
                            dump_f32_stats(
                                &format!("layer {li} qsa.q_post"),
                                self.qsa_workspace.q_post.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} qsa.k_post"),
                                self.qsa_workspace.k_post.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} qsa.v"),
                                self.qsa_workspace.v.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} qsa.q_raw"),
                                self.qsa_workspace.q_raw.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} qsa.k_raw"),
                                self.qsa_workspace.k_raw.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} qsa.attended"),
                                self.qsa_workspace.attended.as_f32(),
                            );
                            dump_f32_stats(
                                &format!("layer {li} qsa.gate"),
                                self.qsa_workspace.gate.as_f32(),
                            );
                        }
                        dump_f32_stats(&format!("layer {li} block_out"), self.block_out.as_f32());
                        rec2 = Recorder::new(&self.ctx, &self.pipelines);
                        rec2.begin_step()?;
                    }
                }
                self.top.step(
                    &mut rec2,
                    &self.hyper,
                    &self.hc_workspace,
                    &self.top_outputs,
                    &self.argmax,
                    1,
                )?;
                rec2.commit_and_wait()?;
                self.last_stats = RecorderStats::default();
                self.last_gpu_seconds = None;
                self.last_host_prep_ns = 0;
                let logits = self.top_outputs.logits.as_f32().to_vec();
                dump_f32_stats("logits", &logits);
                return Ok(logits);
            }

            k_elem::tile_embed(&mut rec, &self.embedded, &self.hyper, GDN_HIDDEN, 4)?;

            for layer in &mut self.layers {
                encode_layer(
                    layer,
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
            }
            self.top.step(
                &mut rec,
                &self.hyper,
                &self.hc_workspace,
                &self.top_outputs,
                &self.argmax,
                1,
            )?;
            rec.commit_and_wait()?;
            self.last_stats = rec.stats();
            self.last_gpu_seconds = rec.gpu_seconds();
            self.last_host_prep_ns = 0;
            ensure!(
                self.last_stats.command_buffers == 1,
                "token used {} command buffers instead of one",
                self.last_stats.command_buffers
            );
            if copy_logits.yes() {
                Ok(self.top_outputs.logits.as_f32().to_vec())
            } else {
                Ok(Vec::new())
            }
        })
    }

    /// Greedy decode of `id` returning only the argmax token, without the
    /// `[vocab]` host logits copy that [`Self::forward_token`] performs (the
    /// GPU already wrote the argmax to `self.top_outputs.tokens[0]`). Mirrors
    /// [`LmEngine::decode`]'s history/cache bookkeeping for the same token.
    pub fn decode_greedy(&mut self, id: u32) -> Result<u32> {
        validate_decode_id_with_cap(id, self.history.len(), self.vocab_size, self.qsa_cap)?;
        let token = self.forward_token_greedy(id)?;
        self.history.push(id);
        if self.plan.is_some() {
            self.sync_qsa_cache_lengths_after_decode();
        } else {
            self.sync_qsa_cache_lengths();
        }
        Ok(token)
    }

    /// Clear sequence state while retaining all weights, allocations, and the
    /// pre-resolved decode plan.
    pub fn reset(&mut self) {
        if let Err(error) = self.settle_restore() {
            eprintln!("MetalEngine::reset: pending GDN rollback failed: {error:#}");
        }
        self.history.clear();
        self.pending_verify = None;
        for layer in &mut self.layers {
            layer.reset();
        }
        if let Some(plan) = self.plan.as_mut() {
            plan.reset();
        }
        self.last_stats = RecorderStats::default();
        self.last_gpu_seconds = None;
        self.last_host_prep_ns = 0;
    }

    /// Lazily compile and pre-allocate V14 speculative verify plans (`r ∈ {2,3,4}`).
    pub fn prepare_verify(&mut self) -> Result<()> {
        if self.verify_state.is_some() {
            return Ok(());
        }
        let layer_refs: Vec<crate::verify::LayerStateRef<'_>> = self
            .layers
            .iter()
            .map(|layer| match &layer.attention {
                Attention::Gdn { state, .. } => crate::verify::LayerStateRef::Gdn {
                    state,
                    ple: layer.ple.as_ref(),
                },
                Attention::Qsa(block) => crate::verify::LayerStateRef::Qsa { block },
            })
            .collect();
        let state = crate::verify::VerifyState::build_opts(
            &self.ctx,
            &self.gpu_pack,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            self.vocab_size,
            &layer_refs,
            self.idxo_chain,
        )?;
        self.verify_state = Some(Box::new(state));
        Ok(())
    }

    /// IDXj: promise that the next `verify*` will be committed with
    /// `n_accept >= 1`, so it may skip the 2 MiB/layer GDN checkpoint of the
    /// pre-verify state. `commit(0)` after such a verify is an error. Applies
    /// to the next verify only. `LLMH_VERIFY_SLOT0=1` keeps the checkpoint.
    pub fn skip_slot0_checkpoint_once(&mut self) {
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let keep = *KEEP.get_or_init(|| crate::config::verify_slot0());
        self.verify_skip_slot0_once = !keep;
    }

    /// IDXk: wait for a rollback committed by `commit_deferred`, if any.
    pub fn settle_restore(&self) -> Result<()> {
        let pending = self
            .pending_restore
            .lock()
            .map_err(|_| anyhow::anyhow!("pending_restore mutex poisoned"))?
            .take();
        if let Some(buffer) = pending {
            buffer.wait()?;
        }
        Ok(())
    }

    /// IDXj (A/B diagnostics): swap the compiled verify state with `other`
    /// (`None` forces a rebuild on the next verify, re-reading env switches).
    /// Only valid between `commit` and the next `verify`.
    pub fn swap_verify_state(
        &mut self,
        other: Option<Box<crate::verify::VerifyState>>,
    ) -> Result<Option<Box<crate::verify::VerifyState>>> {
        self.settle_restore()?;
        ensure!(
            self.pending_verify.is_none(),
            "swap_verify_state with a pending verify"
        );
        Ok(std::mem::replace(&mut self.verify_state, other))
    }

    /// Plan summary `(dispatches_1pass, waves_1pass, barriers_1pass)` for verify width `r`.
    pub fn verify_plan_stats(&self, rows: usize) -> Option<(usize, usize, usize)> {
        self.verify_state.as_ref().and_then(|v| v.plan_stats(rows))
    }

    /// Profile every kernel in the verify plan for `rows` at `pos0` using GPU timestamps.
    pub fn profile_verify_kernels(
        &mut self,
        rows: usize,
        pos0: usize,
    ) -> Result<Vec<(String, usize, f64)>> {
        self.settle_restore()?;
        self.prepare_verify()?;
        let state = self
            .verify_state
            .as_mut()
            .context("verify state unavailable")?;
        state.profile_kernels(&self.ctx, rows, pos0)
    }

    /// Speculative trunk verification of width `r ∈ {2, 3, 4}` (V14).
    ///
    /// Returns row-major logits `[r * vocab]`. Must be followed by [`commit`]
    /// (or [`commit_with_mtp`]) before the next `decode` or `verify`.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self.verify_tokens(tokens)?.logits)
    }

    /// Speculative trunk verification returning logits, GPU argmax tokens,
    /// pre-mixer hidden states (for V15 MTP history), and GPU timing stats.
    pub fn verify_tokens(&mut self, tokens: &[u32]) -> Result<crate::verify::VerifyResult> {
        self.verify_tokens_impl(tokens, crate::verify::CopyLogits::Yes)
    }

    /// Greedy speculative trunk verification skipping the `[r * vocab]` host
    /// logits copy (returns `argmax_tokens` + `pre_mixer_hidden` bit-identical
    /// to [`verify_tokens`]; V15 minimal wiring per Emenda E9).
    pub fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<crate::verify::VerifyResult> {
        self.verify_tokens_impl(tokens, crate::verify::CopyLogits::No)
    }

    /// Non-greedy speculative trunk verification returning only the GPU top-`k`
    /// `(token_id, logit)` candidates per row (`160 B/row` for `k = 20`),
    /// skipping the `[r * vocab]` host logits copy (S8c).
    pub fn verify_tokens_topk(
        &mut self,
        tokens: &[u32],
        k: usize,
    ) -> Result<crate::verify::VerifyResult> {
        self.verify_tokens_impl(tokens, crate::verify::CopyLogits::TopK(k))
    }

    fn verify_tokens_impl(
        &mut self,
        tokens: &[u32],
        copy_logits: crate::verify::CopyLogits,
    ) -> Result<crate::verify::VerifyResult> {
        self.verify_rows_impl(tokens.len(), copy_logits, &mut || Ok(tokens.to_vec()))
    }

    /// IDXi: greedy verify of width `rows` whose tokens come from `tokens`,
    /// called only after the verify command buffer has been encoded.
    ///
    /// The speculative loop passes a closure that waits for the in-flight MTP
    /// draft, so encoding the verify overlaps the draft on the GPU. Same GPU
    /// work, inputs and state transitions as [`Self::verify_tokens_greedy`].
    pub fn verify_tokens_greedy_with(
        &mut self,
        rows: usize,
        tokens: &mut dyn FnMut() -> Result<Vec<u32>>,
    ) -> Result<crate::verify::VerifyResult> {
        self.verify_rows_impl(rows, crate::verify::CopyLogits::No, tokens)
    }

    /// IDXp: `(argmax tokens, pre-mixer hidden)` GPU views of the verify
    /// workspace (see [`crate::verify::VerifyState::idxp_outputs`]).
    pub fn verify_output_views(&self) -> Option<(crate::arena::BufView, crate::arena::BufView)> {
        let state = self.verify_state.as_ref()?;
        let (tokens, hyper) = state.idxp_outputs();
        Some((tokens.clone(), hyper.clone()))
    }

    /// IDXo: greedy verify of `[last, drafts...]` sent to the GPU before the
    /// draft finishes. The `rows - 1` draft tokens are copied on the GPU from
    /// `draft_srcs` (`(buffer, offset)` of one u32 each); `tokens` waits for
    /// the draft and returns all `rows` tokens (row 0 must be `last`). Same
    /// result and state as [`Self::verify_tokens_greedy_with`]. If `tokens`
    /// fails after the command buffer was sent, the verify ran with stale PLE
    /// rows: the engine is reset (a new prefill is required) and the error
    /// is returned.
    pub fn verify_tokens_greedy_chained(
        &mut self,
        rows: usize,
        last: u32,
        draft_srcs: &[(
            &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
            usize,
        )],
        tokens_fn: &mut dyn FnMut() -> Result<Vec<u32>>,
    ) -> Result<crate::verify::VerifyResult> {
        self.settle_restore()?;
        ensure!(
            self.pending_verify.is_none(),
            "verify called while a previous verify window is still uncommitted; call commit() first"
        );
        ensure!(
            (crate::verify::MIN_VERIFY_ROWS..=crate::verify::MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {}..={}, got {rows}",
            crate::verify::MIN_VERIFY_ROWS,
            crate::verify::MAX_VERIFY_ROWS
        );
        let base_pos = self.history.len();
        if base_pos == 0 {
            return Err(EngineError::DecodeWithoutPrefill.into());
        }
        if base_pos + rows > self.max_context() {
            return Err(EngineError::ContextOverflow {
                operation: "verify",
                new_len: base_pos + rows,
                max_context: self.max_context(),
            }
            .into());
        }
        if (last as usize) >= self.vocab_size {
            return Err(EngineError::TokenOutOfVocabulary {
                id: last,
                vocab_size: self.vocab_size,
            }
            .into());
        }
        self.prepare_verify()?;
        if self.idxo_event.is_none() {
            self.idxo_event = Some(backend::SharedEvent::new(&self.ctx)?);
        }
        self.idxo_event_value += 1;
        let value = self.idxo_event_value;

        let initial_ple_history = self.current_ple_history();
        let vocab_size = self.vocab_size;
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref());
        let rope_cache = self
            .plan
            .as_ref()
            .context("decode plan missing for RoPE table")?
            .rope_cache();
        let verify_state = self
            .verify_state
            .as_mut()
            .context("verify state unavailable")?;
        let event = self.idxo_event.as_ref().context("IDXo event missing")?;
        let mut inputs = || -> Result<(Vec<u32>, Option<Vec<f32>>)> {
            let tokens = tokens_fn()?;
            ensure!(
                tokens.len() == rows,
                "verify token source produced {} tokens, expected {rows}",
                tokens.len()
            );
            for &id in &tokens {
                if id as usize >= vocab_size {
                    return Err(EngineError::TokenOutOfVocabulary { id, vocab_size }.into());
                }
            }
            let gather_started = Instant::now();
            let values = match ple {
                Some(ple) => Some(
                    ple.embedding_with_history(&tokens, initial_ple_history)?
                        .values,
                ),
                None => None,
            };
            host_prof::add_since(host_prof::VF_PLE_GATHER, gather_started);
            Ok((tokens, values))
        };
        let keep_slot0 = !std::mem::take(&mut self.verify_skip_slot0_once);
        let executed = verify_state.execute_chained(
            &self.ctx,
            rows,
            base_pos,
            rope_cache,
            crate::verify::KeepSlot0::from(keep_slot0),
            last,
            draft_srcs,
            event,
            value,
            &mut inputs,
        );
        let (result, tokens) = match executed {
            Ok(v) => v,
            Err(e) => {
                // The command buffer may have run with stale PLE rows.
                self.reset();
                return Err(e);
            }
        };
        self.finish_verify_window(base_pos, result, tokens, initial_ple_history)
    }

    /// Start reading the PLE sidecar pages for `ids` (continuing the current
    /// n-gram history) so a later gather does not fault on cold pages.
    /// Advisory only (IDXi); no state changes.
    pub fn prefetch_ple(&self, ids: &[u32]) {
        let history = self.current_ple_history();
        if let Some(ple) = self.layers.iter().find_map(|l| l.ple.as_ref()) {
            ple.prefetch_with_history(ids, history);
        }
    }

    /// Authoritative PLE n-gram history (kept in DecodePlan when planned, or
    /// in MetalLayer::ple when LegacySerial).
    pub(super) fn current_ple_history(&self) -> [i64; model::ple::PLE_CONTEXT_LEN] {
        match self.encode_mode {
            EncodeMode::PlanConcurrent | EncodeMode::PlanSerial => self
                .plan
                .as_ref()
                .and_then(DecodePlan::ple_history)
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
            EncodeMode::LegacySerial => self
                .layers
                .iter()
                .find_map(|l| l.ple.as_ref().map(PleBlock::history))
                .unwrap_or([model::ple::PLE_EOS_ID; model::ple::PLE_CONTEXT_LEN]),
        }
    }

    fn verify_rows_impl(
        &mut self,
        rows: usize,
        copy_logits: crate::verify::CopyLogits,
        tokens_fn: &mut dyn FnMut() -> Result<Vec<u32>>,
    ) -> Result<crate::verify::VerifyResult> {
        self.settle_restore()?;
        ensure!(
            self.pending_verify.is_none(),
            "verify called while a previous verify window is still uncommitted; call commit() first"
        );
        ensure!(
            (crate::verify::MIN_VERIFY_ROWS..=crate::verify::MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {}..={}, got {rows}",
            crate::verify::MIN_VERIFY_ROWS,
            crate::verify::MAX_VERIFY_ROWS
        );
        let base_pos = self.history.len();
        if base_pos == 0 {
            return Err(EngineError::DecodeWithoutPrefill.into());
        }
        if base_pos + rows > self.max_context() {
            return Err(EngineError::ContextOverflow {
                operation: "verify",
                new_len: base_pos + rows,
                max_context: self.max_context(),
            }
            .into());
        }

        self.prepare_verify()?;

        let initial_ple_history = self.current_ple_history();
        let vocab_size = self.vocab_size;
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref());
        let rope_cache = self
            .plan
            .as_ref()
            .context("decode plan missing for RoPE table")?
            .rope_cache();
        let verify_state = self
            .verify_state
            .as_mut()
            .context("verify state unavailable")?;

        // Runs after the verify command buffer is encoded, before commit.
        let mut inputs = || -> Result<(Vec<u32>, Option<Vec<f32>>)> {
            let tokens = tokens_fn()?;
            ensure!(
                tokens.len() == rows,
                "verify token source produced {} tokens, expected {rows}",
                tokens.len()
            );
            for &id in &tokens {
                if id as usize >= vocab_size {
                    return Err(EngineError::TokenOutOfVocabulary { id, vocab_size }.into());
                }
            }
            let gather_started = Instant::now();
            let values = match ple {
                Some(ple) => Some(
                    ple.embedding_with_history(&tokens, initial_ple_history)?
                        .values,
                ),
                None => None,
            };
            host_prof::add_since(host_prof::VF_PLE_GATHER, gather_started);
            Ok((tokens, values))
        };
        let keep_slot0 = !std::mem::take(&mut self.verify_skip_slot0_once);
        let (result, tokens) = verify_state.execute_encode_first_opts(
            &self.ctx,
            rows,
            base_pos,
            rope_cache,
            copy_logits,
            crate::verify::KeepSlot0::from(keep_slot0),
            &mut inputs,
        )?;
        self.finish_verify_window(base_pos, result, tokens, initial_ple_history)
    }

    /// Host bookkeeping after a verify command buffer completed (shared by
    /// the plain and the IDXo chained verify).
    fn finish_verify_window(
        &mut self,
        base_pos: usize,
        result: crate::verify::VerifyResult,
        tokens: Vec<u32>,
        initial_ple_history: [i64; model::ple::PLE_CONTEXT_LEN],
    ) -> Result<crate::verify::VerifyResult> {
        let rows = tokens.len();
        let ple_histories = crate::verify::ple_prefix_histories(initial_ple_history, &tokens);

        let post_started = Instant::now();
        // Advance logical QSA cache lengths to `base_pos + rows` so `commit()`
        // performs an exact O(1) `truncate(base_pos + n_accept)`.
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                block.cache_mut().set_len(base_pos + rows)?;
                if let Some(ci8) = block.cache_i8_mut() {
                    ci8.set_len(base_pos + rows)?;
                }
                // IDXg: o verify esparso gravou as chaves cruas do indexer
                // nas linhas `base_pos..base_pos+rows`; o `commit` recua.
                block.sync_indexer(base_pos + rows);
            }
        }
        // Advance host PLE history to post-row `r-1` (rolled back by `commit`).
        let final_ple_history = *ple_histories
            .last()
            .expect("ple_histories non-empty after verify");
        for layer in &mut self.layers {
            if let Some(ple) = layer.ple.as_mut() {
                ple.set_history(final_ple_history);
            }
        }
        if let Some(plan) = self.plan.as_mut() {
            plan.set_ple_history(final_ple_history);
        }

        self.last_stats = result.stats;
        self.last_gpu_seconds = result.gpu_seconds;
        self.pending_verify = Some(crate::verify::PendingVerify {
            base_pos,
            tokens: tokens.to_vec(),
            ple_histories,
        });
        host_prof::add_since(host_prof::VF_POST, post_started);
        Ok(result)
    }

    /// Commit `n_accept ∈ 0..=r` accepted tokens from the pending `verify()`
    /// window, rolling back GDN checkpoints, QSA KV caches, and PLE state for
    /// all rejected suffix tokens.
    pub fn commit(&mut self, n_accept: usize) -> Result<()> {
        self.commit_impl(n_accept, false)
    }

    /// IDXk: like [`Self::commit`], but a GDN rollback is committed to the
    /// GPU queue without waiting. The next trunk command buffer runs after it
    /// on the same queue; host-side state reads settle it first. Results are
    /// identical to `commit`. `LLMH_IDXK_SYNC_ROLLBACK=1` restores the wait.
    pub fn commit_deferred(&mut self, n_accept: usize) -> Result<()> {
        static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sync = *SYNC.get_or_init(|| crate::config::idxk_sync_rollback());
        self.commit_impl(n_accept, !sync)
    }

    fn commit_impl(&mut self, n_accept: usize, defer: bool) -> Result<()> {
        self.settle_restore()?;
        let pending = self
            .pending_verify
            .take()
            .context("commit called without a pending verify window")?;
        let rows = pending.tokens.len();
        ensure!(
            n_accept <= rows,
            "commit(n_accept={n_accept}) exceeds verified width r={rows}"
        );

        let target_len = pending.base_pos + n_accept;

        // 1. Truncate QSA KV caches (O(1) on host).
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                block.truncate(target_len)?;
            }
        }

        // 2. Restore GDN checkpoints + PLE conv state when any verified token is rejected.
        if n_accept < rows {
            let verify_state = self
                .verify_state
                .as_mut()
                .context("verify state missing during commit rollback")?;
            let mut gdn_states: Vec<&GdnStateGpu> = Vec::with_capacity(30);
            let mut ple_conv: Option<&mut BufView> = None;
            for layer in &mut self.layers {
                if let Some(ple) = layer.ple.as_mut() {
                    ple_conv = Some(ple.conv_state_mut());
                }
                if let Attention::Gdn { state, .. } = &layer.attention {
                    gdn_states.push(state);
                }
            }
            let in_flight = verify_state.restore_gdn_and_ple(
                &self.ctx,
                n_accept,
                &gdn_states,
                ple_conv,
                defer,
            )?;
            if let Some(buffer) = in_flight {
                *self
                    .pending_restore
                    .lock()
                    .map_err(|_| anyhow::anyhow!("pending_restore mutex poisoned"))? = Some(buffer);
            }
        }

        // 3. Restore PLE n-gram history on both `PleBlock` and `DecodePlan`.
        let accepted_ple_history = pending.ple_histories[n_accept];
        for layer in &mut self.layers {
            if let Some(ple) = layer.ple.as_mut() {
                ple.set_history(accepted_ple_history);
            }
        }
        if let Some(plan) = self.plan.as_mut() {
            plan.set_ple_history(accepted_ple_history);
        }

        // 4. Advance logical token history by `n_accept`.
        self.history.extend_from_slice(&pending.tokens[..n_accept]);
        Ok(())
    }

    /// Commit `n_accept` trunk tokens and truncate an attached MTP draft head's
    /// KV cache to `mtp_keep_len` (contract: V14 §3 + SPEC-002).
    pub fn commit_with_mtp(
        &mut self,
        n_accept: usize,
        mtp: &mut crate::mtp::MtpHead,
        mtp_keep_len: usize,
    ) -> Result<()> {
        self.commit(n_accept)?;
        mtp.truncate_history(mtp_keep_len)
    }

    /// Read back the 40 layers' routed expert indices `[rows * 8]` from the latest
    /// `verify()` call (for measuring `U(r)`).
    pub fn last_verify_experts(&self) -> Result<Vec<Vec<u32>>> {
        let state = self
            .verify_state
            .as_ref()
            .context("verify has not been called yet")?;
        state.last_routed_experts()
    }

    /// Wall time (ms) of the latest rollback (`commit(n_accept < r)`).
    pub fn last_rollback_ms(&self) -> Option<f64> {
        self.verify_state
            .as_deref()
            .and_then(crate::verify::VerifyState::last_rollback_ms)
    }

    /// Synchronize `BlkQsa::cache.len()` and its indexer cursor with
    /// `self.history.len()` (used after planned M=1 prefill/decode so state
    /// snapshots and verify/truncate agree).
    pub(super) fn sync_qsa_cache_lengths(&mut self) {
        let len = self.history.len();
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                let _ = block.cache_mut().set_len(len);
                if block.cache_i8().is_some_and(|ci8| ci8.len() != len) {
                    if let Ok(bytes) = block.cache().snapshot_kv_bytes(len) {
                        if let Some(ci8) = block.cache_i8_mut() {
                            let _ = ci8.restore_from_bf16_bytes(len, &bytes);
                        }
                    }
                }
                block.sync_indexer(len);
            }
        }
    }

    /// O(1) cursor sync after planned `M=1` decode: `k_kv_append_i8` already
    /// wrote the new token into the GPU `int8` buffer, so re-quantizing the
    /// entire prefix from BF16 on every token would be O(n²).
    pub(super) fn sync_qsa_cache_lengths_after_decode(&mut self) {
        let len = self.history.len();
        for layer in &mut self.layers {
            if let Attention::Qsa(block) = &mut layer.attention {
                let _ = block.cache_mut().set_len(len);
                if let Some(ci8) = block.cache_i8_mut() {
                    let _ = ci8.set_len(len);
                }
                block.sync_indexer(len);
            }
        }
    }
}
