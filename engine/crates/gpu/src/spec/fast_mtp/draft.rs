//! V15 spec — histórico da MTP e drafts (greedy encadeado, IDXi/IDXp).
//!
//! - **Camada:** strategies (spec); continua o `impl FastMtp` de [`super`].
//! - **Responsabilidade:** `update_history_batch`, `history_and_draft_*`,
//!   `finish_draft_greedy`, `precommit_chained_draft`,
//!   `finish_chained_draft`, `draft_one_logits`.
//! - **Quem pode depender:** `spec::engine`.
//! - **Paridade:** `tests/v15_spec.rs`, `tests/idxp_draft_chain.rs`,
//!   `tests/idxk_spec_identity.rs`.

use super::*;

/// Position patches the IDXp draft replay can stage via `param_live`:
/// `Pos0Plus1Fixed` covers kernels like `k_sdpa_vector_i8` whose
/// `params[3]` is not `rows` (it carries `scale.to_bits()`).
fn is_supported_idxp_patch(kind: PosPatchKind) -> bool {
    matches!(
        kind,
        PosPatchKind::Pos0 | PosPatchKind::Pos0Plus1 | PosPatchKind::Pos0Plus1Fixed
    )
}

impl FastMtp {
    /// Append a batch of committed `(widened, token)` rows to MTP KV cache
    /// (batched up to `MAX_MTP_DEPTH` rows per concurrent command buffer).
    pub(in crate::spec) fn update_history_batch(
        &mut self,
        ctx: &MetalContext,
        widened_rows: &[f32],
        tokens: &[u32],
    ) -> Result<Option<f64>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        ensure!(
            widened_rows.len() == tokens.len() * MTP_WIDENED,
            "FastMtp history expects {} floats, got {}",
            tokens.len() * MTP_WIDENED,
            widened_rows.len()
        );
        if tokens.len() > MAX_MTP_DEPTH && self.cache.len() + tokens.len() <= self.cache.cap() {
            // Sem descarte da janela: o laço de `MAX_MTP_DEPTH` linhas nunca
            // chamaria `shift_front`, então agrupar mais linhas por CB não
            // muda o conteúdo do cache.
            if idxm_mtp_seed_plan() {
                return self.seed_history_rows(ctx, widened_rows, tokens);
            }
            return self.seed_history_batched(ctx, widened_rows, tokens);
        }
        let mut total_gpu_s = 0.0f64;
        let mut have_gpu = false;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(MAX_MTP_DEPTH);
            self.make_room(chunk)?;
            let base_pos = self.cache.len();
            for i in 0..chunk {
                let row = offset + i;
                self.hist_widened[i]
                    .fill_f32(&widened_rows[row * MTP_WIDENED..(row + 1) * MTP_WIDENED]);
                self.hist_token[i].as_bytes_mut()[..4].copy_from_slice(&tokens[row].to_le_bytes());
                let rope = *self.rope_row(base_pos + i)?;
                self.rope_slots[i].fill_f32(&rope);
            }
            let gpu_s = autoreleasepool(|_| -> Result<Option<f64>> {
                let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
                rec.set_unretained_references(true);
                rec.begin_step()?;
                for i in 0..chunk {
                    if i > 0 {
                        rec.memory_barrier()?;
                    }
                    let plan = self.hist_plans[i].select_mut(base_pos + i);
                    rec.replay_resolved(&plan.dispatches)?;
                }
                rec.commit_and_wait()?;
                Ok(rec.gpu_seconds())
            })?;
            if let Some(s) = gpu_s {
                total_gpu_s += s;
                have_gpu = true;
            }
            self.cache.set_len(base_pos + chunk)?;
            offset += chunk;
        }
        Ok(have_gpu.then_some(total_gpu_s))
    }

    /// Execute `pending_hist` (`0..=MAX_MTP_DEPTH` rows) + `k` chained greedy
    /// drafts in ONE single concurrent `MTLCommandBuffer`, returning the `k`
    /// GPU-argmax draft tokens and the GPU duration.
    pub(in crate::spec) fn history_and_draft_greedy_chained(
        &mut self,
        ctx: &MetalContext,
        pending_hiddens: &[f32],
        pending_tokens: &[u32],
        draft0_hidden: &[f32],
        last_token: u32,
        k: usize,
    ) -> Result<(Vec<u32>, Option<f64>)> {
        let in_flight = self.history_and_draft_greedy_commit(
            ctx,
            pending_hiddens,
            pending_tokens,
            draft0_hidden,
            last_token,
            k,
        )?;
        self.finish_draft_greedy(in_flight)
    }

    /// IDXi: the first half of [`Self::history_and_draft_greedy_chained`]:
    /// stage, encode and commit the single history+draft command buffer
    /// without waiting, so the caller can encode the verify meanwhile.
    /// [`Self::finish_draft_greedy`] must follow.
    pub(in crate::spec) fn history_and_draft_greedy_commit(
        &mut self,
        ctx: &MetalContext,
        pending_hiddens: &[f32],
        pending_tokens: &[u32],
        draft0_hidden: &[f32],
        last_token: u32,
        k: usize,
    ) -> Result<InFlightDraft> {
        let h = pending_tokens.len();
        ensure!(h <= MAX_MTP_DEPTH, "too many pending MTP history rows: {h}");
        ensure!(
            pending_hiddens.len() == h * MTP_WIDENED,
            "pending history hidden length mismatch"
        );
        ensure!((1..=MAX_MTP_DEPTH).contains(&k), "invalid draft depth {k}");
        self.make_room(h + k)?;
        let base_pos = self.cache.len();
        ensure!(
            base_pos + h + k <= self.cache.cap(),
            "FastMtp KV cache overflow ({base_pos} + {h} + {k} > {})",
            self.cache.cap()
        );

        // Stage inputs on host before encoding (zero allocs).
        for i in 0..h {
            self.hist_widened[i].fill_f32(&pending_hiddens[i * MTP_WIDENED..(i + 1) * MTP_WIDENED]);
            self.hist_token[i].as_bytes_mut()[..4]
                .copy_from_slice(&pending_tokens[i].to_le_bytes());
            let rope = *self.rope_row(base_pos + i)?;
            self.rope_slots[i].fill_f32(&rope);
        }
        self.draft0_widened.fill_f32(draft0_hidden);
        self.draft_tokens[0].as_bytes_mut()[..4].copy_from_slice(&last_token.to_le_bytes());
        for d in 0..k {
            let rope = *self.rope_row(base_pos + h + d)?;
            self.rope_slots[MAX_MTP_DEPTH + d].fill_f32(&rope);
        }

        let buffer = autoreleasepool(|_| -> Result<InFlightCommandBuffer> {
            let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            let mut need_barrier = false;
            for i in 0..h {
                if need_barrier {
                    rec.memory_barrier()?;
                }
                let plan = self.hist_plans[i].select_mut(base_pos + i);
                rec.replay_resolved(&plan.dispatches)?;
                need_barrier = true;
            }
            for d in 0..k {
                if need_barrier {
                    rec.memory_barrier()?;
                }
                let plan = self.draft_plans[d].select_mut(base_pos + h + d);
                rec.replay_resolved(&plan.dispatches)?;
                need_barrier = true;
            }
            rec.commit_in_flight()
        })?;

        Ok(InFlightDraft {
            buffer,
            new_len: base_pos + h + k,
            k,
        })
    }

    /// Wait for the draft committed by [`Self::history_and_draft_greedy_commit`]
    /// and read its `k` GPU-argmax tokens.
    pub(in crate::spec) fn finish_draft_greedy(
        &mut self,
        in_flight: InFlightDraft,
    ) -> Result<(Vec<u32>, Option<f64>)> {
        let (gpu_s, _wait_ns) = in_flight.buffer.wait()?;
        self.cache.set_len(in_flight.new_len)?;
        let mut out = Vec::with_capacity(in_flight.k);
        for d in 0..in_flight.k {
            let b = self.draft_tokens[d + 1].as_bytes();
            out.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        Ok((out, gpu_s))
    }

    /// IDXp: commit the next step's history + draft command buffer before
    /// the host knows the acceptance of the verify it follows.
    ///
    /// The verify of `k_prev` drafts (argmax `verify_tokens`, pre-mixer rows
    /// `verify_hyper`) must already be committed on the same queue. On the GPU,
    /// `k_idxp_resolve` finds the accepted prefix `h` (greedy rule) and the
    /// next `last` token, and `k_idxp_copy_sel` stages the inputs the host
    /// path would stage: history rows `0..k_prev` (rows `h..k_prev` are
    /// computed too; they land at cache rows the drafts overwrite or past the
    /// cache length), draft-0 hidden = row `h`, RoPE rows and the position
    /// params of the draft plans for `pos = base_pos + h + d` (bound by
    /// buffer instead of `setBytes`). Every kernel of the history and draft
    /// plans reads the same bytes as on the host path.
    ///
    /// `base_pos` is the cache length once the current step is reconciled.
    /// Returns `None` when the positions do not allow it (window shift
    /// needed, or 1-pass/2-pass SDPA would differ between candidates). The
    /// caller fixes `new_len` once `h` is known.
    pub(in crate::spec) fn precommit_chained_draft(
        &mut self,
        ctx: &MetalContext,
        verify_tokens: &BufView,
        verify_hyper: &BufView,
        k_prev: usize,
        base_pos: usize,
        k_next: usize,
    ) -> Result<Option<InFlightCommandBuffer>> {
        ensure!(
            (1..=MAX_MTP_DEPTH).contains(&k_prev) && (1..=MAX_MTP_DEPTH).contains(&k_next),
            "IDXp: invalid depths {k_prev}/{k_next}"
        );
        if base_pos + k_prev + k_next > self.cache.cap()
            || self.rope_row(base_pos + k_prev + k_next - 1).is_err()
        {
            return Ok(None);
        }
        let two_pass = |pos: usize| pos + 1 >= SDPA_2PASS_MIN_KEYS;
        if two_pass(base_pos) != two_pass(base_pos + k_prev + k_next - 1) {
            return Ok(None);
        }
        ensure!(
            verify_hyper.elements() >= (k_prev + 1) * MTP_WIDENED
                && verify_tokens.elements() > k_prev,
            "IDXp: verify outputs too small"
        );
        let np = self.idxp.patches_per_draft;
        let p = self.idxp.parity ^ 1;
        self.idxp.parity = p;

        // Host tables (RoPE and position params for every candidate `h`).
        {
            let Self {
                rope_cache,
                pos_offset,
                idxp,
                draft_plans,
                ..
            } = self;
            let rope = idxp.rope_tab[p].as_f32_mut();
            let mut row = 0usize;
            let mut put = |pos: usize, row: usize| -> Result<()> {
                let abs = *pos_offset + pos;
                let src = rope_cache
                    .get(abs)
                    .with_context(|| format!("IDXp: posição {abs} além da tabela RoPE"))?;
                rope[row * QSA_ROTARY_DIM..(row + 1) * QSA_ROTARY_DIM].copy_from_slice(src);
                Ok(())
            };
            for i in 0..k_prev {
                put(base_pos + i, row)?;
                row += 1;
            }
            for h in 0..=k_prev {
                for d in 0..k_next {
                    put(base_pos + h + d, row)?;
                    row += 1;
                }
            }
            let words = idxp.param_tab[p].as_bytes_mut();
            let mut w = 0usize;
            for h in 0..=k_prev {
                for (d, pair) in draft_plans.iter_mut().enumerate().take(k_next) {
                    let plan = pair.select_mut(base_pos + h + d);
                    ensure!(plan.pos_patches.len() == np, "IDXp: patch count changed");
                    for patch in &plan.pos_patches {
                        ensure!(
                            is_supported_idxp_patch(patch.kind),
                            "IDXp: unsupported position patch {:?}",
                            patch.kind
                        );
                        let v = plan.dispatches[patch.dispatch_idx].params[patch.param_idx];
                        words[w * 4..w * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        w += 1;
                    }
                }
            }
        }

        let buffer = autoreleasepool(|_| -> Result<InFlightCommandBuffer> {
            let Self {
                pipelines,
                hist_widened,
                hist_token,
                draft0_widened,
                draft_tokens,
                rope_slots,
                hist_plans,
                draft_plans,
                idxp,
                ..
            } = self;
            let mut rec = Recorder::new_concurrent(ctx, pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            rec.dispatch(
                &PipelineKey::new(KERNEL_IDXP_RESOLVE),
                &[
                    (verify_tokens.buffer(), verify_tokens.offset()),
                    (draft_tokens[1].buffer(), draft_tokens[1].offset()),
                    (draft_tokens[2].buffer(), draft_tokens[2].offset()),
                    (draft_tokens[3].buffer(), draft_tokens[3].offset()),
                    (hist_token[0].buffer(), hist_token[0].offset()),
                    (hist_token[1].buffer(), hist_token[1].offset()),
                    (hist_token[2].buffer(), hist_token[2].offset()),
                    (draft_tokens[0].buffer(), draft_tokens[0].offset()),
                    (idxp.sel.buffer(), idxp.sel.offset()),
                ],
                &[k_prev as u32],
                9,
                DispatchShape::linear(1, 32),
            )?;
            rec.memory_barrier()?;
            let copy = |rec: &mut Recorder,
                        src: &BufView,
                        dst: (
                &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
                usize,
            ),
                        n_words: usize,
                        sel_mul: usize,
                        add: usize,
                        dst_stride: usize|
             -> Result<()> {
                rec.dispatch(
                    &PipelineKey::new(KERNEL_IDXP_COPY_SEL),
                    &[
                        (src.buffer(), src.offset()),
                        (idxp.sel.buffer(), idxp.sel.offset()),
                        dst,
                    ],
                    &[
                        n_words as u32,
                        sel_mul as u32,
                        add as u32,
                        dst_stride as u32,
                    ],
                    3,
                    DispatchShape::linear(n_words.div_ceil(256), 256),
                )
            };
            for (i, dst) in hist_widened.iter().enumerate().take(k_prev) {
                copy(
                    &mut rec,
                    verify_hyper,
                    (dst.buffer(), dst.offset()),
                    MTP_WIDENED,
                    0,
                    i,
                    1,
                )?;
            }
            copy(
                &mut rec,
                verify_hyper,
                (draft0_widened.buffer(), draft0_widened.offset()),
                MTP_WIDENED,
                1,
                0,
                1,
            )?;
            for (i, dst) in rope_slots.iter().enumerate().take(k_prev) {
                copy(
                    &mut rec,
                    &idxp.rope_tab[p],
                    (dst.buffer(), dst.offset()),
                    QSA_ROTARY_DIM,
                    0,
                    i,
                    1,
                )?;
            }
            for d in 0..k_next {
                let dst = &rope_slots[MAX_MTP_DEPTH + d];
                copy(
                    &mut rec,
                    &idxp.rope_tab[p],
                    (dst.buffer(), dst.offset()),
                    QSA_ROTARY_DIM,
                    k_next,
                    k_prev + d,
                    1,
                )?;
            }
            copy(
                &mut rec,
                &idxp.param_tab[p],
                (idxp.param_live.buffer(), idxp.param_live.offset()),
                k_next * np,
                1,
                0,
                IDXP_PARAM_STRIDE_WORDS,
            )?;
            let mut need_barrier = true;
            for (i, pair) in hist_plans.iter_mut().enumerate().take(k_prev) {
                if need_barrier {
                    rec.memory_barrier()?;
                }
                let plan = pair.select_mut(base_pos + i);
                rec.replay_resolved(&plan.dispatches)?;
                need_barrier = true;
            }
            let live = idxp.param_live.buffer();
            let live_off = idxp.param_live.offset();
            let mut overrides = Vec::with_capacity(np);
            for (d, pair) in draft_plans.iter_mut().enumerate().take(k_next) {
                rec.memory_barrier()?;
                // Structure for any candidate (same SDPA variant, checked
                // above); the position params come from `param_live`.
                let plan = pair.select_mut(base_pos + d);
                overrides.clear();
                for (j, patch) in plan.pos_patches.iter().enumerate() {
                    overrides.push((
                        patch.dispatch_idx,
                        patch.param_idx,
                        live,
                        live_off + (d * np + j) * IDXP_PARAM_STRIDE_WORDS * 4,
                    ));
                }
                rec.replay_resolved_param_buffers(&plan.dispatches, &overrides)?;
            }
            rec.commit_in_flight()
        })?;
        Ok(Some(buffer))
    }

    /// IDXp: wait for a chained draft and read its tokens; `h` and `last`
    /// are the host's acceptance, which must equal the GPU's (`sel`, row 0).
    pub(in crate::spec) fn finish_chained_draft(
        &mut self,
        in_flight: InFlightDraft,
        h: usize,
        last: u32,
    ) -> Result<(Vec<u32>, Option<f64>)> {
        let (gpu_s, _wait_ns) = in_flight.buffer.wait()?;
        let sel = self.idxp.sel.as_u32()[0] as usize;
        let gpu_last = self.draft_tokens[0].as_u32()[0];
        ensure!(
            sel == h && gpu_last == last,
            "IDXp: GPU acceptance (h={sel}, last={gpu_last}) differs from host (h={h}, last={last})"
        );
        self.cache.set_len(in_flight.new_len)?;
        let mut out = Vec::with_capacity(in_flight.k);
        for d in 0..in_flight.k {
            out.push(self.draft_tokens[d + 1].as_u32()[0]);
        }
        Ok((out, gpu_s))
    }

    /// Run a single draft row returning full `logits` and `h_pre_mixer`
    /// (used in stochastic sampling mode where `policy.sample_draft` needs full logits).
    pub(in crate::spec) fn draft_one_logits(
        &mut self,
        ctx: &MetalContext,
        widened: &[f32],
        token: u32,
    ) -> Result<(Vec<f32>, Vec<f32>, Option<f64>)> {
        self.make_room(1)?;
        let pos = self.cache.len();
        ensure!(pos < self.cache.cap(), "FastMtp KV cache is full");
        self.draft0_widened.fill_f32(widened);
        self.draft_tokens[0].as_bytes_mut()[..4].copy_from_slice(&token.to_le_bytes());
        let rope = *self.rope_row(pos)?;
        self.rope_slots[MAX_MTP_DEPTH].fill_f32(&rope);

        let gpu_s = autoreleasepool(|_| -> Result<Option<f64>> {
            let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            let plan = self.draft_plans[0].select_mut(pos);
            rec.replay_resolved(&plan.dispatches)?;
            rec.commit_and_wait()?;
            Ok(rec.gpu_seconds())
        })?;

        self.cache.set_len(pos + 1)?;
        let logits = if let Some(frspec) = self.frspec.as_ref() {
            // MTPLX's `_FullVocabDraftHead` scatters the pruned head into the
            // complete target vocabulary with -1e30 outside its support.
            // Materialize that dense row on the host so the existing CPU
            // sampler sees exactly the same q used by probability-ratio
            // acceptance and residual correction.
            let compact = frspec.row_logits.as_f32();
            ensure!(
                compact.len() >= frspec.ids.len(),
                "FRSpec compact logits are shorter than its vocabulary"
            );
            let mut dense = vec![-1.0e30f32; self.vocab];
            for (&id, &logit) in frspec.ids.iter().zip(&compact[..frspec.ids.len()]) {
                let slot = dense
                    .get_mut(id as usize)
                    .context("FRSpec token id outside target vocabulary")?;
                *slot = logit;
            }
            dense
        } else {
            self.logits.as_f32()[..self.vocab].to_vec()
        };
        Ok((logits, self.hyper_a.as_f32().to_vec(), gpu_s))
    }

    /// S8e-1: single draft row returning only the GPU top-`k` `(token_id,
    /// logit)` candidates instead of the full `[vocab]` logits row.
    ///
    /// Mirrors [`Self::draft_one_logits`] but, after the draft plan replays,
    /// runs `k_topk_block`/`k_topk_reduce` **in the same command buffer** and
    /// reads back `k * 8` bytes instead of `vocab * 4` (~1 MB at
    /// `vocab = 248320`). The host never sees `self.logits`.
    ///
    /// Returns `Ok((None, h_next, gpu_s))` when FRSpec pruning is active: the
    /// pruned head writes a compact row that only the dense host scatter in
    /// [`Self::draft_one_logits`] understands, so the caller must fall back to
    /// the dense path. FRSpec behaviour is otherwise untouched.
    pub(in crate::spec) fn draft_one_topk(
        &mut self,
        ctx: &MetalContext,
        widened: &[f32],
        token: u32,
        k: usize,
    ) -> Result<(Option<Vec<(u32, f32)>>, Vec<f32>, Option<f64>)> {
        if self.frspec.is_some() {
            // FRSpec: keep the dense path 100% intact (caller falls back).
            return Ok((None, Vec::new(), None));
        }
        ensure!(
            (1..=crate::blk_top::MAX_TOPK).contains(&k),
            "draft_one_topk: k={k} fora de 1..={}",
            crate::blk_top::MAX_TOPK
        );
        self.make_room(1)?;
        let pos = self.cache.len();
        ensure!(pos < self.cache.cap(), "FastMtp KV cache is full");
        self.draft0_widened.fill_f32(widened);
        self.draft_tokens[0].as_bytes_mut()[..4].copy_from_slice(&token.to_le_bytes());
        let rope = *self.rope_row(pos)?;
        self.rope_slots[MAX_MTP_DEPTH].fill_f32(&rope);

        self.ensure_draft_topk_scratch(k)?;
        let (scratch, out_vals, out_idxs) = {
            let (_, scratch, out_vals, out_idxs) = self
                .draft_topk_scratch
                .as_ref()
                .context("draft_one_topk: scratch ausente")?;
            (scratch.clone(), out_vals.clone(), out_idxs.clone())
        };
        let logits = self.logits.clone();
        let vocab = self.vocab;

        let gpu_s = autoreleasepool(|_| -> Result<Option<f64>> {
            let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            let plan = self.draft_plans[0].select_mut(pos);
            rec.replay_resolved(&plan.dispatches)?;
            rec.memory_barrier()?;
            crate::blk_top::topk_rows(
                &mut rec, &logits, &scratch, &out_vals, &out_idxs, vocab, 1, k,
            )?;
            rec.commit_and_wait()?;
            Ok(rec.gpu_seconds())
        })?;

        self.cache.set_len(pos + 1)?;
        let vals = out_vals.as_f32();
        let idxs = out_idxs.as_u32();
        let mut cands = Vec::with_capacity(k);
        for j in 0..k {
            cands.push((idxs[j], vals[j]));
        }
        Ok((Some(cands), self.hyper_a.as_f32().to_vec(), gpu_s))
    }

    /// Lazy top-k scratch for draft rows (same `(k, scratch, out_vals,
    /// out_idxs)` pattern as `VerifyState::topk_scratch`); shared by
    /// [`Self::draft_one_topk`] and [`Self::history_and_draft_one_topk`].
    fn ensure_draft_topk_scratch(&mut self, k: usize) -> Result<()> {
        let need_alloc = self
            .draft_topk_scratch
            .as_ref()
            .is_none_or(|(cached_k, _, _, _)| *cached_k != k);
        if need_alloc {
            let scratch = crate::blk_top::TopkScratch::new(&mut self.arena, 1, self.vocab, k)?;
            let out_vals = self.arena.alloc_f32(k)?;
            let out_idxs = self.arena.alloc(k, ElementType::U32)?;
            self.draft_topk_scratch = Some((k, scratch, out_vals, out_idxs));
        }
        Ok(())
    }

    /// S8e-2: fuse the `pending_mtp_hiddens` history rows and the first draft
    /// row into ONE command buffer on the non-greedy path (`T > 0`), removing
    /// the extra synchronous `flush_pending_mtp_history` command buffer that
    /// `draft_one_topk` alone would pay every step.
    ///
    /// Staging mirrors [`Self::history_and_draft_greedy_commit`]: history rows
    /// `0..h` at `pos = base_pos + i`, then the draft-0 row at
    /// `pos = base_pos + h`. The top-`k` reduction runs in the same CB after
    /// the draft plan, so the host reads back only `k * 8` bytes.
    ///
    /// Returns `Ok((None, Vec::new(), None))` when FRSpec pruning is active:
    /// `self.cache` and every buffer stay untouched and the caller must fall
    /// back to the dense path (`flush_pending_mtp_history` +
    /// [`Self::draft_one_logits`]).
    pub(in crate::spec) fn history_and_draft_one_topk(
        &mut self,
        ctx: &MetalContext,
        pending_hiddens: &[f32],
        pending_tokens: &[u32],
        widened: &[f32],
        token: u32,
        k: usize,
    ) -> Result<(Option<Vec<(u32, f32)>>, Vec<f32>, Option<f64>)> {
        if self.frspec.is_some() {
            // FRSpec: keep the dense path 100% intact (caller falls back).
            return Ok((None, Vec::new(), None));
        }
        let h = pending_tokens.len();
        ensure!(h <= MAX_MTP_DEPTH, "too many pending MTP history rows: {h}");
        ensure!(
            pending_hiddens.len() == h * MTP_WIDENED,
            "pending history hidden length mismatch"
        );
        ensure!(
            (1..=crate::blk_top::MAX_TOPK).contains(&k),
            "history_and_draft_one_topk: k={k} fora de 1..={}",
            crate::blk_top::MAX_TOPK
        );
        self.make_room(h + 1)?;
        let base_pos = self.cache.len();
        ensure!(
            base_pos + h + 1 <= self.cache.cap(),
            "FastMtp KV cache overflow ({base_pos} + {h} + 1 > {})",
            self.cache.cap()
        );

        // Stage inputs on host before encoding (zero allocs), exactly like
        // `history_and_draft_greedy_commit`.
        for i in 0..h {
            self.hist_widened[i].fill_f32(&pending_hiddens[i * MTP_WIDENED..(i + 1) * MTP_WIDENED]);
            self.hist_token[i].as_bytes_mut()[..4]
                .copy_from_slice(&pending_tokens[i].to_le_bytes());
            let rope = *self.rope_row(base_pos + i)?;
            self.rope_slots[i].fill_f32(&rope);
        }
        self.draft0_widened.fill_f32(widened);
        self.draft_tokens[0].as_bytes_mut()[..4].copy_from_slice(&token.to_le_bytes());
        let rope = *self.rope_row(base_pos + h)?;
        self.rope_slots[MAX_MTP_DEPTH].fill_f32(&rope);

        self.ensure_draft_topk_scratch(k)?;
        let (scratch, out_vals, out_idxs) = {
            let (_, scratch, out_vals, out_idxs) = self
                .draft_topk_scratch
                .as_ref()
                .context("history_and_draft_one_topk: scratch ausente")?;
            (scratch.clone(), out_vals.clone(), out_idxs.clone())
        };
        let logits = self.logits.clone();
        let vocab = self.vocab;

        let gpu_s = autoreleasepool(|_| -> Result<Option<f64>> {
            let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            for i in 0..h {
                if i > 0 {
                    rec.memory_barrier()?;
                }
                let plan = self.hist_plans[i].select_mut(base_pos + i);
                rec.replay_resolved(&plan.dispatches)?;
            }
            if h > 0 {
                rec.memory_barrier()?;
            }
            let plan = self.draft_plans[0].select_mut(base_pos + h);
            rec.replay_resolved(&plan.dispatches)?;
            rec.memory_barrier()?;
            crate::blk_top::topk_rows(
                &mut rec, &logits, &scratch, &out_vals, &out_idxs, vocab, 1, k,
            )?;
            rec.commit_and_wait()?;
            Ok(rec.gpu_seconds())
        })?;

        self.cache.set_len(base_pos + h + 1)?;
        let vals = out_vals.as_f32();
        let idxs = out_idxs.as_u32();
        let mut cands = Vec::with_capacity(k);
        for j in 0..k {
            cands.push((idxs[j], vals[j]));
        }
        Ok((Some(cands), self.hyper_a.as_f32().to_vec(), gpu_s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idxp_supports_pos0_plus1_fixed() {
        assert!(is_supported_idxp_patch(PosPatchKind::Pos0));
        assert!(is_supported_idxp_patch(PosPatchKind::Pos0Plus1));
        assert!(is_supported_idxp_patch(PosPatchKind::Pos0Plus1Fixed));
        assert!(!is_supported_idxp_patch(PosPatchKind::IndexPool));
        assert!(!is_supported_idxp_patch(PosPatchKind::IndexScore));
    }
}
