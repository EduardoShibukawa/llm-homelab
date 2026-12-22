//! V14 verify — execução, verify encadeado (IDXo), rollback e perfis.
//!
//! - **Camada:** strategies (verify); continua o `impl VerifyState` de
//!   [`super`] (filho, para ler os campos privados sem mudar visibilidade).
//! - **Responsabilidade:** `execute*`, `execute_chained`,
//!   `restore_gdn_and_ple`, `last_*`, `ablation_profile`, `profile_kernels`.
//! - **Quem pode depender:** `metal_engine` (runtime) via `crate::verify`.
//! - **Paridade:** `tests/v14_verify.rs`, `tests/idxj_verify_identity.rs`,
//!   `tests/idxo_decode_paired.rs`.

use super::*;

impl VerifyState {
    /// Execute one speculative verification pass for `tokens` (`r ∈ {2, 3, 4}`) at `pos0`.
    pub fn execute(
        &mut self,
        ctx: &MetalContext,
        tokens: &[u32],
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        ple_embedding_values: Option<&[f32]>,
    ) -> Result<VerifyResult> {
        self.execute_with_logits_copy(
            ctx,
            tokens,
            pos0,
            rope_cache,
            ple_embedding_values,
            crate::verify::CopyLogits::Yes,
        )
    }

    /// Execute one speculative verification pass, optionally skipping the
    /// `[r * vocab]` host logits copy when the caller only needs GPU argmax
    /// tokens (V15 greedy fast path, bit-identical argmax).
    pub fn execute_with_logits_copy(
        &mut self,
        ctx: &MetalContext,
        tokens: &[u32],
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        ple_embedding_values: Option<&[f32]>,
        copy_logits: crate::verify::CopyLogits,
    ) -> Result<VerifyResult> {
        let mut provide = || Ok((tokens.to_vec(), ple_embedding_values.map(<[f32]>::to_vec)));
        Ok(self
            .execute_encode_first(
                ctx,
                tokens.len(),
                pos0,
                rope_cache,
                copy_logits,
                &mut provide,
            )?
            .0)
    }

    /// IDXi: encode the width-`rows` verify plan first, then ask `inputs` for
    /// the tokens and PLE rows, write them, and commit.
    ///
    /// Encoding never reads buffer contents, so the speculative loop uses this
    /// to encode verify while the MTP draft command buffer is still running
    /// (`inputs` waits for the draft). The executed command buffer and every
    /// input byte are the same as with [`Self::execute_with_logits_copy`].
    /// Returns the result and the tokens `inputs` produced.
    pub fn execute_encode_first(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        copy_logits: crate::verify::CopyLogits,
        inputs: &mut dyn FnMut() -> Result<(Vec<u32>, Option<Vec<f32>>)>,
    ) -> Result<(VerifyResult, Vec<u32>)> {
        self.execute_encode_first_opts(
            ctx,
            rows,
            pos0,
            rope_cache,
            copy_logits,
            crate::verify::KeepSlot0::Yes,
            inputs,
        )
    }

    /// [`Self::execute_encode_first`] with IDXj `keep_slot0`: `false` skips
    /// the GDN recurrent checkpoint of slot 0 (pre-verify state), valid when
    /// the caller will commit at least one row. Every other byte is the same.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_encode_first_opts(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        copy_logits: crate::verify::CopyLogits,
        keep_slot0: crate::verify::KeepSlot0,
        inputs: &mut dyn FnMut() -> Result<(Vec<u32>, Option<Vec<f32>>)>,
    ) -> Result<(VerifyResult, Vec<u32>)> {
        ensure!(
            (MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {MIN_VERIFY_ROWS}..={MAX_VERIFY_ROWS}, got {rows}"
        );
        ensure!(
            pos0 + rows <= rope_cache.len(),
            "verify position {pos0} + {rows} exceeds RoPE table {}",
            rope_cache.len()
        );

        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plans_2pass[plan_idx]
        } else {
            &mut self.plans_1pass[plan_idx]
        };
        plan.patch_position(pos0);
        let keep = keep_slot0.as_u32();
        for (idx, name) in plan.kernel_names.iter().enumerate() {
            if name == KERNEL_GDN_RECURRENCE_CKPT || name == KERNEL_GDN_RECURRENCE_NORM_GATE {
                plan.dispatches[idx].params[2] = keep;
            }
        }
        self.last_keep_slot0 = keep_slot0.keep();
        let plan = &*plan;
        let topk_k = copy_logits.topk();
        if let Some(k) = topk_k {
            ensure!(
                (1..=crate::blk_top::MAX_TOPK).contains(&k),
                "verify top-k requires k in 1..={}, got {k}",
                crate::blk_top::MAX_TOPK
            );
            let need_alloc = self
                .topk_scratch
                .as_ref()
                .is_none_or(|(cached_k, _, _, _)| *cached_k != k);
            if need_alloc {
                let scratch = crate::blk_top::TopkScratch::new(
                    &mut self.arena,
                    MAX_VERIFY_ROWS,
                    self.vocab_size,
                    k,
                )?;
                let out_vals = self.arena.alloc_f32(MAX_VERIFY_ROWS * k)?;
                let out_idxs = self.arena.alloc(MAX_VERIFY_ROWS * k, ElementType::U32)?;
                self.topk_scratch = Some((k, scratch, out_vals, out_idxs));
            }
        }
        let tokens_buf = &mut self.tokens;
        let rope_buf = &mut self.rope_tables;
        let ple_buf = &mut self.ple_embedding;
        let top_logits_buf = &self.top_logits;
        let topk_scratch_ref = self.topk_scratch.as_ref();
        let vocab_size = self.vocab_size;
        let pipelines = &self.pipelines;

        let (stats, gpu_seconds, tokens) = autoreleasepool(|_| -> Result<_> {
            let encode_started = Instant::now();
            let mut rec = Recorder::new_concurrent(ctx, pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            rec.replay_resolved(&plan.dispatches)?;
            if let (Some(k), Some((_, scratch, out_vals, out_idxs))) = (topk_k, topk_scratch_ref) {
                let top_logits_v = sub_f32(top_logits_buf, rows * vocab_size)?;
                let out_vals_v = sub_f32(out_vals, rows * k)?;
                let mut out_idxs_v = out_idxs.clone();
                out_idxs_v.rebind(out_idxs.offset(), rows * k, 4);
                rec.memory_barrier()?;
                crate::blk_top::topk_rows(
                    &mut rec,
                    &top_logits_v,
                    scratch,
                    &out_vals_v,
                    &out_idxs_v,
                    vocab_size,
                    rows,
                    k,
                )?;
            }
            host_prof::add_since(host_prof::VF_ENCODE, encode_started);

            let (tokens, ple_embedding_values) = inputs()?;
            let inputs_started = Instant::now();
            ensure!(
                tokens.len() == rows,
                "verify inputs produced {} tokens, expected {rows}",
                tokens.len()
            );
            // Write host inputs (tokens, RoPE tables, PLE gathered rows).
            {
                let dst = tokens_buf.as_bytes_mut();
                for (i, &tok) in tokens.iter().enumerate() {
                    dst[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
                }
            }
            {
                let dst = rope_buf.as_f32_mut();
                for r in 0..rows {
                    dst[r * QSA_ROTARY_DIM..(r + 1) * QSA_ROTARY_DIM]
                        .copy_from_slice(&rope_cache[pos0 + r]);
                }
            }
            if let Some(emb) = ple_embedding_values.as_deref() {
                ensure!(
                    emb.len() == rows * PLE_EMBED_DIM,
                    "verify PLE embedding has {} values, expected {}",
                    emb.len(),
                    rows * PLE_EMBED_DIM
                );
                ple_buf.as_f32_mut()[..emb.len()].copy_from_slice(emb);
            }
            host_prof::add_since(host_prof::VF_INPUTS, inputs_started);

            let wait_started = Instant::now();
            rec.commit_and_wait()?;
            host_prof::add_since(host_prof::VF_COMMIT_WAIT, wait_started);
            if let Some(gpu) = rec.gpu_seconds() {
                host_prof::add_ns(host_prof::VF_GPU, (gpu * 1e9) as u64);
            }
            let stats = rec.stats();
            ensure!(
                stats.command_buffers == 1,
                "verify used {} command buffers instead of one",
                stats.command_buffers
            );
            Ok((stats, rec.gpu_seconds(), tokens))
        })?;

        self.last_rows = rows;
        let readback_started = Instant::now();
        let logits = if copy_logits.yes() {
            self.top_logits.as_f32()[..rows * self.vocab_size].to_vec()
        } else {
            Vec::new()
        };
        let topk = if let (Some(k), Some((_, _, out_vals, out_idxs))) =
            (topk_k, self.topk_scratch.as_ref())
        {
            let vals = out_vals.as_f32();
            let idxs_bytes = out_idxs.as_bytes();
            let mut rows_out = Vec::with_capacity(rows);
            for r in 0..rows {
                let base = r * k;
                let mut row_cands = Vec::with_capacity(k);
                for j in 0..k {
                    let off = (base + j) * 4;
                    let id = u32::from_le_bytes([
                        idxs_bytes[off],
                        idxs_bytes[off + 1],
                        idxs_bytes[off + 2],
                        idxs_bytes[off + 3],
                    ]);
                    row_cands.push((id, vals[base + j]));
                }
                rows_out.push(row_cands);
            }
            rows_out
        } else {
            Vec::new()
        };
        let argmax_tokens: Vec<u32> = self.top_tokens.as_bytes()[..rows * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let argmax_vals = self.top_max_vals.as_f32()[..rows].to_vec();
        let pre_mixer_hidden = self.hyper.as_f32()[..rows * PLE_FLAT].to_vec();
        host_prof::add_since(host_prof::VF_READBACK, readback_started);

        Ok((
            VerifyResult {
                logits,
                topk,
                argmax_tokens,
                argmax_vals,
                pre_mixer_hidden,
                rows,
                gpu_seconds,
                stats,
            },
            tokens,
        ))
    }

    /// IDXo: whether chained plans exist (built unless `LLMH_IDXO_CHAIN=0`).
    pub fn has_chained_plans(&self) -> bool {
        !self.gated_1pass.is_empty()
    }

    /// IDXo: chained verify. Writes row 0 (`last`) and the RoPE rows, encodes
    /// a GPU copy of the `rows - 1` draft tokens (`draft_srcs`, one u32 each)
    /// into rows `1..`, the PLE-independent prefix of the plan, a wait for
    /// `event >= value` and the PLE-gated suffix, and commits at once, so the
    /// GPU starts the verify right after the draft without a host round
    /// trip. Then `inputs` (waits for the draft, gathers the PLE rows) runs,
    /// the PLE rows are written and `event` is signaled.
    ///
    /// Every kernel reads the same bytes as in [`Self::execute_encode_first_opts`],
    /// so the result is bit-identical. If `inputs` fails (or its tokens do not
    /// match), the event is still signaled (the command buffer must not hang)
    /// and an error is returned: the verify then ran with stale PLE rows and
    /// the engine state is invalid until the next prefill/reset.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_chained(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        rope_cache: &[[f32; QSA_ROTARY_DIM]],
        keep_slot0: crate::verify::KeepSlot0,
        last: u32,
        draft_srcs: &[(
            &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
            usize,
        )],
        event: &backend::SharedEvent,
        value: u64,
        inputs: &mut dyn FnMut() -> Result<(Vec<u32>, Option<Vec<f32>>)>,
    ) -> Result<(VerifyResult, Vec<u32>)> {
        ensure!(
            (MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows),
            "verify requires r in {MIN_VERIFY_ROWS}..={MAX_VERIFY_ROWS}, got {rows}"
        );
        ensure!(
            pos0 + rows <= rope_cache.len(),
            "verify position {pos0} + {rows} exceeds RoPE table {}",
            rope_cache.len()
        );
        ensure!(
            self.has_chained_plans(),
            "IDXo chained verify plans were not built"
        );
        ensure!(
            draft_srcs.len() == rows - 1,
            "chained verify needs {} draft token buffers, got {}",
            rows - 1,
            draft_srcs.len()
        );

        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let (plan, split) = if two_pass {
            &mut self.gated_2pass[plan_idx]
        } else {
            &mut self.gated_1pass[plan_idx]
        };
        let split = *split;
        plan.patch_position(pos0);
        let keep = keep_slot0.as_u32();
        for (idx, name) in plan.kernel_names.iter().enumerate() {
            if name == KERNEL_GDN_RECURRENCE_CKPT || name == KERNEL_GDN_RECURRENCE_NORM_GATE {
                plan.dispatches[idx].params[2] = keep;
            }
        }
        self.last_keep_slot0 = keep_slot0.keep();
        let plan = &*plan;

        // Host inputs known before the draft ends: row 0 and RoPE rows.
        self.tokens.as_bytes_mut()[..4].copy_from_slice(&last.to_le_bytes());
        {
            let dst = self.rope_tables.as_f32_mut();
            for r in 0..rows {
                dst[r * QSA_ROTARY_DIM..(r + 1) * QSA_ROTARY_DIM]
                    .copy_from_slice(&rope_cache[pos0 + r]);
            }
        }
        let tokens_buf = &self.tokens;
        let ple_buf = &mut self.ple_embedding;
        let pipelines = &self.pipelines;

        struct SignalOnDrop<'e>(&'e backend::SharedEvent, u64);
        impl Drop for SignalOnDrop<'_> {
            fn drop(&mut self) {
                if self.0.value() < self.1 {
                    self.0.signal(self.1);
                }
            }
        }

        let (stats, gpu_seconds, tokens) = autoreleasepool(|_| -> Result<_> {
            let encode_started = Instant::now();
            let mut rec = Recorder::new_concurrent(ctx, pipelines);
            rec.set_unretained_references(true);
            rec.begin_step()?;
            let d = |i: usize| draft_srcs[i.min(draft_srcs.len() - 1)];
            let (d1, d2, d3) = (d(0), d(1), d(2));
            rec.dispatch(
                &PipelineKey::new(KERNEL_IDXO_COPY_TOKENS),
                &[
                    (tokens_buf.buffer(), tokens_buf.offset()),
                    (d1.0, d1.1),
                    (d2.0, d2.1),
                    (d3.0, d3.1),
                ],
                &[(rows - 1) as u32],
                4,
                DispatchShape::linear(1, 32),
            )?;
            rec.memory_barrier()?;
            let needs_ple_wait = split < plan.dispatches.len();
            rec.replay_resolved(&plan.dispatches[..split])?;
            if needs_ple_wait {
                rec.encode_wait_event(event, value)?;
                rec.replay_resolved(&plan.dispatches[split..])?;
            }
            // When `needs_ple_wait` is true, the command buffer is on the GPU
            // waiting for `value`: every exit path must signal it.
            let guard = needs_ple_wait.then_some(SignalOnDrop(event, value));
            rec.commit()?;
            host_prof::add_since(host_prof::VF_ENCODE, encode_started);

            let produced = inputs().and_then(|(tokens, values)| {
                ensure!(
                    tokens.len() == rows && tokens[0] == last,
                    "chained verify inputs produced {:?}, expected {rows} tokens starting with {last}",
                    tokens
                );
                Ok((tokens, values))
            });
            let (tokens, ple_embedding_values) = match produced {
                Ok(v) => v,
                Err(e) => {
                    drop(guard);
                    let _ = rec.wait_committed();
                    return Err(e.context(
                        "IDXo chained verify aborted after commit; engine state needs reset",
                    ));
                }
            };
            let inputs_started = Instant::now();
            if needs_ple_wait {
                if let Some(emb) = ple_embedding_values.as_deref() {
                    if emb.len() != rows * PLE_EMBED_DIM {
                        drop(guard);
                        let _ = rec.wait_committed();
                        anyhow::bail!(
                            "verify PLE embedding has {} values, expected {} (chained verify aborted; engine state needs reset)",
                            emb.len(),
                            rows * PLE_EMBED_DIM
                        );
                    }
                    ple_buf.as_f32_mut()[..emb.len()].copy_from_slice(emb);
                }
                event.signal(value);
            }
            drop(guard);
            host_prof::add_since(host_prof::VF_INPUTS, inputs_started);

            let wait_started = Instant::now();
            rec.wait_committed()?;
            host_prof::add_since(host_prof::VF_COMMIT_WAIT, wait_started);
            if let Some(gpu) = rec.gpu_seconds() {
                host_prof::add_ns(host_prof::VF_GPU, (gpu * 1e9) as u64);
            }
            let stats = rec.stats();
            ensure!(
                stats.command_buffers == 1,
                "verify used {} command buffers instead of one",
                stats.command_buffers
            );
            // The GPU-copied draft tokens must be the ones the host read.
            let gpu_tokens = &tokens_buf.as_bytes()[..rows * 4];
            for (i, &tok) in tokens.iter().enumerate() {
                ensure!(
                    gpu_tokens[i * 4..(i + 1) * 4] == tok.to_le_bytes(),
                    "IDXo chained verify: GPU token row {i} differs from host token {tok}"
                );
            }
            Ok((stats, rec.gpu_seconds(), tokens))
        })?;

        self.last_rows = rows;
        let readback_started = Instant::now();
        let argmax_tokens: Vec<u32> = self.top_tokens.as_bytes()[..rows * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let argmax_vals = self.top_max_vals.as_f32()[..rows].to_vec();
        let pre_mixer_hidden = self.hyper.as_f32()[..rows * PLE_FLAT].to_vec();
        host_prof::add_since(host_prof::VF_READBACK, readback_started);

        Ok((
            VerifyResult {
                logits: Vec::new(),
                topk: Vec::new(),
                argmax_tokens,
                argmax_vals,
                pre_mixer_hidden,
                rows,
                gpu_seconds,
                stats,
            },
            tokens,
        ))
    }

    /// Restore all 30 GDN layers' `(conv, rec)` states from checkpoint slot `n_accept`
    /// (`0 <= n_accept < rows`) on the GPU in one concurrent command buffer.
    pub fn restore_gdn_and_ple(
        &mut self,
        ctx: &MetalContext,
        n_accept: usize,
        gdn_states: &[&GdnStateGpu],
        ple_conv_state: Option<&mut BufView>,
        defer: bool,
    ) -> Result<Option<backend::recorder::InFlightCommandBuffer>> {
        ensure!(
            n_accept < self.last_rows,
            "restore_gdn_and_ple called with n_accept={n_accept} >= rows={}",
            self.last_rows
        );
        ensure!(
            n_accept > 0 || self.last_keep_slot0,
            "restore to slot 0 after a verify that skipped the slot-0 checkpoint"
        );
        ensure!(
            gdn_states.len() == self.gdn_ckpts.len(),
            "GDN layer count mismatch: {} vs {}",
            gdn_states.len(),
            self.gdn_ckpts.len()
        );
        let started = Instant::now();
        let key = PipelineKey::new(KERNEL_GDN_RESTORE);
        let total4 = GDN_CHECKPOINT_LEN / 4;
        let shape = DispatchShape::linear(total4.div_ceil(256), 256);

        let in_flight = autoreleasepool(
            |_| -> Result<Option<backend::recorder::InFlightCommandBuffer>> {
                let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
                rec.set_unretained_references(true);
                rec.begin_step()?;
                for ((_, ckpt), state) in self.gdn_ckpts.iter().zip(gdn_states.iter()) {
                    rec.dispatch(
                        &key,
                        &[
                            (ckpt.buffer(), ckpt.offset()),
                            (state.conv.buffer(), state.conv.offset()),
                            (state.rec.buffer(), state.rec.offset()),
                        ],
                        &[n_accept as u32, GDN_CHECKPOINT_LEN as u32],
                        3,
                        shape,
                    )?;
                }
                // IDXk: `defer` leaves the buffer in flight; the single queue orders
                // it before the next trunk command buffer (caller settles host reads).
                if defer {
                    return Ok(Some(rec.commit_in_flight()?));
                }
                rec.commit_and_wait()?;
                Ok(None)
            },
        )?;

        if let (Some(dst), Some(ckpt)) = (ple_conv_state, self.ple_conv_ckpt.as_ref()) {
            let elems = PLE_CONV_STATE_LEN * PLE_FLAT;
            let src = &ckpt.as_f32()[n_accept * elems..(n_accept + 1) * elems];
            dst.as_f32_mut().copy_from_slice(src);
        }

        let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
        self.last_rollback_ms = Some(elapsed_ms);
        Ok(in_flight)
    }

    pub fn last_rollback_ms(&self) -> Option<f64> {
        self.last_rollback_ms
    }

    /// Read back the routed expert indices (`[rows * TOP_K]` per layer) from the
    /// latest `verify()` pass (used to measure `U(r)` with zero runtime overhead).
    pub fn last_routed_experts(&self) -> Result<Vec<Vec<u32>>> {
        ensure!(
            self.last_rows >= MIN_VERIFY_ROWS,
            "no verify pass recorded yet"
        );
        let pairs = self.last_rows * TOP_K;
        let mut out = Vec::with_capacity(self.moe_idx_asc.len());
        for view in &self.moe_idx_asc {
            let ids: Vec<u32> = view.as_bytes()[..pairs * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            out.push(ids);
        }
        Ok(out)
    }

    /// IDXj diagnostic: critical-path ablation profile of the verify plan.
    pub fn ablation_profile(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
        reps: usize,
    ) -> Result<(f64, Vec<(String, usize, f64)>)> {
        ensure!(
            (MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows),
            "bad rows {rows}"
        );
        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plans_2pass[plan_idx]
        } else {
            &mut self.plans_1pass[plan_idx]
        };
        plan.patch_position(pos0);
        plan::ablation_profile(ctx, &self.pipelines, plan, reps)
    }

    /// Profile every kernel in the verify plan for `rows` at `pos0` using GPU timestamps.
    /// Returns `(kernel_name, dispatch_count, total_gpu_us)` sorted descending.
    pub fn profile_kernels(
        &mut self,
        ctx: &MetalContext,
        rows: usize,
        pos0: usize,
    ) -> Result<Vec<(String, usize, f64)>> {
        ensure!(
            (MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows),
            "verify profile requires r in {MIN_VERIFY_ROWS}..={MAX_VERIFY_ROWS}, got {rows}"
        );
        let plan_idx = rows - MIN_VERIFY_ROWS;
        let two_pass = pos0 + rows >= k_attn::SDPA_2PASS_MIN_KEYS;
        let plan = if two_pass {
            &mut self.plans_2pass[plan_idx]
        } else {
            &mut self.plans_1pass[plan_idx]
        };
        plan.patch_position(pos0);

        let mut grouped: std::collections::HashMap<String, Vec<usize>> =
            std::collections::HashMap::new();
        for (idx, name) in plan.kernel_names.iter().enumerate() {
            // IDXj: `LLMH_PROFILE_BY_SHAPE=1` splits each kernel by its params.
            let key = if plan::profile_by_shape() {
                format!("{name}{:?}", plan.dispatches[idx].params)
            } else {
                name.clone()
            };
            grouped.entry(key).or_default().push(idx);
        }

        let mut results = Vec::with_capacity(grouped.len());
        let mut rec = Recorder::new(ctx, &self.pipelines);
        for (name, indices) in grouped {
            let subset: Vec<backend::recorder::ResolvedDispatch> = indices
                .iter()
                .map(|&i| {
                    let mut d = plan.dispatches[i].clone();
                    d.barrier_before = false;
                    d
                })
                .collect();
            rec.begin_step()?;
            rec.replay_resolved(&subset)?;
            rec.commit_and_wait()?;
            let mut samples = [0.0f64; 3];
            for s in &mut samples {
                rec.begin_step()?;
                rec.replay_resolved(&subset)?;
                rec.commit_and_wait()?;
                *s = rec.gpu_seconds().unwrap_or(0.0) * 1e6;
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            results.push((name, indices.len(), samples[1]));
        }
        results.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(results)
    }
}
