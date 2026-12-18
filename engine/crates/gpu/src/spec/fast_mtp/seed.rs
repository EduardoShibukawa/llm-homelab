//! V15 spec — semeadura do cache KV da MTP após o prefill (IDXm).
//!
//! - **Camada:** strategies (spec); continua o `impl FastMtp` de [`super`].
//! - **Responsabilidade:** `seed_history_rows`, `seed_history_batched` e os
//!   helpers `seed_row`/`dispatch_shifted_rms_norm_rows`.
//! - **Quem pode depender:** `spec::fast_mtp` e filhos (`draft`), via `pub(super)`.
//! - **Paridade:** `tests/idxg_long_mtp.rs`, `tests/v15_spec.rs`
//!   (cache bit-idêntico ao plano por linha).

use super::*;

fn seed_row(view: &BufView, row: usize, width: usize) -> BufView {
    let mut slice = view.clone();
    let esize = view.len_bytes() / view.elements().max(1);
    slice.rebind(view.offset() + row * width * esize, width, esize);
    slice
}

fn dispatch_shifted_rms_norm_rows(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    width: usize,
    rows: usize,
) -> Result<()> {
    let threads = (width / 4).min(PREPARE_THREADS_MAX).next_multiple_of(32);
    rec.dispatch(
        &PipelineKey::new(KERNEL_IDXM_MTP_RMS_NORM_ROWS),
        &[
            (x.buffer(), x.offset()),
            (weight.buffer(), weight.offset),
            (y.buffer(), y.offset()),
        ],
        &[width as u32, threads as u32, MTP_RMS_NORM_EPS.to_bits()],
        3,
        DispatchShape::linear(rows, threads),
    )
}

impl FastMtp {
    /// IDXm: [`Self::update_history_batch`] em grupos de `MTP_SEED_SLOTS`
    /// linhas por command buffer, com o mesmo plano por linha. Exige que o
    /// lote caiba no cache sem descarte.
    pub(super) fn seed_history_rows(
        &mut self,
        ctx: &MetalContext,
        widened_rows: &[f32],
        tokens: &[u32],
    ) -> Result<Option<f64>> {
        ensure!(
            self.cache.len() + tokens.len() <= self.cache.cap(),
            "FastMtp seed: {} + {} linhas passam do cap {}",
            self.cache.len(),
            tokens.len(),
            self.cache.cap()
        );
        let mut total_gpu_s = 0.0f64;
        let mut have_gpu = false;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(MTP_SEED_SLOTS);
            let base_pos = self.cache.len();
            for i in 0..chunk {
                let row = offset + i;
                self.seed_widened[i]
                    .fill_f32(&widened_rows[row * MTP_WIDENED..(row + 1) * MTP_WIDENED]);
                self.seed_token[i].as_bytes_mut()[..4].copy_from_slice(&tokens[row].to_le_bytes());
                let rope = *self.rope_row(base_pos + i)?;
                self.seed_rope[i].fill_f32(&rope);
            }
            let gpu_s = autoreleasepool(|_| -> Result<Option<f64>> {
                let mut rec = Recorder::new_concurrent(ctx, &self.pipelines);
                rec.set_unretained_references(true);
                rec.begin_step()?;
                for i in 0..chunk {
                    if i > 0 {
                        rec.memory_barrier()?;
                    }
                    let plan = self.seed_plans[i].select_mut(base_pos + i);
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

    /// IDXm: batched prefill seed of the MTP KV cache, `MTP_SEED_BATCH_ROWS`
    /// rows per command buffer. Each batch is captured stage by stage and
    /// scheduled with `schedule_concurrent` (per-row stages have no mutual
    /// dependencies); stages are separated by full memory barriers because
    /// the scheduler tracks hazards by exact `(buffer, offset)` and the
    /// batched and per-row stages use different views of the same buffers.
    pub(super) fn seed_history_batched(
        &mut self,
        ctx: &MetalContext,
        widened_rows: &[f32],
        tokens: &[u32],
    ) -> Result<Option<f64>> {
        ensure!(
            self.cache.len() + tokens.len() <= self.cache.cap(),
            "FastMtp seed: {} + {} linhas passam do cap {}",
            self.cache.len(),
            tokens.len(),
            self.cache.cap()
        );
        let kv = QSA_KV_HEADS * QSA_HEAD_DIM;
        let mut total_gpu_s = 0.0f64;
        let mut have_gpu = false;
        let mut offset = 0usize;
        let mut rope_rows: Vec<f32> = Vec::with_capacity(self.seed_batch.rows * QSA_ROTARY_DIM);
        while offset < tokens.len() {
            let n = (tokens.len() - offset).min(self.seed_batch.rows);
            let base_pos = self.cache.len();
            rope_rows.clear();
            for i in 0..n {
                rope_rows.extend_from_slice(self.rope_row(base_pos + i)?);
            }
            let Self {
                pipelines,
                cache,
                seed_batch: sb,
                ..
            } = self;
            let widened = sub_f32(&sb.widened, n * MTP_WIDENED)?;
            let mut widened_fill = widened.clone();
            widened_fill.fill_f32(&widened_rows[offset * MTP_WIDENED..(offset + n) * MTP_WIDENED]);
            let mut tok = sub_f32(&sb.tokens, n)?;
            {
                let dst = tok.as_bytes_mut();
                for (i, &id) in tokens[offset..offset + n].iter().enumerate() {
                    dst[i * 4..(i + 1) * 4].copy_from_slice(&id.to_le_bytes());
                }
            }
            let mut rope = sub_f32(&sb.rope, n * QSA_ROTARY_DIM)?;
            rope.fill_f32(&rope_rows);
            let embedded = sub_f32(&sb.embedded, n * MTP_HIDDEN)?;
            let hidden_norm = sub_f32(&sb.hidden_norm, n * MTP_WIDENED)?;
            let embedding_norm = sub_f32(&sb.embedding_norm, n * MTP_HIDDEN)?;
            let hidden_proj = sub_f32(&sb.hidden_proj, n * MTP_WIDENED)?;
            let embedding_proj = sub_f32(&sb.embedding_proj, n * MTP_HIDDEN)?;
            let embedding_tile = sub_f32(&sb.embedding_tile, n * MTP_WIDENED)?;
            let hyper = sub_f32(&sb.hyper, n * MTP_WIDENED)?;
            let mixed = sub_f32(&sb.mixed, n * MTP_HIDDEN)?;
            let k_raw = sub_f32(&sb.k_raw, n * kv)?;
            let k_normed = sub_f32(&sb.k_normed, n * kv)?;
            let k_post = sub_f32(&sb.k_post, n * kv)?;
            let v = sub_f32(&sb.v, n * kv)?;

            let mut stages: Vec<ScheduledPlan> = Vec::with_capacity(7);
            {
                let mut cap = Recorder::new_capture(ctx, pipelines);
                cap.begin_step()?;
                // 1. embed + shifted norm of the widened hidden rows.
                k_elem::embed_rows(
                    &mut cap,
                    &sb.embed_weight,
                    &sb.embed_scales,
                    &sb.embed_biases,
                    &tok,
                    &embedded,
                    MTP_HIDDEN,
                )?;
                dispatch_shifted_rms_norm_rows(
                    &mut cap,
                    &widened,
                    &sb.pre_fc_norm_hidden,
                    &hidden_norm,
                    MTP_WIDENED,
                    n,
                )?;
                stages.push(schedule_concurrent(cap.take_captured()));
                // 2. embedding norm + fc_hidden (Steel, rows = streams * n: the
                //    single-row path already runs Steel at rows = streams).
                dispatch_shifted_rms_norm_rows(
                    &mut cap,
                    &embedded,
                    &sb.pre_fc_norm_embedding,
                    &embedding_norm,
                    MTP_HIDDEN,
                    n,
                )?;
                crate::k_dense::steel(
                    &mut cap,
                    &hidden_norm,
                    &sb.fc_hidden,
                    &hidden_proj,
                    n * MTP_STREAMS,
                    0,
                    0,
                )?;
                stages.push(schedule_concurrent(cap.take_captured()));
                // 3. fc_embedding per row (GEMV at M=1, as in the plan).
                for r in 0..n {
                    crate::k_dense::matmul(
                        &mut cap,
                        &seed_row(&embedding_norm, r, MTP_HIDDEN),
                        &sb.fc_embedding,
                        &seed_row(&embedding_proj, r, MTP_HIDDEN),
                        1,
                    )?;
                }
                stages.push(schedule_concurrent(cap.take_captured()));
                // 4. tile + broadcast add.
                k_elem::tile_embed(
                    &mut cap,
                    &embedding_proj,
                    &embedding_tile,
                    MTP_HIDDEN,
                    MTP_STREAMS,
                )?;
                k_elem::add_rp(&mut cap, &hidden_proj, &embedding_tile, &hyper)?;
                stages.push(schedule_concurrent(cap.take_captured()));
                // 5. attention HC read per row (own workspace per row).
                for r in 0..n {
                    sb.attn_hc.read_mixed_only(
                        &mut cap,
                        &seed_row(&hyper, r, MTP_WIDENED),
                        &sb.hc_ws[r],
                        &seed_row(&mixed, r, MTP_HIDDEN),
                        1,
                    )?;
                }
                stages.push(schedule_concurrent(cap.take_captured()));
                // 6. k/v projections per row (qmv).
                for r in 0..n {
                    let m = seed_row(&mixed, r, MTP_HIDDEN);
                    qmv(&mut cap, &sb.k_proj, &m, &seed_row(&k_raw, r, kv))?;
                    qmv(&mut cap, &sb.v_proj, &m, &seed_row(&v, r, kv))?;
                }
                stages.push(schedule_concurrent(cap.take_captured()));
                // 7. k norm + RoPE + append (row-wise kernels).
                rms_norm_row(
                    &mut cap,
                    &k_raw,
                    Some(&sb.k_norm),
                    &k_normed,
                    HEAD_DIM,
                    MTP_RMS_NORM_EPS,
                )?;
                rope_partial(&mut cap, &k_normed, &k_post, &rope, QSA_KV_HEADS)?;
                cache.append(&mut cap, &k_post, &v, n)?;
                stages.push(schedule_concurrent(cap.take_captured()));
            }
            let gpu_s = autoreleasepool(|_| -> Result<Option<f64>> {
                let mut rec = Recorder::new_concurrent(ctx, pipelines);
                rec.set_unretained_references(true);
                rec.begin_step()?;
                for (i, stage) in stages.iter().enumerate() {
                    if i > 0 {
                        rec.memory_barrier()?;
                    }
                    rec.replay_resolved(&stage.dispatches)?;
                }
                rec.commit_and_wait()?;
                Ok(rec.gpu_seconds())
            })?;
            if let Some(s) = gpu_s {
                total_gpu_s += s;
                have_gpu = true;
            }
            ensure!(
                self.cache.len() == base_pos + n,
                "FastMtp seed: cache len {} != {}",
                self.cache.len(),
                base_pos + n
            );
            offset += n;
        }
        Ok(have_gpu.then_some(total_gpu_s))
    }
}
