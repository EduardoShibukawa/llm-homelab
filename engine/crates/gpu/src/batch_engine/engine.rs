//! Row-batched 40-layer decode engine (`BatchEngine`): the combined forward
//! pass, argmax/logits steps, and speculative verify/rollback. Split out of the
//! former flat `batch_engine.rs` (slice R5b, mechanical move).

use super::*;
use crate::verify::kernels::{dispatch_hc_read_sgm_m8, hc_sgm_enabled};

/// One GPU blit copy: `(source, source_offset, destination, destination_offset, size_bytes)`.
type BlitCopy<'a> = (
    &'a ProtocolObject<dyn MTLBuffer>,
    usize,
    &'a ProtocolObject<dyn MTLBuffer>,
    usize,
    usize,
);

fn slice_f32(view: &BufView, start: usize, elements: usize) -> Result<BufView> {
    ensure!(
        start
            .checked_add(elements)
            .is_some_and(|end| end <= view.elements()),
        "batch slice out of bounds: {start} + {elements} > {}",
        view.elements()
    );
    let mut out = view.clone();
    out.rebind(view.offset() + start * 4, elements, 4);
    Ok(out)
}

fn fill_u32(view: &mut BufView, vals: &[u32]) -> Result<()> {
    ensure!(view.elements() >= vals.len(), "batch fill_u32 overflow");
    let bytes = view.as_bytes_mut();
    for (i, &v) in vals.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// Build greedy adjacent same-slot pairs `[row0, row1]` (`u32::MAX` for singletons)
/// for `k_batch_sdpa_split_1_gqa_r2`. Returns `n_pairs`.
fn fill_sdpa_pairs(view: &mut BufView, slot_ids_exp: &[u32]) -> Result<usize> {
    let mut pairs = [0u32; MAX_BATCH_DECODE_ROWS * 2];
    let mut n = 0usize;
    let mut i = 0usize;
    while i < slot_ids_exp.len() {
        pairs[2 * n] = i as u32;
        if i + 1 < slot_ids_exp.len() && slot_ids_exp[i] == slot_ids_exp[i + 1] {
            pairs[2 * n + 1] = (i + 1) as u32;
            i += 2;
        } else {
            pairs[2 * n + 1] = u32::MAX;
            i += 1;
        }
        n += 1;
    }
    fill_u32(view, &pairs[..n * 2])?;
    Ok(n)
}

fn batch_concurrent_enabled() -> bool {
    match std::env::var("LLMH_BATCH_CONCURRENT")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "false" | "off" | "no") => false,
        _ => true,
    }
}

fn rope_inv_freqs() -> &'static [f64; QSA_ROTARY_DIM / 2] {
    static FREQS: std::sync::OnceLock<[f64; QSA_ROTARY_DIM / 2]> = std::sync::OnceLock::new();
    FREQS.get_or_init(|| {
        let half = QSA_ROTARY_DIM / 2;
        let mut out = [0.0f64; QSA_ROTARY_DIM / 2];
        for f in 0..half {
            let exp = (f as f64) / (half as f64);
            out[f] = (ROPE_THETA as f64).powf(-exp);
        }
        out
    })
}

fn fill_rope_tables(view: &mut BufView, positions: &[u32]) -> Result<()> {
    let half = QSA_ROTARY_DIM / 2;
    ensure!(
        view.elements() >= positions.len() * QSA_ROTARY_DIM,
        "rope table overflow"
    );
    let freqs = rope_inv_freqs();
    let out = view.as_f32_mut();
    for (row, &pos) in positions.iter().enumerate() {
        let base = row * QSA_ROTARY_DIM;
        let p = pos as f64;
        for f in 0..half {
            let angle = p * freqs[f];
            out[base + f] = angle.cos() as f32;
            out[base + half + f] = angle.sin() as f32;
        }
    }
    Ok(())
}

struct BatchLayerWeights {
    attn_hc: VerifyHcWeights,
    mlp_hc: VerifyHcWeights,
    gdn: Option<VerifyGdnWeights>,
    qsa: Option<VerifyQsaWeights>,
    ple: Option<VerifyPleWeights>,
    moe: VerifyMoeWeights,
}

/// Cumulative sub-stage timings for `step_spec_verify_packed_custom_drafts_with_ple`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchVerifyTiming {
    pub waves: usize,
    pub ple_s: f64,
    pub gpu_step_s: f64,
    pub blit_s: f64,
    pub host_s: f64,
}

/// `LLMH_BATCH_DEFER_BLIT`: submit checkpoint-restore blits asynchronously on
/// the FIFO Metal command queue (settled before CPU reads/drops and after the
/// next GPU step). Default ON; `0`/`false`/`off` restores synchronous `wait=true`.
fn batch_defer_blit_enabled() -> bool {
    match std::env::var("LLMH_BATCH_DEFER_BLIT")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "false" | "off" | "no") => false,
        _ => true,
    }
}

/// Zero-copy 40-layer row-batched continuous batching decode engine (`B ∈ {2..=16}`).
pub struct BatchEngine {
    ctx: MetalContext,
    pipelines: PipelineCache,
    embed_weight: GpuTensor,
    embed_scales: GpuTensor,
    embed_biases: GpuTensor,
    layers: Vec<BatchLayerWeights>,
    top_hc: VerifyHcWeights,
    lm_head: Qmat,
    vocab: usize,
    ws: BatchWorkspace,
    /// Reusable `SlotStateSnapshot` buffers for `step_spec_verify` waves:
    /// after the first wave each snapshot's inner `Vec`s are reused in place
    /// (`copy_from_slice`), so the per-wave ~66 MB/slot snapshot copy stops
    /// allocating on the heap entirely.
    spec_snap_pool: Vec<SlotStateSnapshot>,
    verify_timing: BatchVerifyTiming,
}

impl BatchEngine {
    pub fn open(
        ctx: MetalContext,
        gpu_pack: &GpuPack,
        num_layers: usize,
        ple_layer_id: Option<usize>,
        vocab: usize,
    ) -> Result<Self> {
        let mut source = batch_combined_kernel_source();
        // Append GDN pre/rec kernels (k_gdn_l2norm_precise, k_gdn_gates, k_gdn_compute_g_precise).
        for src in [
            k_gdn::KERNEL_SOURCE,
            blk_gdn::REC_KERNEL_SOURCE,
            batch_slots::KERNEL_SOURCE,
            crate::paged_kv::PAGED_KV_KERNEL_SOURCE,
            crate::paged_kv::PAGED_KV_I8_KERNEL_SOURCE,
        ] {
            let body = src
                .replace("#include <metal_stdlib>", "")
                .replace("using namespace metal;", "");
            source.push('\n');
            source.push_str(&body);
        }
        let pipelines = PipelineCache::new(&ctx, &source)?;

        let get = |name: &str| -> Result<GpuTensor> {
            gpu_pack
                .tensor(name)
                .cloned()
                .with_context(|| format!("batch_engine: missing tensor {name}"))
        };
        let embed_weight = get("language_model.model.embed_tokens.weight")?;
        let embed_scales = get("language_model.model.embed_tokens.scales")?;
        let embed_biases = get("language_model.model.embed_tokens.biases")?;

        let mut layers = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let base = format!("language_model.model.layers.{layer}");
            let attn_hc =
                VerifyHcWeights::open(gpu_pack, &format!("{base}.attn_hyper_connection"), true)?;
            let mlp_hc =
                VerifyHcWeights::open(gpu_pack, &format!("{base}.mlp_hyper_connection"), true)?;
            let is_gdn = gpu_pack
                .tensor(&format!("{base}.linear_attn.in_proj_qkv.weight"))
                .is_some();
            let (gdn, qsa) = if is_gdn {
                (Some(VerifyGdnWeights::open(gpu_pack, layer)?), None)
            } else {
                (None, Some(VerifyQsaWeights::open(gpu_pack, layer)?))
            };
            let ple = if ple_layer_id == Some(layer) {
                Some(VerifyPleWeights::open(gpu_pack, layer)?)
            } else {
                None
            };
            let moe = VerifyMoeWeights::open(gpu_pack, layer)?;
            layers.push(BatchLayerWeights {
                attn_hc,
                mlp_hc,
                gdn,
                qsa,
                ple,
                moe,
            });
        }

        let top_hc = VerifyHcWeights::open(gpu_pack, MIXER_BASE, false)?;
        let lm_head = Qmat::open(gpu_pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;
        let ws = BatchWorkspace::new(&ctx, MAX_BATCH_DECODE_ROWS, vocab)?;

        Ok(Self {
            ctx,
            pipelines,
            embed_weight,
            embed_scales,
            embed_biases,
            layers,
            top_hc,
            lm_head,
            vocab,
            ws,
            spec_snap_pool: Vec::new(),
            verify_timing: BatchVerifyTiming::default(),
        })
    }

    pub fn take_verify_timing(&mut self) -> BatchVerifyTiming {
        std::mem::take(&mut self.verify_timing)
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Run one full 40-layer batched decode step for `rows ∈ {2, 3, 4}` active slots,
    /// returning per-slot greedy argmax token IDs without copying `[rows, vocab]` logits.
    pub fn step_argmax(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<Vec<u32>> {
        self.run_step(pool, slot_ids, token_ids, ple_embeds)?;
        let rows = slot_ids.len();
        let top_tok = slice_f32(&self.ws.top_tok, 0, rows)?;
        let bytes = top_tok.as_bytes();
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            out.push(u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]));
        }
        Ok(out)
    }

    /// Single-pass packed speculative-verification step (audit #2): runs
    /// multiple consecutive tokens per slot in ONE forward pass over the
    /// 40 layers' weights, using the GPU-verified `batch_slots::*_packed`
    /// stateful kernels so each slot's conv/recurrence state evolves in exact
    /// token order. `active_slots`/`row_starts`/`row_lens` describe a
    /// contiguous partition of `0..token_ids.len()`: slot `s` owns rows
    /// `[row_starts[s], row_starts[s] + row_lens[s])` with tokens
    /// `token_ids[row]`, fed at causal positions
    /// `pool.positions[active_slots[s]] + k`. Returns one greedy argmax token
    /// ID per row (length `token_ids.len()`).
    ///
    /// Existing `step`/`step_argmax` (1 token per slot per pass) are untouched.
    pub fn step_packed_argmax(
        &mut self,
        pool: &mut BatchSlotPool,
        active_slots: &[u32],
        row_starts: &[u32],
        row_lens: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<Vec<u32>> {
        self.step_packed_argmax_with_ckpt(
            pool,
            active_slots,
            row_starts,
            row_lens,
            token_ids,
            ple_embeds,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_packed_argmax_with_ckpt(
        &mut self,
        pool: &mut BatchSlotPool,
        active_slots: &[u32],
        row_starts: &[u32],
        row_lens: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
        save_ckpts: bool,
    ) -> Result<Vec<u32>> {
        ensure!(
            !active_slots.is_empty(),
            "step_packed_argmax: active_slots must not be empty"
        );
        ensure!(
            active_slots.len() == row_starts.len() && active_slots.len() == row_lens.len(),
            "step_packed_argmax: length mismatch slots {} starts {} lens {}",
            active_slots.len(),
            row_starts.len(),
            row_lens.len()
        );
        let total_rows = token_ids.len();
        ensure!(
            (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&total_rows),
            "step_packed_argmax: total_rows {total_rows} must be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}"
        );

        // Build the per-row expanded slot/position arrays while validating the
        // partition: row_starts/row_lens must cover 0..total_rows contiguously
        // (no overlaps, no gaps, every row_lens[s] > 0), every slot must exist,
        // and each slot's run must fit in its KV capacity.
        let mut cursor = 0usize;
        let mut slot_ids_exp = Vec::with_capacity(total_rows);
        let mut positions_exp = Vec::with_capacity(total_rows);
        for s in 0..active_slots.len() {
            let slot = active_slots[s] as usize;
            ensure!(
                slot < pool.num_slots,
                "step_packed_argmax: slot {} out of range {}",
                active_slots[s],
                pool.num_slots
            );
            let len = row_lens[s] as usize;
            ensure!(len > 0, "step_packed_argmax: row_lens[{s}] must be > 0");
            ensure!(
                row_starts[s] as usize == cursor,
                "step_packed_argmax: row_starts[{s}] = {} != contiguous cursor {cursor}",
                row_starts[s]
            );
            let base = pool.positions[slot];
            ensure!(
                (base as usize) + len <= pool.cap_tokens,
                "step_packed_argmax: slot {slot} pos {base} + len {len} exceeds cap {}",
                pool.cap_tokens
            );
            for k in 0..len {
                slot_ids_exp.push(active_slots[s]);
                positions_exp.push(base + k as u32);
            }
            cursor += len;
        }
        ensure!(
            cursor == total_rows,
            "step_packed_argmax: row_lens sum {cursor} != token_ids len {total_rows}"
        );

        self.run_step_inner(
            pool,
            &slot_ids_exp,
            &positions_exp,
            token_ids,
            ple_embeds,
            Some((active_slots, row_starts, row_lens)),
            save_ckpts,
        )?;

        let top_tok = slice_f32(&self.ws.top_tok, 0, total_rows)?;
        let bytes = top_tok.as_bytes();
        let mut out = Vec::with_capacity(total_rows);
        for i in 0..total_rows {
            out.push(u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]));
        }
        Ok(out)
    }

    /// Run exact speculative verify + rollback for one batch wave using
    /// `batch_spec` (audit #2). Active slots must be in
    /// `2..=MAX_BATCH_DECODE_ROWS`.
    ///
    /// For each slot, proposes up to `max_depth` lookup drafts from
    /// `spec_state`, steps the batch `0..=max_draft` times recording the
    /// target's greedy argmax rows, verifies every slot with
    /// [`crate::batch_spec::verify_greedy_batch`], restores
    /// [`SlotStateSnapshot`] for every slot that ran dummy tokens past its
    /// draft (including an empty-draft slot next to drafting peers in a
    /// mixed wave) or had a draft rejection, then commits the outcomes to
    /// `spec_state`.
    ///
    /// Packed single-pass branch (audit #2): when `LLMH_BATCH_SPEC_PACKED=1`
    /// (default off), the whole wave is verified in ONE
    /// [`Self::step_packed_argmax`] forward pass via
    /// [`Self::step_spec_verify_packed`] instead of `1 + max_draft` serial
    /// passes. Low-acceptance slots are parked and drafts are trimmed via
    /// [`crate::batch_spec::trim_drafts_to_row_budget`] so
    /// `sum(1 + draft_len)` always fits in
    /// `MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS`; the serial loop below
    /// then never runs for that wave.
    ///
    /// After this call, a slot whose snapshot was restored sits at its exact
    /// pre-step position with pre-step GDN/PLE state: callers must replay
    /// `outcome.emitted` through normal steps for such slots (rollback > 0,
    /// or a draft shorter than `max_draft`). Slots with
    /// `outcome.rollback == 0 && outcome.emitted.len() == max_draft + 1` and
    /// a full-length draft already advanced in place — the caller advances
    /// those without replay. The flag `LLMH_BATCH_SPEC=1` gates whether any
    /// caller invokes this; default behavior is untouched.
    fn blit_slots_to_backup(
        &self,
        pool: &mut BatchSlotPool,
        slots: &[usize],
        wait: bool,
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        pool.ensure_spec_backup(&self.ctx)?;
        let backup = pool.spec_backup.as_ref().expect("spec backup ensured");
        let mut copies: Vec<BlitCopy<'_>> = Vec::new();
        for &slot in slots {
            for (idx, view) in pool.gdn_conv.iter().enumerate() {
                copies.push((
                    view.buffer(),
                    view.offset() + slot * GDN_CONV_STATE_LEN * 4,
                    &*backup.gdn_conv[idx],
                    slot * GDN_CONV_STATE_LEN * 4,
                    GDN_CONV_STATE_LEN * 4,
                ));
            }
            for (idx, view) in pool.gdn_rec.iter().enumerate() {
                copies.push((
                    view.buffer(),
                    view.offset() + slot * GDN_REC_STATE_LEN * 4,
                    &*backup.gdn_rec[idx],
                    slot * GDN_REC_STATE_LEN * 4,
                    GDN_REC_STATE_LEN * 4,
                ));
            }
            if let (Some((_, view)), Some(backup_ple)) =
                (pool.ple_layer.as_ref(), backup.ple_conv.as_ref())
            {
                copies.push((
                    view.buffer(),
                    view.offset() + slot * PLE_CONV_BUFFER_LEN * 4,
                    &**backup_ple,
                    slot * PLE_CONV_BUFFER_LEN * 4,
                    PLE_CONV_BUFFER_LEN * 4,
                ));
            }
        }
        self.ctx.copy_buffers(&copies, wait)
    }

    fn blit_slots_from_backup(
        &self,
        pool: &BatchSlotPool,
        slots: &[usize],
        wait: bool,
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let backup = pool.spec_backup.as_ref().expect("spec backup ensured");
        let mut copies: Vec<BlitCopy<'_>> = Vec::new();
        for &slot in slots {
            for (idx, view) in pool.gdn_conv.iter().enumerate() {
                copies.push((
                    &*backup.gdn_conv[idx],
                    slot * GDN_CONV_STATE_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * GDN_CONV_STATE_LEN * 4,
                    GDN_CONV_STATE_LEN * 4,
                ));
            }
            for (idx, view) in pool.gdn_rec.iter().enumerate() {
                copies.push((
                    &*backup.gdn_rec[idx],
                    slot * GDN_REC_STATE_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * GDN_REC_STATE_LEN * 4,
                    GDN_REC_STATE_LEN * 4,
                ));
            }
            if let (Some((_, view)), Some(backup_ple)) =
                (pool.ple_layer.as_ref(), backup.ple_conv.as_ref())
            {
                copies.push((
                    &**backup_ple,
                    slot * PLE_CONV_BUFFER_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * PLE_CONV_BUFFER_LEN * 4,
                    PLE_CONV_BUFFER_LEN * 4,
                ));
            }
        }
        self.ctx.copy_buffers(&copies, wait)
    }

    fn blit_ckpt_to_slots(
        &self,
        pool: &BatchSlotPool,
        restores: &[(usize, usize)],
        wait: bool,
    ) -> Result<()> {
        if restores.is_empty() {
            return Ok(());
        }
        let tape = pool
            .spec_ckpt_tape
            .as_ref()
            .expect("spec ckpt tape ensured");
        let mut copies: Vec<BlitCopy<'_>> = Vec::new();
        for &(ckpt_idx, slot) in restores {
            for (idx, view) in pool.gdn_conv.iter().enumerate() {
                copies.push((
                    &*tape.gdn_conv[idx],
                    ckpt_idx * GDN_CONV_STATE_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * GDN_CONV_STATE_LEN * 4,
                    GDN_CONV_STATE_LEN * 4,
                ));
            }
            for (idx, view) in pool.gdn_rec.iter().enumerate() {
                copies.push((
                    &*tape.gdn_rec[idx],
                    ckpt_idx * GDN_REC_STATE_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * GDN_REC_STATE_LEN * 4,
                    GDN_REC_STATE_LEN * 4,
                ));
            }
            if let (Some((_, view)), Some(tape_ple)) =
                (pool.ple_layer.as_ref(), tape.ple_conv.as_ref())
            {
                copies.push((
                    &**tape_ple,
                    ckpt_idx * PLE_CONV_BUFFER_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * PLE_CONV_BUFFER_LEN * 4,
                    PLE_CONV_BUFFER_LEN * 4,
                ));
            }
        }
        self.ctx.copy_buffers(&copies, wait)
    }

    fn blit_ckpt_to_slots_async(
        &self,
        pool: &BatchSlotPool,
        restores: &[(usize, usize)],
    ) -> Result<()> {
        if restores.is_empty() {
            return Ok(());
        }
        if !batch_defer_blit_enabled() {
            return self.blit_ckpt_to_slots(pool, restores, true);
        }
        // Any prior blit must have finished (normally already settled in run_step_inner).
        pool.settle_pending_blit()?;
        let tape = pool
            .spec_ckpt_tape
            .as_ref()
            .expect("spec ckpt tape ensured");
        let mut copies: Vec<BlitCopy<'_>> = Vec::new();
        for &(ckpt_idx, slot) in restores {
            for (idx, view) in pool.gdn_conv.iter().enumerate() {
                copies.push((
                    &*tape.gdn_conv[idx],
                    ckpt_idx * GDN_CONV_STATE_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * GDN_CONV_STATE_LEN * 4,
                    GDN_CONV_STATE_LEN * 4,
                ));
            }
            for (idx, view) in pool.gdn_rec.iter().enumerate() {
                copies.push((
                    &*tape.gdn_rec[idx],
                    ckpt_idx * GDN_REC_STATE_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * GDN_REC_STATE_LEN * 4,
                    GDN_REC_STATE_LEN * 4,
                ));
            }
            if let (Some((_, view)), Some(tape_ple)) =
                (pool.ple_layer.as_ref(), tape.ple_conv.as_ref())
            {
                copies.push((
                    &**tape_ple,
                    ckpt_idx * PLE_CONV_BUFFER_LEN * 4,
                    view.buffer(),
                    view.offset() + slot * PLE_CONV_BUFFER_LEN * 4,
                    PLE_CONV_BUFFER_LEN * 4,
                ));
            }
        }
        if let Some(in_flight) = self.ctx.copy_buffers_in_flight(&copies)? {
            *pool.pending_blit.lock().unwrap_or_else(|e| e.into_inner()) = Some(in_flight);
        }
        Ok(())
    }

    pub fn step_spec_verify(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>> {
        self.step_spec_verify_with_ple(
            pool,
            spec_state,
            slot_ids,
            last_tokens,
            max_depth,
            |_, _, _| Ok(None),
        )
    }

    pub fn step_spec_verify_with_ple<F>(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
        mut gather_ple: F,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>>
    where
        F: FnMut(&[u32], &[u32], &[[i64; PLE_CONTEXT_LEN]]) -> Result<Option<Vec<f32>>>,
    {
        let rows = slot_ids.len();
        ensure!(
            slot_ids.len() == last_tokens.len()
                && (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&rows),
            "step_spec_verify: slots {} vs tokens {} must match and be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}",
            slot_ids.len(),
            last_tokens.len()
        );

        let mut drafts = spec_state.propose_drafts(slot_ids, last_tokens, max_depth);
        let max_draft = drafts.iter().map(|d| d.len()).max().unwrap_or(0);

        // Fast path (hypothesis slice): no drafts anywhere in the wave — run
        // ONE plain argmax step directly, with ZERO slot snapshots and no
        // serial verify loop. Semantics match the serial path at
        // `max_draft == 0`: every slot advances by its greedy token and
        // `verify_greedy_batch` returns `rollback == 0` outcomes.
        if max_draft == 0 {
            let one_lens = vec![1u32; rows];
            let hists: Vec<[i64; PLE_CONTEXT_LEN]> = slot_ids
                .iter()
                .map(|&s| pool.ple_histories[s as usize])
                .collect();
            let ple = gather_ple(&one_lens, last_tokens, &hists)?;
            let argmax = self.step_argmax(pool, slot_ids, last_tokens, ple.as_deref())?;
            let target_rows: Vec<Vec<u32>> = argmax.into_iter().map(|t| vec![t]).collect();
            let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);
            spec_state.commit_outcomes_with_last(&outcomes, last_tokens);
            return Ok(outcomes);
        }

        // Packed single-pass branch (audit #2, LLMH_BATCH_SPEC_PACKED=1,
        // default off): park low-acceptance slots and trim drafts so EVERY wave
        // `B=2..=MAX_BATCH_DECODE_ROWS` fits in ONE `step_packed_argmax` forward
        // pass (`MIN_BATCH_DECODE_ROWS <= sum(1 + draft_len) <=
        // MAX_BATCH_DECODE_ROWS`) instead of falling back to the `1 + max_draft`
        // serial loop below. `rows <= MAX_BATCH_DECODE_ROWS` is already enforced
        // by the ensure above, so trimming always reaches the budget and the
        // serial loop never runs for a packed wave.
        if crate::batch_spec::batch_spec_packed_enabled() {
            let accept_scores = spec_state.accept_scores(slot_ids);
            crate::batch_spec::trim_drafts_to_row_budget(
                &mut drafts,
                &accept_scores,
                MAX_BATCH_DECODE_ROWS,
            );
            return self.step_spec_verify_packed_with_drafts(
                pool,
                spec_state,
                slot_ids,
                last_tokens,
                drafts,
                gather_ple,
            );
        }

        // Snapshot every slot that can run dummy tokens past its draft or
        // reject a draft, so rollback is exact for mixed batches: whenever
        // `max_draft > 0` every slot is snapshotted (an empty-draft slot runs
        // dummy steps next to drafting peers and must be restored identically),
        // and when `max_draft == 0` no snapshot is taken at all. Reuse the
        // engine's preallocated snapshot buffers across waves (zero heap
        // allocation after the first wave).
        if self.spec_snap_pool.len() < rows {
            self.spec_snap_pool
                .resize_with(rows, SlotStateSnapshot::empty);
        }
        let mut saved: Vec<Option<usize>> = Vec::with_capacity(rows);
        let mut snap_idx = 0usize;
        for i in 0..rows {
            if drafts[i].len() < max_draft || !drafts[i].is_empty() {
                pool.snapshot_slot_state_into(
                    slot_ids[i] as usize,
                    &mut self.spec_snap_pool[snap_idx],
                )?;
                saved.push(Some(snap_idx));
                snap_idx += 1;
            } else {
                saved.push(None);
            }
        }

        let one_lens = vec![1u32; rows];
        let mut target_rows: Vec<Vec<u32>> = vec![Vec::with_capacity(max_draft + 1); rows];
        for step_idx in 0..=max_draft {
            let step_tokens: Vec<u32> = (0..rows)
                .map(|i| {
                    if step_idx == 0 {
                        last_tokens[i]
                    } else {
                        drafts[i]
                            .get(step_idx - 1)
                            .copied()
                            .unwrap_or(last_tokens[i])
                    }
                })
                .collect();
            let hists: Vec<[i64; PLE_CONTEXT_LEN]> = slot_ids
                .iter()
                .map(|&s| pool.ple_histories[s as usize])
                .collect();
            let ple = gather_ple(&one_lens, &step_tokens, &hists)?;
            let argmax = self.step_argmax(pool, slot_ids, &step_tokens, ple.as_deref())?;
            for i in 0..rows {
                if step_idx <= drafts[i].len() {
                    target_rows[i].push(argmax[i]);
                }
            }
        }

        let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);

        // Roll back every slot that either ran a dummy token past its draft or
        // had a draft rejection, so no slot keeps corrupted GDN/PLE state. A
        // fully accepted full-length draft with rollback == 0 stays advanced.
        for (i, outcome) in outcomes.iter().enumerate() {
            let ran_dummy = drafts[i].len() < max_draft;
            if (ran_dummy || outcome.rollback > 0)
                && let Some(idx) = saved[i]
            {
                pool.restore_slot_state(&self.spec_snap_pool[idx])?;
            }
        }

        spec_state.commit_outcomes_with_last(&outcomes, last_tokens);
        Ok(outcomes)
    }

    /// Single-pass packed speculative verify + rollback for one batch wave
    /// (audit #2): proposes drafts, runs ONE [`Self::step_packed_argmax`]
    /// forward pass over the whole wave, verifies every slot with
    /// [`crate::batch_spec::verify_greedy_batch`], restores
    /// [`SlotStateSnapshot`] only for slots with `outcome.rollback > 0`, then
    /// commits the outcomes to `spec_state`.
    ///
    /// Packed mode runs ZERO dummy tokens: a slot owns rows
    /// `[start, start + 1 + draft_len)` — its pending `last` token followed by
    /// its draft tokens — so an empty-draft slot simply gets `row_len = 1`,
    /// advances by 1 cleanly in place, and needs NO rollback or replay. Slots
    /// with `outcome.rollback == 0` advanced exactly `row_len` rows in place
    /// (no caller replay needed); slots with `rollback > 0` sit back at their
    /// exact pre-wave position and follow the same replay contract as the
    /// serial path: replay `[last] ++ emitted[..emitted.len() - 1]`.
    ///
    /// This is the deterministic entry point for the packed branch (called by
    /// [`Self::step_spec_verify`] when `LLMH_BATCH_SPEC_PACKED=1` and the
    /// packed rows fit); it does not read any environment variable itself.
    pub fn step_spec_verify_packed(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>> {
        self.step_spec_verify_packed_with_ple(
            pool,
            spec_state,
            slot_ids,
            last_tokens,
            max_depth,
            |_, _, _| Ok(None),
        )
    }

    pub fn step_spec_verify_packed_with_ple<F>(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
        gather_ple: F,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>>
    where
        F: FnMut(&[u32], &[u32], &[[i64; PLE_CONTEXT_LEN]]) -> Result<Option<Vec<f32>>>,
    {
        let drafts = spec_state.propose_drafts(slot_ids, last_tokens, max_depth);
        self.step_spec_verify_packed_with_drafts(
            pool,
            spec_state,
            slot_ids,
            last_tokens,
            drafts,
            gather_ple,
        )
    }

    /// Zero-replay packed speculative verify with caller-supplied drafts
    /// (shared by lookup `LLMH_BATCH_SPEC_PACKED=1` and neural `LLMH_BATCH_MTP=1`).
    /// Returns `(outcomes, committed_pre_mixer_hiddens)` where every slot exits
    /// at its exact committed position `pre_pos[i] + 1 + outcome.accepted`.
    pub fn step_spec_verify_packed_custom_drafts_with_ple<F>(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        last_tokens: &[u32],
        drafts: Vec<Vec<u32>>,
        mut gather_ple: F,
    ) -> Result<(Vec<crate::batch_spec::BatchSpecOutcome>, Vec<Vec<f32>>)>
    where
        F: FnMut(&[u32], &[u32], &[[i64; PLE_CONTEXT_LEN]]) -> Result<Option<Vec<f32>>>,
    {
        let rows = slot_ids.len();
        ensure!(
            slot_ids.len() == last_tokens.len()
                && drafts.len() == rows
                && (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&rows),
            "step_spec_verify_packed: slots {} vs tokens {} vs drafts {} must match and be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}",
            slot_ids.len(),
            last_tokens.len(),
            drafts.len()
        );
        let total_packed_rows: usize = drafts.iter().map(|d| 1 + d.len()).sum();
        ensure!(
            (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&total_packed_rows),
            "step_spec_verify_packed: total_packed_rows {total_packed_rows} must be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}"
        );

        // Fast path: no drafts anywhere — one plain argmax step, zero tape
        // checkpoints and zero blits.
        if drafts.iter().all(|d| d.is_empty()) {
            let one_lens = vec![1u32; rows];
            let hists: Vec<[i64; PLE_CONTEXT_LEN]> = slot_ids
                .iter()
                .map(|&s| pool.ple_histories[s as usize])
                .collect();
            let t_ple = std::time::Instant::now();
            let ple = gather_ple(&one_lens, last_tokens, &hists)?;
            self.verify_timing.ple_s += t_ple.elapsed().as_secs_f64();
            let t_gpu = std::time::Instant::now();
            let argmax = self.step_argmax(pool, slot_ids, last_tokens, ple.as_deref())?;
            self.verify_timing.gpu_step_s += t_gpu.elapsed().as_secs_f64();
            let t_host = std::time::Instant::now();
            let target_rows: Vec<Vec<u32>> = argmax.into_iter().map(|t| vec![t]).collect();
            let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);
            let hyper = self.ws.hyper.as_f32();
            let hiddens: Vec<Vec<f32>> = (0..rows)
                .map(|i| hyper[i * DECODER_FLAT_HIDDEN..(i + 1) * DECODER_FLAT_HIDDEN].to_vec())
                .collect();
            self.verify_timing.host_s += t_host.elapsed().as_secs_f64();
            self.verify_timing.waves += 1;
            return Ok((outcomes, hiddens));
        }

        // Packed layout: slot `i` owns `[offset, offset + 1 + draft_len)`.
        // Save tiny CPU scalars before the forward pass mutates them.
        let mut row_starts: Vec<u32> = Vec::with_capacity(rows);
        let mut row_lens: Vec<u32> = Vec::with_capacity(rows);
        let mut packed_tokens: Vec<u32> = Vec::with_capacity(total_packed_rows);
        let mut pre_pos: Vec<u32> = Vec::with_capacity(rows);
        let mut pre_hists: Vec<[i64; PLE_CONTEXT_LEN]> = Vec::with_capacity(rows);
        let mut offset = 0usize;
        for i in 0..rows {
            let row_len = 1 + drafts[i].len();
            let slot = slot_ids[i] as usize;
            row_starts.push(offset as u32);
            row_lens.push(row_len as u32);
            packed_tokens.push(last_tokens[i]);
            packed_tokens.extend_from_slice(&drafts[i]);
            pre_pos.push(pool.positions[slot]);
            pre_hists.push(pool.ple_histories[slot]);
            offset += row_len;
        }

        let t_ple = std::time::Instant::now();
        let ple = gather_ple(&row_lens, &packed_tokens, &pre_hists)?;
        self.verify_timing.ple_s += t_ple.elapsed().as_secs_f64();

        // ONE forward pass writing post-token checkpoints into `pool.spec_ckpt_tape`.
        // Zero pre-wave backup blit!
        let t_gpu = std::time::Instant::now();
        let packed_argmax = self.step_packed_argmax_with_ckpt(
            pool,
            slot_ids,
            &row_starts,
            &row_lens,
            &packed_tokens,
            ple.as_deref(),
            true,
        )?;
        self.verify_timing.gpu_step_s += t_gpu.elapsed().as_secs_f64();

        let t_host = std::time::Instant::now();
        let mut target_rows: Vec<Vec<u32>> = Vec::with_capacity(rows);
        let mut start = 0usize;
        for i in 0..rows {
            let len = row_lens[i] as usize;
            target_rows.push(packed_argmax[start..start + len].to_vec());
            start += len;
        }

        let outcomes = crate::batch_spec::verify_greedy_batch(slot_ids, &drafts, &target_rows);

        // Zero-replay restore: jump every rolled-back slot straight to its
        // post-`accepted` checkpoint (`ckpt_idx = (row_starts[i] - i) + accepted`).
        let mut restores: Vec<(usize, usize)> = Vec::new();
        let mut restore_scalars: Vec<(usize, u32, [i64; PLE_CONTEXT_LEN])> = Vec::new();
        for (i, outcome) in outcomes.iter().enumerate() {
            if outcome.rollback > 0 {
                let slot = slot_ids[i] as usize;
                let ckpt_idx = (row_starts[i] as usize - i) + outcome.accepted;
                restores.push((ckpt_idx, slot));
                let new_pos = pre_pos[i] + 1 + outcome.accepted as u32;
                let mut h = pre_hists[i];
                h = [h[1], last_tokens[i] as i64];
                for &tok in &outcome.emitted[..outcome.accepted] {
                    h = [h[1], tok as i64];
                }
                restore_scalars.push((slot, new_pos, h));
            }
        }
        self.verify_timing.host_s += t_host.elapsed().as_secs_f64();

        let t_blit = std::time::Instant::now();
        self.blit_ckpt_to_slots_async(pool, &restores)?;
        self.verify_timing.blit_s += t_blit.elapsed().as_secs_f64();

        let t_host2 = std::time::Instant::now();
        for (slot, new_pos, new_hist) in restore_scalars {
            pool.restore_slot_scalars(slot, new_pos, new_hist)?;
        }

        // All committed pre-mixer hiddens per slot: rows `0..=out.accepted`
        // (`0..accepted` feed pending MTP KV history, `accepted` feeds next `draft0`).
        let hyper = self.ws.hyper.as_f32();
        let hiddens: Vec<Vec<f32>> = outcomes
            .iter()
            .enumerate()
            .map(|(i, out)| {
                let start_row = row_starts[i] as usize;
                let n_rows = 1 + out.accepted;
                hyper[start_row * DECODER_FLAT_HIDDEN..(start_row + n_rows) * DECODER_FLAT_HIDDEN]
                    .to_vec()
            })
            .collect();
        self.verify_timing.host_s += t_host2.elapsed().as_secs_f64();
        self.verify_timing.waves += 1;

        Ok((outcomes, hiddens))
    }

    /// Shared body of [`Self::step_spec_verify_packed`] and the packed
    /// branch of [`Self::step_spec_verify`]: `drafts` are already proposed
    /// (the caller may pass pre-computed drafts to avoid a second proposal).
    fn step_spec_verify_packed_with_drafts<F>(
        &mut self,
        pool: &mut BatchSlotPool,
        spec_state: &mut crate::batch_spec::BatchSpecState,
        slot_ids: &[u32],
        last_tokens: &[u32],
        drafts: Vec<Vec<u32>>,
        gather_ple: F,
    ) -> Result<Vec<crate::batch_spec::BatchSpecOutcome>>
    where
        F: FnMut(&[u32], &[u32], &[[i64; PLE_CONTEXT_LEN]]) -> Result<Option<Vec<f32>>>,
    {
        let (outcomes, _hiddens) = self.step_spec_verify_packed_custom_drafts_with_ple(
            pool,
            slot_ids,
            last_tokens,
            drafts,
            gather_ple,
        )?;
        spec_state.commit_outcomes_with_last(&outcomes, last_tokens);
        Ok(outcomes)
    }

    /// Replay only the slots rolled back by [`Self::step_spec_verify_with_ple`]
    /// or [`Self::step_spec_verify_packed_with_ple`].
    ///
    /// - When `total_replay_rows >= 2`, packs ONLY the rolled-back slots into
    ///   one `step_packed_argmax` pass — ZERO dummy tokens, ZERO snapshots,
    ///   and exact per-slot lengths (no peer-truncation bug).
    /// - When `total_replay_rows == 1`, pairs the single rolled-back slot with
    ///   one peer slot (GPU-blit backup/restore for an active peer, or a
    ///   scalar save/restore for an unused slot if all active peers are at
    ///   `cap_tokens`).
    pub fn replay_spec_slots_with_ple<F>(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        pre_pos: &[u32],
        last_tokens: &[u32],
        outcomes: &[crate::batch_spec::BatchSpecOutcome],
        mut gather_ple: F,
    ) -> Result<usize>
    where
        F: FnMut(&[u32], &[u32], &[[i64; PLE_CONTEXT_LEN]]) -> Result<Option<Vec<f32>>>,
    {
        let mut replay_slots: Vec<u32> = Vec::new();
        let mut replay_starts: Vec<u32> = Vec::new();
        let mut replay_lens: Vec<u32> = Vec::new();
        let mut replay_tokens: Vec<u32> = Vec::new();
        let mut cursor = 0u32;

        for (i, out) in outcomes.iter().enumerate() {
            if pool.position(slot_ids[i] as usize) == pre_pos[i] {
                let len = out.emitted.len();
                replay_slots.push(slot_ids[i]);
                replay_starts.push(cursor);
                replay_lens.push(len as u32);
                replay_tokens.push(last_tokens[i]);
                replay_tokens.extend_from_slice(&out.emitted[..len.saturating_sub(1)]);
                cursor += len as u32;
            }
        }

        let total_replay_rows = cursor as usize;
        if total_replay_rows == 0 {
            return Ok(0);
        }

        if total_replay_rows >= MIN_BATCH_DECODE_ROWS {
            let replay_hists: Vec<[i64; PLE_CONTEXT_LEN]> = replay_slots
                .iter()
                .map(|&s| pool.ple_histories[s as usize])
                .collect();
            let ple = gather_ple(&replay_lens, &replay_tokens, &replay_hists)?;
            self.step_packed_argmax(
                pool,
                &replay_slots,
                &replay_starts,
                &replay_lens,
                &replay_tokens,
                ple.as_deref(),
            )?;
            return Ok(replay_slots.len());
        }

        // total_replay_rows == 1: pair the single rolled-back slot with one peer.
        let r_slot = replay_slots[0];
        let r_tok = replay_tokens[0];
        let active_peer = slot_ids
            .iter()
            .copied()
            .find(|&s| s != r_slot && (pool.positions[s as usize] as usize) < pool.cap_tokens);

        if let Some(peer) = active_peer {
            let peer_idx = peer as usize;
            let peer_pos = pool.positions[peer_idx];
            let peer_hist = pool.ple_histories[peer_idx];
            self.blit_slots_to_backup(pool, &[peer_idx], false)?;
            let hists = [pool.ple_histories[r_slot as usize], peer_hist];
            let toks = [r_tok, 0u32];
            let ple = gather_ple(&[1, 1], &toks, &hists)?;
            self.step_argmax(pool, &[r_slot, peer], &toks, ple.as_deref())?;
            self.blit_slots_from_backup(pool, &[peer_idx], true)?;
            pool.restore_slot_scalars(peer_idx, peer_pos, peer_hist)?;
            return Ok(1);
        }

        // Exact-cap edge case: borrow an unused slot from the pool (no blit needed).
        let unused_peer = (0..pool.num_slots)
            .find(|u| !slot_ids.contains(&(*u as u32)))
            .ok_or_else(|| anyhow::anyhow!("replay_spec_slots_with_ple: no peer slot available"))?;
        let u_pos = pool.positions[unused_peer];
        let u_hist = pool.ple_histories[unused_peer];
        pool.positions[unused_peer] = 0;
        let hists = [pool.ple_histories[r_slot as usize], u_hist];
        let toks = [r_tok, 0u32];
        let ple = gather_ple(&[1, 1], &toks, &hists)?;
        let step_res = self.step_argmax(pool, &[r_slot, unused_peer as u32], &toks, ple.as_deref());
        pool.positions[unused_peer] = u_pos;
        pool.ple_histories[unused_peer] = u_hist;
        step_res?;
        Ok(1)
    }

    /// Run one full 40-layer batched decode step for `rows ∈ {2, 3, 4}` active slots,
    /// returning `[rows][vocab]` logits.
    pub fn step(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<Vec<Vec<f32>>> {
        self.run_step(pool, slot_ids, token_ids, ple_embeds)?;
        let rows = slot_ids.len();
        let logits_all = self.ws.top_logits.as_f32();
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            out.push(logits_all[r * self.vocab..(r + 1) * self.vocab].to_vec());
        }
        Ok(out)
    }

    fn run_step(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
    ) -> Result<()> {
        let rows = slot_ids.len();
        ensure!(
            rows == token_ids.len()
                && (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&rows),
            "BatchEngine::step: rows {rows} must be in {MIN_BATCH_DECODE_ROWS}..={MAX_BATCH_DECODE_ROWS}"
        );
        let mut positions = Vec::with_capacity(rows);
        for &s in slot_ids {
            let si = s as usize;
            ensure!(
                si < pool.num_slots,
                "slot {s} out of range {}",
                pool.num_slots
            );
            let pos = pool.positions[si];
            ensure!(
                (pos as usize) < pool.cap_tokens,
                "slot {s} pos {pos} >= cap {}",
                pool.cap_tokens
            );
            positions.push(pos);
        }
        self.run_step_inner(
            pool, slot_ids, &positions, token_ids, ple_embeds, None, false,
        )
    }

    /// Shared 40-layer body of `run_step` / `step_packed_argmax`. The caller
    /// supplies the per-row expanded `slot_ids_exp` (one entry per row) and
    /// `positions_exp` (the causal position of each row, read from the pool
    /// pre-step); `packed = Some((active_slots, row_starts, row_lens))` selects
    /// the `batch_slots::*_packed` multi-token stateful kernels and advances
    /// each active slot by `row_lens[s]` after the step, while `None` keeps
    /// the original 1-token-per-slot behavior bit-for-bit.
    fn run_step_inner(
        &mut self,
        pool: &mut BatchSlotPool,
        slot_ids_exp: &[u32],
        positions_exp: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
        packed: Option<(&[u32], &[u32], &[u32])>,
        save_ckpts: bool,
    ) -> Result<()> {
        let rows = slot_ids_exp.len();
        ensure!(
            positions_exp.len() == rows && token_ids.len() == rows,
            "BatchEngine::run_step_inner: rows {rows} vs positions {} vs tokens {}",
            positions_exp.len(),
            token_ids.len()
        );
        if save_ckpts && let Some((act, _, _)) = packed {
            pool.ensure_spec_ckpt_tape(&self.ctx, rows.saturating_sub(act.len()))?;
        }

        // Packed multi-token metadata buffers for the `*_packed` stateful
        // kernels (active-slot-indexed, NOT per-row). Unpacked steps skip this.
        let (row_starts_v, row_lens_v, active_slots_v, num_active) = match packed {
            Some((act, rs, rl)) => {
                let n = act.len();
                let mut s_v = slice_f32(&self.ws.row_starts, 0, n)?;
                let mut l_v = slice_f32(&self.ws.row_lens, 0, n)?;
                let mut a_v = slice_f32(&self.ws.active_slots, 0, n)?;
                fill_u32(&mut s_v, rs)?;
                fill_u32(&mut l_v, rl)?;
                fill_u32(&mut a_v, act)?;
                (Some(s_v), Some(l_v), Some(a_v), n)
            }
            None => (None, None, None, 0),
        };

        // Paged-KV dual-write: ensure every active slot's page tables cover the
        // write position(s) this step appends (pos + 1 unpacked, pos +
        // row_lens[s] packed) before the layer loop records any append.
        // No-op when `LLMH_PAGED_KV` is unset.
        if pool.paged_kv.is_some() {
            if let Some((act, _, rl)) = packed {
                for (s, &slot) in act.iter().enumerate() {
                    let slot = slot as usize;
                    let pos = pool.positions[slot] as usize;
                    pool.paged_sync_len(slot, pos + rl[s] as usize)?;
                }
            } else {
                for (row, &s) in slot_ids_exp.iter().enumerate() {
                    let slot = s as usize;
                    let pos = positions_exp[row] as usize;
                    pool.paged_sync_len(slot, pos + 1)?;
                }
            }
        }

        // Copy pre-gathered per-slot PLE n-gram embeddings into GPU workspace.
        if pool.ple_layer.is_some() {
            let dst = &mut self.ws.ple_emb.as_f32_mut()[..rows * PLE_EMBED_DIM];
            if let Some(src) = ple_embeds {
                ensure!(
                    src.len() == rows * PLE_EMBED_DIM,
                    "ple_embeds len {} != {}",
                    src.len(),
                    rows * PLE_EMBED_DIM
                );
                dst.copy_from_slice(src);
            } else {
                dst.fill(0.0);
            }
            // Rows of one slot are contiguous and ascending, so the per-row
            // history update below keeps packed multi-token runs exact.
            for (r, &s) in slot_ids_exp.iter().enumerate() {
                let si = s as usize;
                let hist = pool.ple_histories[si];
                pool.ple_histories[si] = [hist[1], token_ids[r] as i64];
            }
        }

        let mut tokens_v = slice_f32(&self.ws.tokens, 0, rows)?;
        let mut slots_v = slice_f32(&self.ws.slot_ids, 0, rows)?;
        let mut pos_v = slice_f32(&self.ws.positions, 0, rows)?;
        let mut rope_v = slice_f32(&self.ws.rope_tables, 0, rows * QSA_ROTARY_DIM)?;
        fill_u32(&mut tokens_v, token_ids)?;
        fill_u32(&mut slots_v, slot_ids_exp)?;
        fill_u32(&mut pos_v, positions_exp)?;
        fill_rope_tables(&mut rope_v, positions_exp)?;
        let n_sdpa_pairs = {
            let mut pairs_v = slice_f32(&self.ws.sdpa_pairs, 0, rows * 2)?;
            fill_sdpa_pairs(&mut pairs_v, slot_ids_exp)?
        };

        let concurrent = batch_concurrent_enabled();
        objc2::rc::autoreleasepool(|_| -> Result<()> {
            let mut rec = if concurrent {
                let mut r = Recorder::new_concurrent(&self.ctx, &self.pipelines);
                r.set_unretained_references(true);
                r
            } else {
                Recorder::new(&self.ctx, &self.pipelines)
            };
            rec.begin_step()?;
            self.encode_step_dispatches(
                &mut rec,
                pool,
                slot_ids_exp,
                positions_exp,
                rows,
                n_sdpa_pairs,
                (
                    active_slots_v.as_ref(),
                    row_starts_v.as_ref(),
                    row_lens_v.as_ref(),
                    num_active,
                ),
                save_ckpts,
            )?;
            rec.commit_and_wait()
        })?;
        // Any deferred checkpoint-restore blit submitted before this step is
        // guaranteed completed on the FIFO Metal queue; settle to clear handle
        // and surface any blit error immediately.
        pool.settle_pending_blit()?;

        match packed {
            Some((act, _, rl)) => {
                for (s, &slot) in act.iter().enumerate() {
                    let slot = slot as usize;
                    pool.positions[slot] += rl[s];
                    let pos = pool.positions[slot] as usize;
                    pool.paged_sync_len(slot, pos)?;
                }
            }
            None => {
                for &s in slot_ids_exp {
                    let slot = s as usize;
                    pool.positions[slot] += 1;
                    let pos = pool.positions[slot] as usize;
                    pool.paged_sync_len(slot, pos)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_step_dispatches(
        &self,
        rec: &mut Recorder<'_>,
        pool: &BatchSlotPool,
        slot_ids_exp: &[u32],
        positions_exp: &[u32],
        rows: usize,
        n_sdpa_pairs: usize,
        packed_meta: (Option<&BufView>, Option<&BufView>, Option<&BufView>, usize),
        save_ckpts: bool,
    ) -> Result<()> {
        let (active_slots_v, row_starts_v, row_lens_v, num_active) = packed_meta;
        let tokens_v = slice_f32(&self.ws.tokens, 0, rows)?;
        let slots_v = slice_f32(&self.ws.slot_ids, 0, rows)?;
        let pos_v = slice_f32(&self.ws.positions, 0, rows)?;
        let rope_v = slice_f32(&self.ws.rope_tables, 0, rows * QSA_ROTARY_DIM)?;

        let embedded_v = slice_f32(&self.ws.embedded, 0, rows * GDN_HIDDEN)?;
        let hyper_v = slice_f32(&self.ws.hyper, 0, rows * DECODER_FLAT_HIDDEN)?;
        let block_out_v = slice_f32(&self.ws.block_out, 0, rows * GDN_HIDDEN)?;
        let hc_mix_v = slice_f32(&self.ws.hc_mix, 0, rows * 256)?;
        let hc_inj_v = slice_f32(&self.ws.hc_inj, 0, rows * HC_STREAMS)?;
        let hc_rms_v = slice_f32(&self.ws.hc_rms, 0, rows * HC_STREAMS)?;
        let hc_mixed_v = slice_f32(&self.ws.hc_mixed, 0, rows * GDN_HIDDEN)?;
        let use_hc_sgm = rows == 8 && hc_sgm_enabled();
        let mut hc_normed_t_v = self.ws.hc_normed_t.clone();
        hc_normed_t_v.rebind(self.ws.hc_normed_t.offset(), rows * DECODER_FLAT_HIDDEN, 2);

        let gdn_qkv_v = slice_f32(&self.ws.gdn_qkv, 0, rows * GDN_CONV_DIM)?;
        let gdn_z_v = slice_f32(&self.ws.gdn_z, 0, rows * GDN_VALUE_DIM)?;
        let gdn_a_v = slice_f32(&self.ws.gdn_a, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_b_v = slice_f32(&self.ws.gdn_b, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_conv_v = slice_f32(&self.ws.gdn_conv, 0, rows * GDN_CONV_DIM)?;
        let gdn_act_v = slice_f32(&self.ws.gdn_act, 0, rows * GDN_CONV_DIM)?;
        let gdn_q_l2_v = slice_f32(&self.ws.gdn_q_l2, 0, rows * GDN_KEY_DIM)?;
        let gdn_q_v = slice_f32(&self.ws.gdn_q, 0, rows * GDN_KEY_DIM)?;
        let gdn_k_v = slice_f32(&self.ws.gdn_k, 0, rows * GDN_KEY_DIM)?;
        let gdn_v_v = slice_f32(&self.ws.gdn_v, 0, rows * GDN_VALUE_DIM)?;
        let gdn_aplus_v = slice_f32(&self.ws.gdn_a_plus, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_sp_v = slice_f32(&self.ws.gdn_softplus, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_g_v = slice_f32(&self.ws.gdn_g, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_beta_v = slice_f32(&self.ws.gdn_beta, 0, rows * GDN_VALUE_HEADS)?;
        let gdn_y_v = slice_f32(&self.ws.gdn_y, 0, rows * GDN_VALUE_DIM)?;
        let gdn_gated_v = slice_f32(&self.ws.gdn_gated, 0, rows * GDN_VALUE_DIM)?;

        let qsa_qp_v = slice_f32(&self.ws.qsa_qp, 0, rows * QSA_HEADS * QSA_HEAD_DIM * 2)?;
        let qsa_qr_v = slice_f32(&self.ws.qsa_qr, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_gate_v = slice_f32(&self.ws.qsa_gate, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_qpost_v = slice_f32(&self.ws.qsa_qpost, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_kr_v = slice_f32(&self.ws.qsa_kr, 0, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_kpost_v = slice_f32(&self.ws.qsa_kpost, 0, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_v_v = slice_f32(&self.ws.qsa_v, 0, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_att_v = slice_f32(&self.ws.qsa_att, 0, rows * QSA_HEADS * QSA_HEAD_DIM)?;

        let ple_emb_v = slice_f32(&self.ws.ple_emb, 0, rows * PLE_EMBED_DIM)?;
        let ple_key_v = slice_f32(&self.ws.ple_key, 0, rows * PLE_FLAT)?;
        let ple_val_v = slice_f32(&self.ws.ple_val, 0, rows * PLE_HIDDEN)?;
        let ple_kn_v = slice_f32(&self.ws.ple_kn, 0, rows * PLE_FLAT)?;
        let ple_qn_v = slice_f32(&self.ws.ple_qn, 0, rows * PLE_FLAT)?;
        let ple_gated_v = slice_f32(&self.ws.ple_gated, 0, rows * PLE_FLAT)?;
        let ple_gates_v = slice_f32(&self.ws.ple_gates, 0, rows * PLE_STREAMS)?;
        let ple_norm_v = slice_f32(&self.ws.ple_norm, 0, rows * PLE_FLAT)?;
        let ple_conv_v = slice_f32(&self.ws.ple_conv, 0, rows * PLE_FLAT)?;
        let ple_act_v = slice_f32(&self.ws.ple_act, 0, rows * PLE_FLAT)?;
        let ple_out_v = slice_f32(&self.ws.ple_out, 0, rows * PLE_FLAT)?;

        let pairs = rows * TOP_K;
        let moe_rlog_v = slice_f32(&self.ws.moe_rlog, 0, rows * NUM_EXPERTS)?;
        let moe_id_v = slice_f32(&self.ws.moe_id, 0, pairs)?;
        let moe_ia_v = slice_f32(&self.ws.moe_ia, 0, pairs)?;
        let moe_wa_v = slice_f32(&self.ws.moe_wa, 0, pairs)?;
        let moe_wd_v = slice_f32(&self.ws.moe_wd, 0, pairs)?;
        let moe_hid_v = slice_f32(&self.ws.moe_hid, 0, pairs * MOE_INTERMEDIATE)?;
        let moe_eout_v = slice_f32(&self.ws.moe_eout, 0, pairs * MOE_HIDDEN)?;
        let moe_shid_v = slice_f32(&self.ws.moe_shid, 0, rows * MOE_INTERMEDIATE)?;
        let moe_sgain_v = slice_f32(&self.ws.moe_sgain, 0, rows)?;
        let moe_sout_v = slice_f32(&self.ws.moe_sout, 0, rows * MOE_HIDDEN)?;

        let top_mixed_v = slice_f32(&self.ws.top_mixed, 0, rows * GDN_HIDDEN)?;
        let top_logits_v = slice_f32(&self.ws.top_logits, 0, rows * self.vocab)?;
        let top_tok_v = slice_f32(&self.ws.top_tok, 0, rows)?;
        let top_max_v = slice_f32(&self.ws.top_max, 0, rows)?;

        k_elem::embed_rows(
            rec,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            &tokens_v,
            &embedded_v,
            GDN_HIDDEN,
        )?;
        rec.memory_barrier()?;
        k_elem::tile_embed(rec, &embedded_v, &hyper_v, GDN_HIDDEN, HC_STREAMS)?;
        rec.memory_barrier()?;

        let qsa_scale = 1.0f32 / (QSA_HEAD_DIM as f32).sqrt();
        // Split-K pass-1 variant (read once per step; only used when the pool
        // allocated split-K partials).
        let splitk_gqa = pool.qsa_split_o.is_some() && batch_slots::splitk_gqa_enabled();
        let splitk_r2 = splitk_gqa && batch_slots::splitk_r2_enabled() && n_sdpa_pairs < rows;
        let sdpa_pairs_v = slice_f32(&self.ws.sdpa_pairs, 0, n_sdpa_pairs * 2)?;

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            // 1. Optional PLE
            if let (Some(ple_w), Some((ple_lid, ple_states))) =
                (lw.ple.as_ref(), pool.ple_layer.as_ref())
            {
                if *ple_lid == layer_idx {
                    dispatch_dense_gemv_bn1(rec, &ple_w.key_proj, &ple_emb_v, &ple_key_v, rows)?;
                    dispatch_dense_gemv_bn1(rec, &ple_w.value_proj, &ple_emb_v, &ple_val_v, rows)?;
                    k_elem::grouped_rms_norm(
                        rec,
                        &hyper_v,
                        &ple_w.norm_query,
                        &ple_qn_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    rec.memory_barrier()?;
                    k_elem::grouped_rms_norm(
                        rec,
                        &ple_key_v,
                        &ple_w.norm_key,
                        &ple_kn_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    rec.memory_barrier()?;
                    // Verify's `blk_ple::gate` expects single-row slices (`PLE_HIDDEN` for value).
                    blk_ple::gate(
                        rec,
                        &ple_kn_v,
                        &ple_qn_v,
                        &ple_val_v,
                        &ple_gated_v,
                        &ple_gates_v,
                    )?;
                    rec.memory_barrier()?;
                    k_elem::grouped_rms_norm(
                        rec,
                        &ple_gated_v,
                        &ple_w.norm_conv,
                        &ple_norm_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    rec.memory_barrier()?;
                    let conv_w_view = gpu_tensor_as_bufview(&ple_w.conv_weight);
                    match (active_slots_v, row_starts_v, row_lens_v) {
                        (Some(a_v), Some(s_v), Some(l_v)) => {
                            if save_ckpts
                                && let Some(tape_ple) = pool
                                    .spec_ckpt_tape
                                    .as_ref()
                                    .and_then(|t| t.ple_conv.as_ref())
                            {
                                batch_slots::ple_conv1d_packed_ckpt(
                                    rec,
                                    &ple_norm_v,
                                    &conv_w_view,
                                    ple_states,
                                    &ple_conv_v,
                                    a_v,
                                    s_v,
                                    l_v,
                                    tape_ple,
                                    0,
                                    num_active,
                                    rows,
                                )?;
                            } else {
                                batch_slots::ple_conv1d_packed(
                                    rec,
                                    &ple_norm_v,
                                    &conv_w_view,
                                    ple_states,
                                    &ple_conv_v,
                                    a_v,
                                    s_v,
                                    l_v,
                                    num_active,
                                    rows,
                                )?;
                            }
                        }
                        _ => {
                            batch_slots::ple_conv1d(
                                rec,
                                &ple_norm_v,
                                &conv_w_view,
                                ple_states,
                                &ple_conv_v,
                                &slots_v,
                                rows,
                            )?;
                        }
                    }
                    rec.memory_barrier()?;
                    k_elem::silu(rec, &ple_conv_v, &ple_act_v)?;
                    rec.memory_barrier()?;
                    k_elem::add_rp(rec, &ple_gated_v, &ple_act_v, &ple_out_v)?;
                    rec.memory_barrier()?;
                    k_elem::add_rp(rec, &hyper_v, &ple_out_v, &hyper_v)?;
                    rec.memory_barrier()?;
                }
            }

            // 2. Attention HC read (internal barrier between down and up)
            if use_hc_sgm {
                dispatch_hc_read_sgm_m8(
                    rec,
                    &lw.attn_hc.norm,
                    &lw.attn_hc.down,
                    &lw.attn_hc.up,
                    lw.attn_hc.inject.as_ref(),
                    &hyper_v,
                    &hc_normed_t_v,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                )?;
            } else {
                dispatch_hc_read(
                    rec,
                    &lw.attn_hc.norm,
                    &lw.attn_hc.down,
                    &lw.attn_hc.up,
                    lw.attn_hc.inject.as_ref(),
                    &hyper_v,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                    rows,
                )?;
            }
            rec.memory_barrier()?;

            // 3. GDN or QSA (slot-indexed!)
            if let Some(gw) = lw.gdn.as_ref() {
                let gidx = pool.gdn_index[&layer_idx];
                dispatch_qmv_wide(rec, &gw.in_proj_qkv, &hc_mixed_v, &gdn_qkv_v, rows)?;
                dispatch_qmv_wide(rec, &gw.in_proj_z, &hc_mixed_v, &gdn_z_v, rows)?;
                dispatch_qmv_wide(rec, &gw.in_proj_b, &hc_mixed_v, &gdn_b_v, rows)?;
                dispatch_qmv_wide(rec, &gw.in_proj_a, &hc_mixed_v, &gdn_a_v, rows)?;
                rec.memory_barrier()?;
                let conv_w_view = gpu_tensor_as_bufview(&gw.conv_weight);
                match (active_slots_v, row_starts_v, row_lens_v) {
                    (Some(a_v), Some(s_v), Some(l_v)) => {
                        if save_ckpts && let Some(tape) = pool.spec_ckpt_tape.as_ref() {
                            batch_slots::gdn_conv1d_packed_ckpt(
                                rec,
                                &gdn_qkv_v,
                                &conv_w_view,
                                &pool.gdn_conv[gidx],
                                &gdn_conv_v,
                                a_v,
                                s_v,
                                l_v,
                                &tape.gdn_conv[gidx],
                                0,
                                num_active,
                                rows,
                            )?;
                        } else {
                            batch_slots::gdn_conv1d_packed(
                                rec,
                                &gdn_qkv_v,
                                &conv_w_view,
                                &pool.gdn_conv[gidx],
                                &gdn_conv_v,
                                a_v,
                                s_v,
                                l_v,
                                num_active,
                                rows,
                            )?;
                        }
                    }
                    _ => {
                        batch_slots::gdn_conv1d(
                            rec,
                            &gdn_qkv_v,
                            &conv_w_view,
                            &pool.gdn_conv[gidx],
                            &gdn_conv_v,
                            &slots_v,
                            rows,
                        )?;
                    }
                }
                k_gdn::gates(
                    rec,
                    &gdn_a_v,
                    &gdn_b_v,
                    &gw.a_log,
                    &gw.dt_bias,
                    &gdn_g_v,
                    &gdn_beta_v,
                    &gdn_aplus_v,
                    &gdn_sp_v,
                )?;
                rec.memory_barrier()?;
                k_elem::silu(rec, &gdn_conv_v, &gdn_act_v)?;
                blk_gdn::compute_g_precise(rec, &gdn_sp_v, &gw.a_log, &gdn_g_v)?;
                rec.memory_barrier()?;
                blk_gdn::l2norm_precise(
                    rec,
                    &gdn_act_v,
                    &gdn_q_l2_v,
                    &gdn_q_v,
                    &gdn_k_v,
                    &gdn_v_v,
                    rows,
                )?;
                rec.memory_barrier()?;
                match (active_slots_v, row_starts_v, row_lens_v) {
                    (Some(a_v), Some(s_v), Some(l_v)) => {
                        if save_ckpts && let Some(tape) = pool.spec_ckpt_tape.as_ref() {
                            batch_slots::gdn_recurrence_packed_ckpt(
                                rec,
                                &gdn_q_v,
                                &gdn_k_v,
                                &gdn_v_v,
                                &gdn_g_v,
                                &gdn_beta_v,
                                &pool.gdn_rec[gidx],
                                &gdn_y_v,
                                a_v,
                                s_v,
                                l_v,
                                &tape.gdn_rec[gidx],
                                0,
                                num_active,
                                rows,
                            )?;
                        } else {
                            batch_slots::gdn_recurrence_packed(
                                rec,
                                &gdn_q_v,
                                &gdn_k_v,
                                &gdn_v_v,
                                &gdn_g_v,
                                &gdn_beta_v,
                                &pool.gdn_rec[gidx],
                                &gdn_y_v,
                                a_v,
                                s_v,
                                l_v,
                                num_active,
                                rows,
                            )?;
                        }
                    }
                    _ => {
                        batch_slots::gdn_recurrence(
                            rec,
                            &gdn_q_v,
                            &gdn_k_v,
                            &gdn_v_v,
                            &gdn_g_v,
                            &gdn_beta_v,
                            &pool.gdn_rec[gidx],
                            &gdn_y_v,
                            &slots_v,
                            rows,
                        )?;
                    }
                }
                rec.memory_barrier()?;
                rec.dispatch(
                    &PipelineKey::new(KERNEL_GDN_NORM_GATE),
                    &[
                        (gdn_y_v.buffer(), gdn_y_v.offset()),
                        (gdn_z_v.buffer(), gdn_z_v.offset()),
                        (gw.norm_weight.buffer(), gw.norm_weight.offset),
                        (gdn_gated_v.buffer(), gdn_gated_v.offset()),
                    ],
                    &[GDN_RMS_EPS.to_bits()],
                    4,
                    DispatchShape::linear(rows * GDN_VALUE_HEADS, 32),
                )?;
                rec.memory_barrier()?;
                dispatch_qmv_wide(rec, &gw.out_proj, &gdn_gated_v, &block_out_v, rows)?;
                rec.memory_barrier()?;
            } else if let Some(qw) = lw.qsa.as_ref() {
                let qidx = pool.qsa_index[&layer_idx];
                dispatch_qmv_wide(rec, &qw.q_proj, &hc_mixed_v, &qsa_qp_v, rows)?;
                dispatch_qmv_wide(rec, &qw.k_proj, &hc_mixed_v, &qsa_kr_v, rows)?;
                dispatch_qmv_wide(rec, &qw.v_proj, &hc_mixed_v, &qsa_v_v, rows)?;
                rec.memory_barrier()?;
                k_attn::split_q_gate(rec, &qsa_qp_v, &qsa_qr_v, &qsa_gate_v, QSA_HEADS)?;
                k_attn::norm_rope_partial(
                    rec,
                    &qsa_kr_v,
                    &qw.k_norm,
                    &qsa_kpost_v,
                    &rope_v,
                    QSA_KV_HEADS,
                    RMS_NORM_EPS,
                )?;
                rec.memory_barrier()?;
                k_attn::norm_rope_partial(
                    rec,
                    &qsa_qr_v,
                    &qw.q_norm,
                    &qsa_qpost_v,
                    &rope_v,
                    QSA_HEADS,
                    RMS_NORM_EPS,
                )?;
                if !pool.qsa_kcache.is_empty() {
                    batch_slots::kv_append(
                        rec,
                        &qsa_kpost_v,
                        &qsa_v_v,
                        &pool.qsa_kcache[qidx],
                        &pool.qsa_vcache[qidx],
                        &slots_v,
                        &pos_v,
                        QSA_KV_HEADS,
                        pool.cap_tokens,
                        rows,
                    )?;
                }
                // Paged-KV write: single batched dispatch per QSA layer for BF16,
                // per-row fallback for int8.
                if let Some(paged) = pool.paged_kv.as_ref() {
                    if paged.int8_layers.is_empty() {
                        paged.layers[qidx].append_batched(
                            rec,
                            &crate::paged_kv::BatchedAppendArgs {
                                k_in: &qsa_kpost_v,
                                v_in: &qsa_v_v,
                                page_tables: &paged.flat_page_table,
                                slot_ids: &slots_v,
                                positions: &pos_v,
                                rows,
                                pages_per: paged.pages_per,
                            },
                        )?;
                    } else {
                        let kv_elems = QSA_KV_HEADS * QSA_HEAD_DIM;
                        for (row, &s) in slot_ids_exp.iter().enumerate() {
                            let slot = s as usize;
                            let pos = positions_exp[row] as usize;
                            let mut k_row = qsa_kpost_v.clone();
                            k_row.rebind(qsa_kpost_v.offset() + row * kv_elems * 4, kv_elems, 4);
                            let mut v_row = qsa_v_v.clone();
                            v_row.rebind(qsa_v_v.offset() + row * kv_elems * 4, kv_elems, 4);
                            paged.int8_layers[qidx].append(
                                rec,
                                &k_row,
                                &v_row,
                                &paged.page_table_bufs[slot],
                                pos,
                                1,
                            )?;
                        }
                    }
                }
                rec.memory_barrier()?;
                // Attention read path: paged (`LLMH_KV_ONDEMAND=1` or
                // `LLMH_PAGED_KV_READ=1`) or the default contiguous read.
                if (pool.qsa_kcache.is_empty() || crate::paged_kv::paged_kv_read_enabled())
                    && let Some(paged) = pool.paged_kv.as_ref()
                {
                    if paged.int8_layers.is_empty()
                        && let (Some(split_o), Some(split_ml)) =
                            (pool.qsa_split_o.as_ref(), pool.qsa_split_ml.as_ref())
                    {
                        let max_visible = positions_exp
                            .iter()
                            .map(|&p| p as usize + 1)
                            .max()
                            .unwrap_or(1);
                        batch_slots::sdpa_vector_paged_splitk(
                            rec,
                            &batch_slots::PagedSplitKArgs {
                                q: &qsa_qpost_v,
                                k_pages: &paged.layers[qidx].k_pages,
                                v_pages: &paged.layers[qidx].v_pages,
                                out: &qsa_att_v,
                                part_o: split_o,
                                part_ml: split_ml,
                                slot_ids_u32: &slots_v,
                                positions_u32: &pos_v,
                                page_tables_u32: &paged.flat_page_table,
                                heads: QSA_HEADS,
                                kv_heads: QSA_KV_HEADS,
                                pages_per: paged.pages_per,
                                page_tokens: crate::paged_kv::PAGE_TOKENS,
                                cap_tokens: pool.cap_tokens,
                                max_visible,
                                scale: qsa_scale,
                                rows,
                            },
                        )?;
                    } else {
                        let q_elems = QSA_HEADS * QSA_HEAD_DIM;
                        for (row, &s) in slot_ids_exp.iter().enumerate() {
                            let slot = s as usize;
                            let kv_len = positions_exp[row] as usize + 1;
                            let mut q_row = qsa_qpost_v.clone();
                            q_row.rebind(qsa_qpost_v.offset() + row * q_elems * 4, q_elems, 4);
                            let mut att_row = qsa_att_v.clone();
                            att_row.rebind(qsa_att_v.offset() + row * q_elems * 4, q_elems, 4);
                            if !paged.int8_layers.is_empty() {
                                paged.int8_layers[qidx].sdpa_vector(
                                    rec,
                                    &q_row,
                                    &att_row,
                                    &paged.page_table_bufs[slot],
                                    QSA_HEADS,
                                    kv_len,
                                    qsa_scale,
                                )?;
                            } else {
                                paged.layers[qidx].sdpa_vector(
                                    rec,
                                    &q_row,
                                    &att_row,
                                    &paged.page_table_bufs[slot],
                                    QSA_HEADS,
                                    kv_len,
                                    qsa_scale,
                                )?;
                            }
                        }
                    }
                } else if let (Some(split_o), Some(split_ml)) =
                    (pool.qsa_split_o.as_ref(), pool.qsa_split_ml.as_ref())
                {
                    // Split-K (flash-decoding): caps > 2048, or <= 2048 with
                    // LLMH_BATCH_SPLITK_SMALL=1 (partials allocated by the pool).
                    let max_visible = positions_exp
                        .iter()
                        .map(|&p| p as usize + 1)
                        .max()
                        .unwrap_or(1);
                    if splitk_r2 && max_visible >= 512 {
                        batch_slots::sdpa_vector_splitk_r2(
                            rec,
                            &qsa_qpost_v,
                            &pool.qsa_kcache[qidx],
                            &pool.qsa_vcache[qidx],
                            &qsa_att_v,
                            split_o,
                            split_ml,
                            &slots_v,
                            &pos_v,
                            &sdpa_pairs_v,
                            n_sdpa_pairs,
                            QSA_HEADS,
                            QSA_KV_HEADS,
                            pool.cap_tokens,
                            max_visible,
                            qsa_scale,
                            rows,
                        )?;
                    } else {
                        batch_slots::sdpa_vector_splitk(
                            rec,
                            &qsa_qpost_v,
                            &pool.qsa_kcache[qidx],
                            &pool.qsa_vcache[qidx],
                            &qsa_att_v,
                            split_o,
                            split_ml,
                            &slots_v,
                            &pos_v,
                            QSA_HEADS,
                            QSA_KV_HEADS,
                            pool.cap_tokens,
                            max_visible,
                            qsa_scale,
                            rows,
                            splitk_gqa,
                        )?;
                    }
                } else {
                    // Fast path (cap <= 2048): original kernel, bit-identical.
                    batch_slots::sdpa_vector(
                        rec,
                        &qsa_qpost_v,
                        &pool.qsa_kcache[qidx],
                        &pool.qsa_vcache[qidx],
                        &qsa_att_v,
                        &slots_v,
                        &pos_v,
                        QSA_HEADS,
                        QSA_KV_HEADS,
                        pool.cap_tokens,
                        qsa_scale,
                        rows,
                    )?;
                }
                rec.memory_barrier()?;
                k_attn::qsa_output_gate(rec, &qsa_att_v, &qsa_gate_v, &qsa_att_v)?;
                rec.memory_barrier()?;
                dispatch_qmv_wide(rec, &qw.o_proj, &qsa_att_v, &block_out_v, rows)?;
                rec.memory_barrier()?;
            }

            // 4. Attention HC write
            blk_hc::hc_write(
                rec,
                &hyper_v,
                &block_out_v,
                &hc_inj_v,
                &hyper_v,
                PLE_FLAT,
                GDN_HIDDEN,
                HC_STREAMS,
            )?;
            rec.memory_barrier()?;

            // 5. MLP HC read (internal barrier between down and up)
            if use_hc_sgm {
                dispatch_hc_read_sgm_m8(
                    rec,
                    &lw.mlp_hc.norm,
                    &lw.mlp_hc.down,
                    &lw.mlp_hc.up,
                    lw.mlp_hc.inject.as_ref(),
                    &hyper_v,
                    &hc_normed_t_v,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                )?;
            } else {
                dispatch_hc_read(
                    rec,
                    &lw.mlp_hc.norm,
                    &lw.mlp_hc.down,
                    &lw.mlp_hc.up,
                    lw.mlp_hc.inject.as_ref(),
                    &hyper_v,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                    rows,
                )?;
            }
            rec.memory_barrier()?;

            // 6. MoE (deduplicated routed experts overlapped with shared MLP!)
            let mw = &lw.moe;
            let shared_kernel = match rows {
                2 => KERNEL_SHARED_GATE_UP_M2,
                3 => KERNEL_SHARED_GATE_UP_M3,
                4 => KERNEL_SHARED_GATE_UP_M4,
                5 => "k_verify_shared_gate_up_swiglu_m5",
                6 => "k_verify_shared_gate_up_swiglu_m6",
                7 => "k_verify_shared_gate_up_swiglu_m7",
                8 => "k_verify_shared_gate_up_swiglu_m8",
                9 => "k_verify_shared_gate_up_swiglu_m9",
                10 => "k_verify_shared_gate_up_swiglu_m10",
                11 => "k_verify_shared_gate_up_swiglu_m11",
                12 => "k_verify_shared_gate_up_swiglu_m12",
                13 => "k_verify_shared_gate_up_swiglu_m13",
                14 => "k_verify_shared_gate_up_swiglu_m14",
                15 => "k_verify_shared_gate_up_swiglu_m15",
                16 => "k_verify_shared_gate_up_swiglu_m16",
                _ => unreachable!(),
            };
            dispatch_qmv_wide(rec, &mw.router, &hc_mixed_v, &moe_rlog_v, rows)?;
            rec.dispatch(
                &PipelineKey::new(shared_kernel),
                &[
                    (hc_mixed_v.buffer(), hc_mixed_v.offset()),
                    (mw.shared_gate.weight.buffer(), mw.shared_gate.weight.offset),
                    (mw.shared_gate.scales.buffer(), mw.shared_gate.scales.offset),
                    (mw.shared_gate.biases.buffer(), mw.shared_gate.biases.offset),
                    (mw.shared_up.weight.buffer(), mw.shared_up.weight.offset),
                    (mw.shared_up.scales.buffer(), mw.shared_up.scales.offset),
                    (mw.shared_up.biases.buffer(), mw.shared_up.biases.offset),
                    (
                        mw.shared_switch.weight.buffer(),
                        mw.shared_switch.weight.offset,
                    ),
                    (
                        mw.shared_switch.scales.buffer(),
                        mw.shared_switch.scales.offset,
                    ),
                    (
                        mw.shared_switch.biases.buffer(),
                        mw.shared_switch.biases.offset,
                    ),
                    (moe_shid_v.buffer(), moe_shid_v.offset()),
                    (moe_sgain_v.buffer(), moe_sgain_v.offset()),
                ],
                &[
                    MOE_HIDDEN as u32,
                    MOE_INTERMEDIATE as u32,
                    mw.shared_gate.group_size as u32,
                ],
                12,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: MOE_INTERMEDIATE.div_ceil(4) + 1,
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            )?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new("k_batch_router_select"),
                &[
                    (moe_rlog_v.buffer(), moe_rlog_v.offset()),
                    (moe_id_v.buffer(), moe_id_v.offset()),
                    (moe_ia_v.buffer(), moe_ia_v.offset()),
                    (moe_wa_v.buffer(), moe_wa_v.offset()),
                    (moe_wd_v.buffer(), moe_wd_v.offset()),
                    (self.ws.moe_uniq.buffer(), self.ws.moe_uniq.offset()),
                ],
                &[NUM_EXPERTS as u32, TOP_K as u32, rows as u32],
                6,
                DispatchShape::linear(1, rows * 64),
            )?;
            dispatch_qmv_wide(rec, &mw.shared_down, &moe_shid_v, &moe_sout_v, rows)?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new("k_batch_moe_gate_up_swiglu"),
                &[
                    (hc_mixed_v.buffer(), hc_mixed_v.offset()),
                    (mw.expert_gate.weight.buffer(), mw.expert_gate.weight.offset),
                    (mw.expert_gate.scales.buffer(), mw.expert_gate.scales.offset),
                    (mw.expert_gate.biases.buffer(), mw.expert_gate.biases.offset),
                    (mw.expert_up.weight.buffer(), mw.expert_up.weight.offset),
                    (mw.expert_up.scales.buffer(), mw.expert_up.scales.offset),
                    (mw.expert_up.biases.buffer(), mw.expert_up.biases.offset),
                    (self.ws.moe_uniq.buffer(), self.ws.moe_uniq.offset()),
                    (moe_hid_v.buffer(), moe_hid_v.offset()),
                ],
                &[
                    MOE_HIDDEN as u32,
                    MOE_INTERMEDIATE as u32,
                    mw.expert_gate.group_size as u32,
                    TOP_K as u32,
                ],
                9,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: pairs,
                        height: MOE_INTERMEDIATE.div_ceil(4),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            )?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new("k_batch_moe_down"),
                &[
                    (moe_hid_v.buffer(), moe_hid_v.offset()),
                    (mw.expert_down.weight.buffer(), mw.expert_down.weight.offset),
                    (mw.expert_down.scales.buffer(), mw.expert_down.scales.offset),
                    (mw.expert_down.biases.buffer(), mw.expert_down.biases.offset),
                    (self.ws.moe_uniq.buffer(), self.ws.moe_uniq.offset()),
                    (moe_eout_v.buffer(), moe_eout_v.offset()),
                ],
                &[
                    MOE_INTERMEDIATE as u32,
                    MOE_HIDDEN as u32,
                    mw.expert_down.group_size as u32,
                ],
                6,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: pairs,
                        height: MOE_HIDDEN.div_ceil(8),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            )?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new(KERNEL_MOE_COMBINE),
                &[
                    (moe_eout_v.buffer(), moe_eout_v.offset()),
                    (moe_wa_v.buffer(), moe_wa_v.offset()),
                    (moe_sout_v.buffer(), moe_sout_v.offset()),
                    (moe_sgain_v.buffer(), moe_sgain_v.offset()),
                    (block_out_v.buffer(), block_out_v.offset()),
                ],
                &[TOP_K as u32, MOE_HIDDEN as u32],
                5,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: MOE_HIDDEN.div_ceil(256),
                        height: rows,
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                },
            )?;
            rec.memory_barrier()?;

            // 7. MLP HC write
            blk_hc::hc_write(
                rec,
                &hyper_v,
                &block_out_v,
                &hc_inj_v,
                &hyper_v,
                PLE_FLAT,
                GDN_HIDDEN,
                HC_STREAMS,
            )?;
            rec.memory_barrier()?;
        }

        // 8. Top head: mixer + wide lm_head + argmax
        if use_hc_sgm {
            dispatch_hc_read_sgm_m8(
                rec,
                &self.top_hc.norm,
                &self.top_hc.down,
                &self.top_hc.up,
                None,
                &hyper_v,
                &hc_normed_t_v,
                &hc_mix_v,
                &hc_inj_v,
                &hc_rms_v,
                &top_mixed_v,
            )?;
        } else {
            dispatch_hc_read(
                rec,
                &self.top_hc.norm,
                &self.top_hc.down,
                &self.top_hc.up,
                None,
                &hyper_v,
                &hc_mix_v,
                &hc_inj_v,
                &hc_rms_v,
                &top_mixed_v,
                rows,
            )?;
        }
        rec.memory_barrier()?;
        dispatch_qmv_wide(rec, &self.lm_head, &top_mixed_v, &top_logits_v, rows)?;
        rec.memory_barrier()?;
        blk_top::argmax(
            rec,
            &top_logits_v,
            &self.ws.top_argmax,
            &top_tok_v,
            &top_max_v,
            self.vocab,
            rows,
        )
    }

    /// Profile one step without advancing `pool.positions` / `pool.ple_histories`.
    /// Returns `(summary, per_kernel_gpu_us)` sorted descending by GPU time.
    #[allow(clippy::too_many_arguments)]
    pub fn profile_step_breakdown(
        &mut self,
        pool: &mut BatchSlotPool,
        active_slots: &[u32],
        row_lens: &[u32],
        token_ids: &[u32],
        ple_embeds: Option<&[f32]>,
        packed_mode: bool,
        save_ckpts: bool,
    ) -> Result<(StepProfile, Vec<(String, usize, f64)>)> {
        ensure!(
            active_slots.len() == row_lens.len(),
            "profile_step_breakdown: active_slots len mismatch"
        );
        let rows: usize = row_lens.iter().map(|&l| l as usize).sum();
        ensure!(
            token_ids.len() == rows
                && (MIN_BATCH_DECODE_ROWS..=MAX_BATCH_DECODE_ROWS).contains(&rows),
            "profile_step_breakdown: rows {rows} mismatch"
        );
        let mut slot_ids_exp = Vec::with_capacity(rows);
        let mut positions_exp = Vec::with_capacity(rows);
        let mut row_starts = Vec::with_capacity(active_slots.len());
        let mut cursor = 0u32;
        for (s, &slot) in active_slots.iter().enumerate() {
            let si = slot as usize;
            let base_pos = pool.positions[si];
            let len = row_lens[s];
            row_starts.push(cursor);
            for k in 0..len {
                slot_ids_exp.push(slot);
                positions_exp.push(base_pos + k);
            }
            cursor += len;
        }
        if save_ckpts && packed_mode {
            pool.ensure_spec_ckpt_tape(&self.ctx, rows.saturating_sub(active_slots.len()))?;
        }
        if pool.ple_layer.is_some() {
            let dst = &mut self.ws.ple_emb.as_f32_mut()[..rows * PLE_EMBED_DIM];
            if let Some(src) = ple_embeds {
                ensure!(src.len() == rows * PLE_EMBED_DIM, "ple_embeds len mismatch");
                dst.copy_from_slice(src);
            } else {
                dst.fill(0.0);
            }
        }
        let mut tokens_v = slice_f32(&self.ws.tokens, 0, rows)?;
        let mut slots_v = slice_f32(&self.ws.slot_ids, 0, rows)?;
        let mut pos_v = slice_f32(&self.ws.positions, 0, rows)?;
        let mut rope_v = slice_f32(&self.ws.rope_tables, 0, rows * QSA_ROTARY_DIM)?;
        fill_u32(&mut tokens_v, token_ids)?;
        fill_u32(&mut slots_v, &slot_ids_exp)?;
        fill_u32(&mut pos_v, &positions_exp)?;
        fill_rope_tables(&mut rope_v, &positions_exp)?;
        let n_sdpa_pairs = {
            let mut pairs_v = slice_f32(&self.ws.sdpa_pairs, 0, rows * 2)?;
            fill_sdpa_pairs(&mut pairs_v, &slot_ids_exp)?
        };

        let (row_starts_v, row_lens_v, active_slots_v, num_active) = if packed_mode {
            let n = active_slots.len();
            let mut s_v = slice_f32(&self.ws.row_starts, 0, n)?;
            let mut l_v = slice_f32(&self.ws.row_lens, 0, n)?;
            let mut a_v = slice_f32(&self.ws.active_slots, 0, n)?;
            fill_u32(&mut s_v, &row_starts)?;
            fill_u32(&mut l_v, row_lens)?;
            fill_u32(&mut a_v, active_slots)?;
            (Some(s_v), Some(l_v), Some(a_v), n)
        } else {
            (None, None, None, 0)
        };

        let concurrent = batch_concurrent_enabled();
        let make_rec = || {
            if concurrent {
                let mut r = Recorder::new_concurrent(&self.ctx, &self.pipelines);
                r.set_unretained_references(true);
                r
            } else {
                Recorder::new(&self.ctx, &self.pipelines)
            }
        };
        // Warmup full step
        {
            let mut rec = make_rec();
            rec.begin_step()?;
            self.encode_step_dispatches(
                &mut rec,
                pool,
                &slot_ids_exp,
                &positions_exp,
                rows,
                n_sdpa_pairs,
                (
                    active_slots_v.as_ref(),
                    row_starts_v.as_ref(),
                    row_lens_v.as_ref(),
                    num_active,
                ),
                save_ckpts,
            )?;
            rec.commit_and_wait()?;
        }

        // Timed full steps (median of 5)
        let mut wall_s = [0.0f64; 5];
        let mut gpu_s = [0.0f64; 5];
        let mut enc_s = [0.0f64; 5];
        let mut end_s = [0.0f64; 5];
        let mut dispatches = 0usize;
        let mut barriers = 0usize;
        for i in 0..5 {
            let t0 = std::time::Instant::now();
            let mut rec = make_rec();
            rec.begin_step()?;
            self.encode_step_dispatches(
                &mut rec,
                pool,
                &slot_ids_exp,
                &positions_exp,
                rows,
                n_sdpa_pairs,
                (
                    active_slots_v.as_ref(),
                    row_starts_v.as_ref(),
                    row_lens_v.as_ref(),
                    num_active,
                ),
                save_ckpts,
            )?;
            rec.commit_and_wait()?;
            wall_s[i] = t0.elapsed().as_secs_f64() * 1e3;
            gpu_s[i] = rec.gpu_seconds().unwrap_or(0.0) * 1e3;
            let st = rec.stats();
            enc_s[i] = st.encode_ms();
            end_s[i] = st.end_encoding_ns as f64 / 1e6;
            dispatches = st.dispatches;
            barriers = st.barriers;
        }
        for arr in [&mut wall_s, &mut gpu_s, &mut enc_s, &mut end_s] {
            arr.sort_by(|a, b| a.total_cmp(b));
        }

        // Capture dispatches once and profile each kernel group on GPU
        let mut cap = Recorder::new_capture(&self.ctx, &self.pipelines);
        cap.begin_step()?;
        self.encode_step_dispatches(
            &mut cap,
            pool,
            &slot_ids_exp,
            &positions_exp,
            rows,
            n_sdpa_pairs,
            (
                active_slots_v.as_ref(),
                row_starts_v.as_ref(),
                row_lens_v.as_ref(),
                num_active,
            ),
            save_ckpts,
        )?;
        let captured = cap.take_captured();
        let mut grouped: std::collections::HashMap<
            String,
            Vec<backend::recorder::ResolvedDispatch>,
        > = std::collections::HashMap::new();
        for item in captured {
            let name = item.kernel_name.clone();
            grouped.entry(name).or_default().push(
                backend::recorder::ResolvedDispatch::from_captured(item, false),
            );
        }
        let mut per_kernel = Vec::with_capacity(grouped.len());
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        for (name, subset) in grouped {
            let n_disp = subset.len();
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
            per_kernel.push((name, n_disp, samples[1]));
        }
        per_kernel.sort_by(|a, b| b.2.total_cmp(&a.2));

        let summary = StepProfile {
            wall_ms: wall_s[2],
            gpu_ms: gpu_s[2],
            encode_ms: enc_s[2],
            end_encoding_ms: end_s[2],
            dispatches,
            barriers,
        };
        Ok((summary, per_kernel))
    }
}

/// Median timing summary from [`BatchEngine::profile_step_breakdown`].
#[derive(Debug, Clone, Copy)]
pub struct StepProfile {
    pub wall_ms: f64,
    pub gpu_ms: f64,
    pub encode_ms: f64,
    pub end_encoding_ms: f64,
    pub dispatches: usize,
    pub barriers: usize,
}

fn gpu_tensor_as_bufview(t: &GpuTensor) -> BufView {
    BufView::from_tensor(t)
}
