//! V14 verify — `VerifyState`: workspaces, checkpoints e montagem dos planos.
//!
//! - **Camada:** strategies (verify); monta planos (`plan`)
//!   sobre blocos e kernels. A execução por passo, o rollback e os perfis
//!   ficam em [`execute`] (submódulo, mesmo `impl VerifyState`).
//! - **Responsabilidade:** [`LayerStateRef`], [`VerifyState`] e
//!   `VerifyState::{build, build_opts, plan_stats, idxp_outputs}`.
//! - **Quem pode depender:** `metal_engine` (runtime) via `crate::verify`.
//! - **Paridade:** `tests/v14_verify.rs`, `tests/idxj_verify_identity.rs`
//!   (hash), `tests/idxc_plan.rs`.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::recorder::CapturedDispatch;
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use model::gdn::{
    GDN_CONV_DIM, GDN_HEAD_DIM, GDN_HIDDEN, GDN_KEY_DIM, GDN_VALUE_DIM, GDN_VALUE_HEADS,
};
use model::model40::NUM_LAYERS;
use model::moe_block::{
    HIDDEN as MOE_HIDDEN, INTERMEDIATE as MOE_INTERMEDIATE, NUM_EXPERTS, TOP_K,
};
use model::ple::{PLE_CONV_STATE_LEN, PLE_EMBED_DIM, PLE_FLAT, PLE_HIDDEN, PLE_STREAMS};
use model::qsa::{HEAD_DIM as QSA_HEAD_DIM, NUM_HEADS as QSA_HEADS, NUM_KV_HEADS as QSA_KV_HEADS};
use objc2::rc::autoreleasepool;
use objc2_metal::MTLSize;

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_gdn::{GDN_CHECKPOINT_LEN, GDN_RMS_EPS, GdnStateGpu};
use crate::blk_hc::HC_STREAMS;
use crate::blk_ple::{self, PleBlock};
use crate::blk_qsa::BlkQsa;
use crate::blk_top::{ArgmaxScratch, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE, MIXER_BASE};
use crate::host_prof;
use crate::k_attn::{self, QSA_Q_STREAM, QSA_ROTARY_DIM, TwoPassScratch, sub_f32};
use crate::k_elem::{self, RMS_NORM_EPS};
use crate::k_gdn;
use crate::k_qmv::Qmat;
use crate::pack::{GpuPack, GpuTensor};
use crate::plan::{self, ScheduledPlan};

use super::kernels::*;
use super::result::*;
use super::weights::*;

mod execute;

// ------------------------------------------------------------ VerifyState

/// Borrowed view of each trunk layer's persistent GPU state needed by `VerifyState::build`.
pub enum LayerStateRef<'a> {
    Gdn {
        state: &'a GdnStateGpu,
        ple: Option<&'a PleBlock<'static>>,
    },
    Qsa {
        block: &'a BlkQsa,
    },
}

/// Lazily initialized verification workspaces, checkpoint buffers, and
/// pre-resolved concurrent plans for `r = 2, 3, 4`.
pub struct VerifyState {
    pipelines: PipelineCache,
    #[allow(dead_code)]
    arena: Arena,
    tokens: BufView,
    hyper: BufView,
    rope_tables: BufView,
    ple_embedding: BufView,
    ple_conv_ckpt: Option<BufView>,
    gdn_ckpts: Vec<(usize, BufView)>,
    moe_idx_asc: Vec<BufView>,
    top_logits: BufView,
    top_tokens: BufView,
    top_max_vals: BufView,
    plans_1pass: [ScheduledPlan; 3],
    plans_2pass: [ScheduledPlan; 3],
    /// IDXo: PLE-gated plans `(plan, first gated dispatch)`, indexed like
    /// `plans_1pass`/`plans_2pass`; built only when chaining is on.
    gated_1pass: Vec<(ScheduledPlan, usize)>,
    gated_2pass: Vec<(ScheduledPlan, usize)>,
    /// S8c: lazily allocated GPU top-k scratch `(k, scratch, out_vals, out_idxs)`.
    topk_scratch: Option<(usize, crate::blk_top::TopkScratch, BufView, BufView)>,
    vocab_size: usize,
    last_rows: usize,
    last_rollback_ms: Option<f64>,
    /// IDXj: whether the latest verify wrote GDN recurrent checkpoint slot 0.
    last_keep_slot0: bool,
}

/// IDXg (diagnóstico A/B): `LLMH_VERIFY_DENSE=1` força o verify denso antigo
/// mesmo com o indexer ligado.
fn verify_dense_forced() -> bool {
    crate::config::verify_dense()
}

/// S9 (default ON; kill-switch `LLMH_VERIFY_GDN_FUSE=0`): funde
/// `k_verify_gdn_recurrence_ckpt` + `k_verify_gdn_norm_gate` em um único
/// dispatch `k_verify_gdn_recurrence_norm_gate` (bit-exato, ver
/// `synthetic_gdn_rec_norm_gate_matches_separate`; A/B 3/3 +1.4%..+1.9%).
fn verify_gdn_fuse_enabled() -> bool {
    std::env::var("LLMH_VERIFY_GDN_FUSE").as_deref() != Ok("0")
}

/// IDXg: scratch do indexer no verify esparso (`[MAX_VERIFY_ROWS, ...]`).
struct VerifyIndexScratch {
    qk: BufView,
    q: BufView,
    scores: BufView,
    ids: BufView,
    valid: BufView,
}

// SAFETY: Metal objects are only accessed behind `&mut self` on `MetalEngine`.
unsafe impl Send for VerifyState {}

impl VerifyState {
    /// IDXp: GPU views of the latest verify's per-row argmax tokens (u32)
    /// and pre-mixer hidden rows (f32, `PLE_FLAT` per row), for the chained
    /// next draft. Valid until the next verify is encoded.
    pub fn idxp_outputs(&self) -> (&BufView, &BufView) {
        (&self.top_tokens, &self.hyper)
    }

    /// Allocate verify workspaces + per-row GDN/PLE checkpoints and compile
    /// pre-resolved concurrent plans for `r = 2, 3, 4` (both 1-pass and 2-pass SDPA).
    ///
    /// Recebe um contexto do runtime (`MetalContext`) em vez de importar
    /// `metal_engine` diretamente. O plano é montado uma vez e reexecutado por passo.
    pub fn build(
        ctx: &MetalContext,
        gpu_pack: &GpuPack,
        embed_weight: &GpuTensor,
        embed_scales: &GpuTensor,
        embed_biases: &GpuTensor,
        vocab_size: usize,
        layers: &[LayerStateRef<'_>],
    ) -> Result<Self> {
        Self::build_opts(
            ctx,
            gpu_pack,
            embed_weight,
            embed_scales,
            embed_biases,
            vocab_size,
            layers,
            idxo_chain_enabled(),
        )
    }

    /// [`Self::build`] with IDXo `chain`: also build the PLE-gated plans
    /// used by [`Self::execute_chained`].
    #[allow(clippy::too_many_arguments)]
    pub fn build_opts(
        ctx: &MetalContext,
        gpu_pack: &GpuPack,
        embed_weight: &GpuTensor,
        embed_scales: &GpuTensor,
        embed_biases: &GpuTensor,
        vocab_size: usize,
        layers: &[LayerStateRef<'_>],
        chain: bool,
    ) -> Result<Self> {
        ensure!(
            layers.len() == NUM_LAYERS,
            "verify: expected {NUM_LAYERS} layers"
        );
        let pipelines = pipeline_cache(ctx).context("compile V14 verify pipeline cache")?;
        let mut arena = Arena::new(&ctx.device);

        let cap = MAX_VERIFY_ROWS;
        let tokens = arena.alloc(cap, ElementType::U32)?;
        let embedded = arena.alloc_f32(cap * GDN_HIDDEN)?;
        let hyper = arena.alloc_f32(cap * PLE_FLAT)?;
        let block_out = arena.alloc_f32(cap * GDN_HIDDEN)?;
        let rope_tables = arena.alloc_f32(cap * QSA_ROTARY_DIM)?;

        // HC scratch
        let hc_mix = arena.alloc_f32(cap * 256)?;
        let hc_inject = arena.alloc_f32(cap * HC_STREAMS)?;
        let hc_rms = arena.alloc_f32(cap * HC_STREAMS)?;
        let hc_mixed = arena.alloc_f32(cap * GDN_HIDDEN)?;

        // PLE scratch + checkpoints
        let ple_embedding = arena.alloc_f32(cap * PLE_EMBED_DIM)?;
        let ple_key = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_value = arena.alloc_f32(cap * PLE_HIDDEN)?;
        let ple_key_norm = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_query_norm = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_gates = arena.alloc_f32(cap * PLE_STREAMS)?;
        let ple_gated = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_normed = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_conv = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_act = arena.alloc_f32(cap * PLE_FLAT)?;
        let ple_out = arena.alloc_f32(cap * PLE_FLAT)?;
        let has_ple = layers
            .iter()
            .any(|l| matches!(l, LayerStateRef::Gdn { ple: Some(_), .. }));
        let ple_conv_ckpt = if has_ple {
            Some(arena.alloc_f32(cap * PLE_CONV_STATE_LEN * PLE_FLAT)?)
        } else {
            None
        };

        // GDN scratch + per-layer checkpoints (30 * 4 * 548,864 f32 = 263 MB)
        let gdn_qkv = arena.alloc_f32(cap * GDN_CONV_DIM)?;
        let gdn_z = arena.alloc_f32(cap * GDN_VALUE_DIM)?;
        let gdn_a = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_b = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_q = arena.alloc_f32(cap * GDN_KEY_DIM)?;
        let gdn_k = arena.alloc_f32(cap * GDN_KEY_DIM)?;
        let gdn_v = arena.alloc_f32(cap * GDN_VALUE_DIM)?;
        let gdn_g = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_beta = arena.alloc_f32(cap * GDN_VALUE_HEADS)?;
        let gdn_y = arena.alloc_f32(cap * GDN_VALUE_DIM)?;
        let gdn_gated = arena.alloc_f32(cap * GDN_VALUE_DIM)?;

        let mut gdn_ckpts = Vec::with_capacity(30);
        for (layer_idx, layer) in layers.iter().enumerate() {
            if matches!(layer, LayerStateRef::Gdn { .. }) {
                let ckpt = arena.alloc_f32(cap * GDN_CHECKPOINT_LEN)?;
                gdn_ckpts.push((layer_idx, ckpt));
            }
        }

        // QSA scratch
        let qsa_q_proj = arena.alloc_f32(cap * QSA_HEADS * QSA_Q_STREAM)?;
        let qsa_q_raw = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_q_post = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_gate = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_k_raw = arena.alloc_f32(cap * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_k_post = arena.alloc_f32(cap * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_v = arena.alloc_f32(cap * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let qsa_att = arena.alloc_f32(cap * QSA_HEADS * QSA_HEAD_DIM)?;
        let qsa_two_pass = TwoPassScratch::new(&mut arena, cap, QSA_HEADS)?;

        // IDXg: scratch do indexer para o verify esparso (compartilhado entre
        // as camadas QSA; o escalonador honra os hazards WAR/RAW). Só existe
        // quando alguma camada tem o indexer anexado.
        let idx_scratch = {
            let mut found: Option<(crate::k_index::IndexDims, usize, usize)> = None;
            for layer in layers {
                if let LayerStateRef::Qsa { block } = layer
                    && let Some(ix) = block.indexer_refs()
                {
                    let max_blocks = ix.cache.cap_tokens().div_ceil(ix.dims.ratio).max(1);
                    found = Some(match found {
                        Some((d, mb, tk)) => (d, mb.max(max_blocks), tk.max(ix.top_k)),
                        None => (ix.dims, max_blocks, ix.top_k),
                    });
                }
            }
            match found {
                Some((dims, max_blocks, top_k)) => {
                    let width = (dims.n_heads + 1) * dims.head_dim;
                    Some(VerifyIndexScratch {
                        qk: arena.alloc_f32(cap * width)?,
                        q: arena.alloc_f32(cap * dims.n_heads * dims.head_dim)?,
                        scores: arena.alloc_f32(cap * max_blocks)?,
                        ids: arena.alloc(cap * top_k, ElementType::U32)?,
                        valid: arena.alloc(cap * top_k, ElementType::U32)?,
                    })
                }
                None => None,
            }
        };

        // MoE scratch (per-layer `idx_asc` for zero-overhead U(r) inspection)
        let moe_router_logits = arena.alloc_f32(cap * NUM_EXPERTS)?;
        let moe_idx_desc = arena.alloc(cap * TOP_K, ElementType::U32)?;
        let moe_uniq_table = arena.alloc(384, ElementType::U32)?;
        let moe_w_asc = arena.alloc_f32(cap * TOP_K)?;
        let moe_w_desc = arena.alloc_f32(cap * TOP_K)?;
        let moe_hidden = arena.alloc_f32(cap * TOP_K * MOE_INTERMEDIATE)?;
        let moe_experts_out = arena.alloc_f32(cap * TOP_K * MOE_HIDDEN)?;
        let moe_shared_hidden = arena.alloc_f32(cap * MOE_INTERMEDIATE)?;
        let moe_shared_gain = arena.alloc_f32(cap)?;
        let moe_shared_out = arena.alloc_f32(cap * MOE_HIDDEN)?;
        let mut moe_idx_asc = Vec::with_capacity(NUM_LAYERS);
        for _ in 0..NUM_LAYERS {
            moe_idx_asc.push(arena.alloc(cap * TOP_K, ElementType::U32)?);
        }

        // Top head scratch
        let top_mixed = arena.alloc_f32(cap * GDN_HIDDEN)?;
        let top_logits = arena.alloc_f32(cap * vocab_size)?;
        let top_tokens = arena.alloc(cap, ElementType::U32)?;
        let top_max_vals = arena.alloc_f32(cap)?;
        let top_argmax = ArgmaxScratch::new(&mut arena, cap, vocab_size)?;

        // Open weight views once for plan capture.
        let top_mixer_w = VerifyHcWeights::open(gpu_pack, MIXER_BASE, false)?;
        let lm_head_w = Qmat::open(gpu_pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;

        struct LayerWeights {
            attn_hc: VerifyHcWeights,
            mlp_hc: VerifyHcWeights,
            moe: VerifyMoeWeights,
            ple: Option<VerifyPleWeights>,
            gdn: Option<VerifyGdnWeights>,
            qsa: Option<VerifyQsaWeights>,
        }

        let mut layer_weights = Vec::with_capacity(NUM_LAYERS);
        for (layer_idx, layer) in layers.iter().enumerate() {
            let base = format!("language_model.model.layers.{layer_idx}");
            let attn_hc =
                VerifyHcWeights::open(gpu_pack, &format!("{base}.attn_hyper_connection"), true)?;
            let mlp_hc =
                VerifyHcWeights::open(gpu_pack, &format!("{base}.mlp_hyper_connection"), true)?;
            let moe = VerifyMoeWeights::open(gpu_pack, layer_idx)?;
            let (ple, gdn, qsa) = match layer {
                LayerStateRef::Gdn { ple, .. } => (
                    if ple.is_some() {
                        Some(VerifyPleWeights::open(gpu_pack, layer_idx)?)
                    } else {
                        None
                    },
                    Some(VerifyGdnWeights::open(gpu_pack, layer_idx)?),
                    None,
                ),
                LayerStateRef::Qsa { .. } => (
                    None,
                    None,
                    Some(VerifyQsaWeights::open(gpu_pack, layer_idx)?),
                ),
            };
            layer_weights.push(LayerWeights {
                attn_hc,
                mlp_hc,
                moe,
                ple,
                gdn,
                qsa,
            });
        }

        // Capture and schedule concurrent plans for r = 2, 3, 4 (both 1-pass and 2-pass).
        let mut plans_1pass_vec = Vec::with_capacity(3);
        let mut plans_2pass_vec = Vec::with_capacity(3);
        let mut gated_1pass = Vec::new();
        let mut gated_2pass = Vec::new();

        for rows in MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS {
            let mut tok_view = tokens.clone();
            tok_view.rebind(tokens.offset(), rows, 4);
            let emb_view = sub_f32(&embedded, rows * GDN_HIDDEN)?;
            let hyper_view = sub_f32(&hyper, rows * PLE_FLAT)?;
            let block_out_view = sub_f32(&block_out, rows * GDN_HIDDEN)?;
            let rope_view = sub_f32(&rope_tables, rows * QSA_ROTARY_DIM)?;

            let hc_mix_v = sub_f32(&hc_mix, rows * 256)?;
            let hc_inj_v = sub_f32(&hc_inject, rows * HC_STREAMS)?;
            let hc_rms_v = sub_f32(&hc_rms, rows * HC_STREAMS)?;
            let hc_mixed_v = sub_f32(&hc_mixed, rows * GDN_HIDDEN)?;

            let ple_emb_v = sub_f32(&ple_embedding, rows * PLE_EMBED_DIM)?;
            let ple_key_v = sub_f32(&ple_key, rows * PLE_FLAT)?;
            let ple_val_v = sub_f32(&ple_value, rows * PLE_HIDDEN)?;
            let ple_kn_v = sub_f32(&ple_key_norm, rows * PLE_FLAT)?;
            let ple_qn_v = sub_f32(&ple_query_norm, rows * PLE_FLAT)?;
            let ple_gates_v = sub_f32(&ple_gates, rows * PLE_STREAMS)?;
            let ple_gated_v = sub_f32(&ple_gated, rows * PLE_FLAT)?;
            let ple_norm_v = sub_f32(&ple_normed, rows * PLE_FLAT)?;
            let ple_conv_v = sub_f32(&ple_conv, rows * PLE_FLAT)?;
            let ple_act_v = sub_f32(&ple_act, rows * PLE_FLAT)?;
            let ple_out_v = sub_f32(&ple_out, rows * PLE_FLAT)?;

            let gdn_qkv_v = sub_f32(&gdn_qkv, rows * GDN_CONV_DIM)?;
            let gdn_z_v = sub_f32(&gdn_z, rows * GDN_VALUE_DIM)?;
            let gdn_a_v = sub_f32(&gdn_a, rows * GDN_VALUE_HEADS)?;
            let gdn_b_v = sub_f32(&gdn_b, rows * GDN_VALUE_HEADS)?;
            let gdn_q_v = sub_f32(&gdn_q, rows * GDN_KEY_DIM)?;
            let gdn_k_v = sub_f32(&gdn_k, rows * GDN_KEY_DIM)?;
            let gdn_v_v = sub_f32(&gdn_v, rows * GDN_VALUE_DIM)?;
            let gdn_g_v = sub_f32(&gdn_g, rows * GDN_VALUE_HEADS)?;
            let gdn_beta_v = sub_f32(&gdn_beta, rows * GDN_VALUE_HEADS)?;
            let gdn_y_v = sub_f32(&gdn_y, rows * GDN_VALUE_DIM)?;
            let gdn_gated_v = sub_f32(&gdn_gated, rows * GDN_VALUE_DIM)?;

            let qsa_qp_v = sub_f32(&qsa_q_proj, rows * QSA_HEADS * QSA_Q_STREAM)?;
            let qsa_qr_v = sub_f32(&qsa_q_raw, rows * QSA_HEADS * QSA_HEAD_DIM)?;
            let qsa_qpost_v = sub_f32(&qsa_q_post, rows * QSA_HEADS * QSA_HEAD_DIM)?;
            let qsa_gate_v = sub_f32(&qsa_gate, rows * QSA_HEADS * QSA_HEAD_DIM)?;
            let qsa_kr_v = sub_f32(&qsa_k_raw, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
            let qsa_kpost_v = sub_f32(&qsa_k_post, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
            let qsa_v_v = sub_f32(&qsa_v, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
            let qsa_att_v = sub_f32(&qsa_att, rows * QSA_HEADS * QSA_HEAD_DIM)?;

            let pairs = rows * TOP_K;
            let moe_rlog_v = sub_f32(&moe_router_logits, rows * NUM_EXPERTS)?;
            let mut moe_id_v = moe_idx_desc.clone();
            moe_id_v.rebind(moe_idx_desc.offset(), pairs, 4);
            let moe_wa_v = sub_f32(&moe_w_asc, pairs)?;
            let moe_wd_v = sub_f32(&moe_w_desc, pairs)?;
            let moe_hid_v = sub_f32(&moe_hidden, pairs * MOE_INTERMEDIATE)?;
            let moe_eout_v = sub_f32(&moe_experts_out, pairs * MOE_HIDDEN)?;
            let moe_shid_v = sub_f32(&moe_shared_hidden, rows * MOE_INTERMEDIATE)?;
            let moe_sgain_v = sub_f32(&moe_shared_gain, rows)?;
            let moe_sout_v = sub_f32(&moe_shared_out, rows * MOE_HIDDEN)?;

            let top_mixed_v = sub_f32(&top_mixed, rows * GDN_HIDDEN)?;
            let top_logits_v = sub_f32(&top_logits, rows * vocab_size)?;
            let mut top_tok_v = top_tokens.clone();
            top_tok_v.rebind(top_tokens.offset(), rows, 4);
            let top_max_v = sub_f32(&top_max_vals, rows)?;

            let mut cap_rec = Recorder::new_capture(ctx, &pipelines);
            cap_rec.begin_step()?;
            k_elem::embed_rows(
                &mut cap_rec,
                embed_weight,
                embed_scales,
                embed_biases,
                &tok_view,
                &emb_view,
                GDN_HIDDEN,
            )?;
            k_elem::tile_embed(&mut cap_rec, &emb_view, &hyper_view, GDN_HIDDEN, HC_STREAMS)?;

            let mut two_pass_pairs: Vec<[CapturedDispatch; 2]> = Vec::with_capacity(10);
            let mut gdn_pos = 0usize;

            for (layer_idx, (layer_ref, lw)) in layers.iter().zip(&layer_weights).enumerate() {
                // 1. Optional PLE
                if let (
                    LayerStateRef::Gdn {
                        ple: Some(ple_blk), ..
                    },
                    Some(ple_w),
                ) = (layer_ref, lw.ple.as_ref())
                {
                    let ple_ckpt = ple_conv_ckpt
                        .as_ref()
                        .context("PLE checkpoint buffer missing")?;
                    dispatch_dense_gemv_bn1(
                        &mut cap_rec,
                        &ple_w.key_proj,
                        &ple_emb_v,
                        &ple_key_v,
                        rows,
                    )?;
                    dispatch_dense_gemv_bn1(
                        &mut cap_rec,
                        &ple_w.value_proj,
                        &ple_emb_v,
                        &ple_val_v,
                        rows,
                    )?;
                    k_elem::grouped_rms_norm(
                        &mut cap_rec,
                        &ple_key_v,
                        &ple_w.norm_key,
                        &ple_kn_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    k_elem::grouped_rms_norm(
                        &mut cap_rec,
                        &hyper_view,
                        &ple_w.norm_query,
                        &ple_qn_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    blk_ple::gate(
                        &mut cap_rec,
                        &ple_kn_v,
                        &ple_qn_v,
                        &ple_val_v,
                        &ple_gated_v,
                        &ple_gates_v,
                    )?;
                    k_elem::grouped_rms_norm(
                        &mut cap_rec,
                        &ple_gated_v,
                        &ple_w.norm_conv,
                        &ple_norm_v,
                        PLE_HIDDEN,
                        blk_ple::RMS_EPS,
                    )?;
                    cap_rec.dispatch(
                        &PipelineKey::new(KERNEL_PLE_CONV1D_CKPT),
                        &[
                            (ple_norm_v.buffer(), ple_norm_v.offset()),
                            (ple_w.conv_weight.buffer(), ple_w.conv_weight.offset),
                            (ple_blk.conv_state().buffer(), ple_blk.conv_state().offset()),
                            (ple_conv_v.buffer(), ple_conv_v.offset()),
                            (ple_ckpt.buffer(), ple_ckpt.offset()),
                        ],
                        &[rows as u32],
                        5,
                        DispatchShape::linear(PLE_FLAT.div_ceil(256), 256),
                    )?;
                    k_elem::silu(&mut cap_rec, &ple_conv_v, &ple_act_v)?;
                    k_elem::add_rp(&mut cap_rec, &ple_gated_v, &ple_act_v, &ple_out_v)?;
                    k_elem::add_rp(&mut cap_rec, &hyper_view, &ple_out_v, &hyper_view)?;
                }

                // 2. Attention HC read
                dispatch_hc_read(
                    &mut cap_rec,
                    &lw.attn_hc.norm,
                    &lw.attn_hc.down,
                    &lw.attn_hc.up,
                    lw.attn_hc.inject.as_ref(),
                    &hyper_view,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                    rows,
                )?;

                // 3. GDN or QSA
                match layer_ref {
                    LayerStateRef::Gdn { state, .. } => {
                        let gw = lw.gdn.as_ref().context("GDN weights missing")?;
                        let (_, ckpt_buf) = &gdn_ckpts[gdn_pos];
                        gdn_pos += 1;
                        dispatch_qmv_wide(
                            &mut cap_rec,
                            &gw.in_proj_qkv,
                            &hc_mixed_v,
                            &gdn_qkv_v,
                            rows,
                        )?;
                        dispatch_qmv_wide(
                            &mut cap_rec,
                            &gw.in_proj_z,
                            &hc_mixed_v,
                            &gdn_z_v,
                            rows,
                        )?;
                        dispatch_qmv_wide(
                            &mut cap_rec,
                            &gw.in_proj_b,
                            &hc_mixed_v,
                            &gdn_b_v,
                            rows,
                        )?;
                        dispatch_qmv_wide(
                            &mut cap_rec,
                            &gw.in_proj_a,
                            &hc_mixed_v,
                            &gdn_a_v,
                            rows,
                        )?;

                        cap_rec.dispatch(
                            &PipelineKey::new(KERNEL_GDN_PRE_CKPT),
                            &[
                                (gdn_qkv_v.buffer(), gdn_qkv_v.offset()),
                                (gw.conv_weight.buffer(), gw.conv_weight.offset),
                                (state.conv.buffer(), state.conv.offset()),
                                (gdn_a_v.buffer(), gdn_a_v.offset()),
                                (gdn_b_v.buffer(), gdn_b_v.offset()),
                                (gw.a_log.buffer(), gw.a_log.offset),
                                (gw.dt_bias.buffer(), gw.dt_bias.offset),
                                (gdn_q_v.buffer(), gdn_q_v.offset()),
                                (gdn_k_v.buffer(), gdn_k_v.offset()),
                                (gdn_v_v.buffer(), gdn_v_v.offset()),
                                (gdn_g_v.buffer(), gdn_g_v.offset()),
                                (gdn_beta_v.buffer(), gdn_beta_v.offset()),
                                (ckpt_buf.buffer(), ckpt_buf.offset()),
                            ],
                            &[
                                k_gdn::q_scale().to_bits(),
                                k_gdn::L2_EPS.to_bits(),
                                rows as u32,
                                GDN_CHECKPOINT_LEN as u32,
                            ],
                            13,
                            DispatchShape::linear(17, 32),
                        )?;

                        if verify_gdn_fuse_enabled() {
                            // S9 opt-in: fused recurrence + norm+gate (1 dispatch,
                            // 0 recompute, sem write-back de `y`). `params[2]` é
                            // `keep_slot0`, patchado em runtime por `execute.rs`.
                            cap_rec.dispatch(
                                &PipelineKey::new(KERNEL_GDN_RECURRENCE_NORM_GATE),
                                &[
                                    (gdn_q_v.buffer(), gdn_q_v.offset()),
                                    (gdn_k_v.buffer(), gdn_k_v.offset()),
                                    (gdn_v_v.buffer(), gdn_v_v.offset()),
                                    (gdn_g_v.buffer(), gdn_g_v.offset()),
                                    (gdn_beta_v.buffer(), gdn_beta_v.offset()),
                                    (state.rec.buffer(), state.rec.offset()),
                                    (gdn_z_v.buffer(), gdn_z_v.offset()),
                                    (gw.norm_weight.buffer(), gw.norm_weight.offset),
                                    (ckpt_buf.buffer(), ckpt_buf.offset()),
                                    (gdn_gated_v.buffer(), gdn_gated_v.offset()),
                                ],
                                &[
                                    rows as u32,
                                    GDN_CHECKPOINT_LEN as u32,
                                    1,
                                    GDN_RMS_EPS.to_bits(),
                                ],
                                10,
                                DispatchShape::linear(GDN_VALUE_HEADS, 512),
                            )?;
                        } else {
                            cap_rec.dispatch(
                                &PipelineKey::new(KERNEL_GDN_RECURRENCE_CKPT),
                                &[
                                    (gdn_q_v.buffer(), gdn_q_v.offset()),
                                    (gdn_k_v.buffer(), gdn_k_v.offset()),
                                    (gdn_v_v.buffer(), gdn_v_v.offset()),
                                    (gdn_g_v.buffer(), gdn_g_v.offset()),
                                    (gdn_beta_v.buffer(), gdn_beta_v.offset()),
                                    (state.rec.buffer(), state.rec.offset()),
                                    (gdn_y_v.buffer(), gdn_y_v.offset()),
                                    (ckpt_buf.buffer(), ckpt_buf.offset()),
                                ],
                                &[rows as u32, GDN_CHECKPOINT_LEN as u32, 1],
                                8,
                                DispatchShape::linear(GDN_VALUE_HEADS * GDN_HEAD_DIM, 32),
                            )?;

                            cap_rec.dispatch(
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
                        }

                        dispatch_qmv_wide(
                            &mut cap_rec,
                            &gw.out_proj,
                            &gdn_gated_v,
                            &block_out_view,
                            rows,
                        )?;
                    }
                    LayerStateRef::Qsa { block } => {
                        let qw = lw.qsa.as_ref().context("QSA weights missing")?;
                        let keys = block.cache().keys().clone();
                        let values = block.cache().values().clone();

                        dispatch_qmv_wide(&mut cap_rec, &qw.q_proj, &hc_mixed_v, &qsa_qp_v, rows)?;
                        dispatch_qmv_wide(&mut cap_rec, &qw.k_proj, &hc_mixed_v, &qsa_kr_v, rows)?;
                        dispatch_qmv_wide(&mut cap_rec, &qw.v_proj, &hc_mixed_v, &qsa_v_v, rows)?;

                        k_attn::split_q_gate(
                            &mut cap_rec,
                            &qsa_qp_v,
                            &qsa_qr_v,
                            &qsa_gate_v,
                            QSA_HEADS,
                        )?;
                        k_attn::norm_rope_partial(
                            &mut cap_rec,
                            &qsa_qr_v,
                            &qw.q_norm,
                            &qsa_qpost_v,
                            &rope_view,
                            QSA_HEADS,
                            RMS_NORM_EPS,
                        )?;
                        k_attn::norm_rope_partial(
                            &mut cap_rec,
                            &qsa_kr_v,
                            &qw.k_norm,
                            &qsa_kpost_v,
                            &rope_view,
                            QSA_KV_HEADS,
                            RMS_NORM_EPS,
                        )?;

                        // KV append (token0 patched at runtime via ScheduledPlan::patch_position)
                        let kv_pairs = (rows * QSA_KV_HEADS * QSA_HEAD_DIM) / 2;
                        cap_rec.dispatch(
                            &PipelineKey::new(k_attn::KERNEL_KV_APPEND),
                            &[
                                (qsa_kpost_v.buffer(), qsa_kpost_v.offset()),
                                (qsa_v_v.buffer(), qsa_v_v.offset()),
                                (keys.buffer(), keys.offset),
                                (values.buffer(), values.offset),
                            ],
                            &[QSA_KV_HEADS as u32, 0u32, kv_pairs as u32],
                            4,
                            DispatchShape::linear(kv_pairs.div_ceil(256), 256),
                        )?;

                        let sparse_ix = if verify_dense_forced() {
                            None
                        } else {
                            block.indexer_refs()
                        };
                        if let Some(ix) = sparse_ix {
                            // IDXg: atenção esparsa multi-linha com o indexer
                            // da camada, gravando chaves cruas/blocos no MESMO
                            // cache do decode. Posições via `patch_position`:
                            // prep_pool_multi (Pos0), score_bf16 (IndexScore),
                            // topk (IndexTopk) e sparse 2-pass (Pos0Plus1).
                            let idx = idx_scratch
                                .as_ref()
                                .context("verify: scratch do indexer ausente")?;
                            let dims = ix.dims;
                            let width = (dims.n_heads + 1) * dims.head_dim;
                            let qk_v = sub_f32(&idx.qk, rows * width)?;
                            let q_v = sub_f32(&idx.q, rows * dims.n_heads * dims.head_dim)?;
                            dispatch_qmv_wide(
                                &mut cap_rec,
                                &ix.weights.proj,
                                &hc_mixed_v,
                                &qk_v,
                                rows,
                            )?;
                            crate::k_index::prep_pool_multi(
                                &mut cap_rec,
                                &dims,
                                &qk_v,
                                &BufView::from_tensor(&ix.weights.q_norm),
                                &BufView::from_tensor(&ix.weights.k_norm),
                                &q_v,
                                ix.cache,
                                0,
                                rows,
                            )?;
                            crate::k_index::score_blocks_bf16(
                                &mut cap_rec,
                                &dims,
                                &q_v,
                                ix.cache.pooled_bf16(),
                                &idx.scores,
                                rows,
                                0,
                                0,
                            )?;
                            crate::k_index::topk_blocks_parallel(
                                &mut cap_rec,
                                &idx.scores,
                                &idx.ids,
                                &idx.valid,
                                rows,
                                1,
                                ix.top_k,
                            )?;
                            let sparse_args = k_attn::SparseArgs {
                                q: &qsa_qpost_v,
                                keys: &keys,
                                values: &values,
                                out: &qsa_att_v,
                                block_ids: &idx.ids,
                                block_valid: &idx.valid,
                                heads: QSA_HEADS,
                                kv_heads: QSA_KV_HEADS,
                                kv_len: rows,
                                rows,
                                top_k: ix.top_k,
                                ratio: dims.ratio,
                            };
                            k_attn::sdpa_sparse_2pass_opt(
                                &mut cap_rec,
                                &sparse_args,
                                &qsa_two_pass,
                            )?;
                            k_attn::qsa_output_gate(
                                &mut cap_rec,
                                &qsa_att_v,
                                &qsa_gate_v,
                                &qsa_att_v,
                            )?;
                            dispatch_qmv_wide(
                                &mut cap_rec,
                                &qw.o_proj,
                                &qsa_att_v,
                                &block_out_view,
                                rows,
                            )?;
                        } else {
                            // 1-pass SDPA (pos0 patched at runtime)
                            let sdpa_1pass_args = k_attn::SdpaArgs {
                                q: &qsa_qpost_v,
                                keys: &keys,
                                values: &values,
                                out: &qsa_att_v,
                                heads: QSA_HEADS,
                                kv_heads: QSA_KV_HEADS,
                                kv_len: rows,
                                pos0: 0,
                                rows,
                                scratch: &qsa_two_pass,
                            };
                            k_attn::sdpa_vector(&mut cap_rec, &sdpa_1pass_args)?;

                            // Capture 2-pass pair for the 2-pass plan (pos0 >= 1024 - rows)
                            let mut tp_cap = Recorder::new_capture(ctx, &pipelines);
                            let sdpa_2pass_args = k_attn::SdpaArgs {
                                q: &qsa_qpost_v,
                                keys: &keys,
                                values: &values,
                                out: &qsa_att_v,
                                heads: QSA_HEADS,
                                kv_heads: QSA_KV_HEADS,
                                kv_len: k_attn::SDPA_2PASS_MIN_KEYS,
                                pos0: k_attn::SDPA_2PASS_MIN_KEYS - rows,
                                rows,
                                scratch: &qsa_two_pass,
                            };
                            k_attn::sdpa_vector_2pass(&mut tp_cap, &sdpa_2pass_args)?;
                            let mut tp_items = tp_cap.take_captured();
                            ensure!(
                                tp_items.len() == 2,
                                "verify: expected 2 dispatches from sdpa_vector_2pass"
                            );
                            let pass2 = tp_items.pop().expect("sdpa_vector_2pass pass2");
                            let pass1 = tp_items.pop().expect("sdpa_vector_2pass pass1");
                            two_pass_pairs.push([pass1, pass2]);

                            k_attn::qsa_output_gate(
                                &mut cap_rec,
                                &qsa_att_v,
                                &qsa_gate_v,
                                &qsa_att_v,
                            )?;
                            dispatch_qmv_wide(
                                &mut cap_rec,
                                &qw.o_proj,
                                &qsa_att_v,
                                &block_out_view,
                                rows,
                            )?;
                        }
                    }
                }

                // 4. Attention HC write
                crate::blk_hc::hc_write(
                    &mut cap_rec,
                    &hyper_view,
                    &block_out_view,
                    &hc_inj_v,
                    &hyper_view,
                    PLE_FLAT,
                    GDN_HIDDEN,
                    HC_STREAMS,
                )?;

                // 5. MLP HC read
                dispatch_hc_read(
                    &mut cap_rec,
                    &lw.mlp_hc.norm,
                    &lw.mlp_hc.down,
                    &lw.mlp_hc.up,
                    lw.mlp_hc.inject.as_ref(),
                    &hyper_view,
                    &hc_mix_v,
                    &hc_inj_v,
                    &hc_rms_v,
                    &hc_mixed_v,
                    rows,
                )?;

                // 6. MoE (router + routed experts + shared expert + combine)
                let mw = &lw.moe;
                let mut layer_ia = moe_idx_asc[layer_idx].clone();
                layer_ia.rebind(moe_idx_asc[layer_idx].offset(), pairs, 4);

                dispatch_qmv_wide(&mut cap_rec, &mw.router, &hc_mixed_v, &moe_rlog_v, rows)?;
                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_ROUTER_SELECT),
                    &[
                        (moe_rlog_v.buffer(), moe_rlog_v.offset()),
                        (moe_id_v.buffer(), moe_id_v.offset()),
                        (layer_ia.buffer(), layer_ia.offset()),
                        (moe_wa_v.buffer(), moe_wa_v.offset()),
                        (moe_wd_v.buffer(), moe_wd_v.offset()),
                        (moe_uniq_table.buffer(), moe_uniq_table.offset()),
                    ],
                    &[NUM_EXPERTS as u32, TOP_K as u32, rows as u32],
                    6,
                    DispatchShape::linear(1, rows * 64),
                )?;

                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_MOE_GATE_UP_SWIGLU),
                    &[
                        (hc_mixed_v.buffer(), hc_mixed_v.offset()),
                        (mw.expert_gate.weight.buffer(), mw.expert_gate.weight.offset),
                        (mw.expert_gate.scales.buffer(), mw.expert_gate.scales.offset),
                        (mw.expert_gate.biases.buffer(), mw.expert_gate.biases.offset),
                        (mw.expert_up.weight.buffer(), mw.expert_up.weight.offset),
                        (mw.expert_up.scales.buffer(), mw.expert_up.scales.offset),
                        (mw.expert_up.biases.buffer(), mw.expert_up.biases.offset),
                        (moe_uniq_table.buffer(), moe_uniq_table.offset()),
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

                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_MOE_DOWN),
                    &[
                        (moe_hid_v.buffer(), moe_hid_v.offset()),
                        (mw.expert_down.weight.buffer(), mw.expert_down.weight.offset),
                        (mw.expert_down.scales.buffer(), mw.expert_down.scales.offset),
                        (mw.expert_down.biases.buffer(), mw.expert_down.biases.offset),
                        (moe_uniq_table.buffer(), moe_uniq_table.offset()),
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

                let shared_kernel = match rows {
                    2 => KERNEL_SHARED_GATE_UP_M2,
                    3 => KERNEL_SHARED_GATE_UP_M3,
                    4 => KERNEL_SHARED_GATE_UP_M4,
                    _ => unreachable!(),
                };
                cap_rec.dispatch(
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
                dispatch_qmv_wide(
                    &mut cap_rec,
                    &mw.shared_down,
                    &moe_shid_v,
                    &moe_sout_v,
                    rows,
                )?;

                cap_rec.dispatch(
                    &PipelineKey::new(KERNEL_MOE_COMBINE),
                    &[
                        (moe_eout_v.buffer(), moe_eout_v.offset()),
                        (moe_wa_v.buffer(), moe_wa_v.offset()),
                        (moe_sout_v.buffer(), moe_sout_v.offset()),
                        (moe_sgain_v.buffer(), moe_sgain_v.offset()),
                        (block_out_view.buffer(), block_out_view.offset()),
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

                // 7. MLP HC write
                crate::blk_hc::hc_write(
                    &mut cap_rec,
                    &hyper_view,
                    &block_out_view,
                    &hc_inj_v,
                    &hyper_view,
                    PLE_FLAT,
                    GDN_HIDDEN,
                    HC_STREAMS,
                )?;
            }

            // 8. Top head: mixer + wide lm_head + argmax
            dispatch_hc_read(
                &mut cap_rec,
                &top_mixer_w.norm,
                &top_mixer_w.down,
                &top_mixer_w.up,
                None,
                &hyper_view,
                &hc_mix_v,
                &hc_inj_v,
                &hc_rms_v,
                &top_mixed_v,
                rows,
            )?;
            dispatch_qmv_wide(&mut cap_rec, &lm_head_w, &top_mixed_v, &top_logits_v, rows)?;
            crate::blk_top::argmax(
                &mut cap_rec,
                &top_logits_v,
                &top_argmax,
                &top_tok_v,
                &top_max_v,
                vocab_size,
                rows,
            )?;

            let captured_1pass = cap_rec.take_captured();
            let captured_2pass = plan::splice_two_pass_sdpa(&captured_1pass, two_pass_pairs)?;
            if chain {
                let gate = (ple_embedding.buffer(), ple_embedding.offset());
                let g1 = plan::schedule_concurrent_gated(captured_1pass.clone(), gate);
                let g2 = plan::schedule_concurrent_gated(captured_2pass.clone(), gate);
                if has_ple {
                    ensure!(
                        g1.1 < g1.0.dispatches.len() && g2.1 < g2.0.dispatches.len(),
                        "IDXo: verify r={rows} has no PLE-gated dispatch"
                    );
                }
                gated_1pass.push(g1);
                gated_2pass.push(g2);
            }
            let plan_1pass = plan::schedule_concurrent(captured_1pass);
            let plan_2pass = plan::schedule_concurrent(captured_2pass);
            ensure!(
                plan_1pass.unknown_kernels == 0 && plan_2pass.unknown_kernels == 0,
                "VerifyState r={rows} encountered unknown kernels ({} / {})",
                plan_1pass.unknown_kernels,
                plan_2pass.unknown_kernels
            );
            plans_1pass_vec.push(plan_1pass);
            plans_2pass_vec.push(plan_2pass);
        }

        let [p1_2, p1_3, p1_4] = plans_1pass_vec
            .try_into()
            .ok()
            .context("expected 3 1-pass verify plans")?;
        let [p2_2, p2_3, p2_4] = plans_2pass_vec
            .try_into()
            .ok()
            .context("expected 3 2-pass verify plans")?;

        Ok(Self {
            pipelines,
            arena,
            tokens,
            hyper,
            rope_tables,
            ple_embedding,
            ple_conv_ckpt,
            gdn_ckpts,
            moe_idx_asc,
            top_logits,
            top_tokens,
            top_max_vals,
            plans_1pass: [p1_2, p1_3, p1_4],
            plans_2pass: [p2_2, p2_3, p2_4],
            gated_1pass,
            gated_2pass,
            topk_scratch: None,
            vocab_size,
            last_rows: 0,
            last_rollback_ms: None,
            last_keep_slot0: true,
        })
    }

    /// Plan summary `(dispatches_1pass, waves_1pass, barriers_1pass)` for width `r`.
    pub fn plan_stats(&self, rows: usize) -> Option<(usize, usize, usize)> {
        if !(MIN_VERIFY_ROWS..=MAX_VERIFY_ROWS).contains(&rows) {
            return None;
        }
        let p = &self.plans_1pass[rows - MIN_VERIFY_ROWS];
        Some((p.dispatches.len(), p.waves, p.barriers))
    }
}
