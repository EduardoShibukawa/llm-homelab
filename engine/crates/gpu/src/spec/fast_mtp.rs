//! V15 spec — `FastMtp`: cabeça MTP no contexto do trunk (estado e montagem).
//!
//! - **Camada:** strategies (spec); monta planos concorrentes
//!   (`plan`) sobre `mtp`, blocos e kernels. Fonte MSL própria
//!   em `spec/fast_mtp/{idxp,idxm_seed}.metal` (byte a byte as antigas
//!   `r#"…"#`).
//! - **Responsabilidade:** constantes/chaves IDXm/IDXp, `SeedBatch`,
//!   `FrspecState`, `PlanPair`, `FastMtp`, `IdxpChainBufs`, `InFlightDraft`,
//!   `FastMtp::build` e acessores do cache. Semeadura em [`seed`];
//!   histórico e drafts em [`draft`].
//! - **Quem pode depender:** só `spec::engine` (itens `pub(super)`), exceto
//!   `MTP_WINDOW_SLACK`/`mtp_kv_cap_from_env` reexportados por `crate::spec`.
//! - **Paridade:** `tests/v13b_mtp.rs`, `tests/v15_spec.rs`,
//!   `tests/idxg_long_mtp.rs`, `tests/idxp_draft_chain.rs`.

use anyhow::{Context as _, Result, ensure};
use backend::recorder::InFlightCommandBuffer;
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use loader::DType;
use model::model40::MAX_CONTEXT;
use model::mtp::{
    MTP_ATTN_PREFIX, MTP_DENSE_GROUP_SIZE, MTP_GROUP_SIZE, MTP_HIDDEN, MTP_LAYER_PREFIX,
    MTP_MIXER_PREFIX, MTP_MLP_PREFIX, MTP_RMS_NORM_EPS, MTP_STREAMS, MTP_WIDENED,
};
use model::qsa::{HEAD_DIM, NUM_KV_HEADS};
use objc2::rc::autoreleasepool;

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use crate::blk_moe::{MoeBlock, MoeWorkspace, TOP_K};
use crate::blk_qsa::QsaWorkspace;
use crate::blk_top::{ArgmaxScratch, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE, TopkScratch};
use crate::k_attn::{
    KvCacheGpu, QSA_HEAD_DIM, QSA_HEADS, QSA_KV_HEADS, QSA_Q_STREAM, QSA_ROTARY_DIM,
    SDPA_2PASS_MIN_KEYS, SdpaArgs, qsa_output_gate, rope_partial, sdpa_vector, split_q_gate,
    sub_f32,
};
use crate::k_elem::{self, rms_norm_row};
use crate::k_fused::{self, FusionConfig};
use crate::k_qmv::{Qmat, qmv};
use crate::mtp::{self, KERNEL_MTP_RMS_NORM};
use crate::pack::{GpuPack, GpuTensor};
use crate::plan::{
    DecodePlan, FusionScratch, PosPatchKind, ScheduledPlan, clone_plan_with_swaps,
    fuse_captured_dispatches, precompute_rope_tables, schedule_concurrent, splice_two_pass_sdpa,
};

use super::depth::*;
use super::frspec::*;

mod draft;
mod seed;

const EMBED_BASE: &str = "language_model.model.embed_tokens";

/// IDXg: folga da janela deslizante da cabeça MTP. Quando o cache KV da
/// cabeça não tem espaço para as próximas linhas, os tokens mais antigos são
/// descartados até sobrar `cap - MTP_WINDOW_SLACK`; a atenção da cabeça vê
/// então entre `cap - slack` e `cap` tokens recentes (com RoPE absoluto).
pub const MTP_WINDOW_SLACK: usize = 512;

/// IDXm: linhas de histórico por command buffer na semeadura do prefill.
/// Cada linha usa o mesmo plano capturado da história (bit-idêntico ao laço
/// de `MAX_MTP_DEPTH` linhas), só com o staging próprio; com 64 linhas a
/// semeadura de 1.536 linhas faz 24 esperas em vez de 512.
const MTP_SEED_SLOTS: usize = 64;
/// IDXm: rows per command buffer of the batched MTP seed ([`SeedBatch`]).
const MTP_SEED_BATCH_ROWS: usize = 128;
/// IDXm: `k_mtp_rms_norm_shifted` with one threadgroup per row (same body,
/// same reduction order per row, so bit-identical to the single-row kernel).
const KERNEL_IDXM_MTP_RMS_NORM_ROWS: &str = "k_idxm_mtp_rms_norm_shifted_rows";
/// IDXp: chained next draft. `k_idxp_resolve` derives the accepted prefix
/// `h` (leading drafts equal to the verify argmax; the greedy acceptance rule)
/// and the next `last` token on the GPU; `k_idxp_copy_sel` copies a row
/// chosen by `h` (hidden row, RoPE row, position params) word by word.
const IDXP_KERNEL_SOURCE: &str = include_str!("fast_mtp/idxp.metal");

const KERNEL_IDXP_RESOLVE: &str = "k_idxp_resolve";
const KERNEL_IDXP_COPY_SEL: &str = "k_idxp_copy_sel";
/// Stride (u32 words) between GPU-written position params: 256 bytes keeps
/// every `constant` binding offset aligned on any Metal GPU family.
const IDXP_PARAM_STRIDE_WORDS: usize = 64;

/// IDXp: `LLMH_IDXP_DRAFT_CHAIN=0` disables the chained next draft (default on).
pub(super) fn idxp_draft_chain_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| crate::config::idxp_draft_chain())
}

const IDXM_SEED_KERNEL_SOURCE: &str = include_str!("fast_mtp/idxm_seed.metal");

/// IDXm: `LLMH_IDXM_MTP_SEED_PLAN=1` returns the prefill MTP seed to the
/// per-row history plans (pre-batched path).
pub(super) fn idxm_mtp_seed_plan() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| crate::config::idxm_mtp_seed_plan())
}

/// IDXm: weights + row-batched buffers for seeding the MTP KV cache after
/// the trunk prefill. Only the stages whose per-row result does not depend on
/// the row count run batched (embed, row norms, Steel `fc_hidden`, elementwise,
/// k norm/RoPE/append); `fc_embedding` (GEMV at M=1), the HC read (GEMV at
/// M=1) and the k/v projections (qmv) run per row, so the cache is
/// bit-identical to the per-row history plan.
struct SeedBatch {
    rows: usize,
    embed_weight: GpuTensor,
    embed_scales: GpuTensor,
    embed_biases: GpuTensor,
    pre_fc_norm_hidden: GpuTensor,
    pre_fc_norm_embedding: GpuTensor,
    fc_hidden: GpuTensor,
    fc_embedding: GpuTensor,
    k_proj: Qmat,
    v_proj: Qmat,
    k_norm: GpuTensor,
    attn_hc: HcBlock,
    widened: BufView,
    tokens: BufView,
    rope: BufView,
    embedded: BufView,
    hidden_norm: BufView,
    embedding_norm: BufView,
    hidden_proj: BufView,
    embedding_proj: BufView,
    embedding_tile: BufView,
    hyper: BufView,
    mixed: BufView,
    k_raw: BufView,
    k_normed: BufView,
    k_post: BufView,
    v: BufView,
    hc_ws: Vec<HcWorkspace>,
}

/// View of row `row` (`width` f32/u32 elements) of a row-major buffer.
/// Cap do cache KV da cabeça MTP (`LLMH_MTP_KV_CAP`, padrão
/// [`MAX_CONTEXT`] = 2.048). Valores maiores trocam memória/tempo de semeadura
/// por janela de atenção maior (até 32.768).
pub fn mtp_kv_cap_from_env() -> Result<usize> {
    match std::env::var("LLMH_MTP_KV_CAP") {
        Ok(raw) if !raw.trim().is_empty() => {
            let cap: usize = raw
                .trim()
                .parse()
                .with_context(|| format!("LLMH_MTP_KV_CAP inválido: {raw:?}"))?;
            ensure!(
                cap > MTP_WINDOW_SLACK + MAX_MTP_DEPTH * 2 && cap <= crate::k_attn::MAX_KV_CAP,
                "LLMH_MTP_KV_CAP {cap} fora de ({}, {}]",
                MTP_WINDOW_SLACK + MAX_MTP_DEPTH * 2,
                crate::k_attn::MAX_KV_CAP
            );
            Ok(cap)
        }
        _ => Ok(MAX_CONTEXT),
    }
}
const PREPARE_THREADS_MAX: usize = 1024;

/// IDXi: an MTP history+draft command buffer committed but not yet waited.
pub(super) struct InFlightDraft {
    pub(super) buffer: InFlightCommandBuffer,
    pub(super) new_len: usize,
    pub(super) k: usize,
}

// ---------------------------------------------------------------------------
// FastMtp: shared-context, V11b-fused, single-CB chained MTP runner
// ---------------------------------------------------------------------------

/// GPU-side state for the canonical pruned draft head.
#[derive(Debug, Clone)]
struct FrspecState {
    ids: Vec<u32>,
    id_rows: BufView,
    cand_vals: BufView,
    cand_ids: BufView,
    row_logits: BufView,
}

struct PlanPair {
    one_pass: ScheduledPlan,
    two_pass: ScheduledPlan,
}

impl PlanPair {
    fn select_mut(&mut self, pos0: usize) -> &mut ScheduledPlan {
        let plan = if pos0 + 1 >= SDPA_2PASS_MIN_KEYS {
            &mut self.two_pass
        } else {
            &mut self.one_pass
        };
        plan.patch_position(pos0);
        plan
    }

    fn clone_with_swaps(&self, swaps: &[(&BufView, &BufView)]) -> Self {
        Self {
            one_pass: clone_plan_with_swaps(&self.one_pass, swaps),
            two_pass: clone_plan_with_swaps(&self.two_pass, swaps),
        }
    }
}

/// High-performance GPU MTP runner built on the trunk's own `MetalContext` and
/// `GpuPack` (single command queue, single residency set, V11b fused kernels,
/// pre-resolved concurrent DAG plans, and single-CB chained greedy drafting).
pub(super) struct FastMtp {
    pipelines: PipelineCache,
    #[allow(dead_code)]
    arena: Arena,
    pub(super) cache: KvCacheGpu,
    rope_cache: Vec<[f32; QSA_ROTARY_DIM]>,
    /// IDXg: posição absoluta do índice 0 do cache (janela deslizante).
    pos_offset: usize,

    // Staging inputs: up to MAX_MTP_DEPTH pending history rows + draft0 + k drafts.
    hist_widened: Vec<BufView>,
    hist_token: Vec<BufView>,
    draft0_widened: BufView,
    /// `[0]` = `last` token, `[1..=MAX_MTP_DEPTH]` = GPU argmax outputs `d_0..d_{k-1}`.
    pub(super) draft_tokens: Vec<BufView>,
    /// Pre-allocated RoPE slots for up to `2 * MAX_MTP_DEPTH` rows in a single CB.
    rope_slots: Vec<BufView>,

    /// Ping-pong pre-mixer hidden buffers (draft 0 -> hyper_a, draft 1 -> hyper_b, draft 2 -> hyper_a).
    hyper_a: BufView,
    logits: BufView,
    /// S8e-1: lazy GPU top-k scratch for the non-greedy draft path, following
    /// the same `(k, scratch, out_vals, out_idxs)` pattern as
    /// `VerifyState::topk_scratch`. `None` until the first `draft_one_topk`.
    draft_topk_scratch: Option<(usize, TopkScratch, BufView, BufView)>,

    /// Pre-resolved plans for `0..MAX_MTP_DEPTH` history rows and `0..MAX_MTP_DEPTH` chained drafts.
    hist_plans: Vec<PlanPair>,
    /// IDXm: staging + history plans for `MTP_SEED_SLOTS` rows per CB (prefill seeding).
    seed_widened: Vec<BufView>,
    seed_token: Vec<BufView>,
    seed_rope: Vec<BufView>,
    seed_plans: Vec<PlanPair>,
    /// IDXm: batched prefill seed (default; see [`SeedBatch`]).
    seed_batch: SeedBatch,
    draft_plans: Vec<PlanPair>,
    vocab: usize,
    frspec_vocab: usize,
    frspec: Option<FrspecState>,
    /// IDXp: buffers of the chained next draft.
    idxp: IdxpChainBufs,
}

/// IDXp: GPU buffers for a draft committed before the host knows the
/// acceptance of the verify it follows.
struct IdxpChainBufs {
    /// `[0]` = accepted prefix `h` resolved on the GPU.
    sel: BufView,
    /// Host-written tables (ping-pong: the previous chained draft may still
    /// read the other one). RoPE rows: `k_prev` history rows, then
    /// `(k_prev + 1) * k_next` draft candidates `[h][d]`.
    rope_tab: [BufView; 2],
    /// Position params of the draft plans per candidate `[h][d][patch]`.
    param_tab: [BufView; 2],
    /// GPU-selected position params, one 256-byte slot per `[d][patch]`.
    param_live: BufView,
    parity: usize,
    patches_per_draft: usize,
}

impl FastMtp {
    pub(super) fn build(ctx: &MetalContext, pack: &GpuPack) -> Result<Self> {
        let source = format!(
            "{}\n{}\n{}\n{}",
            mtp::kernel_source(),
            FRSPEC_KERNEL_SOURCE,
            IDXM_SEED_KERNEL_SOURCE,
            IDXP_KERNEL_SOURCE
        );
        let pipelines =
            PipelineCache::new(ctx, &source).context("compile FastMtp + FRSpec Metal library")?;
        let mut arena = Arena::new(&ctx.device);

        // Open MTP weights from the trunk's shared GpuPack (zero extra mmaps).
        let embed_weight = req_tensor(pack, &format!("{EMBED_BASE}.weight"))?;
        let embed_scales = req_tensor(pack, &format!("{EMBED_BASE}.scales"))?;
        let embed_biases = req_tensor(pack, &format!("{EMBED_BASE}.biases"))?;
        let pre_fc_norm_hidden = req_norm(pack, "mtp.pre_fc_norm_hidden.weight", MTP_WIDENED)?;
        let pre_fc_norm_embedding = req_norm(pack, "mtp.pre_fc_norm_embedding.weight", MTP_HIDDEN)?;
        let fc_hidden = req_dense(pack, "mtp.fc_hidden")?;
        let fc_embedding = req_dense(pack, "mtp.fc_embedding")?;

        let q_proj = Qmat::open(pack, &format!("{MTP_ATTN_PREFIX}.q_proj"), MTP_GROUP_SIZE)?;
        let k_proj = Qmat::open(pack, &format!("{MTP_ATTN_PREFIX}.k_proj"), MTP_GROUP_SIZE)?;
        let v_proj = Qmat::open(pack, &format!("{MTP_ATTN_PREFIX}.v_proj"), MTP_GROUP_SIZE)?;
        let o_proj = Qmat::open(pack, &format!("{MTP_ATTN_PREFIX}.o_proj"), MTP_GROUP_SIZE)?;
        let q_norm = req_norm(pack, &format!("{MTP_ATTN_PREFIX}.q_norm.weight"), HEAD_DIM)?;
        let k_norm = req_norm(pack, &format!("{MTP_ATTN_PREFIX}.k_norm.weight"), HEAD_DIM)?;

        let attn_hc = HcBlock::open(
            pack,
            &format!("{MTP_LAYER_PREFIX}.attn_hyper_connection"),
            true,
        )?;
        let mlp_hc = HcBlock::open(
            pack,
            &format!("{MTP_LAYER_PREFIX}.mlp_hyper_connection"),
            true,
        )?;
        let moe =
            MoeBlock::open_with_prefix(pack, MTP_MLP_PREFIX, MTP_GROUP_SIZE, MTP_DENSE_GROUP_SIZE)?;
        let mixer = HcBlock::open(pack, MTP_MIXER_PREFIX, false)?;
        let lm_head = Qmat::open(pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;
        let vocab = lm_head.out;

        let mtp_cap = mtp_kv_cap_from_env()?;
        let mut cache = KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, mtp_cap)?;
        // RoPE absoluto: a janela deslizante pode estar em qualquer posição do
        // contexto do tronco, então a tabela cobre o cap do tronco.
        let rope_cache = precompute_rope_tables(crate::plan::qsa_context_cap().max(MAX_CONTEXT));

        // Allocate staging & working buffers.
        let mut hist_widened = Vec::with_capacity(MAX_MTP_DEPTH);
        let mut hist_token = Vec::with_capacity(MAX_MTP_DEPTH);
        for _ in 0..MAX_MTP_DEPTH {
            hist_widened.push(arena.alloc_f32(MTP_WIDENED)?);
            hist_token.push(arena.alloc(1, ElementType::U32)?);
        }
        let mut seed_widened = Vec::with_capacity(MTP_SEED_SLOTS);
        let mut seed_token = Vec::with_capacity(MTP_SEED_SLOTS);
        let mut seed_rope = Vec::with_capacity(MTP_SEED_SLOTS);
        for _ in 0..MTP_SEED_SLOTS {
            seed_widened.push(arena.alloc_f32(MTP_WIDENED)?);
            seed_token.push(arena.alloc(1, ElementType::U32)?);
            seed_rope.push(arena.alloc_f32(QSA_ROTARY_DIM)?);
        }
        let draft0_widened = arena.alloc_f32(MTP_WIDENED)?;
        let seed_batch = {
            let b = MTP_SEED_BATCH_ROWS;
            let kv = QSA_KV_HEADS * QSA_HEAD_DIM;
            let mut hc_ws = Vec::with_capacity(b);
            for _ in 0..b {
                hc_ws.push(HcWorkspace::new(
                    &mut arena,
                    1,
                    MTP_HIDDEN,
                    MTP_STREAMS,
                    256,
                )?);
            }
            SeedBatch {
                rows: b,
                embed_weight: embed_weight.clone(),
                embed_scales: embed_scales.clone(),
                embed_biases: embed_biases.clone(),
                pre_fc_norm_hidden: pre_fc_norm_hidden.clone(),
                pre_fc_norm_embedding: pre_fc_norm_embedding.clone(),
                fc_hidden: fc_hidden.clone(),
                fc_embedding: fc_embedding.clone(),
                k_proj: k_proj.clone(),
                v_proj: v_proj.clone(),
                k_norm: k_norm.clone(),
                attn_hc: attn_hc.clone(),
                widened: arena.alloc_f32(b * MTP_WIDENED)?,
                tokens: arena.alloc(b, ElementType::U32)?,
                rope: arena.alloc_f32(b * QSA_ROTARY_DIM)?,
                embedded: arena.alloc_f32(b * MTP_HIDDEN)?,
                hidden_norm: arena.alloc_f32(b * MTP_WIDENED)?,
                embedding_norm: arena.alloc_f32(b * MTP_HIDDEN)?,
                hidden_proj: arena.alloc_f32(b * MTP_WIDENED)?,
                embedding_proj: arena.alloc_f32(b * MTP_HIDDEN)?,
                embedding_tile: arena.alloc_f32(b * MTP_WIDENED)?,
                hyper: arena.alloc_f32(b * MTP_WIDENED)?,
                mixed: arena.alloc_f32(b * MTP_HIDDEN)?,
                k_raw: arena.alloc_f32(b * kv)?,
                k_normed: arena.alloc_f32(b * kv)?,
                k_post: arena.alloc_f32(b * kv)?,
                v: arena.alloc_f32(b * kv)?,
                hc_ws,
            }
        };
        let mut draft_tokens = Vec::with_capacity(MAX_MTP_DEPTH + 1);
        for _ in 0..=MAX_MTP_DEPTH {
            draft_tokens.push(arena.alloc(1, ElementType::U32)?);
        }
        let mut rope_slots = Vec::with_capacity(2 * MAX_MTP_DEPTH);
        for _ in 0..(2 * MAX_MTP_DEPTH) {
            rope_slots.push(arena.alloc_f32(QSA_ROTARY_DIM)?);
        }

        let embedded = arena.alloc_f32(MTP_HIDDEN)?;
        let hidden_norm = arena.alloc_f32(MTP_WIDENED)?;
        let embedding_norm = arena.alloc_f32(MTP_HIDDEN)?;
        let hidden_proj = arena.alloc_f32(MTP_WIDENED)?;
        let embedding_proj = arena.alloc_f32(MTP_HIDDEN)?;
        let embedding_tile = arena.alloc_f32(MTP_WIDENED)?;
        let hyper_a = arena.alloc_f32(MTP_WIDENED)?;
        let hyper_b = arena.alloc_f32(MTP_WIDENED)?;
        let block_out = arena.alloc_f32(MTP_HIDDEN)?;
        let hc_workspace = HcWorkspace::new(&mut arena, 1, MTP_HIDDEN, MTP_STREAMS, 256)?;
        let hc_outputs = HcOutputs::new(&mut arena, 1, MTP_HIDDEN, MTP_STREAMS)?;
        let qsa_workspace = QsaWorkspace::new(&mut arena, 1)?;
        let mut moe_workspace = moe.workspace(&mut arena, TOP_K)?;
        let mut logits = arena.alloc_f32(vocab)?;
        logits.as_f32_mut().fill(f32::NAN);
        let max_val = arena.alloc_f32(1)?;
        let argmax_scratch = ArgmaxScratch::new(&mut arena, 1, vocab)?;

        let fused_chunks = k_fused::lm_head_fused_chunks(vocab);
        let fusion_scratch = FusionScratch {
            hc_rms: arena.alloc_f32(4)?,
            top_cand_val: arena.alloc_f32(fused_chunks)?,
            top_cand_idx: arena.alloc(fused_chunks, ElementType::U32)?,
        };

        // FRSpec zero-copy draft vocabulary pruning (Emenda E9). The compact
        // row logits are retained so stochastic sampling can scatter the draft
        // distribution back into the full target vocabulary, exactly like
        // MTPLX's `_FullVocabDraftHead`.
        let frspec_ids_vec = resolve_frspec_ids(vocab)?;
        let frspec_vocab = frspec_ids_vec.as_ref().map_or(vocab, Vec::len);
        let frspec_state: Option<FrspecState> = if let Some(ids) = frspec_ids_vec {
            let n = ids.len();
            let mut id_rows = arena.alloc(n, ElementType::U32)?;
            {
                let dst = id_rows.as_bytes_mut();
                for (i, &id) in ids.iter().enumerate() {
                    dst[i * 4..(i + 1) * 4].copy_from_slice(&id.to_le_bytes());
                }
            }
            let blocks = n.div_ceil(8);
            let cand_vals = arena.alloc_f32(blocks)?;
            let cand_ids = arena.alloc(blocks, ElementType::U32)?;
            let mut row_logits = arena.alloc_f32(n)?;
            row_logits.as_f32_mut().fill(f32::NAN);
            Some(FrspecState {
                ids,
                id_rows,
                cand_vals,
                cand_ids,
                row_logits,
            })
        } else {
            None
        };

        // Helper closure: capture prepare + MTP layer (optional mixer + lm_head + argmax).
        let capture_mtp = |widened_in: &BufView,
                           token_in: &BufView,
                           rope_in: &BufView,
                           hyper_out: &BufView,
                           token_out: Option<&BufView>,
                           cache: &mut KvCacheGpu,
                           moe_workspace: &mut MoeWorkspace|
         -> Result<PlanPair> {
            cache.clear();
            let keys = cache.keys().clone();
            let values = cache.values().clone();
            let two_pass_pair =
                DecodePlan::capture_qsa_two_pass(ctx, &pipelines, &qsa_workspace, &keys, &values)?;

            let mut cap = Recorder::new_capture(ctx, &pipelines);
            cap.begin_step()?;

            // 1. Prepare: embed + shifted norms + dense projections + broadcast add.
            k_elem::embed_rows(
                &mut cap,
                &embed_weight,
                &embed_scales,
                &embed_biases,
                token_in,
                &embedded,
                MTP_HIDDEN,
            )?;
            dispatch_shifted_rms_norm(
                &mut cap,
                widened_in,
                &pre_fc_norm_hidden,
                &hidden_norm,
                MTP_WIDENED,
            )?;
            dispatch_shifted_rms_norm(
                &mut cap,
                &embedded,
                &pre_fc_norm_embedding,
                &embedding_norm,
                MTP_HIDDEN,
            )?;
            crate::k_dense::matmul(
                &mut cap,
                &hidden_norm,
                &fc_hidden,
                &hidden_proj,
                MTP_STREAMS,
            )?;
            crate::k_dense::matmul(&mut cap, &embedding_norm, &fc_embedding, &embedding_proj, 1)?;
            k_elem::tile_embed(
                &mut cap,
                &embedding_proj,
                &embedding_tile,
                MTP_HIDDEN,
                MTP_STREAMS,
            )?;
            k_elem::add_rp(&mut cap, &hidden_proj, &embedding_tile, hyper_out)?;

            // 2. Attention HC read + QSA (M=1, g32).
            //    When `token_out` is `None` (history-only KV update), nothing reads
            //    `hyper_out` afterwards and MTP has no cross-token state outside
            //    its QSA KV cache, so we only need `k_proj` + `v_proj` + `k_norm`
            //    + `rope(k)` + `cache.append` (bit-exact KV, skipping Q/SDPA/O/MoE).
            if let Some(tok_out) = token_out {
                attn_hc.read(&mut cap, hyper_out, &hc_workspace, &hc_outputs, 1)?;
                {
                    let q_projected =
                        sub_f32(&qsa_workspace.q_projected, QSA_HEADS * QSA_Q_STREAM)?;
                    let q_raw = sub_f32(&qsa_workspace.q_raw, QSA_HEADS * QSA_HEAD_DIM)?;
                    let q_normed = sub_f32(&qsa_workspace.q_normed, QSA_HEADS * QSA_HEAD_DIM)?;
                    let q_post = sub_f32(&qsa_workspace.q_post, QSA_HEADS * QSA_HEAD_DIM)?;
                    let gate = sub_f32(&qsa_workspace.gate, QSA_HEADS * QSA_HEAD_DIM)?;
                    let k_raw = sub_f32(&qsa_workspace.k_raw, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                    let k_normed = sub_f32(&qsa_workspace.k_normed, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                    let k_post = sub_f32(&qsa_workspace.k_post, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                    let v = sub_f32(&qsa_workspace.v, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                    let attended = sub_f32(&qsa_workspace.attended, QSA_HEADS * QSA_HEAD_DIM)?;

                    qmv(&mut cap, &q_proj, &hc_outputs.mixed, &q_projected)?;
                    qmv(&mut cap, &k_proj, &hc_outputs.mixed, &k_raw)?;
                    qmv(&mut cap, &v_proj, &hc_outputs.mixed, &v)?;
                    split_q_gate(&mut cap, &q_projected, &q_raw, &gate, QSA_HEADS)?;
                    rms_norm_row(
                        &mut cap,
                        &q_raw,
                        Some(&q_norm),
                        &q_normed,
                        HEAD_DIM,
                        MTP_RMS_NORM_EPS,
                    )?;
                    rope_partial(&mut cap, &q_normed, &q_post, rope_in, QSA_HEADS)?;
                    rms_norm_row(
                        &mut cap,
                        &k_raw,
                        Some(&k_norm),
                        &k_normed,
                        HEAD_DIM,
                        MTP_RMS_NORM_EPS,
                    )?;
                    rope_partial(&mut cap, &k_normed, &k_post, rope_in, QSA_KV_HEADS)?;
                    cache.append(&mut cap, &k_post, &v, 1)?;
                    sdpa_vector(
                        &mut cap,
                        &SdpaArgs {
                            q: &q_post,
                            keys: &keys,
                            values: &values,
                            out: &attended,
                            heads: QSA_HEADS,
                            kv_heads: QSA_KV_HEADS,
                            kv_len: cache.len(),
                            pos0: 0,
                            rows: 1,
                            scratch: &qsa_workspace.two_pass,
                        },
                    )?;
                    qsa_output_gate(&mut cap, &attended, &gate, &attended)?;
                    qmv(&mut cap, &o_proj, &attended, &block_out)?;
                }
                attn_hc.write(
                    &mut cap,
                    hyper_out,
                    &block_out,
                    &hc_outputs.inject,
                    hyper_out,
                    1,
                )?;

                // 3. MLP HC read + MoE (g32 routed + g64 dense) + MLP HC write.
                mlp_hc.read(&mut cap, hyper_out, &hc_workspace, &hc_outputs, 1)?;
                moe.decode(&mut cap, moe_workspace, &hc_outputs.mixed, &block_out)?;
                mlp_hc.write(
                    &mut cap,
                    hyper_out,
                    &block_out,
                    &hc_outputs.inject,
                    hyper_out,
                    1,
                )?;

                // 4. Draft tail: mixer + (FRSpec pruned OR full) lm_head + argmax.
                mixer.read_mixed_only(&mut cap, hyper_out, &hc_workspace, &hc_outputs.mixed, 1)?;
                if let Some(frspec) = frspec_state.as_ref() {
                    let short_n = frspec.ids.len();
                    let blocks = short_n.div_ceil(8);
                    cap.dispatch(
                        &PipelineKey::new(KERNEL_FRSPEC_LM_HEAD_Q8),
                        &[
                            (hc_outputs.mixed.buffer(), hc_outputs.mixed.offset()),
                            (lm_head.weight.buffer.as_ref(), lm_head.weight.offset),
                            (lm_head.scales.buffer.as_ref(), lm_head.scales.offset),
                            (lm_head.biases.buffer.as_ref(), lm_head.biases.offset),
                            (frspec.id_rows.buffer(), frspec.id_rows.offset()),
                            (frspec.cand_vals.buffer(), frspec.cand_vals.offset()),
                            (frspec.cand_ids.buffer(), frspec.cand_ids.offset()),
                            (frspec.row_logits.buffer(), frspec.row_logits.offset()),
                        ],
                        &[
                            lm_head.input as u32,
                            short_n as u32,
                            lm_head.group_size as u32,
                        ],
                        8,
                        DispatchShape::linear(blocks, 64),
                    )?;
                    cap.dispatch(
                        &PipelineKey::new(KERNEL_FRSPEC_ARGMAX_FINAL),
                        &[
                            (frspec.cand_vals.buffer(), frspec.cand_vals.offset()),
                            (frspec.cand_ids.buffer(), frspec.cand_ids.offset()),
                            (tok_out.buffer(), tok_out.offset()),
                            (max_val.buffer(), max_val.offset()),
                        ],
                        &[blocks as u32],
                        4,
                        DispatchShape::linear(1, 256),
                    )?;
                } else {
                    qmv(&mut cap, &lm_head, &hc_outputs.mixed, &logits)?;
                    crate::blk_top::argmax(
                        &mut cap,
                        &logits,
                        &argmax_scratch,
                        tok_out,
                        &max_val,
                        vocab,
                        1,
                    )?;
                }
            } else {
                attn_hc.read_mixed_only(
                    &mut cap,
                    hyper_out,
                    &hc_workspace,
                    &hc_outputs.mixed,
                    1,
                )?;
                let k_raw = sub_f32(&qsa_workspace.k_raw, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                let k_normed = sub_f32(&qsa_workspace.k_normed, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                let k_post = sub_f32(&qsa_workspace.k_post, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                let v = sub_f32(&qsa_workspace.v, QSA_KV_HEADS * QSA_HEAD_DIM)?;
                qmv(&mut cap, &k_proj, &hc_outputs.mixed, &k_raw)?;
                qmv(&mut cap, &v_proj, &hc_outputs.mixed, &v)?;
                rms_norm_row(
                    &mut cap,
                    &k_raw,
                    Some(&k_norm),
                    &k_normed,
                    HEAD_DIM,
                    MTP_RMS_NORM_EPS,
                )?;
                rope_partial(&mut cap, &k_normed, &k_post, rope_in, QSA_KV_HEADS)?;
                cache.append(&mut cap, &k_post, &v, 1)?;
            }

            cache.clear();
            let raw_1pass = cap.take_captured();
            let (fused_1pass, _stats) = fuse_captured_dispatches(
                &raw_1pass,
                &pipelines,
                FusionConfig::all_enabled(),
                &fusion_scratch,
            )?;
            let one_pass = schedule_concurrent(fused_1pass.clone());
            let two_pass = if token_out.is_some() {
                let fused_2pass = splice_two_pass_sdpa(&fused_1pass, vec![two_pass_pair])?;
                schedule_concurrent(fused_2pass)
            } else {
                one_pass.clone()
            };
            let expected_patches = if token_out.is_some() { 2 } else { 1 };
            ensure!(
                one_pass.pos_patches.len() == expected_patches
                    && two_pass.pos_patches.len() == expected_patches,
                "FastMtp expected {expected_patches} QSA position patches, got {}/{}",
                one_pass.pos_patches.len(),
                two_pass.pos_patches.len()
            );
            Ok(PlanPair { one_pass, two_pass })
        };

        // Capture base history plan on slot 0 and clone for slots 1..MAX_MTP_DEPTH.
        let hist_base = capture_mtp(
            &hist_widened[0],
            &hist_token[0],
            &rope_slots[0],
            &hyper_a,
            None,
            &mut cache,
            &mut moe_workspace,
        )?;
        let mut hist_plans = Vec::with_capacity(MAX_MTP_DEPTH);
        for i in 0..MAX_MTP_DEPTH {
            if i == 0 {
                hist_plans.push(PlanPair {
                    one_pass: hist_base.one_pass.clone(),
                    two_pass: hist_base.two_pass.clone(),
                });
            } else {
                hist_plans.push(hist_base.clone_with_swaps(&[
                    (&hist_widened[0], &hist_widened[i]),
                    (&hist_token[0], &hist_token[i]),
                    (&rope_slots[0], &rope_slots[i]),
                ]));
            }
        }

        let seed_plans: Vec<PlanPair> = (0..MTP_SEED_SLOTS)
            .map(|i| {
                hist_base.clone_with_swaps(&[
                    (&hist_widened[0], &seed_widened[i]),
                    (&hist_token[0], &seed_token[i]),
                    (&rope_slots[0], &seed_rope[i]),
                ])
            })
            .collect();

        // Capture base draft plan on depth 0 and clone chained slots for depths 1..MAX_MTP_DEPTH.
        let draft_base = capture_mtp(
            &draft0_widened,
            &draft_tokens[0],
            &rope_slots[MAX_MTP_DEPTH],
            &hyper_a,
            Some(&draft_tokens[1]),
            &mut cache,
            &mut moe_workspace,
        )?;
        let mut draft_plans = Vec::with_capacity(MAX_MTP_DEPTH);
        // Depth 0: reads (draft0_widened, draft_tokens[0], rope_slots[3]) -> writes (hyper_a, draft_tokens[1]).
        draft_plans.push(PlanPair {
            one_pass: draft_base.one_pass.clone(),
            two_pass: draft_base.two_pass.clone(),
        });
        // Depth 1: reads (hyper_a, draft_tokens[1], rope_slots[4]) -> writes (hyper_b, draft_tokens[2]).
        draft_plans.push(draft_base.clone_with_swaps(&[
            (&draft0_widened, &hyper_a),
            (&hyper_a, &hyper_b),
            (&draft_tokens[0], &draft_tokens[1]),
            (&draft_tokens[1], &draft_tokens[2]),
            (&rope_slots[MAX_MTP_DEPTH], &rope_slots[MAX_MTP_DEPTH + 1]),
        ]));
        // Depth 2: reads (hyper_b, draft_tokens[2], rope_slots[5]) -> writes (hyper_a, draft_tokens[3]).
        draft_plans.push(draft_base.clone_with_swaps(&[
            (&draft0_widened, &hyper_b),
            (&draft_tokens[0], &draft_tokens[2]),
            (&draft_tokens[1], &draft_tokens[3]),
            (&rope_slots[MAX_MTP_DEPTH], &rope_slots[MAX_MTP_DEPTH + 2]),
        ]));

        let patches_per_draft = draft_base.one_pass.pos_patches.len();
        let rope_rows = MAX_MTP_DEPTH + (MAX_MTP_DEPTH + 1) * MAX_MTP_DEPTH;
        let cand_words = (MAX_MTP_DEPTH + 1) * MAX_MTP_DEPTH * patches_per_draft;
        let idxp = IdxpChainBufs {
            sel: arena.alloc(4, ElementType::U32)?,
            rope_tab: [
                arena.alloc_f32(rope_rows * QSA_ROTARY_DIM)?,
                arena.alloc_f32(rope_rows * QSA_ROTARY_DIM)?,
            ],
            param_tab: [
                arena.alloc(cand_words, ElementType::U32)?,
                arena.alloc(cand_words, ElementType::U32)?,
            ],
            param_live: arena.alloc(
                MAX_MTP_DEPTH * patches_per_draft * IDXP_PARAM_STRIDE_WORDS,
                ElementType::U32,
            )?,
            parity: 0,
            patches_per_draft,
        };

        Ok(Self {
            pipelines,
            arena,
            cache,
            rope_cache,
            pos_offset: 0,
            hist_widened,
            hist_token,
            draft0_widened,
            draft_tokens,
            rope_slots,
            hyper_a,
            logits,
            draft_topk_scratch: None,
            hist_plans,
            seed_widened,
            seed_token,
            seed_rope,
            seed_plans,
            seed_batch,
            draft_plans,
            vocab,
            frspec_vocab,
            frspec: frspec_state,
            idxp,
        })
    }

    pub(super) fn frspec_vocab(&self) -> usize {
        self.frspec_vocab
    }

    pub(super) fn cache_len(&self) -> usize {
        self.cache.len()
    }

    #[allow(dead_code)]
    fn cache_cap(&self) -> usize {
        self.cache.cap()
    }

    pub(super) fn reset(&mut self) {
        self.cache.clear();
        self.pos_offset = 0;
    }

    pub(super) fn pos_offset(&self) -> usize {
        self.pos_offset
    }

    /// Fixa a posição absoluta do índice 0 com o cache vazio (semeadura de
    /// uma janela que não começa no token 0).
    pub(super) fn set_pos_offset(&mut self, offset: usize) -> Result<()> {
        ensure!(
            self.cache.is_empty(),
            "FastMtp: pos_offset com cache não vazio"
        );
        self.pos_offset = offset;
        Ok(())
    }

    /// Enforce a smaller sliding window (`max_rows`, `slack`) than the full
    /// cache cap (used by per-slot batch MTP caches).
    pub(super) fn shrink_window_to(
        &mut self,
        max_rows: usize,
        slack: usize,
        needed: usize,
    ) -> Result<usize> {
        let effective_max = max_rows.min(self.cache.cap());
        let len = self.cache.len();
        if len + needed <= effective_max {
            return Ok(0);
        }
        let target = effective_max
            .saturating_sub(slack)
            .min(effective_max.saturating_sub(needed));
        let drop = len.saturating_sub(target);
        if drop > 0 {
            self.cache.shift_front(drop)?;
            self.pos_offset += drop;
        }
        Ok(drop)
    }

    /// Maior janela que a semeadura do prefill mantém.
    pub(super) fn window_rows(&self) -> usize {
        self.cache.cap() - MTP_WINDOW_SLACK
    }

    /// Garante espaço para `needed` linhas novas descartando os tokens mais
    /// antigos (janela deslizante). Retorna quantos tokens foram descartados.
    pub(super) fn make_room(&mut self, needed: usize) -> Result<usize> {
        ensure!(
            needed <= MTP_WINDOW_SLACK,
            "FastMtp: {needed} linhas excedem a folga da janela"
        );
        let len = self.cache.len();
        if len + needed <= self.cache.cap() {
            return Ok(0);
        }
        let drop = len - len.min(self.window_rows());
        self.cache.shift_front(drop)?;
        self.pos_offset += drop;
        Ok(drop)
    }

    fn rope_row(&self, cache_idx: usize) -> Result<&[f32; QSA_ROTARY_DIM]> {
        let abs = self.pos_offset + cache_idx;
        self.rope_cache
            .get(abs)
            .with_context(|| format!("FastMtp: posição {abs} além da tabela RoPE"))
    }

    pub(super) fn truncate_history(&mut self, len: usize) -> Result<()> {
        self.cache.truncate(len)
    }
}

fn req_tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("missing tensor {name}"))
}

fn req_norm(pack: &GpuPack, name: &str, width: usize) -> Result<GpuTensor> {
    let t = req_tensor(pack, name)?;
    ensure!(
        t.dtype == DType::BF16 && t.shape == vec![width],
        "{name}: expected BF16 [{width}], got {:?} {:?}",
        t.dtype,
        t.shape
    );
    Ok(t)
}

fn req_dense(pack: &GpuPack, base: &str) -> Result<GpuTensor> {
    let t = req_tensor(pack, &format!("{base}.weight"))?;
    ensure!(
        t.dtype == DType::BF16 && t.shape == vec![MTP_HIDDEN, MTP_HIDDEN],
        "{base}.weight: expected BF16 [{MTP_HIDDEN}, {MTP_HIDDEN}], got {:?} {:?}",
        t.dtype,
        t.shape
    );
    Ok(t)
}

fn dispatch_shifted_rms_norm(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    width: usize,
) -> Result<()> {
    let threads = (width / 4).min(PREPARE_THREADS_MAX).next_multiple_of(32);
    rec.dispatch(
        &PipelineKey::new(KERNEL_MTP_RMS_NORM),
        &[
            (x.buffer(), x.offset()),
            (weight.buffer(), weight.offset),
            (y.buffer(), y.offset()),
        ],
        &[width as u32, threads as u32, MTP_RMS_NORM_EPS.to_bits()],
        3,
        DispatchShape::linear(1, threads),
    )
}
