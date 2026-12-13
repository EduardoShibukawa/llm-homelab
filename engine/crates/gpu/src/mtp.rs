//! V13b — Qwen4 MTP draft head on Metal.
//!
//! The head follows `model::mtp::MtpHead` and MTPLX `mtp_forward`:
//! embed → full-width preparation → one QSA+MoE decoder layer → the head's
//! own mixer → the shared trunk lm_head. All weights remain views into the
//! aligned no-copy pack. A draft is encoded into one command buffer and the
//! host synchronizes only once, when it returns logits and the pre-mixer
//! hidden state.
//!
//! Most of the implementation is composition of V1/V2b/V3/V4a/V4b/V7. The
//! only new MSL is the full-width (8192) RMSNorm used by `pre_fc_norm_hidden`;
//! V3's single-row kernel is intentionally capped at 4096. The same kernel
//! handles `pre_fc_norm_embedding` and applies the documented `+1` to these
//! two zero-centred norm weights without copying them into another buffer.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder, RecorderStats};
use loader::DType;
use model::mtp::{
    MTP_ATTN_PREFIX, MTP_DENSE_GROUP_SIZE, MTP_GROUP_SIZE, MTP_HIDDEN, MTP_LAYER_PREFIX,
    MTP_MIXER_PREFIX, MTP_MLP_PREFIX, MTP_RMS_NORM_EPS, MTP_STREAMS, MTP_WIDENED,
};
use model::qsa::{HEAD_DIM, HIDDEN_SIZE, NUM_HEADS, NUM_KV_HEADS};

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use crate::blk_moe::{MoeBlock, MoeWorkspace, TOP_K};
use crate::blk_qsa::{QsaWorkspace, project};
use crate::k_attn::{
    self, DEFAULT_KV_CAP, KvCacheGpu, QSA_HEAD_DIM, QSA_HEADS, QSA_KV_HEADS, QSA_Q_STREAM,
    SdpaArgs, qsa_output_gate, rope_partial, sdpa, split_q_gate, sub_f32,
};
use crate::k_elem::{self, rms_norm_row};
use crate::k_qmv::{Qmat, qmv};
use crate::pack::{GpuPack, GpuTensor};

const EMBED_BASE: &str = "language_model.model.embed_tokens";
const LM_HEAD_BASE: &str = "language_model.lm_head";
const LM_HEAD_GROUP_SIZE: usize = 64;
const LM_HEAD_BITS: u8 = 8;
const PREPARE_THREADS_MAX: usize = 1024;

pub const KERNEL_MTP_RMS_NORM: &str = "k_mtp_rms_norm_shifted";

/// MSL for the two zero-centred preparation norms. The reduction has the same
/// four-values-per-lane FMA, SIMD butterfly and second 32-lane butterfly as
/// V3. Widths above 4096 loop over another four-value chunk per thread.
const MTP_KERNEL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float mtp_bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

inline float mtp_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

kernel void k_mtp_rms_norm_shifted(
    device const float*    x         [[buffer(0)]],
    device const uint32_t* weight    [[buffer(1)]],
    device float*          y         [[buffer(2)]],
    constant uint&         width     [[buffer(3)]],
    constant uint&         n_threads [[buffer(4)]],
    constant float&        eps       [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tree[32];
    if (tid < 32u) tree[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint start = tid * 4u; start < width; start += n_threads * 4u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint index = start + i;
            if (index < width) {
                const float value = x[index];
                acc = fma(value, value, acc);
            }
        }
    }
    const float partial = simd_sum(acc);
    if (lane == 0u) tree[sgid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float value = tree[tid];
        #pragma unroll
        for (uint offset = 1u; offset < 32u; offset <<= 1) {
            value += simd_shuffle_xor(value, offset);
        }
        if (tid == 0u) tree[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inverse = 1.0f / sqrt(tree[0] / (float)width + eps);
    for (uint i = tid; i < width; i += n_threads) {
        const float scaled = mtp_round_bf16(x[i] * inverse);
        // attach_mtp applies +1 only to pre_fc_norm_{hidden,embedding}.
        const float shifted = mtp_round_bf16(mtp_bf16_element(weight, i) + 1.0f);
        y[i] = mtp_round_bf16(scaled * shifted);
    }
}
"#;

fn mtp_rms_norm_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MTP_RMS_NORM)
}

/// Combined source used only by the MTP head. V9 already performs all the
/// file-scope helper renames needed by V1/V2a/V3/V4a/V4b/V7/V8a.
pub fn kernel_source() -> String {
    let mut source = crate::metal_engine::kernel_source();
    source.push('\n');
    source.push_str(MTP_KERNEL_SOURCE);
    source
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

fn tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("missing tensor {name}"))
}

fn norm_tensor(pack: &GpuPack, name: &str, width: usize) -> Result<GpuTensor> {
    let value = tensor(pack, name)?;
    ensure!(
        value.dtype == DType::BF16 && value.shape == vec![width],
        "{name}: expected BF16 [{width}], got {:?} {:?}",
        value.dtype,
        value.shape
    );
    ensure!(
        value.offset % 4 == 0,
        "{name}: offset {} is not 4-byte aligned",
        value.offset
    );
    Ok(value)
}

fn dense_tensor(pack: &GpuPack, base: &str) -> Result<GpuTensor> {
    let name = format!("{base}.weight");
    let value = tensor(pack, &name)?;
    ensure!(
        value.dtype == DType::BF16 && value.shape == vec![MTP_HIDDEN, MTP_HIDDEN],
        "{name}: expected BF16 [{MTP_HIDDEN}, {MTP_HIDDEN}], got {:?} {:?}",
        value.dtype,
        value.shape
    );
    ensure!(
        value.offset % 8 == 0,
        "{name}: offset {} is not 8-byte aligned",
        value.offset
    );
    Ok(value)
}

fn prepare_threads(width: usize) -> Result<usize> {
    ensure!(
        width > 0 && width % 4 == 0,
        "norm width {width} is not a multiple of four"
    );
    let threads = (width / 4).min(PREPARE_THREADS_MAX).next_multiple_of(32);
    ensure!(
        threads <= PREPARE_THREADS_MAX,
        "norm width {width} requires {threads} threads"
    );
    Ok(threads)
}

fn shifted_rms_norm(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    width: usize,
) -> Result<()> {
    ensure!(
        x.elements() == width && y.elements() == width,
        "{}: preparation norm expects {width} elements",
        weight.name
    );
    let threads = prepare_threads(width)?;
    rec.dispatch(
        &mtp_rms_norm_key(),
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

/// QSA with MTP tensor names and group-32 projections. It reuses V7's cache,
/// workspace, dispatch helper and attention kernels; only construction and
/// composition live here because `BlkQsa::open` is deliberately trunk-specific.
#[derive(Debug, Clone)]
struct MtpQsa {
    q_proj: Qmat,
    k_proj: Qmat,
    v_proj: Qmat,
    o_proj: Qmat,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
    cache: KvCacheGpu,
}

impl MtpQsa {
    fn open(ctx: &MetalContext, pack: &GpuPack, kv_cap: usize) -> Result<Self> {
        let prefix = MTP_ATTN_PREFIX;
        let q_proj = Qmat::open(pack, &format!("{prefix}.q_proj"), MTP_GROUP_SIZE)?;
        let k_proj = Qmat::open(pack, &format!("{prefix}.k_proj"), MTP_GROUP_SIZE)?;
        let v_proj = Qmat::open(pack, &format!("{prefix}.v_proj"), MTP_GROUP_SIZE)?;
        let o_proj = Qmat::open(pack, &format!("{prefix}.o_proj"), MTP_GROUP_SIZE)?;
        for (actual, expected, label) in [
            (q_proj.out, NUM_HEADS * 2 * HEAD_DIM, "q_proj out"),
            (q_proj.input, HIDDEN_SIZE, "q_proj in"),
            (k_proj.out, NUM_KV_HEADS * HEAD_DIM, "k_proj out"),
            (k_proj.input, HIDDEN_SIZE, "k_proj in"),
            (v_proj.out, NUM_KV_HEADS * HEAD_DIM, "v_proj out"),
            (v_proj.input, HIDDEN_SIZE, "v_proj in"),
            (o_proj.out, HIDDEN_SIZE, "o_proj out"),
            (o_proj.input, NUM_HEADS * HEAD_DIM, "o_proj in"),
        ] {
            ensure!(
                actual == expected,
                "{prefix} {label}: got {actual}, expected {expected}"
            );
        }
        for (name, mat) in [
            ("q_proj", &q_proj),
            ("k_proj", &k_proj),
            ("v_proj", &v_proj),
            ("o_proj", &o_proj),
        ] {
            ensure!(
                mat.group_size == MTP_GROUP_SIZE,
                "{prefix}.{name}: expected group {MTP_GROUP_SIZE}, got {}",
                mat.group_size
            );
        }
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: norm_tensor(pack, &format!("{prefix}.q_norm.weight"), HEAD_DIM)?,
            k_norm: norm_tensor(pack, &format!("{prefix}.k_norm.weight"), HEAD_DIM)?,
            cache: KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, kv_cap)?,
        })
    }

    fn forward(
        &mut self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        out: &BufView,
        ws: &QsaWorkspace,
    ) -> Result<()> {
        ensure!(x.elements() == HIDDEN_SIZE && out.elements() == HIDDEN_SIZE);
        let pos0 = self.cache.len();
        ensure!(
            pos0 < self.cache.cap(),
            "MTP KV cache is full ({} tokens)",
            self.cache.cap()
        );
        let tables = k_attn::rope_tables_rows(&[pos0]);
        let mut table_view = sub_f32(&ws.rope_tables, k_attn::QSA_ROTARY_DIM)?;
        table_view.fill_f32(&tables);

        let q_projected = sub_f32(&ws.q_projected, QSA_HEADS * QSA_Q_STREAM)?;
        let q_raw = sub_f32(&ws.q_raw, QSA_HEADS * QSA_HEAD_DIM)?;
        let q_normed = sub_f32(&ws.q_normed, QSA_HEADS * QSA_HEAD_DIM)?;
        let q_post = sub_f32(&ws.q_post, QSA_HEADS * QSA_HEAD_DIM)?;
        let gate = sub_f32(&ws.gate, QSA_HEADS * QSA_HEAD_DIM)?;
        let k_raw = sub_f32(&ws.k_raw, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let k_normed = sub_f32(&ws.k_normed, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let k_post = sub_f32(&ws.k_post, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let v = sub_f32(&ws.v, QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let attended = sub_f32(&ws.attended, QSA_HEADS * QSA_HEAD_DIM)?;

        project(rec, &self.q_proj, x, &q_projected, 1)?;
        project(rec, &self.k_proj, x, &k_raw, 1)?;
        project(rec, &self.v_proj, x, &v, 1)?;
        split_q_gate(rec, &q_projected, &q_raw, &gate, QSA_HEADS)?;
        rms_norm_row(
            rec,
            &q_raw,
            Some(&self.q_norm),
            &q_normed,
            HEAD_DIM,
            MTP_RMS_NORM_EPS,
        )?;
        rope_partial(rec, &q_normed, &q_post, &table_view, QSA_HEADS)?;
        rms_norm_row(
            rec,
            &k_raw,
            Some(&self.k_norm),
            &k_normed,
            HEAD_DIM,
            MTP_RMS_NORM_EPS,
        )?;
        rope_partial(rec, &k_normed, &k_post, &table_view, QSA_KV_HEADS)?;
        self.cache.append(rec, &k_post, &v, 1)?;

        let keys = self.cache.keys().clone();
        let values = self.cache.values().clone();
        sdpa(
            rec,
            &SdpaArgs {
                q: &q_post,
                keys: &keys,
                values: &values,
                out: &attended,
                heads: QSA_HEADS,
                kv_heads: QSA_KV_HEADS,
                kv_len: self.cache.len(),
                pos0,
                rows: 1,
                scratch: &ws.two_pass,
            },
        )?;
        qsa_output_gate(rec, &attended, &gate, &attended)?;
        project(rec, &self.o_proj, &attended, out, 1)?;
        Ok(())
    }
}

struct MtpLayerGpu {
    attn_hc: HcBlock,
    qsa: MtpQsa,
    mlp_hc: HcBlock,
    moe: MoeBlock,
}

impl MtpLayerGpu {
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        block_out: &BufView,
        hc_workspace: &HcWorkspace,
        hc_outputs: &HcOutputs,
        qsa_workspace: &QsaWorkspace,
        moe_workspace: &mut MoeWorkspace,
    ) -> Result<()> {
        self.attn_hc.read(rec, hyper, hc_workspace, hc_outputs, 1)?;
        self.qsa
            .forward(rec, &hc_outputs.mixed, block_out, qsa_workspace)?;
        self.attn_hc
            .write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
        self.mlp_hc.read(rec, hyper, hc_workspace, hc_outputs, 1)?;
        self.moe
            .decode(rec, moe_workspace, &hc_outputs.mixed, block_out)?;
        self.mlp_hc
            .write(rec, hyper, block_out, &hc_outputs.inject, hyper, 1)?;
        Ok(())
    }
}

/// Values returned by a single draft call.
#[derive(Debug, Clone)]
pub struct MtpDraft {
    pub logits: Vec<f32>,
    pub h_pre_mixer: Vec<f32>,
}

/// Preparation intermediates, exposed for block-level parity diagnostics.
#[derive(Debug, Clone)]
pub struct MtpPrepareOutput {
    pub hidden_norm: Vec<f32>,
    pub embedding_norm: Vec<f32>,
    pub hidden_proj: Vec<f32>,
    pub embedding_proj: Vec<f32>,
    pub prepared: Vec<f32>,
}

/// Complete GPU MTP head with its own KV history.
pub struct MtpHead {
    #[allow(dead_code)]
    gpu_pack: GpuPack,
    ctx: MetalContext,
    pipelines: PipelineCache,

    #[allow(dead_code)]
    arena: Arena,
    token: BufView,
    widened: BufView,
    embedded: BufView,
    hidden_norm: BufView,
    embedding_norm: BufView,
    hidden_proj: BufView,
    embedding_proj: BufView,
    embedding_tile: BufView,
    hyper: BufView,
    block_out: BufView,
    logits: BufView,
    hc_workspace: HcWorkspace,
    hc_outputs: HcOutputs,
    qsa_workspace: QsaWorkspace,
    moe_workspace: MoeWorkspace,

    pre_fc_norm_hidden: GpuTensor,
    pre_fc_norm_embedding: GpuTensor,
    fc_hidden: GpuTensor,
    fc_embedding: GpuTensor,
    embed_weight: GpuTensor,
    embed_scales: GpuTensor,
    embed_biases: GpuTensor,

    layer: MtpLayerGpu,
    mixer: HcBlock,
    lm_head: Qmat,
    vocab: usize,
    last_stats: RecorderStats,
    last_gpu_seconds: Option<f64>,
}

// MTL objects are moved, never shared: every operation requires `&mut self`
// and each command buffer is complete before the head can be used again.
unsafe impl Send for MtpHead {}

impl MtpHead {
    pub fn open(pack: impl AsRef<Path>) -> Result<Self> {
        let ctx = MetalContext::new().context("create Metal context for MTP")?;
        let gpu_pack = GpuPack::open(&ctx, pack).context("open aligned MTP GPU pack")?;
        let mut arena = Arena::new(&ctx.device);
        let token = arena.alloc(1, ElementType::U32)?;
        let widened = arena.alloc_f32(MTP_WIDENED)?;
        let embedded = arena.alloc_f32(MTP_HIDDEN)?;
        let hidden_norm = arena.alloc_f32(MTP_WIDENED)?;
        let embedding_norm = arena.alloc_f32(MTP_HIDDEN)?;
        let hidden_proj = arena.alloc_f32(MTP_WIDENED)?;
        let embedding_proj = arena.alloc_f32(MTP_HIDDEN)?;
        let embedding_tile = arena.alloc_f32(MTP_WIDENED)?;
        let hyper = arena.alloc_f32(MTP_WIDENED)?;
        let block_out = arena.alloc_f32(MTP_HIDDEN)?;
        let hc_workspace = HcWorkspace::new(&mut arena, 1, MTP_HIDDEN, MTP_STREAMS, 256)?;
        let hc_outputs = HcOutputs::new(&mut arena, 1, MTP_HIDDEN, MTP_STREAMS)?;
        let qsa_workspace = QsaWorkspace::new(&mut arena, 1)?;

        let qsa = MtpQsa::open(&ctx, &gpu_pack, DEFAULT_KV_CAP).context("open MTP QSA")?;
        let attn_hc = HcBlock::open(
            &gpu_pack,
            &format!("{MTP_LAYER_PREFIX}.attn_hyper_connection"),
            true,
        )?;
        let mlp_hc = HcBlock::open(
            &gpu_pack,
            &format!("{MTP_LAYER_PREFIX}.mlp_hyper_connection"),
            true,
        )?;
        let moe = MoeBlock::open_with_prefix(
            &gpu_pack,
            MTP_MLP_PREFIX,
            MTP_GROUP_SIZE,
            MTP_DENSE_GROUP_SIZE,
        )?;
        let moe_workspace = moe.workspace(&mut arena, TOP_K)?;
        let mixer = HcBlock::open(&gpu_pack, MTP_MIXER_PREFIX, false)?;
        let lm_head = Qmat::open(&gpu_pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;
        ensure!(
            lm_head.bits == LM_HEAD_BITS && lm_head.input == MTP_HIDDEN,
            "{LM_HEAD_BASE}: expected q{LM_HEAD_BITS} with input {MTP_HIDDEN}"
        );
        let vocab = lm_head.out;
        let logits = arena.alloc_f32(vocab)?;

        let embed_weight = tensor(&gpu_pack, &format!("{EMBED_BASE}.weight"))?;
        let embed_scales = tensor(&gpu_pack, &format!("{EMBED_BASE}.scales"))?;
        let embed_biases = tensor(&gpu_pack, &format!("{EMBED_BASE}.biases"))?;
        ensure!(
            embed_weight.shape.first().copied() == Some(vocab),
            "embedding/lm_head vocabulary mismatch"
        );
        let pre_fc_norm_hidden =
            norm_tensor(&gpu_pack, "mtp.pre_fc_norm_hidden.weight", MTP_WIDENED)?;
        let pre_fc_norm_embedding =
            norm_tensor(&gpu_pack, "mtp.pre_fc_norm_embedding.weight", MTP_HIDDEN)?;
        let fc_hidden = dense_tensor(&gpu_pack, "mtp.fc_hidden")?;
        let fc_embedding = dense_tensor(&gpu_pack, "mtp.fc_embedding")?;
        let pipelines = pipeline_cache(&ctx).context("compile MTP Metal library")?;

        Ok(Self {
            gpu_pack,
            ctx,
            pipelines,
            arena,
            token,
            widened,
            embedded,
            hidden_norm,
            embedding_norm,
            hidden_proj,
            embedding_proj,
            embedding_tile,
            hyper,
            block_out,
            logits,
            hc_workspace,
            hc_outputs,
            qsa_workspace,
            moe_workspace,
            pre_fc_norm_hidden,
            pre_fc_norm_embedding,
            fc_hidden,
            fc_embedding,
            embed_weight,
            embed_scales,
            embed_biases,
            layer: MtpLayerGpu {
                attn_hc,
                qsa,
                mlp_hc,
                moe,
            },
            mixer,
            lm_head,
            vocab,
            last_stats: RecorderStats::default(),
            last_gpu_seconds: None,
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn cache_len(&self) -> usize {
        self.layer.qsa.cache.len()
    }

    pub fn cache_cap(&self) -> usize {
        self.layer.qsa.cache.cap()
    }

    pub fn last_stats(&self) -> RecorderStats {
        self.last_stats
    }

    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.last_gpu_seconds
    }

    /// Last MoE routing, after a completed draft/history step (diagnostics).
    pub fn last_moe_routing(&self) -> crate::blk_moe::MoeRouting {
        self.moe_workspace.routing()
    }

    /// Last block input/output, after `update_history` (diagnostics).
    pub fn last_mlp_mixed(&self) -> Vec<f32> {
        self.hc_outputs.mixed.as_f32().to_vec()
    }

    pub fn last_moe_output(&self) -> Vec<f32> {
        self.block_out.as_f32().to_vec()
    }

    pub fn last_moe_probs(&self) -> Vec<f32> {
        self.moe_workspace.probs.as_f32().to_vec()
    }

    pub fn reset(&mut self) {
        self.layer.qsa.cache.clear();
        self.last_stats = RecorderStats::default();
        self.last_gpu_seconds = None;
    }

    pub fn truncate_history(&mut self, len: usize) -> Result<()> {
        self.layer.qsa.cache.truncate(len)
    }

    fn validate_input(&self, widened: &[f32], token: u32) -> Result<()> {
        ensure!(
            widened.len() == MTP_WIDENED,
            "MTP draft expects {MTP_WIDENED} widened values, got {}",
            widened.len()
        );
        ensure!(
            widened.iter().all(|value| value.is_finite()),
            "MTP widened input contains NaN or infinity"
        );
        ensure!(
            (token as usize) < self.vocab,
            "token {token} is outside vocabulary {}",
            self.vocab
        );
        ensure!(self.cache_len() < self.cache_cap(), "MTP KV cache is full");
        Ok(())
    }

    fn load_input(&mut self, widened: &[f32], token: u32) {
        self.widened.fill_f32(widened);
        self.token.as_bytes_mut()[..4].copy_from_slice(&token.to_le_bytes());
    }

    fn encode_prepare(&self, rec: &mut Recorder<'_>) -> Result<()> {
        k_elem::embed_rows(
            rec,
            &self.embed_weight,
            &self.embed_scales,
            &self.embed_biases,
            &self.token,
            &self.embedded,
            MTP_HIDDEN,
        )?;
        shifted_rms_norm(
            rec,
            &self.widened,
            &self.pre_fc_norm_hidden,
            &self.hidden_norm,
            MTP_WIDENED,
        )?;
        shifted_rms_norm(
            rec,
            &self.embedded,
            &self.pre_fc_norm_embedding,
            &self.embedding_norm,
            MTP_HIDDEN,
        )?;
        crate::k_dense::matmul(
            rec,
            &self.hidden_norm,
            &self.fc_hidden,
            &self.hidden_proj,
            MTP_STREAMS,
        )?;
        crate::k_dense::matmul(
            rec,
            &self.embedding_norm,
            &self.fc_embedding,
            &self.embedding_proj,
            1,
        )?;
        k_elem::tile_embed(
            rec,
            &self.embedding_proj,
            &self.embedding_tile,
            MTP_HIDDEN,
            MTP_STREAMS,
        )?;
        k_elem::add_rp(rec, &self.hidden_proj, &self.embedding_tile, &self.hyper)?;
        Ok(())
    }

    /// Run only `_prepare_inputs_eager`, for parity diagnostics. This does not
    /// advance the MTP KV cache.
    pub fn prepare(&mut self, widened: &[f32], token: u32) -> Result<MtpPrepareOutput> {
        self.validate_input(widened, token)?;
        self.load_input(widened, token);
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        self.encode_prepare(&mut rec)?;
        let (stats, gpu_seconds) = finish_recorder(rec)?;
        self.last_stats = stats;
        self.last_gpu_seconds = gpu_seconds;
        Ok(MtpPrepareOutput {
            hidden_norm: self.hidden_norm.as_f32().to_vec(),
            embedding_norm: self.embedding_norm.as_f32().to_vec(),
            hidden_proj: self.hidden_proj.as_f32().to_vec(),
            embedding_proj: self.embedding_proj.as_f32().to_vec(),
            prepared: self.hyper.as_f32().to_vec(),
        })
    }

    /// Equivalent to `mtp_forward(..., return_hidden=True)` for one row.
    pub fn draft(&mut self, widened: &[f32], token: u32) -> Result<MtpDraft> {
        self.validate_input(widened, token)?;
        self.load_input(widened, token);
        let mut rec = Recorder::new(&self.ctx, &self.pipelines);
        rec.begin_step()?;
        self.encode_prepare(&mut rec)?;
        self.layer.encode(
            &mut rec,
            &self.hyper,
            &self.block_out,
            &self.hc_workspace,
            &self.hc_outputs,
            &self.qsa_workspace,
            &mut self.moe_workspace,
        )?;
        self.mixer.read_mixed_only(
            &mut rec,
            &self.hyper,
            &self.hc_workspace,
            &self.hc_outputs.mixed,
            1,
        )?;
        qmv(
            &mut rec,
            &self.lm_head,
            &self.hc_outputs.mixed,
            &self.logits,
        )?;
        let (stats, gpu_seconds) = finish_recorder(rec)?;
        self.last_stats = stats;
        self.last_gpu_seconds = gpu_seconds;
        Ok(MtpDraft {
            logits: self.logits.as_f32().to_vec(),
            h_pre_mixer: self.hyper.as_f32().to_vec(),
        })
    }

    /// Equivalent to `mtp_update_cache`: run preparation and the complete layer
    /// for each committed row, but never run the mixer or lm_head. Rows are
    /// processed in order and share the persistent MTP cache. The flattened
    /// pre-mixer outputs are returned for parity/rollback diagnostics.
    pub fn update_history(&mut self, widened_rows: &[f32], tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty(),
            "MTP history update requires at least one token"
        );
        ensure!(
            widened_rows.len() == tokens.len() * MTP_WIDENED,
            "MTP history expects {} widened values, got {}",
            tokens.len() * MTP_WIDENED,
            widened_rows.len()
        );
        ensure!(
            self.cache_len() + tokens.len() <= self.cache_cap(),
            "MTP history update exceeds KV cache capacity"
        );
        let mut output = Vec::with_capacity(widened_rows.len());
        for (row, &token) in tokens.iter().enumerate() {
            let input = &widened_rows[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
            self.validate_input(input, token)?;
            self.load_input(input, token);
            let mut rec = Recorder::new(&self.ctx, &self.pipelines);
            rec.begin_step()?;
            self.encode_prepare(&mut rec)?;
            self.layer.encode(
                &mut rec,
                &self.hyper,
                &self.block_out,
                &self.hc_workspace,
                &self.hc_outputs,
                &self.qsa_workspace,
                &mut self.moe_workspace,
            )?;
            let (stats, gpu_seconds) = finish_recorder(rec)?;
            self.last_stats = stats;
            self.last_gpu_seconds = gpu_seconds;
            output.extend_from_slice(self.hyper.as_f32());
        }
        Ok(output)
    }
}

fn finish_recorder(mut rec: Recorder<'_>) -> Result<(RecorderStats, Option<f64>)> {
    rec.commit_and_wait()?;
    let stats = rec.stats();
    ensure!(
        stats.command_buffers == 1,
        "MTP step used {} command buffers",
        stats.command_buffers
    );
    Ok((stats, rec.gpu_seconds()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_thread_geometry_is_valid() {
        assert_eq!(prepare_threads(MTP_HIDDEN).unwrap(), 512);
        assert_eq!(prepare_threads(MTP_WIDENED).unwrap(), 1024);
        assert!(prepare_threads(0).is_err());
        assert!(prepare_threads(2047).is_err());
    }

    #[test]
    fn combined_source_has_one_mtp_norm() {
        let source = kernel_source();
        assert_eq!(
            source
                .matches("kernel void k_mtp_rms_norm_shifted(")
                .count(),
            1
        );
        assert_eq!(source.matches("kernel void k_qmv_fast_q4(").count(), 1);
        assert_eq!(source.matches("kernel void k_sdpa_vector(").count(), 1);
    }
}
