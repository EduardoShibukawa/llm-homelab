//! Speculative MTP decoding loop on Metal (V15, milestone V-M3).
//!
//! Each speculative step executes:
//! 1. `[pending MTP history (0..k)] + draft × k` via an integrated, shared-context
//!    fused MTP runner ([`FastMtp`]) running on `MetalEngine`'s own `MetalContext`
//!    and `GpuPack` (single `MTLCommandQueue`, single `MTLResidencySet`, zero
//!    duplicate weight mappings). In greedy mode all pending history rows and all
//!    `k` recursive drafts (via `h_pre_mixer` + GPU argmax) execute in **one**
//!    concurrent `MTLCommandBuffer` with zero host roundtrip between depths.
//! 2. `verify(r = k + 1)` via [`MetalEngine::verify_tokens`] over `[last, d_0, ..., d_{k-1}]`.
//! 3. Position-by-position acceptance via [`TokenPolicy`]:
//!    - Greedy: accept iff `argmax(target) == draft` (after logit processing & penalties).
//!    - Sampling: exact probability-ratio + residual correction (`sampling.py:384-480`)
//!      with `model::sampler::shaped_distribution` applied per position over the
//!      accepted history.
//! 4. `commit(n_commit)` on the trunk + `mtp.truncate_history` + deferred
//!    `mtp.update_history` with the authoritative accepted trunk hidden rows.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context as _, Result, bail, ensure};
use backend::recorder::InFlightCommandBuffer;
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use loader::DType;
use model::decoder::DECODER_FLAT_HIDDEN;
use model::engine_api::LmEngine;
use model::model40::MAX_CONTEXT;
use model::mtp::{
    MTP_ATTN_PREFIX, MTP_DENSE_GROUP_SIZE, MTP_GROUP_SIZE, MTP_HIDDEN, MTP_LAYER_PREFIX,
    MTP_MIXER_PREFIX, MTP_MLP_PREFIX, MTP_RMS_NORM_EPS, MTP_STREAMS, MTP_WIDENED,
};
use model::qsa::{HEAD_DIM, NUM_KV_HEADS};
use model::sampler::{
    Sampler, SamplerConfig, SplitMix64, argmax, shaped_distribution, try_sample_with_history,
};
use objc2::rc::autoreleasepool;

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use crate::blk_moe::{MoeBlock, MoeWorkspace, TOP_K};
use crate::blk_qsa::QsaWorkspace;
use crate::blk_top::{ArgmaxScratch, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE};
use crate::k_attn::{
    KvCacheGpu, QSA_HEAD_DIM, QSA_HEADS, QSA_KV_HEADS, QSA_Q_STREAM, QSA_ROTARY_DIM,
    SDPA_2PASS_MIN_KEYS, SdpaArgs, qsa_output_gate, rope_partial, sdpa_vector, split_q_gate,
    sub_f32,
};
use crate::k_elem::{self, rms_norm_row};
use crate::k_fused::{self, FusionConfig};
use crate::k_qmv::{Qmat, qmv};
use crate::metal_engine::MetalEngine;
use crate::metal_engine::plan::{
    DecodePlan, FusionScratch, PosPatchKind, ScheduledPlan, clone_plan_with_swaps, fuse_captured_dispatches,
    precompute_rope_tables, schedule_concurrent, splice_two_pass_sdpa,
};
use crate::mtp::{self, KERNEL_MTP_RMS_NORM};
use crate::pack::{GpuPack, GpuTensor};

/// Default speculative draft depth (`LLMH_MTP_DEPTH` unset/empty).
pub const DEFAULT_MTP_DEPTH: usize = 2;
/// Maximum speculative draft depth (`mtplx_runtime.json`: `mtp_depth_max = 3`).
pub const MAX_MTP_DEPTH: usize = 3;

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
const IDXP_KERNEL_SOURCE: &str = r#"
kernel void k_idxp_resolve(
    device const uint* argmax   [[buffer(0)]],
    device const uint* d1       [[buffer(1)]],
    device const uint* d2       [[buffer(2)]],
    device const uint* d3       [[buffer(3)]],
    device uint*       hist0    [[buffer(4)]],
    device uint*       hist1    [[buffer(5)]],
    device uint*       hist2    [[buffer(6)]],
    device uint*       last_out [[buffer(7)]],
    device uint*       sel      [[buffer(8)]],
    constant uint&     k_prev   [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    const uint d[3] = { d1[0], d2[0], d3[0] };
    uint h = 0u;
    while (h < k_prev && argmax[h] == d[h]) { h += 1u; }
    if (k_prev > 0u) hist0[0] = d[0];
    if (k_prev > 1u) hist1[0] = d[1];
    if (k_prev > 2u) hist2[0] = d[2];
    last_out[0] = argmax[h];
    sel[0] = h;
}

kernel void k_idxp_copy_sel(
    device const uint* src        [[buffer(0)]],
    device const uint* sel        [[buffer(1)]],
    device uint*       dst        [[buffer(2)]],
    constant uint&     n_words    [[buffer(3)]],
    constant uint&     sel_mul    [[buffer(4)]],
    constant uint&     add        [[buffer(5)]],
    constant uint&     dst_stride [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n_words) return;
    const uint row = sel[0] * sel_mul + add;
    dst[tid * dst_stride] = src[row * n_words + tid];
}
"#;

const KERNEL_IDXP_RESOLVE: &str = "k_idxp_resolve";
const KERNEL_IDXP_COPY_SEL: &str = "k_idxp_copy_sel";
/// Stride (u32 words) between GPU-written position params: 256 bytes keeps
/// every `constant` binding offset aligned on any Metal GPU family.
const IDXP_PARAM_STRIDE_WORDS: usize = 64;

/// IDXp: `LLMH_IDXP_DRAFT_CHAIN=0` disables the chained next draft (default on).
fn idxp_draft_chain_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| !matches!(std::env::var("LLMH_IDXP_DRAFT_CHAIN").as_deref(), Ok("0")))
}

const IDXM_SEED_KERNEL_SOURCE: &str = r#"
kernel void k_idxm_mtp_rms_norm_shifted_rows(
    device const float*    x_all     [[buffer(0)]],
    device const uint32_t* weight    [[buffer(1)]],
    device float*          y_all     [[buffer(2)]],
    constant uint&         width     [[buffer(3)]],
    constant uint&         n_threads [[buffer(4)]],
    constant float&        eps       [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const float* x = x_all + (size_t)row * width;
    device float* y = y_all + (size_t)row * width;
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
        const float shifted = mtp_round_bf16(mtp_bf16_element(weight, i) + 1.0f);
        y[i] = mtp_round_bf16(scaled * shifted);
    }
}
"#;

/// IDXm: `LLMH_IDXM_MTP_SEED_PLAN=1` returns the prefill MTP seed to the
/// per-row history plans (pre-batched path).
fn idxm_mtp_seed_plan() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LLMH_IDXM_MTP_SEED_PLAN").is_ok_and(|v| v == "1"))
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

/// Parse an explicit `LLMH_MTP_DEPTH` string.
///
/// Empty string returns [`DEFAULT_MTP_DEPTH`] (2). `0` disables speculation;
/// `1..=3` sets the speculative depth; anything else is rejected.
pub fn parse_mtp_depth(raw: &str) -> Result<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_MTP_DEPTH);
    }
    let parsed = trimmed.parse::<usize>().with_context(|| {
        format!(
            "unsupported LLMH_MTP_DEPTH={raw:?}; expected integer in 0..={MAX_MTP_DEPTH} (mtp_depth_max={MAX_MTP_DEPTH})"
        )
    })?;
    if parsed > MAX_MTP_DEPTH {
        bail!(
            "unsupported LLMH_MTP_DEPTH={parsed}; maximum supported depth is {MAX_MTP_DEPTH} (mtp_depth_max={MAX_MTP_DEPTH})"
        );
    }
    Ok(parsed)
}

/// Read `LLMH_MTP_DEPTH` from the environment (default 2, max 3).
pub fn mtp_depth_from_env() -> Result<usize> {
    match std::env::var("LLMH_MTP_DEPTH") {
        Ok(raw) => parse_mtp_depth(&raw),
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_MTP_DEPTH),
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!("LLMH_MTP_DEPTH must be valid UTF-8 (integer in 0..={MAX_MTP_DEPTH})")
        }
    }
}

// ---------------------------------------------------------------------------
// Exact speculative acceptance & residual distribution (MTPLX sampling.py)
// ---------------------------------------------------------------------------

/// Decision of one speculative verification position (`sampling.py:440-458`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculativeDecision {
    pub accepted: bool,
    pub token_id: u32,
    pub accept_probability: f64,
}

/// Exact acceptance probability `min(1, p(x) / q(x))` (`sampling.py:384-389`).
pub fn acceptance_probability(target_p: &[f64], draft_q: &[f64], token_id: usize) -> f64 {
    let p = target_p.get(token_id).copied().unwrap_or(0.0);
    let q = draft_q.get(token_id).copied().unwrap_or(0.0);
    if q <= 0.0 {
        if p > 0.0 { 1.0 } else { 0.0 }
    } else {
        (p / q).min(1.0)
    }
}

/// Exact normalized residual distribution `norm(max(target_p - draft_q, 0))`
/// (`sampling.py:392-428`).
pub fn residual_distribution(target_p: &[f64], draft_q: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        target_p.len() == draft_q.len() && !target_p.is_empty(),
        "residual_distribution requires non-empty equal-length distributions ({} vs {})",
        target_p.len(),
        draft_q.len()
    );
    let mut residual = Vec::with_capacity(target_p.len());
    let mut total = 0.0f64;
    for (&p, &q) in target_p.iter().zip(draft_q.iter()) {
        let diff = p - q;
        let v = if diff.is_finite() && diff > 0.0 {
            diff
        } else {
            0.0
        };
        residual.push(v);
        total += v;
    }
    if !total.is_finite() || total <= 0.0 {
        total = 0.0;
        for (dst, &p) in residual.iter_mut().zip(target_p.iter()) {
            let v = if p.is_finite() && p > 0.0 { p } else { 0.0 };
            *dst = v;
            total += v;
        }
    }
    ensure!(
        total.is_finite() && total > 0.0,
        "cannot build residual distribution from empty target"
    );
    for v in &mut residual {
        *v /= total;
    }
    Ok(residual)
}

/// Sample one index from a normalized probability slice using [`SplitMix64`].
pub fn sample_from_distribution(probs: &[f64], rng: &mut SplitMix64) -> Result<usize> {
    let total: f64 = probs
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    ensure!(
        total.is_finite() && total > 0.0,
        "sampling distribution has no finite positive mass"
    );
    let draw = rng.next_f64() * total;
    let mut cumulative = 0.0;
    let mut last_nonzero = None;
    for (index, &prob) in probs.iter().enumerate() {
        if !prob.is_finite() || prob <= 0.0 {
            continue;
        }
        last_nonzero = Some(index);
        cumulative += prob;
        if draw < cumulative {
            return Ok(index);
        }
    }
    last_nonzero.context("sampling distribution has no non-zero probability")
}

/// Verify one drafted token against target/draft distributions (`sampling.py:447-458`).
pub fn verify_one_token(
    target_p: &[f64],
    draft_q: &[f64],
    draft_token: u32,
    rng: &mut SplitMix64,
) -> Result<SpeculativeDecision> {
    let accept_p = acceptance_probability(target_p, draft_q, draft_token as usize);
    if rng.next_f64() <= accept_p {
        return Ok(SpeculativeDecision {
            accepted: true,
            token_id: draft_token,
            accept_probability: accept_p,
        });
    }
    let residual = residual_distribution(target_p, draft_q)?;
    let corrected = sample_from_distribution(&residual, rng)? as u32;
    Ok(SpeculativeDecision {
        accepted: false,
        token_id: corrected,
        accept_probability: accept_p,
    })
}

/// Exact analytical marginal induced by one-token speculative sampling
/// (`sampling.py:461-480`).
pub fn speculative_output_marginal(target_p: &[f64], draft_q: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        target_p.len() == draft_q.len() && !target_p.is_empty(),
        "speculative_output_marginal requires non-empty equal-length distributions"
    );
    let p_sum: f64 = target_p.iter().sum();
    let q_sum: f64 = draft_q.iter().sum();
    ensure!(
        p_sum.is_finite() && p_sum > 0.0 && q_sum.is_finite() && q_sum > 0.0,
        "distributions must have positive finite sum"
    );
    let p: Vec<f64> = target_p.iter().map(|&v| v / p_sum).collect();
    let q: Vec<f64> = draft_q.iter().map(|&v| v / q_sum).collect();
    let residual = residual_distribution(&p, &q)?;
    let mut out = vec![0.0f64; p.len()];
    for (token_id, &q_val) in q.iter().enumerate() {
        let accept_p = acceptance_probability(&p, &q, token_id);
        out[token_id] += q_val * accept_p;
        if accept_p < 1.0 {
            let reject_mass = q_val * (1.0 - accept_p);
            for (dst, &r_val) in out.iter_mut().zip(residual.iter()) {
                *dst += reject_mass * r_val;
            }
        }
    }
    let out_sum: f64 = out.iter().sum();
    ensure!(
        out_sum.is_finite() && out_sum > 0.0,
        "empty output marginal"
    );
    for v in &mut out {
        *v /= out_sum;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// TokenPolicy and SpecLmEngine traits
// ---------------------------------------------------------------------------

/// Per-position verification outcome returned by [`TokenPolicy::verify_draft`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyStepOutcome {
    pub accepted: bool,
    pub token: u32,
    pub accept_probability: f64,
}

/// Per-position token selection, logit processing, and speculative verification policy.
pub trait TokenPolicy {
    /// True when the policy selects deterministically (`temperature <= 0.0`).
    fn is_greedy(&self) -> bool;

    /// True when raw GPU `argmax` is guaranteed identical to sampling from the
    /// target logits at the current position (greedy, no active penalties, and
    /// no active logit processor modifying this position).
    fn can_use_raw_argmax(&self) -> bool {
        false
    }

    /// True if any of the next `positions` verified/bonus rows could require
    /// host access to `target_logits` (e.g., stochastic sampling, active
    /// penalties, or a thinking budget that may trigger within `positions`).
    fn needs_target_logits(&self, _positions: usize) -> bool {
        !self.can_use_raw_argmax()
    }

    /// Maximum number of new tokens allowed from this `spec_step` (`None` = unbounded).
    fn max_new_tokens(&self) -> Option<usize> {
        None
    }

    /// True if `token` is a terminal stop token.
    fn is_stop_token(&self, _token: u32) -> bool {
        false
    }

    /// Apply any per-position logit processor before sampling/verification.
    fn process_logits(&mut self, _logits: &mut [f32]) -> Result<()> {
        Ok(())
    }

    /// Propose one draft token from draft logits. In stochastic mode, returns
    /// the exact draft distribution `q` used to draw the token.
    fn sample_draft(&mut self, draft_logits: &[f32]) -> Result<(u32, Option<Vec<f64>>)>;

    /// Verify `draft_token` against `target_logits` at the current position,
    /// applying logit processors and penalties over accepted history, and
    /// recording the resulting emitted token in the accepted history.
    fn verify_draft(
        &mut self,
        target_logits: &mut [f32],
        gpu_argmax: Option<u32>,
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome>;

    /// Sample the bonus token after all drafted tokens were accepted (or a
    /// fallback single AR step), applying logit processors and penalties over
    /// accepted history and recording the sampled token.
    fn sample_bonus(&mut self, target_logits: &mut [f32], gpu_argmax: Option<u32>) -> Result<u32>;
}

/// `LLMH_SPEC_OVERLAP=0` disables the draft/verify-encode overlap (A/B kill switch).
fn overlap_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| !matches!(std::env::var("LLMH_SPEC_OVERLAP").as_deref(), Ok("0")))
}

/// IDXj: adaptive draft depth (`LLMH_MTP_ADAPTIVE=0` disables; default on).
fn adaptive_depth_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| !matches!(std::env::var("LLMH_MTP_ADAPTIVE").as_deref(), Ok("0")))
}

/// IDXl: the periodic probe refreshes the stalest non-chosen depth
/// (`LLMH_MTP_PROBE_OTHER=0` restores the IDXj probe of the maximum depth).
fn probe_other_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| !matches!(std::env::var("LLMH_MTP_PROBE_OTHER").as_deref(), Ok("0")))
}

/// IDXj: picks the draft depth `k <= depth` that maximizes expected emitted
/// tokens per second of step time.
///
/// Each extra verify row costs ~2.6 ms of GPU at r = 3 (IDXj profile), so a
/// deeper draft only pays when its conditional acceptance is high. The
/// controller keeps an EMA of the acceptance at each draft depth (given the
/// previous drafts were accepted) and of the wall time of a step at each `k`,
/// and periodically re-probes the stalest non-chosen depth (IDXl; the IDXj
/// probe of the maximum depth with `LLMH_MTP_PROBE_OTHER=0`) so every
/// estimate stays fresh. Only the speed changes: greedy verification makes every emitted
/// token the target's argmax regardless of `k`.
#[derive(Debug, Clone)]
pub struct DepthController {
    /// EMA of P(draft i accepted | drafts < i accepted).
    accept: [f64; MAX_MTP_DEPTH],
    accept_obs: [usize; MAX_MTP_DEPTH],
    /// EMA of step wall seconds for `k = index` (index 0 unused).
    cost: [f64; MAX_MTP_DEPTH + 1],
    cost_obs: [usize; MAX_MTP_DEPTH + 1],
    steps_since_probe: usize,
    /// IDXl: step counter and the step at which each `k` was last run, so the
    /// periodic probe can refresh the stalest non-chosen depth.
    step: usize,
    last_run: [usize; MAX_MTP_DEPTH + 1],
}

impl Default for DepthController {
    fn default() -> Self {
        Self {
            accept: [0.6; MAX_MTP_DEPTH],
            accept_obs: [0; MAX_MTP_DEPTH],
            cost: [0.0; MAX_MTP_DEPTH + 1],
            cost_obs: [0; MAX_MTP_DEPTH + 1],
            steps_since_probe: 0,
            step: 0,
            last_run: [0; MAX_MTP_DEPTH + 1],
        }
    }
}

impl DepthController {
    const ACCEPT_ALPHA: f64 = 0.15;
    const COST_ALPHA: f64 = 0.2;
    /// Steps between forced probes of a non-chosen depth.
    const PROBE_EVERY: usize = 12;
    /// Observations of a depth before its estimate is trusted.
    const WARMUP: usize = 3;

    fn expected_tokens(&self, k: usize) -> f64 {
        let mut total = 1.0;
        let mut chain = 1.0;
        for i in 0..k {
            chain *= self.accept[i];
            total += chain;
        }
        total
    }

    /// Choose `k` in `1..=max_k`.
    pub fn choose(&mut self, max_k: usize) -> usize {
        if max_k <= 1 {
            return max_k;
        }
        // Warm-up: measure every depth's cost and acceptance first.
        for k in (1..=max_k).rev() {
            if self.cost_obs[k] < Self::WARMUP || self.accept_obs[k - 1] < Self::WARMUP {
                return k;
            }
        }
        let best = self.best(max_k);
        if self.steps_since_probe >= Self::PROBE_EVERY {
            self.steps_since_probe = 0;
            if !probe_other_enabled() {
                return max_k;
            }
            // IDXl: probe the depth that has not run for the longest time
            // (never the current choice). Probing only `max_k` left `cost[1]`
            // frozen once the controller settled on `max_k`, so one noisy cost
            // sample (GPU DVFS moves a step by 10–20 %) locked the choice for
            // the whole server process.
            return (1..=max_k)
                .filter(|&k| k != best)
                .min_by_key(|&k| self.last_run[k])
                .unwrap_or(max_k);
        }
        best
    }

    fn best(&self, max_k: usize) -> usize {
        let mut best = max_k;
        let mut best_rate = f64::MIN;
        for k in 1..=max_k {
            let rate = self.expected_tokens(k) / self.cost[k];
            if rate > best_rate {
                best_rate = rate;
                best = k;
            }
        }
        best
    }

    /// Record one speculative step with `k` drafts, `accepted` leading drafts
    /// accepted, and `elapsed_s` wall time.
    /// `judged` is how many drafts were compared against the target (a stop
    /// token or budget cut after an accepted draft leaves the rest unjudged).
    pub fn observe(&mut self, k: usize, accepted: usize, judged: usize, elapsed_s: f64) {
        if k == 0 || k > MAX_MTP_DEPTH {
            return;
        }
        for i in 0..k.min(judged) {
            let hit = if i < accepted { 1.0 } else { 0.0 };
            self.accept[i] += Self::ACCEPT_ALPHA * (hit - self.accept[i]);
            self.accept_obs[i] += 1;
        }
        if self.cost_obs[k] == 0 {
            self.cost[k] = elapsed_s;
        } else {
            self.cost[k] += Self::COST_ALPHA * (elapsed_s - self.cost[k]);
        }
        self.cost_obs[k] += 1;
        self.steps_since_probe += 1;
        self.step += 1;
        self.last_run[k] = self.step;
    }
}

/// IDXi: an MTP history+draft command buffer committed but not yet waited.
struct InFlightDraft {
    buffer: InFlightCommandBuffer,
    new_len: usize,
    k: usize,
}

/// Speculative extension of [`LmEngine`] consumed by `server::engine_thread`.
pub trait SpecLmEngine: LmEngine {
    /// Advance the engine starting from the most recently emitted (unfed) token
    /// `last`, returning `1..=depth+1` newly emitted tokens.
    fn spec_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>>;
}

// ---------------------------------------------------------------------------
// SamplerTokenPolicy: CPU sampler adapter with exact penalties + RNG state
// ---------------------------------------------------------------------------

/// [`TokenPolicy`] backed by `model::sampler` (`shaped_distribution`,
/// `try_sample_with_history`, `SplitMix64`) with per-position penalties over
/// accepted history.
#[derive(Debug, Clone)]
pub struct SamplerTokenPolicy {
    config: SamplerConfig,
    rng: SplitMix64,
    seed: u64,
    prompt_tokens: Vec<usize>,
    completion_tokens: Vec<usize>,
    stop_token_ids: BTreeSet<u32>,
    max_new_tokens: Option<usize>,
}

impl SamplerTokenPolicy {
    pub fn new(
        config: SamplerConfig,
        prompt_tokens: &[u32],
        stop_token_ids: BTreeSet<u32>,
    ) -> Result<Self> {
        let prompt_usize: Vec<usize> = prompt_tokens.iter().map(|&t| t as usize).collect();
        let validator = Sampler::new(config.clone(), &[])?;
        let seed = validator.seed();
        Ok(Self {
            config,
            rng: SplitMix64::new(seed),
            seed,
            prompt_tokens: prompt_usize,
            completion_tokens: Vec::new(),
            stop_token_ids,
            max_new_tokens: None,
        })
    }

    pub fn greedy(prompt_tokens: &[u32], stop_token_ids: BTreeSet<u32>) -> Result<Self> {
        Self::new(
            SamplerConfig {
                temperature: 0.0,
                top_k: 1,
                seed: Some(0),
                ..SamplerConfig::default()
            },
            prompt_tokens,
            stop_token_ids,
        )
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn has_penalties(&self) -> bool {
        self.config.repetition_penalty != 1.0
            || self.config.presence_penalty != 0.0
            || self.config.frequency_penalty != 0.0
    }

    pub fn set_max_new_tokens(&mut self, limit: Option<usize>) {
        self.max_new_tokens = limit;
    }

    pub fn completion_tokens(&self) -> &[usize] {
        &self.completion_tokens
    }

    pub fn observe(&mut self, token: u32) {
        self.completion_tokens.push(token as usize);
    }

    /// Sample the first token from prefill logits and append it to completion history.
    pub fn sample_initial(&mut self, logits: &[f32]) -> Result<u32> {
        let token = if self.config.temperature <= 0.0 && !self.has_penalties() {
            ensure!(!logits.is_empty(), "logits must not be empty");
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite logit in greedy sample_initial"
            );
            argmax(logits) as u32
        } else {
            try_sample_with_history(
                logits,
                &self.config,
                &self.prompt_tokens,
                &self.completion_tokens,
                &mut self.rng,
            )? as u32
        };
        self.completion_tokens.push(token as usize);
        Ok(token)
    }

    fn greedy_target_token(&mut self, logits: &[f32], gpu_argmax: Option<u32>) -> Result<u32> {
        if !self.has_penalties() {
            if let Some(tok) = gpu_argmax {
                return Ok(tok);
            }
            ensure!(!logits.is_empty(), "logits must not be empty");
            return Ok(argmax(logits) as u32);
        }
        Ok(try_sample_with_history(
            logits,
            &self.config,
            &self.prompt_tokens,
            &self.completion_tokens,
            &mut self.rng,
        )? as u32)
    }
}

impl TokenPolicy for SamplerTokenPolicy {
    fn is_greedy(&self) -> bool {
        self.config.temperature <= 0.0
    }

    fn can_use_raw_argmax(&self) -> bool {
        self.config.temperature <= 0.0 && !self.has_penalties()
    }

    fn max_new_tokens(&self) -> Option<usize> {
        self.max_new_tokens
    }

    fn is_stop_token(&self, token: u32) -> bool {
        self.stop_token_ids.contains(&token)
    }

    fn sample_draft(&mut self, draft_logits: &[f32]) -> Result<(u32, Option<Vec<f64>>)> {
        if self.config.temperature <= 0.0 {
            ensure!(!draft_logits.is_empty(), "draft logits must not be empty");
            return Ok((argmax(draft_logits) as u32, None));
        }
        let q = shaped_distribution(
            draft_logits,
            &self.config,
            &self.prompt_tokens,
            &self.completion_tokens,
        )?;
        let token = sample_from_distribution(&q, &mut self.rng)? as u32;
        Ok((token, Some(q)))
    }

    fn verify_draft(
        &mut self,
        target_logits: &mut [f32],
        gpu_argmax: Option<u32>,
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        if self.config.temperature <= 0.0 {
            let target_token = self.greedy_target_token(target_logits, gpu_argmax)?;
            let accepted = target_token == draft_token;
            let token = if accepted { draft_token } else { target_token };
            self.completion_tokens.push(token as usize);
            return Ok(VerifyStepOutcome {
                accepted,
                token,
                accept_probability: if accepted { 1.0 } else { 0.0 },
            });
        }
        let target_p = shaped_distribution(
            target_logits,
            &self.config,
            &self.prompt_tokens,
            &self.completion_tokens,
        )?;
        let one_hot_storage;
        let q: &[f64] = match draft_probs {
            Some(q) => q,
            None => {
                let mut oh = vec![0.0f64; target_p.len()];
                if let Some(slot) = oh.get_mut(draft_token as usize) {
                    *slot = 1.0;
                }
                one_hot_storage = oh;
                &one_hot_storage
            }
        };
        let decision = verify_one_token(&target_p, q, draft_token, &mut self.rng)?;
        self.completion_tokens.push(decision.token_id as usize);
        Ok(VerifyStepOutcome {
            accepted: decision.accepted,
            token: decision.token_id,
            accept_probability: decision.accept_probability,
        })
    }

    fn sample_bonus(&mut self, target_logits: &mut [f32], gpu_argmax: Option<u32>) -> Result<u32> {
        let token = if self.config.temperature <= 0.0 {
            self.greedy_target_token(target_logits, gpu_argmax)?
        } else {
            try_sample_with_history(
                target_logits,
                &self.config,
                &self.prompt_tokens,
                &self.completion_tokens,
                &mut self.rng,
            )? as u32
        };
        self.completion_tokens.push(token as usize);
        Ok(token)
    }
}

// ---------------------------------------------------------------------------
// FRSpec: frequency-ranked pruned DRAFT lm_head (Emenda E9, zero weight copy)
// ---------------------------------------------------------------------------

pub const FRSPEC_N_ENV: &str = "LLMH_FRSPEC_N";
pub const FRSPEC_VOCAB_ENV: &str = "LLMH_FRSPEC_VOCAB";
pub const FRSPEC_DEFAULT_N: usize = 65_536;
pub const FRSPEC_BUILTIN_VOCAB: &str = "builtin:qwen38-code-64k";

const FRSPEC_CANONICAL_VOCAB_ROWS: usize = 248_320;
const FRSPEC_CANONICAL_COUNT: usize = 65_536;
const FRSPEC_CANONICAL_BITMAP_BYTES: usize = 31_040;
const FRSPEC_CANONICAL_IDS_FNV1A64: u64 = 0x59d9_57cc_07a3_0e37;
const FRSPEC_CANONICAL_BITMAP_B64: &str = concat!(
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "////////////////////////////////////////////////////////////////////////////////////////////////",
    "//////////////////////////////8/wNUUkHDvwAuAMe1vJil5m3HbjLJKSzw/jlhTxksIZk5IiWuckNsscNBiVgqjp5Rd",
    "QBSkHqb5oxxilJKk4y8zyqNJZ7VfcVGsQ5mgdMxjS+YELInLygcIw12pjTamjDr6ATnTiPHl9DogkpFEwsIRAYmyTSKHDM66",
    "KMqYWhAT9+5ckEJnD5sjdR1ZSIAEtOTAvEo9hm5RQyazuFt36pMgeVVxconCypiL1c9k3RKTpeQfNiClkN2zx36Ey0tiJKDC",
    "2pU1Dfa5KlC6T8fxu4px/cTHUCEIPw6GYxHQQgcQ7FEWIC8pxXQISNjYKbgkwihbIZjFA6Ep9KuiqHI6mGqS+gB4WfcfQD8q",
    "TuPHZwChaM/ZYoByEQRtzvg5+7j5GAR6JUA3qT6JscYhKdZBhbSI0F7coBRaOYLBShsFaN4hShoiFQuLqWd/SqSaNXxoLqfD",
    "neyhBEMH7za4oNTwDKypsHAZ+jXsEzuitQU9Z3aPkdLNFbIwhgP2JBPjBlDlAwDLgXekPggbJgCUVuYFVvPfYeUE+UAJSboZ",
    "ALajIiBKCoOxSVIc7DmIGlAYg0C0BTWeVhoOeglBm7FgkUyLKzlCGAligAXZkWUGYkAEVTA+HIIuSKoedSnEzoOyAsMXyxoo",
    "dOj5CUSV2/clrYVAMTGgCAEnmQ9yYMB3QiTWKKhq+IjNGOA3MekR+bQbHXFMMVLqMzBwYFzZA/jQ/VbAIYDpolexEiELVoLp",
    "OcpZWK0mhJqBEFcuHFQDxoVpdJm20sWyI6WUFGpSERJaQg7YQ4lBjYSw/oRWD17hkRkxepRDEEGwvRQfHGASTlJhXM4LagxJ",
    "BjkJAIpUkMQNPLlCsgGHgvgZIIAO5t+LAeecL1BU6MebQHN0pbBBBN6goPJCYWDUgXjBOc6oEAAW/q20gNSoAIkcFS5BGYCf",
    "McaKcnT8tcQgiSFpMIeMHVIEabZjEkVyJTJyEx2qcBcv0EdMspRCJRSm+I3eMkTYdco/2iPbICGcEpYBSRK5WzOQmQgEImeY",
    "Pm8xM2Ny+G/gzIkgYhkxSQ3biEILkiw7IMtY6punIh2hkiFCvEBALFxIGgDxB0gRCxIkAyTByQAQCLNyUXEIXIhQNQXSSIEH",
    "/QQZmHzKClsSXgzbkFTnkaabZiLj5igYgQalfHRBMgoAJugfRDkEkcGAUrBsMmjWSBExBCfx3LLjlqMu2jA9rj0YKjBBd1KT",
    "AgSVNy/HAXLwU0mYniEgBiACNTIB5AR4jdVC0i4wbYqQJ4IHmEJORWeEtoaSzmE1YszIYmyQoy/DMZ87I8mIHfrZqm7s6A4h",
    "C5Boy8ArFoaSwW719Fphpbo3MCSRqGRjCBJHIoPVuDAPG7OQCGCEZc7eIBiixkJAmWWs4NEgDQuDDBIADAUcCHBqCLAAMCRW",
    "apqCcETodvLkJEyAWuwIXSg4BOXMGbWEwjBRAzJMtOBjEx0ZqhaLRyiqJNiNuQIKimYK0mpPUiiB6MuVGmM+s/D6SqldAbAc",
    "0O2AcTYtDiEUjDkS6uzCvywSYwFfa4AbJUCxB1KvHD2QEmzYoJG1AKgcEEOTOUSAMwONtrxTSjcjoWU1UcIakis5KAGVuoWB",
    "iCC4uaQAiQToJUQLNCy6vfshNMwKAkgpJBrKFIgrdBAcQFJNAdRDWOgCFgDV4Rig0Te3osUDspYkAoUiBeqqBQJcDih4TgAn",
    "ji4EBPFPBYEJ5IEJkB2rAgQJU0yisghOMuARk04PAuPjEAo4EAlQC4lcHtiYPMog9xMGqMIPSUgIjgnz9BZB1MD0H5SF1VM9",
    "sJ0CiEQMpKyhk5pWBQkIDbRHQLEmpyAcnSwJGIMQBKZvc+hA4g2YkcYk0RGBFVW1Qd6YDzlgBhLBhb9gQNRhlZK5hIUhTM7o",
    "oDhUQXePM6jDIBDGTkuCLNEQckA+gYjDihYEzlDoBtJIYKqFqDSgUkFkOAsuQi4AOQCAEsawYgk9uqAhLPX8ChpWYgWgvEAY",
    "tUgKJ5FTQALBgFURUWZI6A/8ejRRGPv7pYhYxoXEuhKFMqswETdJKMDuAyiAKlIkTocDGBrHiJGMxgsBEyJI0VXCngTuB3T1",
    "ANYJEQIRFBBFDxkGsVEx1RgZBwJYQBTioMK1PCrbkWgBYlkApqShZmg5KIJ0kBAQwGQABIMcGFEmBJAoAKEBhEHYTVVRIcox",
    "sxA4sITAhD6EaScoM1Rg0rKiobAByoh0i4JJLDdGuASqwkaUaLeoCHFJDx6yCDHgUcqqIQbKAONsNOCMDqA5APEvBLgmDxKD",
    "j9hBlYYrz0hs8UI8nMMS9gmgKfD0f5ikAqEwgFrLm4ZYZ0KwhNMLbaTdJIDEEjAF/AMGBhtnCMOwCRLgtssBAynS0jgxUDjU",
    "JTKwCUREUiaxiQkMiAtFSIDhuJkqcAxEExrOICBq3qwDokyfwIeiwyKwdAvhinFEcFklLCEEL0ZVF5cUrFAjAFr4VOeTPQRl",
    "GBlVJgAFoWCNIl8E33UQJiAAnwxCDpWge5SUT3BK24wFQFwCJJgGEwaZYYAcyW5v2BFEMywazgeJiUQAgTlYAqgW+mBoSwo8",
    "MmqNxHXJhQJCBzOF0AHnyhOehjLM40UrWJIExFBBgN6nEBAihPsAlRvHQIVUAVvFZBQqaqaBrjUICW1UkVSCmS0shgFBeBIB",
    "XVCnMpyEGDxREYAzhkcMAWKIYJegGgMt3qIzFgcAgGIxIJVHAYkS/o2tRGMKYYhaPiVgk1L4QjuIAAM4waFRQE8RBATSBhgC",
    "jVgAEPFFKOfENgZABOBBRczCMKLsYqINJi1SOEIm6SUOjMAhNrECBEzQWQAbkAgAkBGgnkYM0nICkgmEEZDNnqDgBEGwbnyg",
    "AikCUNj+aSUBOAkAHjCSngoDsFIgck7CkkyQ2NCSQoCmHABdICIiIbgFKGJAAwTECABUFNyGCEBAmAtt2jVZoJkVNu0JZCwV",
    "MACQzD1gsB0AZJajVkg4RL0hFmiS4GAoUMqFRiuQASUMLtM4ojBVDKlWYY0PMiiihJIMAxAoAAAnMA1pnDHDAYiagMnF3kWV",
    "FoUQkHrA0YNAJIfwwJF6URLoDwADVCIR7oKzDQAs+CYpYhGAcfV0Uo8EQoCGiENltrQZlaYYiECSZKVIcjCutYN3IDcWoKG3",
    "QI4NkjjAYiBQpmIzgH2h4uMPAi5hkNGCNU5WClVwiAB1isII5RyDKAQwQiAJBFALQCgMtWgtxGkCjEwhUQMkYMlTLVB5GBQZ",
    "QwQJhAhwg47xpChYSeGBWt5GgQCSVBnTXVBK+gQMUyqwvIjEUAsFQNhAZWjIlYQuIEfOggUgk0qAjgNKQUGsAmuAVwHvD4lu",
    "WZkkYUQAKV6DEgiaAecCJArlBDBUE7QehIQWnfNLiGcA0Bx5TPZ6QEjOz9pS1QGoU0OCVc4T2CqARIepCmBTcrjMLEuoQNGA",
    "DAB0HAH0AgIFQ6CzJkCQXOSEZLiVQxtBZElBfCS6dGyYFvPAALuwRtgEpQAAYEIKdCJjg1AGaBCQouAQgALkXiAGFFzQU8iC",
    "VkiA5iVlIAgUtpSvh1iL7LIBQAUQIBSXkYlSOOCnQwAIWTWUcA9JwBtCv1WR6IBEhJMGQgnIhHslTBQCCAYrgUhNpwQsQxHw",
    "4FaQgOFXKDA0EoAa4EIS6AKACO7JACICgUMjsjYpKDQBBMbwKrtqCiQ4uKJSAEpAMRgYTmwBYHYQCZixCA4AQXQAiBAx8JRp",
    "CkgCVEoyxAGIEYgBAAiBUFApqzhhB5rPhwmhD6hniUBCAMg1IwCgZ0QyEhkigfTgiAJplAa4AQAEdeOhU6DQxzE6SwiVoIpF",
    "ICMYFSCBQqE+NqYoBBjCRg3m4EAARQGCOKggaHSJB0QkOAQaSEiDCGgX2QKYIUOGlAZGCYQ8rk5AZDYgKYfB4gSAQDAC2AiI",
    "MNiocwYmkAGG0MmChlwMUAUJkhxIEamQZ0AMuIOCQCN9BMHU5JJYwgYFoPgIAec5mIN5NJUGJibBWIIKgsCAgMYAaAOnQCAF",
    "FABDAHiBAjaBkQ6BELDJbM5HGwJwwxRBDQKEEcXtworHAi7HIqnl4F9dBI0DYwQos/piABQBUMtCh2IVAAIAliwMcDACANG0",
    "xuAgqUQBFbBRn4IjQGD0iocCmM0gAnjUMV8DdUkJEgpAckiTEoCxOE0EcE0bBjJAgPBGwRFYATpYIgNQ5UQCWBArJFBehACc",
    "QjzeOGnjJ0EOIRDgICWyASLECQkKCQFmC8cDQlEGR51IhCzWCuDEEgwyLBiqApgSiweEsgng6BVCoUICbcMFHYIInUY2BghE",
    "kTEsxHjBKLBIlh8EUgM22XAVGhlRTqDHRDQ4HgsIcHJIBEGhYE/BGQGwmFQEQh9QkJkyJgjEmuB7MwEpxYkBlUlBCYqYd2FB",
    "EAOYWbKPgU6cw4qZNAMAELttVENSQQKQogkDjLiZAIBK0AzgCCkCoFAsVgSGJUEnQCCIQgVBIw1pAgABwEy6SNgFkx4jJGJB",
    "kBKSRKkFAKEOmgBqBFYcFwEESXRhCGLbBAw0t0AgORMAojFnBQTCBySgoPQRHAwOW8IkAaCICHyb5UWjBiVDClDEUrBIgigi",
    "oAA4wihIjTMiAAJMIAVIiMgy0YrMoGCoCQVInCLQAMJiIeDEaEOABQekFBLgBABEHAzwCMAAYEsixwJTDBHEIgJSjOeBjjBG",
    "oGDyDDDyQe6bFARgxBriGQEzCAhcKQyJBwgjAJiMIFZKJQoDJoihcSFIGVGJEQOgDCcMQyQSIFgMJNAdKAhAIaQaBKRUqsQB",
    "kzQhWjCAgaEEFpoACgrBBhw8hwk0APAHFB1BwiFoiFsATcCYCQqmroPBmAxAghA5sQEpisKrLABKAiYSCCsBMQMFUtIAECBA",
    "GQQfFCACTMqRMI+gACCCQBAemFCTJgw+CN/IYOUCQBAAYCIYSjBCyFcQ0iMhYCBaggIQblLIBMC8jCNuYgwagQxUBwV6kSkV",
    "YkDSOQmWOHEGQQGEEJA8DolkTgkNSQRWhImBMEBOqJ+RQiBEA8iS8lkFemwlBAguUAwUxIJaRIqPWSANDAYBABiCAEgnAuJU",
    "rmLoQMSBjVkxjSEhSAAIkAgBMwFERoQpViwQBFAp6IRmcoE4hYAGgiUwAoVWgDFLCmEQIhSRQJjCQKMcRATA8SBgOAR6FRUM",
    "IkAjRJige4IBEwIIjYYpaTEBAQGpBiCWfiBgAAZAZKLSgkiCBBpAJs/zYCxYAABAIAgQCABkxEiAzIQsB1GOBRtgsQBc0IEA",
    "gQVNJJMAHGAAJWSHJLJABkGAlwUieY5MSAUEWJCBQEkIAWEVYHBQxBAuigAOoNDRAbA+iByCmAmAERgEGoAOZMVIRRLkkK70",
    "QVGECx+ZoDmWhSJALjjIoFEhbBEQYqiHGYIiJGTEAISZBMFILCaVAAxCUAgkCCgRoADARCCgMQMBUGAJweI1RrkQpDtSWABA",
    "AjIAgxgsDIxKBARMUmuNZgABgIoYJM6bAwqZnMqEA1kdFA4TcFIlLAkEFpbKEAcEmKUmBwgDpACF7EUkOOKGQEhsA15oBA2A",
    "ZyiNqoB4AQDDIBgCIAAGMyHIpDbBKIZi9FoMEABVES/KKRAgotEoUgBQoLgADAeS8wSliQDIJCgCDQkDDAwgARkFMmADLSSQ",
    "gylLhsARAQIpgSEAiQaZGnASRgAiEAHAiITAIbxpERBkwwaChhQ3AKMiYRwUIWBAUE8QCwhFQAIIsTNQDhpJGgcKRkKggFIU",
    "QNrkm6BJBYgpwIwDOjARBuCJmAqPIgaggESGTABQGJjJ+QBVwGAIAQIRQCAhXATwGyZAjKACpWBXPDQjsQgdhEBQJxahpEQU",
    "igJUIpeymkgcDDJMIgwANCAgAiXBBFGQIAfCoIoMACYDbEvLQmSWQEgUCEAgikshFIYEEIqE6ZIwPFtCCWJPBJgiCAhVEkIA",
    "EQAgiAACAHFcAFAQWwkACAQJZkGriNYBcwJ5EVAFyMRWAwAADIAEQVm5EiQLCAYlCQSkSFIkJIRgKnWxKIECAICDAIAwrDA8",
    "TIIaQW0IMagS8YUpEAIqA3oGhkGAEBxLSEwohhAFiQCMwA68wZG1ASwpCGRaczJRooAAQOikIOAehBkACoNOwAgABAEeBAiM",
    "ISUwJAAgKAgaQIMgAo8QELIGBQIECAQEGg2xRBowaAdCSKhGAFIAEllYpAmDwFFlArEYwQCREhAKITKRmACAAhDRHEAAEsgY",
    "AEIyIGDAApCwgMR5wSIpjiIGyCEaKiRMSSAIBgI1OMAD5FhAJcEFwQDYISwGAoAKdgFgwAKMUQEdAAWgUZAYMgAZBaIJTk0I",
    "BBwAkJ4BEBCFCAYlNJAFAEMNGEDEJswJggUAQQIFBCACUJhOksBRBBlxSABABmMHiFBMhALAIIBABAggiCQrMQAuBGKgKACj",
    "mKDIFA6kTUQEg6QFE4CAhRCALAA5CBaAvwB1qAwmMERcgbIRQABkASKyn66YBAJgEGARUAipIZBAAgWlKDEACIQDBIAyWVCU",
    "BGwHEYQCREcZFAxgjAkyDB6RmIZIwO9cLqTgAIgiRAAjHECgyU4AIU32XJixBAQwAsBSQAIAEjh0RIAAU8AEGAMMFGwYDCTB",
    "AJoMggA1gAkBMQhBBQ/CEAEGlxHAIADQAEAgiiguOMIYghFRCBJFAACFcIHgIlREQAJAAiGgANDYoIAQFCEkAGwAACJggFAI",
    "A2K0AIAAAAKgDAAKQJZqINIgA0AQD0JEQIIEAjrMwEZA5IgAaaGgBAgAGnBKGZAisYESUkTCSlSAIAAKiQFxwQRmg6FAUK48",
    "EEmRhlLDAMoApQIVBdCABHACYMyUD3GADRIkqKAiAOERFALYXBUmhQICBABCAQAShAIaAQAABAIDAoLTnyIix9TQLWAQjixC",
    "hQAFEBIISNAwyTAIKIpkTInFKIhoBCCeAgAIR6AaQIIOyghCgBKxCHAcElMDGcjIIChEUZABGJGqAGIHDBgAXjQoQCCAIIEA",
    "RIilwKMQQKIgAgAAGEQyRGCyUAcUDihBeBTIoM5CADGA8IxBBMkQAHiCJsAFcQBBGUQORFIQMgACSp4RAEIEBAB4hMJEqQAM",
    "BKARCLiSQiRASBgQgkFVA4GDQGCOkA4SsOQCwHiDKZAJDmRECIKA6FKMNQCmAAwEKkAEwxgT7DGYKwNBNQQrIDMVYlkk0UAQ",
    "ZGwBUAQl5BgHtQAFAAkICAsYwAiASZJAMFmxICiG0A4BjAIRjLIoALqlAngwAGDZLACKAQFQCFgBBgDDD2KgjBCUBkAGFGA4",
    "AUEuMACgAlBkiQRESAQDGEYAEAQBKV9AhCgggBuAAREthglu2SGiCOBAARCECvGAiUggYJIQIgYDIwBoSCQAEAACAkJAAgVX",
    "IAGkMhBHCCQEgmAFxCxBiCFQgAUuwGGAAQfEkgWQAOhlRABGE0QtAEAkQ3BRpI0goRgXCAFbARgLGJCJDyEgEAsKICYYASBn",
    "kIkkBJAKIACceQAySICQMSCoFBGgjAQVrEjgQgQtcTBgggUBDQBEQKBgQAAQwCACgEAFBsCBQRAIpQIkEwHgCAoEQCxAC5AC",
    "QMABkiVAEGAVDAECgFTECAtAIAAKQhKRgxoDyFqQQMrIESFJABAunA/kBBBapCDAEAAiDQBRAsAARkYIUMgoWdoAypQSgQAJ",
    "iVAIKCBuCpQwhABwZYQkPCLiSgcoZEQAJDQCehAghTARwDAIAIDMIBxIJhYsCgGIgBAgYoDFLAwNrgADIDIaRFCQsGRkyAAi",
    "AJBDYkBqEYiHQBMBIkMJBAEAAAHU2USkDBQEEFKGETMCAwrQCAGUAAoAEEKMBIWAmTQ0E2mUCIKkxL8SADggIBEA0CMkCUUQ",
    "FAAVAJKaK5OFqA6ByARAVgEAEQQAABARAIVFAQQwAOCUNQIBABABFpD+Y0QI8aBDAAADkIGhhsCkAQAgQBKlkKgCEhmMASFA",
    "kkA4dIwgEQQBYxAhgLASMmEAACYwQQGAPOoAUhjBQpBgZQAgQbYwIWEIgWIlRAqAAjFqEQGRAPQAQTAEQEtkGAIwgBAkAcEA",
    "pDIO0ACIsKghEAsYQixAiYgAGgMFJAQQGVggSwAWjgAYAAYkfJIFGBCTgaCAAVEAIJmIBwrFCAAWAAQSwCpAKGhJJUORkwK0",
    "AQiAARFwAQCwMAIMAbwAAAgkIIwEAxERJiQh8gloCIKAGEDEAFFAIUiIoKNQGEoZhFAQAJMQAjEBSgDAUSzCjARLAIAK4qko",
    "HQOAEIJkkBDgVAMGAIGRJchAMSAKgFEAQEEEBKKjYGI0wQAAMAgASCACgQoRS0wgBCdQYTAGqSHBgRiFFJaQDwg4zKsAqoYB",
    "AAAEzAQCkYDRFASUFEQSIQQKIIoExCRxDJSEFABkUEGhcQgLQsghECUoCEQBQMIAIQBAAmoCBTVAQCDwgg5YgNHzUBHAIBAE",
    "+DEgBFBLCCBDALBIQPD///99///3////W//dZekv4l/6dWs/FYzjmD7MNbEFh4rfBdMH6Z3A/gYBQpSKQGnAuEYDOjBwwgAY",
    "RDEdBIkqwQEEoBXREqSAAEHAPUAQDlBSSAUHYMBACAaCgAQI8ACBAIAQAAKCAAQFGAsAECABAANKQAAcCESBAZhAECUEBmAB",
    "gINAAMAEFEQAZBoAAFYAAHAAAAAYAwBoAgCAEQAgoASAEAAABCAAACAACB8wAAAAACAAABABABAAQJsAAADAIQAAAEBYlAEA",
    "AAAAPBQAAAAAAAEAQBQAAAEsEAEhAAAAAGACAAAEAAAACAwAIAEEAAAAAAACAQBEEAEAIAACgEENAAgAAAAAUAAAABQiNCAA",
    "AAAAAAAAAABoOUAAACAAgAAAIIQAAIACDBBAAIAABEEAAAAEAEABAAETIgAcACEAAAAAAIoAACAAAAAAYoiEBFgAAAAAgAAA",
    "AIAAAAAAAACAAAAAABgJIAIAEIBAAAIAAAEAAAAACAAAAAAAAAAAAEACECQAAAAEAABAwAAEAAUAAAAAAAAAAAAAAAAAAIAA",
    "AIAAAHBAAPIAAKAUEAAAAAAAAEAAAAAAAAAAIAAAAAAAAAAACAAAAAAIAACAEEBDAAAAAAEACRAAAABMAAAAAAAEAAAAAAAA",
    "AAAAAIAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAIAAQYBMAAoIQAAAABAAAAQAAAAAAAAAAAAAAECCAAAAAAAAAAAQAAAAA",
    "DAAAAAIAAAAABAAAAAAAAAEAAAAAAAAAAAAAAAIAIAAAAAAAAAAQAAABAJAAAAIAgAAIAAAAgAAAAAAAAAIAAAAAAAAAAAQA",
    "AEAAAAAAAACAAAAAMAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAAAAAAgAAAAAAAAAAAAAAgAAAEAAAAAAAAAYAAAAAAAAAA",
    "AAAAAABAAAAAAEAAAAAAAAAAAAAAAAAAAAAABCAAAkAAgAABBgAAAAABQAYAAAgkABAAAAAAIwCABAAAAgBIAAAAEAAAAIAA",
    "AAgAAAAAAAAABEAQGAAAAAAAAAAAAAAAAAAACAIAACAAAAAAIAAAAAAAAAAAAAAIAACAAAAAAAAAAAAAIAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAEAAAA",
    "EAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAgAAAABAAAEAAAAAAAAAAAAgAAAAAAAAgAAAA",
    "AAAAgEAIIBAgAAAAABMAYAAAAAIAEAABAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAgAAAAAAgAAAAAAAAAAAAACAAAAAAA",
    "AAAAAAAgBAAAAAAAAAAAAAgAQAAAAQAAAAAAAAAAACAEAABAQAAAAAAAAIAAAAAAACAAAAAAAAAAgAAQAAAAAAAAACAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAiAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAABAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAA",
    "AAAAAEAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAgIAAAAAAAAAAAAAAAAAAAAAAAAFAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgwAAAAAABAAGBAAAAAAAAAACQAAAAAABAAAAAAAAAAAAAAAAAA",
    "AAQAAAAAEAAAAABAAAAAAAAACAAAAACAIAAAAAAABQAAAAAAAAAAEAIBAAAAAAAAAAAAgAAAAAAAAAAAAAAAAQAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAABAgAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAIAAAAAAAAAAAAAAAAA",
    "AACAEAAAAAAAAgAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "EAAAAAAAAAAAAAAAAAAAgAAAAgAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAEAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAEAAAAAEAAIAAAAIAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAIAIAAAMBAAAEAA",
    "AAAIAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAABAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAABAAAAAQAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAACAAA",
    "AAAAEAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAEAAAAABAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgABAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAEAAACAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "EAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAg",
    "AAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwAAAAAAACAAAAAAAAAAAAIAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAA",
    "AAAAAAAAAAAABAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQBAAAAAAAAQAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAEAAAAAAAAAAACAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAgAAAAAAABAAAAAAAAAAAAAAAAgAAAAAAAgAAAAAAAQAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAABAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAIAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAEAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAQAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAA",
    "AAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAIAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAEAAAAAAAAAA",
    "AAIACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKAJgAAAgEAAAAABAAAgAAAAQAAAAAAAAAAQAAAAAAAAAAAIACAgIGAAA",
    "AAAAAAAAQAAAAAAAAAAAAAAAAACAAAAAAAEAAAAQAgAAABAAAAEAAAAAAABABAAiAAAEACQAQAAAAAAAgABAIAAFgAABFACg",
    "AAAAAAAAAGAAARwAAAAAAAAAAIAACEAAAAAAAAAAARAgAAgAADwEgAAAAAAAAEAAAAAAEABAEAAAAgAEAAAAAAAAAAARDAgA",
    "AQCgAgAQAAAAAAAAAAAAAAAAAAAAAAAAAQEAAAAIIgAAAAAAAAAAAAAAAAQAAAgAAAAAAgIAAAAAggAEAAAAAAAAAAAAAAAA",
    "ACAAAAAQAAAAACAQAAAIAACAAIAAAgAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAABAAAAAAAAgAAAAgAAAAAAIDy",
    "AQAAAAAAAAAAAAAAAAAAAAQAABAAAAAAQAAAAAAAAQAIAIAAQAAAAAAAAAAAAAAABAAAAAAQAAIR5AAAAAAAAAAAACAAAAAA",
    "AAAAAAQAAAAAAAAEAAAAAAAAAAAAAEAAKAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAQAAAAAICAIAAAAAAAAKAAAA",
    "AAaQgDACAqhABAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAA",
    "AAQAIAAAAQgAgAAABAAQAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAFAAAAAAAAAAAAAAQABhCAAACQACkABbJBAAAAAAAAAAA",
    "ABAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAACAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAEAAEA",
    "AAAgAAAAAAACAAAABAAAAAAAoAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAAJAEEAAAgAAAAAABABCAAgAhAAgAAIAABABAAA",
    "AAIAAAAQkogMACAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAABAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAIAAAAAIAAAAAAAAAAAAAAQAAAAACAAAACAEAAAAAAAAAAAAAAA",
    "AAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAgAAAAAAAAAEAAAAAAAAAwIAAEAAAAAAACAABAAAAAAAAAAAA",
    "AQAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAIAAAAAAQAAAAAAABAAACAACgAAACAAAgAAAAAAgAAAAAAEAAAAAA",
    "AAQAAAAAAAIAAgAAAAAQAAAAAAAAAAAAAAAAQAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAABAAACAAEAgAAEAAAAAAAAEAAAAAAAAABAAAAAAAAAAAgBABAAAAEUAAgAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAA",
    "QAEABACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAEAAAAAAhEAAAAAIAACABAQIAQAQQgAxIg",
    "4QjIIigAIAQAgACAAAAAQBAAAIQABBAAAAAAAAAAIAAIAAAAAgCAAIgAAAAAAAAAAAAEAAQAAAIAAAAAAAAAAAAAAAAAACQA",
    "AAAABAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgBAAAAAAAAAAEAAAAAAAAAACAAAAgAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAABAAAAAAAAAAAAAAAAgAAABAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAIAQCAAAAAAAAEAAAAAAAAgA",
    "AAAAABAAAAAEAEAAAACAEBAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAA",
    "AAAAACAAAAAAAAIIAABAAAAAAAAAAAAAAAAAAAAAAAQAAAAAACAAAAAAAAAAAAAAAAAABgAgAAAAAAAAAAAAAAAAAAAABAAA",
    "AAgAAAAAQAAAEBAAEAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAgAAAACAAAAgAAAWAAAAAAAAAAAAIAAiAAAgAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAEQAAAAIAAAAAAAAAAAIAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAQAAAAAAAAAACAAA",
    "AAAgAAgAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAACAAAAABAAAAAAAABAA",
    "AAAAAAAAAIAAAAAAAAAgCAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAQAAABAAAAAAIAAQAAACAAAAC",
    "BAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAQCAAAAAAAIAAAAAAACAAABAiAAAAACAAAAAAAAAAAAAAAAAAAgAAAAAACAAABA",
    "AAAAAAAAAAAAAAEAAIAAAAAAAAAAAACAAAAAAAAIAAAAAAAAAAAAAAEAQAAAAAAAAAIAAAAAAAAAAAAAIAAAAAABAAAAAAAA",
    "AAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAIAAAAAQAAAAAAAAAAAQAAAAAAIAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA",
    "AAAAAAgAAEAAAAAAAAAAAAAAAgQAAAAAAQAAAAEAABAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAA",
    "AAAAEAAAACAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAABAAACAAAAAAAACAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAABAAQAAAAAAAAAAAAAAAAAACAAAQAAAAAABAAAAAEAAgAAAAAAACAAAAAAgAAACAAAAAAEAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAABCAAAAAAAAAAAECAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAA",
    "AACAAABAAAAAIAAAAAAAAAAAAAAAAABAIAAGAABAAEEkAAAACAAAAAKAAAADEIBIBACIAACAAABgACDAAHAAAEAABAAAAAAA",
    "BAACCAgAAAAwAQAAAAAAAAABgoQALQAAiABCAIGCAgAAUwCgQYIBAEAAAACKBIAGgUAAAAkAAAAIAEBEIAAAAAEAAAAAAAAA",
    "AACgAAAAAAABAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAQAAAAAAAAAAAAIAAAAAAAQAAAAAAAAAAAQAA",
    "AAAAAAAABAAAAAAAAQAAEAAAAAAAAAAAAAAAQAAAAAAAAAAAAAgBAAAABAAAAAAAAAAAEhAAAAAAAAAAAAAAAEAAAAAAACAA",
    "AAAABAAAAAAAAAAAAAAAAAQAEAAAACAAAAAAAAAAAEAAAAAAAEAAAACAAAIAAEBABAAAAAAIAAAAAAABAAAAABAAAAACAAIA",
    "AAAAAAAAAAAAAABAEIAABAAEAAAAAAABAAAAAAAAIAAAAAAAAAAAACUAAAAAABAAAAAAAAEAAAAQAAAAAAAAAgAAAAAAAEAI",
    "AAABAAQAAAAgCAQBAAAgAAAAEAACAAAAAAAAAACAAAAAAIgAIAAAAAgAQACAAAAgAAAAAAAAAQAAABAAAAAAkAAAAAAAAACA",
    "AAGAAAAAAAAAAAAAAAEAAYAAAAAAAAggAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAgAAAAAAEAAAAAAAAACAAgAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAABAAAAAAAAACAAAAAAABAAQAACAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAhAAAAAAABAAAEAAAAAAAAA",
    "AAAEAwAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAIAEQAAAAAAAAAAAAACAAAEAAgAAAQAAAgAAAAAAAAAAAAAAAAwAAAACAAAAC",
    "QCAQAAAAAAAAAAABAAABAAABIAAAAAACAAAAAAAIAAAAAAAAAIAAAAAAAAEAAgBAAAAAAAIAAAAAAAAAAgAAAQAAAAAAAAAA",
    "AAAAAgAAAAAAgAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAEAAAAAAAAAAAAABA",
    "AAAAAAAACAAAAAAAAAAAAAACAAQAAAAAAAAAAAAAAAAgAACABAAAAAAAABAGAAAAAAAEAAAAAABAAAAAAAAAAAAAAAYAAAKC",
    "AEAAAAAAAAAAABAAAAIAAAAAAAAgAAAAAAAAAAAAAAAAACAAAAAAAAAACAAAAAAAAEAAAAAAAgAAAAAAAIAABAAAAAAAAAAA",
    "AAAAAAAAAgAAAQAgIIAAAAAAAAAAIAAAABQAIAAAAAABAAAAAAQAAAAAAAIAAABABAEIAAAAAAAgAAAAAAAAAAAIAAQCEAIA",
    "AAAAAAAAAABEIAAAEAAABAAAEAAAAIAACAAAAAAAAAAgAAAAAAAABAAAAAAAAAACgAAAAAFAAAAAAAgYAAAAAIAAAAAAAAAA",
    "AAAAAAAAAABCAAAAAAAACBAAAQAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAIBAABBAAAAAAAAAABEQAgAAAAAACAAAg",
    "AAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAACAAAAAAAAABAAAAAAAACAAAAAAAAABIAAFAEAA",
    "AAAAAAAQAAAAAAAAAAAAIAAAIAAAAAAAABAAAEEAAAAIAAAIAAAAAAACAAAAAAACQACEAAAAAAEEABAAAAAAAAAAAAAgAAAA",
    "EAAAwAAAAAAAAAAAABAgEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAIAAAAAAAAAAgAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAABABAAAAAAAAAAYgAAAAAAAAAAAAAAAAAAAACAAEAAAAAAAAAAAQAAAAAAAAAAAAAAI",
    "AAAAAAgAAAAAAAAAAAAAAIAAAAAAAABAgAJAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAEAEBAAEAAAAAAIAA",
    "AQAAABQAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAJCIEACAAgAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAQAAAAAAwAAAAAAAAAAAAAAAAABEAAAAAAIAAAAAAAAAAAAAAAAAAgAAAAABAAAAAAAAAAAAAAAAAAAAAAAAgACAAIAAAA",
    "ACAIIAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAIAAAAAAAEAoAAAAAAAA",
    "gAAAAAAAAAAABAAAEAAAAAAAAAAACAAABAAAAAAAAAAAAAAAAAAAIAAAABAAAAAAAAAAAAAAAAJAAAAAAAAEAAAAAAAgIAAA",
    "AAAAAAAQAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAGAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAQAAAAAAAAgA",
    "AAAAAAIAAACAAAAAIAAAgABAAAAAAAAAAAAAIgAAAAAAQAAAAAIAAAAAAAAAAAAAQgAAAAAAAAAAAAQAAAAAQAAAAAAABAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAABEEAAAAAAAAAACAAAAAIAAQAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAIAABAAIAAAAAAQAAAABQAAAAAAAEAAAAAAQAAAA",
    "AAAAAUAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAIAAAAAAIAAAACAAAAABIAAAAAAAAAAAAAAAQAAAAAMAAAAAABAAAAAA",
    "AAAABCAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAIAABAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAQAAA",
    "AAAAAAAAAAAAAAAAAABAAAAAQAAAAAAQAEAIAAAAAAAAAAAQAAAAIAAAAAABAAAAAgIAAAAAAQAAIAAAAAAAAAAAAAAACAAA",
    "AAAAAAAIAIAAABAAABAAAAAAAAAAAAAAAAAAAAAKAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAABAAAAAAAAAAEA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAEAAAAAAABAACAAEEAAAAAAAAAAAAAAAA",
    "BBAAAACAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAIAEAAQAQABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAQA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAABAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAwAA",
    "AAAAAEAAAAAAAAAgAAAAAAAAFAAAAAAAAAAAAACAAAAAAAAAEAAAAAAAAAAAKAAAAAAAAACAAAAIAQAAAAAAAgAAAAAAAAAA",
    "AAIBBAAAAQAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAgAIAAAAAAAAAAAAAAAAAAAAAAAAEgAAAAAAAACgAAAAA",
    "AAAAAAAAAAAAAAAAAQAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAACCAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAA",
    "AEIAAAAAIAAQAAAAAAAAAAAAAAAgAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAEAAAAAAAAAAAACAAAA",
    "AAAAEAAAAAAAAAAAgAAAAAAAAAEAIAAAAIAAAAAAAAAAAAAgABAAAAAAAAABAAAAAAAEAAAAAEAAAAAAQAAAAAAAIAAAAAAA",
    "AAACAAAAgAAAAAAAAAAAAAACAAgAAAAAAAAAAAAAAAAAAQAABAAQAICAAAAEAAAAEAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAA",
    "AQAAgAAAAAAAABAAAAAAIAAAAAAAAAAAAAAAAAAgAAAAAAIAAAAAAAAAQAAAAAAAAAAAAAAAQAAAAAAAAAAQAABBAAQEAAAg",
    "AAAAAAAAAAAAAAAAAAAgABAAAAAAAAAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAgAAEgAAA",
    "AAAAACAAAAAAEAAAAAAAABBAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAACAAAAAAAAAAAAAAAAAAAAACAAAIAAAAAAACAAAAA",
    "AAAAAAAAAAAAAAAAAAAAEAABAAAAAAAAAAAAAAAAAgAAAEQAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAgAAAAAIAAAAgIAAAAA",
    "AAABAAQAAAAAQAgAAAIAAAAAAAAAAAAAAAAAAAAAAAAAACAAAEAAAAACAAAAAAAAAAAAIAAAAAAAAAAABAAAAAAAAAAAACAA",
    "ACAAAAAAAIAAIAAAAAAAAAAAAAAACAAAAAAAAAAAABAAAAAAAAIAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAABAA",
    "AAAAAAgYAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAgAAIAAAEAA",
    "AAAAAAAAAAAAAAAAAAAAAAABBEAAAAAAAAAAAAAAAAAAACAAAAAIAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAACAAAAAAAgAAAAAAAAAAAEgAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAEAAAgAAA",
    "AQAAAAAAEAgAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAIAAAAACAEAAAAAgAAAQAAAAAAACAIAAAAAAACAAEAAAACAAAACAAAA",
    "AAAAAAAAAAAAABAAAIAAAAAAAAAAABAgAAAAAAAAAAAAAAAAAAAAGACgAAAQAAgAAAgBAAAAAAAAgAAAAAAAAgQAAAAwEAAA",
    "gAAAAAAAAACIAAAAAAAAAAAAAAAAAAAgAAAAAAAAIEAgIAAAAAAAAAAAAAAAAAAAAAAAAAAAAEIAgAAAIAAAAAAAAAAAAAAA",
    "EAAAAAAAAAAAAAAAAAAAAAAAgQgAAAAAABAAAAAAAAAAAAAAAAAAAAAAIAAAEAAAQAAAAAAAACAEAAAAAAQAAAAAAAAAAAAC",
    "AAAAAAAAACAAAAAABAAAAAAAACAAAAIAAAAAgAAAAEAAAAAAAAAAAAAAAACABIAAAAAAAAAABAAAAAAAAAAAAAAAQAAAAAAQ",
    "CAAAEgAAAAAgAgAAAAAAAACAAAAAABAAgAAAAAAABAAAAAAAAEgAAAAAAAiAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAQAgAAA",
    "AAQgABAAAAAAAAAQAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAIAIgAAAIAAQAAAAAAAAAAAAAAAAEAAAAAAAAIAIAAA",
    "AAAEAAIAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAABgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAA",
    "AAAAAAgAAEABAAAgAAAIAAAAAAACAAAAAAEAAAAAAAAAgAAAAAAAAAAAAAAAAAAACAAAAAAABAAAQAIAAABAAAQAAAAIAAQA",
    "AAAAAAAAAQAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAABAhAAAAAEAAAAAAAAAAAEAAAAAQA",
    "IAIAAAAAAAAAAAAIAAAAAAAAACAAAAAAAIAAAAAAAAAQAAAAAAAAAAAAAAAAQAAQAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAABAABAAAAAAAACAEAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAASAAAAAEAAAAAAAAAAAAAAAAAAAAI",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAABAAAAAAAAAAAAQAABAAAAACAAAEAAAAAAAAAAAAAAABgAAAACAAgAAAACA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAgAgAAAAAAAIAAIABEAAAAAAAAAAgAAAAAAAAAAAAAAAAAA",
    "AAAAAgAAAQAAAAAAoAAAAAAAAAEAAAAAACAQAAAgCAAACAAAAAAACAAAAgAAAAAAAAAAAAAAAAAAAAAAAABAAAAgAAAAAAAA",
    "AAEAAgEAAAAAAAAAAAAIAAAgAAAAAABAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAQBgAAAIAAAAAAACAAAgAAAAAAAAAAgAgAB",
    "AAAAAAAAACAAAAAAAAAAAQAAAQACCgAAgAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgBAAAAAAAAAAAAIAAAAAAAAAAAC",
    "AAAAEAAAAAAAAAAAAAAAAAQAAAAAAAABAAAAAAEAAAEAAAAEAAAACAAAAAAAAAAAAAAAAAAACAAAAAAAAQAAAACAAAAAAAAA",
    "AAIAAAAAAgAAAAAEAAAAAAAAIAAAAAAAQAAAIIAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAIAAAAAAAACAAQ",
    "AAAAAAAAAAAIAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAE",
    "EAAAAIAAAAQBAAAAgAAAAAAAAAgIAAAAAAAACACIAAAAAAAAAAAAAAEAAAAgBAAAAAAAAAAAAQCAAAAAAAAAAABAAAAQAAAA",
    "ACAAAAAAAAAAABAAAAgACCAAAQAAAAAAAIAAQAAAAAAAAgAAAAAAEAAAACAAAIIIgAAgAAAAAAAAAAAAAAAAAAAAAgAAAAEI",
    "AAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAQAAAAAMAAAAAAAAAgAAAAAEAACAAAEAAAAAAAAACAAAgQAAIAAAAAAAAAgAAAAAA",
    "QAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAABAAAAAAAAAAAAAgAAAAAAAgAAAAAAAAAAAAAAAAIAAABAAA",
    "AAAAAAAAAAAAAAQAAAAAAAAAAAAAAAACAAAAAgAAAAABAAAAQAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAQRAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAgAAAAAAAAAAAAAAAIAAAIAAAAAAAAAAAABCAACAAAAAAAAAAEAAAAAAAAAAAAAAAAAAMAAAAAAAAAAwAAYA",
    "AAAAQAAAAAAAAAAAAAAAACCAAAAAAAAAAAAgAAAAAAAAAEAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAEAAABAAAAAA",
    "AAAAAAAAAAAAYBAAAAAAACAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAgIAAAAACAEAAAAAAgAgACAAAI",
    "AAAEAAAAAACAAAAAAAAAQAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAC",
    "AAAAAAAAAAAAAAAAAACAAQAAAAAAAAAAAAEAAAAAAAEAAAAAAAAQAgAAAAAAAAQEBIAgAAAAAAAAQAAAAAAAAgAAAAAAAAAA",
    "AAAAAQAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAEAAAAAAAAAAAAAIAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAEAAAAA",
    "QAAAAAAAAAAAEIAAAAAAAIACQAAAAAAAEAAAAAAQAAAAQAAAAAAAAAABAAAAAAEAAAAAAAAAAAAAAAAABAAAAAAAIAAAAAAA",
    "AAAgAAAAAEAAAABAgAAAAgAAAABAAAAAAAAQABAAAgDAAAAEAQAACBEAAAAAAAAAAAAAAAAAAAAAAAQABAQBAAAAAAAAAAAA",
    "AAAAAAAAAAAAAgAAAQAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAEAEAAAAEAAAAAAAAAABAAABAAAAAEAAAAAACAAAA",
    "AgAAAAAAABAAAQAAAAAAAAAAAAAAgAAIACAAAAAAAAAAAAAQAABAAABAAAAAAAEAAAAAAAEAAAAIAAEAACAAAAAAAAAAAAAA",
    "AAAAAAAAIAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAQABA",
    "AAAAAgAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAIAAAAIAAAIAAAAAAAA",
    "AAAAAAAAAAAgAAAAQAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAACAAAAAAAEAAAAAAAAAAAAEACAAAAAAAAAAAAg",
    "AAAAAAABAAAAAAIAAAAABAAAAABAAABAAQAAAAAAAAAAAAAAAAAAIAAABIAAAAAAAAAKAAQAAAAAACQAAAAIAAAAgAAAAAAA",
    "AAAAAAQAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAACAAAAAAABAAAEAAgAAAAAAAAAAAACAAAAAAAAAAAABAAAAAAAAAAC",
    "AAABAEAAAAAAAAAAEAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAQIAAAAAAAAAAAAAAAAAAAAAAAAIACAAAAAAAAAQA",
    "AAAIAAAgAAAAAQBAAAgAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABA",
    "AAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAGAAAAAAAAAACAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAA",
    "wAAAAAAAAAAAAAAQBAAAAAAAAAQAAAAAAAAAAIAAAAAAAAAAAgAAAAAAAAAAAAAAAAACAAAAAIAAAIAAAAAAAAAAAAAAAAAA",
    "AABAAAAAAAAAAAAAAAABAAAAAAAAAAAgAAABAAAAAAAAAAAAAAAAAAAAAAA0AAAAAAAAAAAAAAQAAEAAAAAAAAEAAAAAAAAA",
    "AAAAIAAAAAAlAAAAAAEAAAARAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAABCAAAAAAAAAAAAAAAAAAAAAAAgAAAAIAAAA",
    "AAQAAAIAAAACAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAIIAAAAAAAAABAAAAAAAAACAAAAA",
    "ACAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAICAAAAAIAgAAAAAAAAAIAAAQAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAgAAAAAAAAAAAAAAIAAAAAAAAEIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAgAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAgAAAAAAAIAAAAAAAAAAAAAAAAEAAABAAAAQAAAAAAAAgAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAIAAAQAAAAACIAAAAAAAAAAgAEAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAIAAAAAAACAAAAAAIB",
    "AAAAIAAAAAAAAQIAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAEAgAAAAAAAAAAAAAAAAAgAAAAAAAAAA",
    "AQAAAAAAAAAAAAACBAAAAAAAAAAAAAABAAAAAQAAAAAAAAAAAAAQAACAAAAAAAAAAAAAAAAAAAAAAQAAAAAgAAAAAAAAAAAA",
    "AAAwAAAAAAAAIAAAAACAAAAAgAAAAAAAEAAAAAAAAAAAAAACQIgAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAI",
    "AACAAAAAACAAAAAAACgAAAAAAAAAAAAACBAAACAAAIAAAAAAAAAAAAAAAgAAAAAAAAAEAAAAAAAAAAAEAIAAMQAAAEYAAAAA",
    "AAAAAAQAAAAAAIAAAAAgAAAAAACAAAAAAAAAggAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAABAAAAAAAAAAAAIAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAICAAAAIAAAAMAAAAAAwAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAABAAAAAAAAA",
    "AAAAAEAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEABAAAAwAAQAAAAAAQAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAgAAAAAAAAAAAAAAACRIAAAAAAQAAAAAAAAAAAAAQAAAAgAAAAAAAAAAAAAAAAAAEAAAAAgACAAAAAAAAAA",
    "AAAAAABAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAChAIAAAEAAAAABAAAAAAAAAAAAAAAAQAA",
    "AAAAAAAAAAAAAAAAAAACACAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAEAAAAAAAAAAAAAEAABAAAAAAAAAAAAAAAAAAAA",
    "AAAAAUAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAgAQAQAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAEAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAEAAAAAAAAAAAAAAAAAEAAAAAAAAEAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAIAAAAIAAAAAEAAAAAAAAAAIAAAAAAAAAAAAAAAAAAgAAAAAA",
    "CgAAAAAAAAAAAAAAAAAAAgAgIAAAgAAAAAQEAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAEAAAAAAAAAAAAAgAAACAIAAAAAAAAAAICAAAAAAAAAAAAABIAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAA",
    "AAAAAAkAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAQAAAAAACAEAAAAABAAAAAAAABAAAAAAAAAAAAAAAAAAIABgAAAAAAAAAAAA",
    "AAAAAAAAAECAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAEAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAgAIAAAAAAAAAAgAAAAAEA",
    "IAAAAAIAAAAAAAAAAAAABAAAAAMAIAAAAAAAAEAAAAAAAAAEAAAAAAAAAAABQAAQAAACAAAAAAABAABgAAAAEAAAAAAAIAAA",
    "AAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEEABABAAAAAAAAAAEAAAAAAAAA",
    "AEAAAAAAAAAIAAAAAAAAAAAAAACAAAAAAAAAAAEAAAAAAAAAAAAAAAAAgAAAAAAACgQAAAAAgAAAAAAAAAAAQAAAAAAAAAAA",
    "AAAAAAAAAAAIAAAAAAAAQAAAAAAAAAAAIAAAAAAAAAAAAAAIAEAACAAACAAAAgAAAACAgAAACACABAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAACABgAAAAAAAAgAAAAAAAAAACBAAAAAAAAYSAAAAAAAAAAgAAAAAAAAAAAAAAAAAQAAAAAAQAAAAACAAA",
    "AAAAAAQAAAAAQAAAAAIAAAgAAQAAAAAAAAAAAAAgAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAIAAAAAAAAAAA",
    "AgAAAAAAAAAAAAAAAAAAGAAAAAAAAAAACAAAAAEAAAAAhAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAIAAAAAAE",
    "AAAAAAAAAAAAAAAAEAQAAAAAgAAAAAAAAAAAAAAARAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAACAAAAAAAAAAEAQAAAAAAAAA",
    "AAAAAAAAAAAAAAAQAAAAAAAMCAAAAAAAAAAAAAgAgAAAgAAAAAAAAAAAAAZAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAYAAAAACAAAAAAAAABAAAAEAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAA",
    "AAAAAAAgQAAAAAAAAAAAAQEACAAAABAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAA",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAEAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAEAAAAABAAAAJAEAAAAQAAEAAAAAAIAAAAAAAAAAAAAAAAAAAAAAE",
    "AAAAAAIAAAAAAAAAAAAAAAAAAAAAAQAAAAAABAAAAEAAAAAAACSIAAgAAAIIMQAAAAAwAAAAAAAAAAAAAAAAAgACAAAAAgAA",
    "AAAAAAAAAAAAAAAARAQQBgCECAAFADAgEBIgAAAgAABAAQQAAAAACQBCAAiAgAABAAAAAAAAAAAAEAACAABAACACAQAAAAAQ",
    "AAAAAAAAAAAAAAAAgAQAAAAAAAAAAAAAAIAAEAAAAAAAAAAAAAAAAP//////////////////////////////////////////",
    "//////////8=",
);

const KERNEL_FRSPEC_LM_HEAD_Q8: &str = "k_frspec_lm_head_argmax_q8";
const KERNEL_FRSPEC_ARGMAX_FINAL: &str = "k_frspec_argmax_final";

/// Zero-copy FRSpec draft LM-head argmax kernels.
///
/// Reads directly from the existing page-aligned Q8 `lm_head` weight buffer at
/// the sorted row indices in `row_ids[0..short_vocab]` (zero weight copy, zero
/// extra RAM) and emits the full-vocabulary winning token ID in `out_token[0]`.
/// Target verification always runs over the full 248,320 vocabulary.
const FRSPEC_KERNEL_SOURCE: &str = r#"
inline float frspec_round_bf16(float v) {
    return float(bfloat(v));
}

inline float frspec_round_bf16_barrier(float v) {
    const uint bits = as_type<uint>(v);
    const uint lsb = (bits >> 16) & 1u;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

inline float frspec_bf16_at(device const uint32_t* packed, size_t index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16u);
}

kernel void k_frspec_lm_head_argmax_q8(
    device const float*    x         [[buffer(0)]],
    device const uint32_t* w         [[buffer(1)]],
    device const uint32_t* scales    [[buffer(2)]],
    device const uint32_t* biases    [[buffer(3)]],
    device const uint32_t* row_ids   [[buffer(4)]],
    device float*          cand_vals   [[buffer(5)]],
    device uint32_t*       cand_ids    [[buffer(6)]],
    device float*          row_logits  [[buffer(7)]],
    constant uint32_t&     in_vec_size [[buffer(8)]],
    constant uint32_t&     short_vocab [[buffer(9)]],
    constant uint32_t&     group_size  [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sl   [[thread_index_in_simdgroup]]) {
    constexpr uint VPT = 8u;
    constexpr uint BLOCK = VPT * 32u;       // 256
    constexpr uint ROWS_PER_SG = 4u;
    constexpr uint ROWS_PER_TG = 8u;

    const uint short_base = tid.x * ROWS_PER_TG + sg * ROWS_PER_SG;
    const uint words_per_row = in_vec_size / 4u;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VPT;
    const uint lane_group = sl / scale_step;

    uint rids[ROWS_PER_SG];
    bool valid[ROWS_PER_SG];
    float acc[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const uint si = short_base + r;
        valid[r] = (si < short_vocab);
        rids[r] = valid[r] ? row_ids[si] : 0u;
        acc[r] = 0.0f;
    }

    const size_t w_lane = size_t(sl) * 2u;
    for (uint k = 0u; k < in_vec_size; k += BLOCK) {
        device const float4* xv4 = reinterpret_cast<device const float4*>(x + k + sl * VPT);
        const float4 f0 = xv4[0];
        const float4 f1 = xv4[1];
        const float x0 = frspec_round_bf16(f0.x);
        const float x1 = frspec_round_bf16(f0.y);
        const float x2 = frspec_round_bf16(f0.z);
        const float x3 = frspec_round_bf16(f0.w);
        const float x4 = frspec_round_bf16(f1.x);
        const float x5 = frspec_round_bf16(f1.y);
        const float x6 = frspec_round_bf16(f1.z);
        const float x7 = frspec_round_bf16(f1.w);
        const float x_sum = (((x0 + x1) + x2) + x3) + (((x4 + x5) + x6) + x7);
        const size_t k_words = size_t(k / 4u) + w_lane;
        const size_t k_groups = size_t(k / group_size) + lane_group;

        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            if (valid[r]) {
                const size_t row = size_t(rids[r]);
                const uint2 wp = *reinterpret_cast<const device uint2*>(
                    w + row * words_per_row + k_words);
                const size_t sb_idx = row * groups_per_row + k_groups;
                const float sc = frspec_bf16_at(scales, sb_idx);
                const float bi = frspec_bf16_at(biases, sb_idx);
                const uchar4 c0 = as_type<uchar4>(wp.x);
                const uchar4 c1 = as_type<uchar4>(wp.y);
                float dot = x0 * float(c0.x);
                dot = fma(x1, float(c0.y), dot);
                dot = fma(x2, float(c0.z), dot);
                dot = fma(x3, float(c0.w), dot);
                dot = fma(x4, float(c1.x), dot);
                dot = fma(x5, float(c1.y), dot);
                dot = fma(x6, float(c1.z), dot);
                dot = fma(x7, float(c1.w), dot);
                acc[r] += fma(sc, dot, x_sum * bi);
            }
        }
    }

    threadgroup float sg_best_val[2];
    threadgroup uint  sg_best_id[2];

    float my_best_v = -INFINITY;
    uint  my_best_id = 0xFFFFFFFFu;
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        const float total = simd_sum(acc[r]);
        if (sl == 0u && valid[r]) {
            const float val = frspec_round_bf16_barrier(total);
            const uint id = rids[r];
            row_logits[short_base + r] = val;
            if (val > my_best_v || (val == my_best_v && id < my_best_id)) {
                my_best_v = val;
                my_best_id = id;
            }
        }
    }
    if (sl == 0u) {
        sg_best_val[sg] = my_best_v;
        sg_best_id[sg] = my_best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && sl == 0u) {
        float bv = sg_best_val[0];
        uint  bi_id = sg_best_id[0];
        if (sg_best_val[1] > bv || (sg_best_val[1] == bv && sg_best_id[1] < bi_id)) {
            bv = sg_best_val[1];
            bi_id = sg_best_id[1];
        }
        cand_vals[tid.x] = bv;
        cand_ids[tid.x] = bi_id;
    }
}

kernel void k_frspec_argmax_final(
    device const float*    cand_vals [[buffer(0)]],
    device const uint32_t* cand_ids  [[buffer(1)]],
    device uint32_t*       out_token  [[buffer(2)]],
    device float*          out_max    [[buffer(3)]],
    constant uint32_t&     num_blocks [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint sl  [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    uint  bid = 0xFFFFFFFFu;
    for (uint i = lid; i < num_blocks; i += 256u) {
        const float v = cand_vals[i];
        const uint  id = cand_ids[i];
        if (v > bv || (v == bv && id < bid)) {
            bv = v;
            bid = id;
        }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint  oid = simd_shuffle_down(bid, off);
        if (ov > bv || (ov == bv && oid < bid)) {
            bv = ov;
            bid = oid;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_id[8];
    if (sl == 0u) {
        sg_v[sg] = bv;
        sg_id[sg] = bid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float fv = sg_v[0];
        uint  fid = sg_id[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (sg_v[i] > fv || (sg_v[i] == fv && sg_id[i] < fid)) {
                fv = sg_v[i];
                fid = sg_id[i];
            }
        }
        out_token[0] = fid;
        out_max[0] = fv;
    }
}
"#;

/// Resolve the sorted FRSpec draft-vocabulary row indices (`None` = full vocab).
///
/// The default is byte-for-byte the MTPLX built-in
/// `qwen38_code_ranked_64k.npy` vocabulary (65,536 sorted IDs). The canonical
/// set is embedded as a bitset so the server does not depend on the read-only
/// MTPLX checkout. `LLMH_FRSPEC_VOCAB=builtin:qwen38-code-64k` selects the
/// same set explicitly; an external ranked file may also be supplied. Set
/// `LLMH_FRSPEC_N=0` to disable FRSpec and use the full `lm_head`.
fn resolve_frspec_ids(vocab: usize) -> Result<Option<Vec<u32>>> {
    let requested_n = match std::env::var(FRSPEC_N_ENV) {
        Ok(raw) if !raw.trim().is_empty() => Some(
            raw.trim()
                .parse::<usize>()
                .with_context(|| format!("invalid {FRSPEC_N_ENV}={raw:?}"))?,
        ),
        Ok(_) => None,
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!("{FRSPEC_N_ENV} must be valid UTF-8 (integer)")
        }
    };
    let raw_vocab = std::env::var(FRSPEC_VOCAB_ENV).unwrap_or_default();
    resolve_frspec_ids_from(vocab, raw_vocab.trim(), requested_n)
}

fn resolve_frspec_ids_from(
    vocab: usize,
    raw_vocab: &str,
    requested_n: Option<usize>,
) -> Result<Option<Vec<u32>>> {
    if requested_n == Some(0) {
        return Ok(None);
    }

    let ids = if raw_vocab.starts_with("builtin:") {
        ensure!(
            raw_vocab == FRSPEC_BUILTIN_VOCAB,
            "unknown built-in FRSpec vocabulary {raw_vocab:?}; expected {FRSPEC_BUILTIN_VOCAB:?}"
        );
        let ids = canonical_frspec_ids()?;
        if let Some(n) = requested_n {
            ensure!(
                n == ids.len(),
                "built-in FRSpec vocabulary does not support truncation: requested {n}, built-in has {}",
                ids.len()
            );
        }
        ids
    } else if !raw_vocab.is_empty() {
        let path = Path::new(raw_vocab);
        let ranked = read_frspec_ids(path)?;
        ensure!(
            !ranked.is_empty(),
            "FRSpec vocabulary {raw_vocab:?} is empty"
        );
        ensure!(
            ranked.len() < vocab,
            "FRSpec vocabulary {raw_vocab:?} has {} rows, not smaller than the {vocab}-row lm_head",
            ranked.len()
        );
        ensure!(
            ranked.iter().all(|&id| (id as usize) < vocab),
            "FRSpec vocabulary {raw_vocab:?} contains an id outside the {vocab}-row lm_head"
        );
        let mut unique = ranked.clone();
        unique.sort_unstable();
        unique.dedup();
        ensure!(
            unique.len() == ranked.len(),
            "FRSpec vocabulary {raw_vocab:?} contains duplicate token ids"
        );
        let mut ids = ranked;
        if let Some(n) = requested_n {
            ensure!(
                n > 0 && n <= ids.len(),
                "invalid {FRSPEC_N_ENV}={n}; expected 1..={} for {raw_vocab:?}",
                ids.len()
            );
            ids.truncate(n);
        }
        ids.sort_unstable();
        ids
    } else {
        let ids = canonical_frspec_ids()?;
        if let Some(n) = requested_n {
            ensure!(
                n == ids.len(),
                "the built-in FRSpec vocabulary does not support truncation: requested {n}, built-in has {}",
                ids.len()
            );
        }
        ids
    };

    ensure!(
        !ids.is_empty(),
        "FRSpec vocabulary resolved to an empty set"
    );
    ensure!(
        ids.len() < vocab,
        "FRSpec vocabulary has {} rows, not smaller than the {vocab}-row lm_head",
        ids.len()
    );
    ensure!(
        ids.windows(2).all(|pair| pair[0] < pair[1]),
        "FRSpec vocabulary must be strictly sorted and unique"
    );
    Ok(Some(ids))
}

/// Decode the embedded canonical FRSpec membership bitset.
fn decode_frspec_bitmap_b64(encoded: &str) -> Result<Vec<u8>> {
    fn value(byte: u8) -> Result<u8> {
        match byte {
            b'A'..=b'Z' => Ok(byte - b'A'),
            b'a'..=b'z' => Ok(byte - b'a' + 26),
            b'0'..=b'9' => Ok(byte - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => bail!("invalid base64 byte {byte}"),
        }
    }

    let bytes = encoded.as_bytes();
    ensure!(
        bytes.len() % 4 == 0,
        "embedded FRSpec bitmap has invalid base64 length"
    );
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = value(chunk[0])?;
        let b = value(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = value(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = value(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    ensure!(
        out.len() == FRSPEC_CANONICAL_BITMAP_BYTES,
        "embedded FRSpec bitmap decoded to {} bytes, expected {FRSPEC_CANONICAL_BITMAP_BYTES}",
        out.len()
    );
    Ok(out)
}

/// Return the canonical MTPLX FRSpec row IDs in ascending order.
///
/// This is the exact membership of
/// `/tmp/mtplx-clean-v2/mtplx/data/qwen38_code_ranked_64k.npy`, embedded as a
/// compact bitset and guarded by an FNV-1a checksum.
pub fn canonical_frspec_ids() -> Result<Vec<u32>> {
    let bitmap = decode_frspec_bitmap_b64(FRSPEC_CANONICAL_BITMAP_B64)?;
    let mut ids = Vec::with_capacity(FRSPEC_CANONICAL_COUNT);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for id in 0..FRSPEC_CANONICAL_VOCAB_ROWS {
        if bitmap[id >> 3] & (1u8 << (id & 7)) == 0 {
            continue;
        }
        let id = id as u32;
        ids.push(id);
        for byte in id.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    ensure!(
        ids.len() == FRSPEC_CANONICAL_COUNT,
        "embedded canonical FRSpec vocabulary has {} ids, expected {FRSPEC_CANONICAL_COUNT}",
        ids.len()
    );
    ensure!(
        hash == FRSPEC_CANONICAL_IDS_FNV1A64,
        "embedded canonical FRSpec vocabulary checksum mismatch: {hash:#018x}"
    );
    Ok(ids)
}

/// Read an external FRSpec ranked list (`.npy` int32/uint32 or a JSON/text
/// list of integer token IDs).
fn read_frspec_ids(path: &Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("read FRSpec vocabulary {}", path.display()))?;
    if path.extension().and_then(|ext| ext.to_str()) == Some("npy") {
        ensure!(
            bytes.len() >= 12 && &bytes[..6] == b"\x93NUMPY",
            "invalid .npy magic in {}",
            path.display()
        );
        let major = bytes[6];
        let (header_len, data_offset) = if major == 1 {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10 + len)
        } else {
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12 + len)
        };
        ensure!(
            data_offset <= bytes.len(),
            "truncated .npy header in {}",
            path.display()
        );
        let header = std::str::from_utf8(&bytes[data_offset - header_len..data_offset])?;
        ensure!(
            header.contains("'<i4'") || header.contains("'<u4'"),
            "unsupported FRSpec .npy dtype in {}: {header}",
            path.display()
        );
        let payload = &bytes[data_offset..];
        ensure!(
            payload.len() % 4 == 0,
            "invalid int32 payload length in {}",
            path.display()
        );
        return Ok(payload
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect());
    }

    let text = std::str::from_utf8(&bytes)?;
    let mut ids = Vec::new();
    for token in text.split(|ch: char| !ch.is_ascii_digit()) {
        if !token.is_empty() {
            ids.push(token.parse::<u32>()?);
        }
    }
    Ok(ids)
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
struct FastMtp {
    pipelines: PipelineCache,
    #[allow(dead_code)]
    arena: Arena,
    cache: KvCacheGpu,
    rope_cache: Vec<[f32; QSA_ROTARY_DIM]>,
    /// IDXg: posição absoluta do índice 0 do cache (janela deslizante).
    pos_offset: usize,

    // Staging inputs: up to MAX_MTP_DEPTH pending history rows + draft0 + k drafts.
    hist_widened: Vec<BufView>,
    hist_token: Vec<BufView>,
    draft0_widened: BufView,
    /// `[0]` = `last` token, `[1..=MAX_MTP_DEPTH]` = GPU argmax outputs `d_0..d_{k-1}`.
    draft_tokens: Vec<BufView>,
    /// Pre-allocated RoPE slots for up to `2 * MAX_MTP_DEPTH` rows in a single CB.
    rope_slots: Vec<BufView>,

    /// Ping-pong pre-mixer hidden buffers (draft 0 -> hyper_a, draft 1 -> hyper_b, draft 2 -> hyper_a).
    hyper_a: BufView,
    logits: BufView,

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
    fn build(ctx: &MetalContext, pack: &GpuPack) -> Result<Self> {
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
        let rope_cache =
            precompute_rope_tables(crate::metal_engine::qsa_context_cap().max(MAX_CONTEXT));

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
                hc_ws.push(HcWorkspace::new(&mut arena, 1, MTP_HIDDEN, MTP_STREAMS, 256)?);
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

    fn frspec_vocab(&self) -> usize {
        self.frspec_vocab
    }

    fn cache_len(&self) -> usize {
        self.cache.len()
    }

    #[allow(dead_code)]
    fn cache_cap(&self) -> usize {
        self.cache.cap()
    }

    fn reset(&mut self) {
        self.cache.clear();
        self.pos_offset = 0;
    }

    /// Fixa a posição absoluta do índice 0 com o cache vazio (semeadura de
    /// uma janela que não começa no token 0).
    fn set_pos_offset(&mut self, offset: usize) -> Result<()> {
        ensure!(self.cache.is_empty(), "FastMtp: pos_offset com cache não vazio");
        self.pos_offset = offset;
        Ok(())
    }

    /// Maior janela que a semeadura do prefill mantém.
    fn window_rows(&self) -> usize {
        self.cache.cap() - MTP_WINDOW_SLACK
    }

    /// Garante espaço para `needed` linhas novas descartando os tokens mais
    /// antigos (janela deslizante). Retorna quantos tokens foram descartados.
    fn make_room(&mut self, needed: usize) -> Result<usize> {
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

    fn truncate_history(&mut self, len: usize) -> Result<()> {
        self.cache.truncate(len)
    }

    /// Append a batch of committed `(widened, token)` rows to MTP KV cache
    /// (batched up to `MAX_MTP_DEPTH` rows per concurrent command buffer).
    fn update_history_batch(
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

    /// IDXm: [`Self::update_history_batch`] em grupos de `MTP_SEED_SLOTS`
    /// linhas por command buffer, com o mesmo plano por linha. Exige que o
    /// lote caiba no cache sem descarte.
    fn seed_history_rows(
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
    fn seed_history_batched(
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

    /// Execute `pending_hist` (`0..=MAX_MTP_DEPTH` rows) + `k` chained greedy
    /// drafts in ONE single concurrent `MTLCommandBuffer`, returning the `k`
    /// GPU-argmax draft tokens and the GPU duration.
    fn history_and_draft_greedy_chained(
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
    fn history_and_draft_greedy_commit(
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
    fn finish_draft_greedy(&mut self, in_flight: InFlightDraft) -> Result<(Vec<u32>, Option<f64>)> {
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
    fn precommit_chained_draft(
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
                && verify_tokens.elements() >= k_prev + 1,
            "IDXp: verify outputs too small"
        );
        let np = self.idxp.patches_per_draft;
        let p = self.idxp.parity ^ 1;
        self.idxp.parity = p;

        // Host tables (RoPE and position params for every candidate `h`).
        {
            let Self { rope_cache, pos_offset, idxp, draft_plans, .. } = self;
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
                            matches!(patch.kind, PosPatchKind::Pos0 | PosPatchKind::Pos0Plus1),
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
                            dst: (&objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>, usize),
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
                    &[n_words as u32, sel_mul as u32, add as u32, dst_stride as u32],
                    3,
                    DispatchShape::linear(n_words.div_ceil(256), 256),
                )
            };
            for (i, dst) in hist_widened.iter().enumerate().take(k_prev) {
                copy(&mut rec, verify_hyper, (dst.buffer(), dst.offset()), MTP_WIDENED, 0, i, 1)?;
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
                copy(&mut rec, &idxp.rope_tab[p], (dst.buffer(), dst.offset()), QSA_ROTARY_DIM, 0, i, 1)?;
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
    fn finish_chained_draft(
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
    fn draft_one_logits(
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

// ---------------------------------------------------------------------------
// Speculative MTP engine statistics & history policy
// ---------------------------------------------------------------------------

/// How the MTP head's persistent KV cache is maintained across cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpHistoryPolicy {
    /// Product default (MTPLX `committed`): seed the MTP KV cache during
    /// `prefill` with `(h[0..P-1], ids[1..P])` and keep every committed decode
    /// row via `truncate(c0 + 1)` + `update_history`.
    Committed,
    /// Start MTP KV cache empty at decode; keep committed decode rows across
    /// cycles via `truncate(c0 + 1)` + `update_history`.
    DecodeOnly,
    /// Reset MTP KV cache at the start of every speculative cycle (no
    /// `update_history` cost per step).
    Cycle,
}

/// Cumulative counters and per-stage wall/GPU timings for [`SpecMetalEngine`].
#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub steps: usize,
    pub fallback_ar_steps: usize,
    pub drafted: usize,
    pub accepted_drafts: usize,
    pub emitted_tokens: usize,
    pub drafted_by_depth: [usize; MAX_MTP_DEPTH],
    pub accepted_by_depth: [usize; MAX_MTP_DEPTH],
    pub rollbacks: usize,
    /// IDXg: quantas vezes a janela deslizante da cabeça MTP descartou tokens.
    pub mtp_window_shifts: usize,
    pub draft_s: f64,
    pub draft_gpu_s: f64,
    pub verify_s: f64,
    pub verify_gpu_s: f64,
    pub accept_host_s: f64,
    pub commit_rollback_s: f64,
    pub mtp_update_history_s: f64,
    pub total_step_s: f64,
    /// IDXp: steps whose draft was committed before the previous verify's
    /// acceptance was known (chained draft used).
    pub idxp_chained_steps: usize,
    /// IDXp: chained drafts committed but discarded (acceptance cut by a
    /// stop token/budget, policy or depth change).
    pub idxp_discards: usize,
}

impl SpecStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted_drafts as f64 / self.drafted as f64
        }
    }

    pub fn tokens_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.emitted_tokens as f64 / self.steps as f64
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.total_step_s <= 0.0 {
            0.0
        } else {
            self.emitted_tokens as f64 / self.total_step_s
        }
    }
}

// ---------------------------------------------------------------------------
// SpecMetalEngine: MetalEngine + FastMtp speculative loop
// ---------------------------------------------------------------------------

/// Metal Qwen4 engine with integrated MTP speculative decoding (V15).
pub struct SpecMetalEngine {
    trunk: MetalEngine,
    mtp: FastMtp,
    depth: usize,
    history_policy: MtpHistoryPolicy,
    use_batched_prefill: bool,
    last_trunk_hidden: Vec<f32>,
    pending_mtp_hiddens: Vec<f32>,
    pending_mtp_tokens: Vec<u32>,
    stats: SpecStats,
    depth_ctl: DepthController,
    /// IDXj: adaptive depth on/off (initialized from `LLMH_MTP_ADAPTIVE`).
    adaptive_depth: bool,
    /// IDXp: handle to the trunk's device/queue, borrowable while the trunk
    /// runs the verify (the next draft is committed from its token source).
    idxp_ctx: MetalContext,
    /// IDXp: chained next draft on/off (`LLMH_IDXP_DRAFT_CHAIN`, runtime switch).
    idxp_on: bool,
    /// IDXp: next step's draft, already committed.
    next_draft: Option<NextDraft>,
    /// IDXp: adaptive depth chosen for the next step when its draft was committed.
    idxp_k_choice: Option<usize>,
    /// IDXp (tests): deterministic stand-in for the adaptive controller's
    /// choice, cycled per choice.
    depth_script: Option<(Vec<usize>, usize)>,
}

/// IDXp: a draft committed for the next step before the acceptance of the
/// current verify was known.
struct NextDraft {
    buffer: InFlightCommandBuffer,
    k: usize,
    /// MTP cache length the draft assumes (`cycle_mtp_offset + 1`).
    base_pos: usize,
    /// Host acceptance equals the GPU's rule (prefix of argmax matches).
    valid: bool,
    h: usize,
    last: u32,
}

impl Drop for SpecMetalEngine {
    fn drop(&mut self) {
        // Unretained command buffer: its buffers must outlive it.
        if let Some(nd) = self.next_draft.take() {
            let _ = nd.buffer.wait();
        }
    }
}

// All Metal resources are owned exclusively and require `&mut self`.
unsafe impl Send for SpecMetalEngine {}

impl SpecMetalEngine {
    /// Open the aligned pack once (single `MetalContext` and `GpuPack`),
    /// pre-compiling V14 verify plans and fused concurrent `FastMtp` plans.
    pub fn open(pack: impl AsRef<Path>, depth: usize) -> Result<Self> {
        ensure!(
            depth <= MAX_MTP_DEPTH,
            "MTP depth {depth} exceeds maximum {MAX_MTP_DEPTH}"
        );
        let pack_ref = pack.as_ref();
        let mut trunk = MetalEngine::open(pack_ref)
            .with_context(|| format!("open MetalEngine from {}", pack_ref.display()))?;
        if depth > 0 {
            trunk
                .prepare_verify()
                .context("prepare V14 verify plans for SpecMetalEngine")?;
        }
        let mtp = FastMtp::build(trunk.metal_context(), trunk.gpu_pack())
            .context("build shared-context FastMtp")?;
        let idxp_ctx = MetalContext {
            device: trunk.metal_context().device.clone(),
            queue: trunk.metal_context().queue.clone(),
        };
        Ok(Self {
            trunk,
            mtp,
            depth,
            history_policy: MtpHistoryPolicy::Committed,
            // IDXm: `LLMH_PREFILL_M1=1` força o prefill M=1 (A/B e oráculo
            // do E1(b) pós-prefill); o padrão é o lote.
            use_batched_prefill: !matches!(std::env::var("LLMH_PREFILL_M1").as_deref(), Ok("1")),
            last_trunk_hidden: Vec::new(),
            pending_mtp_hiddens: Vec::new(),
            pending_mtp_tokens: Vec::new(),
            stats: SpecStats::default(),
            depth_ctl: DepthController::default(),
            adaptive_depth: adaptive_depth_enabled(),
            idxp_ctx,
            idxp_on: idxp_draft_chain_enabled(),
            next_draft: None,
            idxp_k_choice: None,
            depth_script: None,
        })
    }

    /// IDXp (tests): replace the adaptive controller's choices by `script`
    /// (cycled; each value clamped to the step's maximum depth). Only acts
    /// when the adaptive depth is on. `None` restores the controller.
    pub fn set_depth_script(&mut self, script: Option<Vec<usize>>) {
        self.idxp_k_choice = None;
        self.depth_script = script.filter(|v| !v.is_empty()).map(|v| (v, 0));
    }

    fn choose_depth(&mut self, k_max: usize) -> usize {
        if let Some((script, i)) = self.depth_script.as_mut() {
            let k = script[*i % script.len()].clamp(1, k_max.max(1));
            *i += 1;
            return k;
        }
        self.depth_ctl.choose(k_max)
    }

    /// IDXp (tests): FNV-1a of the MTP KV cache's valid rows (keys, values).
    pub fn mtp_cache_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let len = self.mtp.cache.len() as u64;
        for b in len.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for x in self.mtp.cache.keys_f32().iter().chain(&self.mtp.cache.values_f32()) {
            for b in x.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    /// IDXp: wait for and drop a chained draft committed for a step that
    /// will not use it (any path other than the next greedy `spec_step`).
    fn drain_next_draft(&mut self) -> Result<()> {
        self.idxp_k_choice = None;
        if let Some(nd) = self.next_draft.take() {
            self.stats.idxp_discards += 1;
            nd.buffer.wait()?;
        }
        Ok(())
    }

    /// IDXp (A/B in one process): chained next draft on/off. Takes effect
    /// for the draft committed during the next step.
    pub fn set_draft_chain(&mut self, on: bool) {
        self.idxp_on = on;
    }

    pub fn draft_chain(&self) -> bool {
        self.idxp_on
    }

    /// IDXp: whether a chained draft is committed and not yet consumed.
    pub fn draft_pending(&self) -> bool {
        self.next_draft.is_some()
    }

    /// IDXj: enable/disable the adaptive draft depth (default from
    /// `LLMH_MTP_ADAPTIVE`, on). Disabled, every step drafts `depth` tokens.
    pub fn set_adaptive_depth(&mut self, enabled: bool) {
        self.idxp_k_choice = None;
        if enabled != self.adaptive_depth {
            self.depth_ctl = DepthController::default();
        }
        self.adaptive_depth = enabled;
    }

    pub fn adaptive_depth(&self) -> bool {
        self.adaptive_depth
    }

    pub fn frspec_vocab_size(&self) -> usize {
        self.mtp.frspec_vocab()
    }

    pub fn set_use_batched_prefill(&mut self, enabled: bool) {
        self.use_batched_prefill = enabled;
    }

    pub fn use_batched_prefill(&self) -> bool {
        self.use_batched_prefill
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    /// IDXm: escolhe o prefill do tronco (`true` = em lote, o padrão).
    pub fn set_batched_prefill(&mut self, batched: bool) {
        self.use_batched_prefill = batched;
    }

    /// Prefill do tronco em lote?
    pub fn batched_prefill(&self) -> bool {
        self.use_batched_prefill
    }

    pub fn set_depth(&mut self, depth: usize) -> Result<()> {
        ensure!(
            depth <= MAX_MTP_DEPTH,
            "MTP depth {depth} exceeds maximum {MAX_MTP_DEPTH}"
        );
        self.drain_next_draft()?;
        if depth > 0 {
            self.trunk.prepare_verify()?;
        }
        if depth != self.depth {
            self.depth_ctl = DepthController::default();
        }
        self.depth = depth;
        Ok(())
    }

    pub fn history_policy(&self) -> MtpHistoryPolicy {
        self.history_policy
    }

    pub fn set_history_policy(&mut self, policy: MtpHistoryPolicy) {
        if let Some(nd) = self.next_draft.as_mut() {
            nd.valid = false;
        }
        self.history_policy = policy;
    }

    pub fn stats(&self) -> &SpecStats {
        &self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = SpecStats::default();
    }

    pub fn trunk(&self) -> &MetalEngine {
        &self.trunk
    }

    pub fn trunk_mut(&mut self) -> &mut MetalEngine {
        if let Some(nd) = self.next_draft.take() {
            self.stats.idxp_discards += 1;
            let _ = nd.buffer.wait();
        }
        &mut self.trunk
    }

    pub fn mtp_cache_len(&self) -> usize {
        self.mtp.cache_len() + self.pending_mtp_tokens.len()
    }

    fn flush_pending_mtp_history(&mut self) -> Result<()> {
        self.drain_next_draft()?;
        if self.pending_mtp_tokens.is_empty() {
            return Ok(());
        }
        let hist_started = Instant::now();
        let ctx = self.trunk.metal_context();
        self.mtp
            .update_history_batch(ctx, &self.pending_mtp_hiddens, &self.pending_mtp_tokens)?;
        self.pending_mtp_hiddens.clear();
        self.pending_mtp_tokens.clear();
        self.stats.mtp_update_history_s += hist_started.elapsed().as_secs_f64();
        Ok(())
    }

    fn effective_depth(&self, policy: &dyn TokenPolicy) -> usize {
        if self.depth == 0 {
            return 0;
        }
        // IDXg: a cabeça MTP usa janela deslizante (`FastMtp::make_room`), então
        // a especulação segue ativa acima do cap da cabeça; o verify (esparso
        // com o indexer) garante a exatidão da saída.
        let mut k = self.depth.min(MAX_MTP_DEPTH);
        if let Some(max_new) = policy.max_new_tokens() {
            if max_new <= 1 {
                return 0;
            }
            k = k.min(max_new - 1);
        }
        let trunk_rem = self
            .trunk
            .max_context()
            .saturating_sub(self.trunk.history().len());
        if trunk_rem < 2 {
            return 0;
        }
        k = k.min(trunk_rem - 1);
        k
    }

    /// IDXp: depth of the next step if it can be fixed now, before this
    /// step's acceptance: the request budget and the context leave room for
    /// the full depth whatever this step emits (`1..=k+1` tokens). With the
    /// adaptive depth, the controller chooses now and the next step uses it.
    fn idxp_next_depth(&mut self, policy: &dyn TokenPolicy, k: usize) -> Option<usize> {
        let k_max = self.depth.min(MAX_MTP_DEPTH);
        if k_max == 0 {
            return None;
        }
        let need = (k + 1) + 1 + k_max;
        if policy.max_new_tokens().is_some_and(|m| m < need) {
            return None;
        }
        let trunk_rem = self
            .trunk
            .max_context()
            .saturating_sub(self.trunk.history().len());
        if trunk_rem < need {
            return None;
        }
        if self.adaptive_depth {
            let c = self.choose_depth(k_max);
            self.idxp_k_choice = Some(c);
            Some(c)
        } else {
            Some(k_max)
        }
    }

    fn fallback_ar_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>> {
        let step_started = Instant::now();
        let mut logits = LmEngine::decode(self, last)?;
        let token = policy.sample_bonus(&mut logits, None)?;
        let elapsed = step_started.elapsed().as_secs_f64();
        self.stats.steps += 1;
        self.stats.fallback_ar_steps += 1;
        self.stats.emitted_tokens += 1;
        self.stats.total_step_s += elapsed;
        Ok(vec![token])
    }
}

impl SpecMetalEngine {
    /// IDXg: com `LLMH_SPEC_LOG=1`, imprime no stderr os contadores da
    /// geração que está terminando (o servidor chama `reset` a cada request),
    /// para confirmar a especulação ativa em contexto longo.
    fn log_stats_if_enabled(&self) {
        if self.stats.steps == 0
            || !matches!(std::env::var("LLMH_SPEC_LOG").as_deref(), Ok("1"))
        {
            return;
        }
        let s = &self.stats;
        eprintln!(
            "spec: ctx={} depth={} steps={} fallback_ar={} drafted={} accepted={} accept_rate={:.4} \
             tokens/step={:.3} window_shifts={} mtp_cache={} engine_tok_s={:.2} \
             ms/step: total={:.2} draft={:.2} verify={:.2} verify_gpu={:.2} accept={:.3} commit={:.3} hist={:.3} \
             idxp_chained={} idxp_discards={}",
            self.trunk.history().len(),
            self.depth,
            s.steps,
            s.fallback_ar_steps,
            s.drafted,
            s.accepted_drafts,
            s.acceptance_rate(),
            s.tokens_per_step(),
            s.mtp_window_shifts,
            self.mtp.cache_len(),
            s.decode_tok_s(),
            1e3 * s.total_step_s / s.steps as f64,
            1e3 * s.draft_s / s.steps as f64,
            1e3 * s.verify_s / s.steps as f64,
            1e3 * s.verify_gpu_s / s.steps as f64,
            1e3 * s.accept_host_s / s.steps as f64,
            1e3 * s.commit_rollback_s / s.steps as f64,
            1e3 * s.mtp_update_history_s / s.steps as f64,
            s.idxp_chained_steps,
            s.idxp_discards,
        );
    }
}

impl LmEngine for SpecMetalEngine {
    fn reset(&mut self) {
        self.log_stats_if_enabled();
        let _ = self.drain_next_draft();
        self.trunk.reset();
        self.mtp.reset();
        self.last_trunk_hidden.clear();
        self.pending_mtp_hiddens.clear();
        self.pending_mtp_tokens.clear();
        self.stats = SpecStats::default();
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.log_stats_if_enabled();
        self.drain_next_draft()?;
        self.mtp.reset();
        self.pending_mtp_hiddens.clear();
        self.pending_mtp_tokens.clear();
        self.stats = SpecStats::default();
        // IDXg: o cache KV da cabeça MTP é uma janela deslizante de até
        // `window_rows()` tokens. Prompts maiores semeiam só a cauda (linhas
        // `hidden_from..P-1`) com RoPE absoluto; o tronco retém só os
        // hiddens dessa cauda (sem `P * 32 KiB` no host).
        if self.history_policy == MtpHistoryPolicy::Committed && self.depth > 0 && ids.len() > 1 {
            let prompt_hist_rows = ids.len() - 1;
            let hidden_from = prompt_hist_rows.saturating_sub(self.mtp.window_rows());
            let trace_started = std::time::Instant::now();
            let (logits, hiddens) = if self.use_batched_prefill {
                self.trunk.prefill_batched_with_hidden_from(ids, hidden_from)?
            } else {
                self.trunk.prefill_with_hidden_from(ids, hidden_from)?
            };
            let trunk_s = trace_started.elapsed().as_secs_f64();
            let seeded = prompt_hist_rows - hidden_from;
            let last_start = seeded * DECODER_FLAT_HIDDEN;
            ensure!(
                hiddens.len() == (seeded + 1) * DECODER_FLAT_HIDDEN,
                "prefill retornou {} floats de hidden, esperado {}",
                hiddens.len(),
                (seeded + 1) * DECODER_FLAT_HIDDEN
            );
            self.last_trunk_hidden.clear();
            self.last_trunk_hidden
                .extend_from_slice(&hiddens[last_start..last_start + DECODER_FLAT_HIDDEN]);
            self.mtp.set_pos_offset(hidden_from)?;
            let ctx = self.trunk.metal_context();
            let seed_gpu = self.mtp.update_history_batch(
                ctx,
                &hiddens[..seeded * DECODER_FLAT_HIDDEN],
                &ids[1 + hidden_from..],
            )?;
            if std::env::var_os("LLMH_V17_TRACE").is_some() {
                eprintln!(
                    "IDXm spec prefill P={} trunk={:.1}ms mtp_seed={:.1}ms gpu={:.1}ms (rows {})",
                    ids.len(),
                    trunk_s * 1e3,
                    (trace_started.elapsed().as_secs_f64() - trunk_s) * 1e3,
                    seed_gpu.unwrap_or(0.0) * 1e3,
                    seeded
                );
                if std::env::var_os("LLMH_IDXM_SEED_FINGERPRINT").is_some() {
                    // FNV-1a over the valid MTP K/V bits (seed parity check).
                    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                    let keys = self.mtp.cache.keys_f32();
                    let values = self.mtp.cache.values_f32();
                    for x in keys.iter().chain(values.iter()) {
                        for b in x.to_bits().to_le_bytes() {
                            h ^= u64::from(b);
                            h = h.wrapping_mul(0x0100_0000_01b3);
                        }
                    }
                    eprintln!(
                        "IDXm mtp seed fingerprint len={} fnv={h:016x} plan={}",
                        self.mtp.cache.len(),
                        idxm_mtp_seed_plan()
                    );
                }
            }
            Ok(logits)
        } else {
            let logits = if self.use_batched_prefill && ids.len() >= crate::prefill::MIN_BATCH_ROWS
            {
                self.trunk.prefill_batched_with_hidden(ids)?.0
            } else {
                LmEngine::prefill(&mut self.trunk, ids)?
            };
            self.last_trunk_hidden.clear();
            self.last_trunk_hidden
                .extend_from_slice(self.trunk.last_pre_mixer_hidden());
            Ok(logits)
        }
    }

    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        self.flush_pending_mtp_history()?;
        let prev_hidden = if self.history_policy != MtpHistoryPolicy::Cycle
            && self.depth > 0
            && self.last_trunk_hidden.len() == DECODER_FLAT_HIDDEN
        {
            Some(self.last_trunk_hidden.clone())
        } else {
            None
        };
        let logits = LmEngine::decode(&mut self.trunk, id)?;
        if let Some(prev) = prev_hidden {
            let ctx = self.trunk.metal_context();
            self.mtp.update_history_batch(ctx, &prev, &[id])?;
        }
        self.last_trunk_hidden.clear();
        self.last_trunk_hidden
            .extend_from_slice(self.trunk.last_pre_mixer_hidden());
        Ok(logits)
    }

    fn vocab(&self) -> usize {
        self.trunk.vocab()
    }

    fn max_context(&self) -> usize {
        self.trunk.max_context()
    }
}

impl SpecLmEngine for SpecMetalEngine {
    fn spec_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>> {
        if policy.max_new_tokens() == Some(0) {
            return Ok(Vec::new());
        }
        ensure!(
            self.last_trunk_hidden.len() == DECODER_FLAT_HIDDEN,
            "spec_step requires a prior prefill"
        );
        let mut k = self.effective_depth(policy);
        if k == 0 {
            return self.fallback_ar_step(last, policy);
        }
        // IDXj: adaptive depth only when the step is not truncated by the
        // request budget (the controller's cost/acceptance model is per `k`).
        let adaptive = self.adaptive_depth && k == self.depth.min(MAX_MTP_DEPTH);
        let k_choice = self.idxp_k_choice.take();
        if adaptive {
            // IDXp: a chained draft fixed this step's depth when it was committed.
            k = match k_choice {
                Some(c) => c,
                None => self.choose_depth(k),
            };
        }

        let step_started = Instant::now();

        // IDXi: greedy without host logits overlaps the verify encode (and the
        // PLE page prefetch for `last`) with the draft running on the GPU. The
        // greedy draft never touches the policy, so asking before it is exact.
        let overlapped = overlap_enabled()
            && policy.is_greedy()
            && !policy.needs_target_logits(k + 1);
        // IDXo: chained verify (default; `LLMH_IDXO_CHAIN=0` disables): the verify command
        // buffer is sent before the draft ends and copies the draft
        // tokens on the GPU; only its PLE-gated suffix waits for the host.
        let chained = overlapped && self.trunk.chained_verify_enabled();
        // IDXp: this step's draft may already be on the GPU (committed by the
        // previous step); it is used only if the host acceptance matched the
        // GPU's and nothing else changed, otherwise it is waited and dropped.
        let mut chained_draft = None;
        if let Some(nd) = self.next_draft.take() {
            let usable = nd.valid
                && chained
                && self.history_policy != MtpHistoryPolicy::Cycle
                && nd.k == k
                && nd.last == last
                && self.pending_mtp_tokens.len() == nd.h
                && self.mtp.cache_len() == nd.base_pos;
            if usable {
                chained_draft = Some(nd);
            } else {
                self.stats.idxp_discards += 1;
                nd.buffer.wait()?;
            }
        }

        if self.history_policy == MtpHistoryPolicy::Cycle {
            self.mtp.reset();
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
        }
        // IDXg: abre espaço na janela ANTES de fixar o offset do ciclo, para
        // que nenhum descarte aconteça entre o draft e o `truncate_history`.
        let dropped = self.mtp.make_room(self.pending_mtp_tokens.len() + k)?;
        if dropped > 0 {
            self.stats.mtp_window_shifts += 1;
            if let Some(nd) = chained_draft.take() {
                // Unreachable (the chained draft checked the room); stay exact.
                self.stats.idxp_discards += 1;
                nd.buffer.wait()?;
                bail!("IDXp: MTP window shift under a chained draft");
            }
        }
        let cycle_mtp_offset = self.mtp.cache_len() + self.pending_mtp_tokens.len();
        // IDXp: commit the next step's draft from this step's verify token
        // source (after the verify command buffer, before this draft ends).
        let precommit = if chained
            && self.idxp_on
            && self.history_policy != MtpHistoryPolicy::Cycle
        {
            self.idxp_next_depth(policy, k)
        } else {
            None
        };
        let verify_views = match precommit {
            Some(_) => self.trunk.verify_output_views(),
            None => None,
        };
        let next_base_pos = cycle_mtp_offset + 1;

        // 1. Draft k tokens recursively via FastMtp on h_pre_mixer.
        //    In greedy mode, pending MTP history rows (0..k) and all k drafts
        //    execute in ONE single concurrent command buffer with GPU argmax.
        let draft_started = Instant::now();
        let mut overlapped_vr = None;
        let mut next_draft_k = None;
        let (draft_tokens, draft_probs) = if overlapped {
            let (in_flight, chained_hl) = if let Some(nd) = chained_draft.take() {
                self.stats.idxp_chained_steps += 1;
                let in_flight = InFlightDraft {
                    buffer: nd.buffer,
                    new_len: nd.base_pos + nd.h + k,
                    k,
                };
                (in_flight, Some((nd.h, nd.last)))
            } else {
                let ctx = self.trunk.metal_context();
                let in_flight = self.mtp.history_and_draft_greedy_commit(
                    ctx,
                    &self.pending_mtp_hiddens,
                    &self.pending_mtp_tokens,
                    &self.last_trunk_hidden,
                    last,
                    k,
                )?;
                (in_flight, None)
            };
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
            self.trunk.prefetch_ple(&[last]);
            // IDXj: `last` (row 0) is always committed, so slot 0 is never restored.
            self.trunk.skip_slot0_checkpoint_once();
            let draft_srcs: Vec<(objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>, usize)> =
                if chained {
                    (1..=k)
                        .map(|d| {
                            let v = &self.mtp.draft_tokens[d];
                            (objc2::Message::retain(v.buffer()), v.offset())
                        })
                        .collect()
                } else {
                    Vec::new()
                };
            let mtp = &mut self.mtp;
            let idxp_ctx = &self.idxp_ctx;
            let mut in_flight = Some(in_flight);
            let mut drafted = None;
            let mut draft_gpu_s = None;
            let mut draft_wall_s = 0.0;
            let mut next_buffer = None;
            let mut tokens_fn = || {
                // IDXp: the verify command buffer is committed at this point;
                // the next draft goes right behind it on the queue.
                if let (Some(k_next), Some((vt, vh))) = (precommit, verify_views.as_ref()) {
                    next_buffer =
                        mtp.precommit_chained_draft(idxp_ctx, vt, vh, k, next_base_pos, k_next)?;
                }
                let in_flight = in_flight.take().context("draft already consumed")?;
                let (toks, gpu_s) = match chained_hl {
                    Some((h, l)) => mtp.finish_chained_draft(in_flight, h, l)?,
                    None => mtp.finish_draft_greedy(in_flight)?,
                };
                draft_wall_s = draft_started.elapsed().as_secs_f64();
                draft_gpu_s = gpu_s;
                drafted = Some(toks.clone());
                let mut verify_tokens = Vec::with_capacity(k + 1);
                verify_tokens.push(last);
                verify_tokens.extend_from_slice(&toks);
                Ok(verify_tokens)
            };
            let vr = if chained {
                let srcs: Vec<(&objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>, usize)> =
                    draft_srcs.iter().map(|(b, o)| (&**b, *o)).collect();
                self.trunk
                    .verify_tokens_greedy_chained(k + 1, last, &srcs, &mut tokens_fn)
            } else {
                self.trunk.verify_tokens_greedy_with(k + 1, &mut tokens_fn)
            };
            // IDXp: own the next draft before any `?` (it must be waited
            // before its buffers are touched again); valid only after the
            // acceptance below.
            if let Some(buffer) = next_buffer {
                self.next_draft = Some(NextDraft {
                    buffer,
                    k: precommit.unwrap_or(0),
                    base_pos: next_base_pos,
                    valid: false,
                    h: 0,
                    last: 0,
                });
                next_draft_k = precommit;
            }
            let vr = vr?;
            let toks = drafted.context("verify did not request the draft tokens")?;
            if let Some(s) = draft_gpu_s {
                self.stats.draft_gpu_s += s;
            }
            for depth_idx in 0..k {
                self.stats.drafted += 1;
                self.stats.drafted_by_depth[depth_idx] += 1;
            }
            // Wall split: draft = until its tokens are read (includes the
            // overlapped verify encode); verify = the remainder.
            self.stats.draft_s += draft_wall_s;
            self.stats.verify_s += draft_started.elapsed().as_secs_f64() - draft_wall_s;
            if let Some(gpu_s) = vr.gpu_seconds {
                self.stats.verify_gpu_s += gpu_s;
            }
            overlapped_vr = Some(vr);
            (toks, vec![None; k])
        } else if policy.is_greedy() {
            let ctx = self.trunk.metal_context();
            let (toks, gpu_s) = self.mtp.history_and_draft_greedy_chained(
                ctx,
                &self.pending_mtp_hiddens,
                &self.pending_mtp_tokens,
                &self.last_trunk_hidden,
                last,
                k,
            )?;
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
            if let Some(s) = gpu_s {
                self.stats.draft_gpu_s += s;
            }
            for depth_idx in 0..k {
                self.stats.drafted += 1;
                self.stats.drafted_by_depth[depth_idx] += 1;
            }
            (toks, vec![None; k])
        } else {
            self.flush_pending_mtp_history()?;
            let mut toks = Vec::with_capacity(k);
            let mut probs: Vec<Option<Vec<f64>>> = Vec::with_capacity(k);
            let mut cur_hidden = self.last_trunk_hidden.clone();
            let mut cur_token = last;
            for depth_idx in 0..k {
                let ctx = self.trunk.metal_context();
                let (logits, h_next, gpu_s) =
                    self.mtp.draft_one_logits(ctx, &cur_hidden, cur_token)?;
                if let Some(s) = gpu_s {
                    self.stats.draft_gpu_s += s;
                }
                let (d_tok, d_q) = policy.sample_draft(&logits)?;
                toks.push(d_tok);
                probs.push(d_q);
                self.stats.drafted += 1;
                self.stats.drafted_by_depth[depth_idx] += 1;
                cur_hidden = h_next;
                cur_token = d_tok;
            }
            (toks, probs)
        };
        if !overlapped {
            self.stats.draft_s += draft_started.elapsed().as_secs_f64();
        }

        // 2. Verify r = k + 1 tokens [last, d_0, ..., d_{k-1}] on the trunk.
        //    Skip copying [r * vocab] logits to host when raw GPU argmax is
        //    guaranteed sufficient across all r positions (greedy, no penalties,
        //    no thinking budget triggering in this window).
        let mut vr = if let Some(vr) = overlapped_vr {
            vr
        } else {
            let need_logits = policy.needs_target_logits(k + 1);
            let verify_started = Instant::now();
            let mut verify_tokens = Vec::with_capacity(k + 1);
            verify_tokens.push(last);
            verify_tokens.extend_from_slice(&draft_tokens);
            self.trunk.skip_slot0_checkpoint_once();
            let vr = if need_logits {
                self.trunk.verify_tokens(&verify_tokens)?
            } else {
                self.trunk.verify_tokens_greedy(&verify_tokens)?
            };
            self.stats.verify_s += verify_started.elapsed().as_secs_f64();
            if let Some(gpu_s) = vr.gpu_seconds {
                self.stats.verify_gpu_s += gpu_s;
            }
            vr
        };

        // 3. Position-by-position accept/reject (with thinking processor + penalties).
        let accept_started = Instant::now();
        let vocab = self.trunk.vocab();
        let mut emitted = Vec::with_capacity(k + 1);
        let mut stopped_or_rejected = false;
        let mut empty_logits: [f32; 0] = [];
        let mut n_acc = 0usize;
        let mut n_judged = 0usize;
        for i in 0..k {
            let row_logits = if vr.logits.is_empty() {
                &mut empty_logits[..]
            } else {
                &mut vr.logits[i * vocab..(i + 1) * vocab]
            };
            let gpu_argmax = policy.can_use_raw_argmax().then_some(vr.argmax_tokens[i]);
            let outcome = policy.verify_draft(
                row_logits,
                gpu_argmax,
                draft_tokens[i],
                draft_probs[i].as_deref(),
            )?;
            emitted.push(outcome.token);
            n_judged += 1;
            if outcome.accepted {
                n_acc += 1;
                self.stats.accepted_drafts += 1;
                self.stats.accepted_by_depth[i] += 1;
                if policy.is_stop_token(outcome.token)
                    || policy
                        .max_new_tokens()
                        .is_some_and(|limit| emitted.len() >= limit)
                {
                    stopped_or_rejected = true;
                    break;
                }
            } else {
                stopped_or_rejected = true;
                break;
            }
        }
        if !stopped_or_rejected {
            let row_logits = if vr.logits.is_empty() {
                &mut empty_logits[..]
            } else {
                &mut vr.logits[k * vocab..(k + 1) * vocab]
            };
            let gpu_argmax = policy.can_use_raw_argmax().then_some(vr.argmax_tokens[k]);
            let bonus = policy.sample_bonus(row_logits, gpu_argmax)?;
            emitted.push(bonus);
        }
        self.stats.accept_host_s += accept_started.elapsed().as_secs_f64();

        // IDXp: the chained next draft assumed the GPU's greedy rule: `h` =
        // leading drafts equal to the argmax, next `last` = argmax[h].
        if next_draft_k.is_some()
            && let Some(nd) = self.next_draft.as_mut()
        {
            let h = (0..k)
                .take_while(|&i| vr.argmax_tokens[i] == draft_tokens[i])
                .count();
            let gpu_last = vr.argmax_tokens[h];
            nd.h = h;
            nd.last = gpu_last;
            nd.valid = h + 1 == emitted.len() && emitted.last() == Some(&gpu_last);
        }

        // 4. Commit trunk + reconcile MTP KV cache.
        let n_commit = emitted.len();
        debug_assert!((1..=k + 1).contains(&n_commit));
        if n_commit < k + 1 {
            self.stats.rollbacks += 1;
        }
        let commit_started = Instant::now();
        self.trunk.commit_deferred(n_commit)?;
        let mtp_keep_len = match self.history_policy {
            MtpHistoryPolicy::Cycle => 0,
            MtpHistoryPolicy::Committed | MtpHistoryPolicy::DecodeOnly => cycle_mtp_offset + 1,
        };
        self.mtp.truncate_history(mtp_keep_len)?;
        self.stats.commit_rollback_s += commit_started.elapsed().as_secs_f64();

        // Update trunk pre-mixer hidden to the last committed row.
        let hidden_row = n_commit - 1;
        let hidden_start = hidden_row * DECODER_FLAT_HIDDEN;
        self.last_trunk_hidden.clear();
        self.last_trunk_hidden.extend_from_slice(
            &vr.pre_mixer_hidden[hidden_start..hidden_start + DECODER_FLAT_HIDDEN],
        );

        // Stage authoritative trunk hidden rows for the committed drafts so
        // they fuse into the start of the next step's single MTP CB (zero extra wait).
        let reappend = n_commit - 1;
        if reappend > 0 && self.history_policy != MtpHistoryPolicy::Cycle {
            let hist_started = Instant::now();
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_hiddens
                .extend_from_slice(&vr.pre_mixer_hidden[..reappend * DECODER_FLAT_HIDDEN]);
            self.pending_mtp_tokens.clear();
            self.pending_mtp_tokens
                .extend_from_slice(&draft_tokens[..reappend]);
            self.stats.mtp_update_history_s += hist_started.elapsed().as_secs_f64();
        }

        let step_s = step_started.elapsed().as_secs_f64();
        if adaptive {
            // A stop token / budget cut is not a rejection: only drafts that
            // were compared count.
            self.depth_ctl.observe(k, n_acc, n_judged, step_s);
        }
        self.stats.steps += 1;
        self.stats.emitted_tokens += emitted.len();
        self.stats.total_step_s += step_s;
        Ok(emitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_controller_prefers_shallow_when_deep_drafts_fail() {
        let mut ctl = DepthController::default();
        // Warm-up probes the maximum depth.
        assert_eq!(ctl.choose(2), 2);
        for _ in 0..40 {
            let k = ctl.choose(2);
            // Depth 1 accepted 70%, depth 2 (given 1) 30%; k=2 costs 22 ms, k=1 18 ms.
            match k {
                2 => ctl.observe(2, 1, 2, 0.022),
                _ => ctl.observe(1, 1, 1, 0.018),
            }
            ctl.accept = [0.7, 0.3, ctl.accept[2]];
        }
        // 1.7 / 18 > 1.91 / 22: depth 1 wins except on probes.
        let picks: Vec<usize> = (0..11).map(|_| ctl.choose(2)).collect();
        assert!(picks.iter().filter(|&&k| k == 1).count() >= 10, "{picks:?}");

        let mut ctl = DepthController::default();
        for _ in 0..40 {
            let k = ctl.choose(2);
            ctl.observe(k, k, k, if k == 2 { 0.022 } else { 0.018 });
        }
        // Everything accepted: 3 / 22 > 2 / 18.
        assert_eq!(ctl.choose(2), 2);
    }

    #[test]
    fn depth_controller_reprobes_shallow_depth_after_settling_deep() {
        // IDXl: one inflated k=1 cost sample must not lock k=2 forever.
        let mut ctl = DepthController::default();
        for _ in 0..12 {
            let k = ctl.choose(2);
            let cost = if k == 1 { 0.030 } else { 0.022 }; // noisy k=1 warm-up
            ctl.observe(k, k, k, cost);
        }
        let mut picked_one = 0;
        for _ in 0..200 {
            let k = ctl.choose(2);
            // Real costs: k=1 18 ms, k=2 23 ms; the first draft is accepted,
            // the second rejected.
            ctl.observe(k, 1, k, if k == 2 { 0.023 } else { 0.018 });
            if k == 1 {
                picked_one += 1;
            }
        }
        // Both depths emit 2 tokens/step, so k=1 (18 ms) must win once its
        // stale 30 ms warm-up cost is re-measured. The IDXj probe (always
        // `max_k`) never re-runs k=1 here and stays on k=2.
        assert!(picked_one > 150, "k=1 picked {picked_one}/200");
    }

    #[test]
    fn parse_mtp_depth_respects_default_and_max() {
        assert_eq!(parse_mtp_depth("").unwrap(), DEFAULT_MTP_DEPTH);
        assert_eq!(parse_mtp_depth("  ").unwrap(), DEFAULT_MTP_DEPTH);
        assert_eq!(parse_mtp_depth("0").unwrap(), 0);
        assert_eq!(parse_mtp_depth("1").unwrap(), 1);
        assert_eq!(parse_mtp_depth("2").unwrap(), 2);
        assert_eq!(parse_mtp_depth("3").unwrap(), 3);
        assert!(parse_mtp_depth("4").is_err());
        assert!(parse_mtp_depth("-1").is_err());
        assert!(parse_mtp_depth("abc").is_err());
    }

    #[test]
    fn speculative_marginal_recovers_target_exactly() {
        let p = [0.05, 0.40, 0.25, 0.15, 0.10, 0.05];
        let q = [0.20, 0.15, 0.30, 0.10, 0.20, 0.05];
        let marginal = speculative_output_marginal(&p, &q).unwrap();
        for (pi, mi) in p.iter().zip(marginal.iter()) {
            assert!((pi - mi).abs() < 1e-12, "marginal {mi} != target {pi}");
        }
    }

    #[test]
    fn acceptance_probability_edge_cases() {
        let p = [0.3, 0.7, 0.0];
        let q = [0.0, 0.5, 0.0];
        assert_eq!(acceptance_probability(&p, &q, 0), 1.0);
        assert_eq!(acceptance_probability(&p, &q, 1), 1.0);
        assert_eq!(acceptance_probability(&p, &q, 2), 0.0);
    }

    #[test]
    fn sampler_policy_respects_penalties_per_position() {
        let config = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            presence_penalty: 2.0,
            seed: Some(42),
            ..SamplerConfig::default()
        };
        let mut policy = SamplerTokenPolicy::new(config, &[0], BTreeSet::new()).unwrap();
        assert!(!policy.can_use_raw_argmax());
        let first = policy.sample_initial(&[0.0, 1.5, 1.0]).unwrap();
        assert_eq!(first, 1);
        let mut logits = vec![0.0, 1.5, 1.0];
        let out = policy.verify_draft(&mut logits, Some(1), 1, None).unwrap();
        assert!(!out.accepted);
        assert_eq!(out.token, 2);
    }

    #[test]
    fn canonical_frspec_ids_and_resolution_contract() {
        let canonical = canonical_frspec_ids().expect("decode canonical FRSpec list");
        assert_eq!(canonical.len(), FRSPEC_DEFAULT_N);
        assert!(canonical.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(canonical[0], 0);
        assert_eq!(*canonical.last().unwrap(), 248_319);

        // Default resolution returns the exact canonical list.
        let default_ids = resolve_frspec_ids_from(248_320, "", None)
            .unwrap()
            .unwrap();
        assert_eq!(default_ids, canonical);

        // Explicit builtin selects the exact same list.
        let explicit_ids = resolve_frspec_ids_from(248_320, FRSPEC_BUILTIN_VOCAB, Some(65_536))
            .unwrap()
            .unwrap();
        assert_eq!(explicit_ids, canonical);

        // LLMH_FRSPEC_N=0 disables pruning.
        assert!(resolve_frspec_ids_from(248_320, "", Some(0)).unwrap().is_none());

        // Unknown built-in or truncation of built-in fails closed.
        assert!(resolve_frspec_ids_from(248_320, "builtin:unknown", None).is_err());
        assert!(resolve_frspec_ids_from(248_320, "", Some(32_768)).is_err());
        assert!(resolve_frspec_ids_from(248_320, FRSPEC_BUILTIN_VOCAB, Some(32_768)).is_err());
    }
}
