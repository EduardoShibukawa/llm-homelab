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
    DecodePlan, FusionScratch, ScheduledPlan, clone_plan_with_swaps, fuse_captured_dispatches,
    precompute_rope_tables, schedule_concurrent, splice_two_pass_sdpa,
};
use crate::mtp::{self, KERNEL_MTP_RMS_NORM};
use crate::pack::{GpuPack, GpuTensor};

/// Default speculative draft depth (`LLMH_MTP_DEPTH` unset/empty).
pub const DEFAULT_MTP_DEPTH: usize = 2;
/// Maximum speculative draft depth (`mtplx_runtime.json`: `mtp_depth_max = 3`).
pub const MAX_MTP_DEPTH: usize = 3;

const EMBED_BASE: &str = "language_model.model.embed_tokens";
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
    ensure!(out_sum.is_finite() && out_sum > 0.0, "empty output marginal");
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
// FastMtp: shared-context, V11b-fused, single-CB chained MTP runner
// ---------------------------------------------------------------------------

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
    draft_plans: Vec<PlanPair>,
    vocab: usize,
}

impl FastMtp {
    fn build(ctx: &MetalContext, pack: &GpuPack) -> Result<Self> {
        let pipelines = mtp::pipeline_cache(ctx).context("compile FastMtp Metal library")?;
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
        let moe = MoeBlock::open_with_prefix(
            pack,
            MTP_MLP_PREFIX,
            MTP_GROUP_SIZE,
            MTP_DENSE_GROUP_SIZE,
        )?;
        let mixer = HcBlock::open(pack, MTP_MIXER_PREFIX, false)?;
        let lm_head = Qmat::open(pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)?;
        let vocab = lm_head.out;

        let mut cache = KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, MAX_CONTEXT)?;
        let rope_cache = precompute_rope_tables(MAX_CONTEXT);

        // Allocate staging & working buffers.
        let mut hist_widened = Vec::with_capacity(MAX_MTP_DEPTH);
        let mut hist_token = Vec::with_capacity(MAX_MTP_DEPTH);
        for _ in 0..MAX_MTP_DEPTH {
            hist_widened.push(arena.alloc_f32(MTP_WIDENED)?);
            hist_token.push(arena.alloc(1, ElementType::U32)?);
        }
        let draft0_widened = arena.alloc_f32(MTP_WIDENED)?;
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
        let logits = arena.alloc_f32(vocab)?;
        let max_val = arena.alloc_f32(1)?;
        let argmax_scratch = ArgmaxScratch::new(&mut arena, 1, vocab)?;

        let fused_chunks = k_fused::lm_head_fused_chunks(vocab);
        let fusion_scratch = FusionScratch {
            hc_rms: arena.alloc_f32(4)?,
            top_cand_val: arena.alloc_f32(fused_chunks)?,
            top_cand_idx: arena.alloc(fused_chunks, ElementType::U32)?,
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
            let two_pass_pair = DecodePlan::capture_qsa_two_pass(
                ctx,
                &pipelines,
                &qsa_workspace,
                &keys,
                &values,
            )?;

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
            crate::k_dense::matmul(&mut cap, &hidden_norm, &fc_hidden, &hidden_proj, MTP_STREAMS)?;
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
                    let q_projected = sub_f32(&qsa_workspace.q_projected, QSA_HEADS * QSA_Q_STREAM)?;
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
                attn_hc.write(&mut cap, hyper_out, &block_out, &hc_outputs.inject, hyper_out, 1)?;

                // 3. MLP HC read + MoE (g32 routed + g64 dense) + MLP HC write.
                mlp_hc.read(&mut cap, hyper_out, &hc_workspace, &hc_outputs, 1)?;
                moe.decode(&mut cap, moe_workspace, &hc_outputs.mixed, &block_out)?;
                mlp_hc.write(&mut cap, hyper_out, &block_out, &hc_outputs.inject, hyper_out, 1)?;

                // 4. Draft tail: mixer + lm_head + argmax.
                mixer.read_mixed_only(&mut cap, hyper_out, &hc_workspace, &hc_outputs.mixed, 1)?;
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
            } else {
                attn_hc.read_mixed_only(&mut cap, hyper_out, &hc_workspace, &hc_outputs.mixed, 1)?;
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

        Ok(Self {
            pipelines,
            arena,
            cache,
            rope_cache,
            hist_widened,
            hist_token,
            draft0_widened,
            draft_tokens,
            rope_slots,
            hyper_a,
            logits,
            hist_plans,
            draft_plans,
            vocab,
        })
    }

    fn cache_len(&self) -> usize {
        self.cache.len()
    }

    fn cache_cap(&self) -> usize {
        self.cache.cap()
    }

    fn reset(&mut self) {
        self.cache.clear();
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
        ensure!(
            self.cache.len() + tokens.len() <= self.cache.cap(),
            "FastMtp history update exceeds KV cache capacity"
        );
        let mut total_gpu_s = 0.0f64;
        let mut have_gpu = false;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(MAX_MTP_DEPTH);
            let base_pos = self.cache.len();
            for i in 0..chunk {
                let row = offset + i;
                self.hist_widened[i]
                    .fill_f32(&widened_rows[row * MTP_WIDENED..(row + 1) * MTP_WIDENED]);
                self.hist_token[i].as_bytes_mut()[..4]
                    .copy_from_slice(&tokens[row].to_le_bytes());
                self.rope_slots[i].fill_f32(&self.rope_cache[base_pos + i]);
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
    fn history_and_draft_greedy_chained(
        &mut self,
        ctx: &MetalContext,
        pending_hiddens: &[f32],
        pending_tokens: &[u32],
        draft0_hidden: &[f32],
        last_token: u32,
        k: usize,
    ) -> Result<(Vec<u32>, Option<f64>)> {
        let h = pending_tokens.len();
        ensure!(h <= MAX_MTP_DEPTH, "too many pending MTP history rows: {h}");
        ensure!(
            pending_hiddens.len() == h * MTP_WIDENED,
            "pending history hidden length mismatch"
        );
        ensure!((1..=MAX_MTP_DEPTH).contains(&k), "invalid draft depth {k}");
        let base_pos = self.cache.len();
        ensure!(
            base_pos + h + k <= self.cache.cap(),
            "FastMtp KV cache overflow ({base_pos} + {h} + {k} > {})",
            self.cache.cap()
        );

        // Stage inputs on host before encoding (zero allocs).
        for i in 0..h {
            self.hist_widened[i]
                .fill_f32(&pending_hiddens[i * MTP_WIDENED..(i + 1) * MTP_WIDENED]);
            self.hist_token[i].as_bytes_mut()[..4]
                .copy_from_slice(&pending_tokens[i].to_le_bytes());
            self.rope_slots[i].fill_f32(&self.rope_cache[base_pos + i]);
        }
        self.draft0_widened.fill_f32(draft0_hidden);
        self.draft_tokens[0].as_bytes_mut()[..4].copy_from_slice(&last_token.to_le_bytes());
        for d in 0..k {
            self.rope_slots[MAX_MTP_DEPTH + d].fill_f32(&self.rope_cache[base_pos + h + d]);
        }

        let gpu_s = autoreleasepool(|_| -> Result<Option<f64>> {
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
            rec.commit_and_wait()?;
            Ok(rec.gpu_seconds())
        })?;

        self.cache.set_len(base_pos + h + k)?;
        let mut out = Vec::with_capacity(k);
        for d in 0..k {
            let b = self.draft_tokens[d + 1].as_bytes();
            out.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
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
        let pos = self.cache.len();
        ensure!(pos < self.cache.cap(), "FastMtp KV cache is full");
        self.draft0_widened.fill_f32(widened);
        self.draft_tokens[0].as_bytes_mut()[..4].copy_from_slice(&token.to_le_bytes());
        self.rope_slots[MAX_MTP_DEPTH].fill_f32(&self.rope_cache[pos]);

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
        Ok((
            self.logits.as_f32()[..self.vocab].to_vec(),
            self.hyper_a.as_f32().to_vec(),
            gpu_s,
        ))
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
    pub draft_s: f64,
    pub draft_gpu_s: f64,
    pub verify_s: f64,
    pub verify_gpu_s: f64,
    pub accept_host_s: f64,
    pub commit_rollback_s: f64,
    pub mtp_update_history_s: f64,
    pub total_step_s: f64,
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
    last_trunk_hidden: Vec<f32>,
    pending_mtp_hiddens: Vec<f32>,
    pending_mtp_tokens: Vec<u32>,
    stats: SpecStats,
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
        Ok(Self {
            trunk,
            mtp,
            depth,
            history_policy: MtpHistoryPolicy::Committed,
            last_trunk_hidden: Vec::new(),
            pending_mtp_hiddens: Vec::new(),
            pending_mtp_tokens: Vec::new(),
            stats: SpecStats::default(),
        })
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn set_depth(&mut self, depth: usize) -> Result<()> {
        ensure!(
            depth <= MAX_MTP_DEPTH,
            "MTP depth {depth} exceeds maximum {MAX_MTP_DEPTH}"
        );
        if depth > 0 {
            self.trunk.prepare_verify()?;
        }
        self.depth = depth;
        Ok(())
    }

    pub fn history_policy(&self) -> MtpHistoryPolicy {
        self.history_policy
    }

    pub fn set_history_policy(&mut self, policy: MtpHistoryPolicy) {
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
        &mut self.trunk
    }

    pub fn mtp_cache_len(&self) -> usize {
        self.mtp.cache_len() + self.pending_mtp_tokens.len()
    }

    fn flush_pending_mtp_history(&mut self) -> Result<()> {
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
        if self.history_policy != MtpHistoryPolicy::Cycle {
            let used = self.mtp.cache_len() + self.pending_mtp_tokens.len();
            let mtp_rem = self.mtp.cache_cap().saturating_sub(used);
            if mtp_rem == 0 {
                return 0;
            }
            k = k.min(mtp_rem);
        }
        k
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

impl LmEngine for SpecMetalEngine {
    fn reset(&mut self) {
        self.trunk.reset();
        self.mtp.reset();
        self.last_trunk_hidden.clear();
        self.pending_mtp_hiddens.clear();
        self.pending_mtp_tokens.clear();
        self.stats = SpecStats::default();
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.mtp.reset();
        self.pending_mtp_hiddens.clear();
        self.pending_mtp_tokens.clear();
        self.stats = SpecStats::default();
        if self.history_policy == MtpHistoryPolicy::Committed && self.depth > 0 && ids.len() > 1 {
            let (logits, hiddens) = self.trunk.prefill_with_hidden(ids)?;
            let last_start = (ids.len() - 1) * DECODER_FLAT_HIDDEN;
            self.last_trunk_hidden.clear();
            self.last_trunk_hidden
                .extend_from_slice(&hiddens[last_start..last_start + DECODER_FLAT_HIDDEN]);
            let prompt_hist_rows = ids.len() - 1;
            let ctx = self.trunk.metal_context();
            self.mtp.update_history_batch(
                ctx,
                &hiddens[..prompt_hist_rows * DECODER_FLAT_HIDDEN],
                &ids[1..],
            )?;
            Ok(logits)
        } else {
            let logits = LmEngine::prefill(&mut self.trunk, ids)?;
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
            && self.mtp.cache_len() < self.mtp.cache_cap()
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
        let k = self.effective_depth(policy);
        if k == 0 {
            return self.fallback_ar_step(last, policy);
        }

        let step_started = Instant::now();

        if self.history_policy == MtpHistoryPolicy::Cycle {
            self.mtp.reset();
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
        }
        let cycle_mtp_offset = self.mtp.cache_len() + self.pending_mtp_tokens.len();

        // 1. Draft k tokens recursively via FastMtp on h_pre_mixer.
        //    In greedy mode, pending MTP history rows (0..k) and all k drafts
        //    execute in ONE single concurrent command buffer with GPU argmax.
        let draft_started = Instant::now();
        let (draft_tokens, draft_probs) = if policy.is_greedy() {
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
                let (logits, h_next, gpu_s) = self.mtp.draft_one_logits(ctx, &cur_hidden, cur_token)?;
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
        self.stats.draft_s += draft_started.elapsed().as_secs_f64();

        // 2. Verify r = k + 1 tokens [last, d_0, ..., d_{k-1}] on the trunk.
        let verify_started = Instant::now();
        let mut verify_tokens = Vec::with_capacity(k + 1);
        verify_tokens.push(last);
        verify_tokens.extend_from_slice(&draft_tokens);
        let mut vr = self.trunk.verify_tokens(&verify_tokens)?;
        self.stats.verify_s += verify_started.elapsed().as_secs_f64();
        if let Some(gpu_s) = vr.gpu_seconds {
            self.stats.verify_gpu_s += gpu_s;
        }

        // 3. Position-by-position accept/reject (with thinking processor + penalties).
        let accept_started = Instant::now();
        let vocab = self.trunk.vocab();
        let mut emitted = Vec::with_capacity(k + 1);
        let mut stopped_or_rejected = false;
        for i in 0..k {
            let row_logits = &mut vr.logits[i * vocab..(i + 1) * vocab];
            let gpu_argmax = policy.can_use_raw_argmax().then_some(vr.argmax_tokens[i]);
            let outcome = policy.verify_draft(
                row_logits,
                gpu_argmax,
                draft_tokens[i],
                draft_probs[i].as_deref(),
            )?;
            emitted.push(outcome.token);
            if outcome.accepted {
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
            let row_logits = &mut vr.logits[k * vocab..(k + 1) * vocab];
            let gpu_argmax = policy.can_use_raw_argmax().then_some(vr.argmax_tokens[k]);
            let bonus = policy.sample_bonus(row_logits, gpu_argmax)?;
            emitted.push(bonus);
        }
        self.stats.accept_host_s += accept_started.elapsed().as_secs_f64();

        // 4. Commit trunk + reconcile MTP KV cache.
        let n_commit = emitted.len();
        debug_assert!((1..=k + 1).contains(&n_commit));
        if n_commit < k + 1 {
            self.stats.rollbacks += 1;
        }
        let commit_started = Instant::now();
        self.trunk.commit(n_commit)?;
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
        self.last_trunk_hidden
            .extend_from_slice(&vr.pre_mixer_hidden[hidden_start..hidden_start + DECODER_FLAT_HIDDEN]);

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

        self.stats.steps += 1;
        self.stats.emitted_tokens += emitted.len();
        self.stats.total_step_s += step_started.elapsed().as_secs_f64();
        Ok(emitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
