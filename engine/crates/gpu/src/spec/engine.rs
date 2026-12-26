//! V15 spec — `SpecMetalEngine`: trunk + `FastMtp` (estado e ciclo de vida).
//!
//! - **Camada:** strategies (spec) sobre o runtime (`MetalEngine`); borda
//!   consumida pelo `server` via [`SpecLmEngine`]/[`LmEngine`].
//! - **Responsabilidade:** [`SpecLmEngine`], [`MtpHistoryPolicy`],
//!   [`SpecStats`], [`SpecMetalEngine`] (open, ajustes, `prefill`/`decode`).
//!   O passo especulativo (`spec_step`) fica em [`step`].
//! - **Quem pode depender:** `server`, binários e testes via `crate::spec`.
//! - **Paridade:** `tests/v15_spec.rs`, `tests/idxg_long_mtp.rs`,
//!   `tests/idxk_spec_identity.rs`; G-ident (saída greedy do servidor).

use std::path::Path;
use std::time::Instant;

use anyhow::{Context as _, Result, bail, ensure};
use backend::MetalContext;
use backend::recorder::InFlightCommandBuffer;
use model::decoder::DECODER_FLAT_HIDDEN;
use model::engine_api::LmEngine;

use crate::MetalEngine;

use super::depth::*;
use super::depth::{LookupPolicy, lookup_policy_enabled};
use super::fast_mtp::*;
use super::lookup::{SuffixAutomaton, lookup_draft_enabled};
use super::policy::*;

mod step;

/// `LLMH_SPEC_OVERLAP=0` disables the draft/verify-encode overlap (A/B kill switch).
fn overlap_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| crate::config::spec_overlap())
}

/// Speculative extension of [`LmEngine`] consumed by `server::engine_thread`.
pub trait SpecLmEngine: LmEngine {
    /// Advance the engine starting from the most recently emitted (unfed) token
    /// `last`, returning `1..=depth+1` newly emitted tokens.
    fn spec_step(&mut self, last: u32, policy: &mut dyn TokenPolicy) -> Result<Vec<u32>>;

    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;

    /// Prefix-cache snapshot (delegates to LmEngine by default).
    fn spec_take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.take_prefix_snapshot()
    }
    fn spec_take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.take_full_prefix_snapshot()
    }
    fn spec_prefix_snapshot_bytes(&self, snap: &dyn std::any::Any) -> usize {
        self.prefix_snapshot_bytes(snap)
    }
    fn spec_prefix_snapshot_has_kv(&self, snap: &dyn std::any::Any) -> bool {
        self.prefix_snapshot_has_kv(snap)
    }
    fn spec_ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        self.ensure_batch_pool(num_slots, cap_tokens)
    }
    fn spec_batch_import_snapshot(&mut self, slot: usize, snap: &dyn std::any::Any) -> Result<()> {
        self.batch_import_snapshot(slot, snap)
    }
    fn spec_batch_export_snapshot(&self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        self.batch_export_snapshot(slot)
    }
    fn spec_batch_step_logits(
        &mut self,
        slot_ids: &[u32],
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        self.batch_step_logits(slot_ids, token_ids)
    }
    fn spec_batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        self.batch_step_argmax(slot_ids, token_ids)
    }
    /// Audit #2: single-pass packed speculative verify wave for greedy batch
    /// slots (delegates to [`LmEngine::batch_step_spec_verify`]).
    fn spec_batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        self.batch_step_spec_verify(slot_ids, last_tokens, max_depth)
    }
    /// Audit #2: reset per-slot speculative lookup state on batch admission
    /// (delegates to [`LmEngine::batch_reset_spec_slot`] by default).
    fn spec_batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        self.batch_reset_spec_slot(slot, prompt_tokens)
    }
    fn spec_batch_release_slot(&mut self, slot: usize) {
        self.batch_release_slot(slot)
    }
    fn spec_batch_spec_stats_summary(&mut self) -> Option<String> {
        self.batch_spec_stats_summary()
    }
    fn spec_batch_pool_cap_tokens(&self) -> Option<usize> {
        self.batch_pool_cap_tokens()
    }
    fn spec_batch_pool_num_slots(&self) -> Option<usize> {
        self.batch_pool_num_slots()
    }
    fn spec_restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        self.restore_prefix_snapshot(snap)
    }
    fn spec_prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        LmEngine::prefill_continue(self, ids)
    }
    fn spec_prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        LmEngine::prefill_vision(self, ids, image_token_id, image_embeds)
    }

    /// Reset cumulative speculative stats before a request (no-op if unsupported).
    fn spec_reset_stats(&mut self) {}
    /// Snapshot cumulative speculative stats for telemetry (`None` if unsupported).
    fn spec_stats(&self) -> Option<SpecStats> {
        None
    }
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
    /// SamLookup: steps drafted from the CPU suffix automaton (skipping MTP draft CB).
    pub lookup_steps: usize,
    /// SamLookup: tokens drafted/accepted via lookup path (for EMA/cost control).
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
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
    /// SamLookup: CPU suffix automaton drafter (`LLMH_LOOKUP_DRAFT=1`).
    lookup: SuffixAutomaton,
    lookup_on: bool,
    /// Audit #4.5: gates lookup drafts against the measured MTP rate (EMA).
    lookup_policy: LookupPolicy,
    /// Audit #4.5 (A/B): `LLMH_LOOKUP_POLICY=0` disables the gating above so
    /// `LLMH_LOOKUP_DRAFT=1` stays always-on (default on).
    lookup_policy_on: bool,
    /// Per-slot Committed/DecodeOnly MTP KV cache and pre-mixer hidden states
    /// for batched neural MTP drafting (`LLMH_BATCH_MTP=1`).
    batch_mtp_slots: Vec<SlotMtpState>,
    batch_mtp_draft_s: f64,
    batch_mtp_verify_s: f64,
}

const BATCH_MTP_SLOT_WINDOW: usize = 512;
const BATCH_MTP_SLOT_SLACK: usize = 64;

#[derive(Default)]
struct SlotMtpState {
    kv_bytes: Vec<u8>,
    kv_len: usize,
    pos_offset: usize,
    last_hidden: Vec<f32>,
    pending_hiddens: Vec<f32>,
    pending_tokens: Vec<u32>,
    has_hidden: bool,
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
            caps: trunk.metal_context().caps().clone(),
        };
        Ok(Self {
            trunk,
            mtp,
            depth,
            history_policy: MtpHistoryPolicy::Committed,
            // IDXm: `LLMH_PREFILL_M1=1` força o prefill M=1 (A/B e oráculo
            // do E1(b) pós-prefill); o padrão é o lote.
            use_batched_prefill: !crate::config::prefill_m1(),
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
            lookup: SuffixAutomaton::default(),
            lookup_on: lookup_draft_enabled(),
            lookup_policy: LookupPolicy::default(),
            lookup_policy_on: lookup_policy_enabled(),
            batch_mtp_slots: Vec::new(),
            batch_mtp_draft_s: 0.0,
            batch_mtp_verify_s: 0.0,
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
        for x in self
            .mtp
            .cache
            .keys_f32()
            .iter()
            .chain(&self.mtp.cache.values_f32())
        {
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
            self.lookup_policy = LookupPolicy::default();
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
            self.lookup_policy = LookupPolicy::default();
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
        if self.stats.steps == 0 || !crate::config::spec_log() {
            return;
        }
        let s = &self.stats;
        eprintln!(
            "spec: ctx={} depth={} steps={} fallback_ar={} drafted={} accepted={} accept_rate={:.4} \
             tokens/step={:.3} window_shifts={} mtp_cache={} engine_tok_s={:.2} \
             ms/step: total={:.2} draft={:.2} verify={:.2} verify_gpu={:.2} accept={:.3} commit={:.3} hist={:.3} \
             idxp_chained={} idxp_discards={} lookup_steps={}",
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
            s.lookup_steps,
        );
    }

    /// Seed one batch slot's neural MTP hidden state and (when available) the
    /// committed tail of `self.mtp.cache` (<= `BATCH_MTP_SLOT_WINDOW -
    /// BATCH_MTP_SLOT_SLACK` tokens). When `self.mtp.cache` is empty (e.g.
    /// prefix-cache hit), the slot starts cleanly in `DecodeOnly` mode.
    pub fn seed_batch_mtp_slot(&mut self, slot: usize, hidden: &[f32]) {
        if self.batch_mtp_slots.len() <= slot {
            self.batch_mtp_slots
                .resize_with(slot + 1, SlotMtpState::default);
        }
        let st = &mut self.batch_mtp_slots[slot];
        st.kv_bytes.clear();
        st.kv_len = 0;
        st.pos_offset = 0;
        st.pending_hiddens.clear();
        st.pending_tokens.clear();
        if hidden.len() == DECODER_FLAT_HIDDEN {
            st.last_hidden.clear();
            st.last_hidden.extend_from_slice(hidden);
            st.has_hidden = true;
        } else {
            st.last_hidden.clear();
            st.has_hidden = false;
        }
        let cur_len = self.mtp.cache_len();
        if cur_len > 0 {
            let keep = cur_len.min(BATCH_MTP_SLOT_WINDOW - BATCH_MTP_SLOT_SLACK);
            if let Ok(tail) = self.mtp.cache.snapshot_kv_tail_bytes(keep) {
                st.kv_bytes = tail;
                st.kv_len = keep;
                st.pos_offset = self.mtp.pos_offset() + (cur_len - keep);
            }
        }
    }

    /// Batched neural `FastMtp` speculative verify wave with per-slot
    /// Committed/DecodeOnly MTP KV cache and `rows <= LLMH_BATCH_MTP_MAX_ROWS`
    /// (default 8) AMX sweet-spot draft budgeting. Public so GPU parity tests
    /// can exercise it deterministically without mutating `LLMH_BATCH_MTP`.
    pub fn batch_step_spec_verify_mtp(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        self.drain_next_draft()?;
        let num_slots = self.trunk.batch_pool_num_slots().unwrap_or(0).max(
            slot_ids
                .iter()
                .copied()
                .max()
                .map(|m| m as usize + 1)
                .unwrap_or(0),
        );
        if self.batch_mtp_slots.len() < num_slots {
            self.batch_mtp_slots
                .resize_with(num_slots, SlotMtpState::default);
        }
        let max_rows = crate::batch_spec::batch_mtp_max_rows();
        let has_hidden: Vec<bool> = slot_ids
            .iter()
            .map(|&s| self.batch_mtp_slots[s as usize].has_hidden)
            .collect();
        let ks = crate::batch_spec::allocate_mtp_draft_depths(
            slot_ids.len(),
            &has_hidden,
            max_depth.min(MAX_MTP_DEPTH),
            max_rows,
        );

        let t_draft = Instant::now();
        // Prefetch PLE sidecar pages for every slot's pending `last_tok` upfront
        // so SSD reads overlap with the FastMtp GPU draft loop.
        for (&slot_u32, &last_tok) in slot_ids.iter().zip(last_tokens.iter()) {
            self.trunk
                .prefetch_ple_for_batch_slot(slot_u32 as usize, &[last_tok]);
        }
        let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(slot_ids.len());
        for (i, (&slot_u32, &last_tok)) in slot_ids.iter().zip(last_tokens.iter()).enumerate() {
            let slot = slot_u32 as usize;
            let k = ks[i];
            let st = &mut self.batch_mtp_slots[slot];
            if k > 0 && st.has_hidden {
                self.mtp.reset();
                self.mtp.set_pos_offset(st.pos_offset)?;
                self.mtp.cache.restore_kv_bytes(st.kv_len, &st.kv_bytes)?;
                self.mtp.shrink_window_to(
                    BATCH_MTP_SLOT_WINDOW,
                    BATCH_MTP_SLOT_SLACK,
                    st.pending_tokens.len() + k,
                )?;
                if st.pending_tokens.len() > MAX_MTP_DEPTH {
                    let flush_n = st.pending_tokens.len() - MAX_MTP_DEPTH;
                    self.mtp.update_history_batch(
                        self.trunk.metal_context(),
                        &st.pending_hiddens[..flush_n * DECODER_FLAT_HIDDEN],
                        &st.pending_tokens[..flush_n],
                    )?;
                    st.pending_hiddens.drain(..flush_n * DECODER_FLAT_HIDDEN);
                    st.pending_tokens.drain(..flush_n);
                }
                let cycle_mtp_offset = self.mtp.cache_len() + st.pending_tokens.len();
                let (toks, _) = self.mtp.history_and_draft_greedy_chained(
                    self.trunk.metal_context(),
                    &st.pending_hiddens,
                    &st.pending_tokens,
                    &st.last_hidden,
                    last_tok,
                    k,
                )?;
                let keep_len = cycle_mtp_offset + 1;
                self.mtp.truncate_history(keep_len)?;
                st.kv_bytes = self.mtp.cache.snapshot_kv_bytes(keep_len)?;
                st.kv_len = keep_len;
                st.pos_offset = self.mtp.pos_offset();
                st.pending_hiddens.clear();
                st.pending_tokens.clear();
                // Queue draft PLE pages to NVMe while subsequent slots run FastMtp.
                let mut seq = Vec::with_capacity(1 + toks.len());
                seq.push(last_tok);
                seq.extend_from_slice(&toks);
                self.trunk.prefetch_ple_for_batch_slot(slot, &seq);
                drafts.push(toks);
            } else {
                if st.has_hidden {
                    if st.pending_tokens.len() >= MAX_MTP_DEPTH {
                        self.mtp.reset();
                        self.mtp.set_pos_offset(st.pos_offset)?;
                        self.mtp.cache.restore_kv_bytes(st.kv_len, &st.kv_bytes)?;
                        self.mtp.shrink_window_to(
                            BATCH_MTP_SLOT_WINDOW,
                            BATCH_MTP_SLOT_SLACK,
                            st.pending_tokens.len(),
                        )?;
                        self.mtp.update_history_batch(
                            self.trunk.metal_context(),
                            &st.pending_hiddens,
                            &st.pending_tokens,
                        )?;
                        let new_len = self.mtp.cache_len();
                        st.kv_bytes = self.mtp.cache.snapshot_kv_bytes(new_len)?;
                        st.kv_len = new_len;
                        st.pos_offset = self.mtp.pos_offset();
                        st.pending_hiddens.clear();
                        st.pending_tokens.clear();
                    }
                    st.pending_hiddens.extend_from_slice(&st.last_hidden);
                    st.pending_tokens.push(last_tok);
                }
                drafts.push(Vec::new());
            }
        }
        // Leave the shared MTP cache clean so a subsequent prefix-cache
        // admission never accidentally snapshots another slot's KV tail.
        self.mtp.reset();
        self.batch_mtp_draft_s += t_draft.elapsed().as_secs_f64();

        let t_ver = Instant::now();
        let (outcomes, committed_hiddens) =
            self.trunk
                .batch_step_packed_verify_custom_drafts(slot_ids, last_tokens, drafts)?;
        self.batch_mtp_verify_s += t_ver.elapsed().as_secs_f64();

        for (&slot_u32, (outcome, hiddens)) in slot_ids
            .iter()
            .zip(outcomes.iter().zip(committed_hiddens.into_iter()))
        {
            let slot = slot_u32 as usize;
            let st = &mut self.batch_mtp_slots[slot];
            let reappend = outcome.accepted;
            let last_start = reappend * DECODER_FLAT_HIDDEN;
            st.last_hidden.clear();
            st.last_hidden
                .extend_from_slice(&hiddens[last_start..last_start + DECODER_FLAT_HIDDEN]);
            st.has_hidden = true;
            if reappend > 0 {
                st.pending_hiddens.extend_from_slice(&hiddens[..last_start]);
                st.pending_tokens
                    .extend_from_slice(&outcome.emitted[..reappend]);
            }
        }
        Ok(outcomes.into_iter().map(|o| o.emitted).collect())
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
                self.trunk
                    .prefill_batched_with_hidden_from(ids, hidden_from)?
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
            if crate::config::v17_trace_os() {
                eprintln!(
                    "IDXm spec prefill P={} trunk={:.1}ms mtp_seed={:.1}ms gpu={:.1}ms (rows {})",
                    ids.len(),
                    trunk_s * 1e3,
                    (trace_started.elapsed().as_secs_f64() - trunk_s) * 1e3,
                    seed_gpu.unwrap_or(0.0) * 1e3,
                    seeded
                );
                if crate::config::idxm_seed_fingerprint() {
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

    fn take_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.trunk.take_prefix_snapshot()
    }

    fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.trunk.take_full_prefix_snapshot()
    }

    fn prefix_snapshot_bytes(&self, snap: &dyn std::any::Any) -> usize {
        self.trunk.prefix_snapshot_bytes(snap)
    }

    fn prefix_snapshot_has_kv(&self, snap: &dyn std::any::Any) -> bool {
        self.trunk.prefix_snapshot_has_kv(snap)
    }

    fn ensure_batch_pool(&mut self, num_slots: usize, cap_tokens: usize) -> Result<bool> {
        self.trunk.ensure_batch_pool(num_slots, cap_tokens)
    }

    fn batch_import_snapshot(&mut self, slot: usize, snap: &dyn std::any::Any) -> Result<()> {
        self.trunk.batch_import_snapshot(slot, snap)
    }

    fn batch_pool_cap_tokens(&self) -> Option<usize> {
        self.trunk.batch_pool_cap_tokens()
    }

    fn batch_pool_num_slots(&self) -> Option<usize> {
        self.trunk.batch_pool_num_slots()
    }

    fn batch_release_slot(&mut self, slot: usize) {
        self.trunk.batch_release_slot(slot);
    }

    fn batch_export_snapshot(&self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        self.trunk.batch_export_snapshot(slot)
    }

    fn batch_step_logits(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.trunk.batch_step_logits(slot_ids, token_ids)
    }

    fn batch_step_argmax(&mut self, slot_ids: &[u32], token_ids: &[u32]) -> Result<Vec<u32>> {
        self.trunk.batch_step_argmax(slot_ids, token_ids)
    }

    fn batch_step_spec_verify(
        &mut self,
        slot_ids: &[u32],
        last_tokens: &[u32],
        max_depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        if crate::batch_spec::batch_mtp_enabled() {
            return self.batch_step_spec_verify_mtp(slot_ids, last_tokens, max_depth);
        }
        self.trunk
            .batch_step_spec_verify(slot_ids, last_tokens, max_depth)
    }

    fn batch_reset_spec_slot(&mut self, slot: usize, prompt_tokens: &[u32]) {
        self.trunk.batch_reset_spec_slot(slot, prompt_tokens);
        if crate::batch_spec::batch_mtp_enabled() {
            let hidden = self.trunk.last_pre_mixer_hidden().to_vec();
            self.seed_batch_mtp_slot(slot, &hidden);
        }
    }

    fn batch_spec_stats_summary(&mut self) -> Option<String> {
        let mut s = self.trunk.batch_spec_stats_summary()?;
        if self.batch_mtp_draft_s > 0.0 || self.batch_mtp_verify_s > 0.0 {
            s.push_str(&format!(
                " draft_ms={:.1} verify_ms={:.1}",
                self.batch_mtp_draft_s * 1e3,
                self.batch_mtp_verify_s * 1e3
            ));
            self.batch_mtp_draft_s = 0.0;
            self.batch_mtp_verify_s = 0.0;
        }
        Some(s)
    }

    fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        model::engine_api::LmEngine::restore_prefix_snapshot(&mut self.trunk, snap)?;
        // align spec-side state to a post-prefill trunk snapshot
        let _ = self.drain_next_draft();
        self.mtp.reset();
        self.pending_mtp_hiddens.clear();
        self.pending_mtp_tokens.clear();
        self.last_trunk_hidden.clear();
        self.last_trunk_hidden
            .extend_from_slice(self.trunk.last_pre_mixer_hidden());
        Ok(())
    }

    fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        // keep MTP pending aligned: continuation means extending same prompt prefix
        self.flush_pending_mtp_history()?;
        let logits = self.trunk.prefill_continue(ids)?;
        self.last_trunk_hidden.clear();
        self.last_trunk_hidden
            .extend_from_slice(self.trunk.last_pre_mixer_hidden());
        // Rebuild MTP seed for the full (prefix+delta) prompt context by re-seeding from trunk state:
        // easiest safe approach: reset mtp and reseed from last trunk hidden only.
        // For now, reset MTP window to avoid stale seed.
        if self.history_policy == MtpHistoryPolicy::Committed && self.depth > 0 {
            self.mtp.reset();
            self.pending_mtp_hiddens.clear();
            self.pending_mtp_tokens.clear();
        }
        Ok(logits)
    }

    fn prefill_vision(
        &mut self,
        ids: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        self.log_stats_if_enabled();
        self.drain_next_draft()?;
        self.mtp.reset();
        self.pending_mtp_hiddens.clear();
        self.pending_mtp_tokens.clear();
        self.last_trunk_hidden.clear();
        self.stats = SpecStats::default();
        self.trunk.prefill_vision(ids, image_token_id, image_embeds)
    }
}
