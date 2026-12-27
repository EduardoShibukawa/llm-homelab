//! Runtime de batch decode contínuo (admissão de slots, ondas de decode e drain).
//!
//! Camada: runtime interno do crate `server` (consumido exclusivamente por `engine_thread`).
//! Dependências permitidas: `anyhow`, `gpu::batch_spec`, `model::sampler`,
//! `crate::detok`, `crate::prefix_cache`, tipos internos de `crate::engine_thread`.
//! Testes: coberto pelos testes do servidor e `cargo test --release -p server --lib`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

use anyhow::{Result, anyhow};
use model::sampler::Sampler;

use crate::detok::IncrementalDetok;
use crate::engine_thread::{
    EngineEvent, EngineJob, EngineSlot, FinishReason, GenerationOutput, emit_token, run_job,
};
use crate::prefix_cache::{
    MIN_SYSTEM_CHECKPOINT_TOKENS, PrefixCache, PrefixCachePolicy, PrefixCacheSlot,
    capture_lm_snapshot, capture_spec_snapshot, choose_checkpoint_len, prefill_with_cache,
    restore_cached_prefix, try_spec_prefix_cache_hit,
};

pub(crate) const MAX_BATCH_SLOTS: usize = 8;

/// Chunked-prefill admission budget for interleaved multi-agent serving.
/// `chunk_tokens == 0` preserves the existing single-shot blocking admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillBudget {
    pub chunk_tokens: usize,
}

impl PrefillBudget {
    /// Reads `LLMH_BATCH_PREFILL_CHUNK`; unset, `0` or invalid -> blocking (`0`).
    pub(crate) fn from_env() -> Self {
        Self::parse(std::env::var("LLMH_BATCH_PREFILL_CHUNK").ok().as_deref())
    }

    /// `0` or invalid -> `0` (blocking/legacy); valid non-zero clamped to [64, 2048].
    pub(crate) fn parse(raw: Option<&str>) -> Self {
        let chunk = match raw.map(str::trim) {
            Some(s) if !s.is_empty() => match s.parse::<usize>() {
                Ok(0) | Err(_) => 0,
                Ok(n) => n.clamp(64, 2048),
            },
            _ => 0,
        };
        Self {
            chunk_tokens: chunk,
        }
    }

    pub(crate) fn is_interleaved(self) -> bool {
        self.chunk_tokens > 0
    }

    pub(crate) fn next_chunk(self, remaining_tokens: usize) -> usize {
        if self.chunk_tokens == 0 {
            remaining_tokens
        } else {
            remaining_tokens.min(self.chunk_tokens)
        }
    }
}

/// Decode-wave steps between chunk advances of an interleaved admission
/// (`LLMH_BATCH_ADMISSION_STRIDE`, default 4, clamped to [1, 64]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AdmissionScheduler {
    stride: usize,
    steps_since_chunk: usize,
}

impl AdmissionScheduler {
    pub(crate) fn new(stride: usize) -> Self {
        Self {
            stride: stride.clamp(1, 64),
            steps_since_chunk: 0,
        }
    }

    /// `None` when the budget is blocking (`chunk_tokens == 0`): the wave
    /// keeps the legacy single-shot blocking admission path.
    pub(crate) fn from_budget(budget: PrefillBudget) -> Option<Self> {
        budget
            .is_interleaved()
            .then(|| Self::new(admission_stride()))
    }

    /// Call once per completed decode wave step; returns `true` every
    /// `stride`-th step (the step that advances one prefill chunk).
    pub(crate) fn on_decode_step(&mut self) -> bool {
        self.steps_since_chunk += 1;
        if self.steps_since_chunk >= self.stride {
            self.steps_since_chunk = 0;
            true
        } else {
            false
        }
    }
}

fn admission_stride() -> usize {
    std::env::var("LLMH_BATCH_ADMISSION_STRIDE")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(4)
        .clamp(1, 64)
}

/// Pure chunk slicing for one pending admission (GPU-free, unit-testable).
/// `chunk_tokens == 0` yields the whole prompt in a single slice (legacy
/// blocking behaviour); otherwise the next `chunk_tokens`-sized window.
fn next_prefill_slice(
    budget: PrefillBudget,
    prompt_len: usize,
    prefilled: usize,
) -> Option<(usize, usize)> {
    if prefilled >= prompt_len {
        return None;
    }
    let end = prefilled + budget.next_chunk(prompt_len - prefilled);
    Some((prefilled, end))
}

fn p95_ms(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return -1.0;
    }
    let mut sorted: Vec<f64> = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    // ceil(0.95 * n) - 1, integer-safe.
    let idx = ((sorted.len() * 95 + 99) / 100)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

pub(crate) fn prefill_adaptive_chunk_enabled() -> bool {
    matches!(
        std::env::var("LLMH_PREFILL_ADAPTIVE_CHUNK")
            .as_deref()
            .map(str::trim),
        Ok("1") | Ok("true") | Ok("on")
    )
}

/// Adaptive chunk-size controller (`LLMH_PREFILL_ADAPTIVE_CHUNK=1`, LH-I001-S05).
/// When no slot is decoding, lets pending prompts prefill in full (up to any
/// checkpoint). While slots decode, bounds each chunk so decode step time stays
/// under `target_step_ms` (100 ms per S05 Q2).
#[derive(Debug, Clone)]
pub(crate) struct AdaptiveChunkController {
    enabled: bool,
    base_chunk: usize,
    target_step_ms: f64,
    ms_per_token_ema: Option<f64>,
}

impl AdaptiveChunkController {
    const TARGET_STEP_MS: f64 = 100.0;
    const MIN_CHUNK: usize = 64;
    const MAX_CHUNK: usize = 2048;

    fn new(enabled: bool, base_chunk: usize) -> Self {
        Self {
            enabled,
            base_chunk,
            target_step_ms: Self::TARGET_STEP_MS,
            ms_per_token_ema: None,
        }
    }

    fn observe_chunk(&mut self, tokens: usize, elapsed_ms: f64) {
        if tokens < 16 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let sample = elapsed_ms / tokens as f64;
        self.ms_per_token_ema = Some(match self.ms_per_token_ema {
            Some(prev) => 0.5 * prev + 0.5 * sample,
            None => sample,
        });
    }

    fn budget_for(
        &self,
        active_slots: usize,
        _remaining_tokens: usize,
        decode_step_ms: f64,
    ) -> PrefillBudget {
        if !self.enabled {
            return PrefillBudget {
                chunk_tokens: self.base_chunk,
            };
        }
        if active_slots == 0 {
            return PrefillBudget { chunk_tokens: 0 };
        }
        let avail_ms = (self.target_step_ms - decode_step_ms.max(0.0)).max(10.0);
        let chunk_tokens = if let Some(mpt) = self.ms_per_token_ema {
            let raw = (avail_ms / mpt.max(1e-6)) as usize;
            let aligned = (raw / 64) * 64;
            aligned.clamp(Self::MIN_CHUNK, Self::MAX_CHUNK)
        } else {
            self.base_chunk.clamp(Self::MIN_CHUNK, Self::MAX_CHUNK)
        };
        PrefillBudget { chunk_tokens }
    }
}

/// Per-wave prefill telemetry (LH-I001-S05 AC-2): tracks prefill throughput
/// per admission mode, estimated decode steps lost during active decode, and
/// time-to-first-token per admitted slot.
#[derive(Debug, Default)]
pub(crate) struct WavePrefillTracker {
    blocking_tokens: usize,
    blocking_ms: f64,
    interleaved_tokens: usize,
    interleaved_ms: f64,
    prefill_pause_ms_during_decode: f64,
    prefill_pauses_during_decode: u64,
    first_token_ms_by_slot: Vec<(u32, f64)>,
}

impl WavePrefillTracker {
    fn record_blocking(&mut self, tokens: usize, ms: f64, during_decode: bool) {
        if ms.is_finite() && ms > 0.0 {
            self.blocking_tokens = self.blocking_tokens.saturating_add(tokens);
            self.blocking_ms += ms;
            if during_decode {
                self.prefill_pause_ms_during_decode += ms;
                self.prefill_pauses_during_decode += 1;
            }
        }
    }

    fn record_interleaved_chunk(&mut self, tokens: usize, ms: f64, during_decode: bool) {
        if ms.is_finite() && ms > 0.0 {
            self.interleaved_tokens = self.interleaved_tokens.saturating_add(tokens);
            self.interleaved_ms += ms;
            if during_decode {
                self.prefill_pause_ms_during_decode += ms;
                self.prefill_pauses_during_decode += 1;
            }
        }
    }

    fn record_first_token(&mut self, slot: u32, first_token_ms: f64) {
        if first_token_ms.is_finite() && first_token_ms >= 0.0 {
            self.first_token_ms_by_slot.push((slot, first_token_ms));
        }
    }

    fn rate(tokens: usize, ms: f64) -> Option<f64> {
        (tokens > 0 && ms > 0.0).then(|| tokens as f64 / (ms / 1000.0))
    }

    fn blocking_tok_s(&self) -> Option<f64> {
        Self::rate(self.blocking_tokens, self.blocking_ms)
    }

    fn interleaved_tok_s(&self) -> Option<f64> {
        Self::rate(self.interleaved_tokens, self.interleaved_ms)
    }

    fn total_tok_s(&self) -> Option<f64> {
        Self::rate(
            self.blocking_tokens.saturating_add(self.interleaved_tokens),
            self.blocking_ms + self.interleaved_ms,
        )
    }

    fn lost_decode_steps(&self, step_times_ms: &[f64]) -> u64 {
        if self.prefill_pause_ms_during_decode <= 0.0 {
            return 0;
        }
        if !step_times_ms.is_empty() {
            let avg_step = step_times_ms.iter().sum::<f64>() / step_times_ms.len() as f64;
            if avg_step > 0.0 {
                return ((self.prefill_pause_ms_during_decode / avg_step).round() as u64).max(1);
            }
        }
        self.prefill_pauses_during_decode
    }

    fn first_token_entries(&self) -> Vec<crate::metrics::SlotFirstToken> {
        self.first_token_ms_by_slot
            .iter()
            .map(|&(slot, first_token_ms)| crate::metrics::SlotFirstToken {
                slot,
                first_token_ms,
            })
            .collect()
    }

    fn format_summary(&self, step_times_ms: &[f64]) -> String {
        let fmt_opt = |v: Option<f64>| match v {
            Some(x) => format!("{x:.1}"),
            None => "na".to_string(),
        };
        let slots = self
            .first_token_ms_by_slot
            .iter()
            .map(|(s, ms)| format!("{s}:{ms:.1}"))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "blocking_prefill_tok_s={} interleaved_prefill_tok_s={} prefill_tok_s={} lost_decode_steps={} first_tok_ms=[{slots}]",
            fmt_opt(self.blocking_tok_s()),
            fmt_opt(self.interleaved_tok_s()),
            fmt_opt(self.total_tok_s()),
            self.lost_decode_steps(step_times_ms),
        )
    }
}

/// A text job waiting for chunked (interleaved) admission. Holds a slot
/// reserved from the free pool while its prompt prefill advances one chunk
/// per `stride` decode steps instead of blocking the wave.
pub(crate) struct PendingAdmission {
    slot: u32,
    job: Option<EngineJob>,
    prefilled: usize,
    last_chunk_prefilled: usize,
    last_chunk_prefill_ms: f64,
    arrived: Instant,
    /// `LLMH_PREFIX_CACHE_CHUNKED_STORE` (on unless `0`).
    store_prefix: bool,
    /// What this admission stores, decided on its first step.
    store: Option<StorePlan>,
}

/// What a chunked admission stores, so the cache gets what the blocking path
/// would have stored.
#[derive(Clone, Copy)]
struct StorePlan {
    /// A cached prefix was restored, so earlier entries stay valid.
    extended: bool,
    /// Cold prefill: a chunk ends here and the prefix is stored.
    checkpoint: Option<usize>,
}

fn chunked_store_enabled(raw: Option<&str>) -> bool {
    raw.map(str::trim) != Some("0")
}

impl PendingAdmission {
    fn new(slot: u32, job: EngineJob) -> Self {
        Self {
            slot,
            job: Some(job),
            prefilled: 0,
            last_chunk_prefilled: 0,
            last_chunk_prefill_ms: 0.0,
            arrived: Instant::now(),
            store_prefix: chunked_store_enabled(
                std::env::var("LLMH_PREFIX_CACHE_CHUNKED_STORE")
                    .ok()
                    .as_deref(),
            ),
            store: None,
        }
    }

    fn is_complete(&self) -> bool {
        self.job
            .as_ref()
            .is_none_or(|job| self.prefilled >= job.request.prompt_ids.len())
    }

    /// Prompt tokens still to prefill (0 once the job was taken).
    fn remaining(&self) -> usize {
        self.job
            .as_ref()
            .map_or(0, |job| job.request.prompt_ids.len())
            .saturating_sub(self.prefilled)
    }
}

/// SRPT admission (E3): index of the pending admission with the fewest prompt
/// tokens left to prefill. Ties keep arrival order; an empty queue gives 0.
/// A started admission goes first until it ends: the pending ones share the
/// trunk, so switching halfway would continue on another prompt's KV.
fn srpt_pending_index(pending: &VecDeque<PendingAdmission>) -> usize {
    pending
        .iter()
        .enumerate()
        .min_by_key(|(_, p)| (p.prefilled == 0 || p.is_complete(), p.remaining()))
        .map_or(0, |(i, _)| i)
}

/// Result of advancing one chunk of a [`PendingAdmission`].
pub(crate) enum PendingAdvance {
    /// Chunk applied; the job is still mid-prefill.
    Partial,
    /// Prefill finished; ready for snapshot import + first-token sampling.
    Complete(CompletedAdmission),
}

pub(crate) struct CompletedAdmission {
    slot: u32,
    job: EngineJob,
    logits: Vec<f32>,
    arrived: Instant,
}

/// Applies the next prefill chunk of `pending` on the trunk (first chunk
/// resets via `prefill`, later chunks extend via `prefill_continue`). The
/// trunk KV is independent from the batch decode pool, so this runs between
/// decode steps without corrupting in-flight slots. Returns
/// [`PendingAdvance::Complete`] once the whole prompt is prefilled.
///
/// On the first step the longest cached prefix is restored (no prefill); the
/// chunks then cover only the remaining delta, so a hit never prefills a
/// token twice and a miss never blocks on a whole-prompt prefill. Speculative
/// MTP history is re-seeded by `prefill_continue` and rebuilt during decode.
fn advance_pending_admission(
    engine: &mut EngineSlot,
    pending: &mut PendingAdmission,
    budget: PrefillBudget,
    prefix_cache: &mut PrefixCache,
) -> Result<PendingAdvance> {
    pending.last_chunk_prefilled = 0;
    pending.last_chunk_prefill_ms = 0.0;
    let prompt_len = pending
        .job
        .as_ref()
        .ok_or_else(|| anyhow!("advance_pending_admission: job already taken"))?
        .request
        .prompt_ids
        .len();

    // E2: on the first step, restore the longest cached prefix (restore only,
    // no prefill) and prefill just the remaining delta in chunks below.
    if pending.prefilled == 0 {
        let prompt_ids = pending
            .job
            .as_ref()
            .map(|job| job.request.prompt_ids.clone())
            .unwrap_or_default();
        let hit = match engine {
            EngineSlot::Plain(lm) => {
                restore_cached_prefix(&prompt_ids, prefix_cache, &mut |snap| {
                    lm.restore_prefix_snapshot(snap)
                })
            }
            EngineSlot::Spec(spec) => {
                // The speculative path keeps Exact-policy semantics (RX2b).
                if prefix_cache.policy() == PrefixCachePolicy::Exact {
                    restore_cached_prefix(&prompt_ids, prefix_cache, &mut |snap| {
                        spec.spec_restore_prefix_snapshot(snap)
                    })
                } else {
                    Ok(None)
                }
            }
        };
        let extended = matches!(hit, Ok(Some(_)));
        if pending.store_prefix {
            let policy = prefix_cache.policy();
            let full = prefix_cache.use_full_snapshots();
            let explicit = pending
                .job
                .as_ref()
                .and_then(|job| job.request.prefix_checkpoint_len);
            // Plain stores under any policy but `Off`; speculative only under
            // `Exact`, as `admit_batch_slot` does.
            let checkpoint = match engine {
                EngineSlot::Plain(_) if policy != PrefixCachePolicy::Off => {
                    Some(choose_checkpoint_len(&prompt_ids, explicit, prefix_cache))
                }
                EngineSlot::Spec(_) if policy == PrefixCachePolicy::Exact => Some(
                    explicit.filter(|cp| (MIN_SYSTEM_CHECKPOINT_TOKENS..prompt_len).contains(cp)),
                ),
                _ => None,
            };
            pending.store = checkpoint.map(|cp| StorePlan {
                extended,
                checkpoint: cp.filter(|_| full && !extended),
            });
        }
        match hit {
            Ok(Some((logits, cached))) => {
                pending.prefilled = cached.min(prompt_len);
                if pending.is_complete() {
                    let Some(job) = pending.job.take() else {
                        return Ok(PendingAdvance::Partial);
                    };
                    return Ok(PendingAdvance::Complete(CompletedAdmission {
                        slot: pending.slot,
                        arrived: pending.arrived,
                        job,
                        logits,
                    }));
                }
            }
            Ok(None) => {}
            // A failed restore may leave the trunk half-written; the chunked
            // path below starts with `prefill`, which resets it.
            Err(e) => eprintln!("batch_rt: prefix cache restore failed, prefilling cold: {e}"),
        }
    }

    let Some((start, end)) = next_prefill_slice(budget, prompt_len, pending.prefilled) else {
        return Ok(PendingAdvance::Partial);
    };
    let checkpoint = pending.store.and_then(|plan| plan.checkpoint);
    // A chunk ends at the checkpoint, so the snapshot holds exactly that prefix.
    let end = checkpoint
        .filter(|&cp| start < cp)
        .map_or(end, |cp| end.min(cp));
    let chunk = {
        let job = pending.job.as_ref().expect("checked above");
        &job.request.prompt_ids[start..end]
    };
    let prefill_t0 = Instant::now();
    let logits = if pending.prefilled == 0 {
        match engine {
            EngineSlot::Plain(lm) => lm.prefill(chunk)?,
            EngineSlot::Spec(spec) => spec.prefill(chunk)?,
        }
    } else {
        match engine {
            EngineSlot::Plain(lm) => lm.prefill_continue(chunk)?,
            EngineSlot::Spec(spec) => spec.prefill_continue(chunk)?,
        }
    };
    pending.last_chunk_prefill_ms = prefill_t0.elapsed().as_secs_f64() * 1000.0;
    pending.prefilled = end;
    pending.last_chunk_prefilled = end.saturating_sub(start);
    if checkpoint == Some(end)
        && let Some(job) = pending.job.as_ref()
    {
        let prefix = &job.request.prompt_ids[..end];
        store_admitted_prefix(engine, prefix, &logits, prefix_cache, false, true);
    }
    if !pending.is_complete() {
        return Ok(PendingAdvance::Partial);
    }
    if let Some(plan) = pending.store
        && let Some(job) = pending.job.as_ref()
    {
        let prompt = &job.request.prompt_ids;
        store_admitted_prefix(engine, prompt, &logits, prefix_cache, plan.extended, false);
    }
    let Some(job) = pending.job.take() else {
        return Ok(PendingAdvance::Partial);
    };
    Ok(PendingAdvance::Complete(CompletedAdmission {
        slot: pending.slot,
        arrived: pending.arrived,
        job,
        logits,
    }))
}

/// Snapshots the trunk and caches it as `prompt_ids`. `extended` keeps the
/// restored prefix's entry; `require_kv` skips snapshots without KV bytes.
fn store_admitted_prefix(
    engine: &EngineSlot,
    prompt_ids: &[u32],
    logits: &[f32],
    prefix_cache: &mut PrefixCache,
    extended: bool,
    require_kv: bool,
) {
    let captured = match engine {
        EngineSlot::Plain(lm) => capture_lm_snapshot(&**lm, prefix_cache),
        EngineSlot::Spec(spec) => capture_spec_snapshot(&**spec, prefix_cache),
    };
    let Some((snapshot, byte_size, has_kv)) = captured else {
        return;
    };
    if require_kv && !has_kv {
        return;
    }
    let entry = PrefixCacheSlot {
        prompt_ids: prompt_ids.to_vec(),
        logits: logits.to_vec(),
        snapshot,
        byte_size,
        has_kv,
        last_used: 0,
    };
    if extended {
        prefix_cache.store_checkpoint(entry);
    } else {
        prefix_cache.store_after_reset(entry);
    }
    eprintln!(
        "ttft_prof: prefix_cache=store_chunked prefix_tokens={} slots={}",
        prompt_ids.len(),
        prefix_cache.slots.len()
    );
}

fn log_admit_telemetry(
    mode: &str,
    slot: u32,
    prompt_tokens: usize,
    arrived: Instant,
    step_times: &[f64],
) {
    eprintln!(
        "batch_rt: admit ttft_admit_ms={:.1} tpot_p95_ms={:.1} prompt_tokens={} slot={} mode={}",
        arrived.elapsed().as_secs_f64() * 1000.0,
        p95_ms(step_times),
        prompt_tokens,
        slot,
        mode
    );
}

pub(crate) fn batch_decode_enabled() -> bool {
    matches!(
        std::env::var("LLMH_BATCH_DECODE").as_deref().map(str::trim),
        Ok("1") | Ok("true") | Ok("on")
    )
}

pub(crate) fn batch_drain_spec_enabled() -> bool {
    !matches!(
        std::env::var("LLMH_BATCH_DRAIN_SPEC")
            .as_deref()
            .map(str::trim),
        Ok("0") | Ok("false") | Ok("off")
    )
}

/// Optional arrival coalesce window (ms) before falling back to single-job
/// execution when `jobs.len() == 1` (`LLMH_BATCH_COALESCE_MS`).
/// Default `0` (disabled); valid non-zero values are clamped to `1..=500`.
pub(crate) fn parse_batch_coalesce_ms(raw: Option<&str>) -> u64 {
    match raw.map(str::trim) {
        Some(s) if !s.is_empty() => match s.parse::<u64>() {
            Ok(0) | Err(_) => 0,
            Ok(ms) => ms.clamp(1, 500),
        },
        _ => 0,
    }
}

pub(crate) fn batch_coalesce_ms() -> u64 {
    parse_batch_coalesce_ms(std::env::var("LLMH_BATCH_COALESCE_MS").ok().as_deref())
}

pub(crate) fn parse_batch_spec_depth(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse::<usize>().map(|n| n.clamp(1, 4)).unwrap_or(3),
        _ => 3,
    }
}

pub(crate) fn batch_spec_depth() -> usize {
    parse_batch_spec_depth(std::env::var("LLMH_BATCH_SPEC_DEPTH").ok().as_deref())
}

/// Effective concurrency cap for a batch wave and requested `BatchSlotPool`
/// slot count. Reads `LLMH_MAX_BATCH_SLOTS` (default `MAX_BATCH_SLOTS`,
/// clamped to [1, `MAX_BATCH_SLOTS`]). Lowering it reduces both wave admission
/// concurrency and the reserved KV backing pages for large prompts.
pub(crate) fn max_batch_slots() -> usize {
    parse_max_batch_slots(std::env::var("LLMH_MAX_BATCH_SLOTS").ok().as_deref())
}

pub(crate) fn parse_max_batch_slots(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, MAX_BATCH_SLOTS))
        .unwrap_or(MAX_BATCH_SLOTS)
}

/// Caps suportados pelo kernel+pool HOJE. Fonte de verdade: QSA_MAX_KEYS.
pub(crate) fn supported_batch_caps() -> &'static [usize] {
    gpu::batch_engine::BatchSlotPool::supported_caps()
}

/// Resolved batch cap config (requested vs effective).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BatchCapConfig {
    pub requested: usize,
    pub effective: usize,
    pub clamped: bool,
}

/// Pure cap resolution (no env, no metrics). Used by tests and by `resolve_batch_cap()`.
pub(crate) fn resolve_batch_cap_from(requested_raw: Option<usize>) -> BatchCapConfig {
    let requested = requested_raw.filter(|&n| n > 0).unwrap_or(2048);
    let supported = supported_batch_caps();
    let effective = if supported.contains(&requested) {
        requested
    } else {
        // Clamp to largest supported <= requested; if none, keep safe default 2048.
        supported
            .iter()
            .copied()
            .filter(|&c| c <= requested)
            .max()
            .or_else(|| supported.iter().copied().min())
            .unwrap_or(2048)
    };
    let clamped = effective != requested;
    BatchCapConfig {
        requested,
        effective,
        clamped,
    }
}

/// Resolve `LLMH_BATCH_CAP` contra a matriz de caps suportados (kernel+pool).
/// Aceita apenas caps suportados; cap inválido/não suportado => clamp para o
/// maior cap suportado (default 2048) com log estruturado + métrica.
/// Budget de memória é validado antes de criar o pool (BatchSlotPool::new);
/// se o budget rejeitar o cap efetivo, o init do batch falha e o server cai
/// para fila (sem pool instanciado), o que é reportado no log de init.
pub(crate) fn resolve_batch_cap() -> BatchCapConfig {
    let requested = std::env::var("LLMH_BATCH_CAP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    let cfg = resolve_batch_cap_from(requested);
    if cfg.clamped {
        eprintln!(
            "batch_rt: cap_clamped requested={} effective={} supported_caps={:?} reason=unsupported_cap",
            cfg.requested,
            cfg.effective,
            supported_batch_caps()
        );
    }
    crate::metrics::RuntimeMetrics::global().record_cap_config(
        cfg.requested,
        cfg.effective,
        cfg.clamped,
    );
    cfg
}

pub(crate) struct ActiveBatchSlot {
    slot: u32,
    job: EngineJob,
    sampler: Sampler,
    detok: IncrementalDetok,
    generated_ids: Vec<u32>,
    last_token: u32,
    greedy: bool,
    finish_reason: FinishReason,
    done: bool,
    cached_tokens: usize,
    prompt_us: u64,
    decode_started: Instant,
}

/// Outcome of a batch-slot admission attempt.
///
/// `RanLegacy` exists because over-cap jobs (prompt + max_tokens above
/// `LLMH_BATCH_CAP`) and vision jobs are executed synchronously through the
/// legacy single-job path (`run_job`) instead of the batch pool. Counting
/// them separately keeps `admitted`/`batch_toks` honest about what the batch
/// decode path actually did, while still making the work visible in wave
/// accounting.
pub(crate) enum AdmitOutcome {
    /// Slot admitted into the batch pool, ready to decode.
    Admitted(ActiveBatchSlot),
    /// Job ran through the legacy single-job path; payload is the
    /// completion-token count that path produced.
    RanLegacy(usize),
    /// Admission failed (prefill/snapshot/sampler error); the error event
    /// was already sent to the job.
    Failed,
}

fn over_cap_error_json(prompt_tokens: usize, max_tokens: usize, batch_cap: usize) -> String {
    let needed = prompt_tokens + max_tokens;
    let caps: Vec<usize> = supported_batch_caps().to_vec();
    format!(
        "__BATCH_ERR__:{}",
        serde_json::json!({
            "status": 400,
            "type": "invalid_request_error",
            "code": "context_cap_exceeded",
            "message": over_cap_message(prompt_tokens, needed, batch_cap),
            "cap_effective": batch_cap,
            "needed": needed,
            "supported_caps": caps,
        })
    )
}

/// Says which part is too big: the prompt by itself, or the prompt with the reply asked for.
fn over_cap_message(prompt_tokens: usize, needed: usize, batch_cap: usize) -> String {
    let what = if prompt_tokens > batch_cap {
        format!("the prompt alone ({prompt_tokens} tokens)")
    } else {
        format!("prompt+max_tokens ({needed})")
    };
    format!(
        "{what} exceeds effective batch cap ({batch_cap}); request is not runnable on the current batch kernel/pool"
    )
}

fn admission_backpressure_error_json(reason: &str, retry_after_s: u64) -> String {
    format!(
        "__BATCH_ERR__:{}",
        serde_json::json!({
            "status": 429,
            "type": "server_busy",
            "code": "admission_backpressure",
            "message": format!("batch admission backpressure ({reason}); retry later"),
            "retry_after_s": retry_after_s,
        })
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CapDecision {
    Ok,
    Clamped { available: usize },
    RejectedPromptTooLarge,
    RejectedBudgetTooSmall { available: usize, min_gen: usize },
}

pub(crate) fn min_gen_tokens() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLMH_MIN_GEN_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2048)
    })
}

fn budget_too_small_error_json(
    prompt_tokens: usize,
    requested: usize,
    batch_cap: usize,
    available: usize,
    min_gen: usize,
) -> String {
    format!(
        "__BATCH_ERR__:{}",
        serde_json::json!({
            "status": 400,
            "type": "invalid_request_error",
            "code": "context_budget_too_small",
            "message": format!(
                "prompt fits cap but remaining generation budget is too small (available={}, min_gen={}, requested={})",
                available, min_gen, requested
            ),
            "prompt_tokens": prompt_tokens,
            "cap": batch_cap,
            "available": available,
            "min_gen": min_gen,
            "requested_max_tokens": requested,
        })
    )
}

/// Single source of truth for prompt/cap admission.
/// - prompt >= cap => reject (prompt too large)
/// - prompt fits but remaining < min(requested, min_gen) => reject (budget too small)
/// - prompt fits but requested > remaining => clamp to remaining (explicit length)
pub(crate) fn reject_or_clamp_for_cap(job: &mut EngineJob, batch_cap: usize) -> CapDecision {
    let prompt_tokens = job.request.prompt_ids.len();
    if prompt_tokens >= batch_cap {
        let _ = job
            .events
            .blocking_send(EngineEvent::Error(over_cap_error_json(
                prompt_tokens,
                job.request.max_tokens,
                batch_cap,
            )));
        crate::metrics::RuntimeMetrics::global().record_reject_over_cap();
        return CapDecision::RejectedPromptTooLarge;
    }
    let available = batch_cap.saturating_sub(prompt_tokens);
    let min_gen = min_gen_tokens().min(job.request.max_tokens).max(1);
    if available < min_gen {
        let _ = job
            .events
            .blocking_send(EngineEvent::Error(budget_too_small_error_json(
                prompt_tokens,
                job.request.max_tokens,
                batch_cap,
                available,
                min_gen,
            )));
        crate::metrics::RuntimeMetrics::global().record_reject_budget_too_small();
        return CapDecision::RejectedBudgetTooSmall { available, min_gen };
    }
    if job.request.max_tokens > available {
        eprintln!(
            "batch_rt: clamp_max_tokens prompt_tokens={} requested_max_tokens={} clamped_to={} cap={}",
            prompt_tokens, job.request.max_tokens, available, batch_cap
        );
        job.request.max_tokens = available;
        return CapDecision::Clamped { available };
    }
    CapDecision::Ok
}

fn is_vision_job(job: &EngineJob) -> bool {
    job.request.vision.is_some()
}

pub(crate) fn admit_batch_slot(
    engine: &mut EngineSlot,
    slot: u32,
    mut job: EngineJob,
    prefix_cache: &mut PrefixCache,
    batch_cap: usize,
) -> AdmitOutcome {
    let clamped = match reject_or_clamp_for_cap(&mut job, batch_cap) {
        CapDecision::RejectedPromptTooLarge | CapDecision::RejectedBudgetTooSmall { .. } => {
            return AdmitOutcome::Failed;
        }
        CapDecision::Clamped { .. } => true,
        CapDecision::Ok => false,
    };
    if clamped {
        crate::metrics::RuntimeMetrics::global().record_max_tokens_clamped();
    }
    if is_vision_job(&job) {
        // Vision não entra no pool de batch; caminho explícito separado.
        crate::metrics::RuntimeMetrics::global().record_legacy_fallback_vision();
        let tokens = run_job(engine, job, prefix_cache);
        return AdmitOutcome::RanLegacy(tokens);
    }
    let admit_started = Instant::now();
    let logits_res = match engine {
        EngineSlot::Plain(lm) => prefill_with_cache(
            &mut **lm,
            &job.request.prompt_ids,
            job.request.prefix_checkpoint_len,
            job.request.history_checkpoint_len,
            prefix_cache,
        ),
        EngineSlot::Spec(spec) => {
            let policy = PrefixCachePolicy::from_env();
            match try_spec_prefix_cache_hit(
                &mut **spec,
                &job.request.prompt_ids,
                job.request.history_checkpoint_len,
                prefix_cache,
                policy,
            ) {
                Ok(Some((l, cached_tokens))) => Ok((l, cached_tokens)),
                Ok(None) => {
                    spec.reset();
                    let t0 = std::time::Instant::now();
                    let l = if policy == PrefixCachePolicy::Exact
                        && prefix_cache.use_full_snapshots()
                        && let Some(cp_len) = choose_checkpoint_len(
                            &job.request.prompt_ids,
                            job.request.prefix_checkpoint_len,
                            prefix_cache,
                        ) {
                        match spec.prefill(&job.request.prompt_ids[..cp_len]) {
                            Ok(sys_logits) => {
                                if let Some((snapshot, byte_size, has_kv)) =
                                    capture_spec_snapshot(&**spec, prefix_cache)
                                    && has_kv
                                {
                                    prefix_cache.store_after_reset(PrefixCacheSlot {
                                        prompt_ids: job.request.prompt_ids[..cp_len].to_vec(),
                                        logits: sys_logits,
                                        snapshot,
                                        byte_size,
                                        has_kv,
                                        last_used: 0,
                                    });
                                    eprintln!(
                                        "ttft_prof: prefix_cache=store_system prefix_tokens={cp_len} slots={} cache_mb={:.1}",
                                        prefix_cache.slots.len(),
                                        prefix_cache.total_bytes as f64 / (1024.0 * 1024.0)
                                    );
                                }
                                spec.spec_prefill_continue(&job.request.prompt_ids[cp_len..])
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        spec.prefill(&job.request.prompt_ids)
                    };
                    if let Ok(ref ok_l) = l {
                        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "ttft_prof: prefill_ms={:.2} prompt_tokens={}",
                            prefill_ms,
                            job.request.prompt_ids.len()
                        );
                        crate::metrics::RuntimeMetrics::global().record_prefill_ms(prefill_ms);
                        if policy == PrefixCachePolicy::Exact
                            && let Some((snapshot, byte_size, has_kv)) =
                                capture_spec_snapshot(&**spec, prefix_cache)
                        {
                            prefix_cache.store_after_reset(PrefixCacheSlot {
                                prompt_ids: job.request.prompt_ids.clone(),
                                logits: ok_l.clone(),
                                snapshot,
                                byte_size,
                                has_kv,
                                last_used: 0,
                            });
                        }
                    }
                    l.map(|l| (l, 0))
                }
                Err(e) => Err(e),
            }
        }
    };
    let (logits, cached_tokens) = match logits_res {
        Ok(v) => v,
        Err(e) => {
            let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
            return AdmitOutcome::Failed;
        }
    };
    match finalize_batch_admission(
        engine,
        slot,
        job,
        logits,
        cached_tokens,
        admit_started.elapsed().as_micros() as u64,
    ) {
        Some(slot_state) => {
            crate::metrics::RuntimeMetrics::global().record_admit_ok();
            AdmitOutcome::Admitted(slot_state)
        }
        None => AdmitOutcome::Failed,
    }
}

/// Post-prefill tail of admission shared by the blocking and the
/// interleaved (chunked) paths: snapshot import into the batch slot, spec
/// state re-seed, sampler/detok setup and first-token sampling.
fn finalize_batch_admission(
    engine: &mut EngineSlot,
    slot: u32,
    job: EngineJob,
    logits: Vec<f32>,
    cached_tokens: usize,
    prompt_us: u64,
) -> Option<ActiveBatchSlot> {
    let cached_tokens = cached_tokens.min(job.request.prompt_ids.len());
    let snap = match engine {
        EngineSlot::Plain(lm) => lm.take_full_prefix_snapshot(),
        EngineSlot::Spec(spec) => spec.spec_take_full_prefix_snapshot(),
    };
    let Some(snap) = snap else {
        let _ = job
            .events
            .blocking_send(EngineEvent::Error("missing full prefix snapshot".into()));
        return None;
    };
    if let Err(e) = engine.batch_import_snapshot(slot as usize, snap.as_ref()) {
        let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
        return None;
    }
    // Audit #2: re-seed the slot's speculative lookup state from the new
    // request's prompt so stale draft histories never carry over into the
    // first batch wave on a reused slot (no-op when the packed flag is off).
    engine.batch_reset_spec_slot(slot as usize, &job.request.prompt_ids);

    let prompt_usize: Vec<usize> = job
        .request
        .prompt_ids
        .iter()
        .map(|&id| id as usize)
        .collect();
    let mut sampler = match Sampler::new(job.request.sampler.clone(), &prompt_usize) {
        Ok(s) => s,
        Err(e) => {
            let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
            return None;
        }
    };
    let mut detok = IncrementalDetok::new();
    let mut generated_ids = Vec::with_capacity(job.request.max_tokens);
    let mut finish_reason = FinishReason::Length;
    let mut done = job.request.max_tokens == 0;
    let mut last_token = 0u32;

    if !done {
        match sampler.sample(&logits) {
            Ok(tok_usize) => {
                let tok = tok_usize as u32;
                last_token = tok;
                generated_ids.push(tok);
                if job.request.stop_token_ids.contains(&tok) {
                    finish_reason = FinishReason::Stop;
                    done = true;
                } else if emit_token(tok, &job.request, &mut detok, &job.events, None).is_err() {
                    done = true;
                } else if generated_ids.len() >= job.request.max_tokens {
                    done = true;
                }
            }
            Err(e) => {
                let _ = job.events.blocking_send(EngineEvent::Error(e.to_string()));
                return None;
            }
        }
    }

    let greedy = job.request.sampler.temperature <= 0.0;
    Some(ActiveBatchSlot {
        slot,
        job,
        sampler,
        detok,
        generated_ids,
        last_token,
        greedy,
        finish_reason,
        done,
        cached_tokens,
        prompt_us,
        decode_started: Instant::now(),
    })
}

/// Overflow handling decision for incoming requests when all batch slots are occupied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OverflowAction {
    Requeue,
    Reject429,
}

/// Queue overflow policy (LH-I001-S02 AC-7): never return 429 while the queue has room.
pub(crate) fn decide_overflow_action(queued: usize, max_queue: usize) -> OverflowAction {
    if max_queue > 0 && queued < max_queue {
        OverflowAction::Requeue
    } else {
        OverflowAction::Reject429
    }
}

/// True when an engine error signals paged KV page exhaustion.
pub(crate) fn is_page_shortage_error(msg: &str) -> bool {
    msg.contains("insufficient free pages") || msg.contains("out of physical pages")
}

/// Pick a preemption victim from `active`: the slot with the most remaining
/// generation work (ties broken by latest index). Never preempts the sole slot.
pub(crate) fn pick_preempt_victim(active: &[ActiveBatchSlot]) -> Option<usize> {
    if active.len() <= 1 {
        return None;
    }
    active
        .iter()
        .enumerate()
        .max_by_key(|(i, s)| {
            (
                s.job
                    .request
                    .max_tokens
                    .saturating_sub(s.generated_ids.len()),
                *i,
            )
        })
        .map(|(i, _)| i)
}

/// Turn a preempted active slot back into a resumable job keeping the same
/// client event stream open (no extra event, no 429).
pub(crate) fn build_resumed_job(mut victim: ActiveBatchSlot) -> EngineJob {
    let produced = victim.generated_ids.len();
    if produced > 0 {
        victim
            .job
            .request
            .prompt_ids
            .extend_from_slice(&victim.generated_ids);
        victim.job.request.max_tokens = victim.job.request.max_tokens.saturating_sub(produced);
    }
    victim.job
}

pub(crate) fn finish_batch_slot(s: ActiveBatchSlot) {
    let decode_us = s.decode_started.elapsed().as_micros() as u64;
    let _ = s
        .job
        .events
        .blocking_send(EngineEvent::Finished(GenerationOutput {
            prompt_tokens: s.job.request.prompt_ids.len(),
            completion_tokens: s.generated_ids.len(),
            generated_ids: s.generated_ids,
            finish_reason: s.finish_reason,
            cached_tokens: s.cached_tokens,
            prompt_us: s.prompt_us,
            decode_us,
        }));
}

pub(crate) fn run_batch_wave(
    engine: &mut EngineSlot,
    initial_jobs: Vec<EngineJob>,
    receiver: &mpsc::Receiver<EngineJob>,
    worker_queued: &Arc<AtomicUsize>,
    max_queue: usize,
    batch_cap: usize,
    batch_slots: usize,
    prefix_cache: &mut PrefixCache,
) {
    let budget = PrefillBudget::from_env();
    let adaptive_enabled = prefill_adaptive_chunk_enabled();
    let base_chunk = if budget.chunk_tokens > 0 {
        budget.chunk_tokens
    } else {
        256
    };
    let mut adaptive = AdaptiveChunkController::new(adaptive_enabled, base_chunk);
    let interleaved = budget.is_interleaved() || adaptive_enabled;
    let scheduler_budget = if adaptive_enabled && !budget.is_interleaved() {
        PrefillBudget {
            chunk_tokens: base_chunk,
        }
    } else {
        budget
    };
    let mut scheduler = AdmissionScheduler::from_budget(scheduler_budget);
    if interleaved {
        eprintln!(
            "batch_rt: prefill_budget={} adaptive={} interleaved admission enabled stride={} (IP2 chunked admission)",
            budget.chunk_tokens,
            adaptive_enabled,
            admission_stride()
        );
    }

    // Effective admission cap: min(env max_batch_slots, pool-provided slots).
    let max_slots = batch_slots.clamp(1, MAX_BATCH_SLOTS);
    let mut free_slots: Vec<u32> = (0..max_slots as u32).rev().collect();
    let mut active: Vec<ActiveBatchSlot> = Vec::with_capacity(max_slots);
    // Interleaved admissions waiting for their turn to advance a chunk.
    let mut pending: VecDeque<PendingAdmission> = VecDeque::new();
    // Preempted or overflowed jobs waiting at the head of admission (no 429 while room exists).
    let mut requeue_front: VecDeque<EngineJob> = VecDeque::new();
    let wave_started = std::time::Instant::now();
    let mut total_batch_steps = 0usize;
    let mut total_batch_toks = 0usize;
    // Per-step decode latencies (ms) feeding `tpot_p95_ms` admission telemetry.
    let mut step_times: Vec<f64> = Vec::new();
    // Wave 0-tok instrumentation (observation only — no behavior change):
    // total admission/prefill time and successfully admitted slot count, so
    // `wave_done` can tell prefill-only waves apart from decode stalls.
    let mut prefill_ms_total = 0f64;
    let mut prefill_tracker = WavePrefillTracker::default();
    let mut admitted_count = 0usize;
    // Off-batch decode accounting: jobs executed through the legacy single-job
    // path inside the wave (over-cap / vision) and tokens produced by the
    // single-slot drain. Tracked separately from `total_batch_steps`/
    // `total_batch_toks` so the wave reports the path that really ran
    // instead of looking like a 0-tok prefill-only wave.
    let mut legacy_jobs = 0usize;
    let mut legacy_toks = 0usize;
    let mut drain_steps = 0usize;
    let mut drain_toks = 0usize;
    let mut swap_block_reported = false;

    // Initial jobs predate the wave (no decode peers yet): keep the legacy
    // blocking admission so the wave always starts with a populated batch.
    // Jobs beyond the effective cap run through the legacy blocking path.
    for mut job in initial_jobs {
        if let Some(slot_id) = free_slots.pop() {
            let admit_t0 = Instant::now();
            let admitted = admit_batch_slot(engine, slot_id, job, prefix_cache, batch_cap);
            let admit_ms = admit_t0.elapsed().as_secs_f64() * 1000.0;
            prefill_ms_total += admit_ms;
            match admitted {
                AdmitOutcome::Admitted(slot_state) => {
                    let uncached = slot_state
                        .job
                        .request
                        .prompt_ids
                        .len()
                        .saturating_sub(slot_state.cached_tokens);
                    prefill_tracker.record_blocking(uncached, admit_ms, false);
                    prefill_tracker
                        .record_first_token(slot_id, wave_started.elapsed().as_secs_f64() * 1000.0);
                    admitted_count += 1;
                    if slot_state.done {
                        finish_batch_slot(slot_state);
                        free_slots.push(slot_id);
                    } else {
                        active.push(slot_state);
                    }
                }
                AdmitOutcome::RanLegacy(tokens) => {
                    legacy_jobs += 1;
                    legacy_toks += tokens;
                    free_slots.push(slot_id);
                }
                AdmitOutcome::Failed => {
                    free_slots.push(slot_id);
                }
            }
        } else {
            // No free slot: saturation/overflow. Never run_job serially for text.
            let cap_decision = reject_or_clamp_for_cap(&mut job, batch_cap);
            if matches!(
                cap_decision,
                CapDecision::RejectedPromptTooLarge | CapDecision::RejectedBudgetTooSmall { .. }
            ) {
                continue;
            }
            // NOTE: do not count clamp here; this request will be 429'd below.
            if job.request.vision.is_some() {
                // Vision: explicit separated path (within cap) — only when no batch slot.
                crate::metrics::RuntimeMetrics::global().record_legacy_fallback_vision();
                legacy_jobs += 1;
                legacy_toks += run_job(engine, job, prefix_cache);
                continue;
            }
            match decide_overflow_action(requeue_front.len(), max_queue) {
                OverflowAction::Requeue => {
                    requeue_front.push_back(job);
                }
                OverflowAction::Reject429 => {
                    let _ = job.events.blocking_send(EngineEvent::Error(
                        admission_backpressure_error_json("no_free_slot", 1),
                    ));
                    crate::metrics::RuntimeMetrics::global().record_reject_swap();
                }
            }
        }
    }

    eprintln!(
        "batch_rt: wave_start active={} interleaved={} max_slots={}",
        active.len(),
        interleaved,
        max_slots
    );
    crate::metrics::RuntimeMetrics::global().set_slots(
        active.len() as u64,
        free_slots.len() as u64,
        max_slots as u64,
    );

    while !active.is_empty() || !requeue_front.is_empty() || (interleaved && !pending.is_empty()) {
        crate::metrics::RuntimeMetrics::global().set_slots(
            active.len() as u64,
            free_slots.len() as u64,
            max_slots as u64,
        );
        crate::metrics::RuntimeMetrics::global()
            .set_queue_depth(worker_queued.load(Ordering::Relaxed) as u64);
        // E1/C: explicit preempt/retract under severe memory pressure (no silent OOM).
        let preempt_swap_mb = std::env::var("LLMH_PREEMPT_SWAP_MB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        let pressure_critical = crate::metrics::memory_pressure_level_now().unwrap_or(0) >= 4;
        let swap_over = preempt_swap_mb > 0.0
            && crate::metrics::swap_used_mb_now()
                .map(|u| u >= preempt_swap_mb)
                .unwrap_or(false);
        if (swap_over || (preempt_swap_mb > 0.0 && pressure_critical)) && active.len() > 1 {
            if let Some(victim) = active.pop() {
                let _ = victim.job.events.blocking_send(EngineEvent::Error(
                    admission_backpressure_error_json("preempt_memory_pressure", 2),
                ));
                crate::metrics::RuntimeMetrics::global().record_preempted();
                free_slots.push(victim.slot);
                continue;
            }
        }
        // Continuously admit waiting text jobs into any free slots.
        while !free_slots.is_empty() {
            // Admission backpressure (flag): avoid 0-tok waves / swap runaway.
            // LLMH_ADMIT_MAX_SWAP_MB=0 (default) disables.
            let admit_max_swap_mb = std::env::var("LLMH_ADMIT_MAX_SWAP_MB")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            if admit_max_swap_mb > 0.0 {
                if let Some(used) = crate::metrics::swap_used_mb_now() {
                    if used >= admit_max_swap_mb {
                        if !swap_block_reported {
                            swap_block_reported = true;
                        }
                        // Saturação transitória: rejeita explicitamente (sem run_job).
                        match receiver.try_recv() {
                            Ok(next) => {
                                if max_queue > 0 {
                                    worker_queued.fetch_sub(1, Ordering::AcqRel);
                                }
                                crate::metrics::RuntimeMetrics::global().record_reject_swap();
                                let _ = next.events.blocking_send(EngineEvent::Error(
                                    admission_backpressure_error_json("swap_pressure", 2),
                                ));
                                continue;
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
            let next_opt = if let Some(requeued) = requeue_front.pop_front() {
                Some(requeued)
            } else {
                match receiver.try_recv() {
                    Ok(next) => {
                        if max_queue > 0 {
                            worker_queued.fetch_sub(1, Ordering::AcqRel);
                        }
                        Some(next)
                    }
                    Err(_) => None,
                }
            };
            match next_opt {
                Some(next) => {
                    if next.request.vision.is_some() {
                        let prompt_tokens = next.request.prompt_ids.len();
                        if prompt_tokens >= batch_cap {
                            let _ =
                                next.events
                                    .blocking_send(EngineEvent::Error(over_cap_error_json(
                                        prompt_tokens,
                                        next.request.max_tokens,
                                        batch_cap,
                                    )));
                            crate::metrics::RuntimeMetrics::global().record_reject_over_cap();
                            continue;
                        }
                        // Vision is routed through legacy path explicitly (within cap).
                        crate::metrics::RuntimeMetrics::global().record_legacy_fallback_vision();
                        legacy_jobs += 1;
                        legacy_toks += run_job(engine, next, prefix_cache);
                        continue;
                    }
                    let slot_id = free_slots.pop().expect("non-empty");
                    let within_cap =
                        next.request.prompt_ids.len() + next.request.max_tokens <= batch_cap;
                    if interleaved && within_cap {
                        // Chunked admission: reserve the slot now, advance
                        // the prompt one chunk per `stride` decode steps.
                        pending.push_back(PendingAdmission::new(slot_id, next));
                        continue;
                    }
                    let arrived = Instant::now();
                    let slots_decoding = !active.is_empty();
                    let admit_t0 = Instant::now();
                    let admitted = admit_batch_slot(engine, slot_id, next, prefix_cache, batch_cap);
                    let admit_ms = admit_t0.elapsed().as_secs_f64() * 1000.0;
                    prefill_ms_total += admit_ms;
                    match admitted {
                        AdmitOutcome::Admitted(slot_state) => {
                            let uncached = slot_state
                                .job
                                .request
                                .prompt_ids
                                .len()
                                .saturating_sub(slot_state.cached_tokens);
                            prefill_tracker.record_blocking(uncached, admit_ms, slots_decoding);
                            prefill_tracker.record_first_token(
                                slot_id,
                                wave_started.elapsed().as_secs_f64() * 1000.0,
                            );
                            admitted_count += 1;
                            if slot_state.done {
                                finish_batch_slot(slot_state);
                                free_slots.push(slot_id);
                            } else {
                                if slots_decoding {
                                    log_admit_telemetry(
                                        "blocking",
                                        slot_id,
                                        slot_state.job.request.prompt_ids.len(),
                                        arrived,
                                        &step_times,
                                    );
                                }
                                active.push(slot_state);
                            }
                        }
                        AdmitOutcome::RanLegacy(tokens) => {
                            legacy_jobs += 1;
                            legacy_toks += tokens;
                            free_slots.push(slot_id);
                        }
                        AdmitOutcome::Failed => {
                            free_slots.push(slot_id);
                        }
                    }
                }
                None => break,
            }
        }

        if active.len() == 1 && pending.is_empty() && requeue_front.is_empty() {
            // Drain final remaining slot using single-slot decode on trunk.
            // Skipped while a chunked admission is in flight: the trunk is
            // needed for its prefill chunks, so the lone slot keeps decoding
            // through the batch pool path below.
            let mut s = active.pop().expect("len==1");
            if let Some(snap) = engine.batch_export_snapshot(s.slot as usize) {
                let restore_res = match engine {
                    EngineSlot::Plain(lm) => lm.restore_prefix_snapshot(snap.as_ref()),
                    EngineSlot::Spec(spec) => spec.spec_restore_prefix_snapshot(snap.as_ref()),
                };
                if restore_res.is_ok() {
                    let drain_start_toks = s.generated_ids.len();
                    let use_spec_drain =
                        batch_drain_spec_enabled() && matches!(engine, EngineSlot::Spec(_));
                    if use_spec_drain && !s.done {
                        // Seed trunk hidden state (DECODER_FLAT_HIDDEN) with one AR decode step
                        // before entering speculative MTP drain.
                        if let Ok(logits) = match engine {
                            EngineSlot::Spec(spec) => spec.decode(s.last_token),
                            EngineSlot::Plain(lm) => lm.decode(s.last_token),
                        } && let Ok(tok_usize) = s.sampler.sample(&logits)
                        {
                            drain_steps += 1;
                            let tok = tok_usize as u32;
                            s.last_token = tok;
                            s.generated_ids.push(tok);
                            if s.job.request.stop_token_ids.contains(&tok) {
                                s.finish_reason = FinishReason::Stop;
                                s.done = true;
                            } else if emit_token(
                                tok,
                                &s.job.request,
                                &mut s.detok,
                                &s.job.events,
                                None,
                            )
                            .is_err()
                                || s.generated_ids.len() >= s.job.request.max_tokens
                            {
                                s.done = true;
                            }
                        } else {
                            s.done = true;
                        }
                        if !s.done
                            && let EngineSlot::Spec(spec) = engine
                            && let Ok(mut policy) = gpu::spec::policy::SamplerTokenPolicy::new(
                                s.job.request.sampler.clone(),
                                &s.job.request.prompt_ids,
                                s.job.request.stop_token_ids.clone(),
                            )
                        {
                            spec.spec_reset_stats();
                            'spec_drain: while !s.done {
                                let remaining = s
                                    .job
                                    .request
                                    .max_tokens
                                    .saturating_sub(s.generated_ids.len());
                                if remaining == 0 {
                                    s.done = true;
                                    break;
                                }
                                policy.set_max_new_tokens(Some(remaining));
                                let Ok(step_tokens) = spec.spec_step(s.last_token, &mut policy)
                                else {
                                    break;
                                };
                                if step_tokens.is_empty() {
                                    break;
                                }
                                drain_steps += 1;
                                for tok in step_tokens {
                                    s.last_token = tok;
                                    s.generated_ids.push(tok);
                                    if s.job.request.stop_token_ids.contains(&tok) {
                                        s.finish_reason = FinishReason::Stop;
                                        s.done = true;
                                        break 'spec_drain;
                                    }
                                    if emit_token(
                                        tok,
                                        &s.job.request,
                                        &mut s.detok,
                                        &s.job.events,
                                        None,
                                    )
                                    .is_err()
                                        || s.generated_ids.len() >= s.job.request.max_tokens
                                    {
                                        s.done = true;
                                        break 'spec_drain;
                                    }
                                }
                            }
                            if let Some(st) = spec.spec_stats()
                                && st.steps > 0
                            {
                                eprintln!(
                                    "spec_prof: [drain] steps={} emitted={} drafted={} accepted={} accept_rate={:.3} tok_per_step={:.3} decode_tok_s={:.2} rollbacks={} fallback_ar={}",
                                    st.steps,
                                    st.emitted_tokens,
                                    st.drafted,
                                    st.accepted_drafts,
                                    st.acceptance_rate(),
                                    st.tokens_per_step(),
                                    st.decode_tok_s(),
                                    st.rollbacks,
                                    st.fallback_ar_steps,
                                );
                            }
                        }
                    } else {
                        while !s.done {
                            let logits_res = match engine {
                                EngineSlot::Plain(lm) => lm.decode(s.last_token),
                                EngineSlot::Spec(spec) => spec.decode(s.last_token),
                            };
                            let Ok(logits) = logits_res else { break };
                            let Ok(tok_usize) = s.sampler.sample(&logits) else {
                                break;
                            };
                            drain_steps += 1;
                            let tok = tok_usize as u32;
                            s.last_token = tok;
                            s.generated_ids.push(tok);
                            if s.job.request.stop_token_ids.contains(&tok) {
                                s.finish_reason = FinishReason::Stop;
                                s.done = true;
                            } else if emit_token(
                                tok,
                                &s.job.request,
                                &mut s.detok,
                                &s.job.events,
                                None,
                            )
                            .is_err()
                                || s.generated_ids.len() >= s.job.request.max_tokens
                            {
                                s.done = true;
                            }
                        }
                    }
                    drain_toks += s.generated_ids.len() - drain_start_toks;
                }
            }
            finish_batch_slot(s);
            break;
        }

        if active.len() < 2 {
            // `BatchEngine::step_*` requires `B >= 2` rows (and the trunk is
            // needed while chunked admissions are in flight). Advance pending
            // admissions (SRPT) until at least two active slots are ready or
            // pending drains so `step_*` is never called with 1 slot.
            while active.len() < 2 && !pending.is_empty() {
                let chunk_t0 = Instant::now();
                let best = srpt_pending_index(&pending);
                let (outcome, chunk_toks, prefill_ms) = {
                    let p = pending.get_mut(best).expect("non-empty");
                    let chunk_budget = adaptive.budget_for(0, p.remaining(), 0.0);
                    let res = advance_pending_admission(engine, p, chunk_budget, prefix_cache);
                    (res, p.last_chunk_prefilled, p.last_chunk_prefill_ms)
                };
                let chunk_ms = chunk_t0.elapsed().as_secs_f64() * 1000.0;
                prefill_ms_total += chunk_ms;
                prefill_tracker.record_interleaved_chunk(chunk_toks, chunk_ms, false);
                adaptive.observe_chunk(chunk_toks, prefill_ms);
                match outcome {
                    Ok(PendingAdvance::Partial) => continue,
                    Ok(PendingAdvance::Complete(completed)) => {
                        pending.remove(best);
                        let prompt_tokens = completed.job.request.prompt_ids.len();
                        match finalize_batch_admission(
                            engine,
                            completed.slot,
                            completed.job,
                            completed.logits,
                            0,
                            completed.arrived.elapsed().as_micros() as u64,
                        ) {
                            Some(s) => {
                                crate::metrics::RuntimeMetrics::global().record_admit_ok();
                                prefill_tracker.record_first_token(
                                    completed.slot,
                                    wave_started.elapsed().as_secs_f64() * 1000.0,
                                );
                                admitted_count += 1;
                                log_admit_telemetry(
                                    "interleaved",
                                    completed.slot,
                                    prompt_tokens,
                                    completed.arrived,
                                    &step_times,
                                );
                                if s.done {
                                    finish_batch_slot(s);
                                    free_slots.push(completed.slot);
                                } else {
                                    active.push(s);
                                }
                            }
                            None => free_slots.push(completed.slot),
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        if let Some(p) = pending.remove(best) {
                            if let Some(job) = p.job {
                                let _ = job.events.blocking_send(EngineEvent::Error(msg));
                            }
                            free_slots.push(p.slot);
                        }
                    }
                }
            }
            continue;
        }

        let slot_ids: Vec<u32> = active.iter().map(|s| s.slot).collect();
        let token_ids: Vec<u32> = active.iter().map(|s| s.last_token).collect();
        let all_greedy = active.iter().all(|s| s.greedy);

        // Audit #2: when every slot is greedy and `LLMH_BATCH_SPEC_PACKED=1`,
        // run the single-pass packed speculative verify wave (may emit more
        // than one token per slot). Default (flag unset or `0`) keeps the
        // exact existing `batch_step_argmax` / `batch_step_logits` path with
        // 1 token per slot.
        let step_t0 = Instant::now();
        let next_waves: Result<Vec<Vec<u32>>> = if all_greedy
            && (gpu::batch_spec::batch_spec_packed_enabled()
                || gpu::batch_spec::batch_mtp_enabled())
        {
            engine.batch_step_spec_verify(&slot_ids, &token_ids, batch_spec_depth())
        } else if all_greedy {
            engine
                .batch_step_argmax(&slot_ids, &token_ids)
                .map(|toks| toks.into_iter().map(|t| vec![t]).collect())
        } else {
            engine
                .batch_step_logits(&slot_ids, &token_ids)
                .and_then(|all_logits| {
                    active
                        .iter_mut()
                        .zip(all_logits.iter())
                        .map(|(s, l)| {
                            s.sampler
                                .sample(l)
                                .map(|t| vec![t as u32])
                                .map_err(|e| anyhow!(e))
                        })
                        .collect()
                })
        };
        if step_times.len() < 4096 {
            step_times.push(step_t0.elapsed().as_secs_f64() * 1000.0);
        }

        let next_waves = match next_waves {
            Ok(t) => t,
            Err(e) => {
                let msg = e.to_string();
                if is_page_shortage_error(&msg)
                    && let Some(vidx) = pick_preempt_victim(&active)
                {
                    let victim = active.remove(vidx);
                    engine.batch_release_slot(victim.slot as usize);
                    free_slots.push(victim.slot);
                    requeue_front.push_front(build_resumed_job(victim));
                    crate::metrics::RuntimeMetrics::global().record_preempt_requeued();
                    continue;
                }
                for s in active.drain(..) {
                    engine.batch_release_slot(s.slot as usize);
                    let _ = s.job.events.blocking_send(EngineEvent::Error(msg.clone()));
                }
                break;
            }
        };

        total_batch_steps += 1;
        total_batch_toks += next_waves.iter().map(|w| w.len()).sum::<usize>();

        let mut remaining = Vec::with_capacity(active.len());
        for (mut s, emitted) in active.drain(..).zip(next_waves.into_iter()) {
            for tok in emitted {
                s.last_token = tok;
                s.generated_ids.push(tok);
                if s.job.request.stop_token_ids.contains(&tok) {
                    s.finish_reason = FinishReason::Stop;
                    s.done = true;
                } else if emit_token(tok, &s.job.request, &mut s.detok, &s.job.events, None)
                    .is_err()
                    || s.generated_ids.len() >= s.job.request.max_tokens
                {
                    s.done = true;
                }
                if s.done {
                    break;
                }
            }
            if s.done {
                engine.batch_release_slot(s.slot as usize);
                free_slots.push(s.slot);
                finish_batch_slot(s);
            } else {
                remaining.push(s);
            }
        }
        active = remaining;

        // IP2: advance ONE chunk of the head pending admission every
        // `stride` decode steps (alternated with decode), instead of a
        // blocking full prefill. `chunk_tokens == 0` leaves `scheduler` as
        // `None` and this branch never runs (legacy behaviour intact).
        if let Some(sched) = scheduler.as_mut() {
            if sched.on_decode_step() && !pending.is_empty() {
                let chunk_t0 = Instant::now();
                let best = srpt_pending_index(&pending);
                let last_step_ms = step_times.last().copied().unwrap_or(0.0);
                let during_decode = !active.is_empty();
                let (outcome, chunk_toks, prefill_ms) = {
                    let p = pending.get_mut(best).expect("non-empty");
                    let chunk_budget =
                        adaptive.budget_for(active.len(), p.remaining(), last_step_ms);
                    let res = advance_pending_admission(engine, p, chunk_budget, prefix_cache);
                    (res, p.last_chunk_prefilled, p.last_chunk_prefill_ms)
                };
                let chunk_ms = chunk_t0.elapsed().as_secs_f64() * 1000.0;
                prefill_ms_total += chunk_ms;
                prefill_tracker.record_interleaved_chunk(chunk_toks, chunk_ms, during_decode);
                adaptive.observe_chunk(chunk_toks, prefill_ms);
                match outcome {
                    Ok(PendingAdvance::Partial) => {}
                    Ok(PendingAdvance::Complete(completed)) => {
                        pending.remove(best);
                        let prompt_tokens = completed.job.request.prompt_ids.len();
                        match finalize_batch_admission(
                            engine,
                            completed.slot,
                            completed.job,
                            completed.logits,
                            0,
                            completed.arrived.elapsed().as_micros() as u64,
                        ) {
                            Some(s) => {
                                crate::metrics::RuntimeMetrics::global().record_admit_ok();
                                prefill_tracker.record_first_token(
                                    completed.slot,
                                    wave_started.elapsed().as_secs_f64() * 1000.0,
                                );
                                admitted_count += 1;
                                log_admit_telemetry(
                                    "interleaved",
                                    completed.slot,
                                    prompt_tokens,
                                    completed.arrived,
                                    &step_times,
                                );
                                if s.done {
                                    finish_batch_slot(s);
                                    free_slots.push(completed.slot);
                                } else {
                                    active.push(s);
                                }
                            }
                            None => free_slots.push(completed.slot),
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        if let Some(p) = pending.remove(best) {
                            if let Some(job) = p.job {
                                let _ = job.events.blocking_send(EngineEvent::Error(msg));
                            }
                            free_slots.push(p.slot);
                        }
                    }
                }
            }
        }
    }

    let wall_ms = wave_started.elapsed().as_secs_f64() * 1000.0;
    if (gpu::batch_spec::batch_spec_packed_enabled() || gpu::batch_spec::batch_mtp_enabled())
        && let Some(summary) = engine.batch_spec_stats_summary()
    {
        eprintln!("batch_spec_prof: {summary}");
    }
    let prefill_summary = prefill_tracker.format_summary(&step_times);
    eprintln!(
        "batch_rt: wave_done steps={total_batch_steps} batch_toks={total_batch_toks} wall_ms={wall_ms:.1} prefill_ms={prefill_ms_total:.1} admitted={admitted_count} active_end={} pending_end={} legacy_jobs={legacy_jobs} legacy_toks={legacy_toks} drain_steps={drain_steps} drain_toks={drain_toks} {prefill_summary}",
        active.len(),
        pending.len()
    );
    let metrics = crate::metrics::RuntimeMetrics::global();
    metrics.record_wave(
        wall_ms,
        total_batch_toks as u64,
        total_batch_steps as u64,
        prefill_ms_total,
        admitted_count as u64,
        legacy_toks as u64,
        drain_toks as u64,
    );
    metrics.record_wave_prefill(
        prefill_tracker.blocking_tok_s(),
        prefill_tracker.interleaved_tok_s(),
        prefill_tracker.total_tok_s(),
        prefill_tracker.lost_decode_steps(&step_times),
        prefill_tracker.first_token_entries(),
    );
    metrics.set_slots(0, max_slots as u64, max_slots as u64);
}

#[cfg(test)]
#[path = "batch_rt_admission_tests.rs"]
mod admission_tests;

#[cfg(test)]
mod tests {
    use super::{AdmissionScheduler, PrefillBudget, next_prefill_slice, p95_ms};

    #[test]
    fn prefill_budget_defaults_to_blocking_zero() {
        assert_eq!(PrefillBudget::parse(None).chunk_tokens, 0);
        assert_eq!(PrefillBudget::parse(Some("")).chunk_tokens, 0);
        assert_eq!(PrefillBudget::parse(Some("0")).chunk_tokens, 0);
        assert_eq!(PrefillBudget::parse(Some("abc")).chunk_tokens, 0);
        assert_eq!(PrefillBudget::parse(Some("-1")).chunk_tokens, 0);
        assert!(!PrefillBudget::parse(None).is_interleaved());
        assert_eq!(PrefillBudget::parse(None).next_chunk(500), 500);
    }

    #[test]
    fn prefill_budget_clamps_nonzero_to_safe_range() {
        assert_eq!(PrefillBudget::parse(Some("32")).chunk_tokens, 64);
        assert_eq!(PrefillBudget::parse(Some("256")).chunk_tokens, 256);
        assert_eq!(PrefillBudget::parse(Some("2048")).chunk_tokens, 2048);
        assert_eq!(PrefillBudget::parse(Some("9999")).chunk_tokens, 2048);
        assert!(PrefillBudget::parse(Some("256")).is_interleaved());
    }

    #[test]
    fn prefill_budget_next_chunk_slices_remaining() {
        let b = PrefillBudget { chunk_tokens: 256 };
        assert_eq!(b.next_chunk(1000), 256);
        assert_eq!(b.next_chunk(256), 256);
        assert_eq!(b.next_chunk(100), 100);
        assert_eq!(b.next_chunk(0), 0);
        let blocking = PrefillBudget { chunk_tokens: 0 };
        assert_eq!(blocking.next_chunk(1000), 1000);
    }

    #[test]
    fn blocking_budget_keeps_scheduler_disabled() {
        // `LLMH_BATCH_PREFILL_CHUNK=0` (default) must keep the legacy
        // single-shot blocking admission: no scheduler, one full slice.
        let blocking = PrefillBudget::parse(Some("0"));
        assert!(AdmissionScheduler::from_budget(blocking).is_none());
        assert_eq!(next_prefill_slice(blocking, 69_000, 0), Some((0, 69_000)));
        assert_eq!(next_prefill_slice(blocking, 69_000, 69_000), None);
    }

    #[test]
    fn interleaved_budget_advances_one_chunk_per_wave_step() {
        // Simulates the wave loop: one decode step per iteration, one chunk
        // advanced per `stride` steps. A 1000-token prompt with 256-token
        // chunks and stride 1 finishes in exactly 4 steps (ceil(1000/256)).
        let budget = PrefillBudget { chunk_tokens: 256 };
        let mut sched = AdmissionScheduler::new(1);
        let mut prefilled = 0usize;
        let mut chunks = 0usize;
        for _ in 0..16 {
            if !sched.on_decode_step() {
                continue;
            }
            let Some((_, end)) = next_prefill_slice(budget, 1000, prefilled) else {
                break;
            };
            prefilled = end;
            chunks += 1;
        }
        assert_eq!(chunks, 4);
        assert_eq!(prefilled, 1000);
        assert_eq!(next_prefill_slice(budget, 1000, 1000), None);
    }

    #[test]
    fn interleaved_scheduler_gates_chunks_by_stride() {
        // With stride 4, only every 4th decode step advances a chunk.
        let mut sched = AdmissionScheduler::new(4);
        let mut advances = 0;
        for _ in 0..12 {
            if sched.on_decode_step() {
                advances += 1;
            }
        }
        assert_eq!(advances, 3);
        // Stride is clamped to a sane range.
        assert_eq!(AdmissionScheduler::new(0).stride, 1);
        assert_eq!(AdmissionScheduler::new(10_000).stride, 64);
    }

    #[test]
    fn interleaved_slice_bounds_are_monotonic_and_bounded() {
        // Chunked slices tile the prompt exactly, last chunk may be short.
        let budget = PrefillBudget { chunk_tokens: 64 };
        let mut prefilled = 0usize;
        let mut bounds = Vec::new();
        while let Some((start, end)) = next_prefill_slice(budget, 200, prefilled) {
            bounds.push((start, end));
            prefilled = end;
        }
        assert_eq!(bounds, vec![(0, 64), (64, 128), (128, 192), (192, 200)]);
    }

    #[test]
    fn p95_picks_the_95th_percentile_sample() {
        assert_eq!(p95_ms(&[]), -1.0);
        let samples: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        assert_eq!(p95_ms(&samples), 95.0);
        assert_eq!(p95_ms(&[5.0]), 5.0);
    }

    #[test]
    fn batch_cap_matrix_clamps_unsupported_caps() {
        use super::{resolve_batch_cap_from, supported_batch_caps};
        let caps = supported_batch_caps();
        assert!(caps.contains(&2048), "2048 fast path must be supported");
        assert!(caps.contains(&8192), "8k tiled cap must be supported");
        assert!(caps.contains(&32768), "32k tiled cap must be supported");
        // default preserves 2048
        let d = resolve_batch_cap_from(None);
        assert_eq!(d.requested, 2048);
        assert_eq!(d.effective, 2048);
        assert!(!d.clamped);
        // supported caps accepted as-is
        for &cap in caps {
            let ok = resolve_batch_cap_from(Some(cap));
            assert_eq!(ok.requested, cap);
            assert_eq!(ok.effective, cap, "supported cap {cap} must not clamp");
            assert!(!ok.clamped);
        }
        // unsupported caps clamp to largest supported <= requested (or min supported)
        let c = resolve_batch_cap_from(Some(5000));
        assert_eq!(c.requested, 5000);
        assert_eq!(c.effective, 4096);
        assert!(c.clamped);
        let c = resolve_batch_cap_from(Some(99999));
        assert_eq!(c.requested, 99999);
        assert_eq!(c.effective, 65536);
        assert!(c.clamped);
        let c = resolve_batch_cap_from(Some(1));
        assert_eq!(c.requested, 1);
        assert_eq!(c.effective, 2048); // min supported
        assert!(c.clamped);
    }

    #[test]
    fn over_cap_error_is_structured_and_has_no_run_job_path() {
        use super::{over_cap_error_json, supported_batch_caps};
        let msg = over_cap_error_json(1800, 400, 2048);
        assert!(
            msg.starts_with("__BATCH_ERR__:"),
            "prefix for lib.rs mapper"
        );
        let payload: serde_json::Value =
            serde_json::from_str(msg.strip_prefix("__BATCH_ERR__:").unwrap()).unwrap();
        assert_eq!(payload["status"], 400);
        assert_eq!(payload["type"], "invalid_request_error");
        assert_eq!(payload["code"], "context_cap_exceeded");
        assert_eq!(payload["cap_effective"], 2048);
        assert_eq!(payload["needed"], 2200);
        assert_eq!(payload["supported_caps"][0], 2048);
        // explicit: no retry_after_s for over-cap (not transient backpressure)
        assert!(payload.get("retry_after_s").is_none());
        let caps = supported_batch_caps();
        assert!(caps.contains(&2048));
        assert!(caps.contains(&65536));
        assert!(*caps.last().unwrap() >= 65536);
    }

    #[test]
    fn context_cap_exceeded_states_prompt_size_and_cap() {
        use super::over_cap_error_json;
        let message = |prompt, max_tokens| {
            let msg = over_cap_error_json(prompt, max_tokens, 2048);
            let payload: serde_json::Value =
                serde_json::from_str(msg.strip_prefix("__BATCH_ERR__:").unwrap()).unwrap();
            payload["message"].as_str().unwrap().to_string()
        };
        let alone = message(3000, 400);
        assert!(alone.starts_with("the prompt alone (3000 tokens) exceeds"));
        assert!(alone.contains("(2048)") && !alone.contains("max_tokens"));
        assert!(message(1800, 400).starts_with("prompt+max_tokens (2200) exceeds"));
    }

    #[test]
    fn backpressure_error_is_structured_429_with_retry_after() {
        use super::admission_backpressure_error_json;
        let msg = admission_backpressure_error_json("swap_pressure", 2);
        let payload: serde_json::Value =
            serde_json::from_str(msg.strip_prefix("__BATCH_ERR__:").unwrap()).unwrap();
        assert_eq!(payload["status"], 429);
        assert_eq!(payload["type"], "server_busy");
        assert_eq!(payload["code"], "admission_backpressure");
        assert_eq!(payload["retry_after_s"], 2);
    }

    #[test]
    fn budget_too_small_error_is_structured_400() {
        use super::budget_too_small_error_json;
        let msg = budget_too_small_error_json(10500, 4096, 11000, 500, 2048);
        let payload: serde_json::Value =
            serde_json::from_str(msg.strip_prefix("__BATCH_ERR__:").unwrap()).unwrap();
        assert_eq!(payload["status"], 400);
        assert_eq!(payload["code"], "context_budget_too_small");
        assert_eq!(payload["prompt_tokens"], 10500);
        assert_eq!(payload["cap"], 11000);
        assert_eq!(payload["available"], 500);
        assert_eq!(payload["min_gen"], 2048);
        assert_eq!(payload["requested_max_tokens"], 4096);
    }

    #[test]
    fn parse_batch_coalesce_ms_defaults_and_clamps() {
        use super::parse_batch_coalesce_ms;
        assert_eq!(parse_batch_coalesce_ms(None), 0);
        assert_eq!(parse_batch_coalesce_ms(Some("")), 0);
        assert_eq!(parse_batch_coalesce_ms(Some("0")), 0);
        assert_eq!(parse_batch_coalesce_ms(Some("bad")), 0);
        assert_eq!(parse_batch_coalesce_ms(Some("35")), 35);
        assert_eq!(parse_batch_coalesce_ms(Some("9999")), 500);
    }

    #[test]
    fn wave_summary_reports_prefill_rate_per_mode() {
        use super::WavePrefillTracker;
        let mut t = WavePrefillTracker::default();
        t.record_blocking(1000, 1000.0, false);
        t.record_interleaved_chunk(500, 1000.0, true);
        let summary = t.format_summary(&[25.0]);
        assert!(summary.contains("blocking_prefill_tok_s=1000.0"));
        assert!(summary.contains("interleaved_prefill_tok_s=500.0"));
        assert!(summary.contains("prefill_tok_s=750.0"));
        let m = crate::metrics::RuntimeMetrics::default();
        m.record_wave_prefill(
            t.blocking_tok_s(),
            t.interleaved_tok_s(),
            t.total_tok_s(),
            t.lost_decode_steps(&[25.0]),
            t.first_token_entries(),
        );
        let w = m.snapshot().waves;
        assert_eq!(w.last_wave_blocking_prefill_tok_s, Some(1000.0));
        assert_eq!(w.last_wave_interleaved_prefill_tok_s, Some(500.0));
        assert_eq!(w.last_wave_prefill_tok_s, Some(750.0));
    }

    #[test]
    fn wave_summary_reports_lost_decode_steps() {
        use super::WavePrefillTracker;
        let mut t = WavePrefillTracker::default();
        assert_eq!(t.lost_decode_steps(&[20.0]), 0);
        t.record_interleaved_chunk(256, 200.0, true);
        assert_eq!(t.lost_decode_steps(&[20.0, 30.0]), 8);
        assert_eq!(t.lost_decode_steps(&[]), 1);
        let summary = t.format_summary(&[25.0]);
        assert!(summary.contains("lost_decode_steps=8"));
        let m = crate::metrics::RuntimeMetrics::default();
        m.record_wave_prefill(
            t.blocking_tok_s(),
            t.interleaved_tok_s(),
            t.total_tok_s(),
            t.lost_decode_steps(&[25.0]),
            t.first_token_entries(),
        );
        assert_eq!(m.snapshot().waves.last_wave_decode_steps_lost, Some(8));
    }

    #[test]
    fn wave_summary_reports_first_token_per_slot() {
        use super::WavePrefillTracker;
        let mut t = WavePrefillTracker::default();
        t.record_first_token(0, 120.5);
        t.record_first_token(2, 480.0);
        let summary = t.format_summary(&[]);
        assert!(summary.contains("first_tok_ms=[0:120.5,2:480.0]"));
        let m = crate::metrics::RuntimeMetrics::default();
        m.record_wave_prefill(None, None, None, 0, t.first_token_entries());
        let slots = m.snapshot().waves.last_wave_first_token_ms_by_slot;
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].slot, 0);
        assert_eq!(slots[0].first_token_ms, 120.5);
        assert_eq!(slots[1].slot, 2);
        assert_eq!(slots[1].first_token_ms, 480.0);
    }

    #[test]
    fn adaptive_chunk_grows_while_no_slot_decodes() {
        use super::AdaptiveChunkController;
        let ctrl = AdaptiveChunkController::new(true, 256);
        let idle = ctrl.budget_for(0, 4096, 20.0);
        assert_eq!(idle.chunk_tokens, 0);
        assert_eq!(idle.next_chunk(4096), 4096);
        let disabled = AdaptiveChunkController::new(false, 256);
        assert_eq!(disabled.budget_for(0, 4096, 20.0).chunk_tokens, 256);
    }

    #[test]
    fn adaptive_chunk_bounds_step_time() {
        use super::AdaptiveChunkController;
        let mut ctrl = AdaptiveChunkController::new(true, 256);
        // 0.2 ms/tok => 50 ms budget fits ~250 tokens -> aligned down to 192
        ctrl.observe_chunk(256, 51.2);
        let bounded = ctrl.budget_for(2, 4096, 50.0);
        assert_eq!(bounded.chunk_tokens, 192);
        assert!(bounded.chunk_tokens as f64 * 0.2 + 50.0 <= 100.0);
        // Tight budget clamps to MIN_CHUNK (64)
        let tight = ctrl.budget_for(2, 4096, 95.0);
        assert_eq!(tight.chunk_tokens, 64);
        // Fast prefill clamps to MAX_CHUNK (2048)
        let mut fast = AdaptiveChunkController::new(true, 256);
        fast.observe_chunk(512, 5.12); // 0.01 ms/tok
        assert_eq!(fast.budget_for(2, 4096, 10.0).chunk_tokens, 2048);
    }

    #[test]
    fn preempt_requeues_with_two_page_budget() {
        use super::{
            ActiveBatchSlot, build_resumed_job, is_page_shortage_error, pick_preempt_victim,
        };
        use crate::detok::IncrementalDetok;
        use crate::engine_thread::{EngineEvent, EngineJob, FinishReason};
        use std::time::Instant;

        assert!(is_page_shortage_error(
            "paged_kv: insufficient free pages (need=1 free=0)"
        ));
        assert!(is_page_shortage_error("paged_kv: out of physical pages"));
        assert!(!is_page_shortage_error("other GPU error"));

        let mk_slot = |slot: u32, prompt_len: usize, generated: Vec<u32>, max_tokens: usize| {
            let mut job = EngineJob::for_test((0..prompt_len as u32).collect());
            job.request.max_tokens = max_tokens;
            let sampler = model::sampler::Sampler::new(job.request.sampler.clone(), &[]).unwrap();
            ActiveBatchSlot {
                slot,
                job,
                sampler,
                detok: IncrementalDetok::new(),
                generated_ids: generated,
                last_token: 0,
                greedy: true,
                finish_reason: FinishReason::Length,
                done: false,
                cached_tokens: 0,
                prompt_us: 0,
                decode_started: Instant::now(),
            }
        };

        // Never preempt the sole active slot.
        let single = vec![mk_slot(0, 64, vec![10], 100)];
        assert_eq!(pick_preempt_victim(&single), None);

        // Two-page budget (2 pages * 64 tokens = 128 tokens) with 3 requests.
        let mut budget = gpu::paged_kv::KvBudget::new(200, 0, 100).unwrap();
        assert!(budget.try_take(1));
        assert!(budget.try_take(1));
        assert!(!budget.try_take(1), "2-page budget exhausted");

        let mut active = vec![
            mk_slot(0, 64, vec![1, 2], 4),    // 2 remaining
            mk_slot(1, 64, vec![3], 6),       // 5 remaining -> victim
            mk_slot(2, 64, vec![7, 8, 9], 5), // 2 remaining
        ];
        let vidx = pick_preempt_victim(&active).expect("victim");
        assert_eq!(vidx, 1, "victim must have most remaining work");
        let victim = active.remove(vidx);
        let (tx, mut rx) = tokio::sync::mpsc::channel::<EngineEvent>(4);
        let mut victim = victim;
        victim.job.events = tx;
        let resumed = build_resumed_job(victim);
        budget.release(1);
        assert_eq!(budget.free_pages(), 1);
        // Same stream stays open with zero error/429 events emitted.
        assert!(rx.try_recv().is_err());
        assert_eq!(resumed.request.prompt_ids.len(), 65);
        assert_eq!(resumed.request.prompt_ids[64], 3);
        assert_eq!(resumed.request.max_tokens, 5);

        let m = crate::metrics::RuntimeMetrics::default();
        m.record_preempt_requeued();
        assert_eq!(m.snapshot().admission.preempt_requeued_total, 1);
        assert_eq!(m.snapshot().admission.reject_swap, 0);

        // Remaining requests finish and requeued request completes cleanly.
        budget.release(1);
        assert!(budget.try_take(1));
        budget.release(1);
        assert_eq!(budget.free_pages(), 2);
    }

    #[test]
    fn no_429_while_queue_has_room() {
        use super::{OverflowAction, decide_overflow_action};
        assert_eq!(decide_overflow_action(0, 4), OverflowAction::Requeue);
        assert_eq!(decide_overflow_action(3, 4), OverflowAction::Requeue);
        assert_eq!(decide_overflow_action(4, 4), OverflowAction::Reject429);
        assert_eq!(decide_overflow_action(0, 0), OverflowAction::Reject429);
    }

    #[test]
    fn parse_max_batch_slots_clamps_and_defaults() {
        use super::{MAX_BATCH_SLOTS, parse_max_batch_slots};
        assert_eq!(parse_max_batch_slots(None), MAX_BATCH_SLOTS);
        assert_eq!(parse_max_batch_slots(Some("")), MAX_BATCH_SLOTS);
        assert_eq!(parse_max_batch_slots(Some("invalid")), MAX_BATCH_SLOTS);
        assert_eq!(parse_max_batch_slots(Some("4")), 4);
        assert_eq!(parse_max_batch_slots(Some(" 4 ")), 4);
        assert_eq!(parse_max_batch_slots(Some("0")), 1);
        assert_eq!(parse_max_batch_slots(Some("99")), MAX_BATCH_SLOTS);
    }
}
