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
    capture_spec_snapshot, prefill_with_cache, try_spec_prefix_cache_hit,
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
        Self { chunk_tokens: chunk }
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
        Self { stride: stride.clamp(1, 64), steps_since_chunk: 0 }
    }

    /// `None` when the budget is blocking (`chunk_tokens == 0`): the wave
    /// keeps the legacy single-shot blocking admission path.
    pub(crate) fn from_budget(budget: PrefillBudget) -> Option<Self> {
        budget.is_interleaved().then(|| Self::new(admission_stride()))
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
    let idx = ((sorted.len() * 95 + 99) / 100).saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

/// A text job waiting for chunked (interleaved) admission. Holds a slot
/// reserved from the free pool while its prompt prefill advances one chunk
/// per `stride` decode steps instead of blocking the wave.
pub(crate) struct PendingAdmission {
    slot: u32,
    job: Option<EngineJob>,
    prefilled: usize,
    arrived: Instant,
}

impl PendingAdmission {
    fn new(slot: u32, job: EngineJob) -> Self {
        Self { slot, job: Some(job), prefilled: 0, arrived: Instant::now() }
    }

    fn is_complete(&self) -> bool {
        self.job
            .as_ref()
            .is_none_or(|job| self.prefilled >= job.request.prompt_ids.len())
    }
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
/// Interleaved admission bypasses the prefix cache (cached_tokens = 0): the
/// chunked path trades cache reuse for decode non-blocking. Speculative MTP
/// history is re-seeded by `prefill_continue` and rebuilt during decode.
fn advance_pending_admission(
    engine: &mut EngineSlot,
    pending: &mut PendingAdmission,
    budget: PrefillBudget,
) -> Result<PendingAdvance> {
    let prompt_len = pending
        .job
        .as_ref()
        .ok_or_else(|| anyhow!("advance_pending_admission: job already taken"))?
        .request
        .prompt_ids
        .len();
    let Some((start, end)) =
        next_prefill_slice(budget, prompt_len, pending.prefilled)
    else {
        return Ok(PendingAdvance::Partial);
    };
    let chunk = {
        let job = pending.job.as_ref().expect("checked above");
        &job.request.prompt_ids[start..end]
    };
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
    pending.prefilled = end;
    if !pending.is_complete() {
        return Ok(PendingAdvance::Partial);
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

pub(crate) fn batch_decode_cap() -> usize {
    std::env::var("LLMH_BATCH_CAP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0 && n <= 2048)
        .unwrap_or(2048)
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
}

pub(crate) fn admit_batch_slot(
    engine: &mut EngineSlot,
    slot: u32,
    job: EngineJob,
    prefix_cache: &mut PrefixCache,
    batch_cap: usize,
) -> Option<ActiveBatchSlot> {
    if job.request.prompt_ids.len() + job.request.max_tokens > batch_cap {
        run_job(engine, job, prefix_cache);
        return None;
    }
    let logits_res = match engine {
        EngineSlot::Plain(lm) => prefill_with_cache(
            &mut **lm,
            &job.request.prompt_ids,
            job.request.prefix_checkpoint_len,
            prefix_cache,
        ),
        EngineSlot::Spec(spec) => {
            let policy = PrefixCachePolicy::from_env();
            match try_spec_prefix_cache_hit(
                &mut **spec,
                &job.request.prompt_ids,
                prefix_cache,
                policy,
            ) {
                Ok(Some((l, cached_tokens))) => Ok((l, cached_tokens)),
                Ok(None) => {
                    spec.reset();
                    let t0 = std::time::Instant::now();
                    let l = if policy == PrefixCachePolicy::Exact
                        && prefix_cache.use_full_snapshots()
                        && let Some(cp_len) = job.request.prefix_checkpoint_len
                        && (MIN_SYSTEM_CHECKPOINT_TOKENS..job.request.prompt_ids.len())
                            .contains(&cp_len)
                    {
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
            return None;
        }
    };
    finalize_batch_admission(engine, slot, job, logits, cached_tokens)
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

    let prompt_usize: Vec<usize> = job.request.prompt_ids.iter().map(|&id| id as usize).collect();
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
    })
}

pub(crate) fn finish_batch_slot(s: ActiveBatchSlot) {
    let _ = s.job.events.blocking_send(EngineEvent::Finished(GenerationOutput {
        prompt_tokens: s.job.request.prompt_ids.len(),
        completion_tokens: s.generated_ids.len(),
        generated_ids: s.generated_ids,
        finish_reason: s.finish_reason,
        cached_tokens: s.cached_tokens,
    }));
}

pub(crate) fn run_batch_wave(
    engine: &mut EngineSlot,
    initial_jobs: Vec<EngineJob>,
    receiver: &mpsc::Receiver<EngineJob>,
    worker_queued: &Arc<AtomicUsize>,
    max_queue: usize,
    batch_cap: usize,
    prefix_cache: &mut PrefixCache,
) {
    let budget = PrefillBudget::from_env();
    let interleaved = budget.is_interleaved();
    let mut scheduler = AdmissionScheduler::from_budget(budget);
    if interleaved {
        eprintln!(
            "batch_rt: prefill_budget={} interleaved admission enabled stride={} (IP2 chunked admission)",
            budget.chunk_tokens,
            admission_stride()
        );
    }

    let mut free_slots: Vec<u32> = (0..MAX_BATCH_SLOTS as u32).rev().collect();
    let mut active: Vec<ActiveBatchSlot> = Vec::with_capacity(MAX_BATCH_SLOTS);
    // Interleaved admissions waiting for their turn to advance a chunk.
    let mut pending: VecDeque<PendingAdmission> = VecDeque::new();
    let wave_started = std::time::Instant::now();
    let mut total_batch_steps = 0usize;
    let mut total_batch_toks = 0usize;
    // Per-step decode latencies (ms) feeding `tpot_p95_ms` admission telemetry.
    let mut step_times: Vec<f64> = Vec::new();

    // Initial jobs predate the wave (no decode peers yet): keep the legacy
    // blocking admission so the wave always starts with a populated batch.
    for job in initial_jobs {
        if let Some(slot_id) = free_slots.pop() {
            if let Some(slot_state) =
                admit_batch_slot(engine, slot_id, job, prefix_cache, batch_cap)
            {
                if slot_state.done {
                    finish_batch_slot(slot_state);
                    free_slots.push(slot_id);
                } else {
                    active.push(slot_state);
                }
            } else {
                free_slots.push(slot_id);
            }
        }
    }

    eprintln!("batch_rt: wave_start active={} interleaved={}", active.len(), interleaved);
    crate::metrics::RuntimeMetrics::global().set_slots(active.len() as u64, free_slots.len() as u64, MAX_BATCH_SLOTS as u64);

    while !active.is_empty() || (interleaved && !pending.is_empty()) {
        crate::metrics::RuntimeMetrics::global().set_slots(
            active.len() as u64,
            free_slots.len() as u64,
            MAX_BATCH_SLOTS as u64,
        );
        crate::metrics::RuntimeMetrics::global()
            .set_queue_depth(worker_queued.load(Ordering::Relaxed) as u64);
        // Continuously admit waiting text jobs into any free slots.
        while !free_slots.is_empty() {
            match receiver.try_recv() {
                Ok(next) => {
                    if max_queue > 0 {
                        worker_queued.fetch_sub(1, Ordering::AcqRel);
                    }
                    if next.request.vision.is_some() {
                        run_job(engine, next, prefix_cache);
                        continue;
                    }
                    let slot_id = free_slots.pop().expect("non-empty");
                    let within_cap = next.request.prompt_ids.len()
                        + next.request.max_tokens
                        <= batch_cap;
                    if interleaved && within_cap {
                        // Chunked admission: reserve the slot now, advance
                        // the prompt one chunk per `stride` decode steps.
                        pending.push_back(PendingAdmission::new(slot_id, next));
                        continue;
                    }
                    let arrived = Instant::now();
                    let slots_decoding = !active.is_empty();
                    if let Some(slot_state) =
                        admit_batch_slot(engine, slot_id, next, prefix_cache, batch_cap)
                    {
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
                    } else {
                        free_slots.push(slot_id);
                    }
                }
                Err(_) => break,
            }
        }

        if active.len() == 1 && pending.is_empty() {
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
                    while !s.done {
                        let logits_res = match engine {
                            EngineSlot::Plain(lm) => lm.decode(s.last_token),
                            EngineSlot::Spec(spec) => spec.decode(s.last_token),
                        };
                        let Ok(logits) = logits_res else { break };
                        let Ok(tok_usize) = s.sampler.sample(&logits) else {
                            break;
                        };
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
            }
            finish_batch_slot(s);
            break;
        }

        if active.is_empty() {
            // No decode peers left: finish the pending admission(s) chunk by
            // chunk back-to-back instead of dropping them on the floor.
            loop {
                if pending.is_empty() {
                    break;
                }
                let outcome = {
                    let p = pending.front_mut().expect("non-empty");
                    advance_pending_admission(engine, p, budget)
                };
                match outcome {
                    Ok(PendingAdvance::Partial) => continue,
                    Ok(PendingAdvance::Complete(completed)) => {
                        pending.pop_front();
                        let prompt_tokens = completed.job.request.prompt_ids.len();
                        match finalize_batch_admission(
                            engine,
                            completed.slot,
                            completed.job,
                            completed.logits,
                            0,
                        ) {
                            Some(s) => {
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
                        let p = pending.pop_front().expect("non-empty");
                        if let Some(job) = p.job {
                            let _ = job.events.blocking_send(EngineEvent::Error(msg));
                        }
                        free_slots.push(p.slot);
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
        let next_waves: Result<Vec<Vec<u32>>> =
            if all_greedy && gpu::batch_spec::batch_spec_packed_enabled() {
                engine.batch_step_spec_verify(&slot_ids, &token_ids, 2)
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
                for s in active.drain(..) {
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
                let outcome = {
                    let p = pending.front_mut().expect("non-empty");
                    advance_pending_admission(engine, p, budget)
                };
                match outcome {
                    Ok(PendingAdvance::Partial) => {}
                    Ok(PendingAdvance::Complete(completed)) => {
                        pending.pop_front();
                            let prompt_tokens = completed.job.request.prompt_ids.len();
                            match finalize_batch_admission(
                                engine,
                                completed.slot,
                                completed.job,
                                completed.logits,
                                0,
                            ) {
                                Some(s) => {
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
                        let p = pending.pop_front().expect("non-empty");
                        if let Some(job) = p.job {
                            let _ = job.events.blocking_send(EngineEvent::Error(msg));
                        }
                        free_slots.push(p.slot);
                    }
                }
            }
        }
    }

    let wall_ms = wave_started.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "batch_rt: wave_done steps={total_batch_steps} batch_toks={total_batch_toks} wall_ms={wall_ms:.1}"
    );
    crate::metrics::RuntimeMetrics::global().record_wave(wall_ms, total_batch_toks as u64, total_batch_steps as u64);
    crate::metrics::RuntimeMetrics::global().set_slots(0, MAX_BATCH_SLOTS as u64, MAX_BATCH_SLOTS as u64);
}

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
}
