//! Runtime de batch decode contínuo (admissão de slots, ondas de decode e drain).
//!
//! Camada: runtime interno do crate `server` (consumido exclusivamente por `engine_thread`).
//! Dependências permitidas: `anyhow`, `gpu::batch_spec`, `model::sampler`,
//! `crate::detok`, `crate::prefix_cache`, tipos internos de `crate::engine_thread`.
//! Testes: coberto pelos testes do servidor e `cargo test --release -p server --lib`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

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
                        eprintln!(
                            "ttft_prof: prefill_ms={:.2} prompt_tokens={}",
                            t0.elapsed().as_secs_f64() * 1000.0,
                            job.request.prompt_ids.len()
                        );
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
    if budget.is_interleaved() {
        eprintln!(
            "batch_rt: prefill_budget={} interleaved admission enabled (IP1; chunk state machine lands in IP2) probe_chunk_1024={}",
            budget.chunk_tokens,
            budget.next_chunk(1024)
        );
    }

    let mut free_slots: Vec<u32> = (0..MAX_BATCH_SLOTS as u32).rev().collect();
    let mut active: Vec<ActiveBatchSlot> = Vec::with_capacity(MAX_BATCH_SLOTS);
    let wave_started = std::time::Instant::now();
    let mut total_batch_steps = 0usize;
    let mut total_batch_toks = 0usize;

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

    eprintln!("batch_rt: wave_start active={}", active.len());

    while !active.is_empty() {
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
                    if let Some(slot_state) =
                        admit_batch_slot(engine, slot_id, next, prefix_cache, batch_cap)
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
                Err(_) => break,
            }
        }

        if active.len() == 1 {
            // Drain final remaining slot using single-slot decode on trunk.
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

        let slot_ids: Vec<u32> = active.iter().map(|s| s.slot).collect();
        let token_ids: Vec<u32> = active.iter().map(|s| s.last_token).collect();
        let all_greedy = active.iter().all(|s| s.greedy);

        // Audit #2: when every slot is greedy and `LLMH_BATCH_SPEC_PACKED=1`,
        // run the single-pass packed speculative verify wave (may emit more
        // than one token per slot). Default (flag unset or `0`) keeps the
        // exact existing `batch_step_argmax` / `batch_step_logits` path with
        // 1 token per slot.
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
    }

    let wall_ms = wave_started.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "batch_rt: wave_done steps={total_batch_steps} batch_toks={total_batch_toks} wall_ms={wall_ms:.1}"
    );
}

#[cfg(test)]
mod tests {
    use super::PrefillBudget;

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
}
