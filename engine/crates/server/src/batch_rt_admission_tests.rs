//! Interleaved admission with the prefix cache (E2, `5df9f65`) and SRPT
//! pending selection (E3, `507d2c9`). CPU-only: a tracing engine stands in for
//! the GPU so the tests see every token the admission path prefills.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use gpu::spec::{SpecLmEngine, TokenPolicy};
use model::engine_api::LmEngine;

use super::{
    PendingAdmission, PendingAdvance, PrefillBudget, advance_pending_admission, srpt_pending_index,
};
use crate::engine_thread::{EngineJob, EngineSlot};
use crate::prefix_cache::{PrefixCache, PrefixCachePolicy, prefill_with_cache};

const CHUNK: PrefillBudget = PrefillBudget { chunk_tokens: 64 };

/// What the engine holds and how many tokens it was asked to prefill.
#[derive(Default)]
struct Trace {
    ids: Vec<u32>,
    prefilled_tokens: usize,
    fail_restore: bool,
}

/// CPU-only engine with portable snapshots (the token ids themselves).
#[derive(Clone, Default)]
struct TraceEngine(Arc<Mutex<Trace>>);

/// Logits that identify the whole sequence (length and sum), so a duplicated
/// or missing chunk shows up as different logits.
fn logits_for(ids: &[u32]) -> Vec<f32> {
    let sum: u64 = ids.iter().map(|&t| u64::from(t)).sum();
    vec![ids.len() as f32, sum as f32]
}

impl LmEngine for TraceEngine {
    fn reset(&mut self) {
        self.0.lock().unwrap().ids.clear();
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut t = self.0.lock().unwrap();
        t.ids = ids.to_vec();
        t.prefilled_tokens += ids.len();
        Ok(logits_for(&t.ids))
    }
    fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut t = self.0.lock().unwrap();
        t.ids.extend_from_slice(ids);
        t.prefilled_tokens += ids.len();
        Ok(logits_for(&t.ids))
    }
    fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        let mut t = self.0.lock().unwrap();
        t.ids.push(id);
        Ok(logits_for(&t.ids))
    }
    fn vocab(&self) -> usize {
        2
    }
    fn max_context(&self) -> usize {
        4096
    }
    fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
        Some(Box::new(self.0.lock().unwrap().ids.clone()))
    }
    fn prefix_snapshot_bytes(&self, _snap: &dyn std::any::Any) -> usize {
        64
    }
    fn prefix_snapshot_has_kv(&self, _snap: &dyn std::any::Any) -> bool {
        true
    }
    fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
        let mut t = self.0.lock().unwrap();
        if t.fail_restore {
            bail!("restore failed");
        }
        let Some(ids) = snap.downcast_ref::<Vec<u32>>() else {
            bail!("unexpected snapshot type");
        };
        t.ids = ids.clone();
        Ok(())
    }
}

/// The speculative slot reuses the same trace: admission only calls the
/// prefill, continue and restore methods that `SpecLmEngine` delegates to
/// `LmEngine`.
impl SpecLmEngine for TraceEngine {
    fn spec_step(&mut self, _last: u32, _policy: &mut dyn TokenPolicy) -> Result<Vec<u32>> {
        bail!("admission never decodes")
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn trace_spec_slot() -> (EngineSlot, Arc<Mutex<Trace>>) {
    let engine = TraceEngine::default();
    let trace = Arc::clone(&engine.0);
    (EngineSlot::Spec(Box::new(engine)), trace)
}

fn trace_slot() -> (EngineSlot, Arc<Mutex<Trace>>) {
    let engine = TraceEngine::default();
    let trace = Arc::clone(&engine.0);
    (EngineSlot::Plain(Box::new(engine)), trace)
}

/// Stores `prompt` in `cache` through a cold prefill on a throwaway engine.
fn prime(cache: &mut PrefixCache, prompt: &[u32]) {
    let mut warm = TraceEngine::default();
    let (_, cached) =
        prefill_with_cache(&mut warm, prompt, None, None, cache).expect("cold prefill");
    assert_eq!(cached, 0, "priming must be a cold prefill");
}

fn pending(slot: u32, prompt: Vec<u32>) -> PendingAdmission {
    PendingAdmission::new(slot, EngineJob::for_test(prompt))
}

/// Advances `p` until it completes; returns the final logits and the number
/// of advance calls it took.
fn run_to_completion(
    engine: &mut EngineSlot,
    p: &mut PendingAdmission,
    cache: &mut PrefixCache,
) -> (Vec<f32>, usize) {
    for step in 1..=64 {
        match advance_pending_admission(engine, p, CHUNK, cache).expect("advance") {
            PendingAdvance::Partial => {}
            PendingAdvance::Complete(done) => return (done.logits, step),
        }
    }
    panic!("admission did not complete in 64 steps");
}

#[test]
fn interleaved_admission_exact_cache_hit_completes_without_prefill() {
    let prompt: Vec<u32> = (1..=200).collect();
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    prime(&mut cache, &prompt);
    let (mut engine, trace) = trace_slot();
    let mut p = pending(0, prompt.clone());

    let (logits, steps) = run_to_completion(&mut engine, &mut p, &mut cache);

    assert_eq!(steps, 1, "an exact hit completes on the first step");
    assert_eq!(logits, logits_for(&prompt));
    let t = trace.lock().unwrap();
    assert_eq!(t.prefilled_tokens, 0, "an exact hit must not prefill");
    assert_eq!(t.ids, prompt);
}

#[test]
fn interleaved_admission_falls_back_to_chunked_prefill_when_restore_fails() {
    let prompt: Vec<u32> = (1..=200).collect();
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    prime(&mut cache, &prompt);
    let (mut engine, trace) = trace_slot();
    trace.lock().unwrap().fail_restore = true;
    let mut p = pending(0, prompt.clone());

    let (logits, steps) = run_to_completion(&mut engine, &mut p, &mut cache);

    // 200 tokens in 64-token chunks: 64 + 64 + 64 + 8.
    assert_eq!(steps, 4, "a failed restore falls back to chunked prefill");
    assert_eq!(logits, logits_for(&prompt));
    let t = trace.lock().unwrap();
    assert_eq!(t.prefilled_tokens, prompt.len());
    assert_eq!(t.ids, prompt);
}

#[test]
fn interleaved_admission_cache_miss_prefills_each_token_once() {
    let prompt: Vec<u32> = (1..=200).collect();
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let (mut engine, trace) = trace_slot();
    let mut p = pending(0, prompt.clone());

    let first = advance_pending_admission(&mut engine, &mut p, CHUNK, &mut cache).expect("advance");
    assert!(matches!(first, PendingAdvance::Partial));
    assert_eq!(
        trace.lock().unwrap().prefilled_tokens,
        64,
        "a miss must prefill one chunk per step, not the whole prompt"
    );

    let (logits, _) = run_to_completion(&mut engine, &mut p, &mut cache);
    assert_eq!(logits, logits_for(&prompt));
    let t = trace.lock().unwrap();
    assert_eq!(t.prefilled_tokens, prompt.len());
    assert_eq!(t.ids, prompt);
}

#[test]
fn interleaved_admission_extend_hit_prefills_only_the_delta_once() {
    let sys: Vec<u32> = (1..=128).collect();
    let prompt: Vec<u32> = sys.iter().copied().chain(500..564).collect();
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    prime(&mut cache, &sys);
    let (mut engine, trace) = trace_slot();
    let mut p = pending(0, prompt.clone());

    let (logits, _) = run_to_completion(&mut engine, &mut p, &mut cache);

    let t = trace.lock().unwrap();
    assert_eq!(t.ids, prompt, "the KV must hold the prompt exactly once");
    assert_eq!(logits, logits_for(&prompt));
    assert_eq!(t.prefilled_tokens, prompt.len() - sys.len());
}

#[test]
fn interleaved_spec_admission_extend_hit_restores_and_prefills_only_the_delta() {
    let sys: Vec<u32> = (1..=128).collect();
    let prompt: Vec<u32> = sys.iter().copied().chain(500..564).collect();
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    prime(&mut cache, &sys);
    let (mut engine, trace) = trace_spec_slot();
    let mut p = pending(0, prompt.clone());

    let (logits, _) = run_to_completion(&mut engine, &mut p, &mut cache);

    let t = trace.lock().unwrap();
    assert_eq!(t.ids, prompt, "the KV must hold the prompt exactly once");
    assert_eq!(logits, logits_for(&prompt));
    assert_eq!(t.prefilled_tokens, prompt.len() - sys.len());
}

#[test]
fn interleaved_spec_admission_skips_the_cache_outside_exact_policy() {
    let prompt: Vec<u32> = (1..=200).collect();
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Radix);
    prime(&mut cache, &prompt);
    let (mut engine, trace) = trace_spec_slot();
    let mut p = pending(0, prompt.clone());

    let (logits, steps) = run_to_completion(&mut engine, &mut p, &mut cache);

    // RX2b: the speculative path restores only under Exact, so a Radix cache
    // holding the whole prompt still gives a cold chunked prefill.
    assert_eq!(steps, 4, "200 tokens in 64-token chunks");
    assert_eq!(logits, logits_for(&prompt));
    let t = trace.lock().unwrap();
    assert_eq!(t.prefilled_tokens, prompt.len());
    assert_eq!(t.ids, prompt);
}

#[test]
fn srpt_picks_fewest_remaining_tokens_and_keeps_arrival_order_on_ties() {
    let mut queue: VecDeque<PendingAdmission> = VecDeque::new();
    assert_eq!(srpt_pending_index(&queue), 0, "an empty queue gives 0");

    queue.push_back(pending(0, (0..300).collect()));
    queue.push_back(pending(1, (0..120).collect()));
    queue.push_back(pending(2, (0..50).collect()));
    queue.push_back(pending(3, (0..50).collect()));
    assert_eq!(
        srpt_pending_index(&queue),
        2,
        "shortest prompt first; of two equal prompts the earlier one wins"
    );

    // Remaining tokens decide, not prompt length: 300 - 280 = 20 < 50.
    queue[0].prefilled = 280;
    assert_eq!(srpt_pending_index(&queue), 0);
}
