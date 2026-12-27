//! Interleaved admission with the prefix cache (E2, `5df9f65`) and SRPT
//! pending selection (E3, `507d2c9`). CPU-only: a tracing engine stands in for
//! the GPU so the tests see every token the admission path prefills.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use gpu::spec::{SpecLmEngine, TokenPolicy};
use model::engine_api::LmEngine;

use super::{
    PendingAdmission, PendingAdvance, PrefillBudget, advance_pending_admission,
    chunked_store_enabled, srpt_pending_index,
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

/// Cached entries as `(prompt, logits)`, in store order.
fn entries(cache: &PrefixCache) -> Vec<(Vec<u32>, Vec<f32>)> {
    cache
        .slots
        .iter()
        .map(|s| (s.prompt_ids.clone(), s.logits.clone()))
        .collect()
}

/// A 200-token prompt whose system checkpoint is at 128.
fn checkpointed(slot: u32) -> PendingAdmission {
    let mut p = pending(slot, (1..=200).collect());
    p.job.as_mut().expect("job").request.prefix_checkpoint_len = Some(128);
    p
}

fn admit(engine: &mut EngineSlot, cache: &mut PrefixCache) {
    run_to_completion(engine, &mut checkpointed(0), cache);
}

/// Admits the same prompt again and returns the tokens that prefilled.
fn next_turn(engine: &mut EngineSlot, trace: &Mutex<Trace>, cache: &mut PrefixCache) -> usize {
    let before = trace.lock().unwrap().prefilled_tokens;
    admit(engine, cache);
    trace.lock().unwrap().prefilled_tokens - before
}

#[test]
fn interleaved_admission_stores_prefix_checkpoint() {
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let (mut engine, _) = trace_slot();
    admit(&mut engine, &mut cache);
    let prompt: Vec<u32> = (1..=200).collect();
    assert_eq!(
        entries(&cache),
        vec![
            (prompt[..128].to_vec(), logits_for(&prompt[..128])),
            (prompt.clone(), logits_for(&prompt)),
        ]
    );
}

#[test]
fn interleaved_next_turn_restores_stored_prefix() {
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let (mut engine, trace) = trace_slot();
    admit(&mut engine, &mut cache);
    assert_eq!(next_turn(&mut engine, &trace, &mut cache), 0);
}

#[test]
fn interleaved_spec_admission_stores_exact_prefix() {
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let (mut engine, _) = trace_spec_slot();
    admit(&mut engine, &mut cache);
    let lens: Vec<usize> = entries(&cache).iter().map(|e| e.0.len()).collect();
    assert_eq!(lens, vec![128, 200]);
}

#[test]
fn interleaved_spec_admission_stores_nothing_off_exact() {
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Radix);
    let (mut engine, _) = trace_spec_slot();
    admit(&mut engine, &mut cache);
    assert!(entries(&cache).is_empty());
}

#[test]
fn interleaved_admission_stores_same_entries_as_blocking() {
    let prompt: Vec<u32> = (1..=200).collect();
    let mut blocking = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let mut lm = TraceEngine::default();
    prefill_with_cache(&mut lm, &prompt, Some(128), None, &mut blocking).expect("blocking prefill");
    let mut chunked = PrefixCache::for_test(PrefixCachePolicy::Exact);
    admit(&mut trace_slot().0, &mut chunked);
    assert_eq!(entries(&chunked), entries(&blocking));
}

#[test]
fn interleaved_spec_next_turn_restores_stored_prefix() {
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let (mut engine, trace) = trace_spec_slot();
    admit(&mut engine, &mut cache);
    assert_eq!(next_turn(&mut engine, &trace, &mut cache), 0);
}

#[test]
fn interleaved_admission_stores_nothing_with_flag_off() {
    assert!(chunked_store_enabled(None) && chunked_store_enabled(Some("1")));
    assert!(!chunked_store_enabled(Some("0")));
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let mut p = checkpointed(0);
    p.store_prefix = false;
    run_to_completion(&mut trace_slot().0, &mut p, &mut cache);
    assert!(entries(&cache).is_empty());
}

#[test]
fn a_shorter_arrival_waits_for_the_started_admission() {
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    let (mut engine, _) = trace_slot();
    let mut queue = VecDeque::from([pending(0, (1..=200).collect())]);
    advance_pending_admission(&mut engine, &mut queue[0], CHUNK, &mut cache).expect("advance");
    queue.push_back(pending(1, (1..=50).collect()));
    assert_eq!(srpt_pending_index(&queue), 0);
}

#[test]
fn interleaved_single_active_slot_waits_for_second_before_batch_step() {
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::mpsc as tokio_mpsc;

    struct GuardBatchEngine {
        slot_tokens: Vec<u32>,
        min_batch_rows: Arc<Mutex<usize>>,
        batch_calls: Arc<AtomicUsize>,
    }
    impl LmEngine for GuardBatchEngine {
        fn reset(&mut self) {}
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
            Ok(logits_for(ids))
        }
        fn decode(&mut self, _id: u32) -> Result<Vec<f32>> {
            Ok(vec![0.0, 10.0])
        }
        fn vocab(&self) -> usize {
            2
        }
        fn max_context(&self) -> usize {
            4096
        }
        fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
            Some(Box::new(1u32))
        }
        fn prefix_snapshot_bytes(&self, _snap: &dyn std::any::Any) -> usize {
            16
        }
        fn prefix_snapshot_has_kv(&self, _snap: &dyn std::any::Any) -> bool {
            true
        }
        fn restore_prefix_snapshot(&mut self, _snap: &dyn std::any::Any) -> Result<()> {
            Ok(())
        }
        fn batch_import_snapshot(&mut self, slot: usize, _snap: &dyn std::any::Any) -> Result<()> {
            if self.slot_tokens.len() <= slot {
                self.slot_tokens.resize(slot + 1, 0);
            }
            self.slot_tokens[slot] = 1;
            Ok(())
        }
        fn batch_export_snapshot(&self, _slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
            Some(Box::new(1u32))
        }
        fn batch_step_argmax(&mut self, slot_ids: &[u32], _token_ids: &[u32]) -> Result<Vec<u32>> {
            assert!(
                slot_ids.len() >= 2,
                "batch_step_argmax called with {} slot(s)",
                slot_ids.len()
            );
            let mut m = self.min_batch_rows.lock().unwrap();
            *m = (*m).min(slot_ids.len());
            self.batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![1u32; slot_ids.len()])
        }
        fn batch_step_logits(
            &mut self,
            slot_ids: &[u32],
            _token_ids: &[u32],
        ) -> Result<Vec<Vec<f32>>> {
            assert!(
                slot_ids.len() >= 2,
                "batch_step_logits called with {} slot(s)",
                slot_ids.len()
            );
            let mut m = self.min_batch_rows.lock().unwrap();
            *m = (*m).min(slot_ids.len());
            self.batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![vec![0.0, 10.0]; slot_ids.len()])
        }
        fn batch_step_spec_verify(
            &mut self,
            slot_ids: &[u32],
            _last_tokens: &[u32],
            _max_depth: usize,
        ) -> Result<Vec<Vec<u32>>> {
            assert!(
                slot_ids.len() >= 2,
                "batch_step_spec_verify called with {} slot(s)",
                slot_ids.len()
            );
            let mut m = self.min_batch_rows.lock().unwrap();
            *m = (*m).min(slot_ids.len());
            self.batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![vec![1u32]; slot_ids.len()])
        }
    }

    let min_batch_rows = Arc::new(Mutex::new(usize::MAX));
    let batch_calls = Arc::new(AtomicUsize::new(0));
    let mut engine = EngineSlot::Plain(Box::new(GuardBatchEngine {
        slot_tokens: Vec::new(),
        min_batch_rows: Arc::clone(&min_batch_rows),
        batch_calls: Arc::clone(&batch_calls),
    }));
    let (_tx, rx) = std::sync::mpsc::channel::<EngineJob>();
    let queued = Arc::new(AtomicUsize::new(0));
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);

    let mk_job = |max_tokens: usize| {
        let mut j = EngineJob::for_test(vec![1, 2, 3]);
        j.request.max_tokens = max_tokens.max(1);
        let (etx, erx) = tokio_mpsc::channel(16);
        j.events = etx;
        (j, erx)
    };

    let (j1, mut r1) = mk_job(2);
    let (j2, mut r2) = mk_job(3);
    super::run_batch_wave(
        &mut engine,
        vec![j1, j2],
        &rx,
        &queued,
        4,
        16,
        4,
        &mut cache,
    );

    for (label, erx, expected_len) in [("j1", &mut r1, 2usize), ("j2", &mut r2, 3usize)] {
        let mut got = None;
        while let Ok(ev) = erx.try_recv() {
            match ev {
                crate::engine_thread::EngineEvent::Finished(out) => got = Some(out.generated_ids),
                crate::engine_thread::EngineEvent::Error(e) => panic!("{label} error: {e}"),
                _ => {}
            }
        }
        assert_eq!(got.map(|v| v.len()), Some(expected_len), "{label} len");
    }
    if batch_calls.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        assert!(*min_batch_rows.lock().unwrap() >= 2);
    }
}

#[test]
fn adaptive_chunk_isolates_prefill_time_from_restore_overhead() {
    struct SlowRestoreEngine {
        ids: Vec<u32>,
    }
    impl LmEngine for SlowRestoreEngine {
        fn reset(&mut self) {
            self.ids.clear();
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
            self.ids = ids.to_vec();
            Ok(logits_for(&self.ids))
        }
        fn prefill_continue(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
            self.ids.extend_from_slice(ids);
            Ok(logits_for(&self.ids))
        }
        fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
            self.ids.push(id);
            Ok(logits_for(&self.ids))
        }
        fn vocab(&self) -> usize {
            2
        }
        fn max_context(&self) -> usize {
            4096
        }
        fn take_full_prefix_snapshot(&self) -> Option<Box<dyn std::any::Any + Send>> {
            Some(Box::new(self.ids.clone()))
        }
        fn prefix_snapshot_bytes(&self, _snap: &dyn std::any::Any) -> usize {
            64
        }
        fn prefix_snapshot_has_kv(&self, _snap: &dyn std::any::Any) -> bool {
            true
        }
        fn restore_prefix_snapshot(&mut self, snap: &dyn std::any::Any) -> Result<()> {
            std::thread::sleep(std::time::Duration::from_millis(40));
            let Some(ids) = snap.downcast_ref::<Vec<u32>>() else {
                bail!("unexpected snapshot type");
            };
            self.ids = ids.clone();
            Ok(())
        }
    }

    let prefix: Vec<u32> = (1..=128).collect();
    let mut prompt = prefix.clone();
    prompt.extend(129..=192);
    let mut cache = PrefixCache::for_test(PrefixCachePolicy::Exact);
    prime(&mut cache, &prefix);

    let mut engine = EngineSlot::Plain(Box::new(SlowRestoreEngine { ids: Vec::new() }));
    let mut p = pending(0, prompt);
    let wall_t0 = std::time::Instant::now();
    advance_pending_admission(&mut engine, &mut p, CHUNK, &mut cache).expect("advance");
    let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(p.last_chunk_prefilled, 64);
    assert!(
        wall_ms >= 35.0,
        "expected restore sleep in wall time, got {wall_ms:.2} ms"
    );
    assert!(
        p.last_chunk_prefill_ms < 25.0,
        "restore overhead leaked into last_chunk_prefill_ms={:.2} ms (wall={wall_ms:.2} ms)",
        p.last_chunk_prefill_ms
    );
}
