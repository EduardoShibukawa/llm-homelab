//! Lightweight `/metrics` JSON observability registry for `server`.
//!
//! Tracks process uptime, CPU time and load average, memory pressure and
//! memory/swap snapshots (probed on demand, never on the hot decode path),
//! request outcome counters, GPU busy time, and GPU out-of-memory error
//! counts. All OS probes use native `libc`/`mach2` syscalls instead of spawning
//! `ps`/`sysctl`/`pgrep`, which are sandbox-restricted on macOS.

use std::ffi::CString;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gpu::host_prof;
use serde::Serialize;

/// Recent prefill latency window (ms), race-free snapshot.
#[derive(Debug, Clone, Serialize, Default)]
pub struct PrefillRecentSnapshot {
    pub count: u64,
    pub last_ms: Option<f64>,
    pub avg_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub max_ms: Option<f64>,
}

/// Recent queue-wait window (ms), race-free snapshot.
#[derive(Debug, Clone, Serialize, Default)]
pub struct QueueWaitRecentSnapshot {
    pub count: u64,
    pub last_ms: Option<f64>,
    pub avg_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub max_ms: Option<f64>,
}

/// Recent decode/spec aggregates (best-effort, updated at request/wave end).
#[derive(Debug, Clone, Serialize, Default)]
pub struct DecodeRecentSnapshot {
    pub decode_tok_s_last: Option<f64>,
    pub decode_tok_s_avg_recent: Option<f64>,
    pub accept_rate_last: Option<f64>,
    pub accept_rate_avg_recent: Option<f64>,
    pub rollbacks_last: Option<u64>,
    pub rollbacks_total: u64,
    pub spec_steps_total: u64,
}

/// Time from wave start to first decoded token (ms) for one admitted slot.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SlotFirstToken {
    pub slot: u32,
    pub first_token_ms: f64,
}

/// Batch wave / scheduler counters (critical for 0-tok wave diagnosis).
#[derive(Debug, Clone, Serialize, Default)]
pub struct WaveSnapshot {
    pub waves_total: u64,
    /// Count of scheduler waves that produced 0 tokens.
    ///
    /// A 0-tok wave means the wave ran (and cost wall time) without emitting
    /// any token — typically a cancelled/aborted request or an empty batch.
    /// A rising count with non-trivial wall time points at wasted GPU work,
    /// so it is a key signal when diagnosing batch-mode throughput.
    pub waves_zero_tok_total: u64,
    pub last_wave_wall_ms: Option<f64>,
    pub last_wave_batch_toks: Option<u64>,
    pub last_wave_steps: Option<u64>,
    /// Wall time (ms) of the most recent 0-tok wave.
    ///
    /// Pairs with `waves_zero_tok_total`: it quantifies how much time the
    /// last wasted wave consumed, distinguishing a cheap no-op wave from one
    /// that burned a full wave budget for nothing.
    pub last_zero_tok_wave_wall_ms: Option<f64>,
    /// Admission/prefill time (ms) of the most recent wave: total time spent
    /// in `admit_batch_slot` and chunked prefill during the wave.
    ///
    /// Pairs with `last_wave_steps` to disambiguate 0-tok waves: high
    /// prefill with 0 steps means the wave burned time on admission without
    /// decoding (cancelled requests, immediate completions, single-slot
    /// drains), not on a decode stall.
    pub last_wave_prefill_ms: Option<f64>,
    /// Slots successfully admitted during the most recent wave.
    pub last_wave_admitted: Option<u64>,
    /// Subset of `waves_zero_tok_total`: 0-tok waves with 0 decode steps
    /// that still did admission/prefill work (`admitted > 0` or
    /// `prefill_ms > 0`). Separates "prefill-only" waves from truly empty
    /// waves (no jobs at all) and from decode anomalies (steps > 0 with
    /// 0 tokens). Waves that decoded off the batch path (legacy fallback or
    /// single-slot drain) are excluded: their decode is visible via
    /// `last_wave_legacy_toks` / `last_wave_drain_toks`.
    pub waves_prefill_only_total: u64,
    /// Completion tokens produced during the most recent wave by jobs that
    /// ran through the legacy single-job path instead of the batch pool
    /// (over-cap or vision jobs executed by `run_job`). Non-zero means the
    /// wave did decode work even when `last_wave_batch_toks` is 0.
    pub last_wave_legacy_toks: Option<u64>,
    /// Tokens produced during the most recent wave by the single-slot drain
    /// path (trunk AR decode of the last remaining slot), which does not use
    /// `batch_step` and is therefore invisible to `last_wave_steps`.
    pub last_wave_drain_toks: Option<u64>,
    /// Blocking-admission prefill throughput (tok/s) in the last wave.
    pub last_wave_blocking_prefill_tok_s: Option<f64>,
    /// Interleaved-chunk prefill throughput (tok/s) in the last wave.
    pub last_wave_interleaved_prefill_tok_s: Option<f64>,
    /// Combined prefill throughput (tok/s) across modes in the last wave.
    pub last_wave_prefill_tok_s: Option<f64>,
    /// Estimated decode steps lost to prefill during active decode in the last wave.
    pub last_wave_decode_steps_lost: Option<u64>,
    /// Time from wave start to first decoded token (ms) for each admitted slot.
    pub last_wave_first_token_ms_by_slot: Vec<SlotFirstToken>,
}

/// Cache counters snapshot.
#[derive(Debug, Clone, Serialize, Default)]
pub struct CacheSnapshot {
    pub ram_hits: u64,
    pub ram_misses: u64,
    pub disk_hits: u64,
    pub disk_misses: u64,
    pub disk_spill_count: u64,
    pub cache_bytes: u64,
    pub cache_max_bytes: u64,
    pub cache_mb: f64,
    pub cache_pct: Option<f64>,
    pub prefix_pages: u64,
    pub hits_shared_pages: u64,
    pub hits_host_copy: u64,
    pub evictions_by_slots: u64,
}

/// Admission/rejection counters (batch_rt admission path).
#[derive(Debug, Clone, Serialize, Default)]
pub struct AdmissionSnapshot {
    pub admit_ok: u64,
    pub reject_over_cap: u64,
    pub reject_budget: u64,
    pub reject_swap: u64,
    pub legacy_fallback_text: u64,
    pub legacy_fallback_vision: u64,
    pub max_tokens_clamped: u64,
    pub reject_budget_too_small: u64,
    pub preempted_total: u64,
    pub preempt_requeued_total: u64,
    pub queued_total: u64,
}

/// Batch cap resolution (requested vs effective) exposed for observability.
#[derive(Debug, Clone, Serialize, Default)]
pub struct CapSnapshot {
    pub cap_requested: u64,
    pub cap_effective: u64,
    pub cap_clamped: bool,
    pub supported_caps: Vec<u64>,
}

/// Per-store memory ledger snapshot (MiB), for diagnosing memory growth across
/// trunk KV, batch pool (contiguous and pages), prefix cache, workspace and
/// transient snapshot copies (LH-I001-S02 AC-1).
#[derive(Debug, Clone, Serialize, Default)]
pub struct MemoryLedgerSnapshot {
    pub trunk_kv_mb: f64,
    pub batch_pool_contiguous_mb: f64,
    pub batch_pool_pages_reserved_mb: f64,
    pub batch_pool_pages_used_mb: f64,
    pub batch_pool_pages_free_mb: f64,
    pub prefix_cache_mb: f64,
    pub prefill_workspace_mb: f64,
    pub snapshot_copies_mb: f64,
    pub total_mb: f64,
}

/// Runtime/batch structured counters exposed under `/metrics.runtime`.
#[derive(Debug, Clone, Serialize, Default)]
pub struct RuntimeSnapshot {
    pub queue_depth: u64,
    pub active_slots: u64,
    pub free_slots: u64,
    pub max_batch_slots: u64,
    pub cache: CacheSnapshot,
    pub prefill_ms_recent: Option<PrefillRecentSnapshot>,
    pub queue_wait_ms_recent: Option<QueueWaitRecentSnapshot>,
    pub decode_recent: Option<DecodeRecentSnapshot>,
    pub waves: WaveSnapshot,
    pub admission: AdmissionSnapshot,
    pub cap: CapSnapshot,
    pub memory_ledger: MemoryLedgerSnapshot,
}

const RECENT_WINDOW: usize = 32;

#[derive(Debug, Default)]
struct RecentWindow {
    vals: std::collections::VecDeque<f64>,
}

impl RecentWindow {
    fn push(&mut self, v: f64) {
        if self.vals.len() >= RECENT_WINDOW {
            self.vals.pop_front();
        }
        self.vals.push_back(v);
    }
    fn avg(&self) -> Option<f64> {
        if self.vals.is_empty() {
            None
        } else {
            Some(self.vals.iter().sum::<f64>() / self.vals.len() as f64)
        }
    }
    fn last(&self) -> Option<f64> {
        self.vals.back().copied()
    }
    fn max(&self) -> Option<f64> {
        self.vals
            .iter()
            .copied()
            .fold(None, |a, b| Some(a.map_or(b, |a| a.max(b))))
    }
    fn p95(&self) -> Option<f64> {
        if self.vals.is_empty() {
            return None;
        }
        let mut s: Vec<f64> = self.vals.iter().copied().collect();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((s.len() as f64) * 0.95).ceil() as usize;
        s.get(idx.saturating_sub(1).min(s.len() - 1)).copied()
    }
    fn len(&self) -> u64 {
        self.vals.len() as u64
    }
}

#[derive(Debug, Default)]
struct RuntimeState {
    queue_depth: u64,
    active_slots: u64,
    free_slots: u64,
    max_batch_slots: u64,
    cache_ram_hits: u64,
    cache_ram_misses: u64,
    cache_disk_hits: u64,
    cache_disk_misses: u64,
    disk_spill_count: u64,
    admit_ok: u64,
    reject_over_cap: u64,
    reject_budget: u64,
    reject_swap: u64,
    legacy_fallback_text: u64,
    legacy_fallback_vision: u64,
    max_tokens_clamped: u64,
    reject_budget_too_small: u64,
    preempted_total: u64,
    preempt_requeued_total: u64,
    queued_total: u64,
    cap_requested: u64,
    cap_effective: u64,
    cap_clamped: bool,
    cache_bytes: u64,
    cache_max_bytes: u64,
    prefix_pages: u64,
    hits_shared_pages: u64,
    hits_host_copy: u64,
    evictions_by_slots: u64,
    prefill_ms: RecentWindow,
    queue_wait_ms: RecentWindow,
    decode_tok_s: RecentWindow,
    accept_rate: RecentWindow,
    last_accept_rate: Option<f64>,
    last_decode_tok_s: Option<f64>,
    last_rollbacks: Option<u64>,
    rollbacks_total: u64,
    spec_steps_total: u64,
    waves_total: u64,
    waves_zero_tok_total: u64,
    last_wave_wall_ms: Option<f64>,
    last_wave_batch_toks: Option<u64>,
    last_wave_steps: Option<u64>,
    last_zero_tok_wave_wall_ms: Option<f64>,
    last_wave_prefill_ms: Option<f64>,
    last_wave_admitted: Option<u64>,
    waves_prefill_only_total: u64,
    last_wave_legacy_toks: Option<u64>,
    last_wave_drain_toks: Option<u64>,
    last_wave_blocking_prefill_tok_s: Option<f64>,
    last_wave_interleaved_prefill_tok_s: Option<f64>,
    last_wave_prefill_tok_s: Option<f64>,
    last_wave_decode_steps_lost: Option<u64>,
    last_wave_first_token_ms_by_slot: Vec<SlotFirstToken>,
    trunk_kv_bytes: u64,
    batch_pool_contiguous_bytes: u64,
    batch_pool_pages_reserved_bytes: u64,
    batch_pool_pages_used_bytes: u64,
    prefill_workspace_bytes: u64,
    snapshot_copies_bytes: u64,
}

/// Global runtime metrics (batch/cache/decode) updated by server hot/cold paths.
/// Updates use atomics or a short mutex; snapshot is race-free (copies under lock).
pub struct RuntimeMetrics {
    inner: Mutex<RuntimeState>,
}

impl Default for RuntimeMetrics {
    fn default() -> Self {
        Self {
            inner: Mutex::new(RuntimeState::default()),
        }
    }
}

impl RuntimeMetrics {
    pub fn global() -> &'static Self {
        static G: OnceLock<RuntimeMetrics> = OnceLock::new();
        G.get_or_init(Self::default)
    }

    pub fn set_queue_depth(&self, depth: u64) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.queue_depth = depth;
    }
    pub fn set_slots(&self, active: u64, free: u64, max_batch: u64) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.active_slots = active;
        st.free_slots = free;
        st.max_batch_slots = max_batch;
    }
    pub fn active_slots(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_slots
    }
    pub fn max_batch_slots(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .max_batch_slots
    }
    pub fn record_cache_ram_hit(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cache_ram_hits += 1;
    }
    pub fn record_cache_ram_miss(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cache_ram_misses += 1;
    }
    pub fn record_cache_disk_hit(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cache_disk_hits += 1;
    }
    pub fn record_cache_disk_miss(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cache_disk_misses += 1;
    }
    pub fn record_disk_spill(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.disk_spill_count += 1;
    }
    pub fn record_cache_state(&self, bytes: u64, max_bytes: u64) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cache_bytes = bytes;
        st.cache_max_bytes = max_bytes;
    }
    pub fn record_admit_ok(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.admit_ok += 1;
    }
    pub fn record_reject_over_cap(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.reject_over_cap += 1;
    }
    pub fn record_reject_budget(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.reject_budget += 1;
    }
    pub fn record_reject_swap(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.reject_swap += 1;
    }
    pub fn record_legacy_fallback_text(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.legacy_fallback_text += 1;
    }
    pub fn record_legacy_fallback_vision(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.legacy_fallback_vision += 1;
    }

    pub fn record_max_tokens_clamped(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.max_tokens_clamped += 1;
    }

    pub fn record_reject_budget_too_small(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.reject_budget_too_small += 1;
    }

    pub fn record_preempted(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.preempted_total += 1;
    }
    pub fn record_preempt_requeued(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.preempt_requeued_total += 1;
    }
    pub fn record_queued(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.queued_total += 1;
    }
    pub fn record_cap_config(&self, requested: usize, effective: usize, clamped: bool) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cap_requested = requested as u64;
        st.cap_effective = effective as u64;
        st.cap_clamped = clamped;
    }
    pub fn record_prefill_ms(&self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.prefill_ms.push(ms);
    }
    pub fn record_queue_wait_ms(&self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.queue_wait_ms.push(ms);
    }
    pub fn record_decode_tok_s(&self, tok_s: f64) {
        if !tok_s.is_finite() || tok_s < 0.0 {
            return;
        }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.last_decode_tok_s = Some(tok_s);
        st.decode_tok_s.push(tok_s);
    }
    pub fn record_spec_stats(&self, accept_rate: f64, rollbacks: u64, steps: u64) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if accept_rate.is_finite() {
            st.last_accept_rate = Some(accept_rate);
            st.accept_rate.push(accept_rate);
        }
        st.last_rollbacks = Some(rollbacks);
        st.rollbacks_total = st.rollbacks_total.saturating_add(rollbacks);
        st.spec_steps_total = st.spec_steps_total.saturating_add(steps);
    }
    pub fn record_wave(
        &self,
        wall_ms: f64,
        batch_toks: u64,
        steps: u64,
        prefill_ms: f64,
        admitted: u64,
        legacy_toks: u64,
        drain_toks: u64,
    ) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.waves_total += 1;
        st.last_wave_wall_ms = Some(wall_ms);
        st.last_wave_batch_toks = Some(batch_toks);
        st.last_wave_steps = Some(steps);
        st.last_wave_prefill_ms = Some(prefill_ms);
        st.last_wave_admitted = Some(admitted);
        st.last_wave_legacy_toks = Some(legacy_toks);
        st.last_wave_drain_toks = Some(drain_toks);
        if batch_toks == 0 {
            st.waves_zero_tok_total += 1;
            st.last_zero_tok_wave_wall_ms = Some(wall_ms);
        }
        // 0-tok disambiguation criterion: a wave counts as "prefill-only"
        // when it emitted 0 tokens on every path (batch, legacy fallback and
        // single-slot drain), ran 0 decode steps, and still did
        // admission/prefill work (admitted > 0 or prefill_ms > 0). Truly
        // empty waves (nothing admitted, no prefill) and decode anomalies
        // (steps > 0 with 0 tokens) are excluded, as are waves whose decode
        // ran off the batch path (legacy_toks/drain_toks > 0): those are not
        // prefill-only, the decode simply happened outside `batch_step`.
        if batch_toks == 0
            && steps == 0
            && legacy_toks == 0
            && drain_toks == 0
            && (admitted > 0 || prefill_ms > 0.0)
        {
            st.waves_prefill_only_total += 1;
        }
    }

    pub fn record_wave_prefill(
        &self,
        blocking_tok_s: Option<f64>,
        interleaved_tok_s: Option<f64>,
        total_tok_s: Option<f64>,
        decode_steps_lost: u64,
        first_token_ms_by_slot: Vec<SlotFirstToken>,
    ) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.last_wave_blocking_prefill_tok_s = blocking_tok_s.filter(|v| v.is_finite() && *v >= 0.0);
        st.last_wave_interleaved_prefill_tok_s =
            interleaved_tok_s.filter(|v| v.is_finite() && *v >= 0.0);
        st.last_wave_prefill_tok_s = total_tok_s.filter(|v| v.is_finite() && *v >= 0.0);
        st.last_wave_decode_steps_lost = Some(decode_steps_lost);
        st.last_wave_first_token_ms_by_slot = first_token_ms_by_slot;
    }

    pub fn record_memory_ledger_stores(
        &self,
        trunk_kv_bytes: u64,
        batch_pool_contiguous_bytes: u64,
        batch_pool_pages_reserved_bytes: u64,
        batch_pool_pages_used_bytes: u64,
        prefill_workspace_bytes: u64,
    ) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.trunk_kv_bytes = trunk_kv_bytes;
        st.batch_pool_contiguous_bytes = batch_pool_contiguous_bytes;
        st.batch_pool_pages_reserved_bytes = batch_pool_pages_reserved_bytes;
        st.batch_pool_pages_used_bytes = batch_pool_pages_used_bytes;
        st.prefill_workspace_bytes = prefill_workspace_bytes;
    }

    pub fn record_snapshot_copy_bytes(&self, bytes: u64) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.snapshot_copies_bytes = bytes;
    }

    pub fn record_prefix_page_metrics(
        &self,
        prefix_pages: u64,
        hits_shared_pages_delta: u64,
        hits_host_copy_delta: u64,
        evictions_by_slots_delta: u64,
    ) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.prefix_pages = prefix_pages;
        st.hits_shared_pages = st.hits_shared_pages.saturating_add(hits_shared_pages_delta);
        st.hits_host_copy = st.hits_host_copy.saturating_add(hits_host_copy_delta);
        st.evictions_by_slots = st
            .evictions_by_slots
            .saturating_add(evictions_by_slots_delta);
    }

    pub fn snapshot(&self) -> RuntimeSnapshot {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cache_pct = if st.cache_max_bytes > 0 {
            Some((st.cache_bytes as f64 / st.cache_max_bytes as f64) * 100.0)
        } else {
            None
        };
        let prefill = if st.prefill_ms.len() > 0 {
            Some(PrefillRecentSnapshot {
                count: st.prefill_ms.len(),
                last_ms: st.prefill_ms.last(),
                avg_ms: st.prefill_ms.avg(),
                p95_ms: st.prefill_ms.p95(),
                max_ms: st.prefill_ms.max(),
            })
        } else {
            None
        };
        let queue_wait = if st.queue_wait_ms.len() > 0 {
            Some(QueueWaitRecentSnapshot {
                count: st.queue_wait_ms.len(),
                last_ms: st.queue_wait_ms.last(),
                avg_ms: st.queue_wait_ms.avg(),
                p95_ms: st.queue_wait_ms.p95(),
                max_ms: st.queue_wait_ms.max(),
            })
        } else {
            None
        };
        let decode_recent = if st.last_decode_tok_s.is_some()
            || st.last_accept_rate.is_some()
            || st.rollbacks_total > 0
            || st.spec_steps_total > 0
        {
            Some(DecodeRecentSnapshot {
                decode_tok_s_last: st.last_decode_tok_s,
                decode_tok_s_avg_recent: st.decode_tok_s.avg(),
                accept_rate_last: st.last_accept_rate,
                accept_rate_avg_recent: st.accept_rate.avg(),
                rollbacks_last: st.last_rollbacks,
                rollbacks_total: st.rollbacks_total,
                spec_steps_total: st.spec_steps_total,
            })
        } else {
            None
        };
        RuntimeSnapshot {
            queue_depth: st.queue_depth,
            active_slots: st.active_slots,
            free_slots: st.free_slots,
            max_batch_slots: st.max_batch_slots,
            cache: CacheSnapshot {
                ram_hits: st.cache_ram_hits,
                ram_misses: st.cache_ram_misses,
                disk_hits: st.cache_disk_hits,
                disk_misses: st.cache_disk_misses,
                disk_spill_count: st.disk_spill_count,
                cache_bytes: st.cache_bytes,
                cache_max_bytes: st.cache_max_bytes,
                cache_mb: st.cache_bytes as f64 / (1024.0 * 1024.0),
                cache_pct,
                prefix_pages: st.prefix_pages,
                hits_shared_pages: st.hits_shared_pages,
                hits_host_copy: st.hits_host_copy,
                evictions_by_slots: st.evictions_by_slots,
            },
            prefill_ms_recent: prefill,
            queue_wait_ms_recent: queue_wait,
            decode_recent,
            waves: WaveSnapshot {
                waves_total: st.waves_total,
                waves_zero_tok_total: st.waves_zero_tok_total,
                last_wave_wall_ms: st.last_wave_wall_ms,
                last_wave_batch_toks: st.last_wave_batch_toks,
                last_wave_steps: st.last_wave_steps,
                last_zero_tok_wave_wall_ms: st.last_zero_tok_wave_wall_ms,
                last_wave_prefill_ms: st.last_wave_prefill_ms,
                last_wave_admitted: st.last_wave_admitted,
                waves_prefill_only_total: st.waves_prefill_only_total,
                last_wave_legacy_toks: st.last_wave_legacy_toks,
                last_wave_drain_toks: st.last_wave_drain_toks,
                last_wave_blocking_prefill_tok_s: st.last_wave_blocking_prefill_tok_s,
                last_wave_interleaved_prefill_tok_s: st.last_wave_interleaved_prefill_tok_s,
                last_wave_prefill_tok_s: st.last_wave_prefill_tok_s,
                last_wave_decode_steps_lost: st.last_wave_decode_steps_lost,
                last_wave_first_token_ms_by_slot: st.last_wave_first_token_ms_by_slot.clone(),
            },
            admission: AdmissionSnapshot {
                admit_ok: st.admit_ok,
                reject_over_cap: st.reject_over_cap,
                reject_budget: st.reject_budget,
                reject_swap: st.reject_swap,
                legacy_fallback_text: st.legacy_fallback_text,
                legacy_fallback_vision: st.legacy_fallback_vision,
                max_tokens_clamped: st.max_tokens_clamped,
                reject_budget_too_small: st.reject_budget_too_small,
                preempted_total: st.preempted_total,
                preempt_requeued_total: st.preempt_requeued_total,
                queued_total: st.queued_total,
            },
            cap: CapSnapshot {
                cap_requested: st.cap_requested,
                cap_effective: st.cap_effective,
                cap_clamped: st.cap_clamped,
                supported_caps: gpu::batch_engine::BatchSlotPool::supported_caps()
                    .iter()
                    .map(|&v| v as u64)
                    .collect(),
            },
            memory_ledger: {
                let to_mb = |b: u64| b as f64 / (1024.0 * 1024.0);
                let trunk_kv_mb = to_mb(st.trunk_kv_bytes);
                let batch_pool_contiguous_mb = to_mb(st.batch_pool_contiguous_bytes);
                let batch_pool_pages_reserved_mb = to_mb(st.batch_pool_pages_reserved_bytes);
                let batch_pool_pages_used_mb = to_mb(st.batch_pool_pages_used_bytes);
                let batch_pool_pages_free_mb =
                    (batch_pool_pages_reserved_mb - batch_pool_pages_used_mb).max(0.0);
                let prefix_cache_mb = to_mb(st.cache_bytes);
                let prefill_workspace_mb = to_mb(st.prefill_workspace_bytes);
                let snapshot_copies_mb = to_mb(st.snapshot_copies_bytes);
                let total_mb = trunk_kv_mb
                    + batch_pool_contiguous_mb
                    + batch_pool_pages_used_mb
                    + prefix_cache_mb
                    + prefill_workspace_mb
                    + snapshot_copies_mb;
                MemoryLedgerSnapshot {
                    trunk_kv_mb,
                    batch_pool_contiguous_mb,
                    batch_pool_pages_reserved_mb,
                    batch_pool_pages_used_mb,
                    batch_pool_pages_free_mb,
                    prefix_cache_mb,
                    prefill_workspace_mb,
                    snapshot_copies_mb,
                    total_mb,
                }
            },
        }
    }
}

/// JSON payload returned by `GET /metrics`.
#[derive(Debug, Clone, Serialize)]
pub struct MetricsSnapshot {
    pub uptime_s: f64,
    pub pid: u32,
    pub rss_mb: Option<f64>,
    /// macOS `ri_phys_footprint` in MiB (the metric driving memory pressure).
    pub phys_footprint_mb: Option<f64>,
    /// Accumulated CPU seconds (user + system) since process start.
    pub cpu_time_s: f64,
    /// CPU utilization between the previous snapshot and this one, in percent.
    /// `None` on the first snapshot (no baseline yet).
    pub cpu_percent: Option<f64>,
    pub load_1m: Option<f64>,
    pub load_5m: Option<f64>,
    pub load_15m: Option<f64>,
    pub ncpu: Option<i32>,
    /// `kern.memorystatus_vm_pressure_level`: 1=normal, 2=warn, 4=critical.
    pub memory_pressure_level: Option<i32>,
    /// Free (free + inactive) pages, in MiB.
    pub mem_free_mb: Option<f64>,
    /// Wired pages, in MiB.
    pub mem_wired_mb: Option<f64>,
    /// Compressor pages, in MiB.
    pub mem_compressed_mb: Option<f64>,
    /// GPU busy time between the previous snapshot and this one, in percent.
    /// `None` on the first snapshot (no baseline yet).
    pub gpu_busy_pct: Option<f64>,
    pub swap_total_mb: Option<f64>,
    pub swap_used_mb: Option<f64>,
    pub swap_free_mb: Option<f64>,
    pub serve_process_count: Option<u64>,
    pub requests_total: u64,
    pub requests_ok: u64,
    pub requests_err: u64,
    pub gpu_oom_errors: u64,
    /// Structured runtime counters (queue/slots/cache/prefill/decode/waves).
    pub runtime: RuntimeSnapshot,
}

/// Process-local atomic counters and startup timestamp for `/metrics`.
pub struct MetricsRegistry {
    started_at: Instant,
    requests_total: AtomicU64,
    requests_ok: AtomicU64,
    requests_err: AtomicU64,
    gpu_oom_errors: AtomicU64,
    /// `(wall_instant, cpu_time_s, last_pct)` of the previous snapshot, for `cpu_percent`.
    /// The baseline advances only when a new delta is computed, so two concurrent
    /// pollers don't steal each other's interval (logical race on the delta).
    prev_cpu: Mutex<Option<(Instant, f64, Option<f64>)>>,
    /// `(wall_instant, gpu_busy_ns, last_pct)` of the previous snapshot, for `gpu_busy_pct`.
    prev_gpu: Mutex<Option<(Instant, u64, Option<f64>)>>,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            requests_total: AtomicU64::new(0),
            requests_ok: AtomicU64::new(0),
            requests_err: AtomicU64::new(0),
            gpu_oom_errors: AtomicU64::new(0),
            prev_cpu: Mutex::new(None),
            prev_gpu: Mutex::new(None),
        }
    }

    /// Global process-wide metrics registry.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<MetricsRegistry> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    /// Record an incoming chat completion request.
    pub fn record_request(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a successfully completed request.
    pub fn record_ok(&self) {
        self.requests_ok.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed request and increment `gpu_oom_errors` if the error
    /// message matches known Metal/GPU out-of-memory diagnostics.
    pub fn record_err(&self, message: &str) {
        self.requests_err.fetch_add(1, Ordering::Relaxed);
        if is_gpu_oom_error(message) {
            self.gpu_oom_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Capture a live metrics snapshot, querying lightweight OS probes on demand.
    /// Any probe failure returns `None` (serialized as JSON `null`).
    pub fn snapshot(&self) -> MetricsSnapshot {
        let now = Instant::now();
        let pid = std::process::id();

        let cpu_time_s = process_cpu_time_s();
        let cpu_percent = {
            let mut prev = self.prev_cpu.lock().unwrap_or_else(|e| e.into_inner());
            let (pct, next) = match *prev {
                Some((wall, cpu, last_pct)) => {
                    let wall_delta = now.duration_since(wall).as_secs_f64();
                    // Avoid logical race when two pollers interleave: reuse the last
                    // computed percent for sub-250ms samples instead of shrinking the
                    // baseline window and stealing the next poller's delta. Always
                    // compute the first real pct (last_pct == None) to establish baseline.
                    if wall_delta < 0.25 && last_pct.is_some() {
                        (last_pct, Some((wall, cpu, last_pct)))
                    } else {
                        let cpu_delta = cpu_time_s - cpu;
                        let pct = (wall_delta > 0.0).then(|| (cpu_delta / wall_delta) * 100.0);
                        (pct, Some((now, cpu_time_s, pct)))
                    }
                }
                None => (None, Some((now, cpu_time_s, None))),
            };
            *prev = next;
            pct
        };

        let gpu_busy_ns = host_prof::gpu_busy_ns();
        let gpu_busy_pct = {
            let mut prev = self.prev_gpu.lock().unwrap_or_else(|e| e.into_inner());
            let (pct, next) = match *prev {
                Some((wall, ns, last_pct)) => {
                    let wall_delta = now.duration_since(wall).as_secs_f64();
                    // Same as cpu_percent: always compute the first real pct.
                    if wall_delta < 0.25 && last_pct.is_some() {
                        (last_pct, Some((wall, ns, last_pct)))
                    } else {
                        let ns_delta = gpu_busy_ns.saturating_sub(ns) as f64;
                        let pct =
                            (wall_delta > 0.0).then_some((ns_delta / (wall_delta * 1e9)) * 100.0);
                        (pct, Some((now, gpu_busy_ns, pct)))
                    }
                }
                None => (None, Some((now, gpu_busy_ns, None))),
            };
            *prev = next;
            pct
        };

        let (load_1m, load_5m, load_15m) = probe_loadavg();
        let ncpu = sysctl_value::<i32>("hw.ncpu");
        let memory_pressure_level = sysctl_value::<i32>("kern.memorystatus_vm_pressure_level")
            .and_then(parse_memory_pressure_level);
        let (mem_free_mb, mem_wired_mb, mem_compressed_mb) = probe_vm_statistics64();
        let (swap_total_mb, swap_used_mb, swap_free_mb) = probe_swap_usage_mb();

        MetricsSnapshot {
            uptime_s: self.started_at.elapsed().as_secs_f64(),
            pid,
            rss_mb: probe_rss_mb(pid),
            phys_footprint_mb: probe_phys_footprint_mb(pid),
            cpu_time_s,
            cpu_percent,
            load_1m,
            load_5m,
            load_15m,
            ncpu,
            memory_pressure_level,
            mem_free_mb,
            mem_wired_mb,
            mem_compressed_mb,
            gpu_busy_pct,
            swap_total_mb,
            swap_used_mb,
            swap_free_mb,
            serve_process_count: probe_serve_process_count(),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            requests_ok: self.requests_ok.load(Ordering::Relaxed),
            requests_err: self.requests_err.load(Ordering::Relaxed),
            gpu_oom_errors: self.gpu_oom_errors.load(Ordering::Relaxed),
            runtime: RuntimeMetrics::global().snapshot(),
        }
    }
}

fn is_gpu_oom_error(message: &str) -> bool {
    message.contains("OutOfMemory")
        || message.contains("Insufficient Memory")
        || message.contains("command buffer failed")
}

/// Accumulated CPU time (user + system) of this process, in seconds.
fn process_cpu_time_s() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return 0.0;
    }
    timeval_secs(usage.ru_utime) + timeval_secs(usage.ru_stime)
}

fn timeval_secs(tv: libc::timeval) -> f64 {
    tv.tv_sec as f64 + tv.tv_usec as f64 / 1_000_000.0
}

/// Read a fixed-size sysctl by name into `T` (zeroed, then filled by the kernel).
fn sysctl_value<T>(name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let mut value: T = unsafe { std::mem::zeroed() };
    let mut size = std::mem::size_of::<T>();
    let ret = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            &mut value as *mut T as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 {
        return None;
    }
    Some(value)
}

/// Read a NUL-terminated string sysctl by name (e.g. `vm.swapusage`).
fn sysctl_string(name: &str) -> Option<String> {
    let cname = CString::new(name).ok()?;
    let mut size: usize = 0;
    let ret = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 || size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size];
    let ret = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr() as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 {
        return None;
    }
    if buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok()
}

/// Raw `vm.loadavg` sysctl payload: three fixed-point load averages scaled by
/// `fscale`, matching `struct loadavg` in the Darwin kernel.
#[repr(C)]
#[derive(Clone, Copy)]
struct Loadavg {
    ldavg: [u32; 3],
    fscale: i64,
}

fn probe_loadavg() -> (Option<f64>, Option<f64>, Option<f64>) {
    let Some(la): Option<Loadavg> = sysctl_value("vm.loadavg") else {
        return (None, None, None);
    };
    parse_loadavg(la.ldavg, la.fscale)
}

/// Convert fixed-point `vm.loadavg` values into (1m, 5m, 15m) load averages.
fn parse_loadavg(ldavg: [u32; 3], fscale: i64) -> (Option<f64>, Option<f64>, Option<f64>) {
    if fscale <= 0 {
        return (None, None, None);
    }
    let scale = fscale as f64;
    (
        Some(ldavg[0] as f64 / scale),
        Some(ldavg[1] as f64 / scale),
        Some(ldavg[2] as f64 / scale),
    )
}

/// Map the `kern.memorystatus_vm_pressure_level` value to a readable integer.
/// macOS reports 1 (normal), 2 (warn), or 4 (critical); anything outside that
/// set is treated as unavailable.
fn parse_memory_pressure_level(raw: i32) -> Option<i32> {
    matches!(raw, 1 | 2 | 4).then_some(raw)
}

/// Memory page counts via `host_statistics64` (`free`, `wired`, `compressed`),
/// returned in MiB. Free memory counts free plus inactive (reclaimable) pages.
fn probe_vm_statistics64() -> (Option<f64>, Option<f64>, Option<f64>) {
    let host = unsafe { mach2::mach_init::mach_host_self() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let mut vm: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let kr = unsafe {
        libc::host_statistics64(
            host as libc::host_t,
            libc::HOST_VM_INFO64,
            &mut vm as *mut libc::vm_statistics64 as libc::host_info64_t,
            &mut count,
        )
    };
    if kr != libc::KERN_SUCCESS {
        return (None, None, None);
    }
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
    let pages_to_mb = |pages: u64| pages.saturating_mul(page_size) as f64 / (1024.0 * 1024.0);
    (
        Some(pages_to_mb(
            u64::from(vm.free_count) + u64::from(vm.inactive_count),
        )),
        Some(pages_to_mb(u64::from(vm.wire_count))),
        Some(pages_to_mb(u64::from(vm.compressor_page_count))),
    )
}

fn probe_rss_mb(pid: u32) -> Option<f64> {
    let info = proc_task_info(pid as i32)?;
    Some(info.pti_resident_size as f64 / (1024.0 * 1024.0))
}

/// Process physical memory footprint (`ri_phys_footprint`) via `proc_pid_rusage`.
/// This is the value macOS Jetsam and memory pressure account against.
fn probe_phys_footprint_mb(pid: u32) -> Option<f64> {
    let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid as libc::c_int,
            libc::RUSAGE_INFO_V2,
            &mut info as *mut libc::rusage_info_v2 as *mut libc::rusage_info_t,
        )
    };
    if rc != 0 {
        return None;
    }
    Some(info.ri_phys_footprint as f64 / (1024.0 * 1024.0))
}

/// Raw `vm.swapusage` sysctl payload (matches `struct xsw_usage` on macOS).
#[repr(C)]
#[derive(Clone, Copy)]
struct XswUsage {
    xsu_total: u64,
    xsu_avail: u64,
    xsu_used: u64,
    xsu_pagesize: u32,
    xsu_encrypted: i32,
}

/// Current swap used (MB), for admission guards. Returns None if unavailable.
pub fn swap_used_mb_now() -> Option<f64> {
    probe_swap_usage_mb().1
}

/// Current macOS memory pressure level (1=normal,2=warn,4=critical).
pub fn memory_pressure_level_now() -> Option<i32> {
    sysctl_value::<i32>("kern.memorystatus_vm_pressure_level").and_then(parse_memory_pressure_level)
}

fn probe_swap_usage_mb() -> (Option<f64>, Option<f64>, Option<f64>) {
    if let Some(xsw) = sysctl_value::<XswUsage>("vm.swapusage") {
        return parse_xsw_usage_mb(xsw);
    }
    // Fallback: some environments may expose the formatted string.
    let Some(stdout) = sysctl_string("vm.swapusage") else {
        return (None, None, None);
    };
    parse_macos_swapusage(&stdout)
}

fn parse_xsw_usage_mb(xsw: XswUsage) -> (Option<f64>, Option<f64>, Option<f64>) {
    let to_mb = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
    let total = to_mb(xsw.xsu_total);
    let used = to_mb(xsw.xsu_used);
    let free = to_mb(xsw.xsu_avail);
    (Some(total), Some(used), Some(free))
}

/// Parse macOS `sysctl -n vm.swapusage` output such as:
/// `total = 2048.00M  used = 512.50M  free = 1535.50M  (encrypted)`
fn parse_macos_swapusage(output: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
    (
        extract_swap_field_mb(output, "total"),
        extract_swap_field_mb(output, "used"),
        extract_swap_field_mb(output, "free"),
    )
}

fn extract_swap_field_mb(output: &str, key: &str) -> Option<f64> {
    let tokens: Vec<&str> = output.split_whitespace().collect();
    for i in 0..tokens.len() {
        if tokens[i] == key {
            let raw = if tokens.get(i + 1) == Some(&"=") {
                tokens.get(i + 2).copied()
            } else {
                None
            }?;
            return parse_size_mb(raw);
        } else if let Some(rest) = tokens[i].strip_prefix(key)
            && let Some(val) = rest.strip_prefix('=')
            && !val.is_empty()
        {
            return parse_size_mb(val);
        }
    }
    None
}

fn parse_size_mb(raw: &str) -> Option<f64> {
    let trimmed = raw.trim().trim_end_matches([',', ';']);
    if trimmed.is_empty() {
        return None;
    }
    let last = trimmed.chars().last()?;
    let (num_str, multiplier) = match last {
        'K' | 'k' => (&trimmed[..trimmed.len() - last.len_utf8()], 1.0 / 1024.0),
        'M' | 'm' => (&trimmed[..trimmed.len() - last.len_utf8()], 1.0),
        'G' | 'g' => (&trimmed[..trimmed.len() - last.len_utf8()], 1024.0),
        'B' | 'b' => (
            &trimmed[..trimmed.len() - last.len_utf8()],
            1.0 / (1024.0 * 1024.0),
        ),
        _ => (trimmed, 1.0),
    };
    let value: f64 = num_str.parse().ok()?;
    Some(value * multiplier)
}

/// Fetch `proc_taskinfo` for a pid (used for resident size).
fn proc_task_info(pid: i32) -> Option<libc::proc_taskinfo> {
    let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
    let written = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTASKINFO,
            0,
            &mut info as *mut libc::proc_taskinfo as *mut libc::c_void,
            size,
        )
    };
    if written <= 0 {
        return None;
    }
    Some(info)
}

/// Fetch the process name (`pbi_name`) for a pid, if it is still alive.
fn proc_bsd_name(pid: i32) -> Option<String> {
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let written = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            &mut info as *mut libc::proc_bsdinfo as *mut libc::c_void,
            size,
        )
    };
    if written <= 0 {
        return None;
    }
    let bytes = info
        .pbi_name
        .iter()
        .map(|&b| b as u8)
        .take_while(|&b| b != 0)
        .collect::<Vec<u8>>();
    String::from_utf8(bytes).ok()
}

/// List every live pid via `proc_listallpids`, growing the buffer on demand.
fn list_pids() -> Option<Vec<i32>> {
    let mut byte_capacity = 4096i32;
    loop {
        let mut buf: Vec<i32> = vec![0; (byte_capacity as usize) / std::mem::size_of::<i32>()];
        let written =
            unsafe { libc::proc_listallpids(buf.as_mut_ptr() as *mut libc::c_void, byte_capacity) };
        if written <= 0 {
            return None;
        }
        if written <= byte_capacity {
            buf.truncate(written as usize / std::mem::size_of::<i32>());
            return Some(buf);
        }
        // The kernel reported that more room was needed; retry with that size.
        byte_capacity = written;
    }
}

fn probe_serve_process_count() -> Option<u64> {
    let Some(pids) = list_pids() else {
        // `proc_listallpids` may be sandbox-restricted; the serve process is
        // running, so report at least 1.
        return Some(1);
    };
    let count = pids
        .into_iter()
        .filter(|&pid| pid > 0 && proc_bsd_name(pid).as_deref() == Some("serve"))
        .count() as u64;
    // The current process is `serve`; never report zero while it is running.
    Some(count.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_ok_and_gpu_oom_counters() {
        let registry = MetricsRegistry::new();
        registry.record_request();
        registry.record_ok();

        registry.record_request();
        registry.record_err("ordinary client error");

        registry.record_request();
        registry.record_err("Metal OutOfMemory while allocating KV cache");

        registry.record_request();
        registry.record_err(
            "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)",
        );

        registry.record_request();
        registry.record_err("command buffer failed with status 5");

        let snap = registry.snapshot();
        assert_eq!(snap.requests_total, 5);
        assert_eq!(snap.requests_ok, 1);
        assert_eq!(snap.requests_err, 4);
        assert_eq!(snap.gpu_oom_errors, 3);
    }

    #[test]
    fn record_wave_tracks_prefill_only_waves() {
        let m = RuntimeMetrics::default();

        // Prefill-only 0-tok wave: admitted slots but no decode steps.
        m.record_wave(120.0, 0, 0, 95.0, 2, 0, 0);
        // Truly empty wave: nothing admitted, no steps, no prefill.
        m.record_wave(1.0, 0, 0, 0.0, 0, 0, 0);
        // Normal wave that emitted tokens.
        m.record_wave(50.0, 16, 8, 10.0, 2, 0, 0);
        // 0-tok wave WITH decode steps: decode anomaly, not prefill-only.
        m.record_wave(30.0, 0, 5, 5.0, 1, 0, 0);

        let snap = m.snapshot();
        assert_eq!(snap.waves.waves_total, 4);
        assert_eq!(snap.waves.waves_zero_tok_total, 3);
        assert_eq!(snap.waves.waves_prefill_only_total, 1);
        assert_eq!(snap.waves.last_wave_prefill_ms, Some(5.0));
        assert_eq!(snap.waves.last_wave_admitted, Some(1));
        assert_eq!(snap.waves.last_wave_steps, Some(5));
    }

    #[test]
    fn record_wave_excludes_off_batch_decode_from_prefill_only() {
        let m = RuntimeMetrics::default();

        // 4x8192-style wave: no batch tokens/steps, but 3 over-cap jobs
        // decoded 192 tokens through the legacy single-job path. The wave did
        // decode work, so it must not count as prefill-only.
        m.record_wave(38777.0, 0, 0, 38777.0, 0, 192, 0);
        let snap = m.snapshot();
        assert_eq!(snap.waves.waves_prefill_only_total, 0);
        assert_eq!(snap.waves.last_wave_legacy_toks, Some(192));

        // Single-slot drain emitted tokens outside batch_step: also decode
        // work, not prefill-only.
        m.record_wave(1200.0, 0, 0, 300.0, 1, 0, 64);
        let snap = m.snapshot();
        assert_eq!(snap.waves.waves_prefill_only_total, 0);
        assert_eq!(snap.waves.last_wave_drain_toks, Some(64));

        // Still prefill-only: admitted + prefill work, zero tokens anywhere.
        m.record_wave(900.0, 0, 0, 850.0, 2, 0, 0);
        let snap = m.snapshot();
        assert_eq!(snap.waves.waves_total, 3);
        assert_eq!(snap.waves.waves_prefill_only_total, 1);
    }

    #[test]
    fn parses_macos_swapusage_output() {
        let sample = "total = 2048.00M  used = 512.50M  free = 1535.50M  (encrypted)\n";
        let (total, used, free) = parse_macos_swapusage(sample);
        assert_eq!(total, Some(2048.0));
        assert_eq!(used, Some(512.5));
        assert_eq!(free, Some(1535.5));

        let sample_gb = "total = 4.00G  used = 1.50G  free = 2560.00M  (encrypted)";
        let (total, used, free) = parse_macos_swapusage(sample_gb);
        assert_eq!(total, Some(4096.0));
        assert_eq!(used, Some(1536.0));
        assert_eq!(free, Some(2560.0));

        assert_eq!(parse_macos_swapusage("unparseable"), (None, None, None));
    }

    #[test]
    fn parses_xsw_usage_struct_values() {
        let xsw = XswUsage {
            xsu_total: 4 * 1024 * 1024 * 1024,
            xsu_avail: 1024 * 1024 * 1024,
            xsu_used: 3 * 1024 * 1024 * 1024,
            xsu_pagesize: 16384,
            xsu_encrypted: 1,
        };
        let (total, used, free) = parse_xsw_usage_mb(xsw);
        assert_eq!(total, Some(4096.0));
        assert_eq!(used, Some(3072.0));
        assert_eq!(free, Some(1024.0));
    }

    #[test]
    fn parses_loadavg_fixed_point_values() {
        // fscale = 256; each raw value is the average multiplied by 256.
        assert_eq!(
            parse_loadavg([256, 512, 1024], 256),
            (Some(1.0), Some(2.0), Some(4.0))
        );

        // A non-positive scale is invalid.
        assert_eq!(parse_loadavg([1, 2, 3], 0), (None, None, None));
        assert_eq!(parse_loadavg([1, 2, 3], -1), (None, None, None));
    }

    #[test]
    fn parses_memory_pressure_levels() {
        assert_eq!(parse_memory_pressure_level(1), Some(1));
        assert_eq!(parse_memory_pressure_level(2), Some(2));
        assert_eq!(parse_memory_pressure_level(4), Some(4));
        assert_eq!(parse_memory_pressure_level(0), None);
        assert_eq!(parse_memory_pressure_level(3), None);
        assert_eq!(parse_memory_pressure_level(-1), None);
    }

    #[test]
    fn snapshot_reports_positive_uptime_and_pid() {
        let registry = MetricsRegistry::new();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let snap = registry.snapshot();
        assert!(snap.uptime_s > 0.0);
        assert_eq!(snap.pid, std::process::id());
        assert!(snap.pid > 0);
    }

    #[test]
    fn cpu_percent_is_none_on_first_snapshot_then_some() {
        let registry = MetricsRegistry::new();
        let first = registry.snapshot();
        assert_eq!(first.cpu_percent, None);
        assert_eq!(first.gpu_busy_pct, None);

        std::thread::sleep(std::time::Duration::from_millis(10));
        let second = registry.snapshot();
        assert!(
            second.cpu_percent.is_some(),
            "cpu_percent baseline must be set"
        );
    }

    #[test]
    fn native_probes_return_live_values() {
        let snap = MetricsRegistry::new().snapshot();
        eprintln!(
            "metrics probe: ncpu={:?} pressure={:?} free={:?} wired={:?} compressed={:?} load1={:?} swap_used={:?} rss={:?} serve={:?}",
            snap.ncpu,
            snap.memory_pressure_level,
            snap.mem_free_mb,
            snap.mem_wired_mb,
            snap.mem_compressed_mb,
            snap.load_1m,
            snap.swap_used_mb,
            snap.rss_mb,
            snap.serve_process_count
        );
        assert!(snap.ncpu.is_some(), "hw.ncpu must be readable");
        assert!(snap.load_1m.is_some(), "vm.loadavg must be readable");
        assert!(
            snap.mem_wired_mb.is_some(),
            "host_statistics64 must be readable"
        );
        assert!(snap.swap_used_mb.is_some(), "vm.swapusage must be readable");
    }

    #[test]
    fn metrics_reports_phys_footprint() {
        let snap = MetricsRegistry::new().snapshot();
        let fp = snap
            .phys_footprint_mb
            .expect("phys_footprint_mb must be Some on macOS");
        assert!(fp > 0.0, "phys_footprint_mb must be positive, got {fp}");
    }

    #[test]
    fn memory_ledger_sums_its_stores() {
        const MIB: u64 = 1024 * 1024;
        let m = RuntimeMetrics::default();
        m.record_memory_ledger_stores(128 * MIB, 512 * MIB, 256 * MIB, 64 * MIB, 32 * MIB);
        m.record_cache_state(96 * MIB, 1024 * MIB);
        m.record_snapshot_copy_bytes(16 * MIB);
        let ledger = m.snapshot().memory_ledger;
        let expected_total = 128.0 + 512.0 + 64.0 + 96.0 + 32.0 + 16.0;
        assert!(
            (ledger.total_mb - expected_total).abs() < 1e-6,
            "total_mb={} expected={expected_total}",
            ledger.total_mb
        );
        assert!(
            (ledger.batch_pool_pages_used_mb + ledger.batch_pool_pages_free_mb
                - ledger.batch_pool_pages_reserved_mb)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn metrics_reports_prefix_pages_hits_and_evictions() {
        let m = RuntimeMetrics::default();
        m.record_prefix_page_metrics(12, 3, 1, 2);
        m.record_prefix_page_metrics(8, 2, 0, 1);
        let c = m.snapshot().cache;
        assert_eq!(c.prefix_pages, 8);
        assert_eq!(c.hits_shared_pages, 5);
        assert_eq!(c.hits_host_copy, 1);
        assert_eq!(c.evictions_by_slots, 3);
    }
}
