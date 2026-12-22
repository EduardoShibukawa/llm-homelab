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

/// Batch wave / scheduler counters (critical for 0-tok wave diagnosis).
#[derive(Debug, Clone, Serialize, Default)]
pub struct WaveSnapshot {
    pub waves_total: u64,
    pub waves_zero_tok_total: u64,
    pub last_wave_wall_ms: Option<f64>,
    pub last_wave_batch_toks: Option<u64>,
    pub last_wave_steps: Option<u64>,
    /// The last observed 0-tok wave wall time (ms) — critical signal.
    pub last_zero_tok_wave_wall_ms: Option<f64>,
}

/// Cache counters snapshot.
#[derive(Debug, Clone, Serialize, Default)]
pub struct CacheSnapshot {
    pub ram_hits: u64,
    pub disk_hits: u64,
    pub disk_spill_count: u64,
    pub cache_bytes: u64,
    pub cache_max_bytes: u64,
    pub cache_mb: f64,
    pub cache_pct: Option<f64>,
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
    pub decode_recent: Option<DecodeRecentSnapshot>,
    pub waves: WaveSnapshot,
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
        if self.vals.is_empty() { None } else { Some(self.vals.iter().sum::<f64>() / self.vals.len() as f64) }
    }
    fn last(&self) -> Option<f64> { self.vals.back().copied() }
    fn max(&self) -> Option<f64> { self.vals.iter().copied().fold(None, |a, b| Some(a.map_or(b, |a| a.max(b)))) }
    fn p95(&self) -> Option<f64> {
        if self.vals.is_empty() { return None; }
        let mut s: Vec<f64> = self.vals.iter().copied().collect();
        s.sort_by(|a,b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((s.len() as f64) * 0.95).ceil() as usize;
        s.get(idx.saturating_sub(1).min(s.len()-1)).copied()
    }
    fn len(&self) -> u64 { self.vals.len() as u64 }
}

#[derive(Debug, Default)]
struct RuntimeState {
    queue_depth: u64,
    active_slots: u64,
    free_slots: u64,
    max_batch_slots: u64,
    cache_ram_hits: u64,
    cache_disk_hits: u64,
    disk_spill_count: u64,
    cache_bytes: u64,
    cache_max_bytes: u64,
    prefill_ms: RecentWindow,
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
}

/// Global runtime metrics (batch/cache/decode) updated by server hot/cold paths.
/// Updates use atomics or a short mutex; snapshot is race-free (copies under lock).
pub struct RuntimeMetrics {
    inner: Mutex<RuntimeState>,
}

impl Default for RuntimeMetrics {
    fn default() -> Self { Self { inner: Mutex::new(RuntimeState::default()) } }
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
    pub fn record_cache_ram_hit(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cache_ram_hits += 1;
    }
    pub fn record_cache_disk_hit(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.cache_disk_hits += 1;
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
    pub fn record_prefill_ms(&self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 { return; }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.prefill_ms.push(ms);
    }
    pub fn record_decode_tok_s(&self, tok_s: f64) {
        if !tok_s.is_finite() || tok_s < 0.0 { return; }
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
    pub fn record_wave(&self, wall_ms: f64, batch_toks: u64, steps: u64) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.waves_total += 1;
        st.last_wave_wall_ms = Some(wall_ms);
        st.last_wave_batch_toks = Some(batch_toks);
        st.last_wave_steps = Some(steps);
        if batch_toks == 0 {
            st.waves_zero_tok_total += 1;
            st.last_zero_tok_wave_wall_ms = Some(wall_ms);
        }
    }

    pub fn snapshot(&self) -> RuntimeSnapshot {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cache_pct = if st.cache_max_bytes > 0 {
            Some((st.cache_bytes as f64 / st.cache_max_bytes as f64) * 100.0)
        } else { None };
        let prefill = if st.prefill_ms.len() > 0 {
            Some(PrefillRecentSnapshot {
                count: st.prefill_ms.len(),
                last_ms: st.prefill_ms.last(),
                avg_ms: st.prefill_ms.avg(),
                p95_ms: st.prefill_ms.p95(),
                max_ms: st.prefill_ms.max(),
            })
        } else { None };
        let decode_recent = if st.last_decode_tok_s.is_some() || st.last_accept_rate.is_some() || st.rollbacks_total > 0 || st.spec_steps_total > 0 {
            Some(DecodeRecentSnapshot {
                decode_tok_s_last: st.last_decode_tok_s,
                decode_tok_s_avg_recent: st.decode_tok_s.avg(),
                accept_rate_last: st.last_accept_rate,
                accept_rate_avg_recent: st.accept_rate.avg(),
                rollbacks_last: st.last_rollbacks,
                rollbacks_total: st.rollbacks_total,
                spec_steps_total: st.spec_steps_total,
            })
        } else { None };
        RuntimeSnapshot {
            queue_depth: st.queue_depth,
            active_slots: st.active_slots,
            free_slots: st.free_slots,
            max_batch_slots: st.max_batch_slots,
            cache: CacheSnapshot {
                ram_hits: st.cache_ram_hits,
                disk_hits: st.cache_disk_hits,
                disk_spill_count: st.disk_spill_count,
                cache_bytes: st.cache_bytes,
                cache_max_bytes: st.cache_max_bytes,
                cache_mb: st.cache_bytes as f64 / (1024.0 * 1024.0),
                cache_pct,
            },
            prefill_ms_recent: prefill,
            decode_recent,
            waves: WaveSnapshot {
                waves_total: st.waves_total,
                waves_zero_tok_total: st.waves_zero_tok_total,
                last_wave_wall_ms: st.last_wave_wall_ms,
                last_wave_batch_toks: st.last_wave_batch_toks,
                last_wave_steps: st.last_wave_steps,
                last_zero_tok_wave_wall_ms: st.last_zero_tok_wave_wall_ms,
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
                        let pct = (wall_delta > 0.0).then_some((ns_delta / (wall_delta * 1e9)) * 100.0);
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
        let memory_pressure_level =
            sysctl_value::<i32>("kern.memorystatus_vm_pressure_level")
                .and_then(parse_memory_pressure_level);
        let (mem_free_mb, mem_wired_mb, mem_compressed_mb) = probe_vm_statistics64();
        let (swap_total_mb, swap_used_mb, swap_free_mb) = probe_swap_usage_mb();

        MetricsSnapshot {
            uptime_s: self.started_at.elapsed().as_secs_f64(),
            pid,
            rss_mb: probe_rss_mb(pid),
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
        Some(pages_to_mb(u64::from(vm.free_count) + u64::from(vm.inactive_count))),
        Some(pages_to_mb(u64::from(vm.wire_count))),
        Some(pages_to_mb(u64::from(vm.compressor_page_count))),
    )
}

fn probe_rss_mb(pid: u32) -> Option<f64> {
    let info = proc_task_info(pid as i32)?;
    Some(info.pti_resident_size as f64 / (1024.0 * 1024.0))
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
        let mut buf: Vec<i32> =
            vec![0; (byte_capacity as usize) / std::mem::size_of::<i32>()];
        let written = unsafe {
            libc::proc_listallpids(buf.as_mut_ptr() as *mut libc::c_void, byte_capacity)
        };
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
        registry.record_err("Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)");

        registry.record_request();
        registry.record_err("command buffer failed with status 5");

        let snap = registry.snapshot();
        assert_eq!(snap.requests_total, 5);
        assert_eq!(snap.requests_ok, 1);
        assert_eq!(snap.requests_err, 4);
        assert_eq!(snap.gpu_oom_errors, 3);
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
        assert!(second.cpu_percent.is_some(), "cpu_percent baseline must be set");
    }

    #[test]
    fn native_probes_return_live_values() {
        let snap = MetricsRegistry::new().snapshot();
        eprintln!("metrics probe: ncpu={:?} pressure={:?} free={:?} wired={:?} compressed={:?} load1={:?} swap_used={:?} rss={:?} serve={:?}",
            snap.ncpu, snap.memory_pressure_level, snap.mem_free_mb, snap.mem_wired_mb,
            snap.mem_compressed_mb, snap.load_1m, snap.swap_used_mb, snap.rss_mb,
            snap.serve_process_count);
        assert!(snap.ncpu.is_some(), "hw.ncpu must be readable");
        assert!(snap.load_1m.is_some(), "vm.loadavg must be readable");
        assert!(snap.mem_wired_mb.is_some(), "host_statistics64 must be readable");
        assert!(snap.swap_used_mb.is_some(), "vm.swapusage must be readable");
    }
}
