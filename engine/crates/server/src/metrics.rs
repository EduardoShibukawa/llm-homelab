//! Lightweight `/metrics` JSON observability registry for `server`.
//!
//! Tracks process uptime, memory/swap snapshots (probed on demand, never on the
//! hot decode path), request outcome counters, and GPU out-of-memory error counts.

use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::Serialize;

/// JSON payload returned by `GET /metrics`.
#[derive(Debug, Clone, Serialize)]
pub struct MetricsSnapshot {
    pub uptime_s: f64,
    pub pid: u32,
    pub rss_mb: Option<f64>,
    pub swap_total_mb: Option<f64>,
    pub swap_used_mb: Option<f64>,
    pub swap_free_mb: Option<f64>,
    pub serve_process_count: Option<u64>,
    pub requests_total: u64,
    pub requests_ok: u64,
    pub requests_err: u64,
    pub gpu_oom_errors: u64,
}

/// Process-local atomic counters and startup timestamp for `/metrics`.
pub struct MetricsRegistry {
    started_at: Instant,
    requests_total: AtomicU64,
    requests_ok: AtomicU64,
    requests_err: AtomicU64,
    gpu_oom_errors: AtomicU64,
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
        let pid = std::process::id();
        let (swap_total_mb, swap_used_mb, swap_free_mb) = probe_swap_usage_mb();
        MetricsSnapshot {
            uptime_s: self.started_at.elapsed().as_secs_f64(),
            pid,
            rss_mb: probe_rss_mb(pid),
            swap_total_mb,
            swap_used_mb,
            swap_free_mb,
            serve_process_count: probe_serve_process_count(),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            requests_ok: self.requests_ok.load(Ordering::Relaxed),
            requests_err: self.requests_err.load(Ordering::Relaxed),
            gpu_oom_errors: self.gpu_oom_errors.load(Ordering::Relaxed),
        }
    }
}

fn is_gpu_oom_error(message: &str) -> bool {
    message.contains("OutOfMemory")
        || message.contains("Insufficient Memory")
        || message.contains("command buffer failed")
}

fn run_cmd_stdout(program: &str, args: &[&str]) -> Option<String> {
    let candidates: &[&str] = match program {
        "ps" => &["/bin/ps", "ps"],
        "pgrep" => &["/usr/bin/pgrep", "pgrep"],
        "sysctl" => &["/usr/sbin/sysctl", "sysctl"],
        _ => &[program],
    };
    for bin in candidates {
        let Some(output) = Command::new(bin).args(args).output().ok() else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        if let Ok(stdout) = String::from_utf8(output.stdout) {
            return Some(stdout);
        }
    }
    None
}

fn probe_rss_mb(pid: u32) -> Option<f64> {
    let pid_str = pid.to_string();
    let stdout = run_cmd_stdout("ps", &["-o", "rss=", "-p", &pid_str])?;
    let rss_kb: f64 = stdout.trim().parse().ok()?;
    Some(rss_kb / 1024.0)
}

fn probe_swap_usage_mb() -> (Option<f64>, Option<f64>, Option<f64>) {
    let Some(stdout) = run_cmd_stdout("sysctl", &["-n", "vm.swapusage"]) else {
        return (None, None, None);
    };
    parse_macos_swapusage(&stdout)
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

fn probe_serve_process_count() -> Option<u64> {
    // Prefer `pgrep -x serve` (exact process name). Fall back to `ps` scan.
    if let Some(stdout) = run_cmd_stdout("pgrep", &["-x", "serve"]) {
        let count = stdout.lines().filter(|l| !l.trim().is_empty()).count() as u64;
        return Some(count);
    }
    if let Some(stdout) = run_cmd_stdout("ps", &["-axo", "args="]) {
        let current_bin = std::env::current_exe()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
        let mut count: u64 = 0;
        for line in stdout.lines() {
            let mut parts = line.split_whitespace();
            let Some(first) = parts.next() else {
                continue;
            };
            let bin = first.rsplit('/').next().unwrap_or(first);
            if bin == "serve"
                || ((bin == "llmh" || bin == "cli" || current_bin.as_deref() == Some(bin))
                    && parts.any(|arg| arg == "serve"))
            {
                count += 1;
            }
        }
        return Some(count);
    }
    // Fallback: command spawning may be sandbox-restricted on macOS.
    // The serve process itself is running, so report at least 1.
    Some(1)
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
    fn snapshot_reports_positive_uptime_and_pid() {
        let registry = MetricsRegistry::new();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let snap = registry.snapshot();
        assert!(snap.uptime_s > 0.0);
        assert_eq!(snap.pid, std::process::id());
        assert!(snap.pid > 0);
    }
}
