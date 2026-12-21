//! Host-side stage profiler (`LLMH_HOST_PROF=1`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const STAGES: [&str; 14] = [
    "ar_ple_prep",
    "ar_encode",
    "ar_commit_wait",
    "ar_gpu",
    "ar_logits_copy",
    "vf_ple_gather",
    "vf_inputs",
    "vf_encode",
    "vf_commit_wait",
    "vf_gpu",
    "vf_readback",
    "vf_post",
    "srv_sample",
    "srv_emit",
];
static NS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
static COUNT: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

/// Always-on cumulative GPU busy nanoseconds (`ar_gpu` + `vf_gpu`), independent
/// of `LLMH_HOST_PROF=1`. Exposed for the server `/metrics` GPU busy percentage.
static GPU_BUSY_NS: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| crate::config::host_prof_enabled())
}

pub fn add_ns(stage: usize, ns: u64) {
    if stage == AR_GPU || stage == VF_GPU {
        GPU_BUSY_NS.fetch_add(ns, Ordering::Relaxed);
    }
    if enabled() {
        NS[stage].fetch_add(ns, Ordering::Relaxed);
        COUNT[stage].fetch_add(1, Ordering::Relaxed);
    }
}

/// Peek the cumulative GPU busy nanoseconds without clearing them.
pub fn gpu_busy_ns() -> u64 {
    GPU_BUSY_NS.load(Ordering::Relaxed)
}

pub fn add_since(stage: usize, started: Instant) {
    if enabled() {
        add_ns(stage, started.elapsed().as_nanos() as u64);
    }
}

/// Print `stage=total_ms/count(avg_us)` for every non-empty stage and clear.
pub fn report(label: &str, tokens: usize) {
    if !enabled() {
        return;
    }
    let mut line = format!("host_prof: {label} tokens={tokens}");
    for (i, name) in STAGES.iter().enumerate() {
        let ns = NS[i].swap(0, Ordering::Relaxed);
        let n = COUNT[i].swap(0, Ordering::Relaxed);
        if n > 0 {
            line.push_str(&format!(
                " {name}={:.2}ms/{n}({:.0}us)",
                ns as f64 / 1e6,
                ns as f64 / 1e3 / n as f64
            ));
        }
    }
    eprintln!("{line}");
}

pub const AR_PLE_PREP: usize = 0;
pub const AR_ENCODE: usize = 1;
pub const AR_COMMIT_WAIT: usize = 2;
pub const AR_GPU: usize = 3;
pub const AR_LOGITS_COPY: usize = 4;
pub const VF_PLE_GATHER: usize = 5;
pub const VF_INPUTS: usize = 6;
pub const VF_ENCODE: usize = 7;
pub const VF_COMMIT_WAIT: usize = 8;
pub const VF_GPU: usize = 9;
pub const VF_READBACK: usize = 10;
pub const VF_POST: usize = 11;
pub const SRV_SAMPLE: usize = 12;
pub const SRV_EMIT: usize = 13;
