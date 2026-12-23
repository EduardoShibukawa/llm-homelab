//! Centralized runtime config (ARQ0d). Reads env vars once.

use std::sync::OnceLock;

fn env_bool(name: &str) -> bool {
    std::env::var(name).is_ok()
}
fn env_eq(name: &str, v: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok(x) if x == v)
}

pub fn verify_dense() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_VERIFY_DENSE", "1"))
}
pub fn idxo_chain() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !env_eq("LLMH_IDXO_CHAIN", "0"))
}
pub fn idxm_legacy_qsa() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_IDXM_LEGACY_QSA", "1"))
}
pub fn idxp_prefill_pipe_default() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !env_eq("LLMH_IDXP_PREFILL_PIPE", "0"))
}
pub fn idxp_draft_chain() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !env_eq("LLMH_IDXP_DRAFT_CHAIN", "0"))
}
pub fn idxm_mtp_seed_plan() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_IDXM_MTP_SEED_PLAN", "1"))
}
pub fn mtp_adaptive() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !env_eq("LLMH_MTP_ADAPTIVE", "0"))
}
pub fn mtp_probe_other() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !env_eq("LLMH_MTP_PROBE_OTHER", "0"))
}
pub fn verify_slot0() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_VERIFY_SLOT0", "1"))
}
pub fn idxk_sync_rollback() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_IDXK_SYNC_ROLLBACK", "1"))
}
pub fn v17_trace() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_bool("LLMH_V17_TRACE"))
}

pub fn verify_qmv_rps() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("LLMH_VERIFY_QMV_RPS").as_deref() {
        Ok("1") => Some(1),
        Ok("2") => Some(2),
        Ok("8") => Some(8),
        _ => None,
    })
}
pub fn idxm2_indexer_step_rows() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLMH_IDXM2_INDEXER_STEP_ROWS")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&v| (1..=4).contains(&v))
    })
}
pub fn mtp_depth_env() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLMH_MTP_DEPTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&v| v <= 3)
    })
}
pub fn prefill_chunk_env() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLMH_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse().ok())
    })
}
pub fn mtp_kv_cap_env() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLMH_MTP_KV_CAP")
            .ok()
            .and_then(|s| s.parse().ok())
    })
}
pub fn bench_gpu_mhz() -> Option<f64> {
    std::env::var("LLMH_BENCH_GPU_MHZ")
        .ok()
        .and_then(|s| s.parse().ok())
}
pub fn allow_battery() -> bool {
    env_eq("LLMH_ALLOW_BATTERY", "1")
}

pub fn spec_overlap() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !env_eq("LLMH_SPEC_OVERLAP", "0"))
}
pub fn prefill_m1() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_PREFILL_M1", "1"))
}
pub fn spec_log() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_SPEC_LOG", "1"))
}
pub fn v17_trace_os() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LLMH_V17_TRACE").is_some())
}
pub fn idxm_seed_fingerprint() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LLMH_IDXM_SEED_FINGERPRINT").is_some())
}
pub fn host_prof_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_HOST_PROF", "1"))
}
pub fn idxm_profile_qsa() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LLMH_IDXM_PROFILE_QSA").is_some())
}
pub fn idxm_serial_moe_sort() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LLMH_IDXM_SERIAL_MOE_SORT").is_some())
}
pub fn idxn_moe_stats() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LLMH_IDXN_MOE_STATS").is_some())
}
pub fn profile_by_shape() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_eq("LLMH_PROFILE_BY_SHAPE", "1"))
}
pub fn profile_only_full() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LLMH_PROFILE_ONLY_FULL").is_some())
}
pub fn idxj_gap_us() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLMH_IDXJ_GAP_US")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(500)
    })
}
pub fn v12_debug_layers() -> Option<String> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    V.get_or_init(|| std::env::var("LLMH_V12_DEBUG_LAYERS").ok())
        .clone()
}
pub fn v12_profile_layers() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("LLMH_V12_PROFILE_LAYERS").is_ok())
}
pub fn v12_profile_layers_none() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LLMH_V12_PROFILE_LAYERS").is_none())
}

pub fn env_bool_default_on(name: &str) -> bool {
    !matches!(std::env::var(name).as_deref().map(str::trim), Ok("0"))
}

/// KV cache storage dtype (scaffold for audit #5). Default bf16.
/// `LLMH_KV_DTYPE=int8` is parsed/gated but the int8 kernel path is not wired yet;
/// callers must keep bf16 behavior until the quality gate passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    Bf16,
    Int8,
}

impl KvDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
        }
    }
}

pub fn parse_kv_dtype(raw: Option<&str>) -> KvDtype {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("int8") | Some("i8") => KvDtype::Int8,
        _ => KvDtype::Bf16,
    }
}

pub fn kv_dtype() -> KvDtype {
    static V: OnceLock<KvDtype> = OnceLock::new();
    *V.get_or_init(|| parse_kv_dtype(std::env::var("LLMH_KV_DTYPE").ok().as_deref()))
}
pub fn idxr_gdn_scan() -> Option<String> {
    std::env::var("LLMH_IDXR_GDN_SCAN").ok()
}
pub fn idxr_gdn_tg() -> Option<String> {
    std::env::var("LLMH_IDXR_GDN_TG").ok()
}
pub fn idxn_kernels() -> Option<String> {
    std::env::var("LLMH_IDXN_KERNELS").ok()
}
pub fn env_eq_1(key: &str) -> bool {
    matches!(std::env::var(key).as_deref(), Ok("1"))
}
pub fn frspec_n() -> Option<String> {
    std::env::var("LLMH_FRSPEC_N").ok()
}
pub fn frspec_vocab() -> String {
    std::env::var("LLMH_FRSPEC_VOCAB").unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::{KvDtype, parse_kv_dtype};

    #[test]
    fn parse_kv_dtype_defaults_to_bf16() {
        assert_eq!(parse_kv_dtype(None), KvDtype::Bf16);
        assert_eq!(parse_kv_dtype(Some("")), KvDtype::Bf16);
        assert_eq!(parse_kv_dtype(Some("bf16")), KvDtype::Bf16);
        assert_eq!(parse_kv_dtype(Some("garbage")), KvDtype::Bf16);
    }

    #[test]
    fn parse_kv_dtype_accepts_int8_aliases() {
        assert_eq!(parse_kv_dtype(Some("int8")), KvDtype::Int8);
        assert_eq!(parse_kv_dtype(Some("i8")), KvDtype::Int8);
        assert_eq!(parse_kv_dtype(Some(" INT8 ")), KvDtype::Int8);
        assert_eq!(KvDtype::Int8.as_str(), "int8");
        assert_eq!(KvDtype::Bf16.as_str(), "bf16");
    }
}
