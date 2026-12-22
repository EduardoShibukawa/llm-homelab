//! V14 — Speculative verification of width `r ∈ {2, 3, 4}` and exact hybrid-state
//! rollback (`verify` + `commit(n_accept)`).
//!
//! Design:
//! - Wide quantized projections (`k_verify_qmv_wide_q{4,8}_m{2,3,4}`), wide dense
//!   projections (`k_verify_dense_gemv_bn1_m{2,3,4}`), fused multi-row HC read
//!   (`k_verify_hc_read_{down,up}_m{2,3,4}`), fused multi-row GDN pre/recurrence/norm
//!   with per-row checkpoints (`k_verify_gdn_{pre_ckpt,recurrence_ckpt,norm_gate}`),
//!   fused multi-row MoE router/routed/shared/combine (`k_verify_router_select`,
//!   `k_verify_moe_{gate_up_swiglu,down,combine}`, `k_verify_shared_gate_up_swiglu_m{2,3,4}`),
//!   and PLE conv checkpoints (`k_verify_ple_conv1d_ckpt`).
//! - Every wide/multi-row kernel reads weights once across all `r` rows while
//!   preserving the exact floating-point reduction order of the validated M=1
//!   decode path (`#pragma METAL fp contract(off)` + exact explicit FMA on
//!   integer*bf16 products).
//! - Pre-resolved concurrent DAG plans (`ScheduledPlan`) for `r = 2, 3, 4` in
//!   both 1-pass (`pos0 + r < 1024`) and 2-pass (`pos0 + r >= 1024`) SDPA regimes,
//!   compiled lazily on first `verify()` so `MetalEngine::open` startup/RSS and
//!   AR decode paths are completely untouched.
//! - Per-row checkpoints cover `n_accept ∈ {0, 1, ..., r-1}` directly: slot 0
//!   captures the pre-verify state, slot `k` (`1 <= k < r`) captures the state
//!   immediately after row `k - 1`, and `n_accept == r` is a zero-copy no-op
//!   because the live state is already at row `r - 1`.
//! - Rollback on `commit(n_accept < r)` restores all 30 GDN layers on the GPU in
//!   one concurrent command buffer (`k_verify_gdn_restore`), restores PLE conv
//!   state and n-gram history, truncates all 10 QSA KV caches in O(1), and
//!   optionally truncates an MTP head's KV cache.
//!
//! ## Módulos (ARQ2; camada *strategies* do ADR 006)
//!
//! | módulo | conteúdo |
//! |---|---|
//! | `kernels` | nomes `KERNEL_*`, fonte MSL (`verify/*.metal`), `combined_kernel_source`, wrappers de dispatch |
//! | `weights` | views dos pesos do pack (`Verify*Weights`) |
//! | `state` | `LayerStateRef`, `VerifyState` (build + planos); `state::execute`: execução, IDXo, rollback, perfis |
//! | `result` | `MIN/MAX_VERIFY_ROWS`, `VerifyResult`, `PendingVerify`, `U(r)`, históricos PLE |
//!
//! Quem pode depender: `metal_engine` (runtime), `spec` e testes, sempre por
//! `crate::verify::*` (os reexports abaixo são a API pública; os caminhos não
//! mudaram com a divisão). Paridade: `tests/v14_verify.rs`,
//! `tests/idxj_verify_identity.rs` (hash), `tests/idxc_plan.rs`.

/// Whether to copy logits (or only GPU top-k candidates) to host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyLogits {
    No,
    Yes,
    TopK(usize),
}
impl CopyLogits {
    pub fn yes(self) -> bool {
        matches!(self, Self::Yes)
    }
    pub fn topk(self) -> Option<usize> {
        match self {
            Self::TopK(k) => Some(k),
            _ => None,
        }
    }
}
impl From<bool> for CopyLogits {
    fn from(v: bool) -> Self {
        if v { Self::Yes } else { Self::No }
    }
}

/// Whether to keep the slot-0 GDN checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeepSlot0 {
    No,
    Yes,
}
impl KeepSlot0 {
    pub fn keep(self) -> bool {
        matches!(self, Self::Yes)
    }
    pub fn as_u32(self) -> u32 {
        self.keep() as u32
    }
}
impl From<bool> for KeepSlot0 {
    fn from(v: bool) -> Self {
        if v { Self::Yes } else { Self::No }
    }
}

pub(crate) mod kernels;
mod result;
mod state;
pub(crate) mod weights;

pub use kernels::{
    IDXO_KERNEL_SOURCE, KERNEL_DENSE_GEMV_BN1_M2, KERNEL_DENSE_GEMV_BN1_M3,
    KERNEL_DENSE_GEMV_BN1_M4, KERNEL_GDN_NORM_GATE, KERNEL_GDN_PRE_CKPT,
    KERNEL_GDN_RECURRENCE_CKPT, KERNEL_GDN_RESTORE, KERNEL_HC_READ_DOWN_M2, KERNEL_HC_READ_DOWN_M3,
    KERNEL_HC_READ_DOWN_M4, KERNEL_HC_READ_UP_M2, KERNEL_HC_READ_UP_M3, KERNEL_HC_READ_UP_M4,
    KERNEL_IDXO_COPY_TOKENS, KERNEL_MOE_COMBINE, KERNEL_MOE_DOWN, KERNEL_MOE_GATE_UP_SWIGLU,
    KERNEL_PLE_CONV1D_CKPT, KERNEL_QMV_WIDE_Q4_M2, KERNEL_QMV_WIDE_Q4_M2_R1,
    KERNEL_QMV_WIDE_Q4_M2_R2, KERNEL_QMV_WIDE_Q4_M2_R8, KERNEL_QMV_WIDE_Q4_M3,
    KERNEL_QMV_WIDE_Q4_M3_R1, KERNEL_QMV_WIDE_Q4_M3_R2, KERNEL_QMV_WIDE_Q4_M3_R8,
    KERNEL_QMV_WIDE_Q4_M4, KERNEL_QMV_WIDE_Q4_M4_R1, KERNEL_QMV_WIDE_Q4_M4_R2,
    KERNEL_QMV_WIDE_Q4_M4_R8, KERNEL_QMV_WIDE_Q8_M2, KERNEL_QMV_WIDE_Q8_M2_R1,
    KERNEL_QMV_WIDE_Q8_M2_R2, KERNEL_QMV_WIDE_Q8_M2_R8, KERNEL_QMV_WIDE_Q8_M3,
    KERNEL_QMV_WIDE_Q8_M3_R1, KERNEL_QMV_WIDE_Q8_M3_R2, KERNEL_QMV_WIDE_Q8_M3_R8,
    KERNEL_QMV_WIDE_Q8_M4, KERNEL_QMV_WIDE_Q8_M4_R1, KERNEL_QMV_WIDE_Q8_M4_R2,
    KERNEL_QMV_WIDE_Q8_M4_R8, KERNEL_ROUTER_SELECT, KERNEL_SHARED_GATE_UP_M2,
    KERNEL_SHARED_GATE_UP_M3, KERNEL_SHARED_GATE_UP_M4, KERNEL_SOURCE, WIDE_QMV_KERNEL_SOURCE,
    combined_kernel_source, idxo_chain_enabled, pipeline_cache,
};
pub use result::{
    MAX_VERIFY_ROWS, MIN_VERIFY_ROWS, PendingVerify, VerifyResult, ple_prefix_histories,
    unique_experts_per_layer,
};
pub use state::{LayerStateRef, VerifyState};
