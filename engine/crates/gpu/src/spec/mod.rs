//! Speculative MTP decoding loop on Metal (V15, milestone V-M3).
//!
//! Each speculative step executes:
//! 1. `[pending MTP history (0..k)] + draft × k` via an integrated, shared-context
//!    fused MTP runner ([`FastMtp`]) running on `MetalEngine`'s own `MetalContext`
//!    and `GpuPack` (single `MTLCommandQueue`, single `MTLResidencySet`, zero
//!    duplicate weight mappings). In greedy mode all pending history rows and all
//!    `k` recursive drafts (via `h_pre_mixer` + GPU argmax) execute in **one**
//!    concurrent `MTLCommandBuffer` with zero host roundtrip between depths.
//! 2. `verify(r = k + 1)` via [`MetalEngine::verify_tokens`] over `[last, d_0, ..., d_{k-1}]`.
//! 3. Position-by-position acceptance via [`TokenPolicy`]:
//!    - Greedy: accept iff `argmax(target) == draft` (after logit processing & penalties).
//!    - Sampling: exact probability-ratio + residual correction (`sampling.py:384-480`)
//!      with `model::sampler::shaped_distribution` applied per position over the
//!      accepted history.
//! 4. `commit(n_commit)` on the trunk + `mtp.truncate_history` + deferred
//!    `mtp.update_history` with the authoritative accepted trunk hidden rows.
//!
//! ## Módulos (ARQ2; camada *strategies* do ADR 006)
//!
//! | módulo | conteúdo |
//! |---|---|
//! | `math` | aceitação exata, distribuição residual, marginal especulativa |
//! | `policy` | `TokenPolicy`, `VerifyStepOutcome`, `SamplerTokenPolicy` |
//! | `depth` | profundidade do draft (`parse_mtp_depth`, `DepthController`) |
//! | `frspec` | lm_head podado do draft (FRSpec, `spec/frspec.metal`) |
//! | `fast_mtp` | `FastMtp` (estado, build); `fast_mtp::seed` (IDXm); `fast_mtp::draft` (histórico/drafts) |
//! | `engine` | `SpecLmEngine`, `SpecMetalEngine`, `SpecStats`; `engine::step`: `spec_step` |
//!
//! Quem pode depender: `server` (só pelos traits `SpecLmEngine`/`TokenPolicy`),
//! binários e testes, sempre por `crate::spec::*` (os reexports abaixo são a
//! API pública; os caminhos não mudaram com a divisão). Paridade:
//! `tests/v15_spec.rs`, `tests/idxg_long_mtp.rs`, `tests/idxk_spec_identity.rs`,
//! `tests/idxp_draft_chain.rs`.

#[cfg(doc)]
use crate::MetalEngine;
#[cfg(doc)]
use fast_mtp::FastMtp;

mod depth;
mod engine;
mod fast_mtp;
mod frspec;
pub mod lookup;
mod math;
pub mod policy;

pub use depth::{
    DEFAULT_MTP_DEPTH, MAX_MTP_DEPTH, parse_mtp_depth, mtp_depth_from_env, DepthController,
};
pub use engine::{SpecLmEngine, MtpHistoryPolicy, SpecStats, SpecMetalEngine};
pub use fast_mtp::{MTP_WINDOW_SLACK, mtp_kv_cap_from_env};
pub use frspec::{
    FRSPEC_N_ENV, FRSPEC_VOCAB_ENV, FRSPEC_DEFAULT_N, FRSPEC_BUILTIN_VOCAB, canonical_frspec_ids,
};
pub use lookup::{DEFAULT_MIN_MATCH, SuffixAutomaton, lookup_draft_enabled};
pub use math::{
    SpeculativeDecision, acceptance_probability, residual_distribution, sample_from_distribution,
    verify_one_token, speculative_output_marginal,
};
pub use policy::{VerifyStepOutcome, TokenPolicy, SamplerTokenPolicy};
