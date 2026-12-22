//! `cuda`: backend CUDA do engine (fase C2 de
//! `docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md`).
//!
//! Vive num crate próprio, ao lado de `backend` e `gpu`, para não tocar no
//! caminho Metal enquanto o CUDA não tiver kernels provados. A fronteira comum
//! (`BackendContext`, `BufferRegion`, ...) só nasce quando os dois backends
//! tiverem kernels de verdade (regra do ADR 006).
//!
//! Regras numéricas, iguais às do Metal (`llmh-kernel-parity`):
//! - NVRTC com `--fmad=false` (equivalente a `fp contract(off)`) e sem
//!   `--use_fast_math`;
//! - nada de atomics nas reduções;
//! - a referência é sempre o oráculo CPU, nos tiers T0/T1/T2 de [`parity`].
//!
//! Sem a feature `cuda` o crate compila vazio.
#![cfg(feature = "cuda")]

pub mod context;
pub mod parity;
pub mod v0_infra;

pub use context::{CudaBackend, DeviceInfo};
