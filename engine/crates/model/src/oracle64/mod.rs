//! Independent float64 forward oracle for the Qwen4 text model.
//!
//! Quantized weights are decoded directly from the pack, one output row at a
//! time. No BF16 rounding or large materialized weight tensor is used.

pub mod dequant;
pub mod gdn;
pub mod hc;
pub mod model;
pub mod moe;
pub mod ops;
pub mod ple;
pub mod qsa;
