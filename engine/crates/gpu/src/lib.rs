// `model` é o oráculo CPU usado pelos testes de paridade (e por V9, que
// implementa `LmEngine`); a dependência fica declarada já para as fatias irmãs.
#![allow(unused_crate_dependencies)]

//! `gpu`: Motor Qwen4 em Metal (Fases 4 e 5 do `docs/PLANO_ENGINE.md`).
//!
//! O crate depende de `backend` (Metal), `loader` (headers do pack) e `model`
//! (constantes e oráculo CPU nos testes). O crate `model` fica congelado como
//! oráculo: nenhuma fatia Metal edita arquivo de `model/src` (exceção única e
//! declarada: o oráculo CPU da MTP, na V13a).
//!
//! ## Propriedade dos módulos (plano V1 §3)
//!
//! V0b criou este arquivo com **todas** as linhas `pub mod` já reservadas, para
//! que fatias irmãs nunca colidam em `lib.rs`. Cada stub carrega o dono:
//!
//! | módulo | dono | conteúdo |
//! |---|---|---|
//! | [`arena`], [`harness`], [`pack`], [`v0_infra`] | V0b | arena de ativações, harness de paridade, pack no-copy, kernels da V0b |
//! | [`k_qmv`] | V1 | qmv/qmv_fast q4/q8 (M = 1) |
//! | [`k_qmv_wide`] | V8a | qmv_wide (2 ≤ M < VL) |
//! | [`k_gather`] | V2a | softmax do router, top-8, gather_qmv |
//! | [`k_elem`] | V3 | elementwise, normas, embed |
//! | [`k_dense`] | V4a | gemv/gemm denso bf16 |
//! | [`k_gdn`] | V5a/V5b | conv1d, split_l2norm, gates e recorrência |
//! | [`k_attn`] | V7 | RoPE, KV cache, sdpa_vector |
//! | [`k_qmm`] | V8b | qmm/qmm_splitk/gather_qmm_rhs |
//! | [`k_fused`] | V11b | fusões guiadas por perfil |
//! | [`blk_moe`] | V2b | bloco MoE de decode |
//! | [`blk_hc`] | V4b | hyper-connection read/write |
//! | [`blk_gdn`] | V5b | bloco GDN completo |
//! | [`blk_ple`] | V6 | PLE (gather do sidecar na CPU) |
//! | [`blk_qsa`] | V7 | bloco QSA de decode |
//! | [`blk_top`] | V4b | top mixer + lm_head + argmax |
//! | [`metal_engine`] | V9 | `MetalEngine: LmEngine` decode e2e |
//! | [`mtp`] | V13b | cabeça MTP na GPU |
//! | [`verify`] | V14 | verify de largura r + checkpoints/rollback |
//! | [`spec`] | V15 | laço especulativo (`SpecLmEngine`) |
//! | [`prefill`] | V12 | prefill em lote |
//!
//! Kernels Metal ficam em `engine/crates/gpu/kernels/<mesmo nome>.metal`.
// Só macOS (Metal): fora dele o crate compila vazio. Ver a fase C0 de
// docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md.
#![cfg(target_os = "macos")]

pub mod arena;
pub mod harness;
pub mod host_prof;
pub mod kernel_source;
pub mod pack;
pub mod v0_infra;

pub use metal_engine::MetalEngine;

// Fatias irmãs — arquivos reservados pela V0b (cada stub declara o dono).
pub mod batch_engine;
pub mod batch_slots;
pub mod batch_spec;
pub mod blk_gdn;
pub mod blk_hc;
pub mod blk_moe;
pub mod blk_ple;
pub mod blk_qsa;
pub mod blk_top;
pub mod config;
pub mod k_attn;
pub mod k_dense;
pub mod k_elem;
pub mod k_fused;
pub mod k_gather;
pub mod k_gdn;
pub mod k_index;
pub mod k_qmm;
pub mod k_qmv;
pub mod k_qmv_wide;
pub mod kv_quant;
pub mod metal_engine;
pub mod mtp;
pub mod paged_kv;
pub mod plan;
pub mod prefill;
pub mod spec;
pub mod verify;

pub use backend::{BufferHandle, MetalContext, NoCopyRegion};
pub use harness::{ParityRow, Tier, compare};
pub use pack::{GpuPack, GpuTensor};
pub use spec::{SpecLmEngine, SpecMetalEngine, SpecStats, TokenPolicy};

/// Pipeline cache shared by the whole process, compiled once per kernel set.
pub type KernelSource = &'static str;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_links_metal() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        assert!(ctx.max_buffer_length() >= 1 << 30);
    }

    #[test]
    fn kernel_sources_are_embedded() {
        // Cada fatia inclui seu kernel com include_str! no próprio módulo.
        assert!(!v0_infra::KERNEL_SOURCE.is_empty());
    }
}
