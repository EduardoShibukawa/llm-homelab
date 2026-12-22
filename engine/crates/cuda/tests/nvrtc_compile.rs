//! Os kernels CUDA compilam no NVRTC para as arquiteturas do fluxo Colab.
//!
//! Precisa só da `libnvrtc` (não de GPU), então dá para rodar onde houver o
//! NVRTC instalado, inclusive sem driver:
//!
//! ```bash
//! cargo test -p cuda --features cuda --test nvrtc_compile
//! ```
#![cfg(feature = "cuda")]

use cuda::context::compile_ptx;

const ARCHES: [&str; 3] = ["compute_75", "compute_80", "compute_89"];

#[test]
fn v0_infra_compiles_for_colab_arches() {
    for arch in ARCHES {
        let ptx = compile_ptx(arch, "v0_infra", cuda::v0_infra::KERNEL_SOURCE)
            .unwrap_or_else(|error| panic!("{error:#}"));
        let text = ptx.to_src();
        for kernel in ["v0_noop", "v0_scale_f32", "v0_gemv_naive", "v0_gemv_4bit"] {
            assert!(
                text.contains(&format!(".entry {kernel}")),
                "{kernel} ausente no PTX de {arch}"
            );
        }
        // `--fmad=false`: nenhuma fusão implícita de mul+add em f32. O MSL não
        // usa `fma(` neste arquivo, então o PTX não pode ter `fma.rn.f32`.
        assert!(
            !text.contains("fma.rn.f32"),
            "fma implícito no PTX de {arch}"
        );
    }
}
