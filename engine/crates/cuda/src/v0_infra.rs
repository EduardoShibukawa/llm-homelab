//! Kernels da V0b em CUDA (porta de `gpu/src/v0_infra.rs`).
//!
//! Mesmas restrições do Metal: `K % 512 == 0`, `N % 8 == 0`, `gs % 16 == 0`
//! para o GEMV do spike; `K % 8 == 0`, `N % 8 == 0` para o naive.

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};

use crate::context::CudaBackend;

/// Fonte CUDA compilada uma vez por processo pelo NVRTC.
pub const KERNEL_SOURCE: &str = include_str!("../kernels/v0_infra.cu");

/// Elementos de K por passo do warp (16/lane × 32 lanes).
pub const BLOCK_K: usize = 512;
/// Linhas por bloco (2 warps × 4 linhas).
pub const ROWS_PER_BLOCK: usize = 8;
/// Threads por bloco (2 warps de 32).
pub const THREADS_PER_BLOCK: u32 = 64;

/// Funções carregadas do módulo `v0_infra`.
pub struct V0Kernels {
    noop: CudaFunction,
    scale_f32: CudaFunction,
    gemv_naive: CudaFunction,
    gemv_4bit: CudaFunction,
}

/// Pesos 4-bit no device, no layout do pack: `w` U32 com 8 nibbles por palavra,
/// `scales`/`biases` BF16 empacotados dois por U32.
pub struct Q4Weights {
    pub w: CudaSlice<u32>,
    pub scales: CudaSlice<u32>,
    pub biases: CudaSlice<u32>,
    pub k: usize,
    pub n: usize,
    pub group_size: usize,
}

impl V0Kernels {
    pub fn load(backend: &CudaBackend) -> Result<Self> {
        let module = backend.compile("v0_infra", KERNEL_SOURCE)?;
        Ok(Self {
            noop: backend.function(&module, "v0_noop")?,
            scale_f32: backend.function(&module, "v0_scale_f32")?,
            gemv_naive: backend.function(&module, "v0_gemv_naive")?,
            gemv_4bit: backend.function(&module, "v0_gemv_4bit")?,
        })
    }

    pub fn noop(&self, backend: &CudaBackend, out: &mut CudaSlice<f32>) -> Result<()> {
        let mut launch = backend.stream().launch_builder(&self.noop);
        launch.arg(out);
        // SAFETY: um único float escrito pela thread 0; `out` tem ao menos 1 elemento.
        unsafe { launch.launch(LaunchConfig::for_num_elems(1)) }.context("v0_noop")?;
        Ok(())
    }

    pub fn scale_f32(
        &self,
        backend: &CudaBackend,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        ensure!(
            x.len() == y.len(),
            "scale_f32: x e y com tamanhos diferentes"
        );
        let n = u32::try_from(x.len()).context("scale_f32: n > u32")?;
        let mut launch = backend.stream().launch_builder(&self.scale_f32);
        launch.arg(x).arg(y).arg(&n);
        // SAFETY: o kernel guarda `tid < n` e os dois buffers têm `n` floats.
        unsafe { launch.launch(LaunchConfig::for_num_elems(n)) }.context("v0_scale_f32")?;
        Ok(())
    }

    pub fn gemv_naive(
        &self,
        backend: &CudaBackend,
        x: &CudaSlice<f32>,
        weights: &Q4Weights,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let (k, n, gs) = check_shapes(x, weights, y)?;
        ensure!(
            k.is_multiple_of(8) && n.is_multiple_of(8),
            "gemv_naive: K e N múltiplos de 8"
        );
        let mut launch = backend.stream().launch_builder(&self.gemv_naive);
        launch
            .arg(x)
            .arg(&weights.w)
            .arg(&weights.scales)
            .arg(&weights.biases)
            .arg(y)
            .arg(&k)
            .arg(&n)
            .arg(&gs);
        // SAFETY: shapes conferidos em `check_shapes`; o kernel guarda `tid < N`.
        unsafe { launch.launch(LaunchConfig::for_num_elems(n)) }.context("v0_gemv_naive")?;
        Ok(())
    }

    pub fn gemv_4bit(
        &self,
        backend: &CudaBackend,
        x: &CudaSlice<f32>,
        weights: &Q4Weights,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let (k, n, gs) = check_shapes(x, weights, y)?;
        ensure!(
            (k as usize).is_multiple_of(BLOCK_K)
                && (n as usize).is_multiple_of(ROWS_PER_BLOCK)
                && gs.is_multiple_of(16),
            "gemv_4bit: K % 512, N % 8 e gs % 16 precisam ser 0 (K={k}, N={n}, gs={gs})"
        );
        let blocks = n / ROWS_PER_BLOCK as u32;
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = backend.stream().launch_builder(&self.gemv_4bit);
        launch
            .arg(x)
            .arg(&weights.w)
            .arg(&weights.scales)
            .arg(&weights.biases)
            .arg(y)
            .arg(&k)
            .arg(&n)
            .arg(&gs);
        // SAFETY: shapes conferidos acima; cada bloco cobre 8 linhas inteiras de N.
        unsafe { launch.launch(config) }.context("v0_gemv_4bit")?;
        Ok(())
    }
}

fn check_shapes(
    x: &CudaSlice<f32>,
    weights: &Q4Weights,
    y: &CudaSlice<f32>,
) -> Result<(u32, u32, u32)> {
    let (k, n, gs) = (weights.k, weights.n, weights.group_size);
    ensure!(
        gs > 0 && k.is_multiple_of(gs),
        "K={k} não é múltiplo do grupo {gs}"
    );
    ensure!(x.len() == k, "x tem {} elementos, esperado K={k}", x.len());
    ensure!(y.len() == n, "y tem {} elementos, esperado N={n}", y.len());
    ensure!(weights.w.len() == n * k / 8, "w com tamanho errado");
    let groups = n * (k / gs);
    ensure!(
        weights.scales.len() * 2 >= groups && weights.biases.len() * 2 >= groups,
        "scales/biases com menos de N*K/gs elementos BF16"
    );
    Ok((
        u32::try_from(k).context("K > u32")?,
        u32::try_from(n).context("N > u32")?,
        u32::try_from(gs).context("gs > u32")?,
    ))
}
