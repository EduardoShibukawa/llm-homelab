//! IDXb — indexer QSA na GPU: pooling de blocos, pontuação e top-k.
//!
//! Primeira versão de **paridade** com o oráculo CPU (`model::qsa_indexer`),
//! que por sua vez foi provado contra o `qwen4_exp.py`. Cada kernel usa um
//! thread por linha, com a soma na ordem sequencial do oráculo; assim a única
//! diferença possível é arredondamento, não ordem de soma.
//!
//! Os kernels ficam em `kernels/k_index.metal` e entram na biblioteca única
//! por [`crate::metal_engine::kernel_source`].

use anyhow::{Result, ensure};
use backend::{DispatchShape, PipelineKey, Recorder};

use crate::arena::BufView;

pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_index.metal");

pub const KERNEL_POOL: &str = "k_index_pool";
pub const KERNEL_SCORE: &str = "k_index_score";
pub const KERNEL_TOPK: &str = "k_index_topk";
pub const KERNEL_TOPK_PARALLEL: &str = "k_index_topk_parallel";

/// Teto do top-k do kernel (tamanho do array em memória de threadgroup).
pub const MAX_TOP_K: usize = 512;

/// Threads por despacho dos kernels de pooling e pontuação.
const INDEX_THREADS: usize = 128;

pub fn pool_key() -> PipelineKey {
    PipelineKey::new(KERNEL_POOL)
}

pub fn score_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SCORE)
}

pub fn topk_key() -> PipelineKey {
    PipelineKey::new(KERNEL_TOPK)
}

pub fn topk_parallel_key() -> PipelineKey {
    PipelineKey::new(KERNEL_TOPK_PARALLEL)
}

/// Threads por linha do top-k paralelo (mesmo valor do kernel).
pub const TOPK_THREADS: usize = 256;

/// Parâmetros do indexer que os kernels precisam.
#[derive(Debug, Clone, Copy)]
pub struct IndexDims {
    pub n_heads: usize,
    pub head_dim: usize,
    pub ratio: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl Default for IndexDims {
    fn default() -> Self {
        let cfg = model::qsa_indexer::IndexerConfig::default();
        Self {
            n_heads: cfg.n_heads,
            head_dim: cfg.head_dim,
            ratio: cfg.compress_ratio,
            rotary_dim: cfg.rotary_dim,
            rope_theta: cfg.rope_theta,
            rms_eps: cfg.rms_eps,
        }
    }
}

/// Pooling dos blocos completos: `raw_keys` (`tokens * head_dim`) entra,
/// `pooled` (`n_blocks * head_dim`) sai.
pub fn pool_blocks(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    raw_keys: &BufView,
    norm_weight: &BufView,
    pooled: &BufView,
    n_blocks: usize,
) -> Result<()> {
    ensure!(n_blocks > 0, "k_index_pool: sem blocos");
    ensure!(
        dims.head_dim > 0 && dims.ratio > 0 && dims.rotary_dim <= dims.head_dim,
        "k_index_pool: dimensões inválidas {dims:?}"
    );
    ensure!(
        pooled.elements() >= n_blocks * dims.head_dim,
        "k_index_pool: pooled com {} elementos, precisa de {}",
        pooled.elements(),
        n_blocks * dims.head_dim
    );
    let groups = n_blocks.div_ceil(INDEX_THREADS);
    rec.dispatch(
        &pool_key(),
        &[
            (raw_keys.buffer(), raw_keys.offset()),
            (norm_weight.buffer(), norm_weight.offset()),
            (pooled.buffer(), pooled.offset()),
        ],
        &[
            n_blocks as u32,
            dims.ratio as u32,
            dims.head_dim as u32,
            dims.rotary_dim as u32,
            dims.rope_theta.to_bits(),
            dims.rms_eps.to_bits(),
        ],
        3,
        DispatchShape::linear(groups, INDEX_THREADS),
    )
}

/// Pontuação de cada bloco para cada consulta: `scores` é `rows * n_blocks` f32.
pub fn score_blocks(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    q: &BufView,
    pooled: &BufView,
    scores: &BufView,
    rows: usize,
    n_blocks: usize,
    pos_start: usize,
) -> Result<()> {
    ensure!(rows > 0 && n_blocks > 0, "k_index_score: dimensões vazias");
    ensure!(
        q.elements() >= rows * dims.n_heads * dims.head_dim,
        "k_index_score: q com {} elementos",
        q.elements()
    );
    ensure!(
        pooled.elements() >= n_blocks * dims.head_dim,
        "k_index_score: pooled com {} elementos",
        pooled.elements()
    );
    ensure!(
        scores.elements() >= rows * n_blocks,
        "k_index_score: scores com {} elementos, precisa de {}",
        scores.elements(),
        rows * n_blocks
    );
    let threads = rows * n_blocks;
    let groups = threads.div_ceil(INDEX_THREADS);
    rec.dispatch(
        &score_key(),
        &[
            (q.buffer(), q.offset()),
            (pooled.buffer(), pooled.offset()),
            (scores.buffer(), scores.offset()),
        ],
        &[
            rows as u32,
            dims.n_heads as u32,
            dims.head_dim as u32,
            n_blocks as u32,
            dims.ratio as u32,
            pos_start as u32,
        ],
        3,
        DispatchShape::linear(groups, INDEX_THREADS),
    )
}

/// Top-k por consulta. `ids` e `valid` são `rows * top_k` (u32).
pub fn topk_blocks(
    rec: &mut Recorder<'_>,
    scores: &BufView,
    ids: &BufView,
    valid: &BufView,
    rows: usize,
    n_blocks: usize,
    top_k: usize,
) -> Result<()> {
    ensure!(rows > 0, "k_index_topk: sem consultas");
    ensure!(
        top_k > 0 && top_k <= MAX_TOP_K,
        "k_index_topk: top_k {top_k} fora de [1, {MAX_TOP_K}]"
    );
    ensure!(n_blocks > 0, "k_index_topk: sem blocos");
    ensure!(
        scores.elements() >= rows * n_blocks,
        "k_index_topk: scores com {} elementos",
        scores.elements()
    );
    ensure!(
        ids.elements() >= rows * top_k && valid.elements() >= rows * top_k,
        "k_index_topk: saída pequena (ids {}, valid {}, precisa {})",
        ids.elements(),
        valid.elements(),
        rows * top_k
    );
    rec.dispatch(
        &topk_key(),
        &[
            (scores.buffer(), scores.offset()),
            (ids.buffer(), ids.offset()),
            (valid.buffer(), valid.offset()),
        ],
        &[rows as u32, n_blocks as u32, top_k as u32],
        3,
        DispatchShape::linear(rows, 1),
    )
}

/// Top-k paralelo: um threadgroup por consulta, corte por busca binária.
///
/// Mesmo contrato de [`topk_blocks`], e mesma saída. Use este no motor: o
/// serial é só a referência de paridade.
pub fn topk_blocks_parallel(
    rec: &mut Recorder<'_>,
    scores: &BufView,
    ids: &BufView,
    valid: &BufView,
    rows: usize,
    n_blocks: usize,
    top_k: usize,
) -> Result<()> {
    ensure!(rows > 0, "k_index_topk_parallel: sem consultas");
    ensure!(
        top_k > 0 && top_k <= MAX_TOP_K,
        "k_index_topk_parallel: top_k {top_k} fora de [1, {MAX_TOP_K}]"
    );
    ensure!(n_blocks > 0, "k_index_topk_parallel: sem blocos");
    ensure!(
        scores.elements() >= rows * n_blocks,
        "k_index_topk_parallel: scores com {} elementos",
        scores.elements()
    );
    ensure!(
        ids.elements() >= rows * top_k && valid.elements() >= rows * top_k,
        "k_index_topk_parallel: saída pequena"
    );
    rec.dispatch(
        &topk_parallel_key(),
        &[
            (scores.buffer(), scores.offset()),
            (ids.buffer(), ids.offset()),
            (valid.buffer(), valid.offset()),
        ],
        &[rows as u32, n_blocks as u32, top_k as u32],
        3,
        DispatchShape::linear(rows, TOPK_THREADS),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dims_match_the_pack_config() {
        let dims = IndexDims::default();
        assert_eq!(dims.n_heads, 4);
        assert_eq!(dims.head_dim, 128);
        assert_eq!(dims.ratio, 4);
        assert_eq!(dims.rotary_dim, 64);
        assert_eq!(dims.rope_theta, 1e7);
        assert!((dims.rms_eps - 1e-6).abs() < 1e-12);
    }

    #[test]
    fn kernel_source_is_embedded() {
        assert!(!KERNEL_SOURCE.is_empty());
        for name in [KERNEL_POOL, KERNEL_SCORE, KERNEL_TOPK, KERNEL_TOPK_PARALLEL] {
            assert!(
                KERNEL_SOURCE.contains(&format!("kernel void {name}(")),
                "kernel {name} ausente no fonte"
            );
        }
    }
}
