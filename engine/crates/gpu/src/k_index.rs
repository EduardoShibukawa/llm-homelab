//! IDXb — indexer QSA na GPU: pooling de blocos, pontuação e top-k.
//!
//! Primeira versão de **paridade** com o oráculo CPU (`model::qsa_indexer`),
//! que por sua vez foi provado contra o `qwen4_exp.py`. Cada kernel usa um
//! thread por linha, com a soma na ordem sequencial do oráculo; assim a única
//! diferença possível é arredondamento, não ordem de soma.
//!
//! Os kernels ficam em `kernels/k_index.metal` e entram na biblioteca única
//! por [`crate::metal_engine::kernel_source`].

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, PipelineKey, Recorder};

use crate::arena::BufView;
use crate::k_qmv::Qmat;
use crate::pack::{GpuPack, GpuTensor};
use loader::DType;

pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_index.metal");

pub const KERNEL_POOL: &str = "k_index_pool";
pub const KERNEL_SCORE: &str = "k_index_score";
pub const KERNEL_TOPK: &str = "k_index_topk";
pub const KERNEL_TOPK_PARALLEL: &str = "k_index_topk_parallel";
pub const KERNEL_SPLIT_QK: &str = "k_index_split_qk";
pub const KERNEL_PREPARE: &str = "k_index_prepare";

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

pub fn split_qk_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SPLIT_QK)
}

pub fn prepare_key() -> PipelineKey {
    PipelineKey::new(KERNEL_PREPARE)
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

/// Pesos do indexer de uma camada QSA, lidos do pack sem cópia.
///
/// `index_qk_proj` é quantizado (`weight`/`scales`/`biases`); as duas normas
/// ficam em bf16, que é o que os kernels esperam.
#[derive(Debug, Clone)]
pub struct IndexerWeights {
    pub proj: Qmat,
    pub q_norm: GpuTensor,
    pub k_norm: GpuTensor,
}

impl IndexerWeights {
    /// Abre `layers.{layer}.self_attn.indexer` do pack.
    pub fn open(pack: &GpuPack, layer: usize, group_size: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.self_attn.indexer");
        let proj = Qmat::open(pack, &format!("{base}.index_qk_proj"), group_size)
            .with_context(|| format!("indexer da camada {layer}: projeção"))?;
        let dims = IndexDims::default();
        let width = (dims.n_heads + 1) * dims.head_dim;
        ensure!(
            proj.out == width,
            "indexer da camada {layer}: index_qk_proj com {} saídas, esperado {width}",
            proj.out
        );
        let norm = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{base}.{suffix}");
            let tensor = pack
                .tensor(&name)
                .cloned()
                .with_context(|| format!("tensor {name} ausente no pack"))?;
            ensure!(
                tensor.dtype == DType::BF16 && tensor.shape == vec![dims.head_dim],
                "{name}: esperado BF16 [{}], veio {:?} {:?}",
                dims.head_dim,
                tensor.dtype,
                tensor.shape
            );
            Ok(tensor)
        };
        Ok(Self {
            proj,
            q_norm: norm("q_layernorm.weight")?,
            k_norm: norm("k_layernorm.weight")?,
        })
    }
}

/// Projeta a ativação da camada e separa consultas e chaves cruas.
///
/// `qk` é o rascunho `[rows, (n_heads + 1) * head_dim]`; `q` recebe
/// `[rows, n_heads * head_dim]` e `k` recebe `[rows, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn project_qk(
    rec: &mut Recorder<'_>,
    weights: &IndexerWeights,
    dims: &IndexDims,
    x: &BufView,
    partials: &BufView,
    qk: &BufView,
    q: &BufView,
    k: &BufView,
    rows: usize,
) -> Result<()> {
    crate::prefill::qmm_project(rec, &weights.proj, x, partials, qk, rows)?;
    split_qk(rec, dims, qk, q, k, rows)
}

/// Separa a saída de `index_qk_proj` em consultas e chaves cruas.
///
/// `qk` é `[rows, (n_heads + 1) * head_dim]`; `q` recebe
/// `[rows, n_heads * head_dim]` e `k` recebe `[rows, head_dim]`.
pub fn split_qk(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    qk: &BufView,
    q: &BufView,
    k: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows > 0, "k_index_split_qk: sem linhas");
    let width = (dims.n_heads + 1) * dims.head_dim;
    ensure!(
        qk.elements() >= rows * width,
        "k_index_split_qk: qk com {} elementos, precisa de {}",
        qk.elements(),
        rows * width
    );
    ensure!(
        q.elements() >= rows * dims.n_heads * dims.head_dim
            && k.elements() >= rows * dims.head_dim,
        "k_index_split_qk: saída pequena"
    );
    let total = rows * width;
    let groups = total.div_ceil(INDEX_THREADS);
    rec.dispatch(
        &split_qk_key(),
        &[
            (qk.buffer(), qk.offset()),
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
        ],
        &[rows as u32, dims.n_heads as u32, dims.head_dim as u32],
        3,
        DispatchShape::linear(groups, INDEX_THREADS),
    )
}

/// Prepara as consultas: RMSNorm por cabeça e RoPE parcial na posição.
///
/// `raw` é `[rows, n_heads * head_dim]` (saída crua da projeção) e
/// `norm_weight` é o `q_layernorm.weight` em bf16 (`head_dim` valores).
pub fn prepare_queries(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    raw: &BufView,
    norm_weight: &BufView,
    out: &BufView,
    rows: usize,
    pos_start: usize,
) -> Result<()> {
    ensure!(rows > 0, "k_index_prepare: sem linhas");
    ensure!(
        dims.head_dim > 0 && dims.rotary_dim <= dims.head_dim,
        "k_index_prepare: dimensões inválidas {dims:?}"
    );
    let elements = rows * dims.n_heads * dims.head_dim;
    ensure!(
        raw.elements() >= elements && out.elements() >= elements,
        "k_index_prepare: buffers com menos de {elements} elementos"
    );
    ensure!(
        norm_weight.len_bytes() >= dims.head_dim * 2,
        "k_index_prepare: norm_weight precisa de {} bytes bf16",
        dims.head_dim * 2
    );
    let total = rows * dims.n_heads;
    let groups = total.div_ceil(INDEX_THREADS);
    rec.dispatch(
        &prepare_key(),
        &[
            (raw.buffer(), raw.offset()),
            (norm_weight.buffer(), norm_weight.offset()),
            (out.buffer(), out.offset()),
        ],
        &[
            rows as u32,
            dims.n_heads as u32,
            dims.head_dim as u32,
            dims.rotary_dim as u32,
            pos_start as u32,
            dims.rope_theta.to_bits(),
            dims.rms_eps.to_bits(),
        ],
        3,
        DispatchShape::linear(groups, INDEX_THREADS),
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
        for name in [
            KERNEL_POOL,
            KERNEL_SCORE,
            KERNEL_TOPK,
            KERNEL_TOPK_PARALLEL,
            KERNEL_SPLIT_QK,
            KERNEL_PREPARE,
        ] {
            assert!(
                KERNEL_SOURCE.contains(&format!("kernel void {name}(")),
                "kernel {name} ausente no fonte"
            );
        }
    }
}
