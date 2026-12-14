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
use crate::arena::Arena;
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
pub const KERNEL_PREP_POOL: &str = "k_index_prep_pool";

/// Teto do top-k do kernel (tamanho do array em memória de threadgroup).
pub const MAX_TOP_K: usize = 512;

/// Threads por despacho dos kernels de separação e pontuação.
pub const INDEX_THREADS: usize = 128;
/// Blocos pontuados por threadgroup em `k_index_score` (4 SGs × 8 blocos).
pub const INDEX_SCORE_BLOCKS_PER_TG: usize = 32;
/// Threads por bloco/cabeça em `k_index_pool`, `k_index_prepare` e `k_index_prep_pool`.
pub const INDEX_SIMD_THREADS: usize = 32;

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
    pool_blocks_at(rec, dims, raw_keys, norm_weight, pooled, n_blocks, 0)
}

/// Pooling dos blocos `[block_offset .. block_offset + n_blocks)` usando os
/// buffers completos do cache (offsets fixos) e RoPE absoluto por bloco.
///
/// Aceita `n_blocks == 0` (emite 1 threadgroup que retorna no-op), permitindo
/// que o `DecodePlan` capture o dispatch uma única vez em `pos0 = 0`.
pub fn pool_blocks_at(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    raw_keys: &BufView,
    norm_weight: &BufView,
    pooled: &BufView,
    n_blocks: usize,
    block_offset: usize,
) -> Result<()> {
    ensure!(
        dims.head_dim > 0 && dims.ratio > 0 && dims.rotary_dim <= dims.head_dim,
        "k_index_pool: dimensões inválidas {dims:?}"
    );
    let end_blocks = block_offset + n_blocks;
    ensure!(
        raw_keys.elements() >= end_blocks * dims.ratio * dims.head_dim,
        "k_index_pool: raw_keys com {} elementos, precisa de {}",
        raw_keys.elements(),
        end_blocks * dims.ratio * dims.head_dim
    );
    ensure!(
        pooled.elements() >= end_blocks * dims.head_dim,
        "k_index_pool: pooled com {} elementos, precisa de {}",
        pooled.elements(),
        end_blocks * dims.head_dim
    );
    let groups = n_blocks.max(1);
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
            block_offset as u32,
        ],
        3,
        DispatchShape::linear(groups, INDEX_SIMD_THREADS),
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
    score_blocks_allow_empty(rec, dims, q, pooled, scores, rows, n_blocks, pos_start)
}

fn score_blocks_allow_empty(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    q: &BufView,
    pooled: &BufView,
    scores: &BufView,
    rows: usize,
    n_blocks: usize,
    pos_start: usize,
) -> Result<()> {
    ensure!(rows > 0, "k_index_score: sem linhas");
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
    let tg_per_row = n_blocks.div_ceil(INDEX_SCORE_BLOCKS_PER_TG).max(1);
    let groups = rows * tg_per_row;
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

/// Cache do indexer de uma camada: chaves cruas e blocos já pooleados.
///
/// `raw` guarda a projeção de chave sem norma e sem RoPE, um token por linha.
/// `pooled` guarda um bloco por linha (`ratio` tokens cada), já com norma e
/// RoPE. Os dois crescem por append; `tokens` e `blocks` são o cursor.
#[derive(Debug, Clone)]
pub struct IndexerCache {
    raw: BufView,
    pooled: BufView,
    tokens: usize,
    blocks: usize,
    cap_tokens: usize,
    ratio: usize,
    head_dim: usize,
}

impl IndexerCache {
    /// Aloca o cache para `cap_tokens` tokens.
    pub fn new(arena: &mut Arena, cap_tokens: usize, ratio: usize, head_dim: usize) -> Result<Self> {
        ensure!(
            cap_tokens > 0 && ratio > 0 && head_dim > 0,
            "IndexerCache: cap/ratio/head_dim devem ser positivos"
        );
        let blocks = cap_tokens.div_ceil(ratio);
        Ok(Self {
            raw: arena.alloc_f32(cap_tokens * head_dim)?,
            pooled: arena.alloc_f32(blocks * head_dim)?,
            tokens: 0,
            blocks: 0,
            cap_tokens,
            ratio,
            head_dim,
        })
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    pub fn cap_tokens(&self) -> usize {
        self.cap_tokens
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn raw(&self) -> &BufView {
        &self.raw
    }

    pub fn pooled(&self) -> &BufView {
        &self.pooled
    }

    /// Zera os cursores (o conteúdo fica para trás).
    pub fn reset(&mut self) {
        self.tokens = 0;
        self.blocks = 0;
    }

    /// Volta o cursor para `tokens` chaves cruas (rollback do verify).
    pub fn truncate(&mut self, tokens: usize) {
        self.tokens = tokens.min(self.cap_tokens);
        self.blocks = self.tokens / self.ratio;
    }

    /// Valida espaço para gravar `rows` novas chaves cruas.
    fn ensure_space(&self, rows: usize) -> Result<()> {
        ensure!(
            self.tokens + rows <= self.cap_tokens,
            "IndexerCache: cache cheio ({} + {rows} > {})",
            self.tokens,
            self.cap_tokens
        );
        Ok(())
    }

    /// Intervalo `(block_offset, fresh)` de blocos completados por `rows` novas linhas.
    fn pool_span(&self, rows: usize) -> (usize, usize) {
        let total = (self.tokens + rows) / self.ratio;
        let fresh = total.saturating_sub(self.blocks);
        (self.blocks, fresh)
    }
}

/// Scratch do indexer para um passo (substituído a cada linha do código).
#[derive(Debug, Clone)]
pub struct IndexerWorkspace {
    qk: BufView,
    q_raw: BufView,
    q: BufView,
    scores: BufView,
    ids: BufView,
    valid: BufView,
    partials: BufView,
    capacity: usize,
    top_k: usize,
}

impl IndexerWorkspace {
    /// Aloca o scratch para `capacity` linhas e `top_k` blocos por consulta.
    pub fn new(
        arena: &mut Arena,
        capacity: usize,
        max_blocks: usize,
        dims: &IndexDims,
        top_k: usize,
    ) -> Result<Self> {
        ensure!(
            capacity > 0 && top_k > 0 && top_k <= MAX_TOP_K,
            "IndexerWorkspace: capacity/top_k inválidos ({capacity}, {top_k})"
        );
        let width = (dims.n_heads + 1) * dims.head_dim;
        Ok(Self {
            qk: arena.alloc_f32(capacity * width)?,
            q_raw: arena.alloc_f32(capacity * dims.n_heads * dims.head_dim)?,
            q: arena.alloc_f32(capacity * dims.n_heads * dims.head_dim)?,
            scores: arena.alloc_f32(capacity * max_blocks.max(1))?,
            ids: arena.alloc(capacity * top_k, crate::arena::ElementType::U32)?,
            valid: arena.alloc(capacity * top_k, crate::arena::ElementType::U32)?,
            partials: arena.alloc_f32(capacity * width * 2)?,
            capacity,
            top_k,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    pub fn ids(&self) -> &BufView {
        &self.ids
    }

    pub fn valid(&self) -> &BufView {
        &self.valid
    }

    pub fn scores(&self, rows: usize) -> Result<BufView> {
        ensure!(rows <= self.capacity, "IndexerWorkspace: rows {rows} acima de {}", self.capacity);
        Ok(self.scores.clone())
    }
}

/// Um passo do indexer: projeta, prepara a consulta, pooleia e escolhe os blocos.
///
/// Grava as listas em `ws.ids`/`ws.valid` (`[rows, ws.top_k]`). `pos_start` é a
/// posição absoluta da primeira linha.
///
/// Em `rows == 1` todos os buffers usam seus offsets base fixos na arena (as
/// posições entram como parâmetros escalares) e os 5 dispatches do indexer são
/// sempre emitidos — permitindo captura e replay direto no `DecodePlan`.
#[allow(clippy::too_many_arguments)]
pub fn indexer_step(
    rec: &mut Recorder<'_>,
    weights: &IndexerWeights,
    dims: &IndexDims,
    ws: &IndexerWorkspace,
    cache: &mut IndexerCache,
    x: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows > 0 && rows <= ws.capacity, "indexer_step: rows {rows} inválido");
    cache.ensure_space(rows)?;
    let pos_start = cache.tokens;
    let q_width = dims.n_heads * dims.head_dim;
    let width = (dims.n_heads + 1) * dims.head_dim;

    // 1. projeção do passo, escrevendo a chave crua direto em `cache.raw` na posição `pos_start`.
    let qk = crate::k_attn::sub_f32(&ws.qk, rows * width)?;
    let q_raw = crate::k_attn::sub_f32(&ws.q_raw, rows * q_width)?;
    project_qk_at(
        rec,
        weights,
        dims,
        x,
        &ws.partials,
        &qk,
        &q_raw,
        &cache.raw,
        rows,
        pos_start,
    )?;

    // 2. norma + RoPE da consulta na posição absoluta de cada linha.
    let q_prepared = crate::k_attn::sub_f32(&ws.q, rows * q_width)?;
    prepare_queries(
        rec,
        dims,
        &q_raw,
        &BufView::from_tensor(&weights.q_norm),
        &q_prepared,
        rows,
        pos_start,
    )?;

    // 3. pooling dos blocos que as linhas novas completaram (RoPE absoluto por bloco).
    let (block_offset, fresh) = cache.pool_span(rows);
    if rows == 1 || fresh > 0 {
        pool_blocks_at(
            rec,
            dims,
            &cache.raw,
            &BufView::from_tensor(&weights.k_norm),
            &cache.pooled,
            fresh,
            block_offset,
        )?;
    }
    cache.tokens += rows;
    cache.blocks = cache.tokens / dims.ratio;
    if rows > 1 && cache.blocks == 0 {
        // Sem bloco completo só a cauda é visível; a atenção ignora a lista.
        return Ok(());
    }

    // 4. pontuação e top-k (sempre com stride `ws.top_k`, compatível com `sdpa_sparse`).
    let scores = crate::k_attn::sub_f32(&ws.scores, (rows * cache.blocks).max(1))?;
    score_blocks_allow_empty(
        rec,
        dims,
        &q_prepared,
        &cache.pooled,
        &scores,
        rows,
        cache.blocks,
        pos_start,
    )?;
    topk_blocks_parallel_allow_empty(rec, &scores, &ws.ids, &ws.valid, rows, cache.blocks, ws.top_k)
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
    project_qk_at(rec, weights, dims, x, partials, qk, q, k, rows, 0)
}

/// Como [`project_qk`], gravando as chaves cruas a partir da linha `k_offset` de `k`.
#[allow(clippy::too_many_arguments)]
pub fn project_qk_at(
    rec: &mut Recorder<'_>,
    weights: &IndexerWeights,
    dims: &IndexDims,
    x: &BufView,
    partials: &BufView,
    qk: &BufView,
    q: &BufView,
    k: &BufView,
    rows: usize,
    k_offset: usize,
) -> Result<()> {
    // Mesmo despacho por número de linhas do resto do motor: `qmv` (M = 1),
    // `qmv_wide` até o limite do lote e `qmm`/split-k acima.
    let _ = partials;
    crate::blk_qsa::project(rec, &weights.proj, x, qk, rows)?;
    split_qk_at(rec, dims, qk, q, k, rows, k_offset)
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
    split_qk_at(rec, dims, qk, q, k, rows, 0)
}

/// Como [`split_qk`], gravando as chaves cruas a partir da linha `k_offset` de `k`.
pub fn split_qk_at(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    qk: &BufView,
    q: &BufView,
    k: &BufView,
    rows: usize,
    k_offset: usize,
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
            && k.elements() >= (k_offset + rows) * dims.head_dim,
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
        &[
            rows as u32,
            dims.n_heads as u32,
            dims.head_dim as u32,
            k_offset as u32,
        ],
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
        DispatchShape::linear(total, INDEX_SIMD_THREADS),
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
    ensure!(n_blocks > 0, "k_index_topk_parallel: sem blocos");
    topk_blocks_parallel_allow_empty(rec, scores, ids, valid, rows, n_blocks, top_k)
}

fn topk_blocks_parallel_allow_empty(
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
            KERNEL_PREP_POOL,
        ] {
            assert!(
                KERNEL_SOURCE.contains(&format!("kernel void {name}(")),
                "kernel {name} ausente no fonte"
            );
        }
    }
}
