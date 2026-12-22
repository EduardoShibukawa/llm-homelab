//! IDXb — indexer QSA na GPU: pooling de blocos, pontuação e top-k.
//!
//! Primeira versão de **paridade** com o oráculo CPU (`model::qsa_indexer`),
//! que por sua vez foi provado contra o `qwen4_exp.py`. Cada kernel usa um
//! thread por linha, com a soma na ordem sequencial do oráculo; assim a única
//! diferença possível é arredondamento, não ordem de soma.
//!
//! Os kernels ficam em `kernels/k_index.metal` e entram na biblioteca única
//! de kernels do motor.

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, PipelineKey, Recorder};

use crate::arena::Arena;
use crate::arena::BufView;
use crate::k_qmv::Qmat;
use crate::pack::{GpuPack, GpuTensor};
use loader::DType;

pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_index.metal");

pub const KERNEL_POOL: &str = "k_index_pool";
pub const KERNEL_POOL_BF16: &str = "k_index_pool_bf16";
pub const KERNEL_SCORE: &str = "k_index_score";
pub const KERNEL_SCORE_BF16: &str = "k_index_score_bf16";
pub const KERNEL_TOPK: &str = "k_index_topk";
pub const KERNEL_TOPK_PARALLEL: &str = "k_index_topk_parallel";
pub const KERNEL_SPLIT_QK: &str = "k_index_split_qk";
pub const KERNEL_PREPARE: &str = "k_index_prepare";
pub const KERNEL_PREP_POOL: &str = "k_index_prep_pool";
pub const KERNEL_PREP_POOL_MULTI: &str = "k_index_prep_pool_multi";
pub const KERNEL_ATTN_SPARSE_GQA: &str = "k_attn_sparse_gqa";
/// IDXm: `k_attn_sparse_gqa` com K/V compartilhado pelo grupo GQA na memória do threadgroup.
pub const KERNEL_ATTN_SPARSE_GQA_SHARED: &str = "k_attn_sparse_gqa_shared";
pub const KERNEL_ATTN_SPARSE_2PASS_1_OPT: &str = "k_attn_sparse_2pass_1_opt";
pub const KERNEL_ATTN_SPARSE_2PASS_2_GATE: &str = "k_attn_sparse_2pass_2_gate";

/// Teto do top-k do kernel (tamanho do array em memória de threadgroup).
pub const MAX_TOP_K: usize = 512;

/// Threads por despacho dos kernels de separação e pontuação.
pub const INDEX_THREADS: usize = 128;
/// Blocos pontuados por threadgroup em `k_index_score` (4 SGs × 8 blocos).
pub const INDEX_SCORE_BLOCKS_PER_TG: usize = 32;
/// Blocos pontuados por threadgroup em `k_index_score_bf16` (8 SGs × 8 blocos).
pub const INDEX_SCORE_BF16_BLOCKS_PER_TG: usize = 64;
/// Threads por threadgroup em `k_index_score_bf16` (8 SGs × 32 lanes).
pub const INDEX_SCORE_BF16_THREADS: usize = 256;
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

/// IDXm diagnostic: `LLMH_IDXM_PROFILE_QSA=1` commits and waits between the
/// stages of the batched indexer branch and prints the GPU time of each one.
/// Off by default; never enabled in production measurements.
pub(crate) fn idxm_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::config::idxm_profile_qsa())
}

pub(crate) fn idxm_stage(
    rec: &mut Recorder<'_>,
    layer: usize,
    rows: usize,
    label: &str,
) -> Result<()> {
    if !idxm_profile_enabled() || rows == 1 {
        return Ok(());
    }
    rec.commit_and_wait()?;
    eprintln!(
        "IDXm qsa layer={layer} rows={rows} {label}: gpu={:.3}ms",
        rec.gpu_seconds().unwrap_or(0.0) * 1e3
    );
    rec.begin_step()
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

pub fn pool_bf16_key() -> PipelineKey {
    PipelineKey::new(KERNEL_POOL_BF16)
}

pub fn score_bf16_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SCORE_BF16)
}

pub fn prep_pool_multi_key() -> PipelineKey {
    PipelineKey::new(KERNEL_PREP_POOL_MULTI)
}

/// Pooling com escrita simultânea em `pooled` (f32) e `pooled_bf16` (ushort).
#[allow(clippy::too_many_arguments)]
pub fn pool_blocks_bf16_at(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    raw_keys: &BufView,
    norm_weight: &BufView,
    pooled: &BufView,
    pooled_bf16: &BufView,
    n_blocks: usize,
    block_offset: usize,
) -> Result<()> {
    if dims.head_dim != 128 || dims.rotary_dim != 64 {
        return pool_blocks_at(
            rec,
            dims,
            raw_keys,
            norm_weight,
            pooled,
            n_blocks,
            block_offset,
        );
    }
    let end_blocks = block_offset + n_blocks;
    ensure!(
        raw_keys.elements() >= end_blocks * dims.ratio * dims.head_dim
            && pooled.elements() >= end_blocks * dims.head_dim
            && pooled_bf16.elements() >= end_blocks * dims.head_dim,
        "k_index_pool_bf16: buffers pequenos para {end_blocks} blocos"
    );
    let groups = n_blocks.max(1);
    rec.dispatch(
        &pool_bf16_key(),
        &[
            (raw_keys.buffer(), raw_keys.offset()),
            (norm_weight.buffer(), norm_weight.offset()),
            (pooled.buffer(), pooled.offset()),
            (pooled_bf16.buffer(), pooled_bf16.offset()),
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
        4,
        DispatchShape::linear(groups, INDEX_SIMD_THREADS),
    )
}

/// Pontuação otimizada lendo `pooled_bf16` (2x menos banda, 1 única passagem para `rows = 1..4`).
#[allow(clippy::too_many_arguments)]
pub fn score_blocks_bf16(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    q: &BufView,
    pooled_bf16: &BufView,
    scores: &BufView,
    rows: usize,
    n_blocks: usize,
    pos_start: usize,
) -> Result<()> {
    ensure!(
        rows > 0 && rows <= 4,
        "k_index_score_bf16: rows {rows} fora de 1..=4"
    );
    ensure!(
        dims.head_dim == 128 && dims.n_heads == 4,
        "k_index_score_bf16 requer head_dim=128, n_heads=4"
    );
    ensure!(
        q.elements() >= rows * dims.n_heads * dims.head_dim
            && pooled_bf16.elements() >= n_blocks * dims.head_dim
            && scores.elements() >= rows * n_blocks,
        "k_index_score_bf16: buffers pequenos"
    );
    let groups = n_blocks.div_ceil(INDEX_SCORE_BF16_BLOCKS_PER_TG).max(1);
    rec.dispatch(
        &score_bf16_key(),
        &[
            (q.buffer(), q.offset()),
            (pooled_bf16.buffer(), pooled_bf16.offset()),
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
        DispatchShape::linear(groups, INDEX_SCORE_BF16_THREADS),
    )
}

/// Fusão multi-row (`rows = 1..4`) de `split_qk + prepare + pool` gravando
/// `pooled` (f32) e `pooled_bf16` (ushort).
#[allow(clippy::too_many_arguments)]
pub fn prep_pool_multi(
    rec: &mut Recorder<'_>,
    dims: &IndexDims,
    qk: &BufView,
    q_norm: &BufView,
    k_norm: &BufView,
    q_out: &BufView,
    cache: &IndexerCache,
    pos0: usize,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows > 0 && rows <= 4,
        "k_index_prep_pool_multi: rows {rows} fora de 1..=4"
    );
    let groups = rows * dims.n_heads + 1;
    rec.dispatch(
        &prep_pool_multi_key(),
        &[
            (qk.buffer(), qk.offset()),
            (q_norm.buffer(), q_norm.offset()),
            (k_norm.buffer(), k_norm.offset()),
            (q_out.buffer(), q_out.offset()),
            (cache.raw.buffer(), cache.raw.offset()),
            (cache.pooled.buffer(), cache.pooled.offset()),
            (cache.pooled_bf16.buffer(), cache.pooled_bf16.offset()),
        ],
        &[
            pos0 as u32,
            rows as u32,
            dims.n_heads as u32,
            dims.head_dim as u32,
            dims.rotary_dim as u32,
            dims.ratio as u32,
            dims.rope_theta.to_bits(),
            dims.rms_eps.to_bits(),
        ],
        7,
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
#[derive(Debug, Clone)]
pub struct IndexerCacheSnapshot {
    pub tokens: usize,
    pub blocks: usize,
    pub raw_bytes: Vec<u8>,
    pub pooled_bytes: Vec<u8>,
    pub pooled_bf16_bytes: Vec<u8>,
}

impl IndexerCacheSnapshot {
    pub fn byte_size(&self) -> usize {
        self.raw_bytes.len() + self.pooled_bytes.len() + self.pooled_bf16_bytes.len()
    }
}

/// RoPE. Os dois crescem por append; `tokens` e `blocks` são o cursor.
#[derive(Debug, Clone)]
pub struct IndexerCache {
    raw: BufView,
    pooled: BufView,
    pooled_bf16: BufView,
    tokens: usize,
    blocks: usize,
    cap_tokens: usize,
    ratio: usize,
    head_dim: usize,
}

impl IndexerCache {
    /// Aloca o cache para `cap_tokens` tokens.
    pub fn new(
        arena: &mut Arena,
        cap_tokens: usize,
        ratio: usize,
        head_dim: usize,
    ) -> Result<Self> {
        ensure!(
            cap_tokens > 0 && ratio > 0 && head_dim > 0,
            "IndexerCache: cap/ratio/head_dim devem ser positivos"
        );
        let blocks = cap_tokens.div_ceil(ratio);
        Ok(Self {
            raw: arena.alloc_f32(cap_tokens * head_dim)?,
            pooled: arena.alloc_f32(blocks * head_dim)?,
            pooled_bf16: arena.alloc_bf16(blocks * head_dim)?,
            tokens: 0,
            blocks: 0,
            cap_tokens,
            ratio,
            head_dim,
        })
    }

    pub fn snapshot(&self, tokens: usize) -> IndexerCacheSnapshot {
        let clamped_tokens = tokens.min(self.tokens).min(self.cap_tokens);
        let clamped_blocks = (clamped_tokens / self.ratio).min(self.blocks);
        let raw_len = clamped_tokens * self.head_dim * std::mem::size_of::<f32>();
        let pooled_len = clamped_blocks * self.head_dim * std::mem::size_of::<f32>();
        let pooled_bf16_len = clamped_blocks * self.head_dim * std::mem::size_of::<u16>();
        IndexerCacheSnapshot {
            tokens: clamped_tokens,
            blocks: clamped_blocks,
            raw_bytes: self.raw.as_bytes()[..raw_len].to_vec(),
            pooled_bytes: self.pooled.as_bytes()[..pooled_len].to_vec(),
            pooled_bf16_bytes: self.pooled_bf16.as_bytes()[..pooled_bf16_len].to_vec(),
        }
    }

    pub fn restore(&mut self, snap: &IndexerCacheSnapshot) -> Result<()> {
        ensure!(
            snap.tokens <= self.cap_tokens,
            "IndexerCache::restore: tokens {} > cap {}",
            snap.tokens,
            self.cap_tokens
        );
        let raw_len = snap.tokens * self.head_dim * std::mem::size_of::<f32>();
        let pooled_len = snap.blocks * self.head_dim * std::mem::size_of::<f32>();
        let pooled_bf16_len = snap.blocks * self.head_dim * std::mem::size_of::<u16>();
        ensure!(
            snap.raw_bytes.len() == raw_len
                && snap.pooled_bytes.len() == pooled_len
                && snap.pooled_bf16_bytes.len() == pooled_bf16_len,
            "IndexerCache::restore: snapshot byte lengths mismatch"
        );
        if raw_len > 0 {
            self.raw.as_bytes_mut()[..raw_len].copy_from_slice(&snap.raw_bytes);
        }
        if pooled_len > 0 {
            self.pooled.as_bytes_mut()[..pooled_len].copy_from_slice(&snap.pooled_bytes);
        }
        if pooled_bf16_len > 0 {
            self.pooled_bf16.as_bytes_mut()[..pooled_bf16_len]
                .copy_from_slice(&snap.pooled_bf16_bytes);
        }
        self.tokens = snap.tokens;
        self.blocks = snap.blocks;
        Ok(())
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

    pub fn pooled_bf16(&self) -> &BufView {
        &self.pooled_bf16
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

    /// Consultas preparadas (norma + RoPE) do último passo, `[rows, n_heads, head_dim]`.
    pub fn queries(&self) -> &BufView {
        &self.q
    }

    pub fn valid(&self) -> &BufView {
        &self.valid
    }

    pub fn scores(&self, rows: usize) -> Result<BufView> {
        ensure!(
            rows <= self.capacity,
            "IndexerWorkspace: rows {rows} acima de {}",
            self.capacity
        );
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
    indexer_step_with(
        rec,
        weights,
        dims,
        ws,
        cache,
        x,
        rows,
        crate::k_qmv::project,
    )
}

/// Como [`indexer_step`], com a projeção `index_qk_proj` injetada.
///
/// O decode/verify usa o despacho de matmul quantizado (`crate::k_qmv::project`);
/// o prefill em lote (IDXm) passa o `qmm` tilado da V12
/// (`crate::prefill::qmm_project`), o mesmo das demais projeções do chunk.
#[allow(clippy::too_many_arguments)]
pub fn indexer_step_with<P>(
    rec: &mut Recorder<'_>,
    weights: &IndexerWeights,
    dims: &IndexDims,
    ws: &IndexerWorkspace,
    cache: &mut IndexerCache,
    x: &BufView,
    rows: usize,
    project: P,
) -> Result<()>
where
    P: FnOnce(&mut Recorder<'_>, &Qmat, &BufView, &BufView, usize) -> Result<()>,
{
    indexer_step_impl(rec, weights, dims, ws, cache, x, rows, project, true)
}

/// IDXm: só a parte do passo que alimenta o cache (projeção, chaves cruas e
/// pooling dos blocos completados), sem consultas, pontuação nem top-k. Para
/// o prefill em lote quando nenhuma linha precisa de seleção.
#[allow(clippy::too_many_arguments)]
pub fn indexer_pool_only_with<P>(
    rec: &mut Recorder<'_>,
    weights: &IndexerWeights,
    dims: &IndexDims,
    ws: &IndexerWorkspace,
    cache: &mut IndexerCache,
    x: &BufView,
    rows: usize,
    project: P,
) -> Result<()>
where
    P: FnOnce(&mut Recorder<'_>, &Qmat, &BufView, &BufView, usize) -> Result<()>,
{
    indexer_step_impl(rec, weights, dims, ws, cache, x, rows, project, false)
}

#[allow(clippy::too_many_arguments)]
fn indexer_step_impl<P>(
    rec: &mut Recorder<'_>,
    weights: &IndexerWeights,
    dims: &IndexDims,
    ws: &IndexerWorkspace,
    cache: &mut IndexerCache,
    x: &BufView,
    rows: usize,
    project: P,
    select: bool,
) -> Result<()>
where
    P: FnOnce(&mut Recorder<'_>, &Qmat, &BufView, &BufView, usize) -> Result<()>,
{
    ensure!(
        rows > 0 && rows <= ws.capacity,
        "indexer_step: rows {rows} inválido"
    );
    cache.ensure_space(rows)?;
    let pos_start = cache.tokens;
    let q_width = dims.n_heads * dims.head_dim;
    let width = (dims.n_heads + 1) * dims.head_dim;

    // 1. projeção do passo, escrevendo a chave crua direto em `cache.raw` na posição `pos_start`.
    let qk = crate::k_attn::sub_f32(&ws.qk, rows * width)?;
    let q_raw = crate::k_attn::sub_f32(&ws.q_raw, rows * q_width)?;
    project(rec, &weights.proj, x, &qk, rows)?;
    split_qk_at(rec, dims, &qk, &q_raw, &cache.raw, rows, pos_start)?;
    idxm_stage(rec, 0, rows, "  idx.project_qk")?;

    // 2. norma + RoPE da consulta na posição absoluta de cada linha.
    let q_prepared = crate::k_attn::sub_f32(&ws.q, rows * q_width)?;
    if select {
        prepare_queries(
            rec,
            dims,
            &q_raw,
            &BufView::from_tensor(&weights.q_norm),
            &q_prepared,
            rows,
            pos_start,
        )?;
    }

    // 3. pooling dos blocos que as linhas novas completaram (RoPE absoluto por bloco).
    let (block_offset, fresh) = cache.pool_span(rows);
    if rows == 1 || fresh > 0 {
        pool_blocks_bf16_at(
            rec,
            dims,
            &cache.raw,
            &BufView::from_tensor(&weights.k_norm),
            &cache.pooled,
            &cache.pooled_bf16,
            fresh,
            block_offset,
        )?;
    }
    idxm_stage(rec, 0, rows, "  idx.prepare+pool")?;
    cache.tokens += rows;
    cache.blocks = cache.tokens / dims.ratio;
    if !select {
        return Ok(());
    }
    if rows > 1 && cache.blocks == 0 {
        // Sem bloco completo só a cauda é visível; a atenção ignora a lista.
        return Ok(());
    }

    // 4. pontuação e top-k (sempre com stride `ws.top_k`, compatível com `sdpa_sparse`).
    let scores = crate::k_attn::sub_f32(&ws.scores, (rows * cache.blocks).max(1))?;
    if rows <= 4 && dims.head_dim == 128 && dims.n_heads == 4 {
        score_blocks_bf16(
            rec,
            dims,
            &q_prepared,
            &cache.pooled_bf16,
            &scores,
            rows,
            cache.blocks,
            pos_start,
        )?;
    } else {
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
    }
    idxm_stage(rec, 0, rows, "  idx.score")?;
    topk_blocks_parallel_allow_empty(
        rec,
        &scores,
        &ws.ids,
        &ws.valid,
        rows,
        cache.blocks,
        ws.top_k,
    )?;
    idxm_stage(rec, 0, rows, "  idx.topk")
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
        Self::open_with_prefix(pack, &base, group_size)
            .with_context(|| format!("indexer da camada {layer}"))
    }

    /// Abre `{base}` (`index_qk_proj`, `q_layernorm.weight`, `k_layernorm.weight`) do pack.
    pub fn open_with_prefix(pack: &GpuPack, base: &str, group_size: usize) -> Result<Self> {
        let proj = Qmat::open(pack, &format!("{base}.index_qk_proj"), group_size)
            .with_context(|| format!("indexer {base}: projeção"))?;
        let dims = IndexDims::default();
        let width = (dims.n_heads + 1) * dims.head_dim;
        ensure!(
            proj.out == width,
            "indexer {base}: index_qk_proj com {} saídas, esperado {width}",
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
    crate::k_qmv::project(rec, &weights.proj, x, qk, rows)?;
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
    use objc2_metal::MTLBuffer;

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

    /// Parity of the 8192-block indexer/sparse micro-bench (always runs).
    /// The cost asserts live in `bench_indexer_and_sparse_at_8192_blocks_timing`
    /// (owner decision 2026-12-17, item 6): GPU timing depends on clock,
    /// so it only runs under the pack lock, on AC.
    #[test]
    fn bench_indexer_and_sparse_at_8192_blocks() -> Result<()> {
        run_bench_indexer_and_sparse_8192(false)
    }

    /// Cost asserts of the micro-bench (same thresholds as before the move).
    /// Run with `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --lib
    /// bench_indexer_and_sparse_at_8192_blocks_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "GPU timing; lockf, AC"]
    fn bench_indexer_and_sparse_at_8192_blocks_timing() -> Result<()> {
        let guard = crate::harness::bench_guard()?;
        println!("bench_guard: power={} valid={}", guard.power, guard.valid);
        run_bench_indexer_and_sparse_8192(true)
    }

    fn run_bench_indexer_and_sparse_8192(check_cost: bool) -> Result<()> {
        let ctx = match backend::MetalContext::new() {
            Ok(c) => c,
            Err(_) => return Ok(()),
        };
        let source = format!(
            "{}\n{}\n{}",
            crate::k_attn::KERNEL_SOURCE,
            crate::k_qmv::KERNEL_SOURCE,
            KERNEL_SOURCE
        );
        let pipelines = backend::PipelineCache::new(&ctx, &source)?;
        let mut arena = Arena::new(&ctx.device);
        let dims = IndexDims::default();
        const N_BLOCKS: usize = 8192;
        const KV_LEN: usize = N_BLOCKS * 4;
        const TOP_K: usize = 512;
        const MAX_ROWS: usize = 3;

        let mut q = arena.alloc_f32(MAX_ROWS * dims.n_heads * dims.head_dim)?;
        let mut pooled = arena.alloc_f32(N_BLOCKS * dims.head_dim)?;
        let mut pooled_bf16 = arena.alloc_bf16(N_BLOCKS * dims.head_dim)?;
        let scores = arena.alloc_f32(MAX_ROWS * N_BLOCKS)?;
        let scores_bf16 = arena.alloc_f32(MAX_ROWS * N_BLOCKS)?;
        let ids = arena.alloc(MAX_ROWS * TOP_K, crate::arena::ElementType::U32)?;
        let valid = arena.alloc(MAX_ROWS * TOP_K, crate::arena::ElementType::U32)?;

        let q_data: Vec<f32> = (0..q.elements())
            .map(|i| (((i * 37) % 199) as f32 - 99.0) * 0.01)
            .collect();
        q.fill_f32(&q_data);
        let p_data: Vec<f32> = (0..pooled.elements())
            .map(|i| {
                let v = (((i * 29) % 211) as f32 - 105.0) * 0.01;
                model::precision::round_bf16(v)
            })
            .collect();
        pooled.fill_f32(&p_data);
        pooled_bf16.fill_bf16(&p_data);

        let mut kv = crate::k_attn::KvCacheGpu::new(
            &ctx,
            crate::k_attn::QSA_KV_HEADS,
            crate::k_attn::QSA_HEAD_DIM,
            KV_LEN,
        )?;
        // Popula KV cache com valores BF16 finitos realistas para validar paridade do softmax.
        {
            let k_slice = kv.keys().as_bf16_u16();
            let total = k_slice.len();
            let k_ptr = kv.keys().buffer().contents().as_ptr() as *mut u16;
            let v_ptr = kv.values().buffer().contents().as_ptr() as *mut u16;
            for i in 0..total {
                let kf = (((i * 13) % 127) as f32 - 63.0) * 0.02;
                let vf = (((i * 17) % 131) as f32 - 65.0) * 0.02;
                // SAFETY: invariants upheld by caller; see surrounding context.
                unsafe {
                    *k_ptr.add(i) = (model::precision::round_bf16(kf).to_bits() >> 16) as u16;
                    *v_ptr.add(i) = (model::precision::round_bf16(vf).to_bits() >> 16) as u16;
                }
            }
        }
        kv.set_len(KV_LEN)?;

        let mut q_attn =
            arena.alloc_f32(MAX_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
        let q_attn_data: Vec<f32> = (0..q_attn.elements())
            .map(|i| (((i * 19) % 173) as f32 - 86.0) * 0.02)
            .collect();
        q_attn.fill_f32(&q_attn_data);
        let out_ref =
            arena.alloc_f32(MAX_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
        let out_gqa =
            arena.alloc_f32(MAX_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
        let out_2p =
            arena.alloc_f32(MAX_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
        let out_2p_opt =
            arena.alloc_f32(MAX_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
        let two_pass =
            crate::k_attn::TwoPassScratch::new(&mut arena, MAX_ROWS, crate::k_attn::QSA_HEADS)?;

        fn median_us(
            ctx: &backend::MetalContext,
            pipelines: &backend::PipelineCache,
            reps: usize,
            mut f: impl FnMut(&mut Recorder<'_>) -> Result<()>,
        ) -> Result<f64> {
            let mut rec = Recorder::new(ctx, pipelines);
            for _ in 0..2 {
                rec.begin_step()?;
                for _ in 0..reps {
                    f(&mut rec)?;
                }
                rec.commit_and_wait()?;
            }
            let mut samples = [0.0f64; 5];
            for s in &mut samples {
                rec.begin_step()?;
                for _ in 0..reps {
                    f(&mut rec)?;
                }
                rec.commit_and_wait()?;
                *s = rec.gpu_seconds().unwrap_or(0.0) * 1e6 / (reps as f64);
            }
            samples.sort_by(f64::total_cmp);
            Ok(samples[2])
        }

        fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y) as f64;
                num += d * d;
                den += (y as f64) * (y as f64);
            }
            (num / den.max(1e-30)).sqrt()
        }

        // Aquecimento do clock da GPU antes de medir rows=1 e rows=3.
        {
            let q1 = crate::k_attn::sub_f32(&q, dims.n_heads * dims.head_dim)?;
            let s1 = crate::k_attn::sub_f32(&scores, N_BLOCKS)?;
            let _ = median_us(&ctx, &pipelines, 20, |rec| {
                score_blocks(rec, &dims, &q1, &pooled, &s1, 1, N_BLOCKS, KV_LEN - 1)
            })?;
        }

        const REPS: usize = 10;
        for rows in [1usize, 3] {
            let q_r = crate::k_attn::sub_f32(&q, rows * dims.n_heads * dims.head_dim)?;
            let scores_r = crate::k_attn::sub_f32(&scores, rows * N_BLOCKS)?;
            let scores_bf16_r = crate::k_attn::sub_f32(&scores_bf16, rows * N_BLOCKS)?;
            let pos_start = KV_LEN - rows;

            let score_f32_us = median_us(&ctx, &pipelines, REPS, |rec| {
                score_blocks(
                    rec, &dims, &q_r, &pooled, &scores_r, rows, N_BLOCKS, pos_start,
                )
            })?;
            let score_bf16_us = median_us(&ctx, &pipelines, REPS, |rec| {
                score_blocks_bf16(
                    rec,
                    &dims,
                    &q_r,
                    &pooled_bf16,
                    &scores_bf16_r,
                    rows,
                    N_BLOCKS,
                    pos_start,
                )
            })?;
            // Paridade bit-exata entre `k_index_score` (f32) e `k_index_score_bf16`.
            let s_f32 = &scores_r.as_f32()[..rows * N_BLOCKS];
            let s_bf16 = &scores_bf16_r.as_f32()[..rows * N_BLOCKS];
            let bit_diffs = s_f32
                .iter()
                .zip(s_bf16.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                bit_diffs, 0,
                "k_index_score_bf16 divergiu de k_index_score (rows={rows})"
            );

            let topk_us = median_us(&ctx, &pipelines, REPS, |rec| {
                topk_blocks_parallel(rec, &scores_bf16_r, &ids, &valid, rows, N_BLOCKS, TOP_K)
            })?;

            let q_a = crate::k_attn::sub_f32(
                &q_attn,
                rows * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM,
            )?;
            let o_ref = crate::k_attn::sub_f32(
                &out_ref,
                rows * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM,
            )?;
            let o_gqa = crate::k_attn::sub_f32(
                &out_gqa,
                rows * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM,
            )?;
            let o_2p = crate::k_attn::sub_f32(
                &out_2p,
                rows * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM,
            )?;
            let o_2p_opt = crate::k_attn::sub_f32(
                &out_2p_opt,
                rows * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM,
            )?;
            let keys = kv.keys().clone();
            let values = kv.values().clone();
            let args_ref = crate::k_attn::SparseArgs {
                q: &q_a,
                keys: &keys,
                values: &values,
                out: &o_ref,
                block_ids: &ids,
                block_valid: &valid,
                heads: crate::k_attn::QSA_HEADS,
                kv_heads: crate::k_attn::QSA_KV_HEADS,
                kv_len: KV_LEN,
                rows,
                top_k: TOP_K,
                ratio: dims.ratio,
            };
            let args_gqa = crate::k_attn::SparseArgs {
                out: &o_gqa,
                ..args_ref
            };
            let args_2p = crate::k_attn::SparseArgs {
                out: &o_2p,
                ..args_ref
            };
            let args_2p_opt = crate::k_attn::SparseArgs {
                out: &o_2p_opt,
                ..args_ref
            };

            let sparse1_us = median_us(&ctx, &pipelines, 3, |rec| {
                crate::k_attn::sdpa_sparse(rec, &args_ref)
            })?;
            let sparse_gqa_us = median_us(&ctx, &pipelines, 3, |rec| {
                crate::k_attn::sdpa_sparse_gqa(rec, &args_gqa)
            })?;
            let sparse2_us = median_us(&ctx, &pipelines, REPS, |rec| {
                crate::k_attn::sdpa_sparse_2pass(rec, &args_2p, &two_pass)
            })?;
            let sparse2_opt_us = median_us(&ctx, &pipelines, REPS, |rec| {
                crate::k_attn::sdpa_sparse_2pass_opt(rec, &args_2p_opt, &two_pass)
            })?;

            let n_out = rows * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM;
            let l2_gqa = rel_l2(&o_gqa.as_f32()[..n_out], &o_ref.as_f32()[..n_out]);
            let l2_2p = rel_l2(&o_2p_opt.as_f32()[..n_out], &o_2p.as_f32()[..n_out]);
            let l2_2p_vs_1p = rel_l2(&o_2p_opt.as_f32()[..n_out], &o_ref.as_f32()[..n_out]);
            println!(
                "8192 blocks (rows={rows}, avg/10): score_f32={score_f32_us:.1} us  score_bf16={score_bf16_us:.1} us ({:.2}x, bit_diffs=0)  topk={topk_us:.1} us  sparse1={sparse1_us:.1} us  sparse_gqa={sparse_gqa_us:.1} us (l2={l2_gqa:.2e})  sparse2p={sparse2_us:.1} us  sparse2p_opt={sparse2_opt_us:.1} us ({:.2}x, l2={l2_2p:.2e}, vs1p={l2_2p_vs_1p:.2e})",
                score_f32_us / score_bf16_us,
                sparse2_us / sparse2_opt_us,
            );
            assert!(l2_gqa < 1e-5, "k_attn_sparse_gqa divergiu ({l2_gqa:.3e})");
            assert!(
                l2_2p < 1e-5,
                "k_attn_sparse_2pass_opt divergiu ({l2_2p:.3e})"
            );
            assert!(
                l2_2p_vs_1p < 1e-5,
                "k_attn_sparse_2pass_opt vs 1p divergiu ({l2_2p_vs_1p:.3e})"
            );
            if check_cost {
                assert!(
                    score_bf16_us <= score_f32_us * 1.05,
                    "regressão de custo: score_bf16 ({score_bf16_us:.1} us) > score_f32 ({score_f32_us:.1} us)"
                );
                assert!(
                    sparse2_opt_us < sparse1_us * 0.25,
                    "regressão de custo: sparse2p_opt ({sparse2_opt_us:.1} us) não atingiu >=4x sobre sparse1 ({sparse1_us:.1} us)"
                );
            }
        }

        // Prefill regime (rows=64): 128 TGs GQA-8 vs 1024 TGs 1-SG sem reuso de KV.
        {
            const P_ROWS: usize = 64;
            let mut q_p =
                arena.alloc_f32(P_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
            let q_p_data: Vec<f32> = (0..q_p.elements())
                .map(|i| (((i * 23) % 157) as f32 - 78.0) * 0.02)
                .collect();
            q_p.fill_f32(&q_p_data);
            let mut ids_p = arena.alloc(P_ROWS * TOP_K, crate::arena::ElementType::U32)?;
            let mut valid_p = arena.alloc(P_ROWS * TOP_K, crate::arena::ElementType::U32)?;
            {
                let id_b = ids_p.as_bytes_mut();
                let va_b = valid_p.as_bytes_mut();
                for r in 0..P_ROWS {
                    for s in 0..TOP_K {
                        let idx = r * TOP_K + s;
                        let blk = ((s * 15 + r) % (N_BLOCKS - 16)) as u32;
                        id_b[idx * 4..(idx + 1) * 4].copy_from_slice(&blk.to_le_bytes());
                        va_b[idx * 4..(idx + 1) * 4].copy_from_slice(&1u32.to_le_bytes());
                    }
                }
            }
            let out_p1 =
                arena.alloc_f32(P_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
            let out_pg =
                arena.alloc_f32(P_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
            let keys = kv.keys().clone();
            let values = kv.values().clone();
            let args_p1 = crate::k_attn::SparseArgs {
                q: &q_p,
                keys: &keys,
                values: &values,
                out: &out_p1,
                block_ids: &ids_p,
                block_valid: &valid_p,
                heads: crate::k_attn::QSA_HEADS,
                kv_heads: crate::k_attn::QSA_KV_HEADS,
                kv_len: KV_LEN,
                rows: P_ROWS,
                top_k: TOP_K,
                ratio: dims.ratio,
            };
            let args_pg = crate::k_attn::SparseArgs {
                out: &out_pg,
                ..args_p1
            };
            let p1_us = median_us(&ctx, &pipelines, 2, |rec| {
                crate::k_attn::sdpa_sparse(rec, &args_p1)
            })?;
            let pg_us = median_us(&ctx, &pipelines, 2, |rec| {
                crate::k_attn::sdpa_sparse_gqa(rec, &args_pg)
            })?;
            let l2_p = rel_l2(out_pg.as_f32(), out_p1.as_f32());
            println!(
                "8192 blocks (prefill rows={P_ROWS}): k_attn_sparse={p1_us:.1} us  k_attn_sparse_gqa={pg_us:.1} us ({:.2}x, l2={l2_p:.2e})",
                p1_us / pg_us
            );
            assert!(
                l2_p < 1e-5,
                "prefill k_attn_sparse_gqa divergiu ({l2_p:.3e})"
            );
            // IDXv2 (juiz da IDXv): o assert de custo só roda no teste de
            // timing `#[ignore]` (bench_guard, AC), como os outros dois.
            if check_cost {
                assert!(
                    pg_us < p1_us,
                    "regressão de custo prefill: sparse_gqa ({pg_us:.1} us) >= sparse ({p1_us:.1} us)"
                );
            }

            // IDXm: variante com K/V do grupo GQA na memória do threadgroup —
            // bit-idêntica à `k_attn_sparse_gqa` (mesma aritmética por cabeça).
            let out_ps =
                arena.alloc_f32(P_ROWS * crate::k_attn::QSA_HEADS * crate::k_attn::QSA_HEAD_DIM)?;
            let args_ps = crate::k_attn::SparseArgs {
                out: &out_ps,
                ..args_p1
            };
            let ps_us = median_us(&ctx, &pipelines, 2, |rec| {
                crate::k_attn::sdpa_sparse_gqa_shared(rec, &args_ps)
            })?;
            let shared_bit_diffs = out_ps
                .as_f32()
                .iter()
                .zip(out_pg.as_f32().iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "8192 blocks (prefill rows={P_ROWS}): k_attn_sparse_gqa_shared={ps_us:.1} us ({:.2}x vs gqa, bit_diffs={shared_bit_diffs})",
                pg_us / ps_us
            );
            assert_eq!(
                shared_bit_diffs, 0,
                "k_attn_sparse_gqa_shared divergiu de k_attn_sparse_gqa"
            );
        }
        Ok(())
    }
}
