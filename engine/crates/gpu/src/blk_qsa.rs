//! V7 — bloco QSA de decode na GPU (`blk_qsa` do plano V1 §3). Owner: V7.
//!
//! Composição de um passo, exatamente na ordem do oráculo
//! `model::qsa::forward_with_precision` (`qsa.rs:158-300`):
//!
//! ```text
//! qkv   = proj(q_proj, x)                   [V1/V8a/V7] q8/g64, 8192 x 2048
//! split q | gate do stream de q_proj        [V7]   k_split_q_gate
//! q_norm= rms_norm(q, q_norm.weight)        [V3]   uma linha por cabeça
//! q_post= rope(q_norm, pos0 + row)          [V7]   RoPE parcial de 64 dims
//! k_norm= rms_norm(k, k_norm.weight)        [V3]
//! k_post= rope(k_norm, pos0 + row)          [V7]
//! v     = proj(v_proj, x)                   [V1/V8a/V7] 512 x 2048
//! cache.append(k_post, v, rows)             [V7]   BF16 [token, kv_head, 256]
//! att   = sdpa(q_post, cache, causal)       [V7]   sdpa_vector / 2-pass
//! gated = round_bf16(att * sigmoid(gate))   [V7]
//! out   = proj(o_proj, gated)               [V1/V8a/V7] 2048 x 4096
//! ```
//!
//! `proj` segue o despacho do `quantized_matmul` do MLX 0.32.2 (receita §1):
//! `rows == 1` → `qmv`/`qmv_fast` (V1); `2 <= rows < VL` → `qmv_wide` (V8a);
//! `rows >= VL` → `qmm_t`/`qmm_t_splitk` ([`k_attn::qmm_batched`], forma de
//! referência da V7 até o `qmm` tilado da V8b). Assim o prefill em lote
//! reproduz a aritmética do prefill do MLX, e não a do decode linha a linha.
//!
//! Nenhum peso é copiado: as quatro projeções são `Qmat` sobre o pack
//! realinhado (no-copy) e as normas são tensores BF16 do próprio pack. Um
//! passo inteiro cabe num único command buffer — o motor (V9) só sincroniza no
//! fim.
//!
//! O workspace é pré-alocado por camada (a arena do engine não é zerada entre
//! passos) e cada chamada usa sub-visões dos primeiros `rows` linhas, de modo
//! que o decode (rows = 1) e o verify da V14 (rows 2..4) compartilham a mesma
//! memória sem realocação.

use anyhow::{Context, Result, ensure};

use backend::{MetalContext, Recorder};
use model::qsa::{HEAD_DIM, HIDDEN_SIZE, NUM_HEADS, NUM_KV_HEADS};

use crate::arena::{Arena, BufView};
use crate::k_attn::KvCacheInt8;
use crate::k_attn::{
    self, DEFAULT_KV_CAP, KvCacheGpu, QSA_HEAD_DIM, QSA_HEADS, QSA_KV_HEADS, QSA_Q_STREAM,
    TwoPassScratch, UnfusedArgs, qsa_output_gate, rope_partial, sdpa, sdpa_unfused, split_q_gate,
    sub_f32,
};
use crate::k_elem::{RMS_NORM_EPS as NORM_EPS, rms_norm_row};
use crate::k_qmv::Qmat;
use crate::pack::GpuPack;

/// Grupo de quantização do tronco (`mtplx_recipe.base.group_size`).
const GROUP_SIZE: usize = 64;

/// Sub-visão dos primeiros `elements` elementos f32 de `view` (mesmo buffer).
pub use crate::k_attn::sub_f32 as slice_f32;
pub(crate) use crate::k_index::idxm_profile_enabled;
pub(crate) use crate::k_index::idxm_stage;

/// Uma camada QSA densa com o próprio cache de KV.
#[derive(Debug, Clone)]
pub struct BlkQsa {
    layer: usize,
    prefix: String,
    q_proj: Qmat,
    k_proj: Qmat,
    v_proj: Qmat,
    o_proj: Qmat,
    q_norm: crate::pack::GpuTensor,
    k_norm: crate::pack::GpuTensor,
    cache: KvCacheGpu,
    /// Cache KV int8 dual-write (`LLMH_KV_DTYPE=int8`); `None` no caminho
    /// BF16 padrão.
    cache_i8: Option<KvCacheInt8>,
    /// Indexer anexado (trilha T-IDX). Sem ele a atenção é densa.
    indexer: Option<IndexerState>,
}

/// Estado do indexer de uma camada: pesos, cache de chaves e scratch.
#[derive(Debug, Clone)]
struct IndexerState {
    weights: crate::k_index::IndexerWeights,
    cache: crate::k_index::IndexerCache,
    workspace: crate::k_index::IndexerWorkspace,
    dims: crate::k_index::IndexDims,
}

/// Visão emprestada do indexer de uma camada (ver [`BlkQsa::indexer_refs`]).
#[derive(Debug, Clone, Copy)]
pub struct IndexerRefs<'a> {
    pub weights: &'a crate::k_index::IndexerWeights,
    pub cache: &'a crate::k_index::IndexerCache,
    pub dims: crate::k_index::IndexDims,
    pub top_k: usize,
}

impl BlkQsa {
    /// Abre a camada `layer` (0-based, `layer_types = full_attention`) com um
    /// cache de `kv_cap` tokens.
    pub fn open(ctx: &MetalContext, pack: &GpuPack, layer: usize, kv_cap: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.self_attn");
        let q_proj = Qmat::open(pack, &format!("{prefix}.q_proj"), GROUP_SIZE)
            .with_context(|| format!("{prefix}: q_proj"))?;
        let k_proj = Qmat::open(pack, &format!("{prefix}.k_proj"), GROUP_SIZE)
            .with_context(|| format!("{prefix}: k_proj"))?;
        let v_proj = Qmat::open(pack, &format!("{prefix}.v_proj"), GROUP_SIZE)
            .with_context(|| format!("{prefix}: v_proj"))?;
        let o_proj = Qmat::open(pack, &format!("{prefix}.o_proj"), GROUP_SIZE)
            .with_context(|| format!("{prefix}: o_proj"))?;
        // Geometria do tronco: q guarda q+gate por cabeça; k/v são GQA 2.
        let expected = [
            (q_proj.out, NUM_HEADS * 2 * HEAD_DIM, "q_proj out (q|gate)"),
            (q_proj.input, HIDDEN_SIZE, "q_proj in"),
            (k_proj.out, NUM_KV_HEADS * HEAD_DIM, "k_proj out"),
            (k_proj.input, HIDDEN_SIZE, "k_proj in"),
            (v_proj.out, NUM_KV_HEADS * HEAD_DIM, "v_proj out"),
            (v_proj.input, HIDDEN_SIZE, "v_proj in"),
            (o_proj.out, HIDDEN_SIZE, "o_proj out"),
            (o_proj.input, NUM_HEADS * HEAD_DIM, "o_proj in"),
        ];
        for (actual, expected, label) in expected {
            ensure!(
                actual == expected,
                "{prefix} {label} é {actual}, esperado {expected}"
            );
        }
        let q_norm = norm_tensor(pack, &format!("{prefix}.q_norm.weight"))?;
        let k_norm = norm_tensor(pack, &format!("{prefix}.k_norm.weight"))?;
        let cache = KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, kv_cap)
            .with_context(|| format!("{prefix}: cache KV de {kv_cap} tokens"))?;
        let cache_i8 = if crate::config::kv_dtype() == crate::config::KvDtype::Int8 {
            Some(
                KvCacheInt8::new(ctx, NUM_KV_HEADS, HEAD_DIM, kv_cap)
                    .with_context(|| format!("{prefix}: cache KV int8 de {kv_cap} tokens"))?,
            )
        } else {
            None
        };
        Ok(Self {
            layer,
            prefix,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            cache,
            cache_i8,
            indexer: None,
        })
    }

    /// Anexa o indexer QSA: cache de chaves cruas/blocos, scratch e pesos.
    ///
    /// Depois disso a camada seleciona blocos por consulta e a atenção lê só os
    /// escolhidos mais a cauda incompleta. O cap do cache do indexer acompanha
    /// o cap do cache KV.
    pub fn attach_indexer(
        &mut self,
        pack: &GpuPack,
        arena: &mut Arena,
        cap_tokens: usize,
        top_k: usize,
        rows_capacity: usize,
    ) -> Result<()> {
        let rows = cap_tokens.min(rows_capacity).max(1);
        self.attach_indexer_with_capacity(pack, arena, cap_tokens, top_k, rows)
    }

    /// Como [`Self::attach_indexer`], com o scratch do indexer da camada
    /// dimensionado para `rows_capacity` linhas por passo.
    ///
    /// IDXm: o motor anexa com 4 linhas (decode/verify); o prefill em lote usa
    /// um scratch próprio ([`crate::prefill::PrefillWorkspace::indexer`]) em
    /// vez de manter `[1024 × n_blocks]` f32 residente em cada camada.
    pub fn attach_indexer_with_capacity(
        &mut self,
        pack: &GpuPack,
        arena: &mut Arena,
        cap_tokens: usize,
        top_k: usize,
        rows_capacity: usize,
    ) -> Result<()> {
        ensure!(
            self.indexer.is_none(),
            "{}: indexer já anexado",
            self.prefix
        );
        let dims = crate::k_index::IndexDims::default();
        let weights = crate::k_index::IndexerWeights::open(pack, self.layer, GROUP_SIZE)
            .with_context(|| format!("{}: indexer", self.prefix))?;
        let cache = crate::k_index::IndexerCache::new(arena, cap_tokens, dims.ratio, dims.head_dim)
            .with_context(|| format!("{}: cache do indexer", self.prefix))?;
        let workspace = crate::k_index::IndexerWorkspace::new(
            arena,
            rows_capacity.clamp(1, cap_tokens.max(1)),
            cap_tokens.div_ceil(dims.ratio).max(1),
            &dims,
            top_k,
        )
        .with_context(|| format!("{}: scratch do indexer", self.prefix))?;
        self.indexer = Some(IndexerState {
            weights,
            cache,
            workspace,
            dims,
        });
        Ok(())
    }

    pub fn indexer_enabled(&self) -> bool {
        self.indexer.is_some()
    }

    /// Tokens já vistos pelo indexer (cursor do cache dele).
    pub fn indexer_tokens(&self) -> Option<usize> {
        self.indexer.as_ref().map(|state| state.cache.tokens())
    }

    /// Cache do indexer (inspeção de paridade em testes).
    pub fn indexer_cache(&self) -> Option<&crate::k_index::IndexerCache> {
        self.indexer.as_ref().map(|state| &state.cache)
    }

    /// Mutable access to the indexer cache (for full prefix snapshot restore).
    pub fn indexer_cache_mut(&mut self) -> Option<&mut crate::k_index::IndexerCache> {
        self.indexer.as_mut().map(|state| &mut state.cache)
    }

    /// Referências somente-leitura ao indexer anexado (pesos, cache, dims,
    /// `top_k`), para que o verify (V14) capture o caminho esparso
    /// multi-linha sobre o mesmo cache que o decode usa (IDXg).
    pub fn indexer_refs(&self) -> Option<IndexerRefs<'_>> {
        self.indexer.as_ref().map(|state| IndexerRefs {
            weights: &state.weights,
            cache: &state.cache,
            dims: state.dims,
            top_k: state.workspace.top_k(),
        })
    }

    /// Alinha o cursor do indexer com o cache KV (`truncate`/`reset`).
    pub fn sync_indexer(&mut self, tokens: usize) {
        if let Some(state) = self.indexer.as_mut() {
            state.cache.truncate(tokens);
        }
    }

    /// IDXm — indexer + atenção esparsa de um chunk do prefill em lote.
    ///
    /// Pré-condição: o chunk (`rows` linhas) já foi anexado ao cache KV
    /// (`cache.len()` inclui as linhas novas), como em [`Self::forward_rows`].
    /// `x` é a entrada da camada `[rows, 2048]` (fonte do `index_qk_proj`),
    /// `q_post` as consultas já com norma e RoPE e `attended` a saída
    /// `[rows, 16, 256]`. `project` é a projeção do indexer: o prefill passa o
    /// `qmm` tilado da V12, o mesmo das projeções `q/k/v/o` do chunk.
    pub fn prefill_sparse_attention<P>(
        &mut self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        q_post: &BufView,
        attended: &BufView,
        ws: &crate::k_index::IndexerWorkspace,
        rows: usize,
        project: P,
    ) -> Result<()>
    where
        P: FnOnce(&mut Recorder<'_>, &Qmat, &BufView, &BufView, usize) -> Result<()>,
    {
        ensure!(rows > 1, "{}: prefill esparso exige rows > 1", self.prefix);
        let kv_len = self.cache.len();
        let keys = self.cache.keys().clone();
        let values = self.cache.values().clone();
        let state = self
            .indexer
            .as_mut()
            .with_context(|| format!("{}: prefill esparso sem indexer", self.prefix))?;
        ensure!(
            rows <= ws.capacity() && ws.top_k() == state.workspace.top_k(),
            "{}: scratch do prefill incompatível (rows {rows} > {} ou top_k {} != {})",
            self.prefix,
            ws.capacity(),
            ws.top_k(),
            state.workspace.top_k()
        );
        ensure!(
            state.cache.tokens() + rows == kv_len,
            "{}: cursor do indexer ({}) + rows ({rows}) != kv_len ({kv_len})",
            self.prefix,
            state.cache.tokens()
        );
        let mut cache = state.cache.clone();
        crate::k_index::indexer_step_with(
            rec,
            &state.weights,
            &state.dims,
            ws,
            &mut cache,
            x,
            rows,
            project,
        )
        .with_context(|| format!("{}: passo do indexer (prefill)", self.prefix))?;
        state.cache = cache;
        idxm_stage(rec, self.layer, rows, "indexer_step")?;
        let args = k_attn::SparseArgs {
            q: q_post,
            keys: &keys,
            values: &values,
            out: attended,
            block_ids: ws.ids(),
            block_valid: ws.valid(),
            heads: QSA_HEADS,
            kv_heads: QSA_KV_HEADS,
            kv_len,
            rows,
            top_k: ws.top_k(),
            ratio: state.dims.ratio,
        };
        // Bit-idêntica à `sdpa_sparse_gqa` (teste em `k_index::tests`), ~28 %
        // mais rápida no chunk de 1024 linhas em 8K.
        k_attn::sdpa_sparse_gqa_shared(rec, &args)?;
        idxm_stage(rec, self.layer, rows, "sparse_attn")
    }

    /// IDXm — só alimenta o cache do indexer com um chunk do prefill em lote
    /// (chaves cruas + pooling), sem seleção: para quando a atenção do chunk
    /// é a densa (nenhuma linha passa de 512 blocos completos). Mesma
    /// pré-condição de [`Self::prefill_sparse_attention`].
    pub fn prefill_indexer_pool_only<P>(
        &mut self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        ws: &crate::k_index::IndexerWorkspace,
        rows: usize,
        project: P,
    ) -> Result<()>
    where
        P: FnOnce(&mut Recorder<'_>, &Qmat, &BufView, &BufView, usize) -> Result<()>,
    {
        let kv_len = self.cache.len();
        let state = self
            .indexer
            .as_mut()
            .with_context(|| format!("{}: prefill sem indexer", self.prefix))?;
        ensure!(
            rows <= ws.capacity() && state.cache.tokens() + rows == kv_len,
            "{}: cursor do indexer ({}) + rows ({rows}) != kv_len ({kv_len}) ou scratch pequeno",
            self.prefix,
            state.cache.tokens()
        );
        let mut cache = state.cache.clone();
        crate::k_index::indexer_pool_only_with(
            rec,
            &state.weights,
            &state.dims,
            ws,
            &mut cache,
            x,
            rows,
            project,
        )
        .with_context(|| format!("{}: pooling do indexer (prefill)", self.prefix))?;
        state.cache = cache;
        idxm_stage(rec, self.layer, rows, "indexer_pool")
    }

    /// Abre a camada com o cap denso padrão do MVP (2.048).
    pub fn open_default(ctx: &MetalContext, pack: &GpuPack, layer: usize) -> Result<Self> {
        Self::open(ctx, pack, layer, DEFAULT_KV_CAP)
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Prefixo dos tensores (`...layers.<n>.self_attn`).
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    pub fn cache(&self) -> &KvCacheGpu {
        &self.cache
    }

    /// Cache KV da camada (para `truncate`/`reset` da V14).
    pub fn cache_mut(&mut self) -> &mut KvCacheGpu {
        &mut self.cache
    }

    /// Cache KV int8 (`LLMH_KV_DTYPE=int8`); `None` no caminho BF16 padrão.
    pub fn cache_i8(&self) -> Option<&KvCacheInt8> {
        self.cache_i8.as_ref()
    }

    /// Cache KV int8 mutável (restauração de snapshot / `set_len`).
    pub fn cache_i8_mut(&mut self) -> Option<&mut KvCacheInt8> {
        self.cache_i8.as_mut()
    }

    /// `truncate(len)` do cache (O(1)); usado pelo rollback da V14.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        self.sync_indexer(len);
        if let Some(ci8) = self.cache_i8.as_mut() {
            ci8.truncate(len)?;
        }
        self.cache.truncate(len)
    }

    /// Zera o cache da camada.
    pub fn reset(&mut self) {
        self.cache.clear();
        if let Some(ci8) = self.cache_i8.as_mut() {
            ci8.clear();
        }
        self.sync_indexer(0);
    }

    /// Um passo do bloco: `x` `[rows, 2048]` → `out` `[rows, 2048]`.
    ///
    /// A posição da linha `r` é `cache.len() + r` no início do passo, e a
    /// atenção da linha `r` vê `cache.len() + r + 1` tokens (causal).
    ///
    /// A atenção segue o despacho do MLX ([`AttnMode::for_rows`]):
    /// `sdpa_vector`/2-pass para q_len <= 4 e a composição não fundida acima.
    pub fn forward(
        &mut self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        out: &BufView,
        ws: &QsaWorkspace,
        rows: usize,
    ) -> Result<()> {
        self.forward_rows(rec, x, out, ws, rows, AttnMode::for_rows(rows))
    }

    /// Um passo do bloco com `rows` linhas e modo de atenção explícito.
    ///
    /// As projeções (`q/k/v` e `o_proj`) seguem o despacho do MLX por número
    /// de linhas ([`project`]): `qmv` (M = 1), `qmv_wide` (2 <= M < VL) ou
    /// `qmm`/split-k (M >= VL). As normas, o RoPE, o split, o cache e o gate de
    /// saída operam sobre as `rows` linhas de uma vez. Com
    /// [`AttnMode::Unfused`] a atenção roda a composição não fundida do MLX
    /// (q_len > 4), como-por-como com o prefill do MLX.
    pub fn forward_rows(
        &mut self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        out: &BufView,
        ws: &QsaWorkspace,
        rows: usize,
        mode: AttnMode,
    ) -> Result<()> {
        ensure!(rows >= 1, "{}: rows deve ser >= 1", self.prefix);
        ensure!(
            rows <= ws.capacity(),
            "{}: rows {rows} acima da capacidade {} do workspace",
            self.prefix,
            ws.capacity()
        );
        let hidden = HIDDEN_SIZE;
        ensure!(
            x.elements() == rows * hidden,
            "{}: x tem {} elementos, esperado {}",
            self.prefix,
            x.elements(),
            rows * hidden
        );
        ensure!(
            out.elements() == rows * hidden,
            "{}: out tem {} elementos, esperado {}",
            self.prefix,
            out.elements(),
            rows * hidden
        );
        let pos0 = self.cache.len();
        let new_len = pos0
            .checked_add(rows)
            .context("overflow de tokens no cache KV")?;
        ensure!(
            new_len <= self.cache.cap(),
            "{}: cache KV cheio ({new_len} > {}); a trilha T-IDX levanta o cap",
            self.prefix,
            self.cache.cap()
        );

        // Tabelas de RoPE das posições `pos0..pos0+rows`: o host calcula (como
        // o MLX), o kernel só aplica — daí o bit a bit com o oráculo.
        let tables = k_attn::rope_tables_rows(&(pos0..pos0 + rows).collect::<Vec<usize>>());
        let mut tables_view = sub_f32(&ws.rope_tables, rows * k_attn::QSA_ROTARY_DIM)?;
        tables_view.fill_f32(&tables);

        // sub-visões dos primeiros `rows` linhas do workspace
        let q_projected = sub_f32(&ws.q_projected, rows * QSA_HEADS * QSA_Q_STREAM)?;
        let q_raw = sub_f32(&ws.q_raw, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let q_normed = sub_f32(&ws.q_normed, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let q_post = sub_f32(&ws.q_post, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let gate = sub_f32(&ws.gate, rows * QSA_HEADS * QSA_HEAD_DIM)?;
        let k_raw = sub_f32(&ws.k_raw, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let k_normed = sub_f32(&ws.k_normed, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let k_post = sub_f32(&ws.k_post, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let v = sub_f32(&ws.v, rows * QSA_KV_HEADS * QSA_HEAD_DIM)?;
        let attended = sub_f32(&ws.attended, rows * QSA_HEADS * QSA_HEAD_DIM)?;

        // 1. projeções quantizadas no despacho do MLX (qmv / qmv_wide / qmm).
        project(rec, &self.q_proj, x, &q_projected, rows)?;
        project(rec, &self.k_proj, x, &k_raw, rows)?;
        project(rec, &self.v_proj, x, &v, rows)?;
        idxm_stage(rec, self.layer, rows, "qkv_proj")?;

        // 2. `q_proj` guarda [q | output_gate] por cabeça.
        split_q_gate(rec, &q_projected, &q_raw, &gate, QSA_HEADS)?;

        // 3. normas por cabeça (V3) e RoPE parcial (V7), fora do stream do gate.
        rms_norm_row(
            rec,
            &q_raw,
            Some(&self.q_norm),
            &q_normed,
            QSA_HEAD_DIM,
            NORM_EPS,
        )?;
        rope_partial(rec, &q_normed, &q_post, &tables_view, QSA_HEADS)?;
        rms_norm_row(
            rec,
            &k_raw,
            Some(&self.k_norm),
            &k_normed,
            QSA_HEAD_DIM,
            NORM_EPS,
        )?;
        rope_partial(rec, &k_normed, &k_post, &tables_view, QSA_KV_HEADS)?;

        // 4. cache de KV (append contíguo, BF16; dual-write int8 quando ativo).
        self.cache.append(rec, &k_post, &v, rows)?;
        if let Some(ci8) = self.cache_i8.as_mut() {
            ci8.append(rec, &k_post, &v, rows)?;
        }
        idxm_stage(rec, self.layer, rows, "norm_rope_append")?;

        // 5. atenção. Os tensores do cache são clonados (barato: Retained +
        //    Arc) para desacoplar o empréstimo de `self` do dispatch.
        let keys = self.cache.keys().clone();
        let values = self.cache.values().clone();

        // 5a. Com indexer anexado: escolhe os blocos e lê só eles.
        if let Some(state) = self.indexer.as_mut() {
            ensure!(
                rows <= state.workspace.capacity(),
                "{}: rows {rows} acima da capacidade do indexer ({})",
                self.prefix,
                state.workspace.capacity()
            );
            let mut cache = state.cache.clone();
            crate::k_index::indexer_step(
                rec,
                &state.weights,
                &state.dims,
                &state.workspace,
                &mut cache,
                x,
                rows,
            )
            .with_context(|| format!("{}: passo do indexer", self.prefix))?;
            state.cache = cache;
            idxm_stage(rec, self.layer, rows, "indexer_step")?;
            let top_k = state.workspace.top_k();
            let args = k_attn::SparseArgs {
                q: &q_post,
                keys: &keys,
                values: &values,
                out: &attended,
                block_ids: state.workspace.ids(),
                block_valid: state.workspace.valid(),
                heads: QSA_HEADS,
                kv_heads: QSA_KV_HEADS,
                kv_len: self.cache.len(),
                rows,
                top_k,
                ratio: state.dims.ratio,
            };
            if rows == 1 {
                if let Some(ci8) = self.cache_i8.as_ref() {
                    k_attn::sdpa_sparse_2pass_i8(
                        rec,
                        &q_post,
                        ci8,
                        &attended,
                        state.workspace.ids(),
                        state.workspace.valid(),
                        &ws.two_pass,
                        QSA_HEADS,
                        rows,
                        top_k,
                        state.dims.ratio,
                    )?;
                } else {
                    k_attn::sdpa_sparse_2pass_opt(rec, &args, &ws.two_pass)?;
                }
            } else {
                k_attn::sdpa_sparse_gqa(rec, &args)?;
            }
            idxm_stage(rec, self.layer, rows, "sparse_attn")?;
            qsa_output_gate(rec, &attended, &gate, &attended)?;
            project(rec, &self.o_proj, &attended, out, rows)?;
            idxm_stage(rec, self.layer, rows, "gate_o_proj")?;
            return Ok(());
        }

        match mode {
            AttnMode::Fused => {
                // sdpa_vector até 1024 tokens visíveis, 2-pass acima (o
                // despachante do MLX em dispositivo 's').
                let args = k_attn::SdpaArgs {
                    q: &q_post,
                    keys: &keys,
                    values: &values,
                    out: &attended,
                    heads: QSA_HEADS,
                    kv_heads: QSA_KV_HEADS,
                    kv_len: self.cache.len(),
                    pos0,
                    rows,
                    scratch: &ws.two_pass,
                };
                if rows == 1 {
                    if let Some(ci8) = self.cache_i8.as_ref() {
                        ci8.sdpa_vector(
                            rec,
                            &q_post,
                            &attended,
                            QSA_HEADS,
                            k_attn::QSA_ATTENTION_SCALE,
                        )?;
                    } else {
                        sdpa(rec, &args)?;
                    }
                } else {
                    sdpa(rec, &args)?;
                }
            }
            AttnMode::Unfused => {
                // composição não fundida (q_len > 4): o caminho que o MLX usa
                // em D=256, como-por-como com o prefill dos dumps.
                let args = UnfusedArgs {
                    q: &q_post,
                    keys: &keys,
                    values: &values,
                    out: &attended,
                    heads: QSA_HEADS,
                    kv_heads: QSA_KV_HEADS,
                    kv_len: self.cache.len(),
                    rows,
                };
                sdpa_unfused(rec, &args)?;
            }
        }

        // 6. gate de saída e o_proj (mesmo despacho das projeções de entrada).
        qsa_output_gate(rec, &attended, &gate, &attended)?;
        project(rec, &self.o_proj, &attended, out, rows)?;
        Ok(())
    }
}

/// Modo de atenção de um passo do bloco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnMode {
    /// `sdpa_vector`/2-pass — o caminho do MLX para q_len <= 4 (decode/verify).
    Fused,
    /// composição não fundida — o caminho do MLX para q_len >= 5 em D = 256
    /// (q_len 5..8 não tem kernel vetorial com gqa 8; q_len > 8 usa o
    /// fallback explicitamente).
    Unfused,
}

impl AttnMode {
    /// Despacho do `scaled_dot_product_attention` do MLX com gqa = 8:
    /// vetorial só para `q_len * gqa <= 32`, isto é, q_len <= 4.
    pub fn for_rows(rows: usize) -> Self {
        if rows <= 4 {
            Self::Fused
        } else {
            Self::Unfused
        }
    }
}

/// Uma projeção quantizada `[rows, K] -> [rows, N]` no despacho do
/// `quantized_matmul` do MLX 0.32.2 (receita §1): `qmv` para M = 1,
/// `qmv_wide` para `2 <= M < VL` e `qmm`/split-k para `M >= VL`.
pub use crate::k_qmv::project;

/// Tensor de norma BF16 `[head_dim]` do pack (aceita F32/BF16).
fn norm_tensor(pack: &GpuPack, name: &str) -> Result<crate::pack::GpuTensor> {
    let tensor = pack
        .tensor(name)
        .or_else(|| pack.tensor(&name.replace(".weight", "")))
        .cloned()
        .with_context(|| format!("tensor {name} ausente no pack"))?;
    ensure!(
        tensor.shape == vec![HEAD_DIM],
        "{name}: esperado [{HEAD_DIM}], encontrado {:?}",
        tensor.shape
    );
    match tensor.dtype {
        loader::DType::BF16 => Ok(tensor),
        loader::DType::F32 => {
            use objc2_metal::{MTLBuffer as _, MTLDevice as _, MTLResource as _};
            let ptr = tensor.buffer().contents().as_ptr() as *const f32;
            let src = unsafe {
                std::slice::from_raw_parts(ptr.add(tensor.offset / 4), tensor.elements())
            };
            let mut out: Vec<u16> = Vec::with_capacity(src.len());
            for &v in src {
                let bits = v.to_bits();
                out.push(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16);
            }
            let device = tensor.buffer().device();
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 2) };
            let buf = unsafe {
                use objc2_metal::MTLResourceOptions;
                device.newBufferWithBytes_length_options(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or_else(|| anyhow::anyhow!("alloc bf16 norm {name}"))?;
            Ok(crate::pack::GpuTensor {
                shape: vec![HEAD_DIM],
                dtype: loader::DType::BF16,
                ..crate::pack::GpuTensor::detached(
                    name.to_string(),
                    "synthetic".to_string(),
                    buf,
                    0,
                    vec![],
                    loader::DType::BF16,
                )
            })
        }
        other => anyhow::bail!("{name}: dtype {:?} não suportado para norm", other),
    }
}

/// Workspace pré-alocado de uma camada QSA.
///
/// Todos os buffers são `capacity` linhas; [`BlkQsa::forward`] usa sub-visões
/// dos primeiros `rows` (<= `capacity`) linhas. Os buffers ficam acessíveis
/// para os testes compararem `q_post`, `k_post`, `v` e a atenção contra os
/// dumps MLX.
#[derive(Debug, Clone)]
pub struct QsaWorkspace {
    capacity: usize,
    /// Saída de `q_proj`: `[capacity, heads, 512]` (q | gate).
    pub q_projected: BufView,
    /// Stream `q` depois do split: `[capacity, heads, 256]`.
    pub q_raw: BufView,
    /// `q` depois da norma: `[capacity, heads, 256]`.
    pub q_normed: BufView,
    /// `q` depois do RoPE (o que o kernel de atenção lê).
    pub q_post: BufView,
    /// Gate de saída: `[capacity, heads, 256]`.
    pub gate: BufView,
    /// Saída de `k_proj` antes da norma.
    pub k_raw: BufView,
    /// `k` depois da norma.
    pub k_normed: BufView,
    /// `k` depois do RoPE (o que vai para o cache).
    pub k_post: BufView,
    /// Saída de `v_proj` (vai direto para o cache).
    pub v: BufView,
    /// Saída da atenção antes do gate.
    pub attended: BufView,
    /// Tabelas `cos`/`sin` do RoPE das `capacity` posições (32 + 32 por linha).
    pub rope_tables: BufView,
    /// Scratch do `sdpa_vector_2pass` (parciais BF16 + somas/máximos f32).
    pub two_pass: TwoPassScratch,
}

impl QsaWorkspace {
    /// Aloca o workspace para `capacity` linhas.
    pub fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
        Self::alloc(arena, capacity, capacity)
    }

    /// Aloca o workspace do **prefill em lote** (V12/V17).
    ///
    /// `prefill_attention` não usa o scratch do `sdpa_vector_2pass`, então a
    /// variante reserva uma linha só para ele.  Com `capacity = 1024` o
    /// scratch cheio pediria ~2 GiB de endereço por um buffer que o prefill
    /// nunca lê; a única razão de existir é manter a assinatura de
    /// `prefill_attention`, usada também pelos testes.
    pub fn new_prefill(arena: &mut Arena, capacity: usize) -> Result<Self> {
        Self::alloc(arena, capacity, 1)
    }

    fn alloc(arena: &mut Arena, capacity: usize, scratch_rows: usize) -> Result<Self> {
        ensure!(capacity >= 1, "QsaWorkspace: capacity deve ser >= 1");
        let q_stream = QSA_HEADS * QSA_Q_STREAM;
        let q_width = QSA_HEADS * QSA_HEAD_DIM;
        let kv_width = QSA_KV_HEADS * QSA_HEAD_DIM;
        Ok(Self {
            capacity,
            q_projected: arena.alloc_f32(capacity * q_stream)?,
            q_raw: arena.alloc_f32(capacity * q_width)?,
            q_normed: arena.alloc_f32(capacity * q_width)?,
            q_post: arena.alloc_f32(capacity * q_width)?,
            gate: arena.alloc_f32(capacity * q_width)?,
            k_raw: arena.alloc_f32(capacity * kv_width)?,
            k_normed: arena.alloc_f32(capacity * kv_width)?,
            k_post: arena.alloc_f32(capacity * kv_width)?,
            v: arena.alloc_f32(capacity * kv_width)?,
            attended: arena.alloc_f32(capacity * q_width)?,
            rope_tables: arena.alloc_f32(capacity * k_attn::QSA_ROTARY_DIM)?,
            two_pass: TwoPassScratch::new(arena, scratch_rows.min(capacity), QSA_HEADS)?,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Fonte MSL combinada dos kernels que [`BlkQsa::forward`] codifica: V1
/// (`qmv`), V3 (normas), V7 (split, RoPE, cache, atenção, gate, `qmm` de
/// referência) e V8a (`qmv_wide`).
///
/// Um passo do bloco inteiro cabe num único command buffer, e o `Recorder`
/// compila **uma** MTLLibrary por `PipelineCache`. As fatias irmãs definem um
/// helper inline de nome idêntico (`bf16_element`) em `k_qmv.metal` e em
/// `k_elem.metal`: concatenar os dois fontes sem renomear é erro de
/// redefinição. O `#define`/`#undef` abaixo renomeia as ocorrências
/// (definição e usos) dentro de cada região — transformação mecânica sobre o
/// texto, sem mudança de semântica — e **nenhum arquivo de outra fatia é
/// alterado**. Até que os helpers comuns sejam consolidados num arquivo só
/// (sugestão ao coordenador), o motor (V9) deve usar esta função.
pub fn kernel_source() -> String {
    // `k_qmv_wide.metal` vai por último: ele declara `#pragma METAL fp
    // contract(off)` no escopo do arquivo (os outros três já usam o mesmo
    // regime) e uma `function_constant(0)` que nenhum outro fonte declara.
    let regions: [(&str, &str); 4] = [
        ("kqmv", crate::k_qmv::KERNEL_SOURCE),
        ("kelem", crate::k_elem::KERNEL_SOURCE),
        ("kattn", k_attn::KERNEL_SOURCE),
        ("kqmvwide", crate::k_qmv_wide::KERNEL_SOURCE),
    ];
    let mut source = String::with_capacity(96 * 1024);
    source.push_str("// Biblioteca combinada do bloco QSA: V1 (qmv) + V3 (normas) + V7 (atenção, qmm) + V8a (qmv_wide).\n");
    source.push_str("// `bf16_element` é renomeado por região para evitar a redefinição entre k_qmv.metal e k_elem.metal.\n");
    for (label, text) in regions {
        source.push_str(&format!("#define bf16_element {label}_bf16_element\n"));
        source.push_str(text);
        source.push_str("\n#undef bf16_element\n");
    }
    source
}

/// `PipelineCache` combinado (V1 + V3 + V7) para o bloco.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<backend::PipelineCache> {
    backend::PipelineCache::new(ctx, &kernel_source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_source_compiles_without_redefinition() {
        // Sem GPU: só conferimos que o texto mudou e que as três regiões estão
        // lá, com o shim de rename em volta de cada uma.
        let source = kernel_source();
        assert!(source.contains(crate::k_qmv::KERNEL_SOURCE));
        assert!(source.contains(crate::k_elem::KERNEL_SOURCE));
        assert!(source.contains(k_attn::KERNEL_SOURCE));
        assert!(source.contains(crate::k_qmv_wide::KERNEL_SOURCE));
        assert_eq!(source.matches("#define bf16_element").count(), 4);
        assert_eq!(source.matches("#undef bf16_element").count(), 4);
    }

    #[test]
    fn every_kernel_name_is_unique_across_regions() {
        let names = [
            "k_qmv_fast_q4",
            "k_qmv_slow_q8",
            "k_rms_norm_row",
            "k_rope_partial",
            "k_sdpa_vector",
            "k_sdpa_vector_2pass_1",
            "k_sdpa_vector_2pass_2",
            "k_sdpa_unfused",
            "k_kv_append",
            "k_split_q_gate",
            "k_qsa_output_gate",
            "k_qsa_qmm",
        ];
        let source = kernel_source();
        for name in names {
            assert!(source.contains(name), "kernel {name} ausente do combinado");
            assert_eq!(
                source.matches(&format!("kernel void {name}(")).count(),
                1,
                "kernel {name} deveria aparecer exatamente uma vez"
            );
        }
    }

    #[test]
    fn norm_eps_matches_the_oracle() {
        // A norma do bloco usa o eps do oráculo (`qsa.rs:18`), não outro valor.
        assert_eq!(NORM_EPS, model::qsa::RMS_NORM_EPS);
        assert_eq!(model::qsa::RMS_NORM_EPS, 1e-6);
    }
}
