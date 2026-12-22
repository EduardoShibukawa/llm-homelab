//! Buffers de arena (workspaces) de um chunk do prefill em lote.

use super::*;

/// Ativações grandes do GDN para um chunk.
pub struct GdnWorkspace {
    pub qkv: BufView,
    pub z: BufView,
    pub a: BufView,
    pub b: BufView,
    pub conv: BufView,
    pub activated: BufView,
    pub q_l2: BufView,
    pub q: BufView,
    pub k: BufView,
    pub v: BufView,
    pub g: BufView,
    pub beta: BufView,
    pub a_plus: BufView,
    pub softplus: BufView,
    pub y: BufView,
    pub normed: BufView,
    pub gated: BufView,
}

impl GdnWorkspace {
    fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
        Ok(Self {
            qkv: arena.alloc_f32(capacity * GDN_CONV_DIM)?,
            z: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            a: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            b: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            conv: arena.alloc_f32(capacity * GDN_CONV_DIM)?,
            activated: arena.alloc_f32(capacity * GDN_CONV_DIM)?,
            q_l2: arena.alloc_f32(capacity * GDN_KEY_DIM)?,
            q: arena.alloc_f32(capacity * GDN_KEY_DIM)?,
            k: arena.alloc_f32(capacity * GDN_KEY_DIM)?,
            v: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            g: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            beta: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            a_plus: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            softplus: arena.alloc_f32(capacity * GDN_VALUE_HEADS)?,
            y: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            normed: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
            gated: arena.alloc_f32(capacity * GDN_VALUE_DIM)?,
        })
    }
}

/// Ativações do MoE em lote.  Os outputs dos experts ficam ordenados por
/// expert; `sorted_pos` permite reconstituir a ordem do router no combine.
pub struct MoeWorkspace {
    pub router_logits: BufView,
    pub router_probs: BufView,
    pub idx_desc: BufView,
    pub idx_asc: BufView,
    pub w_desc: BufView,
    pub w_asc: BufView,
    pub offsets: BufView,
    pub counts: BufView,
    pub token_indices: BufView,
    pub expert_indices: BufView,
    pub x_pairs: BufView,
    pub sorted_pos: BufView,
    pub pair_indices: BufView,
    pub gate: BufView,
    pub up: BufView,
    pub hidden: BufView,
    pub expert_out: BufView,
    pub shared_gate: BufView,
    pub shared_up: BufView,
    pub shared_hidden: BufView,
    pub shared_out: BufView,
    pub switch: BufView,
    pub gain: BufView,
    /// IDXn: lista de tiles `(expert, m0)` (`uint2`) e o total (`uint`).
    pub idxn_tiles: BufView,
    pub idxn_tile_total: BufView,
    /// IDXn: teto de tiles (`pairs / BM + experts`), tamanho do grid.
    pub idxn_max_tiles: usize,
}

impl MoeWorkspace {
    pub(super) fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
        let pairs = capacity * TOP_K;
        Ok(Self {
            router_logits: arena.alloc_f32(capacity * NUM_EXPERTS)?,
            router_probs: arena.alloc_f32(capacity * NUM_EXPERTS)?,
            idx_desc: arena.alloc(capacity * TOP_K, ElementType::U32)?,
            idx_asc: arena.alloc(capacity * TOP_K, ElementType::U32)?,
            w_desc: arena.alloc_f32(capacity * TOP_K)?,
            w_asc: arena.alloc_f32(capacity * TOP_K)?,
            offsets: arena.alloc(NUM_EXPERTS, ElementType::U32)?,
            counts: arena.alloc(NUM_EXPERTS, ElementType::U32)?,
            token_indices: arena.alloc(pairs, ElementType::U32)?,
            expert_indices: arena.alloc(pairs, ElementType::U32)?,
            x_pairs: arena.alloc_f32(pairs * MOE_HIDDEN)?,
            sorted_pos: arena.alloc(capacity * TOP_K, ElementType::U32)?,
            pair_indices: {
                let mut v = arena.alloc(pairs, ElementType::U32)?;
                let seq: Vec<u32> = (0..pairs as u32).collect();
                fill_u32(&mut v, &seq)?;
                v
            },
            gate: arena.alloc_f32(pairs * MOE_INTERMEDIATE)?,
            up: arena.alloc_f32(pairs * MOE_INTERMEDIATE)?,
            hidden: arena.alloc_f32(pairs * MOE_INTERMEDIATE)?,
            expert_out: arena.alloc_f32(pairs * MOE_HIDDEN)?,
            shared_gate: arena.alloc_f32(capacity * MOE_INTERMEDIATE)?,
            shared_up: arena.alloc_f32(capacity * MOE_INTERMEDIATE)?,
            shared_hidden: arena.alloc_f32(capacity * MOE_INTERMEDIATE)?,
            shared_out: arena.alloc_f32(capacity * MOE_HIDDEN)?,
            switch: arena.alloc_f32(capacity)?,
            gain: arena.alloc_f32(capacity)?,
            idxn_tiles: arena.alloc(2 * idxn_max_tiles(pairs), ElementType::U32)?,
            idxn_tile_total: arena.alloc(4, ElementType::U32)?,
            idxn_max_tiles: idxn_max_tiles(pairs),
        })
    }
}

/// IDXn: teto do número de tiles de [`IDXN_V1_BM`] linhas para `pairs` pares
/// (`sum(ceil(c_e / BM)) <= pairs / BM + experts`).
pub fn idxn_max_tiles(pairs: usize) -> usize {
    pairs.div_ceil(IDXN_V1_BM) + NUM_EXPERTS
}

/// Estado persistente do PLE ao longo dos chunks do prefill.
pub struct PleWorkspace {
    pub conv_state: BufView,
    pub history: [i64; PLE_CONTEXT_LEN],
}

impl PleWorkspace {
    fn new(arena: &mut Arena) -> Result<Self> {
        let mut conv_state = arena.alloc_f32(PLE_CONV_STATE_LEN * PLE_FLAT)?;
        conv_state.fill_f32(&vec![0.0; PLE_CONV_STATE_LEN * PLE_FLAT]);
        Ok(Self {
            conv_state,
            history: [PLE_EOS_ID; PLE_CONTEXT_LEN],
        })
    }
}

/// Workspace completo de um chunk do prefill.
pub struct PrefillWorkspace {
    pub capacity: usize,
    pub tokens: BufView,
    pub embedded: BufView,
    pub hyper: BufView,
    pub block_out: BufView,
    pub hc_workspace: HcWorkspace,
    pub hc_outputs: HcOutputs,
    pub qsa_workspace: QsaWorkspace,
    pub gdn_workspace: GdnWorkspace,
    pub moe_workspace: MoeWorkspace,
    pub ple_workspace: PleWorkspace,
    /// Scratch do split-k do `qmm` (f32).
    pub qmm_partials: BufView,
    /// IDXm: scratch do indexer QSA do chunk (compartilhado pelas camadas
    /// QSA, que rodam em sequência no mesmo command buffer). `None` sem o
    /// indexer.
    pub indexer: Option<crate::k_index::IndexerWorkspace>,
}

/// Capacidade de arena para um prompt de `rows` tokens.
///
/// É o maior chunk que o laço de [`crate::prefill`] vai pedir: nunca acima de
/// [`PREFILL_CHUNK`], nunca abaixo de [`MIN_BATCH_ROWS`] (o piso do contrato
/// do workspace).  Antes alocávamos sempre `PREFILL_CHUNK`, então um prompt de
/// 200 tokens pagava pelas 1024 linhas (V18).
pub fn workspace_capacity(rows: usize) -> usize {
    rows.min(prefill_chunk()).max(MIN_BATCH_ROWS)
}

impl PrefillWorkspace {
    pub fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
        ensure!(
            capacity >= MIN_BATCH_ROWS,
            "prefill: capacity mínima {MIN_BATCH_ROWS}"
        );
        Ok(Self {
            capacity,
            tokens: arena.alloc(capacity, ElementType::U32)?,
            embedded: arena.alloc_f32(capacity * HIDDEN_SIZE)?,
            hyper: arena.alloc_f32(capacity * 4 * HIDDEN_SIZE)?,
            block_out: arena.alloc_f32(capacity * HIDDEN_SIZE)?,
            hc_workspace: HcWorkspace::new(arena, capacity, HIDDEN_SIZE, 4, 256)?,
            hc_outputs: HcOutputs::new(arena, capacity, HIDDEN_SIZE, 4)?,
            // `prefill_attention` descarta o scratch do 2-pass: não pague por ele.
            qsa_workspace: QsaWorkspace::new_prefill(arena, capacity)?,
            gdn_workspace: GdnWorkspace::new(arena, capacity)?,
            moe_workspace: MoeWorkspace::new(arena, capacity)?,
            ple_workspace: PleWorkspace::new(arena)?,
            // O maior caso real é q/k/v [8192, 2048] com split_k=1.  As
            // matrizes estreitas podem pedir até 32 partições, mas possuem
            // bem menos de 8192 colunas.
            qmm_partials: arena.alloc_f32(capacity * 8192)?,
            indexer: None,
        })
    }

    /// IDXm: como [`Self::new`], com o scratch do indexer para `capacity`
    /// linhas, até `max_blocks` blocos no histórico e `top_k` blocos por linha.
    pub fn with_indexer(
        arena: &mut Arena,
        capacity: usize,
        max_blocks: usize,
        top_k: usize,
    ) -> Result<Self> {
        let mut workspace = Self::new(arena, capacity)?;
        workspace.indexer = Some(crate::k_index::IndexerWorkspace::new(
            arena,
            capacity,
            max_blocks,
            &crate::k_index::IndexDims::default(),
            top_k,
        )?);
        Ok(workspace)
    }
}
