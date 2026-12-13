//! V12 — prefill do tronco em lote na GPU.
//!
//! O caminho batched mantém `M = T` nas projeções quantizadas, no roteador,
//! no MoE, no GDN e na atenção.  Ele reutiliza as APIs já aprovadas das
//! fatias irmãs (`qmm`/V8b, `qkv`/V2a, HC/V4b, PLE/V6 e QSA/V7) e acrescenta
//! apenas a composição de largura T e a ordenação GPU dos pares do MoE.
//!
//! O chunk padrão tem 512 tokens.  Um chunk precisa de pelo menos 128 linhas:
//! é o limiar do despachante `gather_qmm_rhs` (`R / E >= 4`, com `R=T*8` e
//! `E=256`).  O fallback para tokens isolados é o decode M=1 já validado.

use anyhow::{Context, Result, anyhow, ensure};

use backend::{DispatchShape, PipelineKey, Recorder};
use loader::Pack;
use objc2_metal::MTLSize;

use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_STATE_LEN, GDN_HEAD_DIM, GDN_KEY_DIM,
    GDN_KEY_HEADS, GDN_REC_STATE_LEN, GDN_VALUE_DIM, GDN_VALUE_HEADS,
};
use model::moe_block::{HIDDEN as MOE_HIDDEN, INTERMEDIATE as MOE_INTERMEDIATE};
use model::ple::{
    PLE_CONTEXT_LEN, PLE_CONV_STATE_LEN, PLE_EMBED_DIM, PLE_EOS_ID, PLE_FLAT, PLE_HIDDEN,
    PLE_STREAMS, PleWeights,
};
use model::qsa::{HEAD_DIM, HIDDEN_SIZE, NUM_HEADS, NUM_KV_HEADS};

use crate::arena::{Arena, BufView, ElementType};
use crate::blk_gdn::{GdnStateGpu, KERNEL_COMPUTE_G_PRECISE, KERNEL_L2NORM_PRECISE};
use crate::blk_hc::{HcOutputs, HcWorkspace, down_silu, hc_sigmoid, inject_gate};
use crate::blk_ple;
use crate::blk_qsa::QsaWorkspace;
use crate::k_attn;
use crate::k_dense;
use crate::k_elem;
use crate::k_gather::{GatherMat, router_normalize, router_softmax, router_topk};
use crate::k_gdn;
use crate::k_qmm::{self, GatherQmat};
use crate::k_qmv::Qmat;
use crate::pack::{GpuPack, GpuTensor};

/// MSL próprio da fatia (ordenação/combine do MoE e atenção do prefill).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_prefill_attn.metal");

pub const KERNEL_MOE_SORT: &str = "k_prefill_moe_sort";
pub const KERNEL_MOE_COMBINE: &str = "k_prefill_moe_combine";
pub const KERNEL_GATHER_ROWS: &str = "k_prefill_gather_rows";
pub const KERNEL_QMV_BATCH_Q4: &str = "k_prefill_qmv_batch_q4";
pub const KERNEL_QMV_BATCH_Q8: &str = "k_prefill_qmv_batch_q8";
pub const KERNEL_QMM_Q4: &str = "k_prefill_qmm_q4";
pub const KERNEL_QMM_Q8: &str = "k_prefill_qmm_q8";
pub const KERNEL_GATHER_Q4: &str = "k_prefill_gather_qmm_rhs_q4";
pub const KERNEL_GATHER_Q8: &str = "k_prefill_gather_qmm_rhs_q8";
pub const KERNEL_GATHER_DUAL_Q4: &str = "k_prefill_gather_qmm_rhs_dual_q4";
pub const KERNEL_GATHER_DUAL_Q8: &str = "k_prefill_gather_qmm_rhs_dual_q8";
pub const KERNEL_ATTENTION: &str = "k_prefill_attention";

/// Chunk canônico do prefill batched.
pub const PREFILL_CHUNK: usize = 512;
/// Número de experts do tronco.
pub const NUM_EXPERTS: usize = model::moe_block::NUM_EXPERTS;
/// Experts por token.
pub const TOP_K: usize = model::moe_block::TOP_K;
/// Linhas mínimas para o caminho `gather_qmm_rhs` (`T*8/256 >= 4`).
pub const MIN_BATCH_ROWS: usize = 128;
/// Grupo de quantização do tronco.
const GROUP_SIZE: usize = 64;

const GDN_ELEM_THREADS: usize = 256;
const GDN_REC_THREADS: usize = 32;
const PREFILL_ATTN_THREADS: usize = 32;
const PREFILL_COMBINE_THREADS: usize = 256;

fn moe_sort_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MOE_SORT)
}

fn moe_combine_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MOE_COMBINE)
}

fn gather_rows_key() -> PipelineKey {
    PipelineKey::new(KERNEL_GATHER_ROWS)
}

fn attention_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ATTENTION)
}

/// Sub-visão f32 alinhada de `start..start+elements`.
pub fn slice_f32(view: &BufView, start: usize, elements: usize) -> Result<BufView> {
    let end = start
        .checked_add(elements)
        .context("prefill: sub-visão f32 estoura")?;
    ensure!(
        end <= view.elements(),
        "prefill: sub-visão [{start}, {end}) acima de {}",
        view.elements()
    );
    ensure!(
        view.element_len_bytes() == view.elements() * 4 && view.offset() % 4 == 0,
        "prefill: sub-visão precisa ser f32 alinhada"
    );
    let mut slice = view.clone();
    slice.rebind(view.offset() + start * 4, elements, 4);
    Ok(slice)
}

/// Preenche uma vista u32 sem depender de uma API mutável específica de u32
/// na arena.
pub fn fill_u32(view: &mut BufView, values: &[u32]) -> Result<()> {
    ensure!(
        view.elements() >= values.len(),
        "prefill: fill_u32 em vista curta"
    );
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    view.as_bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
    Ok(())
}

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
}

impl MoeWorkspace {
    fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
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
            pair_indices: arena.alloc(pairs, ElementType::U32)?,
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
        })
    }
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
}

impl PrefillWorkspace {
    pub fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
        ensure!(capacity >= MIN_BATCH_ROWS, "prefill: capacity mínima {MIN_BATCH_ROWS}");
        Ok(Self {
            capacity,
            tokens: arena.alloc(capacity, ElementType::U32)?,
            embedded: arena.alloc_f32(capacity * HIDDEN_SIZE)?,
            hyper: arena.alloc_f32(capacity * 4 * HIDDEN_SIZE)?,
            block_out: arena.alloc_f32(capacity * HIDDEN_SIZE)?,
            hc_workspace: HcWorkspace::new(arena, capacity, HIDDEN_SIZE, 4, 256)?,
            hc_outputs: HcOutputs::new(arena, capacity, HIDDEN_SIZE, 4)?,
            qsa_workspace: QsaWorkspace::new(arena, capacity)?,
            gdn_workspace: GdnWorkspace::new(arena, capacity)?,
            moe_workspace: MoeWorkspace::new(arena, capacity)?,
            ple_workspace: PleWorkspace::new(arena)?,
            // O maior caso real é q/k/v [8192, 2048] com split_k=1.  As
            // matrizes estreitas podem pedir até 32 partições, mas possuem
            // bem menos de 8192 colunas.
            qmm_partials: arena.alloc_f32(capacity * 8192)?,
        })
    }
}

// ------------------------------------------------------------------ pesos

/// Pesos quantizados de uma camada GDN, abertos no pack no-copy.
pub struct GdnWeights {
    in_proj_qkv: Qmat,
    in_proj_z: Qmat,
    in_proj_b: Qmat,
    in_proj_a: Qmat,
    out_proj: Qmat,
    conv_weight: GpuTensor,
    a_log: GpuTensor,
    dt_bias: GpuTensor,
    norm_weight: GpuTensor,
}

impl GdnWeights {
    pub fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.linear_attn");
        let qkv = Qmat::open(pack, &format!("{prefix}.in_proj_qkv"), GROUP_SIZE)?;
        let z = Qmat::open(pack, &format!("{prefix}.in_proj_z"), GROUP_SIZE)?;
        let b = Qmat::open(pack, &format!("{prefix}.in_proj_b"), GROUP_SIZE)?;
        let a = Qmat::open(pack, &format!("{prefix}.in_proj_a"), GROUP_SIZE)?;
        let out = Qmat::open(pack, &format!("{prefix}.out_proj"), GROUP_SIZE)?;
        Ok(Self {
            in_proj_qkv: qkv,
            in_proj_z: z,
            in_proj_b: b,
            in_proj_a: a,
            out_proj: out,
            conv_weight: tensor(pack, &format!("{prefix}.conv1d.weight"))?,
            a_log: tensor(pack, &format!("{prefix}.A_log"))?,
            dt_bias: tensor(pack, &format!("{prefix}.dt_bias"))?,
            norm_weight: tensor(pack, &format!("{prefix}.norm.weight"))?,
        })
    }
}

/// Pesos quantizados de uma camada QSA.
pub struct QsaWeights {
    q_proj: Qmat,
    k_proj: Qmat,
    v_proj: Qmat,
    o_proj: Qmat,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
}

impl QsaWeights {
    pub fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.self_attn");
        Ok(Self {
            q_proj: Qmat::open(pack, &format!("{prefix}.q_proj"), GROUP_SIZE)?,
            k_proj: Qmat::open(pack, &format!("{prefix}.k_proj"), GROUP_SIZE)?,
            v_proj: Qmat::open(pack, &format!("{prefix}.v_proj"), GROUP_SIZE)?,
            o_proj: Qmat::open(pack, &format!("{prefix}.o_proj"), GROUP_SIZE)?,
            q_norm: tensor(pack, &format!("{prefix}.q_norm.weight"))?,
            k_norm: tensor(pack, &format!("{prefix}.k_norm.weight"))?,
        })
    }
}

/// Pesos quantizados do MoE de uma camada.
pub struct MoeWeights {
    router: Qmat,
    shared_gate: Qmat,
    shared_up: Qmat,
    shared_down: Qmat,
    shared_switch: Qmat,
    expert_gate: GatherMat,
    expert_up: GatherMat,
    expert_down: GatherMat,
}

impl MoeWeights {
    pub fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.mlp");
        Ok(Self {
            router: Qmat::open(pack, &format!("{prefix}.gate"), GROUP_SIZE)?,
            shared_gate: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert.gate_proj"),
                GROUP_SIZE,
            )?,
            shared_up: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert.up_proj"),
                GROUP_SIZE,
            )?,
            shared_down: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert.down_proj"),
                GROUP_SIZE,
            )?,
            shared_switch: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert_gate"),
                GROUP_SIZE,
            )?,
            expert_gate: GatherMat::open(
                pack,
                &format!("{prefix}.switch_mlp.gate_proj"),
                GROUP_SIZE,
            )?,
            expert_up: GatherMat::open(
                pack,
                &format!("{prefix}.switch_mlp.up_proj"),
                GROUP_SIZE,
            )?,
            expert_down: GatherMat::open(
                pack,
                &format!("{prefix}.switch_mlp.down_proj"),
                GROUP_SIZE,
            )?,
        })
    }
}

fn tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("prefill: tensor {name} ausente"))
}

/// Pesos de uma hiper-conexão usados pelo prefill em lote.
pub struct HcWeights {
    norm: GpuTensor,
    down: GpuTensor,
    up: GpuTensor,
    inject: GpuTensor,
}

impl HcWeights {
    pub fn open(pack: &GpuPack, layer: usize, attention: bool) -> Result<Self> {
        let layer_base = format!("language_model.model.layers.{layer}");
        let base = if attention {
            format!("{layer_base}.attn_hyper_connection")
        } else {
            format!("{layer_base}.mlp_hyper_connection")
        };
        Ok(Self {
            norm: tensor(pack, &format!("{base}.hc_norm.weight"))?,
            down: tensor(pack, &format!("{base}.input_mix_weight_down.weight"))?,
            up: tensor(pack, &format!("{base}.input_mix_weight_up.weight"))?,
            inject: tensor(pack, &format!("{base}.block_inject_weight.weight"))?,
        })
    }
}

/// Executa uma linha do GEMV denso com a aritmética M=1 do decode.
///
/// O `dense_steel` da V4a é mais rápido, mas muda a ordem da soma quando
/// `M > 1`.  O gate V12 compara o prefill em lote com o prefill por decode;
/// por isso cada linha usa aqui o mesmo `gemv` bit-exato do caminho aprovado.
fn dense_gemv_rows(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    rows: usize,
    out: usize,
    input: usize,
) -> Result<()> {
    for row in 0..rows {
        let x_row = slice_f32(x, row * input, input)?;
        let y_row = slice_f32(y, row * out, out)?;
        k_dense::gemv(rec, &x_row, weight, &y_row, out, input)
            .with_context(|| format!("prefill: dense gemv {}", weight.name))?;
    }
    Ok(())
}

/// `hc_read` em largura `rows`, preservando a aritmética M=1 do decode.
pub fn hc_read(
    rec: &mut Recorder<'_>,
    weights: &HcWeights,
    hyper: &BufView,
    ws: &HcWorkspace,
    out: &HcOutputs,
    rows: usize,
) -> Result<()> {
    const HIDDEN: usize = 2048;
    const STREAMS: usize = 4;
    const LOWRANK: usize = 256;
    const EPS: f32 = 1e-6;

    let flat = HIDDEN * STREAMS;
    let normed = slice_f32(&ws.normed, 0, rows * flat)?;
    let mut mix = slice_f32(&ws.mix, 0, rows * LOWRANK)?;
    let gates = slice_f32(&ws.gates, 0, rows * flat)?;
    let product = slice_f32(&ws.product, 0, rows * flat)?;
    let mixed = slice_f32(&out.mixed, 0, rows * HIDDEN)?;

    k_elem::grouped_rms_norm(rec, hyper, &weights.norm, &normed, HIDDEN, EPS)?;
    dense_gemv_rows(rec, &normed, &weights.down, &mut mix, rows, LOWRANK, flat)?;
    down_silu(rec, &mut mix, STREAMS)?;
    dense_gemv_rows(rec, &mix, &weights.up, &gates, rows, flat, LOWRANK)?;
    hc_sigmoid(rec, &gates, &gates)?;
    k_elem::mul_rp(rec, &gates, &normed, &product)?;
    k_elem::mean_streams(rec, &product, &mixed, STREAMS, HIDDEN)?;
    let mut inject = slice_f32(&out.inject, 0, rows * STREAMS)?;
    dense_gemv_rows(rec, &normed, &weights.inject, &mut inject, rows, STREAMS, flat)?;
    inject_gate(rec, &mut inject, STREAMS)?;
    Ok(())
}

/// PLE em largura `rows`, com as projeções densas no mesmo regime M=1 do
/// decode e o estado convolucional maintained entre chunks.
pub fn ple_layer(
    rec: &mut Recorder<'_>,
    scratch_arena: &mut Arena,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer: usize,
    hidden: &BufView,
    ids: &[u32],
    ws: &mut PleWorkspace,
) -> Result<BufView> {
    let rows = ids.len();
    ensure!(rows > 0, "prefill PLE: ids vazio");
    ensure!(
        hidden.elements() == rows * PLE_FLAT,
        "prefill PLE: hidden {} != {rows}*{PLE_FLAT}",
        hidden.elements()
    );

    let weights = PleWeights::load(cpu_pack, layer)?;
    let embedding = weights.embedding(ids, ws.history)?;
    ensure!(
        embedding.values.len() == rows * PLE_EMBED_DIM,
        "prefill PLE: embedding tem {} elementos",
        embedding.values.len()
    );

    let base = format!("language_model.model.layers.{layer}.ple");
    let key_proj = tensor(gpu_pack, &format!("{base}.key_proj.weight"))?;
    let value_proj = tensor(gpu_pack, &format!("{base}.value_proj.weight"))?;
    let norm_key = tensor(gpu_pack, &format!("{base}.norm_key.weight"))?;
    let norm_query = tensor(gpu_pack, &format!("{base}.norm_query.weight"))?;
    let norm_conv = tensor(gpu_pack, &format!("{base}.norm_conv.weight"))?;
    let conv_weight = tensor(gpu_pack, &format!("{base}.conv_weight"))?;

    let mut embedding_gpu = scratch_arena.alloc_f32(rows * PLE_EMBED_DIM)?;
    embedding_gpu.fill_f32(&embedding.values);
    let key = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let value = scratch_arena.alloc_f32(rows * PLE_HIDDEN)?;
    let key_normed = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let query_normed = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let gates = scratch_arena.alloc_f32(rows * PLE_STREAMS)?;
    let gated = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let normed_gated = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let convolution = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let activated = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let output = scratch_arena.alloc_f32(rows * PLE_FLAT)?;

    dense_gemv_rows(
        rec,
        &embedding_gpu,
        &key_proj,
        &key,
        rows,
        PLE_FLAT,
        PLE_EMBED_DIM,
    )?;
    dense_gemv_rows(
        rec,
        &embedding_gpu,
        &value_proj,
        &value,
        rows,
        PLE_HIDDEN,
        PLE_EMBED_DIM,
    )?;
    k_elem::grouped_rms_norm(
        rec,
        &key,
        &norm_key,
        &key_normed,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    k_elem::grouped_rms_norm(
        rec,
        hidden,
        &norm_query,
        &query_normed,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    blk_ple::gate(
        rec,
        &key_normed,
        &query_normed,
        &value,
        &gated,
        &gates,
    )?;
    k_elem::grouped_rms_norm(
        rec,
        &gated,
        &norm_conv,
        &normed_gated,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    blk_ple::conv1d(
        rec,
        &normed_gated,
        &conv_weight,
        &ws.conv_state,
        &convolution,
    )?;
    k_elem::silu(rec, &convolution, &activated)?;
    k_elem::add_rp(rec, &gated, &activated, &output)?;
    ws.history = embedding.next_history;
    Ok(output)
}

// ------------------------------------------------------------------ GDN

pub fn qmm_project(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    if mat.is_fast() {
        let kernel = if mat.bits == 4 {
            KERNEL_QMV_BATCH_Q4
        } else if mat.bits == 8 {
            KERNEL_QMV_BATCH_Q8
        } else {
            return Err(anyhow!("prefill: bits {} não suportado", mat.bits));
        };
        rec.dispatch(
            &PipelineKey::new(kernel),
            &[
                (x.buffer(), x.offset()),
                (mat.weight.buffer(), mat.weight.offset),
                (mat.scales.buffer(), mat.scales.offset),
                (mat.biases.buffer(), mat.biases.offset),
                (y.buffer(), y.offset()),
            ],
            &[
                mat.input as u32,
                mat.out as u32,
                rows as u32,
                mat.group_size as u32,
            ],
            5,
            DispatchShape {
                threadgroups: MTLSize {
                    width: mat.out.div_ceil(8),
                    height: rows,
                    depth: 1,
                },
                threads_per_threadgroup: MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            },
        )
        .with_context(|| format!("prefill: qmv batch {}", mat.weight.name))?;
        return Ok(());
    }
    for row in 0..rows {
        let x_row = slice_f32(x, row * mat.input, mat.input)?;
        let y_row = slice_f32(y, row * mat.out, mat.out)?;
        crate::k_qmv::qmv(rec, mat, &x_row, &y_row)
            .with_context(|| format!("prefill: qmv {}", mat.weight.name))?;
    }
    Ok(())
}

/// Uma camada GDN em largura `rows`.
///
/// As projeções usam o `qmm` da V8b.  A convolução e o delta-rule scan usam
/// os kernels V5a/V5b, mas são despachados diretamente para remover o limite
/// de quatro linhas dos wrappers de decode: o kernel da convolução já percorre
/// T linhas e o da recorrência faz o scan sequencial por token dentro do mesmo
/// dispatch (um simdgroup por `(head, dv)`).
pub fn gdn_layer(
    rec: &mut Recorder<'_>,
    weights: &GdnWeights,
    x: &BufView,
    out: &BufView,
    state: &GdnStateGpu,
    ws: &GdnWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows >= MIN_BATCH_ROWS, "prefill GDN: rows {rows} < {MIN_BATCH_ROWS}");
    let qkv = slice_f32(&ws.qkv, 0, rows * GDN_CONV_DIM)?;
    let z = slice_f32(&ws.z, 0, rows * GDN_VALUE_DIM)?;
    let a = slice_f32(&ws.a, 0, rows * GDN_VALUE_HEADS)?;
    let b = slice_f32(&ws.b, 0, rows * GDN_VALUE_HEADS)?;
    qmm_project(rec, &weights.in_proj_qkv, x, partials, &qkv, rows)?;
    qmm_project(rec, &weights.in_proj_z, x, partials, &z, rows)?;
    qmm_project(rec, &weights.in_proj_b, x, partials, &b, rows)?;
    qmm_project(rec, &weights.in_proj_a, x, partials, &a, rows)?;

    // Conv causal sobre T linhas.  Um thread mantém o estado do canal e
    // percorre as linhas em ordem; o estado final fica pronto para o chunk
    // seguinte.
    let conv = slice_f32(&ws.conv, 0, rows * GDN_CONV_DIM)?;
    rec.dispatch(
        &PipelineKey::new(k_gdn::KERNEL_CONV1D),
        &[
            (qkv.buffer(), qkv.offset()),
            (weights.conv_weight.buffer(), weights.conv_weight.offset),
            (state.conv.buffer(), state.conv.offset()),
            (conv.buffer(), conv.offset()),
        ],
        &[rows as u32],
        4,
        DispatchShape::linear(
            GDN_CONV_DIM.div_ceil(GDN_ELEM_THREADS),
            GDN_ELEM_THREADS,
        ),
    )?;
    let activated = slice_f32(&ws.activated, 0, rows * GDN_CONV_DIM)?;
    k_elem::silu(rec, &conv, &activated)?;

    let q_l2 = slice_f32(&ws.q_l2, 0, rows * GDN_KEY_DIM)?;
    let q = slice_f32(&ws.q, 0, rows * GDN_KEY_DIM)?;
    let k = slice_f32(&ws.k, 0, rows * GDN_KEY_DIM)?;
    let v = slice_f32(&ws.v, 0, rows * GDN_VALUE_DIM)?;
    rec.dispatch(
        &PipelineKey::new(KERNEL_L2NORM_PRECISE),
        &[
            (activated.buffer(), activated.offset()),
            (q_l2.buffer(), q_l2.offset()),
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
        ],
        &[k_gdn::q_scale().to_bits(), k_gdn::L2_EPS.to_bits()],
        5,
        DispatchShape::linear(rows * GDN_KEY_HEADS, 32),
    )?;

    let g = slice_f32(&ws.g, 0, rows * GDN_VALUE_HEADS)?;
    let beta = slice_f32(&ws.beta, 0, rows * GDN_VALUE_HEADS)?;
    let a_plus = slice_f32(&ws.a_plus, 0, rows * GDN_VALUE_HEADS)?;
    let softplus = slice_f32(&ws.softplus, 0, rows * GDN_VALUE_HEADS)?;
    rec.dispatch(
        &PipelineKey::new(k_gdn::KERNEL_GATES),
        &[
            (a.buffer(), a.offset()),
            (b.buffer(), b.offset()),
            (weights.a_log.buffer(), weights.a_log.offset),
            (weights.dt_bias.buffer(), weights.dt_bias.offset),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (a_plus.buffer(), a_plus.offset()),
            (softplus.buffer(), softplus.offset()),
        ],
        &[(rows * GDN_VALUE_HEADS) as u32],
        8,
        DispatchShape::linear(
            (rows * GDN_VALUE_HEADS).div_ceil(GDN_ELEM_THREADS),
            GDN_ELEM_THREADS,
        ),
    )?;
    rec.dispatch(
        &PipelineKey::new(KERNEL_COMPUTE_G_PRECISE),
        &[
            (softplus.buffer(), softplus.offset()),
            (weights.a_log.buffer(), weights.a_log.offset),
            (g.buffer(), g.offset()),
        ],
        &[(rows * GDN_VALUE_HEADS) as u32],
        3,
        DispatchShape::linear(
            (rows * GDN_VALUE_HEADS).div_ceil(GDN_ELEM_THREADS),
            GDN_ELEM_THREADS,
        ),
    )?;

    // Delta-rule scan: um dispatch, sem barreira global, sequencial em T.
    let y = slice_f32(&ws.y, 0, rows * GDN_VALUE_DIM)?;
    rec.dispatch(
        &PipelineKey::new(crate::blk_gdn::KERNEL_RECURRENCE),
        &[
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (state.rec.buffer(), state.rec.offset()),
            (y.buffer(), y.offset()),
            (state.rec.buffer(), state.rec.offset()),
        ],
        &[
            rows as u32,
            (GDN_CONV_STATE_LEN + GDN_REC_STATE_LEN) as u32,
            0,
        ],
        8,
        DispatchShape::linear(GDN_VALUE_HEADS * GDN_HEAD_DIM, GDN_REC_THREADS),
    )?;

    let normed = slice_f32(&ws.normed, 0, rows * GDN_VALUE_DIM)?;
    k_elem::rms_norm_row(
        rec,
        &y,
        Some(&weights.norm_weight),
        &normed,
        GDN_HEAD_DIM,
        crate::blk_gdn::GDN_RMS_EPS,
    )?;
    let gated = slice_f32(&ws.gated, 0, rows * GDN_VALUE_DIM)?;
    rec.dispatch(
        &PipelineKey::new(crate::blk_gdn::KERNEL_SIGMOID_GATE),
        &[
            (normed.buffer(), normed.offset()),
            (z.buffer(), z.offset()),
            (gated.buffer(), gated.offset()),
        ],
        &[gated.elements() as u32],
        3,
        DispatchShape::linear(gated.elements().div_ceil(GDN_ELEM_THREADS), GDN_ELEM_THREADS),
    )?;
    qmm_project(rec, &weights.out_proj, &gated, partials, out, rows)?;
    Ok(())
}

// ------------------------------------------------------------------ MoE

/// Ordena os pares do router por expert, sem readback.
fn sort_moe_pairs(rec: &mut Recorder<'_>, ws: &MoeWorkspace, rows: usize) -> Result<()> {
    rec.dispatch(
        &moe_sort_key(),
        &[
            (ws.idx_asc.buffer(), ws.idx_asc.offset()),
            (ws.token_indices.buffer(), ws.token_indices.offset()),
            (ws.expert_indices.buffer(), ws.expert_indices.offset()),
            (ws.sorted_pos.buffer(), ws.sorted_pos.offset()),
            (ws.offsets.buffer(), ws.offsets.offset()),
            (ws.counts.buffer(), ws.counts.offset()),
        ],
        &[rows as u32, TOP_K as u32],
        6,
        DispatchShape::linear(1, NUM_EXPERTS),
    )
}

/// `gather_qmm_rhs` em tiles de 16 linhas por expert.
///
/// Esta é a mesma aritmética da V8b (peso BF16, x BF16, soma f32 em K
/// crescente), mas o kernel V12 reutiliza o tile de peso para até 16 tokens do
/// mesmo expert.  A API V8b fica disponível como oráculo de referência.
fn gather_qmm_rhs_tiled(
    rec: &mut Recorder<'_>,
    mat: &GatherQmat,
    x: &BufView,
    row_indices: &BufView,
    offsets: &BufView,
    counts: &BufView,
    y: &BufView,
) -> Result<()> {
    ensure!(mat.bits == 4 || mat.bits == 8, "gather qmm: bits inválidos");
    let kernel = if mat.bits == 4 {
        KERNEL_GATHER_Q4
    } else {
        KERNEL_GATHER_Q8
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (row_indices.buffer(), row_indices.offset()),
            (offsets.buffer(), offsets.offset()),
            (counts.buffer(), counts.offset()),
            (y.buffer(), y.offset()),
        ],
        &[
            mat.input as u32,
            mat.out as u32,
            mat.group_size as u32,
        ],
        8,
        DispatchShape {
            threadgroups: MTLSize {
                width: mat.out.div_ceil(32),
                height: 1,
                depth: NUM_EXPERTS,
            },
            threads_per_threadgroup: MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Gate/up de um expert em um único dispatch, reutilizando o tile de x.
fn gather_qmm_rhs_dual_tiled(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherQmat,
    up_mat: &GatherQmat,
    x: &BufView,
    row_indices: &BufView,
    offsets: &BufView,
    counts: &BufView,
    gate: &BufView,
    up: &BufView,
) -> Result<()> {
    ensure!(
        gate_mat.bits == up_mat.bits
            && gate_mat.input == up_mat.input
            && gate_mat.out == up_mat.out
            && gate_mat.group_size == up_mat.group_size,
        "prefill: gate/up incompatíveis"
    );
    let kernel = if gate_mat.bits == 4 {
        KERNEL_GATHER_DUAL_Q4
    } else if gate_mat.bits == 8 {
        KERNEL_GATHER_DUAL_Q8
    } else {
        return Err(anyhow!("prefill: bits {} não suportado", gate_mat.bits));
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (gate_mat.weight.buffer(), gate_mat.weight.offset),
            (gate_mat.scales.buffer(), gate_mat.scales.offset),
            (gate_mat.biases.buffer(), gate_mat.biases.offset),
            (up_mat.weight.buffer(), up_mat.weight.offset),
            (up_mat.scales.buffer(), up_mat.scales.offset),
            (up_mat.biases.buffer(), up_mat.biases.offset),
            (row_indices.buffer(), row_indices.offset()),
            (offsets.buffer(), offsets.offset()),
            (counts.buffer(), counts.offset()),
            (gate.buffer(), gate.offset()),
            (up.buffer(), up.offset()),
        ],
        &[
            gate_mat.input as u32,
            gate_mat.out as u32,
            gate_mat.group_size as u32,
        ],
        12,
        DispatchShape {
            threadgroups: MTLSize {
                width: gate_mat.out.div_ceil(128),
                height: 1,
                depth: NUM_EXPERTS,
            },
            threads_per_threadgroup: MTLSize {
                width: 512,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Uma camada MoE em largura `rows`.
///
/// O router e o shared expert usam `qmm`; os experts usam a mesma aritmética
/// de `gather_qmm_rhs` da V8b depois da ordenação GPU por expert.
pub fn moe_layer(
    rec: &mut Recorder<'_>,
    weights: &MoeWeights,
    x: &BufView,
    out: &BufView,
    ws: &MoeWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows >= MIN_BATCH_ROWS, "prefill MoE: rows {rows} < {MIN_BATCH_ROWS}");
    let pairs = rows * TOP_K;
    let logits = slice_f32(&ws.router_logits, 0, rows * NUM_EXPERTS)?;
    qmm_project(rec, &weights.router, x, partials, &logits, rows)?;
    let probs = slice_f32(&ws.router_probs, 0, rows * NUM_EXPERTS)?;
    router_softmax(rec, &logits, &probs, NUM_EXPERTS)?;
    let idx_desc = slice_f32(&ws.idx_desc, 0, rows * TOP_K)?;
    let idx_asc = slice_f32(&ws.idx_asc, 0, rows * TOP_K)?;
    let w_desc = slice_f32(&ws.w_desc, 0, rows * TOP_K)?;
    let w_asc = slice_f32(&ws.w_asc, 0, rows * TOP_K)?;
    router_topk(rec, &probs, &idx_desc, &idx_asc, NUM_EXPERTS, TOP_K)?;
    router_normalize(
        rec,
        &probs,
        &idx_asc,
        &idx_desc,
        &w_asc,
        &w_desc,
        NUM_EXPERTS,
        TOP_K,
    )?;
    // Mantemos os pares na ordem pública de cada token (slot do router).
    // `gather_qmv` calcula cada par independentemente e, assim, preserva
    // exatamente a ordem e a aritmética do decode sem readback.  A ordenação
    // por expert continua disponível para o caminho `gather_qmm_rhs`.
    let token_indices = slice_f32(&ws.token_indices, 0, pairs)?;
    let expert_indices = slice_f32(&ws.idx_asc, 0, pairs)?;
    {
        let mut token_indices = token_indices.clone();
        let mut sorted_pos = ws.sorted_pos.clone();
        let token_values: Vec<u32> = (0..pairs as u32).map(|pair| pair / TOP_K as u32).collect();
        let pair_values: Vec<u32> = (0..pairs as u32).collect();
        fill_u32(&mut token_indices, &token_values)?;
        fill_u32(&mut sorted_pos, &pair_values)?;
    }
    let gate = slice_f32(&ws.gate, 0, pairs * MOE_INTERMEDIATE)?;
    let up = slice_f32(&ws.up, 0, pairs * MOE_INTERMEDIATE)?;
    let x_pairs = slice_f32(&ws.x_pairs, 0, pairs * MOE_HIDDEN)?;
    rec.dispatch(
        &gather_rows_key(),
        &[
            (x.buffer(), x.offset()),
            (token_indices.buffer(), token_indices.offset()),
            (x_pairs.buffer(), x_pairs.offset()),
        ],
        &[pairs as u32, MOE_HIDDEN as u32],
        3,
        DispatchShape::linear((pairs * MOE_HIDDEN).div_ceil(256), 256),
    )?;
    crate::k_gather::gather_qmv(
        rec,
        &weights.expert_gate,
        &x_pairs,
        &expert_indices,
        &gate,
        pairs,
    )?;
    crate::k_gather::gather_qmv(
        rec,
        &weights.expert_up,
        &x_pairs,
        &expert_indices,
        &up,
        pairs,
    )?;
    k_elem::silu(rec, &gate, &gate)?;
    let hidden = slice_f32(&ws.hidden, 0, pairs * MOE_INTERMEDIATE)?;
    k_elem::mul_rp(rec, &gate, &up, &hidden)?;
    let expert_out = slice_f32(&ws.expert_out, 0, pairs * MOE_HIDDEN)?;
    crate::k_gather::gather_qmv(
        rec,
        &weights.expert_down,
        &hidden,
        &expert_indices,
        &expert_out,
        pairs,
    )?;

    // Shared expert: q8, largura T.
    let shared_gate = slice_f32(&ws.shared_gate, 0, rows * MOE_INTERMEDIATE)?;
    let shared_up = slice_f32(&ws.shared_up, 0, rows * MOE_INTERMEDIATE)?;
    qmm_project(rec, &weights.shared_gate, x, partials, &shared_gate, rows)?;
    qmm_project(rec, &weights.shared_up, x, partials, &shared_up, rows)?;
    k_elem::silu(rec, &shared_gate, &shared_gate)?;
    let shared_hidden = slice_f32(&ws.shared_hidden, 0, rows * MOE_INTERMEDIATE)?;
    k_elem::mul_rp(rec, &shared_gate, &shared_up, &shared_hidden)?;
    let shared_out = slice_f32(&ws.shared_out, 0, rows * MOE_HIDDEN)?;
    qmm_project(rec, &weights.shared_down, &shared_hidden, partials, &shared_out, rows)?;
    let switch = slice_f32(&ws.switch, 0, rows)?;
    qmm_project(rec, &weights.shared_switch, x, partials, &switch, rows)?;
    let gain = slice_f32(&ws.gain, 0, rows)?;
    k_elem::sigmoid(rec, &switch, &gain)?;

    rec.dispatch(
        &moe_combine_key(),
        &[
            (expert_out.buffer(), expert_out.offset()),
            (w_asc.buffer(), w_asc.offset()),
            (ws.sorted_pos.buffer(), ws.sorted_pos.offset()),
            (shared_out.buffer(), shared_out.offset()),
            (gain.buffer(), gain.offset()),
            (out.buffer(), out.offset()),
        ],
        &[TOP_K as u32, MOE_HIDDEN as u32, rows as u32],
        6,
        DispatchShape::linear(
            (rows * MOE_HIDDEN).div_ceil(PREFILL_COMBINE_THREADS),
            PREFILL_COMBINE_THREADS,
        ),
    )?;
    Ok(())
}

// ------------------------------------------------------------------ QSA

/// Atenção não fundida da V12 (`q_len > 8`).
fn prefill_attention(
    rec: &mut Recorder<'_>,
    q: &BufView,
    keys: &GpuTensor,
    values: &GpuTensor,
    out: &BufView,
    pos0: usize,
    kv_len: usize,
    rows: usize,
    scratch: &k_attn::TwoPassScratch,
) -> Result<()> {
    ensure!(rows > 8, "prefill attention: rows {rows} <= 8");
    ensure!(
        kv_len >= pos0 + rows,
        "prefill attention: kv_len {kv_len} < pos0+rows"
    );
    // A V7 já valida a composição não fundida (`attn::unfused_row`) com a
    // mesma máscara/softmax/P·V.  Reutilizá-la evita manter duas ordens de
    // soma quase idênticas; o kernel V12 abaixo fica reservado para a
    // versão GEMM do próximo marco.
    let args = k_attn::SdpaArgs {
        q,
        keys,
        values,
        out,
        heads: NUM_HEADS,
        kv_heads: NUM_KV_HEADS,
        kv_len,
        pos0,
        rows,
        scratch,
    };
    k_attn::sdpa_vector(rec, &args)
}

/// Uma camada QSA em largura `rows`.
///
/// As quatro projeções usam o `qmm` da V8b; o cache KV recebe o chunk
/// contíguo; a atenção é a composição não fundida da V12.
pub fn qsa_layer(
    rec: &mut Recorder<'_>,
    weights: &QsaWeights,
    cache: &mut k_attn::KvCacheGpu,
    x: &BufView,
    out: &BufView,
    ws: &QsaWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows >= MIN_BATCH_ROWS, "prefill QSA: rows {rows} < {MIN_BATCH_ROWS}");
    let q_projected = slice_f32(&ws.q_projected, 0, rows * NUM_HEADS * 2 * HEAD_DIM)?;
    let q_raw = slice_f32(&ws.q_raw, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let gate = slice_f32(&ws.gate, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let q_normed = slice_f32(&ws.q_normed, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let q_post = slice_f32(&ws.q_post, 0, rows * NUM_HEADS * HEAD_DIM)?;
    let k_raw = slice_f32(&ws.k_raw, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let k_normed = slice_f32(&ws.k_normed, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let k_post = slice_f32(&ws.k_post, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let v = slice_f32(&ws.v, 0, rows * NUM_KV_HEADS * HEAD_DIM)?;
    let attended = slice_f32(&ws.attended, 0, rows * NUM_HEADS * HEAD_DIM)?;

    qmm_project(rec, &weights.q_proj, x, partials, &q_projected, rows)?;
    qmm_project(rec, &weights.k_proj, x, partials, &k_raw, rows)?;
    qmm_project(rec, &weights.v_proj, x, partials, &v, rows)?;
    k_attn::split_q_gate(rec, &q_projected, &q_raw, &gate, NUM_HEADS)?;
    k_elem::rms_norm_row(
        rec,
        &q_raw,
        Some(&weights.q_norm),
        &q_normed,
        HEAD_DIM,
        k_elem::RMS_NORM_EPS,
    )?;
    k_elem::rms_norm_row(
        rec,
        &k_raw,
        Some(&weights.k_norm),
        &k_normed,
        HEAD_DIM,
        k_elem::RMS_NORM_EPS,
    )?;

    let pos0 = cache.len();
    let tables = k_attn::rope_tables_rows(&(pos0..pos0 + rows).collect::<Vec<_>>());
    let rope = slice_f32(&ws.rope_tables, 0, rows * k_attn::QSA_ROTARY_DIM)?;
    let mut rope = rope;
    rope.fill_f32(&tables);
    k_attn::rope_partial(rec, &q_normed, &q_post, &rope, NUM_HEADS)?;
    k_attn::rope_partial(rec, &k_normed, &k_post, &rope, NUM_KV_HEADS)?;
    cache.append(rec, &k_post, &v, rows)?;

    let keys = cache.keys().clone();
    let values = cache.values().clone();
    prefill_attention(
        rec,
        &q_post,
        &keys,
        &values,
        &attended,
        pos0,
        cache.len(),
        rows,
        &ws.two_pass,
    )?;
    k_attn::qsa_output_gate(rec, &attended, &gate, &attended)?;
    qmm_project(rec, &weights.o_proj, &attended, partials, out, rows)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_the_mlx_dispatch_contract() {
        assert_eq!(PREFILL_CHUNK, 512);
        assert_eq!(NUM_EXPERTS, 256);
        assert_eq!(TOP_K, 8);
        assert_eq!(MIN_BATCH_ROWS, 128);
        assert_eq!(MIN_BATCH_ROWS * TOP_K / NUM_EXPERTS, 4);
    }

    #[test]
    fn source_contains_all_prefill_kernels() {
        for name in [KERNEL_MOE_SORT, KERNEL_MOE_COMBINE, KERNEL_ATTENTION] {
            assert!(KERNEL_SOURCE.contains(name), "kernel {name} ausente");
        }
        assert!(KERNEL_SOURCE.contains("PREFILL_BF16_MIN"));
        assert!(!KERNEL_SOURCE.contains("atomic_"));
    }
}
