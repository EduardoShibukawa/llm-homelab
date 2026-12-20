//! V12 — prefill do tronco em lote na GPU.
//!
//! O caminho batched mantém `M = T` nas projeções quantizadas, no roteador,
//! no MoE, no GDN e na atenção.  Ele reutiliza as APIs já aprovadas das
//! fatias irmãs (`qmm`/V8b, `qkv`/V2a, HC/V4b, PLE/V6 e QSA/V7) e acrescenta
//! apenas a composição de largura T e a ordenação GPU dos pares do MoE.
//!
//! O chunk padrão tem 1024 tokens (V17; era 512).  Um chunk precisa de pelo menos 128 linhas:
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
use crate::blk_hc::{HcOutputs, HcWorkspace, down_silu, hc_write, inject_gate};
use crate::blk_ple;
use crate::blk_qsa::QsaWorkspace;
use crate::blk_top::TopHead;
use crate::k_attn;
use crate::k_dense;
use crate::k_elem;
use crate::k_gather::{GatherMat, router_normalize, router_softmax, router_topk};
use crate::k_gdn;
use crate::k_qmm;
use crate::k_qmv::Qmat;
use crate::pack::{GpuPack, GpuTensor};

/// MSL próprio da fatia (ordenação/combine do MoE e atenção do prefill).
pub const KERNEL_SOURCE: &str = concat!(
    include_str!("../kernels/k_prefill_attn.metal"),
    "\n",
    include_str!("../kernels/k_prefill_idxn.metal"),
);

pub const KERNEL_MOE_SORT: &str = "k_prefill_moe_sort";
/// IDXm: ordenação paralela dos pares MoE (contagem, offsets, espalhamento).
pub const KERNEL_MOE_COUNT: &str = "k_prefill_moe_count";
pub const KERNEL_MOE_OFFSETS: &str = "k_prefill_moe_offsets";
pub const KERNEL_MOE_SCATTER: &str = "k_prefill_moe_scatter";
pub const KERNEL_MOE_COMBINE: &str = "k_prefill_moe_combine";
pub const KERNEL_GATHER_ROWS: &str = "k_prefill_gather_rows";
pub const KERNEL_QMV_BATCH_Q4: &str = "k_prefill_qmv_batch_q4";
pub const KERNEL_QMV_BATCH_Q8: &str = "k_prefill_qmv_batch_q8";
pub const KERNEL_QMM_Q4: &str = "k_prefill_qmm_q4";
pub const KERNEL_QMM_Q8: &str = "k_prefill_qmm_q8";
pub const KERNEL_QMM_SPLITK_Q4: &str = "k_prefill_qmm_splitk_q4";
pub const KERNEL_QMM_SPLITK_Q8: &str = "k_prefill_qmm_splitk_q8";
pub const KERNEL_DENSE_STEEL: &str = "k_prefill_dense_steel";
pub const KERNEL_DENSE_NARROW_SPLITK: &str = "k_prefill_dense_narrow_splitk";
pub const KERNEL_HC_GATE_MEAN: &str = "k_prefill_hc_gate_mean";
pub const KERNEL_GATHER_Q4: &str = "k_prefill_gather_qmm_rhs_q4";
pub const KERNEL_GATHER_Q8: &str = "k_prefill_gather_qmm_rhs_q8";
pub const KERNEL_GATHER_DUAL_Q4: &str = "k_prefill_gather_qmm_rhs_dual_q4";
pub const KERNEL_GATHER_DUAL_Q8: &str = "k_prefill_gather_qmm_rhs_dual_q8";
pub const KERNEL_ATTENTION: &str = "k_prefill_attention";
/// IDXn: lista de tiles `(expert, m0)` e `gather_qmm_rhs` por tile de até 64 linhas.
pub const KERNEL_IDXN_MOE_TILES: &str = "k_prefill_idxn_moe_tiles";
pub const KERNEL_IDXN_GATHER_DUAL_V1_Q4: &str = "k_prefill_idxn_gather_dual_v1_q4";
pub const KERNEL_IDXN_GATHER_DUAL_V1_Q8: &str = "k_prefill_idxn_gather_dual_v1_q8";
pub const KERNEL_IDXN_GATHER_V1_Q4: &str = "k_prefill_idxn_gather_v1_q4";
pub const KERNEL_IDXN_GATHER_V1_Q8: &str = "k_prefill_idxn_gather_v1_q8";
pub const KERNEL_IDXR_GATHER_DUAL_BF16_Q4: &str = "k_prefill_idxr_gather_dual_bf16_q4";
pub const KERNEL_IDXR_GATHER_DUAL_BF16_Q8: &str = "k_prefill_idxr_gather_dual_bf16_q8";
pub const KERNEL_IDXR_GATHER_BF16_Q4: &str = "k_prefill_idxr_gather_bf16_q4";
pub const KERNEL_IDXR_GATHER_BF16_Q8: &str = "k_prefill_idxr_gather_bf16_q8";
pub const KERNEL_IDXR_F32_TO_BF16: &str = "k_prefill_idxr_f32_to_bf16";
pub const KERNEL_IDXR_MOE_COMBINE_BF16: &str = "k_prefill_idxr_moe_combine_bf16";
pub const KERNEL_IDXR_GDN_SCAN_L8: &str = "k_prefill_idxr_gdn_scan_l8";
pub const KERNEL_IDXR_GDN_SCAN_L16: &str = "k_prefill_idxr_gdn_scan_l16";
pub const KERNEL_IDXR_GDN_SCAN_L4: &str = "k_prefill_idxr_gdn_scan_l4";
/// Linhas por tile dos kernels MoE v1 (simdgroups sem linhas válidas pulam o MMA).
pub const IDXN_V1_BM: usize = 64;
pub const KERNEL_IDXN_QMM_V1_Q4: &str = "k_prefill_idxn_qmm_v1_q4";
pub const KERNEL_IDXN_QMM_V1_Q8: &str = "k_prefill_idxn_qmm_v1_q8";
pub const KERNEL_IDXN_DENSE_PART: &str = "k_prefill_idxn_dense_part";
pub const KERNEL_IDXN_DENSE_SUM: &str = "k_prefill_idxn_dense_sum";
pub const KERNEL_IDXN_HC_UP_MEAN: &str = "k_prefill_idxn_hc_up_mean";
pub const KERNEL_IDXN_ATTENTION_GQA8X: &str = "k_prefill_idxn_attention_gqa8x";
pub const KERNEL_IDXN_ATTENTION_GQA8D: &str = "k_prefill_idxn_attention_gqa8d";
pub const KERNEL_IDXN_GDN_SCAN: &str = "k_prefill_idxn_gdn_scan";
pub const KERNEL_IDXN_GDN_CONV_ROWS: &str = "k_prefill_idxn_gdn_conv_rows";
pub const KERNEL_IDXN_GDN_CONV_STATE: &str = "k_prefill_idxn_gdn_conv_state";
/// Colunas `(head, dv)` (um simdgroup cada) por threadgroup do scan GDN.
/// (Medido: 4 ou 8 colunas por threadgroup não mudam o tempo.)
const IDXN_SCAN_COLUMNS_PER_TG: usize = 1;
/// Maior `kv_len` do `k_prefill_idxn_attention_gqa8x` (`IDXN_ATTN8_MAX_KV`).
pub const IDXN_ATTN8_MAX_KV: usize = 1264;
pub const KERNEL_ATTENTION_GQA8: &str = "k_prefill_attention_gqa8";

/// Chunk do prefill batched com `LLMH_IDXR_CHUNK=0` (o padrão é
/// [`IDXR_PREFILL_CHUNK`] = 2048 desde a IDXr2; ver [`prefill_chunk`]).
///
/// V17: era 512. Em 1K tokens, o chunk de 1024 mede 1,1880 s de TTFT contra
/// 1,3049 s do 512 (9,0% melhor, mediana de N=3, AC, sob lockf); o de 2048 fica
/// em 1,2188 s, então 1024 é o melhor ponto. A paridade (v12_prefill: 40/40
/// camadas teacher-forced, P3 E1 e determinismo) foi remedida e passa com 1024.
pub const PREFILL_CHUNK: usize = 1024;

/// IDXr2: chunk padrão do prefill batched (decisão do owner 2026-12-18).
/// Servidor, mesma janela: TTFT 8K 0,973 e 32K 0,978 do chunk 1024, pico de
/// memória em 32K 16,0 -> 7,1 GB. Não é bit a bit com o 1024 em prompts
/// > 1024 + 127 tokens; E1(b) e teacher-forced por camada passam (IDXr).
pub const IDXR_PREFILL_CHUNK: usize = 2048;

/// IDXm: maior `kv_len` em que o prefill com indexer usa a atenção densa da
/// V12 (`k_prefill_attention` guarda os scores em `PREFILL_MAX_KEYS = 2048`
/// floats de threadgroup). Com até 2.048 tokens visíveis a seleção de 512
/// blocos de 4 cobre todos os blocos completos: esparso == denso.
pub const PREFILL_DENSE_MAX_KEYS: usize = 2048;

/// IDXm: chunk efetivo do prefill. Ordem: `LLMH_PREFILL_CHUNK` (aceito em
/// `MIN_BATCH_ROWS..=4096`), depois [`IDXR_PREFILL_CHUNK`] (padrão desde a
/// IDXr2) e, com `LLMH_IDXR_CHUNK=0`, [`PREFILL_CHUNK`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPipeStrategy { On, Off }

impl PrefillPipeStrategy {
    pub fn from_env() -> Self { if crate::config::idxp_prefill_pipe_default() { Self::On } else { Self::Off } }
    pub fn enabled(self) -> bool { matches!(self, Self::On) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillChunkStrategy {
    Fixed(usize),
    /// Escolhe entre rungs (`max`, `max / 2`, …, `>= ADAPTIVE_CHUNK_FLOOR`) por
    /// pressão de memória. `max` é o teto e também é o valor usado no sizing de
    /// workspace (ver [`PrefillChunkStrategy::max_rows`]).
    MemoryAdaptive { max: usize },
}

/// Piso dos rungs do chunk adaptativo: abaixo disso o custo fixo por chunk
/// (lançamento de command buffer, pesos, scratch) domina o tempo.
pub const ADAPTIVE_CHUNK_FLOOR: usize = 1024;

impl PrefillChunkStrategy {
    /// Ordem: `LLMH_PREFILL_CHUNK` explícito (chunk fixo, compat exata), depois
    /// `LLMH_PREFILL_CHUNK_ADAPTIVE=1` (chunk adaptativo por pressão de
    /// memória, teto em [`prefill_chunk`]) e, por último, o chunk fixo atual.
    pub fn from_env() -> Self {
        if crate::config::prefill_chunk_env().is_some() {
            Self::Fixed(prefill_chunk())
        } else if std::env::var("LLMH_PREFILL_CHUNK_ADAPTIVE")
            .ok()
            .as_deref()
            .map(str::trim)
            == Some("1")
        {
            Self::MemoryAdaptive { max: prefill_chunk() }
        } else {
            Self::Fixed(prefill_chunk())
        }
    }

    /// Maior chunk permitido por esta estratégia: o valor do [`Self::Fixed`],
    /// ou o teto do adaptativo. É o número que dimensiona workspace, scratch do
    /// indexer e a janela de cauda — nunca o pick do momento.
    pub fn max_rows(&self) -> usize {
        match *self {
            Self::Fixed(n) => n,
            Self::MemoryAdaptive { max } => max,
        }
    }

    /// Chunk do próximo passo ignorando memória: só `remaining`/`capacity`.
    pub fn pick(&self, remaining: usize, capacity: usize) -> usize {
        let cap = remaining.min(capacity);
        let mut rows = self.max_rows().min(remaining).min(capacity);
        if remaining > capacity && remaining - rows < MIN_BATCH_ROWS {
            rows = remaining - MIN_BATCH_ROWS;
        }
        rows.min(cap)
    }

    /// Chunk do próximo passo com o dispositivo no laço.
    ///
    /// Em [`Self::Fixed`] é idêntico a [`Self::pick`] (o comportamento atual);
    /// em [`Self::MemoryAdaptive`] reduz o rung quando `allocated` se aproxima
    /// de `recommended`.
    pub fn pick_with_headroom(
        &self,
        remaining: usize,
        capacity: usize,
        allocated: u64,
        recommended: u64,
    ) -> usize {
        match *self {
            Self::Fixed(_) => self.pick(remaining, capacity),
            Self::MemoryAdaptive { max } => {
                adaptive_chunk_for_pressure(max, remaining, capacity, allocated, recommended)
            }
        }
    }
}

/// Chunk do prefill sob pressão de memória (puro, testável sem GPU).
///
/// Bands de pressão sobre `recommended` (o orçamento que o OS sugere para o
/// working set): `pressure < 0.80` mantém o `max`; `0.80 <= pressure < 0.90`
/// cai para `max / 2` (só se ainda houver `>= ADAPTIVE_CHUNK_FLOOR`); a partir
/// de `0.90` — que também cobre a linha de admissão a 0.97 de `recommended` —
/// vai ao piso de [`ADAPTIVE_CHUNK_FLOOR`]. `recommended == 0` significa "sem
/// limite declarado" e mantém o `max`. Depois aplica o mesmo ajuste de cauda de
/// [`PrefillChunkStrategy::pick`] (nunca deixar 1..`MIN_BATCH_ROWS` linhas
/// sobrando) e o clamp por `min(remaining, capacity)`.
pub fn adaptive_chunk_for_pressure(
    max: usize,
    remaining: usize,
    capacity: usize,
    allocated: u64,
    recommended: u64,
) -> usize {
    let pressure = if recommended == 0 { 0.0 } else { allocated as f64 / recommended as f64 };
    let rung = if pressure < 0.80 {
        max
    } else if pressure < 0.90 && max / 2 >= ADAPTIVE_CHUNK_FLOOR {
        max / 2
    } else {
        ADAPTIVE_CHUNK_FLOOR.min(max)
    };
    let cap = remaining.min(capacity);
    let mut rows = rung.min(remaining).min(capacity);
    if remaining > capacity && remaining - rows < MIN_BATCH_ROWS {
        rows = remaining - MIN_BATCH_ROWS;
    }
    rows.min(cap)
}

/// Lane de ativações do MoE no prefill batched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeLaneStrategy { Bf16, F32 }

impl MoeLaneStrategy {
    pub fn from_env() -> Self {
        // Toggle A/B explícito: LLMH_PREFILL_MOE_LANE=bf16|f32 (vence o legado).
        if let Ok(v) = std::env::var("LLMH_PREFILL_MOE_LANE") {
            return match v.trim().to_ascii_lowercase().as_str() {
                "f32" | "0" | "off" => Self::F32,
                _ => Self::Bf16,
            };
        }
        if crate::config::env_bool_default_on("LLMH_IDXR_MOE_BF16") { Self::Bf16 } else { Self::F32 }
    }
    pub fn uses_bf16(self) -> bool { matches!(self, Self::Bf16) }
    pub fn as_str(self) -> &'static str { match self { Self::Bf16 => "bf16", Self::F32 => "f32" } }
}

/// Caminho de prefill (A/B): token-a-token (legado) vs batched (V12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPathStrategy { TokenByToken, Batched }

impl PrefillPathStrategy {
    pub fn from_env() -> Self {
        match std::env::var("LLMH_PREFILL_PATH").as_deref().map(str::trim) {
            Ok("token") | Ok("token_by_token") | Ok("0") => Self::TokenByToken,
            Ok("batched") | Ok("batch") | Ok("1") => Self::Batched,
            _ => Self::Batched, // default: batched (menor TTFT); 0/token força legado
        }
    }
    pub fn as_str(self) -> &'static str { match self { Self::TokenByToken => "token", Self::Batched => "batched" } }
}

/// Config injetável da slice de prefill (sem env no hot path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillConfig {
    pub chunk: PrefillChunkStrategy,
    pub pipe: PrefillPipeStrategy,
    pub gdn_scan: idxr::GdnScanStrategy,
    pub moe: MoeLaneStrategy,
    pub path: PrefillPathStrategy,
}

impl PrefillConfig {
    pub fn from_env() -> Self {
        Self {
            chunk: PrefillChunkStrategy::from_env(),
            pipe: PrefillPipeStrategy::from_env(),
            gdn_scan: idxr::GdnScanStrategy::from_env(),
            moe: MoeLaneStrategy::from_env(),
            path: PrefillPathStrategy::from_env(),
        }
    }
}

#[cfg(test)]
mod strategy_tests {
    use super::*;
    #[test]
    fn chunk_strategy_fixed_respects_capacity_and_tail() {
        let s = PrefillChunkStrategy::Fixed(1024);
        assert_eq!(s.pick(500, 2048), 500);
        assert_eq!(s.pick(1200, 2048), 1024);
        // when remaining exceeds capacity, avoid tiny tail
        assert_eq!(s.pick(1152, 1024), 1024); // fits in cap
        assert_eq!(s.pick(1152, 900), 900);   // capped
    }

    // ---- chunk adaptativo por pressão de memória (Slice 1 / item 1.1) ----

    const REC: u64 = 24 * 1024 * 1024 * 1024; // 24 GiB de "recommended"
    /// `allocated` que dá ~`pct`% de pressão sobre [`REC`]. Arredonda para o
    /// inteiro mais próximo para não depender de truncamento de divisão.
    fn at(pct: u64) -> u64 { (REC * pct + 50) / 100 }

    #[test]
    fn adaptive_chunk_uses_max_under_low_pressure() {
        // pressure < 0.80 => max, respeitando remaining/capacity.
        assert_eq!(adaptive_chunk_for_pressure(2048, 8000, 2048, at(50), REC), 2048);
        // prompt que cabe inteiro: devolve o restante.
        assert_eq!(adaptive_chunk_for_pressure(2048, 500, 2048, at(50), REC), 500);
        // capacity menor que o rung: clamp por capacity.
        assert_eq!(adaptive_chunk_for_pressure(2048, 8000, 1024, at(79), REC), 1024);
    }

    #[test]
    fn adaptive_chunk_steps_down_under_pressure() {
        // 0.85 => max / 2; 0.95 => piso.
        assert_eq!(adaptive_chunk_for_pressure(4096, 8000, 4096, at(85), REC), 2048);
        assert_eq!(adaptive_chunk_for_pressure(4096, 8000, 4096, at(95), REC), 1024);
        // Cada banda, com margem (0.79 mantém o max; 0.81..0.89 cai um rung).
        assert_eq!(adaptive_chunk_for_pressure(4096, 8000, 4096, at(79), REC), 4096);
        assert_eq!(adaptive_chunk_for_pressure(4096, 8000, 4096, at(81), REC), 2048);
        assert_eq!(adaptive_chunk_for_pressure(4096, 8000, 4096, at(89), REC), 2048);
        assert_eq!(adaptive_chunk_for_pressure(4096, 8000, 4096, at(91), REC), 1024);
        // max/2 abaixo do piso não abre rung intermediário: fica no max.
        assert_eq!(adaptive_chunk_for_pressure(1024, 8000, 1024, at(85), REC), 1024);
    }

    #[test]
    fn adaptive_chunk_respects_capacity_and_tail() {
        // remaining > capacity: nunca deixa cauda de 1..MIN_BATCH_ROWS-1.
        for (remaining, capacity) in [(1100usize, 1024usize), (2100, 2048), (1130, 1024)] {
            let rows = adaptive_chunk_for_pressure(2048, remaining, capacity, at(50), REC);
            assert!(rows <= capacity, "rows {rows} > capacity {capacity}");
            let tail = remaining - rows;
            assert!(
                tail == 0 || tail >= MIN_BATCH_ROWS,
                "cauda inválida: remaining={remaining} rows={rows} tail={tail}"
            );
        }
    }

    #[test]
    fn adaptive_chunk_no_limit_when_recommended_zero() {
        assert_eq!(adaptive_chunk_for_pressure(2048, 8000, 2048, 0, 0), 2048);
        assert_eq!(adaptive_chunk_for_pressure(2048, 8000, 2048, 1u64 << 40, 0), 2048);
    }

    #[test]
    fn max_rows_and_pick_agree_for_fixed() {
        let fixed = PrefillChunkStrategy::Fixed(2048);
        assert_eq!(fixed.max_rows(), 2048);
        for (remaining, capacity) in
            [(8000usize, 2048usize), (1100, 1024), (500, 2048), (8000, 900)]
        {
            // Fixed ignora memória: idêntico ao pick de hoje.
            assert_eq!(fixed.pick_with_headroom(remaining, capacity, 0, REC), fixed.pick(remaining, capacity));
        }
        // MemoryAdaptive cai para o teto no pick sem memória.
        let adaptive = PrefillChunkStrategy::MemoryAdaptive { max: 2048 };
        assert_eq!(adaptive.max_rows(), 2048);
        assert_eq!(adaptive.pick(1200, 2048), 1200);
        assert_eq!(adaptive.pick(500, 2048), 500);
        assert_eq!(adaptive.pick(1152, 1024), 1024);
        assert_eq!(adaptive.pick(1152, 900), 900);
    }
    #[test]
    fn pipe_strategy_toggle() {
        assert!(PrefillPipeStrategy::On.enabled());
        assert!(!PrefillPipeStrategy::Off.enabled());
    }
}

pub fn prefill_chunk() -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        crate::config::prefill_chunk_env()
            .filter(|&rows| (MIN_BATCH_ROWS..=4096).contains(&rows))
            .or_else(idxr::chunk_override)
            .unwrap_or(PREFILL_CHUNK)
    })
}

// ------------------------------------------------------------------ IDXr

/// IDXr: alavancas do prefill em lote, cada uma atrás da sua flag. IDXr2
/// (decisão do owner 2026-12-18): as três ligadas por padrão; cada uma
/// desliga só com `=0` (mesmo padrão do `LLMH_IDXP_PREFILL_PIPE`). Relidas a
/// cada chunk junto com as flags IDXn (A/B no mesmo processo).
/// - `LLMH_IDXR_MOE_BF16` (padrão ligado): ativações dos experts em bf16 na
///   memória (`x` convertido uma vez por camada, `hidden` e saída dos
///   experts em bf16).
///   Os valores são os mesmos do caminho f32 (o kernel já arredondava `x`
///   para bf16 na carga, e `hidden`/saída já eram bf16 guardados em f32):
///   bit a bit igual, só muda o tráfego de memória. Exige os kernels IDXn
///   `moe_gate_up` e `moe_down`.
/// - `LLMH_IDXR_GDN_SCAN` (padrão ligado = `l16`): scan GDN do prefill com
///   várias colunas por simdgroup (16 lanes por coluna; `l8`/`l4` para
///   comparação; `0` volta ao scan IDXn): árvore de somas local + 4
///   shuffles em vez de 2 `simd_sum` de 32 lanes. Reproduz a
///   árvore xor do `simd_sum`: bit a bit igual (conferido no motor inteiro).
/// - `LLMH_IDXR_CHUNK` (padrão ligado): chunk do prefill de 2048 linhas (lido
///   uma vez por processo em [`prefill_chunk`]; `LLMH_PREFILL_CHUNK` tem
///   precedência; `0` volta a [`PREFILL_CHUNK`] = 1024).
///   Não é bit a bit em prompts > 1024 + 127 tokens.
pub mod idxr {
    use std::sync::atomic::{AtomicU32, Ordering};

    pub const MOE_BF16: u32 = 1 << 0;
    pub const GDN_SCAN: u32 = 1 << 1;
    const UNSET: u32 = u32::MAX;
    static FLAGS: AtomicU32 = AtomicU32::new(UNSET);
    static CONFIGURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Lanes por coluna do scan (`LLMH_IDXR_GDN_SCAN` = padrão/`l16`, `l8`, `l4`).
    /// Perfil 8K (GPU, soma das 30 camadas × 8 chunks): base 451–460 ms,
    /// l16 336–349 ms, l4 442 ms, l8 659–740 ms.
    static SCAN_LPC: AtomicU32 = AtomicU32::new(16);
    /// Simdgroups por threadgroup do scan (`LLMH_IDXR_GDN_TG`, padrão 4).
    static SCAN_TG: AtomicU32 = AtomicU32::new(4);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum GdnScanStrategy { Off, L4, L8, L16 }
    impl GdnScanStrategy {
        pub fn lpc(self) -> Option<u32> { match self { Self::Off=>None, Self::L4=>Some(4), Self::L8=>Some(8), Self::L16=>Some(16) } }
        pub fn from_env() -> Self {
            match crate::config::idxr_gdn_scan().as_deref().map(str::trim) {
                Some("0") => Self::Off, Some("l8") => Self::L8, Some("l4") => Self::L4, _ => Self::L16,
            }
        }
        pub fn as_str(self) -> &'static str { match self { Self::Off=>"off", Self::L4=>"l4", Self::L8=>"l8", Self::L16=>"l16" } }
    }

    /// Padrão ligado; só `0` desliga (IDXr2).
    fn on_env(name: &str) -> bool {
        crate::config::env_bool_default_on(name)
    }

    /// Aplica config injetada (sem ler env). Chamado na abertura do engine.
    pub fn apply_config(cfg: &super::PrefillConfig) {
        let mut flags = 0;
        if cfg.moe.uses_bf16() {
            flags |= MOE_BF16;
        }
        if let Some(lpc) = cfg.gdn_scan.lpc() {
            flags |= GDN_SCAN;
            SCAN_LPC.store(lpc, Ordering::Relaxed);
        }
        let tg = crate::config::idxr_gdn_tg()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|v| [1, 2, 4, 8].contains(v))
            .unwrap_or(4);
        SCAN_TG.store(tg, Ordering::Relaxed);
        FLAGS.store(flags, Ordering::Relaxed);
        CONFIGURED.store(true, Ordering::Relaxed);
    }

    /// Relê `LLMH_IDXR_MOE_BF16` e `LLMH_IDXR_GDN_SCAN`.
    pub fn refresh_flags() -> u32 {
        if CONFIGURED.load(Ordering::Relaxed) {
            return FLAGS.load(Ordering::Relaxed);
        }
        let mut flags = 0;
        if on_env("LLMH_IDXR_MOE_BF16") {
            flags |= MOE_BF16;
        }
        let lpc = super::PrefillConfig::from_env().gdn_scan.lpc();
        if let Some(lpc) = lpc {
            flags |= GDN_SCAN;
            SCAN_LPC.store(lpc, Ordering::Relaxed);
        }
        let tg = crate::config::idxr_gdn_tg()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|v| [1, 2, 4, 8].contains(v))
            .unwrap_or(4);
        SCAN_TG.store(tg, Ordering::Relaxed);
        FLAGS.store(flags, Ordering::Relaxed);
        flags
    }

    pub fn flags() -> u32 {
        match FLAGS.load(Ordering::Relaxed) {
            UNSET => refresh_flags(),
            flags => flags,
        }
    }

    pub fn on(bit: u32) -> bool {
        flags() & bit != 0
    }

    /// `(kernel, lanes por coluna, simdgroups por threadgroup)` do scan IDXr.
    pub fn scan_kernel() -> (&'static str, usize, usize) {
        let tg = SCAN_TG.load(Ordering::Relaxed) as usize;
        match SCAN_LPC.load(Ordering::Relaxed) {
            8 => (super::KERNEL_IDXR_GDN_SCAN_L8, 8, tg),
            4 => (super::KERNEL_IDXR_GDN_SCAN_L4, 4, tg),
            _ => (super::KERNEL_IDXR_GDN_SCAN_L16, 16, tg),
        }
    }

    /// Diagnóstico de memória: `(phys_footprint, pico)` do processo em bytes
    /// (o mesmo número do `/usr/bin/footprint`).
    pub fn phys_footprint() -> Option<(u64, u64)> {
        let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: `info` tem o tamanho de `rusage_info_v4`, o que
        // `RUSAGE_INFO_V4` pede; o kernel só escreve nele.
        // SAFETY: invariants upheld by caller; see surrounding context.
        let rc = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr() as *mut libc::rusage_info_t,
            )
        };
        if rc != 0 {
            return None;
        }
        // SAFETY: rc == 0, a estrutura foi preenchida.
        let info = unsafe { info.assume_init() };
        Some((info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint))
    }

    /// Chunk da alavanca 3: [`super::IDXR_PREFILL_CHUNK`] (2048), salvo com
    /// `LLMH_IDXR_CHUNK=0`.
    pub fn chunk_override() -> Option<usize> {
        on_env("LLMH_IDXR_CHUNK").then_some(super::IDXR_PREFILL_CHUNK)
    }
}

// ------------------------------------------------------------------ IDXn

/// IDXn: seleção dos kernels de prefill novos (A/B no mesmo binário).
///
/// `LLMH_IDXN_KERNELS` = `all` (padrão), `none` (todos os kernels V12/IDXm),
/// ou lista separada por vírgula de:
/// - `moe_gate_up`, `moe_down`: MoE por lista de tiles `(expert, m0)` de até 64 linhas;
/// - `qmm`: `qmm_t` com tiles de 128 linhas (N >= 4096, K <= 2048: in_proj, q_proj);
/// - `hc`: `hc.down` split-k em duas passadas e `hc.up` + `gate_mean` fundidos;
/// - `attn`: atenção densa GQA8 para 1025..2048 chaves;
/// - `scan`: conv1d paralela em T e scan GDN com estado em registradores.
///
/// Todos são bit a bit iguais aos kernels que substituem. Relido a cada chunk
/// por [`idxn::refresh_flags`] (uma leitura de ambiente por chunk), para que
/// um teste possa alternar as variantes no mesmo processo.
pub mod idxn {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};

    pub const MOE_GATE_UP: u32 = 1 << 0;
    pub const MOE_DOWN: u32 = 1 << 1;
    pub const HC: u32 = 1 << 3;
    pub const QMM: u32 = 1 << 4;
    pub const ATTN: u32 = 1 << 5;
    pub const SCAN: u32 = 1 << 6;
    pub const ALL: u32 = MOE_GATE_UP | MOE_DOWN | HC | QMM | ATTN | SCAN;
    const UNSET: u32 = u32::MAX;

    static FLAGS: AtomicU32 = AtomicU32::new(UNSET);
    static CONFIGURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static CHUNK_GPU: Mutex<Vec<f64>> = Mutex::new(Vec::new());

    fn parse(raw: Option<&str>) -> u32 {
        let Some(raw) = raw else { return ALL };
        let raw = raw.trim();
        match raw {
            "" | "all" | "1" => return ALL,
            "none" | "0" => return 0,
            _ => {}
        }
        raw.split(',').fold(0, |acc, item| {
            acc | match item.trim() {
                "moe_gate_up" => MOE_GATE_UP,
                "moe_down" => MOE_DOWN,
                "hc" => HC,
                "qmm" => QMM,
                "attn" => ATTN,
                "scan" => SCAN,
                _ => 0,
            }
        })
    }

    /// Aplica flags IDXN uma vez (sem ler env no hot path). Chamado na abertura do engine.
    pub fn apply_config() {
        let flags = parse(crate::config::idxn_kernels().as_deref());
        FLAGS.store(flags, Ordering::Relaxed);
        CONFIGURED.store(true, Ordering::Relaxed);
    }

    /// Relê `LLMH_IDXN_KERNELS` (e as flags `LLMH_IDXR_*`, ver
    /// [`super::idxr`]) e devolve os bits ativos.
    pub fn refresh_flags() -> u32 {
        if CONFIGURED.load(Ordering::Relaxed) {
            return FLAGS.load(Ordering::Relaxed);
        }
        let flags = parse(crate::config::idxn_kernels().as_deref());
        FLAGS.store(flags, Ordering::Relaxed);
        super::idxr::refresh_flags();
        flags
    }

    pub fn flags() -> u32 {
        match FLAGS.load(Ordering::Relaxed) {
            UNSET => refresh_flags(),
            flags => flags,
        }
    }

    pub fn on(bit: u32) -> bool {
        flags() & bit != 0
    }

    /// Diagnóstico: tempo de GPU de cada chunk do prefill em lote, na ordem.
    pub fn record_chunk_gpu(seconds: f64) {
        // Limitado: no servidor ninguém esvazia o registro.
        if let Ok(mut log) = CHUNK_GPU.lock()
            && log.len() < 4096
        {
            log.push(seconds);
        }
    }

    /// Esvazia e devolve o registro de [`record_chunk_gpu`].
    pub fn take_chunk_gpu() -> Vec<f64> {
        CHUNK_GPU.lock().map(|mut log| std::mem::take(&mut *log)).unwrap_or_default()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn parse_flag_lists() {
            assert_eq!(parse(None), ALL);
            assert_eq!(parse(Some("none")), 0);
            assert_eq!(parse(Some("all")), ALL);
            assert_eq!(parse(Some("moe_gate_up,hc")), MOE_GATE_UP | HC);
        }
    }
}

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
        view.element_len_bytes() == view.elements() * 4 && view.offset().is_multiple_of(4),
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
    /// IDXn: lista de tiles `(expert, m0)` (`uint2`) e o total (`uint`).
    pub idxn_tiles: BufView,
    pub idxn_tile_total: BufView,
    /// IDXn: teto de tiles (`pairs / BM + experts`), tamanho do grid.
    pub idxn_max_tiles: usize,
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
        ensure!(capacity >= MIN_BATCH_ROWS, "prefill: capacity mínima {MIN_BATCH_ROWS}");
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
            expert_gate: if pack.tensor(&format!("{prefix}.switch_mlp.gate_proj.weight")).is_some() {
                GatherMat::open(pack, &format!("{prefix}.switch_mlp.gate_proj"), GROUP_SIZE)?
            } else {
                let fused = GatherMat::open(pack, &format!("{prefix}.experts.gate_up_proj"), GROUP_SIZE)?;
                fused.split_gate_up()?.0
            },
            expert_up: if pack.tensor(&format!("{prefix}.switch_mlp.up_proj.weight")).is_some() {
                GatherMat::open(pack, &format!("{prefix}.switch_mlp.up_proj"), GROUP_SIZE)?
            } else {
                let fused = GatherMat::open(pack, &format!("{prefix}.experts.gate_up_proj"), GROUP_SIZE)?;
                fused.split_gate_up()?.1
            },
            expert_down: if pack.tensor(&format!("{prefix}.switch_mlp.down_proj.weight")).is_some() {
                GatherMat::open(pack, &format!("{prefix}.switch_mlp.down_proj"), GROUP_SIZE)?
            } else {
                GatherMat::open(pack, &format!("{prefix}.experts.down_proj"), GROUP_SIZE)?
            },
        })
    }
}

fn tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("prefill: tensor {name} ausente"))
}

/// Pesos de uma hiper-conexão usados pelo prefill em lote.
#[derive(Clone)]
pub struct HcWeights {
    norm: GpuTensor,
    down: GpuTensor,
    up: GpuTensor,
    inject: GpuTensor,
}

impl HcWeights {
    pub fn open(pack: &GpuPack, layer: usize, attention: bool) -> Result<Self> {
        Self::try_open(pack, layer, attention)?
            .with_context(|| format!("prefill: HC weights missing for layer {layer}"))
    }

    pub fn try_open(pack: &GpuPack, layer: usize, attention: bool) -> Result<Option<Self>> {
        let layer_base = format!("language_model.model.layers.{layer}");
        let base = if attention {
            format!("{layer_base}.attn_hyper_connection")
        } else {
            format!("{layer_base}.mlp_hyper_connection")
        };
        let norm_name = format!("{base}.hc_norm.weight");
        if pack.tensor(&norm_name).is_none() {
            return Ok(None);
        }
        Ok(Some(Self {
            norm: tensor(pack, &norm_name)?,
            down: tensor(pack, &format!("{base}.input_mix_weight_down.weight"))?,
            up: tensor(pack, &format!("{base}.input_mix_weight_up.weight"))?,
            inject: tensor(pack, &format!("{base}.block_inject_weight.weight"))?,
        }))
    }
}

/// GEMM denso BF16 no regime em lote do MLX (`simdgroup_matrix` quando
/// `K % 32 == 0` e `N >= 32`, preservando a ordem exata de `k_dense::dense_steel`).
fn dense_matmul_rows(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    rows: usize,
    out: usize,
    input: usize,
) -> Result<()> {
    dense_matmul_rows_scratch(rec, x, weight, y, rows, out, input, None)
}

/// IDXn: split-k do Steel em duas passadas (parciais por partição em
/// threadgroups separados + soma em ordem), bit a bit igual ao split-k dentro
/// do kernel, com `partitions`× mais threadgroups (hc.down: 64 → 256).
fn idxn_dense_splitk(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    scratch: &BufView,
    rows: usize,
    out: usize,
    input: usize,
    partitions: usize,
    partition: usize,
) -> Result<()> {
    rec.dispatch(
        &PipelineKey::new(KERNEL_IDXN_DENSE_PART),
        &[
            (weight.buffer(), weight.offset),
            (x.buffer(), x.offset()),
            (scratch.buffer(), scratch.offset()),
        ],
        &[
            input as u32,
            out as u32,
            rows as u32,
            partitions as u32,
            partition as u32,
        ],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: out / 32,
                height: rows.div_ceil(64),
                depth: partitions,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn dense part {}", weight.name))?;
    let count = rows * out;
    rec.dispatch(
        &PipelineKey::new(KERNEL_IDXN_DENSE_SUM),
        &[(scratch.buffer(), scratch.offset()), (y.buffer(), y.offset())],
        &[count as u32, partitions as u32],
        2,
        DispatchShape::linear(count.div_ceil(PREFILL_COMBINE_THREADS), PREFILL_COMBINE_THREADS),
    )
    .with_context(|| format!("prefill: idxn dense sum {}", weight.name))
}

#[allow(clippy::too_many_arguments)]
fn dense_matmul_rows_scratch(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    rows: usize,
    out: usize,
    input: usize,
    idxn_scratch: Option<&BufView>,
) -> Result<()> {
    ensure!(
        weight.shape == [out, input],
        "prefill: dense {} tem shape {:?}, esperado [{out}, {input}]",
        weight.name,
        weight.shape
    );
    let kernel = k_dense::dense_kernel(rows, out, input);
    let (partitions, partition) = match kernel {
        k_dense::DenseKernel::Steel => (0usize, 0usize),
        k_dense::DenseKernel::SplitK {
            partitions,
            partition,
        } => (partitions, partition),
        k_dense::DenseKernel::Gemv { .. } => {
            k_dense::matmul(rec, x, weight, y, rows)
                .with_context(|| format!("prefill: dense matmul {}", weight.name))?;
            return Ok(());
        }
    };
    if out <= 16 && partitions > 0 && partitions <= 32 && input.is_multiple_of(4) {
        return rec
            .dispatch(
                &PipelineKey::new(KERNEL_DENSE_NARROW_SPLITK),
                &[
                    (weight.buffer(), weight.offset),
                    (x.buffer(), x.offset()),
                    (y.buffer(), y.offset()),
                ],
                &[
                    input as u32,
                    out as u32,
                    rows as u32,
                    partitions as u32,
                    partition as u32,
                ],
                3,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: out,
                        height: rows,
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                },
            )
            .with_context(|| format!("prefill: dense narrow {}", weight.name));
    }
    let fast_ok = out >= 32
        && input.is_multiple_of(32)
        && (partitions == 0 || (partition % 32 == 0 && (input - (partitions - 1) * partition).is_multiple_of(32)));
    if fast_ok
        && partitions > 0
        && out.is_multiple_of(32)
        && idxn::on(idxn::HC)
        && let Some(scratch) = idxn_scratch
        && scratch.elements() >= partitions * rows * out
    {
        return idxn_dense_splitk(rec, x, weight, y, scratch, rows, out, input, partitions, partition);
    }
    if !fast_ok {
        k_dense::matmul(rec, x, weight, y, rows)
            .with_context(|| format!("prefill: dense matmul {}", weight.name))?;
        return Ok(());
    }
    rec.dispatch(
        &PipelineKey::new(KERNEL_DENSE_STEEL),
        &[
            (weight.buffer(), weight.offset),
            (x.buffer(), x.offset()),
            (y.buffer(), y.offset()),
        ],
        &[
            input as u32,
            out as u32,
            rows as u32,
            partitions as u32,
            partition as u32,
        ],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: out.div_ceil(64),
                height: rows.div_ceil(64),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: dense steel {}", weight.name))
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
    let mixed = slice_f32(&out.mixed, 0, rows * HIDDEN)?;

    k_elem::grouped_rms_norm(rec, hyper, &weights.norm, &normed, HIDDEN, EPS)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.norm")?;
    // IDXn: `gates` (escrito só pelo `up`, depois) serve de scratch dos
    // parciais do split-k do `down` (2 x rows x 256 << rows x 8192).
    dense_matmul_rows_scratch(rec, &normed, &weights.down, &mix, rows, LOWRANK, flat, Some(&gates))?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.down")?;
    down_silu(rec, &mut mix, STREAMS)?;
    let up_fused = idxn::on(idxn::HC)
        && weights.up.shape == [flat, LOWRANK]
        && LOWRANK.is_multiple_of(32)
        && matches!(k_dense::dense_kernel(rows, flat, LOWRANK), k_dense::DenseKernel::Steel);
    if up_fused {
        // IDXn: up + gate_mean num kernel só (sem escrever/reler `gates`).
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_HC_UP_MEAN),
            &[
                (weights.up.buffer(), weights.up.offset),
                (mix.buffer(), mix.offset()),
                (normed.buffer(), normed.offset()),
                (mixed.buffer(), mixed.offset()),
            ],
            &[LOWRANK as u32, HIDDEN as u32, rows as u32],
            4,
            DispatchShape {
                threadgroups: MTLSize {
                    width: HIDDEN / 16,
                    height: rows.div_ceil(64),
                    depth: 1,
                },
                threads_per_threadgroup: MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            },
        )
        .context("prefill: idxn hc up+mean")?;
        crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.up")?;
    } else {
        dense_matmul_rows(rec, &mix, &weights.up, &gates, rows, flat, LOWRANK)?;
        crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.up")?;
        let n_out = rows * HIDDEN;
        rec.dispatch(
            &PipelineKey::new(KERNEL_HC_GATE_MEAN),
            &[
                (gates.buffer(), gates.offset()),
                (normed.buffer(), normed.offset()),
                (mixed.buffer(), mixed.offset()),
            ],
            &[n_out as u32, STREAMS as u32, HIDDEN as u32],
            3,
            DispatchShape::linear(n_out.div_ceil(PREFILL_COMBINE_THREADS), PREFILL_COMBINE_THREADS),
        )?;
    }
    let mut inject = slice_f32(&out.inject, 0, rows * STREAMS)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.gate_mean")?;
    dense_matmul_rows(rec, &normed, &weights.inject, &inject, rows, STREAMS, flat)?;
    inject_gate(rec, &mut inject, STREAMS)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "  hc.inject")?;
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
    let value = scratch_arena.alloc_f32(rows * PLE_HIDDEN)?;
    let gates = scratch_arena.alloc_f32(rows * PLE_STREAMS)?;
    // Reutiliza três buffers de largura PLE_FLAT (3 x 16 MiB = 48 MiB em 512
    // linhas, abaixo do limite de 64 MiB de scratch f32) sem sobreposição
    // entre entrada e saída em nenhum kernel.
    let buf_a = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let buf_b = scratch_arena.alloc_f32(rows * PLE_FLAT)?;
    let buf_c = scratch_arena.alloc_f32(rows * PLE_FLAT)?;

    dense_matmul_rows(
        rec,
        &embedding_gpu,
        &key_proj,
        &buf_a,
        rows,
        PLE_FLAT,
        PLE_EMBED_DIM,
    )?;
    dense_matmul_rows(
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
        &buf_a,
        &norm_key,
        &buf_b,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    k_elem::grouped_rms_norm(
        rec,
        hidden,
        &norm_query,
        &buf_a,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    blk_ple::gate(
        rec,
        &buf_b,
        &buf_a,
        &value,
        &buf_c,
        &gates,
    )?;
    k_elem::grouped_rms_norm(
        rec,
        &buf_c,
        &norm_conv,
        &buf_a,
        PLE_HIDDEN,
        blk_ple::RMS_EPS,
    )?;
    blk_ple::conv1d(
        rec,
        &buf_a,
        &conv_weight,
        &ws.conv_state,
        &buf_b,
    )?;
    k_elem::silu(rec, &buf_b, &buf_a)?;
    k_elem::add_rp(rec, &buf_c, &buf_a, &buf_b)?;
    ws.history = embedding.next_history;
    Ok(buf_b)
}

// ------------------------------------------------------------------ GDN

/// `qmm_t` em lote, com peso desquantizado para BF16 e acumulação f32 em K.
/// Matrizes estreitas usam o split-k já validado pela V8b; as demais usam o
/// tile BM=128/BN=64 da V12, que reutiliza cada peso por todas as linhas.
pub fn qmm_batch(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    let min_rows = model::mlx_emu::qk::batch_limit(mat.input, mat.out);
    ensure!(rows >= min_rows, "prefill qmm: rows {rows} < {min_rows}");
    let split_k = k_qmm::choose_split_k(rows, mat.out, mat.input, mat.group_size);
    if split_k != 1 {
        let partition = mat.input / split_k;
        if partition.is_multiple_of(32) && mat.out >= 16 {
            let kernel = match mat.bits {
                4 => KERNEL_QMM_SPLITK_Q4,
                8 => KERNEL_QMM_SPLITK_Q8,
                bits => return Err(anyhow!("prefill: bits {bits} não suportado")),
            };
            rec.dispatch(
                &PipelineKey::new(kernel),
                &[
                    (x.buffer(), x.offset()),
                    (mat.weight.buffer(), mat.weight.offset),
                    (mat.scales.buffer(), mat.scales.offset),
                    (mat.biases.buffer(), mat.biases.offset),
                    (partials.buffer(), partials.offset()),
                ],
                &[
                    mat.input as u32,
                    mat.out as u32,
                    rows as u32,
                    mat.group_size as u32,
                    partition as u32,
                ],
                5,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: mat.out.div_ceil(64),
                        height: rows.div_ceil(64),
                        depth: split_k,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                },
            )
            .with_context(|| format!("prefill: qmm splitk {}", mat.weight.name))?;
            rec.dispatch(
                &PipelineKey::new(k_qmm::QMM_SPLITK_REDUCE),
                &[
                    (partials.buffer(), partials.offset()),
                    (y.buffer(), y.offset()),
                ],
                &[rows as u32, mat.out as u32, split_k as u32],
                2,
                k_qmm::splitk_reduce_shape(rows * mat.out),
            )
            .with_context(|| format!("prefill: qmm splitk reduce {}", mat.weight.name))?;
            return Ok(());
        }
        k_qmm::quantized_matmul(rec, mat, x, partials, y, rows)
            .with_context(|| format!("prefill: qmm split-k {}", mat.weight.name))?;
        return Ok(());
    }
    if idxn::on(idxn::QMM) && idxn_qmm_v1(rec, mat, x, y, rows)? {
        return Ok(());
    }
    let kernel = match mat.bits {
        4 => KERNEL_QMM_Q4,
        8 => KERNEL_QMM_Q8,
        bits => return Err(anyhow!("prefill: bits {bits} não suportado")),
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
                width: mat.out.div_ceil(64),
                height: rows.div_ceil(64),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: qmm batch {}", mat.weight.name))
}

/// IDXn: `qmm_t` sem split-k com tiles de 128 linhas (bit a bit igual ao
/// `k_prefill_qmm_*`). Devolve `false` quando o shape não serve (o chamador
/// usa o kernel V12).
pub fn idxn_qmm_v1(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<bool> {
    // Só onde o micro-bench mediu ganho (N largo, K = 2048: in_proj_qkv/z,
    // q_proj); out_proj (K = 4096) e o shared expert (N = 512) ficam no V12.
    if !mat.out.is_multiple_of(64)
        || mat.out < 4096
        || mat.input > 2048
        || !mat.input.is_multiple_of(32)
        || !mat.group_size.is_multiple_of(8)
        || rows < 256
    {
        return Ok(false);
    }
    let kernel = match mat.bits {
        4 => KERNEL_IDXN_QMM_V1_Q4,
        8 => KERNEL_IDXN_QMM_V1_Q8,
        _ => return Ok(false),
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
                width: mat.out / 64,
                height: rows.div_ceil(128),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn qmm v1 {}", mat.weight.name))?;
    Ok(true)
}

pub fn qmm_project(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    qmm_batch(rec, mat, x, partials, y, rows)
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
    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.in_proj")?;

    // Conv causal sobre T linhas.  Um thread mantém o estado do canal e
    // percorre as linhas em ordem; o estado final fica pronto para o chunk
    // seguinte.
    let conv = slice_f32(&ws.conv, 0, rows * GDN_CONV_DIM)?;
    if idxn::on(idxn::SCAN) && rows >= 3 {
        // IDXn: conv paralela em (linha, canal) + atualização do estado.
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_GDN_CONV_ROWS),
            &[
                (qkv.buffer(), qkv.offset()),
                (weights.conv_weight.buffer(), weights.conv_weight.offset),
                (state.conv.buffer(), state.conv.offset()),
                (conv.buffer(), conv.offset()),
            ],
            &[rows as u32],
            4,
            DispatchShape {
                threadgroups: MTLSize {
                    width: GDN_CONV_DIM.div_ceil(GDN_ELEM_THREADS),
                    height: rows,
                    depth: 1,
                },
                threads_per_threadgroup: MTLSize {
                    width: GDN_ELEM_THREADS,
                    height: 1,
                    depth: 1,
                },
            },
        )?;
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_GDN_CONV_STATE),
            &[
                (qkv.buffer(), qkv.offset()),
                (state.conv.buffer(), state.conv.offset()),
            ],
            &[rows as u32],
            2,
            DispatchShape::linear(GDN_CONV_DIM.div_ceil(GDN_ELEM_THREADS), GDN_ELEM_THREADS),
        )?;
    } else {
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
    }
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

    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.conv_l2_gates")?;
    // Delta-rule scan: um dispatch, sem barreira global, sequencial em T.
    let y = slice_f32(&ws.y, 0, rows * GDN_VALUE_DIM)?;
    if idxr::on(idxr::GDN_SCAN) {
        // IDXr alavanca 2: várias colunas por simdgroup, árvore local + poucos
        // shuffles (mesma árvore de somas do `simd_sum`).
        let (kernel, lpc, sg_per_tg) = idxr::scan_kernel();
        let simdgroups = GDN_VALUE_HEADS * GDN_HEAD_DIM / (32 / lpc);
        ensure!(simdgroups.is_multiple_of(sg_per_tg), "IDXr scan: grid");
        rec.dispatch(
            &PipelineKey::new(kernel),
            &[
                (q.buffer(), q.offset()),
                (k.buffer(), k.offset()),
                (v.buffer(), v.offset()),
                (g.buffer(), g.offset()),
                (beta.buffer(), beta.offset()),
                (state.rec.buffer(), state.rec.offset()),
                (y.buffer(), y.offset()),
            ],
            &[rows as u32],
            7,
            DispatchShape::linear(simdgroups / sg_per_tg, 32 * sg_per_tg),
        )?;
    } else if idxn::on(idxn::SCAN) {
        // IDXn: estado em registradores e entradas da próxima linha
        // antecipadas; bit a bit igual ao `k_gdn_recurrence` sem checkpoint.
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_GDN_SCAN),
            &[
                (q.buffer(), q.offset()),
                (k.buffer(), k.offset()),
                (v.buffer(), v.offset()),
                (g.buffer(), g.offset()),
                (beta.buffer(), beta.offset()),
                (state.rec.buffer(), state.rec.offset()),
                (y.buffer(), y.offset()),
            ],
            &[rows as u32],
            7,
            DispatchShape::linear(
                GDN_VALUE_HEADS * GDN_HEAD_DIM / IDXN_SCAN_COLUMNS_PER_TG,
                GDN_REC_THREADS * IDXN_SCAN_COLUMNS_PER_TG,
            ),
        )?;
    } else {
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
    }

    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.scan")?;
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
    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.norm_gate")?;
    qmm_project(rec, &weights.out_proj, &gated, partials, out, rows)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "gdn.out_proj")?;
    Ok(())
}

// ------------------------------------------------------------------ MoE

/// Ordena os pares do router por expert, sem readback.
///
/// IDXm: três dispatches com um threadgroup por expert (o `k_prefill_moe_sort`
/// original roda num threadgroup só, ~1 ms por camada em 1024 linhas). Mesma
/// saída, bit a bit; `LLMH_IDXM_SERIAL_MOE_SORT=1` volta ao kernel serial.
fn sort_moe_pairs(rec: &mut Recorder<'_>, ws: &MoeWorkspace, rows: usize) -> Result<()> {
    static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SERIAL.get_or_init(|| crate::config::idxm_serial_moe_sort()) {
        return sort_moe_pairs_serial(rec, ws, rows);
    }
    rec.dispatch(
        &PipelineKey::new(KERNEL_MOE_COUNT),
        &[
            (ws.idx_asc.buffer(), ws.idx_asc.offset()),
            (ws.counts.buffer(), ws.counts.offset()),
        ],
        &[rows as u32, TOP_K as u32],
        2,
        DispatchShape::linear(NUM_EXPERTS, NUM_EXPERTS),
    )?;
    rec.dispatch(
        &PipelineKey::new(KERNEL_MOE_OFFSETS),
        &[
            (ws.counts.buffer(), ws.counts.offset()),
            (ws.offsets.buffer(), ws.offsets.offset()),
        ],
        &[],
        2,
        DispatchShape::linear(1, NUM_EXPERTS),
    )?;
    rec.dispatch(
        &PipelineKey::new(KERNEL_MOE_SCATTER),
        &[
            (ws.idx_asc.buffer(), ws.idx_asc.offset()),
            (ws.token_indices.buffer(), ws.token_indices.offset()),
            (ws.expert_indices.buffer(), ws.expert_indices.offset()),
            (ws.sorted_pos.buffer(), ws.sorted_pos.offset()),
            (ws.offsets.buffer(), ws.offsets.offset()),
        ],
        &[rows as u32, TOP_K as u32],
        5,
        DispatchShape::linear(NUM_EXPERTS, NUM_EXPERTS),
    )
}

/// Ordenação serial original (um threadgroup), mantida para A/B e testes.
pub(crate) fn sort_moe_pairs_serial(
    rec: &mut Recorder<'_>,
    ws: &MoeWorkspace,
    rows: usize,
) -> Result<()> {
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
pub fn gather_qmm_rhs_tiled(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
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
                width: mat.out.div_ceil(64),
                height: 1,
                depth: NUM_EXPERTS,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Gate + Up + SiLU(gate) * up de um expert em um único dispatch, reutilizando
/// o tile de x e eliminando os buffers intermediários `gate` e `up`.
pub fn gather_qmm_rhs_dual_silu_mul(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x: &BufView,
    row_indices: &BufView,
    offsets: &BufView,
    counts: &BufView,
    hidden_out: &BufView,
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
            (hidden_out.buffer(), hidden_out.offset()),
        ],
        &[
            gate_mat.input as u32,
            gate_mat.out as u32,
            gate_mat.group_size as u32,
        ],
        11,
        DispatchShape {
            threadgroups: MTLSize {
                width: gate_mat.out.div_ceil(64),
                height: 1,
                depth: NUM_EXPERTS,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// IDXn: monta a lista de tiles `(expert, m0)` de até [`IDXN_V1_BM`] linhas a
/// partir de `counts` (depois da ordenação), sem readback.
pub fn idxn_build_moe_tiles(rec: &mut Recorder<'_>, ws: &MoeWorkspace) -> Result<()> {
    ensure!(NUM_EXPERTS == 256, "IDXn: lista de tiles assume 256 experts");
    rec.dispatch(
        &PipelineKey::new(KERNEL_IDXN_MOE_TILES),
        &[
            (ws.counts.buffer(), ws.counts.offset()),
            (ws.idxn_tiles.buffer(), ws.idxn_tiles.offset()),
            (ws.idxn_tile_total.buffer(), ws.idxn_tile_total.offset()),
        ],
        &[IDXN_V1_BM as u32, NUM_EXPERTS as u32],
        3,
        DispatchShape::linear(1, NUM_EXPERTS),
    )
    .context("prefill: lista de tiles MoE")
}

/// IDXn: gate + up + SiLU(gate)·up por tile `(expert, m0)` de até 64 linhas
/// (em vez de um threadgroup por expert, que serializava o expert mais
/// carregado no fim do dispatch). Bit a bit igual a
/// [`gather_qmm_rhs_dual_silu_mul`]. Precisa de [`idxn_build_moe_tiles`] antes.
pub fn idxn_gather_qmm_rhs_dual_v1(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x: &BufView,
    ws: &MoeWorkspace,
    row_indices: &BufView,
    hidden_out: &BufView,
) -> Result<()> {
    gather_dual_tiles(rec, gate_mat, up_mat, x, ws, row_indices, hidden_out, false)
}

/// IDXr: [`idxn_gather_qmm_rhs_dual_v1`] com `x` e `hidden_out` em bf16 na
/// memória (mesmos valores: o kernel arredonda `x` para bf16 na carga e a
/// saída já é bf16). Os buffers são lidos/escritos como `bfloat`.
pub fn idxr_gather_qmm_rhs_dual_bf16(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x_bf16: &BufView,
    ws: &MoeWorkspace,
    row_indices: &BufView,
    hidden_bf16: &BufView,
) -> Result<()> {
    gather_dual_tiles(rec, gate_mat, up_mat, x_bf16, ws, row_indices, hidden_bf16, true)
}

#[allow(clippy::too_many_arguments)]
fn gather_dual_tiles(
    rec: &mut Recorder<'_>,
    gate_mat: &GatherMat,
    up_mat: &GatherMat,
    x: &BufView,
    ws: &MoeWorkspace,
    row_indices: &BufView,
    hidden_out: &BufView,
    bf16: bool,
) -> Result<()> {
    ensure!(
        gate_mat.bits == up_mat.bits
            && gate_mat.input == up_mat.input
            && gate_mat.out == up_mat.out
            && gate_mat.group_size == up_mat.group_size
            && gate_mat.out.is_multiple_of(64)
            && gate_mat.input.is_multiple_of(32)
            && gate_mat.group_size.is_multiple_of(8),
        "prefill: gate/up incompatíveis com o kernel IDXn v1"
    );
    let kernel = match (gate_mat.bits, bf16) {
        (4, false) => KERNEL_IDXN_GATHER_DUAL_V1_Q4,
        (8, false) => KERNEL_IDXN_GATHER_DUAL_V1_Q8,
        (4, true) => KERNEL_IDXR_GATHER_DUAL_BF16_Q4,
        (8, true) => KERNEL_IDXR_GATHER_DUAL_BF16_Q8,
        (bits, _) => return Err(anyhow!("prefill: bits {bits} não suportado")),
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
            (ws.offsets.buffer(), ws.offsets.offset()),
            (ws.counts.buffer(), ws.counts.offset()),
            (ws.idxn_tiles.buffer(), ws.idxn_tiles.offset()),
            (ws.idxn_tile_total.buffer(), ws.idxn_tile_total.offset()),
            (hidden_out.buffer(), hidden_out.offset()),
        ],
        &[gate_mat.input as u32, gate_mat.out as u32, gate_mat.group_size as u32],
        13,
        DispatchShape {
            threadgroups: MTLSize {
                width: gate_mat.out / 64,
                height: ws.idxn_max_tiles,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn gather dual v1 {}", gate_mat.weight.name))
}

/// IDXn: `gather_qmm_rhs` (down) por tile `(expert, m0)` de até 64 linhas ×
/// 128 colunas. Bit a bit igual a [`gather_qmm_rhs_tiled`].
pub fn idxn_gather_qmm_rhs_v1(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x: &BufView,
    row_indices: &BufView,
    ws: &MoeWorkspace,
    y: &BufView,
) -> Result<()> {
    gather_tiles(rec, mat, x, row_indices, ws, y, false)
}

/// IDXr: [`idxn_gather_qmm_rhs_v1`] com `x` e `y` em bf16 na memória.
pub fn idxr_gather_qmm_rhs_bf16(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x_bf16: &BufView,
    row_indices: &BufView,
    ws: &MoeWorkspace,
    y_bf16: &BufView,
) -> Result<()> {
    gather_tiles(rec, mat, x_bf16, row_indices, ws, y_bf16, true)
}

fn gather_tiles(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x: &BufView,
    row_indices: &BufView,
    ws: &MoeWorkspace,
    y: &BufView,
    bf16: bool,
) -> Result<()> {
    ensure!(
        mat.out.is_multiple_of(128) && mat.input.is_multiple_of(32) && mat.group_size.is_multiple_of(8),
        "prefill: down incompatível com o kernel IDXn v1"
    );
    let kernel = match (mat.bits, bf16) {
        (4, false) => KERNEL_IDXN_GATHER_V1_Q4,
        (8, false) => KERNEL_IDXN_GATHER_V1_Q8,
        (4, true) => KERNEL_IDXR_GATHER_BF16_Q4,
        (8, true) => KERNEL_IDXR_GATHER_BF16_Q8,
        (bits, _) => return Err(anyhow!("prefill: bits {bits} não suportado")),
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (row_indices.buffer(), row_indices.offset()),
            (ws.offsets.buffer(), ws.offsets.offset()),
            (ws.counts.buffer(), ws.counts.offset()),
            (ws.idxn_tiles.buffer(), ws.idxn_tiles.offset()),
            (ws.idxn_tile_total.buffer(), ws.idxn_tile_total.offset()),
            (y.buffer(), y.offset()),
        ],
        &[mat.input as u32, mat.out as u32, mat.group_size as u32],
        10,
        DispatchShape {
            threadgroups: MTLSize {
                width: mat.out / 128,
                height: ws.idxn_max_tiles,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        },
    )
    .with_context(|| format!("prefill: idxn gather v1 {}", mat.weight.name))
}

/// Uma camada MoE em largura `rows`, opcionalmente com índices de roteamento
/// teacher-forced (`forced_idx_asc`, `[rows * TOP_K]` na ordem ascendente do
/// MLX `argpartition`, como exige a Emenda E7.1). As probabilidades do router e
/// a normalização dos pesos continuam sendo calculadas na GPU a partir de `x`.
pub fn moe_layer_with_forced_indices(
    rec: &mut Recorder<'_>,
    weights: &MoeWeights,
    x: &BufView,
    out: &BufView,
    ws: &MoeWorkspace,
    partials: &BufView,
    rows: usize,
    forced_idx_asc: Option<&[u32]>,
) -> Result<()> {
    ensure!(rows >= MIN_BATCH_ROWS, "prefill MoE: rows {rows} < {MIN_BATCH_ROWS}");
    let pairs = rows * TOP_K;
    let logits = slice_f32(&ws.router_logits, 0, rows * NUM_EXPERTS)?;
    qmm_project(rec, &weights.router, x, partials, &logits, rows)?;
    let probs = slice_f32(&ws.router_probs, 0, rows * NUM_EXPERTS)?;
    router_softmax(rec, &logits, &probs, NUM_EXPERTS)?;
    let idx_desc = slice_f32(&ws.idx_desc, 0, rows * TOP_K)?;
    let mut idx_asc = slice_f32(&ws.idx_asc, 0, rows * TOP_K)?;
    let w_desc = slice_f32(&ws.w_desc, 0, rows * TOP_K)?;
    let w_asc = slice_f32(&ws.w_asc, 0, rows * TOP_K)?;
    if let Some(forced) = forced_idx_asc {
        ensure!(
            forced.len() == pairs,
            "prefill MoE forced_idx_asc: {} != {pairs}",
            forced.len()
        );
        fill_u32(&mut idx_asc, forced)?;
        let mut desc_vec = Vec::with_capacity(pairs);
        for row in forced.as_chunks::<TOP_K>().0 {
            desc_vec.extend(row.iter().rev().copied());
        }
        let mut idx_desc_mut = slice_f32(&ws.idx_desc, 0, rows * TOP_K)?;
        fill_u32(&mut idx_desc_mut, &desc_vec)?;
    } else {
        router_topk(rec, &probs, &idx_desc, &idx_asc, NUM_EXPERTS, TOP_K)?;
    }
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
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.router")?;
    // O despacho MLX para T >= 128 é gather_qmm_rhs: ordena por expert e
    // reutiliza cada tile de peso por até 16 pares, sem readback no host.
    sort_moe_pairs(rec, ws, rows)?;
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.sort")?;
    if crate::blk_qsa::idxm_profile_enabled() && crate::config::idxn_moe_stats() {
        // Diagnóstico (só com o perfil, que já fez commit+wait acima):
        // distribuição de linhas por expert.
        let counts = slice_f32(&ws.counts, 0, NUM_EXPERTS)?;
        let counts: Vec<u32> = counts.as_f32().iter().map(|v| v.to_bits()).collect();
        eprintln!("IDXn moe_counts rows={rows} {counts:?}");
    }
    let token_indices = slice_f32(&ws.token_indices, 0, pairs)?;
    let pair_indices = slice_f32(&ws.pair_indices, 0, pairs)?;
    let offsets = slice_f32(&ws.offsets, 0, NUM_EXPERTS)?;
    let counts = slice_f32(&ws.counts, 0, NUM_EXPERTS)?;
    let hidden = slice_f32(&ws.hidden, 0, pairs * MOE_INTERMEDIATE)?;
    let idxn_gate_up = idxn::on(idxn::MOE_GATE_UP);
    let idxn_down = idxn::on(idxn::MOE_DOWN);
    // IDXr alavanca 1: ativações dos experts em bf16 (bit a bit igual).
    let bf16 = idxn_gate_up && idxn_down && idxr::on(idxr::MOE_BF16);
    if idxn_gate_up || idxn_down {
        idxn_build_moe_tiles(rec, ws)?;
    }
    if bf16 {
        // `x_pairs` (pairs * MOE_HIDDEN f32, sem uso no prefill) guarda x em bf16.
        ensure!((rows * MOE_HIDDEN).is_multiple_of(4), "IDXr: rows * hidden % 4");
        let n4 = rows * MOE_HIDDEN / 4;
        rec.dispatch(
            &PipelineKey::new(KERNEL_IDXR_F32_TO_BF16),
            &[(x.buffer(), x.offset()), (ws.x_pairs.buffer(), ws.x_pairs.offset())],
            &[n4 as u32],
            2,
            DispatchShape::linear(n4.div_ceil(256), 256),
        )?;
        idxr_gather_qmm_rhs_dual_bf16(
            rec,
            &weights.expert_gate,
            &weights.expert_up,
            &ws.x_pairs,
            ws,
            &token_indices,
            &hidden,
        )?;
    } else if idxn_gate_up {
        idxn_gather_qmm_rhs_dual_v1(
            rec,
            &weights.expert_gate,
            &weights.expert_up,
            x,
            ws,
            &token_indices,
            &hidden,
        )?;
    } else {
        gather_qmm_rhs_dual_silu_mul(
            rec,
            &weights.expert_gate,
            &weights.expert_up,
            x,
            &token_indices,
            &offsets,
            &counts,
            &hidden,
        )?;
    }
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.gate_up")?;
    // O down projeta as ativações ordenadas; os índices de token continuam
    // sendo os mesmos pares e só endereçam a saída, nunca a entrada.
    let expert_out = slice_f32(&ws.expert_out, 0, pairs * MOE_HIDDEN)?;
    if bf16 {
        idxr_gather_qmm_rhs_bf16(rec, &weights.expert_down, &hidden, &pair_indices, ws, &expert_out)?;
    } else if idxn_down {
        idxn_gather_qmm_rhs_v1(rec, &weights.expert_down, &hidden, &pair_indices, ws, &expert_out)?;
    } else {
        gather_qmm_rhs_tiled(
            rec,
            &weights.expert_down,
            &hidden,
            &pair_indices,
            &offsets,
            &counts,
            &expert_out,
        )?;
    }

    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.down")?;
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

    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.shared")?;
    let combine_key = if bf16 {
        PipelineKey::new(KERNEL_IDXR_MOE_COMBINE_BF16)
    } else {
        moe_combine_key()
    };
    rec.dispatch(
        &combine_key,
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
    crate::blk_qsa::idxm_stage(rec, 0, rows, "moe.combine")?;
    Ok(())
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
    moe_layer_with_forced_indices(rec, weights, x, out, ws, partials, rows, None)
}

// ------------------------------------------------------------------ QSA

/// Atenção não fundida da V12 (`q_len > 8`).
pub fn prefill_attention(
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
    let _ = scratch;
    if kv_len <= 1024 && NUM_HEADS == NUM_KV_HEADS * 8 {
        return rec.dispatch(
            &PipelineKey::new(KERNEL_ATTENTION_GQA8),
            &[
                (q.buffer(), q.offset()),
                (keys.buffer(), keys.offset),
                (values.buffer(), values.offset),
                (out.buffer(), out.offset()),
            ],
            &[
                NUM_HEADS as u32,
                NUM_KV_HEADS as u32,
                kv_len as u32,
                rows as u32,
                k_attn::QSA_ATTENTION_SCALE.to_bits(),
            ],
            4,
            DispatchShape::linear(rows * NUM_KV_HEADS, 128),
        );
    }
    if kv_len <= IDXN_ATTN8_MAX_KV && NUM_HEADS == NUM_KV_HEADS * 8 && idxn::on(idxn::ATTN) {
        // IDXn: o kernel GQA8 com scores para até 1264 chaves (prompt de 1K
        // num chunk só); bit a bit igual.
        return rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_ATTENTION_GQA8X),
            &[
                (q.buffer(), q.offset()),
                (keys.buffer(), keys.offset),
                (values.buffer(), values.offset),
                (out.buffer(), out.offset()),
            ],
            &[
                NUM_HEADS as u32,
                NUM_KV_HEADS as u32,
                kv_len as u32,
                rows as u32,
                k_attn::QSA_ATTENTION_SCALE.to_bits(),
            ],
            4,
            DispatchShape::linear(rows * NUM_KV_HEADS, 128),
        );
    }
    if kv_len <= 2048 && NUM_HEADS == NUM_KV_HEADS * 8 && idxn::on(idxn::ATTN) {
        // IDXn: GQA8 com Q em registradores e K/V direto do cache (só os
        // scores em threadgroup memory); bit a bit igual ao `k_prefill_attention`.
        return rec.dispatch(
            &PipelineKey::new(KERNEL_IDXN_ATTENTION_GQA8D),
            &[
                (q.buffer(), q.offset()),
                (keys.buffer(), keys.offset),
                (values.buffer(), values.offset),
                (out.buffer(), out.offset()),
            ],
            &[
                NUM_HEADS as u32,
                NUM_KV_HEADS as u32,
                kv_len as u32,
                rows as u32,
                k_attn::QSA_ATTENTION_SCALE.to_bits(),
            ],
            4,
            DispatchShape::linear(rows * NUM_KV_HEADS, 128),
        );
    }
    rec.dispatch(
        &attention_key(),
        &[
            (q.buffer(), q.offset()),
            (keys.buffer(), keys.offset),
            (values.buffer(), values.offset),
            (out.buffer(), out.offset()),
        ],
        &[
            NUM_HEADS as u32,
            NUM_KV_HEADS as u32,
            kv_len as u32,
            rows as u32,
            k_attn::QSA_ATTENTION_SCALE.to_bits(),
        ],
        4,
        DispatchShape::linear(rows * NUM_HEADS, PREFILL_ATTN_THREADS),
    )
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

/// IDXm: interruptores de experimento (`(mlx_proj, sparse_always)`), lidos
/// uma vez por processo. Não são caminhos de produção.
fn idxm_experiment_flags() -> (bool, bool) {
    static FLAGS: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *FLAGS.get_or_init(|| {
        let on = |key: &str| crate::config::env_eq_1(key);
        (on("LLMH_IDXM_EXP_MLX_PROJ"), on("LLMH_IDXM_EXP_SPARSE_ALWAYS"))
    })
}

/// IDXm — camada QSA em largura `rows` com o indexer ligado.
///
/// Igual a [`qsa_layer`] (projeções `qmm` da V12, normas, RoPE e append do
/// chunk), trocando só a atenção: o indexer do bloco pooleia os blocos que o
/// chunk completou, pontua e escolhe o top-k por linha, e a atenção esparsa
/// lê os blocos escolhidos mais a cauda causal. A projeção `index_qk_proj`
/// também usa o `qmm` tilado. Antes da IDXm o motor desviava para
/// `BlkQsa::forward_rows`, cujas projeções caem no `qmm_t` de referência da
/// V7 (~90 % do tempo do chunk).
pub fn qsa_layer_sparse(
    rec: &mut Recorder<'_>,
    weights: &QsaWeights,
    block: &mut crate::blk_qsa::BlkQsa,
    x: &BufView,
    out: &BufView,
    ws: &QsaWorkspace,
    indexer_ws: &crate::k_index::IndexerWorkspace,
    partials: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(rows >= MIN_BATCH_ROWS, "prefill QSA esparso: rows {rows} < {MIN_BATCH_ROWS}");
    let layer = block.layer();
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

    // IDXm, só para isolar a causa do E1(b) em 32K (desligados por padrão):
    // `LLMH_IDXM_EXP_MLX_PROJ=1` usa o despacho de projeção do MLX
    // (`blk_qsa::project`, o do caminho pré-IDXm) e
    // `LLMH_IDXM_EXP_SPARSE_ALWAYS=1` usa a atenção esparsa também até 2.048 chaves.
    let (mlx_proj, sparse_always) = idxm_experiment_flags();
    let proj = |rec: &mut Recorder<'_>, mat: &Qmat, x: &BufView, y: &BufView, rows: usize| {
        if mlx_proj {
            crate::blk_qsa::project(rec, mat, x, y, rows)
        } else {
            qmm_project(rec, mat, x, partials, y, rows)
        }
    };
    proj(rec, &weights.q_proj, x, &q_projected, rows)?;
    proj(rec, &weights.k_proj, x, &k_raw, rows)?;
    proj(rec, &weights.v_proj, x, &v, rows)?;
    crate::blk_qsa::idxm_stage(rec, layer, rows, "qkv_proj")?;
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

    let cache = block.cache_mut();
    let pos0 = cache.len();
    let tables = k_attn::rope_tables_rows(&(pos0..pos0 + rows).collect::<Vec<_>>());
    let mut rope = slice_f32(&ws.rope_tables, 0, rows * k_attn::QSA_ROTARY_DIM)?;
    rope.fill_f32(&tables);
    k_attn::rope_partial(rec, &q_normed, &q_post, &rope, NUM_HEADS)?;
    k_attn::rope_partial(rec, &k_normed, &k_post, &rope, NUM_KV_HEADS)?;
    cache.append(rec, &k_post, &v, rows)?;
    crate::blk_qsa::idxm_stage(rec, layer, rows, "norm_rope_append")?;

    let project = proj;
    let kv_len = block.cache().len();
    if kv_len <= PREFILL_DENSE_MAX_KEYS && !sparse_always {
        // Até 2.048 tokens visíveis cada linha tem no máximo 512 blocos
        // completos, todos dentro do top-512: a seleção não muda nada e a
        // atenção esparsa é a densa. Usa a atenção densa da V12 (a mesma
        // aritmética do MLX, validada contra o oráculo CPU) e só alimenta o
        // cache do indexer (pooling dos blocos completados).
        block.prefill_indexer_pool_only(rec, x, indexer_ws, rows, project)?;
        let keys = block.cache().keys().clone();
        let values = block.cache().values().clone();
        prefill_attention(rec, &q_post, &keys, &values, &attended, pos0, kv_len, rows, &ws.two_pass)?;
        crate::blk_qsa::idxm_stage(rec, layer, rows, "dense_attn")?;
    } else {
        block.prefill_sparse_attention(rec, x, &q_post, &attended, indexer_ws, rows, project)?;
    }
    k_attn::qsa_output_gate(rec, &attended, &gate, &attended)?;
    proj(rec, &weights.o_proj, &attended, out, rows)?;
    crate::blk_qsa::idxm_stage(rec, layer, rows, "gate_o_proj")
}

/// Saída da execução teacher-forced de uma camada em lote (Emenda E7.1).
pub struct TeacherForcedLayerResult {
    /// Saída da camada com roteamento MoE próprio da GPU.
    pub output_own: Vec<f32>,
    /// Saída da camada com roteamento MoE teacher-forced (quando fornecido).
    pub output_forced: Option<Vec<f32>>,
    /// Índices MoE escolhidos pelo router da GPU (ordem ascendente, `[rows * TOP_K]`).
    pub gpu_idx_asc: Vec<u32>,
    /// Stream após PLE + atenção + `attn_hc.write` (sub-bloco pré-MoE).
    pub post_attn_hyper: Vec<f32>,
}

/// Executa uma camada isolada no caminho batched da V12 retornando tanto o
/// resultado com roteamento próprio quanto (opcionalmente) com roteamento MoE
/// teacher-forced, além do stream pós-atenção para diagnóstico de sub-blocos.
#[allow(clippy::too_many_arguments)]
pub fn teacher_forced_layer_e7(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    forced_idx_asc: Option<&[u32]>,
) -> Result<TeacherForcedLayerResult> {
    teacher_forced_layer_e7_impl(
        ctx,
        pipelines,
        cpu_pack,
        gpu_pack,
        layer_index,
        input,
        ids,
        forced_idx_asc,
        false,
    )
}

/// IDXm: como [`teacher_forced_layer_e7`], com a camada QSA pelo caminho em
/// lote com indexer ([`qsa_layer_sparse`]: `BlkQsa` com indexer anexado e o
/// scratch do indexer do workspace). Camadas GDN seguem iguais.
#[allow(clippy::too_many_arguments)]
pub fn teacher_forced_layer_e7_sparse(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    forced_idx_asc: Option<&[u32]>,
) -> Result<TeacherForcedLayerResult> {
    teacher_forced_layer_e7_impl(
        ctx,
        pipelines,
        cpu_pack,
        gpu_pack,
        layer_index,
        input,
        ids,
        forced_idx_asc,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn teacher_forced_layer_e7_impl(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    forced_idx_asc: Option<&[u32]>,
    sparse: bool,
) -> Result<TeacherForcedLayerResult> {
    let rows = ids.len();
    const FLAT: usize = HIDDEN_SIZE * 4;
    ensure!(
        (MIN_BATCH_ROWS..=PREFILL_CHUNK).contains(&rows) && input.len() == rows * FLAT,
        "teacher_forced_layer_e7: shape inválido"
    );
    let mut arena = Arena::new(&ctx.device);
    let mut scratch_arena = Arena::new(&ctx.device);
    let top_k = model::qsa_indexer::IndexerConfig::default().block_topk();
    let ratio = crate::k_index::IndexDims::default().ratio;
    let mut ws = if sparse {
        PrefillWorkspace::with_indexer(&mut arena, rows, rows.div_ceil(ratio), top_k)?
    } else {
        PrefillWorkspace::new(&mut arena, rows)?
    };
    let mut hyper = slice_f32(&ws.hyper, 0, rows * FLAT)?;
    hyper.fill_f32(input);
    let block_out = slice_f32(&ws.block_out, 0, rows * HIDDEN_SIZE)?;
    let hc_outputs = HcOutputs {
        mixed: slice_f32(&ws.hc_outputs.mixed, 0, rows * HIDDEN_SIZE)?,
        inject: slice_f32(&ws.hc_outputs.inject, 0, rows * 4)?,
    };
    let has_ple = gpu_pack
        .tensor(&format!("language_model.model.layers.{layer_index}.ple.key_proj.weight"))
        .is_some();
    let is_qsa = gpu_pack
        .tensor(&format!("language_model.model.layers.{layer_index}.self_attn.q_proj.weight"))
        .is_some();
    let attn_hc = HcWeights::try_open(gpu_pack, layer_index, true)?;
    let mlp_hc = HcWeights::try_open(gpu_pack, layer_index, false)?;
    let moe_w = MoeWeights::open(gpu_pack, layer_index)?;

    let mut rec = Recorder::new(ctx, pipelines);
    rec.begin_step()?;
    if has_ple {
        let ple_out = ple_layer(
            &mut rec,
            &mut scratch_arena,
            cpu_pack,
            gpu_pack,
            layer_index,
            &hyper,
            ids,
            &mut ws.ple_workspace,
        )?;
        k_elem::add_rp(&mut rec, &hyper, &ple_out, &hyper)?;
    }
    let attn_in = if let Some(attn_hc) = attn_hc.as_ref() {
        hc_read(&mut rec, attn_hc, &hyper, &ws.hc_workspace, &hc_outputs, rows)?;
        hc_outputs.mixed.clone()
    } else {
        hyper.clone()
    };
    if is_qsa && sparse {
        let weights = QsaWeights::open(gpu_pack, layer_index)?;
        let mut block = crate::blk_qsa::BlkQsa::open(ctx, gpu_pack, layer_index, rows)?;
        block.attach_indexer_with_capacity(gpu_pack, &mut arena, rows, top_k, 1)?;
        let indexer_ws = ws.indexer.as_ref().context("workspace sem scratch do indexer")?;
        qsa_layer_sparse(
            &mut rec,
            &weights,
            &mut block,
            &attn_in,
            &block_out,
            &ws.qsa_workspace,
            indexer_ws,
            &ws.qmm_partials,
            rows,
        )?;
    } else if is_qsa {
        let weights = QsaWeights::open(gpu_pack, layer_index)?;
        let mut cache = k_attn::KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, rows)?;
        qsa_layer(
            &mut rec,
            &weights,
            &mut cache,
            &attn_in,
            &block_out,
            &ws.qsa_workspace,
            &ws.qmm_partials,
            rows,
        )?;
    } else {
        let weights = GdnWeights::open(gpu_pack, layer_index)?;
        let state = GdnStateGpu::new(&mut arena)?;
        gdn_layer(
            &mut rec,
            &weights,
            &attn_in,
            &block_out,
            &state,
            &ws.gdn_workspace,
            &ws.qmm_partials,
            rows,
        )?;
    }
    if attn_hc.is_some() {
        hc_write(&mut rec, &hyper, &block_out, &hc_outputs.inject, &hyper, FLAT, HIDDEN_SIZE, 4)?;
    } else {
        k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
    }
    rec.commit_and_wait()?;
    scratch_arena.reset();
    let post_attn_hyper = hyper.as_f32().to_vec();

    // Caminho 1: roteamento próprio da GPU.
    let mut rec = Recorder::new(ctx, pipelines);
    rec.begin_step()?;
    let mlp_in = if let Some(mlp_hc) = mlp_hc.as_ref() {
        hc_read(&mut rec, mlp_hc, &hyper, &ws.hc_workspace, &hc_outputs, rows)?;
        hc_outputs.mixed.clone()
    } else {
        hyper.clone()
    };
    moe_layer(
        &mut rec,
        &moe_w,
        &mlp_in,
        &block_out,
        &ws.moe_workspace,
        &ws.qmm_partials,
        rows,
    )?;
    if mlp_hc.is_some() {
        hc_write(&mut rec, &hyper, &block_out, &hc_outputs.inject, &hyper, FLAT, HIDDEN_SIZE, 4)?;
    } else {
        k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
    }
    rec.commit_and_wait()?;
    let output_own = hyper.as_f32().to_vec();
    let gpu_idx_asc: Vec<u32> = ws.moe_workspace.idx_asc.as_bytes()[..rows * TOP_K * 4]
        .as_chunks::<4>().0.iter()
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    // Caminho 2: roteamento MoE teacher-forced (quando fornecido).
    let output_forced = if let Some(forced) = forced_idx_asc {
        hyper.fill_f32(&post_attn_hyper);
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        let mlp_in = if let Some(mlp_hc) = mlp_hc.as_ref() {
            hc_read(&mut rec, mlp_hc, &hyper, &ws.hc_workspace, &hc_outputs, rows)?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        moe_layer_with_forced_indices(
            &mut rec,
            &moe_w,
            &mlp_in,
            &block_out,
            &ws.moe_workspace,
            &ws.qmm_partials,
            rows,
            Some(forced),
        )?;
        if mlp_hc.is_some() {
            hc_write(&mut rec, &hyper, &block_out, &hc_outputs.inject, &hyper, FLAT, HIDDEN_SIZE, 4)?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        rec.commit_and_wait()?;
        Some(hyper.as_f32().to_vec())
    } else {
        None
    };

    Ok(TeacherForcedLayerResult {
        output_own,
        output_forced,
        gpu_idx_asc,
        post_attn_hyper,
    })
}

/// IDXr: uma camada inteira (PLE, hc, atenção, hc, MoE com roteamento
/// próprio, hc) sobre `ids.len()` linhas teacher-forced, executada em chunks
/// de `chunk` linhas com o estado (GDN, KV da QSA densa, PLE) carregado entre
/// eles, como no laço do prefill em lote. Serve para medir o efeito do
/// tamanho do chunk por camada contra o oráculo f64. A QSA usa o caminho
/// denso (até [`PREFILL_DENSE_MAX_KEYS`] chaves, igual ao esparso).
#[allow(clippy::too_many_arguments)]
pub fn idxr_layer_chunked(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    chunk: usize,
) -> Result<Vec<f32>> {
    const FLAT: usize = HIDDEN_SIZE * 4;
    let total = ids.len();
    ensure!(
        input.len() == total * FLAT && chunk >= MIN_BATCH_ROWS && total <= PREFILL_DENSE_MAX_KEYS,
        "idxr_layer_chunked: shape inválido"
    );
    let mut arena = Arena::new(&ctx.device);
    let mut scratch_arena = Arena::new(&ctx.device);
    let mut ws = PrefillWorkspace::new(&mut arena, chunk.min(total))?;
    let has_ple = gpu_pack
        .tensor(&format!("language_model.model.layers.{layer_index}.ple.key_proj.weight"))
        .is_some();
    let is_qsa = gpu_pack
        .tensor(&format!("language_model.model.layers.{layer_index}.self_attn.q_proj.weight"))
        .is_some();
    let attn_hc = HcWeights::try_open(gpu_pack, layer_index, true)?;
    let mlp_hc = HcWeights::try_open(gpu_pack, layer_index, false)?;
    let moe_w = MoeWeights::open(gpu_pack, layer_index)?;
    let qsa_w = if is_qsa { Some(QsaWeights::open(gpu_pack, layer_index)?) } else { None };
    let gdn_w = if is_qsa { None } else { Some(GdnWeights::open(gpu_pack, layer_index)?) };
    let mut cache = if is_qsa {
        Some(k_attn::KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, total)?)
    } else {
        None
    };
    let state = GdnStateGpu::new(&mut arena)?;
    let mut out = Vec::with_capacity(total * FLAT);
    let mut r0 = 0usize;
    while r0 < total {
        let mut rows = chunk.min(total - r0);
        if total - r0 - rows > 0 && total - r0 - rows < MIN_BATCH_ROWS {
            rows = total - r0 - MIN_BATCH_ROWS;
        }
        let chunk_ids = &ids[r0..r0 + rows];
        let mut hyper = slice_f32(&ws.hyper, 0, rows * FLAT)?;
        hyper.fill_f32(&input[r0 * FLAT..(r0 + rows) * FLAT]);
        let block_out = slice_f32(&ws.block_out, 0, rows * HIDDEN_SIZE)?;
        let hc_outputs = HcOutputs {
            mixed: slice_f32(&ws.hc_outputs.mixed, 0, rows * HIDDEN_SIZE)?,
            inject: slice_f32(&ws.hc_outputs.inject, 0, rows * 4)?,
        };
        crate::prefill::idxn::refresh_flags();
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        if has_ple {
            let ple_out = ple_layer(
                &mut rec,
                &mut scratch_arena,
                cpu_pack,
                gpu_pack,
                layer_index,
                &hyper,
                chunk_ids,
                &mut ws.ple_workspace,
            )?;
            k_elem::add_rp(&mut rec, &hyper, &ple_out, &hyper)?;
        }
        let attn_in = if let Some(attn_hc) = attn_hc.as_ref() {
            hc_read(&mut rec, attn_hc, &hyper, &ws.hc_workspace, &hc_outputs, rows)?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        if let (Some(w), Some(cache)) = (qsa_w.as_ref(), cache.as_mut()) {
            qsa_layer(
                &mut rec,
                w,
                cache,
                &attn_in,
                &block_out,
                &ws.qsa_workspace,
                &ws.qmm_partials,
                rows,
            )?;
        } else if let Some(w) = gdn_w.as_ref() {
            gdn_layer(
                &mut rec,
                w,
                &attn_in,
                &block_out,
                &state,
                &ws.gdn_workspace,
                &ws.qmm_partials,
                rows,
            )?;
        }
        if attn_hc.is_some() {
            hc_write(&mut rec, &hyper, &block_out, &hc_outputs.inject, &hyper, FLAT, HIDDEN_SIZE, 4)?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        let mlp_in = if let Some(mlp_hc) = mlp_hc.as_ref() {
            hc_read(&mut rec, mlp_hc, &hyper, &ws.hc_workspace, &hc_outputs, rows)?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        moe_layer(
            &mut rec,
            &moe_w,
            &mlp_in,
            &block_out,
            &ws.moe_workspace,
            &ws.qmm_partials,
            rows,
        )?;
        if mlp_hc.is_some() {
            hc_write(&mut rec, &hyper, &block_out, &hc_outputs.inject, &hyper, FLAT, HIDDEN_SIZE, 4)?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        rec.commit_and_wait()?;
        scratch_arena.reset();
        out.extend_from_slice(&hyper.as_f32()[..rows * FLAT]);
        r0 += rows;
    }
    Ok(out)
}


/// Prefill em lote avaliando os logits de **todas** as posições (usado pelo
/// gate P3 da Emenda E1/E7 sobre todas as 156 posições, reutilizando exatamente
/// os mesmos blocos e kernels do `prefill_batched` do motor).
pub fn prefill_batched_all_logits(
    ctx: &backend::MetalContext,
    pipelines: &backend::PipelineCache,
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    ids: &[u32],
) -> Result<Vec<f32>> {
    let rows = ids.len();
    ensure!(
        (MIN_BATCH_ROWS..=PREFILL_CHUNK).contains(&rows),
        "prefill_batched_all_logits: rows={rows} fora de [{MIN_BATCH_ROWS}, {PREFILL_CHUNK}]"
    );
    const NUM_LAYERS: usize = 40;
    const FLAT: usize = HIDDEN_SIZE * 4;

    let mut arena = Arena::new(&ctx.device);
    let mut scratch_arena = Arena::new(&ctx.device);
    let mut workspace = PrefillWorkspace::new(&mut arena, rows)?;

    let embed_w = tensor(gpu_pack, "language_model.model.embed_tokens.weight")?;
    let embed_s = tensor(gpu_pack, "language_model.model.embed_tokens.scales")?;
    let embed_b = tensor(gpu_pack, "language_model.model.embed_tokens.biases")?;
    let top = TopHead::open(gpu_pack)?;
    let vocab = top.vocab();

    enum LayerAttn {
        Gdn { weights: GdnWeights, state: GdnStateGpu },
        Qsa { weights: QsaWeights, cache: k_attn::KvCacheGpu },
    }
    struct LayerEntry {
        has_ple: bool,
        attn_hc: Option<HcWeights>,
        mlp_hc: Option<HcWeights>,
        attn: LayerAttn,
        moe: MoeWeights,
    }
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for layer in 0..NUM_LAYERS {
        let has_ple = gpu_pack
            .tensor(&format!("language_model.model.layers.{layer}.ple.key_proj.weight"))
            .is_some();
        let is_qsa = gpu_pack
            .tensor(&format!("language_model.model.layers.{layer}.self_attn.q_proj.weight"))
            .is_some();
        let attn = if is_qsa {
            LayerAttn::Qsa {
                weights: QsaWeights::open(gpu_pack, layer)?,
                cache: k_attn::KvCacheGpu::new(ctx, NUM_KV_HEADS, HEAD_DIM, rows)?,
            }
        } else {
            LayerAttn::Gdn {
                weights: GdnWeights::open(gpu_pack, layer)?,
                state: GdnStateGpu::new(&mut arena)?,
            }
        };
        layers.push(LayerEntry {
            has_ple,
            attn_hc: HcWeights::try_open(gpu_pack, layer, true)?,
            mlp_hc: HcWeights::try_open(gpu_pack, layer, false)?,
            attn,
            moe: MoeWeights::open(gpu_pack, layer)?,
        });
    }

    let mut tokens = slice_f32(&workspace.tokens, 0, rows)?;
    fill_u32(&mut tokens, ids)?;
    let embedded = slice_f32(&workspace.embedded, 0, rows * HIDDEN_SIZE)?;
    let hyper = slice_f32(&workspace.hyper, 0, rows * FLAT)?;
    let block_out = slice_f32(&workspace.block_out, 0, rows * HIDDEN_SIZE)?;
    let hc_outputs = HcOutputs {
        mixed: slice_f32(&workspace.hc_outputs.mixed, 0, rows * HIDDEN_SIZE)?,
        inject: slice_f32(&workspace.hc_outputs.inject, 0, rows * 4)?,
    };

    let mut rec = Recorder::new(ctx, pipelines);
    rec.begin_step()?;
    k_elem::embed_rows(&mut rec, &embed_w, &embed_s, &embed_b, &tokens, &embedded, HIDDEN_SIZE)?;
    k_elem::tile_embed(&mut rec, &embedded, &hyper, HIDDEN_SIZE, 4)?;
    for (layer_index, layer) in layers.iter_mut().enumerate() {
        if layer.has_ple {
            let ple_out = ple_layer(
                &mut rec,
                &mut scratch_arena,
                cpu_pack,
                gpu_pack,
                layer_index,
                &hyper,
                ids,
                &mut workspace.ple_workspace,
            )?;
            k_elem::add_rp(&mut rec, &hyper, &ple_out, &hyper)?;
        }
        let attn_in = if let Some(attn_hc) = layer.attn_hc.as_ref() {
            hc_read(
                &mut rec,
                attn_hc,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        match &mut layer.attn {
            LayerAttn::Gdn { weights, state } => {
                gdn_layer(
                    &mut rec,
                    weights,
                    &attn_in,
                    &block_out,
                    state,
                    &workspace.gdn_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
            LayerAttn::Qsa { weights, cache } => {
                qsa_layer(
                    &mut rec,
                    weights,
                    cache,
                    &attn_in,
                    &block_out,
                    &workspace.qsa_workspace,
                    &workspace.qmm_partials,
                    rows,
                )?;
            }
        }
        if layer.attn_hc.is_some() {
            hc_write(&mut rec, &hyper, &block_out, &hc_outputs.inject, &hyper, FLAT, HIDDEN_SIZE, 4)?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
        let mlp_in = if let Some(mlp_hc) = layer.mlp_hc.as_ref() {
            hc_read(
                &mut rec,
                mlp_hc,
                &hyper,
                &workspace.hc_workspace,
                &hc_outputs,
                rows,
            )?;
            hc_outputs.mixed.clone()
        } else {
            hyper.clone()
        };
        moe_layer(
            &mut rec,
            &layer.moe,
            &mlp_in,
            &block_out,
            &workspace.moe_workspace,
            &workspace.qmm_partials,
            rows,
        )?;
        if layer.mlp_hc.is_some() {
            hc_write(&mut rec, &hyper, &block_out, &hc_outputs.inject, &hyper, FLAT, HIDDEN_SIZE, 4)?;
        } else {
            k_elem::add_rp(&mut rec, &hyper, &block_out, &hyper)?;
        }
    }

    // Mixer final sobre todas as `rows` posições.
    let top_mixed = slice_f32(&workspace.block_out, 0, rows * HIDDEN_SIZE)?;
    top.top_mixer(&mut rec, &hyper, &workspace.hc_workspace, &top_mixed, rows)?;
    rec.commit_and_wait()?;
    scratch_arena.reset();

    // Avalia `lm_head` em fatias de até 32 linhas (≤ 32 MiB f32 na GPU) mantendo
    // `M >= VL=13` para usar o mesmo `qmm` do prefill em lote.
    const LOGIT_SLICE: usize = 32;
    let slice_buf = arena.alloc_f32(LOGIT_SLICE * vocab)?;
    let mut all_logits = Vec::with_capacity(rows * vocab);
    let mut offset = 0usize;
    let vl = model::mlx_emu::qk::batch_limit(top.lm_head().input, top.lm_head().out);
    while offset < rows {
        let remaining = rows - offset;
        let mut take = remaining.min(LOGIT_SLICE);
        if remaining > take && remaining - take < vl {
            take = remaining - vl;
        }
        let x_slice = slice_f32(&top_mixed, offset * HIDDEN_SIZE, take * HIDDEN_SIZE)?;
        let y_slice = slice_f32(&slice_buf, 0, take * vocab)?;
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        if take >= vl {
            qmm_project(&mut rec, top.lm_head(), &x_slice, &workspace.qmm_partials, &y_slice, take)?;
        } else {
            top.logits(&mut rec, &x_slice, &y_slice, take)?;
        }
        rec.commit_and_wait()?;
        all_logits.extend_from_slice(y_slice.as_f32());
        offset += take;
    }
    Ok(all_logits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// IDXm: a ordenação paralela dos pares MoE é bit-idêntica à serial
    /// (`k_prefill_moe_sort`) em vários tamanhos de chunk, inclusive acima de
    /// 512 linhas (caminho lento do kernel serial) e com experts vazios.
    #[test]
    fn idxm_parallel_moe_sort_matches_serial() -> Result<()> {
        let ctx = match backend::MetalContext::new() {
            Ok(c) => c,
            Err(_) => return Ok(()),
        };
        let pipelines = crate::metal_engine::pipeline_cache(&ctx)?;
        for rows in [128usize, 511, 513, 1024, 1151, 2048] {
            let mut arena = Arena::new(&ctx.device);
            let ws = MoeWorkspace::new(&mut arena, rows)?;
            // Router sintético e enviesado (alguns experts vazios, alguns cheios),
            // top-8 distinto e ascendente por linha, como o `idx_asc` real.
            let mut state = 0x9e37_79b9u32 ^ rows as u32;
            let mut idx = Vec::with_capacity(rows * TOP_K);
            for _ in 0..rows {
                let mut chosen: Vec<u32> = Vec::with_capacity(TOP_K);
                while chosen.len() < TOP_K {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let e = if state % 3 == 0 { state % 16 } else { 32 + state % 200 };
                    if !chosen.contains(&e) {
                        chosen.push(e);
                    }
                }
                chosen.sort_unstable();
                idx.extend_from_slice(&chosen);
            }
            let mut idx_asc = slice_f32(&ws.idx_asc, 0, rows * TOP_K)?;
            fill_u32(&mut idx_asc, &idx)?;

            let read = |view: &BufView, n: usize| -> Vec<u32> {
                view.as_bytes()[..n * 4]
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            };
            let snapshot = || {
                (
                    read(&ws.token_indices, rows * TOP_K),
                    read(&ws.expert_indices, rows * TOP_K),
                    read(&ws.sorted_pos, rows * TOP_K),
                    read(&ws.offsets, NUM_EXPERTS),
                    read(&ws.counts, NUM_EXPERTS),
                )
            };
            let mut rec = backend::Recorder::new(&ctx, &pipelines);
            rec.begin_step()?;
            sort_moe_pairs_serial(&mut rec, &ws, rows)?;
            rec.commit_and_wait()?;
            let serial = snapshot();
            for view in [&ws.token_indices, &ws.expert_indices, &ws.sorted_pos, &ws.offsets, &ws.counts] {
                view.clone().as_bytes_mut().fill(0xAB);
            }
            rec.begin_step()?;
            sort_moe_pairs(&mut rec, &ws, rows)?;
            rec.commit_and_wait()?;
            let parallel = snapshot();
            assert_eq!(parallel, serial, "ordenação MoE paralela divergiu em rows={rows}");
        }
        Ok(())
    }

    #[test]
    fn constants_match_the_mlx_dispatch_contract() {
        // V17: 512 -> 1024. Só o tamanho do chunk muda; o contrato do dispatch
        // (num_experts, top_k, min_batch_rows) continua o da V12.
        assert_eq!(PREFILL_CHUNK, 1024);
        assert_eq!(NUM_EXPERTS, 256);
        assert_eq!(TOP_K, 8);
        assert_eq!(MIN_BATCH_ROWS, 128);
        assert_eq!(MIN_BATCH_ROWS * TOP_K / NUM_EXPERTS, 4);
    }

    #[test]
    fn source_contains_all_prefill_kernels() {
        for name in [
            KERNEL_MOE_SORT,
            KERNEL_MOE_COUNT,
            KERNEL_MOE_OFFSETS,
            KERNEL_MOE_SCATTER,
            KERNEL_MOE_COMBINE,
            KERNEL_DENSE_STEEL,
            KERNEL_DENSE_NARROW_SPLITK,
            KERNEL_HC_GATE_MEAN,
            KERNEL_QMM_Q4,
            KERNEL_QMM_Q8,
            KERNEL_QMM_SPLITK_Q4,
            KERNEL_QMM_SPLITK_Q8,
            KERNEL_GATHER_Q4,
            KERNEL_GATHER_Q8,
            KERNEL_GATHER_DUAL_Q4,
            KERNEL_GATHER_DUAL_Q8,
            KERNEL_IDXN_MOE_TILES,
            KERNEL_IDXN_GATHER_DUAL_V1_Q4,
            KERNEL_IDXN_GATHER_DUAL_V1_Q8,
            KERNEL_IDXN_GATHER_V1_Q4,
            KERNEL_IDXN_GATHER_V1_Q8,
            KERNEL_IDXN_QMM_V1_Q4,
            KERNEL_IDXN_QMM_V1_Q8,
            KERNEL_IDXN_DENSE_PART,
            KERNEL_IDXN_DENSE_SUM,
            KERNEL_IDXN_HC_UP_MEAN,
            KERNEL_IDXN_ATTENTION_GQA8X,
            KERNEL_IDXN_ATTENTION_GQA8D,
            KERNEL_IDXN_GDN_SCAN,
            KERNEL_IDXN_GDN_CONV_ROWS,
            KERNEL_IDXN_GDN_CONV_STATE,
            KERNEL_ATTENTION,
            KERNEL_ATTENTION_GQA8,
        ] {
            assert!(KERNEL_SOURCE.contains(name), "kernel {name} ausente");
        }
        assert!(KERNEL_SOURCE.contains("PREFILL_BF16_MIN"));
        assert!(!KERNEL_SOURCE.contains("atomic_"));
    }
}
