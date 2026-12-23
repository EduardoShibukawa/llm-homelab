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
//!
//! Slice R4 (movimento mecânico): o módulo foi dividido em submódulos —
//! `config` (estratégias de chunk/pipe/lane/path), `workspace` (buffers de
//! arena), `weights` (pesos abertos no pack), `ops` (dispatches de kernels)
//! e `pipeline` (camadas completas). A API pública `crate::prefill::*` é
//! preservada 100% pelos `pub use` abaixo.

mod config;
mod ops;
mod pipeline;
mod weights;
mod workspace;

pub use config::*;
pub use ops::*;
pub use pipeline::*;
pub use weights::*;
pub use workspace::*;

use anyhow::{Context, Result, anyhow, ensure};

use backend::{DispatchShape, PipelineKey, Recorder};
use loader::Pack;
use objc2_metal::MTLSize;

use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_STATE_LEN, GDN_HEAD_DIM, GDN_KEY_DIM, GDN_KEY_HEADS, GDN_REC_STATE_LEN,
    GDN_VALUE_DIM, GDN_VALUE_HEADS,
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
    include_str!("../../kernels/k_prefill_attn.metal"),
    "\n",
    include_str!("../../kernels/k_prefill_idxn.metal"),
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
    pub enum GdnScanStrategy {
        Off,
        L4,
        L8,
        L16,
    }
    impl GdnScanStrategy {
        pub fn lpc(self) -> Option<u32> {
            match self {
                Self::Off => None,
                Self::L4 => Some(4),
                Self::L8 => Some(8),
                Self::L16 => Some(16),
            }
        }
        pub fn from_env() -> Self {
            match crate::config::idxr_gdn_scan().as_deref().map(str::trim) {
                Some("0") => Self::Off,
                Some("l8") => Self::L8,
                Some("l4") => Self::L4,
                _ => Self::L16,
            }
        }
        pub fn as_str(self) -> &'static str {
            match self {
                Self::Off => "off",
                Self::L4 => "l4",
                Self::L8 => "l8",
                Self::L16 => "l16",
            }
        }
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
        CHUNK_GPU
            .lock()
            .map(|mut log| std::mem::take(&mut *log))
            .unwrap_or_default()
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
                    let e = if state % 3 == 0 {
                        state % 16
                    } else {
                        32 + state % 200
                    };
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
            for view in [
                &ws.token_indices,
                &ws.expert_indices,
                &ws.sorted_pos,
                &ws.offsets,
                &ws.counts,
            ] {
                view.clone().as_bytes_mut().fill(0xAB);
            }
            rec.begin_step()?;
            sort_moe_pairs(&mut rec, &ws, rows)?;
            rec.commit_and_wait()?;
            let parallel = snapshot();
            assert_eq!(
                parallel, serial,
                "ordenação MoE paralela divergiu em rows={rows}"
            );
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
