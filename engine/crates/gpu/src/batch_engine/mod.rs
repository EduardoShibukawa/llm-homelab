//! Full 40-layer row-batched continuous batching engine (`B ∈ {2, 3, 4}`).
//!
//! Shares a single zero-copy read of the quantized model weights across all
//! active agent slots per decode step by combining:
//! - `verify`'s wide quantized projections (`qmv_wide`), fused HC read, and
//!   deduplicated MoE (`moe_uniq_table` + `KERNEL_MOE_GATE_UP_SWIGLU` +
//!   `KERNEL_MOE_DOWN` + `KERNEL_MOE_COMBINE`).
//! - `batch_slots`'s slot-indexed stateful Metal kernels (`gdn_conv1d`,
//!   `gdn_recurrence`, `ple_conv1d`, `kv_append`, `sdpa_vector`).
//!
//! Single-user `MetalEngine` / `SpecMetalEngine` paths are completely untouched.
//!
//! Slice R5 (movimento mecânico): o módulo foi dividido em submódulos —
//! `pool` (`BatchSlotPool`, `SlotStateSnapshot`, `PagedKvPoolState`,
//! `BatchWorkspace`) e `engine` (`BatchEngine`). A API pública
//! `crate::batch_engine::*` é preservada 100% pelos `pub use` abaixo.

mod engine;
mod pool;

pub use engine::*;
pub use pool::*;

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_STATE_LEN, GDN_HIDDEN, GDN_KEY_DIM, GDN_REC_STATE_LEN, GDN_VALUE_DIM,
    GDN_VALUE_HEADS,
};
use model::moe_block::{
    HIDDEN as MOE_HIDDEN, INTERMEDIATE as MOE_INTERMEDIATE, NUM_EXPERTS, TOP_K,
};
use model::ple::{PLE_CONTEXT_LEN, PLE_EMBED_DIM, PLE_FLAT, PLE_HIDDEN, PLE_STREAMS};
use model::qsa::{HEAD_DIM as QSA_HEAD_DIM, NUM_HEADS as QSA_HEADS, NUM_KV_HEADS as QSA_KV_HEADS};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLSize};

use crate::arena::{Arena, BufView};
use crate::batch_slots::{self, PLE_CONV_BUFFER_LEN};
use crate::blk_gdn::{self, GDN_RMS_EPS};
use crate::blk_hc::{self, HC_STREAMS};
use crate::blk_ple;
use crate::blk_top::{self, ArgmaxScratch, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE, MIXER_BASE};
use crate::k_attn::{self, QSA_ROTARY_DIM};
use crate::k_elem;
use crate::k_gdn;
use crate::k_qmv::Qmat;
use crate::metal_engine::PrefixSnapshot;
use crate::pack::{GpuPack, GpuTensor};
use crate::verify::kernels::{
    KERNEL_GDN_NORM_GATE, KERNEL_MOE_COMBINE, KERNEL_SHARED_GATE_UP_M2, KERNEL_SHARED_GATE_UP_M3,
    KERNEL_SHARED_GATE_UP_M4, batch_combined_kernel_source, dispatch_dense_gemv_bn1,
    dispatch_hc_read, dispatch_qmv_wide,
};
use crate::verify::weights::{
    VerifyGdnWeights, VerifyHcWeights, VerifyMoeWeights, VerifyPleWeights, VerifyQsaWeights,
};

pub const MIN_BATCH_DECODE_ROWS: usize = 2;
pub const MAX_BATCH_DECODE_ROWS: usize = 16;
const DECODER_FLAT_HIDDEN: usize = HC_STREAMS * GDN_HIDDEN;
const RMS_NORM_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 1e7;
