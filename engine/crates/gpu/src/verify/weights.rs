//! V14 verify — views dos pesos do pack usados pelo verify.
//!
//! - **Camada:** strategies (verify); só lê `GpuPack` (zero cópia).
//! - **Responsabilidade:** `Verify{Hc,Gdn,Qsa,Ple,Moe}Weights::open`.
//! - **Quem pode depender:** só `verify::state` (itens `pub(super)`).
//! - **Paridade:** `tests/v14_verify.rs`, `tests/idxj_verify_identity.rs`.

use anyhow::{Context, Result};
use model::moe_block::MOE_GROUP_SIZE;

use crate::k_gather::GatherMat;
use crate::k_qmv::Qmat;
use crate::pack::{GpuPack, GpuTensor};

// ------------------------------------------------------------ weight views

pub(crate) struct VerifyHcWeights {
    pub(crate) norm: GpuTensor,
    pub(crate) down: GpuTensor,
    pub(crate) up: GpuTensor,
    pub(crate) inject: Option<GpuTensor>,
}

impl VerifyHcWeights {
    pub(crate) fn open(pack: &GpuPack, base: &str, with_inject: bool) -> Result<Self> {
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{base}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing tensor {name}"))
        };
        Ok(Self {
            norm: get("hc_norm.weight")?,
            down: get("input_mix_weight_down.weight")?,
            up: get("input_mix_weight_up.weight")?,
            inject: if with_inject {
                Some(get("block_inject_weight.weight")?)
            } else {
                None
            },
        })
    }
}

pub(crate) struct VerifyGdnWeights {
    pub(crate) in_proj_qkv: Qmat,
    pub(crate) in_proj_z: Qmat,
    pub(crate) in_proj_b: Qmat,
    pub(crate) in_proj_a: Qmat,
    pub(crate) out_proj: Qmat,
    pub(crate) conv_weight: GpuTensor,
    pub(crate) a_log: GpuTensor,
    pub(crate) dt_bias: GpuTensor,
    pub(crate) norm_weight: GpuTensor,
}

impl VerifyGdnWeights {
    pub(crate) fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.linear_attn");
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{prefix}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing GDN tensor {name}"))
        };
        Ok(Self {
            in_proj_qkv: Qmat::open(pack, &format!("{prefix}.in_proj_qkv"), MOE_GROUP_SIZE)?,
            in_proj_z: Qmat::open(pack, &format!("{prefix}.in_proj_z"), MOE_GROUP_SIZE)?,
            in_proj_b: Qmat::open(pack, &format!("{prefix}.in_proj_b"), MOE_GROUP_SIZE)?,
            in_proj_a: Qmat::open(pack, &format!("{prefix}.in_proj_a"), MOE_GROUP_SIZE)?,
            out_proj: Qmat::open(pack, &format!("{prefix}.out_proj"), MOE_GROUP_SIZE)?,
            conv_weight: get("conv1d.weight")?,
            a_log: get("A_log")?,
            dt_bias: get("dt_bias")?,
            norm_weight: get("norm.weight")?,
        })
    }
}

pub(crate) struct VerifyQsaWeights {
    pub(crate) q_proj: Qmat,
    pub(crate) k_proj: Qmat,
    pub(crate) v_proj: Qmat,
    pub(crate) o_proj: Qmat,
    pub(crate) q_norm: GpuTensor,
    pub(crate) k_norm: GpuTensor,
}

impl VerifyQsaWeights {
    pub(crate) fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.self_attn");
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{prefix}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing QSA tensor {name}"))
        };
        Ok(Self {
            q_proj: Qmat::open(pack, &format!("{prefix}.q_proj"), MOE_GROUP_SIZE)?,
            k_proj: Qmat::open(pack, &format!("{prefix}.k_proj"), MOE_GROUP_SIZE)?,
            v_proj: Qmat::open(pack, &format!("{prefix}.v_proj"), MOE_GROUP_SIZE)?,
            o_proj: Qmat::open(pack, &format!("{prefix}.o_proj"), MOE_GROUP_SIZE)?,
            q_norm: get("q_norm.weight")?,
            k_norm: get("k_norm.weight")?,
        })
    }
}

pub(crate) struct VerifyPleWeights {
    pub(crate) key_proj: GpuTensor,
    pub(crate) value_proj: GpuTensor,
    pub(crate) norm_key: GpuTensor,
    pub(crate) norm_query: GpuTensor,
    pub(crate) norm_conv: GpuTensor,
    pub(crate) conv_weight: GpuTensor,
}

impl VerifyPleWeights {
    pub(crate) fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.ple");
        let get = |suffix: &str| -> Result<GpuTensor> {
            let name = format!("{base}.{suffix}");
            pack.tensor(&name)
                .cloned()
                .with_context(|| format!("verify: missing PLE tensor {name}"))
        };
        Ok(Self {
            key_proj: get("key_proj.weight")?,
            value_proj: get("value_proj.weight")?,
            norm_key: get("norm_key.weight")?,
            norm_query: get("norm_query.weight")?,
            norm_conv: get("norm_conv.weight")?,
            conv_weight: get("conv_weight")?,
        })
    }
}

pub(crate) struct VerifyMoeWeights {
    pub(crate) router: Qmat,
    pub(crate) shared_gate: Qmat,
    pub(crate) shared_up: Qmat,
    pub(crate) shared_down: Qmat,
    pub(crate) shared_switch: Qmat,
    pub(crate) expert_gate: GatherMat,
    pub(crate) expert_up: GatherMat,
    pub(crate) expert_down: GatherMat,
}

impl VerifyMoeWeights {
    pub(crate) fn open(pack: &GpuPack, layer: usize) -> Result<Self> {
        let prefix = format!("language_model.model.layers.{layer}.mlp");
        let (expert_gate, expert_up) = if pack
            .tensor(&format!("{prefix}.switch_mlp.gate_proj.weight"))
            .is_some()
        {
            (
                GatherMat::open(
                    pack,
                    &format!("{prefix}.switch_mlp.gate_proj"),
                    MOE_GROUP_SIZE,
                )?,
                GatherMat::open(
                    pack,
                    &format!("{prefix}.switch_mlp.up_proj"),
                    MOE_GROUP_SIZE,
                )?,
            )
        } else {
            let fused = GatherMat::open(
                pack,
                &format!("{prefix}.experts.gate_up_proj"),
                MOE_GROUP_SIZE,
            )
            .with_context(|| format!("{prefix}: HF fused experts.gate_up_proj"))?;
            fused
                .split_gate_up()
                .with_context(|| format!("{prefix}: split gate_up_proj"))?
        };
        let expert_down = if pack
            .tensor(&format!("{prefix}.switch_mlp.down_proj.weight"))
            .is_some()
        {
            GatherMat::open(
                pack,
                &format!("{prefix}.switch_mlp.down_proj"),
                MOE_GROUP_SIZE,
            )?
        } else {
            GatherMat::open(pack, &format!("{prefix}.experts.down_proj"), MOE_GROUP_SIZE)?
        };
        Ok(Self {
            router: Qmat::open(pack, &format!("{prefix}.gate"), MOE_GROUP_SIZE)?,
            shared_gate: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert.gate_proj"),
                MOE_GROUP_SIZE,
            )?,
            shared_up: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert.up_proj"),
                MOE_GROUP_SIZE,
            )?,
            shared_down: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert.down_proj"),
                MOE_GROUP_SIZE,
            )?,
            shared_switch: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert_gate"),
                MOE_GROUP_SIZE,
            )?,
            expert_gate,
            expert_up,
            expert_down,
        })
    }
}
