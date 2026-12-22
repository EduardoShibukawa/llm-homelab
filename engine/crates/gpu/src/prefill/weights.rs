//! Pesos quantizados abertos no pack no-copy (GDN, QSA, MoE, HC).

use super::*;

// ------------------------------------------------------------------ pesos

/// Pesos quantizados de uma camada GDN, abertos no pack no-copy.
pub struct GdnWeights {
    pub(super) in_proj_qkv: Qmat,
    pub(super) in_proj_z: Qmat,
    pub(super) in_proj_b: Qmat,
    pub(super) in_proj_a: Qmat,
    pub(super) out_proj: Qmat,
    pub(super) conv_weight: GpuTensor,
    pub(super) a_log: GpuTensor,
    pub(super) dt_bias: GpuTensor,
    pub(super) norm_weight: GpuTensor,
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
    pub(super) q_proj: Qmat,
    pub(super) k_proj: Qmat,
    pub(super) v_proj: Qmat,
    pub(super) o_proj: Qmat,
    pub(super) q_norm: GpuTensor,
    pub(super) k_norm: GpuTensor,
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
    pub(super) router: Qmat,
    pub(super) shared_gate: Qmat,
    pub(super) shared_up: Qmat,
    pub(super) shared_down: Qmat,
    pub(super) shared_switch: Qmat,
    pub(super) expert_gate: GatherMat,
    pub(super) expert_up: GatherMat,
    pub(super) expert_down: GatherMat,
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
            shared_up: Qmat::open(pack, &format!("{prefix}.shared_expert.up_proj"), GROUP_SIZE)?,
            shared_down: Qmat::open(
                pack,
                &format!("{prefix}.shared_expert.down_proj"),
                GROUP_SIZE,
            )?,
            shared_switch: Qmat::open(pack, &format!("{prefix}.shared_expert_gate"), GROUP_SIZE)?,
            expert_gate: if pack
                .tensor(&format!("{prefix}.switch_mlp.gate_proj.weight"))
                .is_some()
            {
                GatherMat::open(pack, &format!("{prefix}.switch_mlp.gate_proj"), GROUP_SIZE)?
            } else {
                let fused =
                    GatherMat::open(pack, &format!("{prefix}.experts.gate_up_proj"), GROUP_SIZE)?;
                fused.split_gate_up()?.0
            },
            expert_up: if pack
                .tensor(&format!("{prefix}.switch_mlp.up_proj.weight"))
                .is_some()
            {
                GatherMat::open(pack, &format!("{prefix}.switch_mlp.up_proj"), GROUP_SIZE)?
            } else {
                let fused =
                    GatherMat::open(pack, &format!("{prefix}.experts.gate_up_proj"), GROUP_SIZE)?;
                fused.split_gate_up()?.1
            },
            expert_down: if pack
                .tensor(&format!("{prefix}.switch_mlp.down_proj.weight"))
                .is_some()
            {
                GatherMat::open(pack, &format!("{prefix}.switch_mlp.down_proj"), GROUP_SIZE)?
            } else {
                GatherMat::open(pack, &format!("{prefix}.experts.down_proj"), GROUP_SIZE)?
            },
        })
    }
}

pub(super) fn tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("prefill: tensor {name} ausente"))
}

/// Pesos de uma hiper-conexão usados pelo prefill em lote.
#[derive(Clone)]
pub struct HcWeights {
    pub(super) norm: GpuTensor,
    pub(super) down: GpuTensor,
    pub(super) up: GpuTensor,
    pub(super) inject: GpuTensor,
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
