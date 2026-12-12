use super::dequant::Linear64;
use super::ops::{sigmoid, silu, softmax};
use anyhow::{ensure, Context, Result};
use loader::Pack;

pub const EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
const HIDDEN: usize = 2048;
const INTERMEDIATE: usize = 512;

pub struct Moe64<'a> {
    pack: &'a Pack,
    router: Linear64<'a>,
    shared_gate: Linear64<'a>,
    shared_up: Linear64<'a>,
    shared_down: Linear64<'a>,
    shared_switch: Linear64<'a>,
    gate_base: String,
    up_base: String,
    down_base: String,
}

impl<'a> Moe64<'a> {
    pub fn load(pack: &'a Pack, layer: usize) -> Result<Self> {
        let base = format!("language_model.model.layers.{layer}.mlp");
        let router = Linear64::new(pack, &format!("{base}.gate"), 64)?;
        let shared_gate = Linear64::new(pack, &format!("{base}.shared_expert.gate_proj"), 64)?;
        let shared_up = Linear64::new(pack, &format!("{base}.shared_expert.up_proj"), 64)?;
        let shared_down = Linear64::new(pack, &format!("{base}.shared_expert.down_proj"), 64)?;
        let shared_switch = Linear64::new(pack, &format!("{base}.shared_expert_gate"), 64)?;
        ensure!(
            router.dims() == (EXPERTS, HIDDEN, 8),
            "invalid MoE router shape"
        );
        for (name, linear) in [("gate", &shared_gate), ("up", &shared_up)] {
            ensure!(
                linear.dims() == (INTERMEDIATE, HIDDEN, 8),
                "invalid shared {name} shape"
            );
        }
        ensure!(
            shared_down.dims() == (HIDDEN, INTERMEDIATE, 8),
            "invalid shared down shape"
        );
        ensure!(
            shared_switch.dims() == (1, HIDDEN, 8),
            "invalid shared switch shape"
        );
        let gate_base = format!("{base}.switch_mlp.gate_proj");
        let up_base = format!("{base}.switch_mlp.up_proj");
        let down_base = format!("{base}.switch_mlp.down_proj");
        ensure!(
            Linear64::expert(pack, &gate_base, 0)?.dims() == (INTERMEDIATE, HIDDEN, 4),
            "invalid expert gate shape"
        );
        ensure!(
            Linear64::expert(pack, &up_base, 0)?.dims() == (INTERMEDIATE, HIDDEN, 4),
            "invalid expert up shape"
        );
        ensure!(
            Linear64::expert(pack, &down_base, 0)?.dims() == (HIDDEN, INTERMEDIATE, 4),
            "invalid expert down shape"
        );
        Ok(Self {
            pack,
            router,
            shared_gate,
            shared_up,
            shared_down,
            shared_switch,
            gate_base,
            up_base,
            down_base,
        })
    }

    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>> {
        ensure!(x.len() == HIDDEN, "MoE input must have {HIDDEN} values");
        let probabilities = softmax(&self.router.forward(x)?)?;
        let selected = select_top8(&probabilities);
        let mass = selected
            .iter()
            .map(|&expert| probabilities[expert])
            .sum::<f64>();
        ensure!(
            mass.is_finite() && mass > 0.0,
            "invalid top-8 probability mass"
        );
        let mut output = vec![0.0; HIDDEN];
        for expert in selected {
            let weight = probabilities[expert] / mass;
            let values = self.expert(expert, x)?;
            for (out, value) in output.iter_mut().zip(values) {
                *out += weight * value;
            }
        }
        let gate = self.shared_gate.forward(x)?;
        let up = self.shared_up.forward(x)?;
        let hidden: Vec<f64> = gate.into_iter().zip(up).map(|(g, u)| silu(g) * u).collect();
        let shared = self.shared_down.forward(&hidden)?;
        let switch = sigmoid(self.shared_switch.forward(x)?[0]);
        for (out, value) in output.iter_mut().zip(shared) {
            *out += switch * value;
        }
        Ok(output)
    }

    fn expert(&self, expert: usize, x: &[f64]) -> Result<Vec<f64>> {
        let gate = Linear64::expert(self.pack, &self.gate_base, expert)
            .with_context(|| format!("oracle expert {expert} gate"))?
            .forward(x)?;
        let up = Linear64::expert(self.pack, &self.up_base, expert)
            .with_context(|| format!("oracle expert {expert} up"))?
            .forward(x)?;
        let hidden: Vec<f64> = gate.into_iter().zip(up).map(|(g, u)| silu(g) * u).collect();
        Linear64::expert(self.pack, &self.down_base, expert)
            .with_context(|| format!("oracle expert {expert} down"))?
            .forward(&hidden)
    }
}

/// Same deterministic ascending (probability, index) selected slice as model40.
fn select_top8(probabilities: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    order.sort_by(|&a, &b| {
        probabilities[a]
            .total_cmp(&probabilities[b])
            .then_with(|| a.cmp(&b))
    });
    order[probabilities.len() - TOP_K..].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn top8_is_deterministic_at_ties() {
        let p = vec![1.0 / EXPERTS as f64; EXPERTS];
        assert_eq!(
            select_top8(&p),
            (EXPERTS - TOP_K..EXPERTS).collect::<Vec<_>>()
        );
    }
}
