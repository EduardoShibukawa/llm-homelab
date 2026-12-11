use crate::sampler::{SamplerConfig, sample};
use anyhow::Result;

pub trait ForwardOne {
    fn vocab_size(&self) -> usize;
    fn forward_logits(&mut self, token_id: usize) -> Result<Vec<f32>>;
}

#[derive(Debug, Clone)]
pub struct GenConfig {
    pub max_new_tokens: usize,
    pub eos_token_id: Option<usize>,
    pub sampler: SamplerConfig,
}

pub fn greedy_generate<M: ForwardOne>(
    model: &mut M,
    prompt: &[usize],
    cfg: &GenConfig,
) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    let mut last_logits = None;
    for &tok in prompt {
        last_logits = Some(model.forward_logits(tok)?);
    }
    let mut logits = last_logits.unwrap_or_else(|| vec![0.0; model.vocab_size()]);
    for _ in 0..cfg.max_new_tokens {
        let next = sample(&logits, &cfg.sampler);
        out.push(next);
        if Some(next) == cfg.eos_token_id {
            break;
        }
        logits = model.forward_logits(next)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    struct FakeModel;
    impl ForwardOne for FakeModel {
        fn vocab_size(&self) -> usize {
            4
        }
        fn forward_logits(&mut self, token_id: usize) -> Result<Vec<f32>> {
            // always prefers token 2 unless input was 2 then eos 3
            if token_id == 2 {
                Ok(vec![0.0, 0.0, 0.0, 5.0])
            } else {
                Ok(vec![0.0, 0.1, 5.0, 0.0])
            }
        }
    }
    #[test]
    fn generates_until_eos() {
        let mut m = FakeModel;
        let cfg = GenConfig {
            max_new_tokens: 10,
            eos_token_id: Some(3),
            sampler: SamplerConfig::default(),
        };
        let out = greedy_generate(&mut m, &[1], &cfg).unwrap();
        assert_eq!(out, vec![2, 3]);
    }
}
