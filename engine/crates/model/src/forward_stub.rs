use crate::ops::{argmax, matvec_f32, rmsnorm};

/// Minimal synthetic forward: embed lookup -> rmsnorm -> lm_head projection -> logits.
/// This proves the pipeline shape; real weights come from pack loader.
pub struct TinyModel {
    pub hidden: usize,
    pub vocab: usize,
    pub embed: Vec<f32>,   // [vocab, hidden]
    pub norm_w: Vec<f32>,  // [hidden]
    pub lm_head: Vec<f32>, // [vocab, hidden]
    pub eps: f32,
}

impl TinyModel {
    pub fn forward_one(&self, token_id: usize) -> Vec<f32> {
        let h = self.embed[token_id * self.hidden..(token_id + 1) * self.hidden].to_vec();
        let n = rmsnorm(&h, &self.norm_w, self.eps);
        matvec_f32(&self.lm_head, &n, self.vocab, self.hidden)
    }
    pub fn greedy_next(&self, token_id: usize) -> usize {
        let logits = self.forward_one(token_id);
        argmax(&logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiny_forward_pipeline() {
        // vocab=4, hidden=3
        let model = TinyModel {
            hidden: 3,
            vocab: 4,
            embed: vec![
                1.0, 0.0, 0.0, // tok0
                0.0, 1.0, 0.0, // tok1
                0.0, 0.0, 1.0, // tok2
                1.0, 1.0, 1.0, // tok3
            ],
            norm_w: vec![1.0, 1.0, 1.0],
            lm_head: vec![
                1.0, 0.0, 0.0, // prefers tok0 direction
                0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            ],
            eps: 1e-6,
        };
        let logits = model.forward_one(0);
        assert_eq!(logits.len(), 4);
        let next = model.greedy_next(0);
        assert_eq!(next, 0);
        let next2 = model.greedy_next(2);
        assert_eq!(next2, 2);
    }
}
