use crate::ops::softmax;

/// Select top-k experts from gate logits. Returns (indices, weights).
pub fn topk_gate(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .expect("gate logit is finite")
    });
    idx.truncate(k);
    let selected: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
    let w = softmax(&selected);
    (idx, w)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topk_basic() {
        let logits = vec![0.1, 5.0, 2.0, 9.0];
        let (idx, w) = topk_gate(&logits, 2);
        assert_eq!(idx[0], 3);
        assert_eq!(idx[1], 1);
        let s: f32 = w.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
    }
}
