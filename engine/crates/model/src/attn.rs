use crate::ops::softmax;

/// Single-head scaled dot-product attention for one query against kv_len keys.
/// q: [head_dim], k: [kv_len, head_dim], v: [kv_len, head_dim]
pub fn sdpa_one(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let mut scores = Vec::with_capacity(kv_len);
    for t in 0..kv_len {
        let mut dot = 0.0f32;
        let base = t * head_dim;
        for i in 0..head_dim {
            dot += q[i] * k[base + i];
        }
        scores.push(dot * scale);
    }
    let w = softmax(&scores);
    let mut out = vec![0.0f32; head_dim];
    for t in 0..kv_len {
        let base = t * head_dim;
        for i in 0..head_dim {
            out[i] += w[t] * v[base + i];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sdpa_identity() {
        // q matches first key
        let q = vec![1.0, 0.0];
        let k = vec![1.0, 0.0, 0.0, 1.0];
        let v = vec![10.0, 0.0, 0.0, 10.0];
        let out = sdpa_one(&q, &k, &v, 2, 2, 1.0);
        assert!(out[0] > 7.0); // softmax([1,0]) ~= [0.731,0.269]
        assert!(out[1] < 3.0);
    }
}
