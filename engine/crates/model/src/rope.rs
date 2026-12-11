/// Minimal RoPE for one position. q/k layout: [heads, head_dim] flattened.
pub fn apply_rope(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    partial_factor: f32,
) {
    let rotary_dim = ((head_dim as f32 * partial_factor) as usize / 2) * 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        let mut i = 0;
        while i + 1 < rotary_dim {
            let half = rotary_dim / 2;
            let pair = i / 2;
            let freq = 1.0f32 / theta.powf((2 * pair) as f32 / rotary_dim as f32);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let i0 = base + pair;
            let i1 = base + pair + half;
            let x0 = x[i0];
            let x1 = x[i1];
            x[i0] = x0 * c - x1 * s;
            x[i1] = x0 * s + x1 * c;
            i += 2;
        }
        // remaining dims untouched
        let _ = base;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rope_pos0_identity() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let orig = x.clone();
        apply_rope(&mut x, 1, 4, 0, 10000.0, 1.0);
        for (a, b) in x.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    #[test]
    fn rope_changes_values() {
        let mut x = vec![1.0, 0.0, 0.0, 1.0];
        let orig = x.clone();
        apply_rope(&mut x, 1, 4, 5, 10000.0, 1.0);
        assert!(x.iter().zip(orig.iter()).any(|(a, b)| (a - b).abs() > 1e-4));
    }
}
