pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = weight.len();
    let mut ss = 0.0f32;
    for i in 0..n {
        ss += x[i] * x[i];
    }
    let inv = 1.0f32 / ((ss / n as f32) + eps).sqrt();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
    out
}

/// y = W*x where W is [out_dim, in_dim] row-major f32
pub fn matvec_f32(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let mut acc = 0.0f32;
        let row = &w[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    y
}

pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bestv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bestv {
            bestv = v;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rmsnorm_basic() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let w = vec![1.0, 1.0, 1.0, 1.0];
        let y = rmsnorm(&x, &w, 1e-6);
        // rms = sqrt((1+4+9+16)/4)=sqrt(7.5)
        let rms = (7.5f32).sqrt();
        assert!((y[0] - 1.0 / rms).abs() < 1e-5);
    }
    #[test]
    fn matvec_basic() {
        let w = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let x = vec![1.0, 1.0, 1.0];
        let y = matvec_f32(&w, &x, 2, 3);
        assert_eq!(y, vec![6.0, 15.0]);
    }
}

pub fn silu(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = x.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum == 0.0 {
        return vec![1.0 / x.len() as f32; x.len()];
    }
    for v in &mut exps {
        *v /= sum;
    }
    exps
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests2 {
    use super::*;
    #[test]
    fn silu_zero() {
        let mut x = vec![0.0, 1.0];
        silu(&mut x);
        assert!((x[0]).abs() < 1e-6);
        assert!(x[1] > 0.7 && x[1] < 0.8);
    }
    #[test]
    fn softmax_sums_one() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        let s: f32 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
        assert!(p[2] > p[1] && p[1] > p[0]);
    }
}

/// Grouped RMSNorm: split last dim into groups of group_size, rmsnorm each group (no weight),
/// then multiply by full-width weight.
pub fn grouped_rmsnorm(x: &[f32], weight: &[f32], group_size: usize, eps: f32) -> Vec<f32> {
    let n = x.len();
    assert_eq!(n, weight.len());
    assert_eq!(n % group_size, 0);
    let mut out = vec![0.0f32; n];
    let groups = n / group_size;
    for g in 0..groups {
        let base = g * group_size;
        let mut ss = 0.0f32;
        for i in 0..group_size {
            let v = x[base + i];
            ss += v * v;
        }
        let inv = 1.0f32 / ((ss / group_size as f32) + eps).sqrt();
        for i in 0..group_size {
            out[base + i] = x[base + i] * inv * weight[base + i];
        }
    }
    out
}

#[cfg(test)]
mod tests_grouped {
    use super::*;
    #[test]
    fn grouped_rmsnorm_two_groups() {
        let x = vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0];
        let w = vec![1.0; 6];
        let y = grouped_rmsnorm(&x, &w, 3, 1e-6);
        // each group normalized independently
        let y0 = &y[0..3];
        let y1 = &y[3..6];
        // second is scaled version of first => same normalized result
        for i in 0..3 {
            assert!((y0[i] - y1[i]).abs() < 1e-5);
        }
    }
}
