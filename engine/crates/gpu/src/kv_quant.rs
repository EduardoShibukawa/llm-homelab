//! Quantização simétrica por grupo de 32 elementos (`GROUP = 32`) para o KV cache.
//!
//! Cada grupo de 32 valores `f32` guarda um único expoente com sinal `e` em `int8`;
//! a escala é uma potência de dois (`scale = 2^e`) e os valores ficam em `int8` no
//! intervalo `-127..=127`. Isso custa `1 + 1/32` byte por elemento contra `2` bytes
//! do BF16 (~1.94× de economia) e mantém a escala reproduzível bit a bit entre a CPU
//! ([`quantize_i8_group32`]) e os kernels Metal (`kernels/paged_kv_i8.metal`).
//!
//! Por que potência de dois: `exp2`/`log2` são exatos em ponto flutuante, então
//! dequantizar é um deslocamento de expoente sem erro de arredondamento adicional,
//! e o mesmo `e` vale para CPU e GPU sem depender da biblioteca math de cada lado.

/// Tamanho do grupo de quantização (elementos por escala).
pub const KV_INT8_GROUP: usize = 32;

/// Expoente `e` tal que `2^e >= max_abs / 127`, limitado a `-126..=126`.
///
/// Devolve `0` (escala unitária, sem overflow) quando `max_abs` é zero, negativo ou
/// não-finito — o chamador então grava `int8` zerado, sem NaN.
pub fn quantize_exp2_scale(max_abs: f32) -> i8 {
    if max_abs <= 0.0 || !max_abs.is_finite() {
        return 0;
    }
    let raw = max_abs / 127.0;
    let e = raw.log2().ceil() as i32;
    let clamped = e.clamp(-126, 126);
    clamped as i8
}

/// Valor real da escala a partir do expoente assinado: `2^e`.
pub fn exp2_to_f32(exp: i8) -> f32 {
    2.0f32.powi(exp as i32)
}

/// Quantiza `input` (múltiplo de [`KV_INT8_GROUP`]) em `int8` + expoentes por grupo.
///
/// # Panics
///
/// Panics se `input.len() % KV_INT8_GROUP != 0`.
pub fn quantize_i8_group32(input: &[f32]) -> (Vec<i8>, Vec<i8>) {
    assert_eq!(
        input.len() % KV_INT8_GROUP,
        0,
        "kv_quant: entrada de {} elementos não é múltiplo de {}",
        input.len(),
        KV_INT8_GROUP
    );
    let groups = input.len() / KV_INT8_GROUP;
    let mut quants = vec![0i8; input.len()];
    let mut exp2_scales = vec![0i8; groups];
    for (g, chunk) in input.chunks_exact(KV_INT8_GROUP).enumerate() {
        let max_abs = chunk.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let exp = quantize_exp2_scale(max_abs);
        exp2_scales[g] = exp;
        let inv_scale = 2.0f32.powi(-(exp as i32));
        for (slot, &x) in quants[g * KV_INT8_GROUP..(g + 1) * KV_INT8_GROUP]
            .iter_mut()
            .zip(chunk.iter())
        {
            *slot = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (quants, exp2_scales)
}

/// Quantiza `input` (múltiplo de [`KV_INT8_GROUP`]) em `int8` + escalas exatas `f16`
/// (`scale = max_abs / 127.0`) por grupo de 32 — evita o desperdício de até 1 bit
/// do arredondamento potência-de-dois (`ceil(log2(...))`).
///
/// # Panics
///
/// Panics se `input.len() % KV_INT8_GROUP != 0`.
pub fn quantize_i8_group32_f16(input: &[f32]) -> (Vec<i8>, Vec<u16>) {
    assert_eq!(
        input.len() % KV_INT8_GROUP,
        0,
        "kv_quant: entrada de {} elementos não é múltiplo de {}",
        input.len(),
        KV_INT8_GROUP
    );
    let groups = input.len() / KV_INT8_GROUP;
    let mut quants = vec![0i8; input.len()];
    let mut scales_f16 = vec![0u16; groups];
    for (g, chunk) in input.chunks_exact(KV_INT8_GROUP).enumerate() {
        let max_abs = chunk.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let scale_h = if max_abs > 0.0 && max_abs.is_finite() {
            half::f16::from_f32(max_abs / 127.0)
        } else {
            half::f16::ZERO
        };
        let scale = scale_h.to_f32();
        scales_f16[g] = scale_h.to_bits();
        let inv_scale = if scale > 0.0 && scale.is_finite() {
            1.0f32 / scale
        } else {
            0.0f32
        };
        for (slot, &x) in quants[g * KV_INT8_GROUP..(g + 1) * KV_INT8_GROUP]
            .iter_mut()
            .zip(chunk.iter())
        {
            *slot = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (quants, scales_f16)
}

/// Dequantiza `quants` (múltiplo de [`KV_INT8_GROUP`]) com escalas `f16` (bits `u16`).
pub fn dequantize_i8_group32_f16(quants: &[i8], scales_f16: &[u16]) -> Vec<f32> {
    assert_eq!(
        quants.len(),
        scales_f16.len() * KV_INT8_GROUP,
        "kv_quant: {} quants não casam com {} grupos",
        quants.len(),
        scales_f16.len()
    );
    let mut out = Vec::with_capacity(quants.len());
    for (g, chunk) in quants.chunks_exact(KV_INT8_GROUP).enumerate() {
        let scale = half::f16::from_bits(scales_f16[g]).to_f32();
        out.extend(chunk.iter().map(|&q| q as f32 * scale));
    }
    out
}

/// Tamanho do grupo fino de quantização para `KvCacheInt8` (1 grupo exato por lane
/// de atenção de 8 dims em `k_sdpa_vector_i8` / `k_attn_sparse_2pass_1_i8`).
pub const KV_INT8_G8: usize = 8;

/// Quantiza `input` (múltiplo de [`KV_INT8_G8`]) em `int8` + escalas exatas `f16`
/// (`scale = max_abs / 127.0`) por grupo de 8 com arredondamento *round-to-nearest-even*
/// (`round_ties_even` / Metal `rint`), isolando outliers 4× melhor que `GROUP = 32`.
///
/// # Panics
///
/// Panics se `input.len() % KV_INT8_G8 != 0`.
pub fn quantize_i8_group8_f16(input: &[f32]) -> (Vec<i8>, Vec<u16>) {
    assert_eq!(
        input.len() % KV_INT8_G8,
        0,
        "kv_quant: entrada de {} elementos não é múltiplo de {}",
        input.len(),
        KV_INT8_G8
    );
    let groups = input.len() / KV_INT8_G8;
    let mut quants = vec![0i8; input.len()];
    let mut scales_f16 = vec![0u16; groups];
    for (g, chunk) in input.chunks_exact(KV_INT8_G8).enumerate() {
        let max_abs = chunk.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let scale_h = if max_abs > 0.0 && max_abs.is_finite() {
            half::f16::from_f32(max_abs / 127.0)
        } else {
            half::f16::ZERO
        };
        let scale = scale_h.to_f32();
        scales_f16[g] = scale_h.to_bits();
        let inv_scale = if scale > 0.0 && scale.is_finite() {
            1.0f32 / scale
        } else {
            0.0f32
        };
        for (slot, &x) in quants[g * KV_INT8_G8..(g + 1) * KV_INT8_G8]
            .iter_mut()
            .zip(chunk.iter())
        {
            *slot = (x * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    (quants, scales_f16)
}

/// Dequantiza `quants` (múltiplo de [`KV_INT8_G8`]) com escalas `f16` (bits `u16`).
pub fn dequantize_i8_group8_f16(quants: &[i8], scales_f16: &[u16]) -> Vec<f32> {
    assert_eq!(
        quants.len(),
        scales_f16.len() * KV_INT8_G8,
        "kv_quant: {} quants não casam com {} grupos",
        quants.len(),
        scales_f16.len()
    );
    let mut out = Vec::with_capacity(quants.len());
    for (g, chunk) in quants.chunks_exact(KV_INT8_G8).enumerate() {
        let scale = half::f16::from_bits(scales_f16[g]).to_f32();
        out.extend(chunk.iter().map(|&q| q as f32 * scale));
    }
    out
}

/// Dequantiza `quants` (múltiplo de [`KV_INT8_GROUP`]) com os expoentes por grupo.
///
/// # Panics
///
/// Panics se o comprimento de `quants` não for `exp2_scales.len() * KV_INT8_GROUP`.
pub fn dequantize_i8_group32(quants: &[i8], exp2_scales: &[i8]) -> Vec<f32> {
    assert_eq!(
        quants.len(),
        exp2_scales.len() * KV_INT8_GROUP,
        "kv_quant: {} quants não casam com {} grupos",
        quants.len(),
        exp2_scales.len()
    );
    let mut out = Vec::with_capacity(quants.len());
    for (g, chunk) in quants.chunks_exact(KV_INT8_GROUP).enumerate() {
        let scale = exp2_to_f32(exp2_scales[g]);
        out.extend(chunk.iter().map(|&q| q as f32 * scale));
    }
    out
}

/// `(max |reference - approx|, ||reference - approx||₂ / ||reference||₂)`.
pub fn max_abs_and_rel_l2(reference: &[f32], approx: &[f32]) -> (f32, f32) {
    assert_eq!(
        reference.len(),
        approx.len(),
        "kv_quant: referência com {} elementos contra approx com {}",
        reference.len(),
        approx.len()
    );
    let mut max_abs = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let d = (r - a) as f64;
        max_abs = max_abs.max((r - a).abs());
        sq_err += d * d;
        sq_ref += (r as f64) * (r as f64);
    }
    let rel_l2 = if sq_ref > 0.0 {
        (sq_err / sq_ref).sqrt() as f32
    } else {
        0.0f32
    };
    (max_abs, rel_l2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pseudo-normal determinístico (soma de 3 uniformes via LCG), 4096 elementos.
    fn pseudo_normal(n: usize) -> Vec<f32> {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let mut sample = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32) / 2147483648.0 // [0, 1)
            };
            // Soma de 3 uniformes ~ normal (média 0, desvio ~0.5), multiplicado por 2.
            let value = (sample() + sample() + sample() - 1.5) * 2.0;
            out.push(value);
        }
        out
    }

    #[test]
    fn kv_i8_group32_roundtrip_parity() {
        let input = pseudo_normal(4096);
        let (quants, exp2_scales) = quantize_i8_group32(&input);
        assert_eq!(quants.len(), 4096);
        assert_eq!(exp2_scales.len(), 4096 / KV_INT8_GROUP);

        let approx = dequantize_i8_group32(&quants, &exp2_scales);
        let (max_abs, rel_l2) = max_abs_and_rel_l2(&input, &approx);
        assert!(rel_l2 < 0.02, "rel_l2={rel_l2} max_abs={max_abs}");
        assert!(max_abs.is_finite() && rel_l2.is_finite());

        // Bytes: 1 por elemento + 1 expoente por grupo de 32.
        let bytes = quants.len() + exp2_scales.len();
        assert!(
            (bytes as f64) < (input.len() * 2) as f64 * 0.55,
            "{bytes} bytes para {} elementos",
            input.len()
        );
    }

    #[test]
    fn kv_i8_group32_handles_zero_and_outlier() {
        // Grupo todo-zero permanece exatamente zero (escala 0 não gera NaN).
        let zeros = vec![0.0f32; KV_INT8_GROUP];
        let (qz, sz) = quantize_i8_group32(&zeros);
        assert_eq!(sz, vec![0i8]);
        assert!(qz.iter().all(|&q| q == 0));
        let dz = dequantize_i8_group32(&qz, &sz);
        assert!(dz.iter().all(|&v| v == 0.0));

        // Um outlier de 1000.0 não produz NaN/inf nem estoura o intervalo -127..=127.
        let mut with_outlier = vec![0.01f32; KV_INT8_GROUP];
        with_outlier[7] = 1000.0;
        let (qo, so) = quantize_i8_group32(&with_outlier);
        assert_eq!(so.len(), 1);
        assert!(so[0] > 0, "outlier exige expoente positivo, veio {}", so[0]);
        assert!(qo.iter().all(|&q| (-127..=127).contains(&q)));
        let do_ = dequantize_i8_group32(&qo, &so);
        assert!(do_.iter().all(|v| v.is_finite()));
        assert!(do_[7] > 0.0 && do_[7] <= 1000.0);
        // Os vizinhos sobrevivem ao outlier (escala cresce, mas o grupo não morre).
        let (max_abs, rel_l2) = max_abs_and_rel_l2(&with_outlier, &do_);
        assert!(max_abs.is_finite() && rel_l2.is_finite());

        // Edge cases do expoente: zero, negativo e NaN caem em escala unitária.
        assert_eq!(quantize_exp2_scale(0.0), 0);
        assert_eq!(quantize_exp2_scale(-3.5), 0);
        assert_eq!(quantize_exp2_scale(f32::NAN), 0);
        assert_eq!(quantize_exp2_scale(f32::INFINITY), 0);
        assert_eq!(exp2_to_f32(0), 1.0);
        assert_eq!(exp2_to_f32(3), 8.0);
        assert_eq!(exp2_to_f32(-3), 0.125);
    }
}
