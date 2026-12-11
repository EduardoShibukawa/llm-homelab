use anyhow::{Result, bail};

/// Dequantize affine-quantized weights packed as u32.
/// Layout assumed: rows = N, cols = K packed by bits.
/// For 4-bit: 8 values per u32. For 8-bit: 4 values per u32.
/// scales/biases shape [N, K/group_size] as bf16/f16/f32 bytes.
pub fn dequant_affine_u32(
    packed: &[u8],
    scales: &[u8],
    biases: Option<&[u8]>,
    n: usize,
    k: usize,
    bits: u8,
    group_size: usize,
    scales_dtype: &str,
) -> Result<Vec<f32>> {
    let vals_per_u32 = (32 / bits as usize) as usize;
    let expected_packed = n * (k / vals_per_u32) * 4;
    if packed.len() != expected_packed {
        bail!(
            "packed size mismatch: got {} expected {} (n={n} k={k} bits={bits})",
            packed.len(),
            expected_packed
        );
    }
    let groups = k / group_size;
    let read_scale = |idx: usize| -> f32 {
        match scales_dtype {
            "BF16" => {
                let off = idx * 2;
                let bits = u16::from_le_bytes([scales[off], scales[off + 1]]);
                half::bf16::from_bits(bits).to_f32()
            }
            "F16" => {
                let off = idx * 2;
                let bits = u16::from_le_bytes([scales[off], scales[off + 1]]);
                half::f16::from_bits(bits).to_f32()
            }
            "F32" => {
                let off = idx * 4;
                f32::from_le_bytes([
                    scales[off],
                    scales[off + 1],
                    scales[off + 2],
                    scales[off + 3],
                ])
            }
            _ => panic!("unsupported scale dtype {scales_dtype}"),
        }
    };
    let read_bias = |idx: usize| -> f32 {
        let Some(b) = biases else {
            return 0.0;
        };
        match scales_dtype {
            "BF16" => {
                let off = idx * 2;
                half::bf16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
            }
            "F16" => {
                let off = idx * 2;
                half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
            }
            "F32" => {
                let off = idx * 4;
                f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
            }
            _ => 0.0,
        }
    };

    let mut out = vec![0f32; n * k];
    let mask: u32 = (1u32 << bits) - 1;
    for row in 0..n {
        for col_pack in 0..(k / vals_per_u32) {
            let p_off = (row * (k / vals_per_u32) + col_pack) * 4;
            let word = u32::from_le_bytes([
                packed[p_off],
                packed[p_off + 1],
                packed[p_off + 2],
                packed[p_off + 3],
            ]);
            for j in 0..vals_per_u32 {
                let col = col_pack * vals_per_u32 + j;
                if col >= k {
                    break;
                }
                let q = ((word >> (j * bits as usize)) & mask) as f32;
                let g = col / group_size;
                let si = row * groups + g;
                let scale = read_scale(si);
                let bias = read_bias(si);
                out[row * k + col] = q * scale + bias;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dequant_4bit_simple() {
        // 1 row, 8 cols, group 8, 4-bit => 1 u32 packed
        // values 0..7, scale 0.5, bias 0.0
        let mut word: u32 = 0;
        for i in 0..8u32 {
            word |= (i & 0xF) << (i * 4);
        }
        let packed = word.to_le_bytes().to_vec();
        let scale = half::bf16::from_f32(0.5).to_le_bytes().to_vec();
        let out = dequant_affine_u32(&packed, &scale, None, 1, 8, 4, 8, "BF16").unwrap();
        let expected: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
        assert_eq!(out, expected);
    }
}

/// Dot product of one dequantized row with x, without materializing full matrix.
pub fn dot_row_quantized_u32(
    packed: &[u8],
    scales: &[u8],
    biases: Option<&[u8]>,
    nrows: usize,
    k: usize,
    bits: u8,
    group_size: usize,
    scales_dtype: &str,
    row: usize,
    x: &[f32],
) -> anyhow::Result<f32> {
    let vals_per_u32 = (32 / bits as usize) as usize;
    let groups = k / group_size;
    let row_packed = k / vals_per_u32;
    let base = row * row_packed * 4;
    let mask: u32 = (1u32 << bits) - 1;
    let read_scale = |idx: usize| -> f32 {
        match scales_dtype {
            "BF16" => {
                let off = idx * 2;
                half::bf16::from_bits(u16::from_le_bytes([scales[off], scales[off + 1]])).to_f32()
            }
            "F16" => {
                let off = idx * 2;
                half::f16::from_bits(u16::from_le_bytes([scales[off], scales[off + 1]])).to_f32()
            }
            "F32" => {
                let off = idx * 4;
                f32::from_le_bytes([
                    scales[off],
                    scales[off + 1],
                    scales[off + 2],
                    scales[off + 3],
                ])
            }
            _ => 0.0,
        }
    };
    let read_bias = |idx: usize| -> f32 {
        let Some(b) = biases else {
            return 0.0;
        };
        match scales_dtype {
            "BF16" => {
                let off = idx * 2;
                half::bf16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
            }
            "F16" => {
                let off = idx * 2;
                half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
            }
            "F32" => {
                let off = idx * 4;
                f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
            }
            _ => 0.0,
        }
    };
    let mut acc = 0.0f32;
    for col_pack in 0..row_packed {
        let p_off = base + col_pack * 4;
        let word = u32::from_le_bytes([
            packed[p_off],
            packed[p_off + 1],
            packed[p_off + 2],
            packed[p_off + 3],
        ]);
        for j in 0..vals_per_u32 {
            let col = col_pack * vals_per_u32 + j;
            if col >= k {
                break;
            }
            let q = ((word >> (j * bits as usize)) & mask) as f32;
            let g = col / group_size;
            let si = row * groups + g;
            let w = q * read_scale(si) + read_bias(si);
            acc += w * x[col];
        }
    }
    let _ = nrows;
    Ok(acc)
}
