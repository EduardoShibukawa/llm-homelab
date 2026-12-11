#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Bf16Emu,
}

/// Round an f32 to the nearest BF16 value, breaking ties to the even mantissa.
/// The returned f32 has zero in its low 16 bits and preserves NaN inputs.
pub fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    if value.is_nan() {
        return value;
    }
    let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
    let rounded = bits.wrapping_add(rounding_bias) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// Apply the selected arithmetic precision at a tensor boundary.
pub fn rp(values: &mut [f32], precision: Precision) {
    if precision == Precision::Bf16Emu {
        for value in values {
            *value = round_bf16(*value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_nearest_even_and_preserves_nan() {
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(round_bf16(1.00390625), 1.0);
        assert_eq!(round_bf16(1.01171875), 1.015625);
        assert_eq!(round_bf16(-0.0).to_bits(), (-0.0f32).to_bits());
        assert!(round_bf16(f32::NAN).is_nan());
        assert_eq!(round_bf16(f32::INFINITY), f32::INFINITY);
    }

    #[test]
    fn rp_applies_only_bf16_emulation() {
        let original = [1.00390625, 1.01171875];
        let mut values = original;
        rp(&mut values, Precision::F32);
        assert_eq!(values, original);
        rp(&mut values, Precision::Bf16Emu);
        assert_eq!(values, [1.0, 1.015625]);
    }
}
