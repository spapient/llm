//! IEEE-754 half（f16）位模式 → f32 解码，含次正规 / 零 / 无穷分支。
//!
//! 对拍比对器与量化 codec 尺度解码共用本入口，避免同一转换逻辑在两处各写一份。

/// 解码 u16 位模式为 f32。
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 0x1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = match exp {
        0 => {
            if frac == 0 {
                sign << 31
            } else {
                let mut mant = frac;
                let mut shift: u32 = 0;
                while mant & 0x400 == 0 {
                    mant <<= 1;
                    shift += 1;
                }
                let exp32 = 127 - 15 + shift;
                (sign << 31) | (exp32 << 23) | ((mant & 0x3ff) << 13)
            }
        }
        31 => (sign << 31) | (0xff << 23) | (frac << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(half_one_and_zero_roundtrip, [] {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x8000), -0.0);
    });
}
