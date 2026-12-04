//! 窄化浮点（f16 / bf16 / FP8 E4M3 / E5M2）位模式 ↔ f32 编解码。
//!
//! 同一变化轴：低精度浮点的位域拆解 / 组装，以及次正规 / 零 / 无穷 / NaN / 溢出钳位分支。
//! 对拍比对器逐元素解码、量化 codec 的 f16 尺度存取共用本入口，避免同一转换逻辑多处各写一份。

// ── f16 / bf16 ────────────────────────────────────────────────────────

/// 解码 f16 u16 位模式为 f32。
pub fn f16_to_f32(bits: u16) -> f32 {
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

/// 解码 bf16 u16 位模式为 f32（bf16 即 f32 高 16 位，尾数低位补零）。
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// 把 f32 编码为 bf16 位模式（RNE 舍入到最近偶数）；Inf / NaN 保留高位指示，
/// 零保留符号，无法表示的次正规值钳到零。bf16 指数宽与 f32 相同，无需指数上下溢钳位。
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0xff {
        // Inf / NaN：高 16 位已含符号 + 全 1 指数 + 尾数高位指示，直接取高位。
        return (bits >> 16) as u16;
    }
    // RNE：bf16 取高 16 位，丢弃低 16 位尾数位；舍入位为被丢弃段最高位，
    // 其余低位构成 remainder；恰为半值（remainder 全零）时保留偶数位。
    let frac = bits & 0x7fffff;
    let remainder = frac & 0x7fff;
    let round_bit = (frac >> 15) & 1;
    let mut hi = (bits >> 16) as u16;
    if round_bit == 1 && (remainder != 0 || hi & 1 == 1) {
        hi += 1;
    }
    hi
}

/// 把 f32 编码为 f16 位模式；溢出钳到无穷，下溢到零，NaN/无穷保留高位指示。
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;

    if value == 0.0 {
        return sign << 15;
    }
    if exp == 0xff {
        return (sign << 15) | 0x7c00 | (frac >> 13) as u16;
    }
    let unbiased = exp - 127;
    if unbiased >= 16 {
        return (sign << 15) | 0x7c00;
    }
    if unbiased < -14 {
        return sign << 15;
    }
    let half_exp = (unbiased + 15) as u16;
    let mut mantissa = (frac >> 13) as u16;
    // RNE：尾数位截断后，若剩余非零或当前尾数为奇数则进一位；恰好半值时保留偶数位。
    let remainder = frac & 0x1fff;
    let round_bit = (frac >> 12) & 1;
    if round_bit == 1 && (remainder != 0 || mantissa & 1 == 1) {
        mantissa += 1;
    }
    if mantissa == 0x400 {
        return (sign << 15) | ((half_exp + 1) << 10);
    }
    (sign << 15) | (half_exp << 10) | mantissa
}

// ── FP8 E4M3 / E5M2 ──────────────────────────────────────────────────

/// 单种 FP8 格式的位域规格。
#[derive(Clone, Copy)]
struct Spec {
    exp: u32,
    mant: u32,
    bias: i32,
    /// 是否支持无穷编码（E4M3 不支持，E5M2 支持）。
    inf: bool,
}

/// E4M3（权重 / 前向激活常用）。
const E4M3: Spec = Spec {
    exp: 4,
    mant: 3,
    bias: 7,
    inf: false,
};
/// E5M2（梯度常用）。
const E5M2: Spec = Spec {
    exp: 5,
    mant: 2,
    bias: 15,
    inf: true,
};

fn exp_mask(spec: Spec) -> u32 {
    (1 << spec.exp) - 1
}

fn mant_mask(spec: Spec) -> u32 {
    (1 << spec.mant) - 1
}

/// 最大正规数的阶码字段：支持无穷时满档保留给 inf/NaN，取满档减一；E4M3 无无穷，满档仍作正规数。
fn max_field(spec: Spec) -> u32 {
    if spec.inf {
        exp_mask(spec) - 1
    } else {
        exp_mask(spec)
    }
}

/// 最大正规数的位模式。E4M3 尾数全 1 留给 NaN，故尾数取全 1 减一；E5M2 尾数全 1。
fn max_normal(spec: Spec, sign: u32) -> u8 {
    let mant = if spec.inf {
        mant_mask(spec)
    } else {
        mant_mask(spec) - 1
    };
    ((sign << 7) | (max_field(spec) << spec.mant) | mant) as u8
}

/// 精确的 `2^exp`（正规阶码范围内）：按位构造，不经平台数学库。
/// `powi` 的结果取决于执行环境的数学库实现，实测在 Miri 下偏差数 ulp，会使权重解码与就近舍入失真。
fn pow2(exp: i32) -> f32 {
    debug_assert!((-126..=127).contains(&exp));
    f32::from_bits(((exp + 127) as u32) << 23)
}

/// 按规格解码 u8 位模式为 f32。
fn decode(bits: u8, spec: Spec) -> f32 {
    let raw = bits as u32;
    let sign = (raw >> (spec.exp + spec.mant)) & 1;
    let exp = ((raw >> spec.mant) & exp_mask(spec)) as i32;
    let mant = (raw & mant_mask(spec)) as i32;

    let abs = if exp == 0 {
        // 次正规：mant / 2^mant · 2^(1-bias)
        (mant as f32 / (1 << spec.mant) as f32) * pow2(1 - spec.bias)
    } else if spec.inf && exp == exp_mask(spec) as i32 {
        // E5M2：满档阶码 = 无穷（mant 0）或 NaN（非 0）。
        if mant == 0 {
            return if sign == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        return f32::NAN;
    } else if !spec.inf && exp == exp_mask(spec) as i32 && mant == mant_mask(spec) as i32 {
        // E4M3：无无穷；仅满阶码 + 全 1 尾数为 NaN，其余满档尾数仍按正规数解码。
        return f32::NAN;
    } else {
        (1.0 + mant as f32 / (1 << spec.mant) as f32) * pow2(exp - spec.bias)
    };
    if sign == 1 {
        -abs
    } else {
        abs
    }
}

/// 按规格把 f32 编码为 u8 位模式；溢出钳到最大正规数，下溢到零，NaN / 无穷按规格保留。
fn encode(value: f32, spec: Spec) -> u8 {
    let bits = value.to_bits();
    let sign = (bits >> 31) & 1;
    if value == 0.0 {
        return (sign << 7) as u8;
    }
    if value.is_nan() {
        return ((sign << 7) | (exp_mask(spec) << spec.mant) | mant_mask(spec)) as u8;
    }
    if value.is_infinite() {
        if spec.inf {
            return ((sign << 7) | (exp_mask(spec) << spec.mant)) as u8;
        }
        return max_normal(spec, sign);
    }

    let unbiased = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x7fffff;
    let emax_normal = max_field(spec) as i32 - spec.bias;
    let emin_normal = 1 - spec.bias;

    if unbiased > emax_normal {
        return max_normal(spec, sign);
    }
    if unbiased < emin_normal - spec.mant as i32 {
        return (sign << 7) as u8;
    }

    if unbiased < emin_normal {
        // 次正规：mant = |v| · 2^(bias + mant - 1)，就近取整后钳位。
        let scaled = value.abs() * pow2(spec.bias + spec.mant as i32 - 1);
        let mant = scaled.round().clamp(0.0, mant_mask(spec) as f32) as u32;
        return ((sign << 7) | mant) as u8;
    }

    let mut field = (unbiased + spec.bias) as u32;
    let shift = 23 - spec.mant;
    let mut mant = frac >> shift;
    let remainder = frac & ((1 << shift) - 1);
    let round_bit = (frac >> (shift - 1)) & 1;
    // RNE：剩余非零或当前尾数奇数则进位；恰好半值保留偶数位。
    if round_bit == 1 && (remainder != 0 || mant & 1 == 1) {
        mant += 1;
    }
    if mant > mant_mask(spec) {
        mant = 0;
        field += 1;
    }
    ((sign << 7) | (field << spec.mant) | mant) as u8
}

/// E4M3 解码。
pub fn e4m3_to_f32(bits: u8) -> f32 {
    decode(bits, E4M3)
}

/// f32 → E4M3 编码。
pub fn f32_to_e4m3(value: f32) -> u8 {
    encode(value, E4M3)
}

/// E5M2 解码。
pub fn e5m2_to_f32(bits: u8) -> f32 {
    decode(bits, E5M2)
}

/// f32 → E5M2 编码。
pub fn f32_to_e5m2(value: f32) -> u8 {
    encode(value, E5M2)
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(f16_bf16_roundtrip, [] {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-1.0), 0xbc00);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xBF80), -1.0);
    });

    crate::rstest!(bf16_encode_special_and_roundtrip, [] {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(-1.0), 0xBF80);
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xFF80);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        // 极小次正规 f32 无法由 bf16 表示，下溢到零。
        assert_eq!(f32_to_bf16(f32::from_bits(0x0000_0001)), 0x0000);
        // 恰为半值且尾数为偶数：RNE 不进位；奇数尾数进位。
        let even = f32::from_bits(0x3F80_8000); // 1.0 + 2^-16，hi=0x3F80 偶
        assert_eq!(f32_to_bf16(even), 0x3F80);
        let odd = f32::from_bits(0x3F80_8001); // 剩余非零，强制进位
        assert_eq!(f32_to_bf16(odd), 0x3F81);
        // 正规值往返：解码回的 f32 与编码前差值不超过一个 bf16 尾数步进。
        for value in [1.0f32, 0.5, 2.0, -1.0, -0.25, 3.25, -7.5] {
            let back = bf16_to_f32(f32_to_bf16(value));
            assert!((back - value).abs() <= value.abs() * pow2(-7) + 1e-7);
        }
    });

    crate::rstest!(e4m3_special_and_normal, [] {
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x80), -0.0);
        // 最小次正规：mant=1 → 2^-9。
        assert_eq!(e4m3_to_f32(0x01), pow2(-9));
        // 正规数尾数 3 位，1/8 步进：0x39 = 1.125，0x3A = 1.25。
        assert_eq!(e4m3_to_f32(0x39), 1.125);
        assert_eq!(e4m3_to_f32(0x3A), 1.25);
    });

    crate::rstest!(e5m2_special_and_normal, [] {
        assert_eq!(e5m2_to_f32(0x3C), 1.0);
        assert_eq!(e5m2_to_f32(0x7B), 57_344.0);
        assert!(e5m2_to_f32(0x7C).is_infinite());
        assert!(e5m2_to_f32(0x7D).is_nan());
        // 最小次正规：mant=1 → 2^-16。
        assert_eq!(e5m2_to_f32(0x01), pow2(-16));
        // 正规数尾数 2 位，1/4 步进：0x3D = 1.25，0x3E = 1.5。
        assert_eq!(e5m2_to_f32(0x3D), 1.25);
        assert_eq!(e5m2_to_f32(0x3E), 1.5);
    });

    crate::rstest!(fp8_roundtrip_common_values, [] {
        for value in [1.0f32, 0.5, 2.0, -1.0, -0.25] {
            let e4 = f32_to_e4m3(value);
            assert_eq!(e4m3_to_f32(e4), value);
            let e5 = f32_to_e5m2(value);
            assert_eq!(e5m2_to_f32(e5), value);
        }
    });

    crate::rstest!(fp8_overflow_clamps_to_max_normal, [] {
        // E4M3 不支持无穷，超 448 钳到最大正规数 0x7E。
        assert_eq!(f32_to_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_e4m3(-1000.0), 0xFE);
        // E5M2 超 57344 仍钳最大正规数，不产生无穷（编码侧由调用方决定是否放大）。
        assert_eq!(f32_to_e5m2(100_000.0), 0x7B);
    });
}
