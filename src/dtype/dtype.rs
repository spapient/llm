//! 数据类型 / 精度。子字节量化类型通过 `bits` + 量化块元信息表达，
//! 字节长度不再恒等于 `numel * 元素字节`（对齐 safetensors `bitsize` 思路）。

use crate::std::error::{FrameError, Result};

/// 张量元素类型。量化类型同时是磁盘格式与运行时去量化路径的枚举锚点。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum DType {
    // ── 浮点 ──────────────────────────────────────────────
    F32,
    F64,
    F16,
    BF16,
    /// E4M3 (FP8)
    F8E4M3,
    /// E5M2 (FP8)
    F8E5M2,
    // ── 整型 ──────────────────────────────────────────────
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
    // ── 量化块类型（block 内权重数 / 块字节数见 `quant_block`）──
    Q8_0,
    Q4_0,
    Q4_K,
    Q6_K,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_1,
    Q2_K,
    Q3_K,
    Q5_K,
    Q8_K,
}

/// 浮点精度数值边界，字段统一放宽到 `f64`，供稳定性 / 溢出钳位代码在运行时查询。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatInfo {
    /// 机器epsilon：满足 `1.0 + ε != 1.0` 的最小值。
    pub epsilon: f64,
    /// 可表示的最大有限值。
    pub max: f64,
    /// 可表示的最小有限值（最负）。
    pub min: f64,
    /// 最小正规正数。
    pub min_positive: f64,
}

impl DType {
    /// 全部变体全集；名称往返、属性抽查等遍历入口的单一事实源。
    pub const ALL: [DType; 27] = [
        DType::F32,
        DType::F64,
        DType::F16,
        DType::BF16,
        DType::F8E4M3,
        DType::F8E5M2,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::U16,
        DType::U32,
        DType::U64,
        DType::Bool,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_K,
        DType::Q6_K,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q8_1,
        DType::Q2_K,
        DType::Q3_K,
        DType::Q5_K,
        DType::Q8_K,
    ];

    /// 单元素（或量化块内单权重）位宽；量化位宽由注册 codec 提供，原生精度由字节宽派生。
    pub fn bits(&self) -> usize {
        if let Some(codec) = crate::dtype::codec::codec(*self) {
            return codec.weight_bits();
        }
        if matches!(self, DType::Bool) {
            return 1;
        }
        self.scalar_bytes() * 8
    }

    /// 非量化类型的单元素字节数；量化类型由注册 codec 给出，子字节打包尺寸只由块布局推算。
    pub fn scalar_bytes(&self) -> usize {
        if let Some(codec) = crate::dtype::codec::codec(*self) {
            return codec.scalar_bytes();
        }
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            DType::F8E4M3 | DType::F8E5M2 | DType::I8 | DType::U8 | DType::Bool => 1,
            _ => 0,
        }
    }

    /// 枚举序号往返（磁盘格式紧凑编码用）；序号即 [`DType::ALL`] 下标。
    pub fn from_repr(value: u8) -> Option<Self> {
        Self::ALL.get(value as usize).copied()
    }

    pub const fn is_float(&self) -> bool {
        matches!(
            self,
            DType::F32 | DType::F64 | DType::F16 | DType::BF16 | DType::F8E4M3 | DType::F8E5M2
        )
    }

    /// 有符号整型族（可逐元素持有为原生标量）。
    pub const fn is_signed_int(&self) -> bool {
        matches!(self, DType::I8 | DType::I16 | DType::I32 | DType::I64)
    }

    /// 无符号整型族。
    pub const fn is_unsigned_int(&self) -> bool {
        matches!(self, DType::U8 | DType::U16 | DType::U32 | DType::U64)
    }

    /// 整型族（有符号与无符号并集）。
    pub const fn is_integer(&self) -> bool {
        self.is_signed_int() || self.is_unsigned_int()
    }

    pub const fn is_bool(&self) -> bool {
        matches!(self, DType::Bool)
    }

    /// 是否为打包量化块类型（const 枚举分类，不依赖运行期注册表）。
    pub const fn is_packed(&self) -> bool {
        matches!(
            self,
            DType::Q8_0
                | DType::Q4_0
                | DType::Q4_K
                | DType::Q6_K
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q8_1
                | DType::Q2_K
                | DType::Q3_K
                | DType::Q5_K
                | DType::Q8_K
        )
    }

    pub fn is_quantized(&self) -> bool {
        crate::dtype::codec::codec(*self).is_some()
    }

    /// 可逐元素持有为原生 Rust 标量的精度，返回对应 [`crate::std::scalar::Scalar::DTYPE`]
    /// 规范名；窄化浮点（f16/bf16/FP8）与打包量化类型无原生标量，返回 `None`。
    ///
    /// 反向映射与 `scalar_impl!` 登记行由测试双向守卫，保持名字一致。
    pub const fn native_scalar_name(&self) -> Option<&'static str> {
        Some(match self {
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::I8 => "i8",
            DType::I16 => "i16",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U8 => "u8",
            DType::U16 => "u16",
            DType::U32 => "u32",
            DType::U64 => "u64",
            DType::Bool => "bool",
            _ => return None,
        })
    }

    /// 浮点精度元信息（类比 `torch.finfo` / `numpy.finfo`）；非浮点返回 `None`。
    ///
    /// 所有边界放宽到 `f64` 表达，便于在不知道具体元素类型时检查稳定性；FP8 位宽过窄、
    /// 规格边界随舍入模式变化，不登记精度元信息，返回 `None`。
    pub const fn finfo(&self) -> Option<FloatInfo> {
        match self {
            DType::F64 => Some(FloatInfo {
                epsilon: f64::EPSILON,
                max: f64::MAX,
                min: f64::MIN,
                min_positive: f64::MIN_POSITIVE,
            }),
            DType::F32 => Some(FloatInfo {
                epsilon: f32::EPSILON as f64,
                max: f32::MAX as f64,
                min: f32::MIN as f64,
                min_positive: f32::MIN_POSITIVE as f64,
            }),
            DType::F16 => Some(FloatInfo {
                epsilon: 0.000_976_562_5, // 2^-10
                max: 65_504.0,
                min: -65_504.0,
                min_positive: 0.000_061_035_156_25, // 2^-14
            }),
            DType::BF16 => Some(FloatInfo {
                epsilon: 0.007_812_5, // 2^-7
                max: f32::MAX as f64,
                min: f32::MIN as f64,
                min_positive: f32::MIN_POSITIVE as f64,
            }),
            _ => None,
        }
    }

    /// 量化块元信息：`(块内权重数, 块字节数)`。非量化返回 `None`。
    /// 元信息由注册 [`crate::dtype::codec::QuantCodec`] 提供，新增变体只补 codec。
    pub fn quant_block(&self) -> Option<(usize, usize)> {
        crate::dtype::codec::codec(*self).map(|c| (c.block_len(), c.block_bytes()))
    }

    /// 按元素数推算磁盘 / 驻留字节数（量化类型按块向上取整）。
    pub fn byte_len(&self, numel: usize) -> usize {
        match self.quant_block() {
            Some((block_n, block_b)) => {
                let blocks = numel.div_ceil(block_n);
                blocks * block_b
            }
            None => numel * self.scalar_bytes(),
        }
    }

    /// 把主机字节块第 `index` 个元素解码为 `f64`，供跨后端对拍 / 统计消费；
    /// 不支持的打包精度显式报错，不在切片上 `unwrap`。
    pub fn decode_host_f64(&self, bytes: &[u8], index: usize) -> Result<f64> {
        let width = self.scalar_bytes();
        if width == 0 {
            return Err(FrameError::UnsupportedDtype(self.as_str()));
        }
        let start = index
            .checked_mul(width)
            .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
        let end = start
            .checked_add(width)
            .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
        let chunk = bytes
            .get(start..end)
            .ok_or_else(|| FrameError::Format("dtype bytes truncated".into()))?;
        Ok(match self {
            DType::F32 => f32::from_le_bytes(le(chunk)) as f64,
            DType::F64 => f64::from_le_bytes(le(chunk)),
            DType::F16 => crate::dtype::float::f16_to_f32(u16::from_le_bytes(le(chunk))) as f64,
            DType::BF16 => crate::dtype::float::bf16_to_f32(u16::from_le_bytes(le(chunk))) as f64,
            DType::F8E4M3 => crate::dtype::float::e4m3_to_f32(chunk[0]) as f64,
            DType::F8E5M2 => crate::dtype::float::e5m2_to_f32(chunk[0]) as f64,
            DType::I8 => chunk[0] as i8 as f64,
            DType::U8 => chunk[0] as f64,
            DType::I16 => i16::from_le_bytes(le(chunk)) as f64,
            DType::U16 => u16::from_le_bytes(le(chunk)) as f64,
            DType::I32 => i32::from_le_bytes(le(chunk)) as f64,
            DType::U32 => u32::from_le_bytes(le(chunk)) as f64,
            DType::I64 => i64::from_le_bytes(le(chunk)) as f64,
            DType::U64 => u64::from_le_bytes(le(chunk)) as f64,
            DType::Bool => u8::from(chunk[0] != 0) as f64,
            other => return Err(FrameError::UnsupportedDtype(other.as_str())),
        })
    }

    /// 把 f64 值按目标原生精度编码为主机小端字节；量化类型不参与 dtype 重排，显式拒绝。
    ///
    /// 整数族按 Rust `as` 截断回绕语义编码；窄化浮点走 `float` 模块的 RNE / 钳位转换。
    pub fn encode_host_scalar(target: DType, value: f64) -> Result<Vec<u8>> {
        let f = value as f32;
        Ok(match target {
            DType::F32 => f.to_le_bytes().to_vec(),
            DType::F64 => value.to_le_bytes().to_vec(),
            DType::F16 => crate::dtype::float::f32_to_f16(f).to_le_bytes().to_vec(),
            DType::BF16 => crate::dtype::float::f32_to_bf16(f).to_le_bytes().to_vec(),
            DType::F8E4M3 => vec![crate::dtype::float::f32_to_e4m3(f)],
            DType::F8E5M2 => vec![crate::dtype::float::f32_to_e5m2(f)],
            DType::I8 => vec![(value as i8) as u8],
            DType::U8 => vec![value as u8],
            DType::I16 => (value as i16).to_le_bytes().to_vec(),
            DType::U16 => (value as u16).to_le_bytes().to_vec(),
            DType::I32 => (value as i32).to_le_bytes().to_vec(),
            DType::U32 => (value as u32).to_le_bytes().to_vec(),
            DType::I64 => (value as i64).to_le_bytes().to_vec(),
            DType::U64 => (value as u64).to_le_bytes().to_vec(),
            DType::Bool => vec![(value != 0.0) as u8],
            other => return Err(FrameError::UnsupportedDtype(other.as_str())),
        })
    }

    /// 方法面编码别名：`self` 即目标精度，委托 [`encode_host_scalar`](Self::encode_host_scalar)，
    /// 与 [`decode_host_f64`](Self::decode_host_f64) 的调用形态对齐。
    pub fn encode_scalar(&self, value: f64) -> Result<Vec<u8>> {
        Self::encode_host_scalar(*self, value)
    }
}

fn le<const N: usize>(chunk: &[u8]) -> [u8; N] {
    chunk.try_into().unwrap_or([0u8; N])
}

crate::name_enum!(DType {
    F32 => "f32",
    F64 => "f64",
    F16 => "f16",
    BF16 => "bf16",
    F8E4M3 => "fp8_e4m3",
    F8E5M2 => "fp8_e5m2",
    I8 => "i8",
    I16 => "i16",
    I32 => "i32",
    I64 => "i64",
    U8 => "u8",
    U16 => "u16",
    U32 => "u32",
    U64 => "u64",
    Bool => "bool",
    Q8_0 => "q8_0",
    Q4_0 => "q4_0",
    Q4_K => "q4_k",
    Q6_K => "q6_k",
    Q4_1 => "q4_1",
    Q5_0 => "q5_0",
    Q5_1 => "q5_1",
    Q8_1 => "q8_1",
    Q2_K => "q2_k",
    Q3_K => "q3_k",
    Q5_K => "q5_k",
    Q8_K => "q8_k",
});

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(scalar_bytes, [] {
        assert_eq!(DType::F32.scalar_bytes(), 4);
        assert_eq!(DType::F16.scalar_bytes(), 2);
        assert!(DType::Q4_K.is_quantized());
    });

    crate::rstest!(dtype_name_roundtrip, [] {
        for dtype in DType::ALL {
            assert_eq!(
                DType::from_name(dtype.as_str()),
                Some(dtype),
                "{}",
                dtype.as_str()
            );
        }
    });

    crate::rstest!(quant_byte_len_blocks, [] {
        // Q4_0: 32 权重/块，18B/块；64 权重 = 2 块 = 36B。
        assert_eq!(DType::Q4_0.byte_len(64), 36);
        // Q8_0: 32 权重/块，34B/块；64 权重 = 2 块 = 68B。
        assert_eq!(DType::Q8_0.byte_len(32), 34);
        assert_eq!(DType::Q8_0.byte_len(64), 68);
        assert_eq!(DType::Q8_0.scalar_bytes(), 1);
        assert_eq!(DType::Q4_0.scalar_bytes(), 0);
        assert_eq!(DType::Bool.scalar_bytes(), 1);
        assert_eq!(DType::Bool.byte_len(3), 3);
    });

    crate::rstest!(quant_byte_len_rounds_up_partial_block, [] {
        // 不足一块的尾部仍占整块：33 个 Q4_0 权重向上取整为 2 块。
        assert_eq!(DType::Q4_0.byte_len(33), 36);
        assert_eq!(DType::Q8_0.byte_len(1), 34);
    });

    crate::rstest!(predicate_family_partition, [] {
        // 各类型族互斥：浮点 / 有符号整型 / 无符号整型 / 布尔 / 打包量化不重叠。
        for dtype in DType::ALL {
            let family_count = [
                dtype.is_float(),
                dtype.is_signed_int(),
                dtype.is_unsigned_int(),
                dtype.is_bool(),
                dtype.is_packed(),
            ]
            .into_iter()
            .filter(|&f| f)
            .count();
            assert!(family_count <= 1, "{dtype:?} 落入多个类型族");
        }
        assert!(DType::I32.is_integer() && DType::U16.is_integer());
        assert!(!DType::I32.is_unsigned_int() && !DType::U16.is_signed_int());
        assert!(DType::Q4_K.is_packed() && DType::Q8_0.is_quantized());
        assert!(!DType::F32.is_packed());
        // const 枚举分类与运行期注册表必须同集：新增打包变体须同步登记 codec。
        for dtype in DType::ALL {
            assert_eq!(
                dtype.is_packed(),
                dtype.is_quantized(),
                "{dtype:?} packed 分类与注册表不一致"
            );
        }
    });

    crate::rstest!(finfo_invariants, [] {
        for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
            let info = dtype.finfo().expect("float finfo");
            assert!(info.epsilon > 0.0, "{dtype:?} epsilon");
            assert!(info.min_positive > 0.0, "{dtype:?} min_positive");
            assert!(info.max > 0.0, "{dtype:?} max");
            assert!(info.min < 0.0, "{dtype:?} min");
        }
        assert_eq!(DType::F32.finfo().expect("f32").epsilon, f32::EPSILON as f64);
        assert_eq!(DType::F64.finfo().expect("f64").epsilon, f64::EPSILON);
        // 尾数越宽机器 epsilon 越小：f32 < f16 < bf16。
        let f32_eps = DType::F32.finfo().expect("f32").epsilon;
        let f16_eps = DType::F16.finfo().expect("f16").epsilon;
        let bf16_eps = DType::BF16.finfo().expect("bf16").epsilon;
        assert!(f32_eps < f16_eps && f16_eps < bf16_eps);
        // FP8、整型、布尔与打包量化不登记精度元信息。
        for dtype in [
            DType::F8E4M3,
            DType::F8E5M2,
            DType::I32,
            DType::U8,
            DType::Bool,
            DType::Q4_K,
        ] {
            assert!(dtype.finfo().is_none(), "{dtype:?} 不应有 finfo");
        }
    });

    crate::rstest!(native_scalar_name_matches_scalar_impl, [] {
        use crate::std::scalar::Scalar;
        let table: [(&str, DType); 11] = [
            ("f32", DType::F32),
            ("f64", DType::F64),
            ("i8", DType::I8),
            ("i16", DType::I16),
            ("i32", DType::I32),
            ("i64", DType::I64),
            ("u8", DType::U8),
            ("u16", DType::U16),
            ("u32", DType::U32),
            ("u64", DType::U64),
            ("bool", DType::Bool),
        ];
        for (name, dtype) in table {
            assert_eq!(dtype.native_scalar_name(), Some(name), "{dtype:?}");
            assert_eq!(dtype.as_str(), name, "{dtype:?} 规范名与标量名漂移");
        }
        // 反向：每个已登记原生标量的 DTYPE 名必须能反查到对应 DType。
        assert_eq!(<f32 as Scalar>::DTYPE, DType::F32.native_scalar_name().unwrap());
        assert_eq!(<i32 as Scalar>::DTYPE, DType::I32.native_scalar_name().unwrap());
        assert_eq!(<u8 as Scalar>::DTYPE, DType::U8.native_scalar_name().unwrap());
        assert_eq!(<bool as Scalar>::DTYPE, DType::Bool.native_scalar_name().unwrap());
        // 其余变体无原生标量。
        for dtype in DType::ALL {
            if !table.iter().any(|(_, d)| *d == dtype) {
                assert!(dtype.native_scalar_name().is_none(), "{dtype:?}");
            }
        }
    });

    crate::rstest!(encode_scalar_alias_matches_assoc, [] {
        for dtype in [DType::F32, DType::I32, DType::Bool] {
            let via_method = dtype.encode_scalar(1.5).expect("method encode");
            let via_assoc = DType::encode_host_scalar(dtype, 1.5).expect("assoc encode");
            assert_eq!(via_method, via_assoc, "{dtype:?}");
        }
    });
}
