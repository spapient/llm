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

    pub fn is_quantized(&self) -> bool {
        crate::dtype::codec::codec(*self).is_some()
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
}
