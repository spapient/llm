//! 量化编解码轴：块布局（块内权重数 / 块字节数）与去量化能力按 [`DType`] 注册查表。
//!
//! 新增量化变体时只补一个 [`QuantCodec`] 实现并挂进 [`codec`] 注册表，上层尺寸推算、
//! 去量化入口随注册表派生，不再在各层 match 表里重复加臂。未实现打包解包的格式先登记
//! 块元信息，`dequant_block` 显式返回不支持错误，不静默出数。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};

/// 量化块编解码契约：固定块布局 + 块 → f32 权重解码。
pub trait QuantCodec: Send + Sync + 'static {
    /// 对应运行时精度身份键。
    fn dtype(&self) -> DType;

    /// 单块权重数。
    fn block_len(&self) -> usize;

    /// 单块打包字节数。
    fn block_bytes(&self) -> usize;

    /// 解码一个块到 `out`（长度须等于 [`block_len`](Self::block_len)）；
    /// 打包格式尚未实现解包时返回 [`FrameError::UnsupportedDtype`]。
    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()>;
}

/// 按精度取注册 codec；非量化精度或未登记变体返回 `None`。
pub fn codec(dtype: DType) -> Option<&'static dyn QuantCodec> {
    CODECS.iter().copied().find(|codec| codec.dtype() == dtype)
}

/// 解码便捷入口：按块拆分打包字节，逐块去量化到 `out`。
pub fn dequant(dtype: DType, packed: &[u8], out: &mut [f32]) -> Result<()> {
    let codec = codec(dtype)
        .ok_or_else(|| FrameError::UnsupportedDtype(dtype.as_str()))?;
    let (block_len, block_bytes) = (codec.block_len(), codec.block_bytes());
    let expected = block_len * packed.len().div_ceil(block_bytes);
    if out.len() != expected {
        return Err(FrameError::ShapeMismatch {
            expected: crate::std::shape::Shape::new(&[expected]),
            actual: crate::std::shape::Shape::new(&[out.len()]),
        });
    }
    for (block, chunk) in packed.chunks(block_bytes).zip(out.chunks_mut(block_len)) {
        codec.dequant_block(block, chunk)?;
    }
    Ok(())
}

// ── 已登记 codec ─────────────────────────────────────────────────────

struct QInt8Codec;

impl QuantCodec for QInt8Codec {
    fn dtype(&self) -> DType {
        DType::QInt8
    }

    fn block_len(&self) -> usize {
        32
    }

    fn block_bytes(&self) -> usize {
        33
    }

    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        let scale = read_half(block, 0)?;
        let q = block
            .get(2..34)
            .ok_or_else(|| FrameError::Format("qint8 block truncated".into()))?;
        for (slot, &byte) in q.iter().enumerate() {
            out[slot] = scale * (byte as i8) as f32;
        }
        Ok(())
    }
}

/// Q4_0：`d`(f16) + 16 字节打包 32 个 4-bit 无符号值，`w = d · (q − 8)`。
struct Q4_0Codec;

impl QuantCodec for Q4_0Codec {
    fn dtype(&self) -> DType {
        DType::Q4_0
    }

    fn block_len(&self) -> usize {
        32
    }

    fn block_bytes(&self) -> usize {
        18
    }

    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        let scale = read_half(block, 0)?;
        let qs = block
            .get(2..18)
            .ok_or_else(|| FrameError::Format("q4_0 block truncated".into()))?;
        for j in 0..32 {
            let byte = qs[j / 2];
            let nibble = if j % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            out[j] = scale * (nibble as f32 - 8.0);
        }
        Ok(())
    }
}

/// K-quant 超块：块元信息已登记，多级尺度解包留 P2。
struct Q4KCodec;

impl QuantCodec for Q4KCodec {
    fn dtype(&self) -> DType {
        DType::Q4_K
    }

    fn block_len(&self) -> usize {
        256
    }

    fn block_bytes(&self) -> usize {
        144
    }

    fn dequant_block(&self, _block: &[u8], _out: &mut [f32]) -> Result<()> {
        Err(FrameError::UnsupportedDtype(DType::Q4_K.as_str()))
    }
}

/// K-quant 超块：块元信息已登记，多级尺度解包留 P2。
struct Q6KCodec;

impl QuantCodec for Q6KCodec {
    fn dtype(&self) -> DType {
        DType::Q6_K
    }

    fn block_len(&self) -> usize {
        256
    }

    fn block_bytes(&self) -> usize {
        210
    }

    fn dequant_block(&self, _block: &[u8], _out: &mut [f32]) -> Result<()> {
        Err(FrameError::UnsupportedDtype(DType::Q6_K.as_str()))
    }
}

static CODECS: [&dyn QuantCodec; 4] = [
    &QInt8Codec,
    &Q4_0Codec,
    &Q4KCodec,
    &Q6KCodec,
];

/// 读块首 2 字节小端 f16 尺度。
fn read_half(block: &[u8], at: usize) -> Result<f32> {
    let raw = block
        .get(at..at + 2)
        .ok_or_else(|| FrameError::Format("quant block scale truncated".into()))?;
    Ok(half_to_f32(u16::from_le_bytes([raw[0], raw[1]])))
}

/// IEEE-754 half → f32（含次正规 / 零 / 无穷分支）。
fn half_to_f32(bits: u16) -> f32 {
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

    crate::rstest!(codec_block_metadata_registered, [] {
        let cases = [
            (DType::QInt8, 32, 33),
            (DType::Q4_0, 32, 18),
            (DType::Q4_K, 256, 144),
            (DType::Q6_K, 256, 210),
        ];
        for (dtype, len, bytes) in cases {
            let codec = codec(dtype).expect("quant codec registered");
            assert_eq!(codec.block_len(), len);
            assert_eq!(codec.block_bytes(), bytes);
        }
        assert!(codec(DType::F32).is_none());
    });

    crate::rstest!(q4_0_dequant_linear_scale, [] {
        // d = 1.0（f16 0x3C00）；首字节低 nibble = 12 → w = 4.0。
        let mut block = [0u8; 18];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 0x8c;
        let mut out = [0.0f32; 32];
        codec(DType::Q4_0)
            .expect("q4_0")
            .dequant_block(&block, &mut out)
            .expect("dequant");
        assert!((out[0] - 4.0).abs() < 1e-6);
        assert!(out[1].abs() < 1e-6);
    });

    crate::rstest!(kquant_dequant_explicitly_unsupported, [] {
        let mut out = [0.0f32; 256];
        let result = codec(DType::Q4_K)
            .expect("q4_k")
            .dequant_block(&[0u8; 144], &mut out);
        assert!(matches!(
            result,
            Err(FrameError::UnsupportedDtype("q4_k"))
        ));
    });
}
