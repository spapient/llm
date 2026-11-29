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

    /// 名义量化位宽（块内尺度摊销未计入；平均位宽由 `block_bytes · 8 / block_len` 另算）。
    fn weight_bits(&self) -> usize;

    /// 存储侧单槽标量字节数；子字节打包类型返回 0，尺寸只由块布局推算。
    fn scalar_bytes(&self) -> usize;

    /// 解码一个块到 `out`（长度须等于 [`block_len`](Self::block_len)）；
    /// 打包格式尚未实现解包时返回 [`FrameError::UnsupportedDtype`]。
    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()>;

    /// 把一整块 f32 权重量化打包到 `out`（长度须等于 [`block_bytes`](Self::block_bytes)）；
    /// 打包格式尚未实现量化路径时返回 [`FrameError::UnsupportedDtype`]。
    fn quantize_block(&self, values: &[f32], out: &mut [u8]) -> Result<()>;
}

/// 量化 / 解包块尺寸预检；越界返回不变量错误，不在切片上 `unwrap`。
fn check_block(values: &[f32], out: &[u8], len: usize, bytes: usize) -> Result<()> {
    if values.len() != len || out.len() != bytes {
        return Err(FrameError::InvalidState(format!(
            "quant block: expected {len} values / {bytes} bytes, got {} / {}",
            values.len(),
            out.len()
        )));
    }
    Ok(())
}

/// 解包块尺寸预检：块字节数与输出权重数必须与 codec 登记一致。
fn check_dequant(codec: &dyn QuantCodec, block: &[u8], out: &[f32]) -> Result<()> {
    if block.len() != codec.block_bytes() || out.len() != codec.block_len() {
        return Err(FrameError::InvalidState(format!(
            "dequant block: expected {} bytes / {} values, got {} / {}",
            codec.block_bytes(),
            codec.block_len(),
            block.len(),
            out.len()
        )));
    }
    Ok(())
}

/// 块内绝对值最大者（尺度基数）。
fn amax(values: &[f32]) -> f32 {
    values.iter().map(|v| v.abs()).fold(0.0, f32::max)
}

/// 写出小端 f16 尺度到块内指定偏移。
fn write_f16(out: &mut [u8], at: usize, value: f32) {
    let bits = crate::dtype::float::f32_to_f16(value);
    out[at..at + 2].copy_from_slice(&bits.to_le_bytes());
}

/// 按精度取注册 codec；非量化精度或未登记变体返回 `None`。
pub fn codec(dtype: DType) -> Option<&'static dyn QuantCodec> {
    CODECS.iter().copied().find(|codec| codec.dtype() == dtype)
}

/// 解码便捷入口：按块拆分打包字节，逐块去量化到 `out`。
pub fn dequant(dtype: DType, packed: &[u8], out: &mut [f32]) -> Result<()> {
    let codec = codec(dtype).ok_or_else(|| FrameError::UnsupportedDtype(dtype.as_str()))?;
    let (block_len, block_bytes) = (codec.block_len(), codec.block_bytes());
    if !packed.len().is_multiple_of(block_bytes) {
        return Err(FrameError::Format(format!(
            "{} packed size {} is not a multiple of block {block_bytes}",
            dtype.as_str(),
            packed.len()
        )));
    }
    let expected = block_len * (packed.len() / block_bytes);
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

/// GGUF `Q8_0` 对称块：`d`(f16) + 32 个 i8，`w = d · q`；2 + 32 = 34 字节 / 32 权重。
struct Q8_0Codec;

impl QuantCodec for Q8_0Codec {
    fn dtype(&self) -> DType {
        DType::Q8_0
    }

    fn block_len(&self) -> usize {
        32
    }

    fn block_bytes(&self) -> usize {
        34
    }

    fn weight_bits(&self) -> usize {
        8
    }

    fn scalar_bytes(&self) -> usize {
        1
    }

    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        check_dequant(self, block, out)?;
        let scale = read_f16(block, 0)?;
        let q = block
            .get(2..34)
            .ok_or_else(|| FrameError::Format("q8_0 block truncated".into()))?;
        for (slot, &byte) in q.iter().enumerate() {
            out[slot] = scale * (byte as i8) as f32;
        }
        Ok(())
    }

    fn quantize_block(&self, values: &[f32], out: &mut [u8]) -> Result<()> {
        check_block(values, out, 32, 34)?;
        let scale = amax(values) / 127.0;
        write_f16(out, 0, scale);
        let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (slot, &value) in values.iter().enumerate() {
            let q = (value * inverse).round().clamp(-127.0, 127.0) as i8;
            out[2 + slot] = q as u8;
        }
        Ok(())
    }
}

/// GGUF `Q4_0` 对称块：`d`(f16) + 16 字节打包 32 个 4-bit 值，`w = d · (q − 8)`。
/// 每字节低 nibble 落前半（元素 `j`），高 nibble 落后半（元素 `j + 16`），不按字节交错。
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

    fn weight_bits(&self) -> usize {
        4
    }

    fn scalar_bytes(&self) -> usize {
        0
    }

    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        check_dequant(self, block, out)?;
        let scale = read_f16(block, 0)?;
        let qs = block
            .get(2..18)
            .ok_or_else(|| FrameError::Format("q4_0 block truncated".into()))?;
        for j in 0..16 {
            let byte = qs[j];
            out[j] = scale * ((byte & 0x0f) as f32 - 8.0);
            out[j + 16] = scale * ((byte >> 4) as f32 - 8.0);
        }
        Ok(())
    }

    fn quantize_block(&self, values: &[f32], out: &mut [u8]) -> Result<()> {
        check_block(values, out, 32, 18)?;
        let scale = amax(values) / 8.0;
        write_f16(out, 0, scale);
        let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for j in 0..16 {
            let low = (values[j] * inverse).round().clamp(-8.0, 7.0) as i16 + 8;
            let high = (values[j + 16] * inverse).round().clamp(-8.0, 7.0) as i16 + 8;
            out[2 + j] = (low as u8) | ((high as u8) << 4);
        }
        Ok(())
    }
}

/// GGUF `Q4_K` 超块：`d`(f16) + `dmin`(f16) + 12B 6-bit 尺度/零点 + 128B 4-bit 权重，
/// `w = d · sc · q − dmin · m`；256 权重 / 144 字节。迭代最优量化打包留 P2。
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

    fn weight_bits(&self) -> usize {
        4
    }

    fn scalar_bytes(&self) -> usize {
        0
    }

    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        check_dequant(self, block, out)?;
        let d = read_f16(block, 0)?;
        let dmin = read_f16(block, 2)?;
        let scales = slice_at(block, 4, 12, "q4_K scales")?;
        let qs = slice_at(block, 16, 128, "q4_K quants")?;
        let mut cursor = 0;
        let mut is = 0;
        for chunk in 0..4 {
            let (sc1, m1) = scale_min_k4(is, scales);
            let (sc2, m2) = scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let m2 = dmin * m2 as f32;
            let base = chunk * 32;
            for l in 0..32 {
                out[cursor] = d1 * (qs[base + l] & 0xF) as f32 - m1;
                cursor += 1;
            }
            for l in 0..32 {
                out[cursor] = d2 * (qs[base + l] >> 4) as f32 - m2;
                cursor += 1;
            }
            is += 2;
        }
        Ok(())
    }

    fn quantize_block(&self, _values: &[f32], _out: &mut [u8]) -> Result<()> {
        Err(FrameError::UnsupportedDtype(DType::Q4_K.as_str()))
    }
}

/// GGUF `Q6_K` 超块：`ql`(128B 低 4 位) + `qh`(64B 高 2 位) + 16B i8 分组尺度 + `d`(f16)，
/// 6-bit 无符号码减 32 映射到有符号 `[-32, 31]`，`w = d · scale · q`；256 权重 / 210 字节。
/// 迭代最优量化打包留 P2。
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

    fn weight_bits(&self) -> usize {
        6
    }

    fn scalar_bytes(&self) -> usize {
        0
    }

    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        check_dequant(self, block, out)?;
        let ql = slice_at(block, 0, 128, "q6_K ql")?;
        let qh = slice_at(block, 128, 64, "q6_K qh")?;
        let scales = slice_at(block, 192, 16, "q6_K scales")?;
        let d = read_f16(block, 208)?;
        for half in 0..2 {
            let ql_base = half * 64;
            let qh_base = half * 32;
            let sc_base = half * 8;
            let out_base = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_base + l] & 0xF) | (((qh[qh_base + l]) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[ql_base + l + 32] & 0xF) | (((qh[qh_base + l] >> 2) & 3) << 4))
                    as i32
                    - 32;
                let q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 =
                    ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) as i32 - 32;
                out[out_base + l] = d * scales[sc_base + is] as i8 as f32 * q1 as f32;
                out[out_base + l + 32] = d * scales[sc_base + is + 2] as i8 as f32 * q2 as f32;
                out[out_base + l + 64] = d * scales[sc_base + is + 4] as i8 as f32 * q3 as f32;
                out[out_base + l + 96] = d * scales[sc_base + is + 6] as i8 as f32 * q4 as f32;
            }
        }
        Ok(())
    }

    fn quantize_block(&self, _values: &[f32], _out: &mut [u8]) -> Result<()> {
        Err(FrameError::UnsupportedDtype(DType::Q6_K.as_str()))
    }
}

static CODECS: [&dyn QuantCodec; 4] = [&Q8_0Codec, &Q4_0Codec, &Q4KCodec, &Q6KCodec];

/// 块切片越界预检，返回指定区间。
fn slice_at<'a>(block: &'a [u8], at: usize, len: usize, what: &str) -> Result<&'a [u8]> {
    block
        .get(at..at + len)
        .ok_or_else(|| FrameError::Format(format!("{what} truncated")))
}

/// Q4_K 12 字节内 6-bit 尺度 / 零点解包（对齐 ggml `get_scale_min_k4`）。
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 0x3F, q[j + 4] & 0x3F)
    } else {
        let scale = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (scale, min)
    }
}

/// 读块首 2 字节小端 f16 尺度。
fn read_f16(block: &[u8], at: usize) -> Result<f32> {
    let raw = block
        .get(at..at + 2)
        .ok_or_else(|| FrameError::Format("quant block scale truncated".into()))?;
    Ok(crate::dtype::float::f16_to_f32(u16::from_le_bytes([
        raw[0], raw[1],
    ])))
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(codec_block_metadata_registered, [] {
        let cases = [
            (DType::Q8_0, 32, 34),
            (DType::Q4_0, 32, 18),
            (DType::Q4_K, 256, 144),
            (DType::Q6_K, 256, 210),
        ];
        for (dtype, len, bytes) in cases {
            let codec = codec(dtype).expect("quant codec registered");
            assert_eq!(codec.block_len(), len);
            assert_eq!(codec.block_bytes(), bytes);
        }
        assert_eq!(DType::Q4_0.bits(), 4);
        assert_eq!(DType::Q6_K.bits(), 6);
        assert!(codec(DType::F32).is_none());
    });

    crate::rstest!(q4_0_dequant_low_high_halves, [] {
        // d = 1.0（f16 0x3C00）；低 nibble 落前半，高 nibble 落后半。
        let mut block = [0u8; 18];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 0x8c; // 低 12 → elem0 = 4；高 8 → elem16 = 0
        block[3] = 0x25; // 低 5  → elem1 = −3；高 2 → elem17 = −6
        let mut out = [0.0f32; 32];
        codec(DType::Q4_0)
            .expect("q4_0")
            .dequant_block(&block, &mut out)
            .expect("dequant");
        assert!((out[0] - 4.0).abs() < 1e-6);
        assert!((out[1] + 3.0).abs() < 1e-6);
        assert!(out[16].abs() < 1e-6);
        assert!((out[17] + 6.0).abs() < 1e-6);
    });

    crate::rstest!(q8_0_dequant_signed_scale, [] {
        // d = 1.0；qs[0] = 2，qs[31] = −3（i8 0xFD）。
        let mut block = [0u8; 34];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 2;
        block[33] = 0xfd;
        let mut out = [0.0f32; 32];
        codec(DType::Q8_0)
            .expect("q8_0")
            .dequant_block(&block, &mut out)
            .expect("dequant");
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[31] + 3.0).abs() < 1e-6);
    });

    crate::rstest!(q8_0_roundtrip_within_one_step, [] {
        let mut values = [0.0f32; 32];
        values[0] = 96.0;
        values[1] = -96.0;
        values[2] = 48.0;
        values[3] = -24.0;
        let codec = codec(DType::Q8_0).expect("q8_0");
        let mut packed = vec![0u8; 34];
        codec
            .quantize_block(&values, &mut packed)
            .expect("quantize");
        let mut out = [0.0f32; 32];
        codec.dequant_block(&packed, &mut out).expect("dequant");
        let scale = 96.0 / 127.0;
        for i in 0..4 {
            assert!(
                (out[i] - values[i]).abs() <= scale + 1e-3,
                "out[{i}]={}",
                out[i]
            );
        }
    });

    crate::rstest!(q4_0_roundtrip_within_one_step, [] {
        let mut values = [0.0f32; 32];
        values[0] = 4.0;
        values[16] = -4.0;
        values[1] = 2.0;
        values[17] = -2.0;
        let codec = codec(DType::Q4_0).expect("q4_0");
        let mut packed = vec![0u8; 18];
        codec
            .quantize_block(&values, &mut packed)
            .expect("quantize");
        let mut out = [0.0f32; 32];
        codec.dequant_block(&packed, &mut out).expect("dequant");
        let scale = 4.0 / 8.0;
        for &i in &[0, 16, 1, 17] {
            assert!(
                (out[i] - values[i]).abs() <= scale + 1e-3,
                "out[{i}]={}",
                out[i]
            );
        }
    });

    crate::rstest!(quantize_all_zero_stays_zero, [] {
        let codec = codec(DType::Q8_0).expect("q8_0");
        let mut packed = vec![0u8; 34];
        codec
            .quantize_block(&[0.0; 32], &mut packed)
            .expect("quantize");
        let mut out = [0.0f32; 32];
        codec.dequant_block(&packed, &mut out).expect("dequant");
        assert!(out.iter().all(|value| value.abs() < 1e-7));
    });

    crate::rstest!(quantize_rejects_block_size_mismatch, [] {
        let codec = codec(DType::Q4_0).expect("q4_0");
        let mut packed = vec![0u8; 18];
        let result = codec.quantize_block(&[1.0, 2.0], &mut packed);
        assert!(matches!(result, Err(FrameError::InvalidState(_))));
    });

    crate::rstest!(dequant_entry_multi_block, [] {
        // 两个 Q8_0 块：d = 1.0，块内首元素 2、末元素 −3（i8 0xFD）。
        let mut packed = vec![0u8; 68];
        for block in 0..2 {
            let at = block * 34;
            packed[at] = 0x00;
            packed[at + 1] = 0x3c;
            packed[at + 2] = 2;
            packed[at + 33] = 0xfd;
        }
        let mut out = vec![0.0f32; 64];
        crate::dtype::codec::dequant(DType::Q8_0, &packed, &mut out).expect("dequant");
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[31] + 3.0).abs() < 1e-6);
        assert!((out[32] - 2.0).abs() < 1e-6);
        assert!((out[63] + 3.0).abs() < 1e-6);
    });

    crate::rstest!(dequant_rejects_block_size_mismatch, [] {
        let codec = codec(DType::Q8_0).expect("q8_0");
        let mut out = [0.0f32; 32];
        let result = codec.dequant_block(&[0u8; 33], &mut out);
        assert!(matches!(result, Err(FrameError::InvalidState(_))));
    });

    crate::rstest!(dequant_rejects_truncated_packed, [] {
        let mut out = [0.0f32; 32];
        let result = crate::dtype::codec::dequant(DType::Q8_0, &[0u8; 33], &mut out);
        assert!(matches!(result, Err(FrameError::Format(_))));
    });

    crate::rstest!(q4_k_dequant_group_scale, [] {
        // d = 1.0，dmin = 0；0 号分组尺度 1、零点 0；qs[0] 低 nibble 4 → 权重 4。
        let mut block = vec![0u8; 144];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[4] = 1;
        block[16] = 0x04;
        let mut out = [0.0f32; 256];
        codec(DType::Q4_K)
            .expect("q4_k")
            .dequant_block(&block, &mut out)
            .expect("dequant");
        assert!((out[0] - 4.0).abs() < 1e-6);
        // 高 nibble 属 1 号分组，尺度为 0 → 权重 0。
        assert!(out[32].abs() < 1e-6);
    });

    crate::rstest!(q6_k_dequant_signed_mapping, [] {
        // d = 1.0，0 号分组尺度 1；ql/qh 全 0 → 6-bit 码 0 映射到 −32。
        let mut block = vec![0u8; 210];
        block[208] = 0x00;
        block[209] = 0x3c;
        block[192] = 1;
        block[194] = 1;
        let mut out = [0.0f32; 256];
        codec(DType::Q6_K)
            .expect("q6_k")
            .dequant_block(&block, &mut out)
            .expect("dequant");
        assert!((out[0] + 32.0).abs() < 1e-6);
        assert!((out[32] + 32.0).abs() < 1e-6);
    });

    crate::rstest!(kquant_quantize_explicitly_unsupported, [] {
        let mut packed = vec![0u8; 144];
        let result = codec(DType::Q4_K)
            .expect("q4_k")
            .quantize_block(&[0.0; 256], &mut packed);
        assert!(matches!(
            result,
            Err(FrameError::UnsupportedDtype("q4_k"))
        ));
    });
}
