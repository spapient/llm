//! 外层容器帧：魔数 + 版本/标志描述符 + 标记 + 块体 + 可选 CRC-32 帧尾。

use super::crc::crc32;
use super::parallel::{decode_parallel, encode_parallel, CompressParallelConfig};
use super::rans::decode_rans;
use super::wire::{put_u32_le, read_u8, size_mismatch, take, trailing, truncated, unknown_mark};
use crate::std::error::{FrameError, Result};

const STORE: u8 = 0;
const RANS: u8 = 1;
const ZERO: u8 = 2;
const TANS: u8 = 3;
const PARALLEL: u8 = 4;

const MAGIC: [u8; 4] = [0xAD, 0x47, 0x31, 0xC0];
const VERSION: u8 = 1;
const FLAG_CHECKSUM: u8 = 0x1;

/// 外层容器帧策略：是否在帧尾附挂原始内容 CRC-32。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameConfig {
    checksum: bool,
}

impl Default for FrameConfig {
    fn default() -> Self {
        Self { checksum: true }
    }
}

impl FrameConfig {
    pub fn new(checksum: bool) -> Self {
        Self { checksum }
    }

    #[must_use]
    pub fn checksum(&self) -> bool {
        self.checksum
    }
}

/// 编解码聚合配置：帧策略 + 块级并行边界。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodecConfig {
    frame: FrameConfig,
    parallel: CompressParallelConfig,
}

impl CodecConfig {
    pub fn new(frame: FrameConfig, parallel: CompressParallelConfig) -> Self {
        Self { frame, parallel }
    }

    #[must_use]
    pub fn frame(&self) -> &FrameConfig {
        &self.frame
    }

    #[must_use]
    pub fn parallel(&self) -> &CompressParallelConfig {
        &self.parallel
    }
}

/// 块标记闭集；判别式是磁盘帧首字节，不可重排。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mark {
    Store,
    Rans,
    Zero,
    Tans,
    Parallel,
}

impl Mark {
    fn from_code(code: u8) -> Result<Self> {
        match code {
            STORE => Ok(Self::Store),
            RANS => Ok(Self::Rans),
            ZERO => Ok(Self::Zero),
            TANS => Ok(Self::Tans),
            PARALLEL => Ok(Self::Parallel),
            other => Err(unknown_mark(other)),
        }
    }

    const fn code(self) -> u8 {
        match self {
            Self::Store => STORE,
            Self::Rans => RANS,
            Self::Zero => ZERO,
            Self::Tans => TANS,
            Self::Parallel => PARALLEL,
        }
    }
}

fn is_zero(src: &[u8]) -> bool {
    src.iter().all(|&byte| byte == 0)
}

/// 组装外层容器帧：魔数 + 版本/标志描述符 + 标记 + 块体 + 可选校验和。
fn wrap(mark: u8, body: Vec<u8>, checksum: Option<u32>) -> Vec<u8> {
    let flags = if checksum.is_some() { FLAG_CHECKSUM } else { 0 };
    let trailer = checksum.map_or(0, |_| 4);
    let mut out = Vec::with_capacity(MAGIC.len() + 2 + body.len() + trailer);
    out.extend_from_slice(&MAGIC);
    out.push((VERSION << 4) | flags);
    out.push(mark);
    out.extend_from_slice(&body);
    if let Some(crc) = checksum {
        put_u32_le(&mut out, crc);
    }
    out
}

/// 单块择优：rANS 帧严格更小时保留熵编码，否则原样存储。
fn compress_single(src: &[u8], checksum: Option<u32>) -> Vec<u8> {
    let frame = super::rans::encode_rans(src);
    if frame.len() < src.len() {
        wrap(RANS, frame, checksum)
    } else {
        wrap(STORE, src.to_vec(), checksum)
    }
}

/// 压缩一块字节，按 [`CodecConfig`] 在单块 rANS 与块级聚合间择优。
pub fn compress_with(src: &[u8], codec: &CodecConfig) -> Vec<u8> {
    let checksum = codec.frame().checksum().then(|| crc32(src));
    if src.is_empty() {
        return wrap(STORE, Vec::new(), checksum);
    }
    if is_zero(src) {
        return wrap(ZERO, Vec::new(), checksum);
    }
    let parallel_body = codec
        .parallel()
        .enabled()
        .then(|| encode_parallel(src, codec.parallel()))
        .flatten();
    match parallel_body {
        Some(body) if body.len() < src.len() => wrap(PARALLEL, body, checksum),
        _ => compress_single(src, checksum),
    }
}

/// 压缩一块字节：使用缺省配置。
pub fn compress(src: &[u8]) -> Vec<u8> {
    compress_with(src, &CodecConfig::default())
}

struct Opened<'a> {
    mark: Mark,
    checksum: Option<u32>,
    body: &'a [u8],
}

fn open(stored: &[u8]) -> Result<Opened<'_>> {
    let mut cur = stored;
    if take::<4>(&mut cur)? != MAGIC {
        return Err(FrameError::Format(
            "compress: foreign magic, not a container frame".into(),
        ));
    }
    let descriptor = read_u8(&mut cur)?;
    let version = descriptor >> 4;
    if version != VERSION {
        return Err(FrameError::Format(format!(
            "compress: unsupported frame version {version}"
        )));
    }
    let flags = descriptor & 0x0F;
    let mark = Mark::from_code(read_u8(&mut cur)?)?;
    let checksum = if flags & FLAG_CHECKSUM != 0 {
        if cur.len() < 4 {
            return Err(truncated());
        }
        let (body, trailer) = cur.split_at(cur.len() - 4);
        let stored = u32::from_le_bytes(trailer.try_into().map_err(|_| truncated())?);
        cur = body;
        Some(stored)
    } else {
        None
    };
    Ok(Opened {
        mark,
        checksum,
        body: cur,
    })
}

/// 解压 [`compress`] 产出的帧到 `dst`；`dst` 长度即期望原长。
pub fn decompress(stored: &[u8], dst: &mut [u8]) -> Result<()> {
    let frame = open(stored)?;
    match frame.mark {
        Mark::Store => {
            if frame.body.len() != dst.len() {
                return Err(size_mismatch(frame.body.len(), dst.len()));
            }
            dst.copy_from_slice(frame.body);
        }
        Mark::Zero => {
            if !frame.body.is_empty() {
                return Err(trailing(frame.body.len()));
            }
            dst.fill(0);
        }
        Mark::Rans => decode_rans(frame.body, dst)?,
        Mark::Tans => {
            return Err(FrameError::Format(
                "compress: tans backend reserved but not compiled".into(),
            ));
        }
        Mark::Parallel => decode_parallel(frame.body, dst)?,
    }
    if let Some(stored) = frame.checksum {
        if crc32(dst) != stored {
            return Err(FrameError::Format(
                "compress: checksum mismatch after decompress".into(),
            ));
        }
    }
    Ok(())
}

/// 读取帧标记码位，不解压帧体。
pub fn mark_code(stored: &[u8]) -> Result<u8> {
    Ok(open(stored)?.mark.code())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::compress::support::{blocky, random, skew, HEADER, NSYMBOLS_BITS, TRAILER};

    fn roundtrip(bytes: &[u8]) -> Vec<u8> {
        let frame = compress(bytes);
        let mut out = vec![0u8; bytes.len()];
        decompress(&frame, &mut out).expect("valid frame decodes");
        out
    }

    fn mark_of(frame: &[u8]) -> u8 {
        frame[HEADER - 1]
    }

    crate::rstest!(compress_block_roundtrips_bit_for_bit, [] {
        let cases: [(usize, u64); 4] = [(0, 1), (128, 7), (1024, 42), (2048, 0x9E37)];
        for (len, seed) in cases {
            let bytes = random(seed, len);
            assert_eq!(roundtrip(&bytes), bytes);
        }
    });

    crate::rstest!(compress_zero_block_uses_empty_payload, [] {
        let bytes = vec![0u8; 2048];
        let frame = compress(&bytes);
        assert_eq!(mark_of(&frame), ZERO);
        assert!(frame[HEADER..frame.len() - TRAILER].is_empty());
        let mut out = vec![1u8; bytes.len()];
        decompress(&frame, &mut out).expect("zero block decodes");
        assert_eq!(out, bytes);
    });

    crate::rstest!(compress_skewed_block_compresses_to_entropy, [] {
        let bytes = blocky(512);
        let frame = compress(&bytes);
        assert_eq!(mark_of(&frame), RANS);
        assert_eq!(roundtrip(&bytes), bytes);
    });

    crate::rstest!(compress_high_entropy_falls_back_to_store, [] {
        let bytes = random(0x9E37, 4096);
        let frame = compress(&bytes);
        assert_eq!(mark_of(&frame), STORE);
        assert_eq!(frame.len(), bytes.len() + HEADER + TRAILER);
        assert_eq!(roundtrip(&bytes), bytes);
    });

    crate::rstest!(compress_empty_input_roundtrips, [] {
        let frame = compress(&[]);
        assert_eq!(frame, wrap(STORE, Vec::new(), Some(crc32(&[]))));
        let mut out = Vec::new();
        decompress(&frame, &mut out).expect("empty frame decodes");
        assert!(out.is_empty());
    });

    crate::rstest!(compress_structured_pattern_roundtrips, [] {
        let bytes: Vec<u8> = (0..8193).map(|i| (i * 37 + i / 7) as u8).collect();
        assert_eq!(roundtrip(&bytes), bytes);
    });

    crate::rstest!(mark_code_reports_frame_mark, [] {
        let store = compress(&[]);
        assert_eq!(mark_code(&store).expect("store frame opens"), STORE);
        let rans = compress(&blocky(512));
        assert_eq!(mark_code(&rans).expect("rans frame opens"), RANS);
    });

    crate::rstest!(compress_unknown_mark_rejected, [] {
        let mut out = [0u8; 4];
        let mut frame = Vec::new();
        frame.extend_from_slice(&MAGIC);
        frame.push(VERSION << 4);
        frame.push(99);
        assert!(decompress(&frame, &mut out).is_err());
    });

    crate::rstest!(compress_foreign_bytes_rejected, [] {
        let mut out = [0u8; 4];
        assert!(decompress(&[0x00, 0x01, 0x02, 0x03, 0x00, 0x01], &mut out).is_err());
    });

    crate::rstest!(compress_unsupported_version_rejected, [] {
        let mut frame = Vec::new();
        frame.extend_from_slice(&MAGIC);
        frame.push(9 << 4);
        frame.push(STORE);
        let mut out = [0u8; 0];
        assert!(decompress(&frame, &mut out).is_err());
    });

    crate::rstest!(compress_tampered_body_checksum_rejected, [] {
        let src = vec![1u8, 2, 3, 4, 5];
        let mut frame = wrap(STORE, src.clone(), Some(crc32(&src)));
        frame[HEADER] ^= 0xFF;
        let mut out = vec![0u8; src.len()];
        assert!(decompress(&frame, &mut out).is_err());
    });

    crate::rstest!(compress_trailing_bytes_rejected, [] {
        let bytes = vec![0x3Cu8; 64];
        let mut frame = compress(&bytes);
        frame.push(0);
        let mut out = vec![0u8; bytes.len()];
        assert!(decompress(&frame, &mut out).is_err());
    });

    crate::rstest!(compress_length_mismatch_rejected, [] {
        let bytes = vec![1, 2, 3, 4, 5];
        let frame = compress(&bytes);
        let mut out = vec![0u8; 4];
        assert!(decompress(&frame, &mut out).is_err());
    });

    crate::rstest!(compress_freq_table_sum_rejected, [] {
        let bytes = skew(1024);
        let mut frame = compress(&bytes);
        assert_eq!(mark_of(&frame), RANS);
        let slot = HEADER + 4 + NSYMBOLS_BITS;
        frame[slot] = frame[slot].wrapping_add(1);
        let mut out = vec![0u8; bytes.len()];
        assert!(decompress(&frame, &mut out).is_err());
    });

    crate::rstest!(compress_entropy_body_truncated_rejected, [] {
        let bytes = skew(1024);
        let frame = compress(&bytes);
        assert_eq!(mark_of(&frame), RANS);
        let truncated = &frame[..frame.len() - 4];
        let mut out = vec![0u8; bytes.len()];
        assert!(decompress(truncated, &mut out).is_err());
    });

    crate::rstest!(parallel_below_threshold_falls_back, [] {
        let cfg = CompressParallelConfig::new(1024, 4096, 2).expect("boundaries valid");
        let codec = CodecConfig::new(FrameConfig::default(), cfg);
        let bytes = vec![0x3Cu8; 1024];
        let frame = compress_with(&bytes, &codec);
        let mut out = vec![0u8; bytes.len()];
        decompress(&frame, &mut out).expect("frame decodes");
        assert_eq!(out, bytes);
    });

    crate::rstest!(compress_parallel_body_truncated_rejected, [] {
        let cfg = CompressParallelConfig::new(1024, 512, 2).expect("boundaries valid");
        let bytes = skew(4096);
        let body = encode_parallel(&bytes, &cfg).expect("aggregate body");
        let frame = wrap(PARALLEL, body, None);
        let truncated = &frame[..frame.len() - 3];
        let mut out = vec![0u8; bytes.len()];
        assert!(decompress(truncated, &mut out).is_err());
    });
}
