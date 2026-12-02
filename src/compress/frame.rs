//! 外层容器帧：魔数 + 版本/标志描述符 + 标记 + 块体 + 可选 CRC-32 帧尾。

use super::parallel::{decode_parallel, encode_parallel, CompressParallelConfig};
use super::plane::{delta_forward, delta_inverse_inplace, merge_by_width, split_by_width};
use super::rans::decode_rans;
use super::wire::{put_u32_le, read_u8, size_mismatch, take, trailing, truncated, unknown_mark};
use crate::std::crc::crc32;
use crate::std::error::{FrameError, Result};

const STORE: u8 = 0;
const RANS: u8 = 1;
const ZERO: u8 = 2;
const PARALLEL: u8 = 4;

const MAGIC: [u8; 4] = [0xAD, 0x47, 0x31, 0xC0];
const VERSION: u8 = 1;
const FLAG_CHECKSUM: u8 = 0x1;
const FLAG_DELTA: u8 = 0x2;
const FLAG_PLANAR: u8 = 0x4;
const FLAG_PLANAR_WIDE: u8 = 0x8;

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

/// 编解码聚合配置：帧策略 + 块级并行边界 + 平面差分 / 标量宽平面分段预处理开关。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodecConfig {
    frame: FrameConfig,
    parallel: CompressParallelConfig,
    plane: bool,
    auto_plane: bool,
    planar: Option<usize>,
}

impl CodecConfig {
    pub fn new(frame: FrameConfig, parallel: CompressParallelConfig) -> Self {
        Self {
            frame,
            parallel,
            plane: false,
            auto_plane: false,
            planar: None,
        }
    }

    /// 开启 / 关闭前向差分预处理；默认关闭，关闭时帧布局与既有回路逐字节一致。
    #[must_use]
    pub fn with_plane(mut self, plane: bool) -> Self {
        self.plane = plane;
        self
    }

    /// 开启差分自动择优：分别编码原始与差分变体，取帧体更短者；不严格更小时回退原样。
    /// 与强制 [`with_plane`](Self::with_plane) 互斥，强制优先。
    #[must_use]
    pub fn with_auto_plane(mut self, auto_plane: bool) -> Self {
        self.auto_plane = auto_plane;
        self
    }

    /// 开启标量宽平面分段预处理：仅接受 `2` / `4` 字节标量宽；`width = 1` 为恒等，等价关闭，
    /// 其它宽度忽略为 `None`。与差分预处理互斥，平面分段优先。
    #[must_use]
    pub fn with_planar(mut self, width: usize) -> Self {
        self.planar = match width {
            2 | 4 => Some(width),
            _ => None,
        };
        self
    }

    #[must_use]
    pub fn frame(&self) -> &FrameConfig {
        &self.frame
    }

    #[must_use]
    pub fn parallel(&self) -> &CompressParallelConfig {
        &self.parallel
    }

    #[must_use]
    pub fn plane(&self) -> bool {
        self.plane
    }

    #[must_use]
    pub fn auto_plane(&self) -> bool {
        self.auto_plane
    }

    #[must_use]
    pub fn planar(&self) -> Option<usize> {
        self.planar
    }
}

/// 块标记闭集；判别式是磁盘帧首字节，不可重排。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mark {
    Store,
    Rans,
    Zero,
    Parallel,
}

impl Mark {
    fn from_code(code: u8) -> Result<Self> {
        match code {
            STORE => Ok(Self::Store),
            RANS => Ok(Self::Rans),
            ZERO => Ok(Self::Zero),
            PARALLEL => Ok(Self::Parallel),
            other => Err(unknown_mark(other)),
        }
    }

    const fn code(self) -> u8 {
        match self {
            Self::Store => STORE,
            Self::Rans => RANS,
            Self::Zero => ZERO,
            Self::Parallel => PARALLEL,
        }
    }
}

fn is_zero(src: &[u8]) -> bool {
    src.iter().all(|&byte| byte == 0)
}

/// 组装外层容器帧：魔数 + 版本/标志描述符 + 标记 + 块体 + 可选校验和。
fn wrap(mark: u8, body: Vec<u8>, checksum: Option<u32>) -> Vec<u8> {
    wrap_with(mark, body, checksum, false, None)
}

/// 组装帧并附带预处理标志；`plane` 置位表示块体经过前向差分，`planar` 登记标量宽平面分段宽度。
fn wrap_with(
    mark: u8,
    body: Vec<u8>,
    checksum: Option<u32>,
    plane: bool,
    planar: Option<usize>,
) -> Vec<u8> {
    let mut flags = if checksum.is_some() { FLAG_CHECKSUM } else { 0 };
    if plane {
        flags |= FLAG_DELTA;
    }
    if let Some(width) = planar {
        flags |= FLAG_PLANAR;
        if width == 4 {
            flags |= FLAG_PLANAR_WIDE;
        }
    }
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

/// 对一块已预处理字节编码：块级并行体严格更小时走聚合，否则单块 rANS / 原样存储择优。
fn encode_source(
    source: &[u8],
    codec: &CodecConfig,
    plane: bool,
    planar: Option<usize>,
    checksum: Option<u32>,
) -> Vec<u8> {
    let parallel_body = codec
        .parallel()
        .enabled()
        .then(|| encode_parallel(source, codec.parallel()))
        .flatten();
    match parallel_body {
        Some(body) if body.len() < source.len() => {
            wrap_with(PARALLEL, body, checksum, plane, planar)
        }
        _ => {
            let (entropy, body) = super::rans::pick_entropy(source);
            wrap_with(
                if entropy { RANS } else { STORE },
                body,
                checksum,
                plane,
                planar,
            )
        }
    }
}

/// 压缩一块字节，按 [`CodecConfig`] 在平面分段、差分预处理、单块 rANS 与块级聚合间择优。
pub fn compress_with(src: &[u8], codec: &CodecConfig) -> Vec<u8> {
    let checksum = codec.frame().checksum().then(|| crc32(src));
    if src.is_empty() {
        return wrap(STORE, Vec::new(), checksum);
    }
    if is_zero(src) {
        return wrap(ZERO, Vec::new(), checksum);
    }
    if let Some(width) = codec.planar() {
        // 宽度已在 [`CodecConfig::with_planar`] 校验为 2 / 4，split 不会失败。
        let transformed =
            split_by_width(src, width).expect("planar scalar width validated by config");
        return encode_source(&transformed, codec, false, Some(width), checksum);
    }
    if codec.plane() {
        let transformed = delta_forward(src);
        return encode_source(&transformed, codec, true, None, checksum);
    }
    if codec.auto_plane() {
        let plain = encode_source(src, codec, false, None, checksum);
        let transformed = delta_forward(src);
        let plane_frame = encode_source(&transformed, codec, true, None, checksum);
        return if plane_frame.len() < plain.len() {
            plane_frame
        } else {
            plain
        };
    }
    encode_source(src, codec, false, None, checksum)
}

/// 压缩一块字节：使用缺省配置。
pub fn compress(src: &[u8]) -> Vec<u8> {
    compress_with(src, &CodecConfig::default())
}

struct Opened<'a> {
    mark: Mark,
    checksum: Option<u32>,
    body: &'a [u8],
    plane: bool,
    planar: Option<usize>,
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
    let plane = flags & FLAG_DELTA != 0;
    let planar = if flags & FLAG_PLANAR != 0 {
        Some(if flags & FLAG_PLANAR_WIDE != 0 { 4 } else { 2 })
    } else {
        None
    };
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
        plane,
        planar,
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
        Mark::Parallel => decode_parallel(frame.body, dst)?,
    }
    if frame.plane {
        delta_inverse_inplace(dst);
    }
    if let Some(width) = frame.planar {
        let restored = merge_by_width(dst, width, dst.len())?;
        dst.copy_from_slice(&restored);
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
    use crate::compress::support::{blocky, random, skew, HEADER, NSYMBOLS_BITS, TRAILER};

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

    crate::rstest!(plane_delta_roundtrips_through_frame, [] {
        let codec = CodecConfig::default().with_plane(true);
        for bytes in [vec![1u8, 2, 3, 4, 5], blocky(256), skew(128)] {
            let frame = compress_with(&bytes, &codec);
            let mut out = vec![0u8; bytes.len()];
            decompress(&frame, &mut out).expect("plane frame decodes");
            assert_eq!(out, bytes);
        }
    });

    crate::rstest!(plane_flag_recorded_in_descriptor, [] {
        let plane = CodecConfig::default().with_plane(true);
        let framed = compress_with(&[1, 2, 3], &plane);
        assert_ne!(framed[4] & FLAG_DELTA, 0);

        let plain = compress_with(&[1, 2, 3], &CodecConfig::default());
        assert_eq!(plain[4] & FLAG_DELTA, 0);
    });

    crate::rstest!(auto_plane_roundtrips_and_falls_back_on_high_entropy, [] {
        let codec = CodecConfig::default().with_auto_plane(true);
        for bytes in [
            blocky(256),
            skew(128),
            random(0x9E37, 512),
            vec![1u8, 2, 3, 4, 5],
        ] {
            let frame = compress_with(&bytes, &codec);
            let mut out = vec![0u8; bytes.len()];
            decompress(&frame, &mut out).expect("auto plane frame decodes");
            assert_eq!(out, bytes);
        }
    });

    crate::rstest!(plane_planar_roundtrips_through_frame, [] {
        for width in [2usize, 4] {
            let codec = CodecConfig::default().with_planar(width);
            for bytes in [
                vec![1u8, 2, 3, 4, 5],
                vec![0x10, 0x20, 0x30, 0x40, 0x11, 0x21, 0x31, 0x41],
                blocky(256),
                skew(128),
                random(0x7E, 512),
            ] {
                let frame = compress_with(&bytes, &codec);
                let mut out = vec![0u8; bytes.len()];
                decompress(&frame, &mut out).expect("planar frame decodes");
                assert_eq!(out, bytes, "width {width} roundtrip");
            }
        }
    });

    crate::rstest!(plane_planar_flag_recorded_in_descriptor, [] {
        let wide = CodecConfig::default().with_planar(4);
        let framed = compress_with(&[1, 2, 3, 4], &wide);
        assert_ne!(framed[4] & FLAG_PLANAR, 0);
        assert_ne!(framed[4] & FLAG_PLANAR_WIDE, 0);

        let narrow = CodecConfig::default().with_planar(2);
        let framed = compress_with(&[1, 2, 3, 4], &narrow);
        assert_ne!(framed[4] & FLAG_PLANAR, 0);
        assert_eq!(framed[4] & FLAG_PLANAR_WIDE, 0);

        let plain = compress_with(&[1, 2, 3], &CodecConfig::default());
        assert_eq!(plain[4] & FLAG_PLANAR, 0);
        assert_eq!(plain[4] & FLAG_PLANAR_WIDE, 0);
    });

    crate::rstest!(plane_planar_rejects_unsupported_width_as_off, [] {
        // width 1 恒等、3 等非法宽度一律回落为关闭平面分段，不置标志。
        for width in [1usize, 3, 8] {
            let codec = CodecConfig::default().with_planar(width);
            assert_eq!(codec.planar(), None);
            let framed = compress_with(&[1, 2, 3, 4], &codec);
            assert_eq!(framed[4] & FLAG_PLANAR, 0);
        }
    });
}
