//! 线序与位流原语：定长游标读取、小端整数读写、LSB-first 定宽位打包；帧 / 流通用错误工厂。

use crate::std::error::{FrameError, Result};

/// 字节流提前截断。
pub(super) fn truncated() -> FrameError {
    FrameError::Format("compress wire: truncated frame".into())
}

/// 块类型标记不在闭集内。
pub(super) fn unknown_mark(code: u8) -> FrameError {
    FrameError::Format(format!("compress: unknown mark {code}"))
}

/// 声明长度与缓冲长度对不上。
pub(super) fn size_mismatch(declared: usize, actual: usize) -> FrameError {
    FrameError::Format(format!(
        "compress: size mismatch declared {declared}, buffer {actual}"
    ))
}

/// 帧体之后残留未消费字节。
pub(super) fn trailing(extra: usize) -> FrameError {
    FrameError::Format(format!("compress: {extra} trailing bytes after frame body"))
}

pub(super) fn take<const N: usize>(cur: &mut &[u8]) -> Result<[u8; N]> {
    let (head, rest) = cur.split_first_chunk::<N>().ok_or_else(truncated)?;
    *cur = rest;
    Ok(*head)
}

pub(super) fn read_u8(cur: &mut &[u8]) -> Result<u8> {
    let (head, rest) = cur.split_first().ok_or_else(truncated)?;
    *cur = rest;
    Ok(*head)
}

/// 定宽小端读取：从游标取定长字节并按小端解码。
macro_rules! le_read {
    ($($name:ident -> $t:ty),* $(,)?) => {$(
        pub(super) fn $name(cur: &mut &[u8]) -> Result<$t> {
            Ok(<$t>::from_le_bytes(take(cur)?))
        }
    )*};
}

/// 定宽小端写出：值转小端字节追加进目标缓冲。
macro_rules! le_put {
    ($($name:ident -> $t:ty),* $(,)?) => {$(
        pub(super) fn $name(out: &mut Vec<u8>, value: $t) {
            out.extend_from_slice(&value.to_le_bytes());
        }
    )*};
}

le_read! { read_u16_le -> u16, read_u32_le -> u32 }
le_put! { put_u8 -> u8, put_u16_le -> u16, put_u32_le -> u32 }

// ── 定宽位打包（LSB-first，位宽 1..=32） ─────────────────────────────────
// 当前生产路径走 rANS 状态链序列化，位打包原语仅自测覆盖；圈入 cfg(test)，
// 不进生产二进制，也不产生 dead_code 告警。

#[cfg(test)]
const MAX_WIDTH: u8 = 32;

#[cfg(test)]
const fn code_mask(width: u8) -> u64 {
    (1u64 << width) - 1
}

#[cfg(test)]
fn width_range(width: u8) -> FrameError {
    FrameError::Format(format!("compress bits: width {width} out of 1..=32"))
}

/// 把码点按定宽压入位流；尾不满一字节的位落在最后一字节低位。
#[cfg(test)]
fn pack_bits(codes: &[u32], width: u8) -> Result<Vec<u8>> {
    if !(1..=MAX_WIDTH).contains(&width) {
        return Err(width_range(width));
    }
    let mask = code_mask(width);
    let mut out = Vec::with_capacity((codes.len() * width as usize).div_ceil(8));
    let mut acc = 0u64;
    let mut bits = 0u32;
    for &code in codes {
        acc |= (u64::from(code) & mask) << bits;
        bits += u32::from(width);
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push(acc as u8);
    }
    Ok(out)
}

/// 从位流解出 `count` 个定宽码点；码流不足截断报错。
#[cfg(test)]
fn unpack_bits(src: &[u8], count: usize, width: u8) -> Result<Vec<u32>> {
    if !(1..=MAX_WIDTH).contains(&width) {
        return Err(width_range(width));
    }
    let mut out = Vec::with_capacity(count);
    let mut acc = 0u64;
    let mut bits = 0u32;
    let mut at = 0usize;
    for _ in 0..count {
        while bits < u32::from(width) {
            let byte = src.get(at).copied().ok_or_else(truncated)?;
            acc |= u64::from(byte) << bits;
            at += 1;
            bits += 8;
        }
        out.push((acc & code_mask(width)) as u32);
        acc >>= width;
        bits -= u32::from(width);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(wire_u16_u32_little_endian_roundtrip, [] {
        let value = 0x1234_5678u32;
        let mut out = Vec::new();
        put_u16_le(&mut out, value as u16);
        put_u32_le(&mut out, value);
        let mut cur = out.as_slice();
        assert_eq!(read_u16_le(&mut cur).expect("u16 readable"), value as u16);
        assert_eq!(read_u32_le(&mut cur).expect("u32 readable"), value);
        assert!(cur.is_empty());
    });

    crate::rstest!(wire_short_cursor_rejected, [] {
        let mut cur: &[u8] = &[1, 2];
        assert!(read_u32_le(&mut cur).is_err());
        let mut cur: &[u8] = &[];
        assert!(read_u8(&mut cur).is_err());
    });

    crate::rstest!(bits_pack_roundtrips, [] {
        let cases: [(&[u32], u8); 3] = [
            (&[0, 1, 2, 3], 2),
            (&[0, 255, 128, 7], 8),
            (&[0x123456, 0xFFFFFF, 1], 24),
        ];
        for (codes, width) in cases {
            let packed = pack_bits(codes, width).expect("width valid");
            let restored = unpack_bits(&packed, codes.len(), width).expect("unpack ok");
            let mask = code_mask(width) as u32;
            assert_eq!(restored, codes.iter().map(|&code| code & mask).collect::<Vec<_>>());
        }
    });

    crate::rstest!(bits_width_accepted_or_rejected, [] {
        let cases: [(u8, bool); 4] = [(0, false), (1, true), (32, true), (33, false)];
        for (width, ok) in cases {
            assert_eq!(pack_bits(&[1, 2, 3], width).is_ok(), ok);
        }
    });

    crate::rstest!(bits_unpack_rejects_short_stream, [] {
        let src = vec![0xFFu8; 2];
        assert!(unpack_bits(&src, 4, 8).is_err());
    });
}
