//! 定宽位打包（LSB-first，位宽 1..=32）。

use super::wire::truncated;
use crate::std::error::{FrameError, Result};

const MAX_WIDTH: u8 = 32;

const fn code_mask(width: u8) -> u64 {
    (1u64 << width) - 1
}

fn width_range(width: u8) -> FrameError {
    FrameError::Format(format!("compress bits: width {width} out of 1..=32"))
}

/// 把码点按定宽压入位流；尾不满一字节的位落在最后一字节低位。
pub fn pack_bits(codes: &[u32], width: u8) -> Result<Vec<u8>> {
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
pub fn unpack_bits(src: &[u8], count: usize, width: u8) -> Result<Vec<u32>> {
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
