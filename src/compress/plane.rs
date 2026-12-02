//! 平面 / 预测变换：可逆字节差分（delta）与标量宽平面分段（split / merge），结构化数据的
//! 高频集中到低位后交熵编码。
//!
//! 本模块只做长度守恒的可逆字节重排，不引入精度损失，也不分配超出输入长度的缓冲；
//! 前向与逆变换严格互逆，同一份字节往返逐位一致。SIMD 快路径与自动择优列后续档位。

use crate::std::error::{FrameError, Result};

/// 合法标量宽（字节）：1 直通、2 半精度 / 16 位整数、4 单精度 / 32 位整数。
const PLANAR_WIDTHS: [usize; 3] = [1, 2, 4];

fn check_width(width: usize) -> Result<()> {
    if PLANAR_WIDTHS.contains(&width) {
        Ok(())
    } else {
        Err(FrameError::Format(format!(
            "plane: unsupported scalar width {width}"
        )))
    }
}

/// 前向差分：`out[0] = src[0]`，`out[i] = src[i] ^ src[i-1]`。
///
/// 相邻字节相关性被压到低位差分，块状 / 渐变序列经此变换后符号分布更利于熵编码；
/// 输出长度与输入严格相等。
#[must_use]
pub fn delta_forward(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    let mut prev = 0u8;
    for &byte in src {
        out.push(byte ^ prev);
        prev = byte;
    }
    out
}

/// 逆差分：`rec[0] = dst[0]`，`rec[i] = dst[i] ^ rec[i-1]`，还原前向差分前的原字节。
#[must_use]
pub fn delta_inverse(dst: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(dst.len());
    let mut rec = 0u8;
    for &byte in dst {
        rec ^= byte;
        out.push(rec);
    }
    out
}

/// 就地逆差分：等价于 [`delta_inverse`] 但在调用方缓冲上原地还原，省一次字节拷贝。
pub fn delta_inverse_inplace(dst: &mut [u8]) {
    let mut rec = 0u8;
    for byte in dst.iter_mut() {
        *byte ^= rec;
        rec = *byte;
    }
}

/// 标量宽平面分段：把 `width` 字节标量流按字节位置拆成 `width` 条平面流。
///
/// 第 `k` 个标量的第 `j` 字节归入第 `j` 条平面；输出布局为 `plane0 ++ … ++ plane_{w-1} ++ 尾部余数`。
/// 位置重排是双射，长度守恒；`width = 1` 为恒等映射。非整除尾部原样保留，不补零、不丢字节。
pub fn split_by_width(src: &[u8], width: usize) -> Result<Vec<u8>> {
    check_width(width)?;
    let n = src.len() / width;
    let mut out = Vec::with_capacity(src.len());
    for plane in 0..width {
        for k in 0..n {
            out.push(src[k * width + plane]);
        }
    }
    out.extend_from_slice(&src[n * width..]);
    Ok(out)
}

/// 逆平面分段：按 [`split_by_width`] 布局把平面流还原成原始标量字节序。
///
/// `total_len` 即原字节总长（决定标量数与非整除尾部）；`dst` 长度须与之相等。
pub fn merge_by_width(dst: &[u8], width: usize, total_len: usize) -> Result<Vec<u8>> {
    check_width(width)?;
    if dst.len() != total_len {
        return Err(FrameError::Format(format!(
            "plane: merged buffer {} != source {total_len}",
            dst.len()
        )));
    }
    let n = total_len / width;
    let mut out = vec![0u8; total_len];
    for plane in 0..width {
        let start = plane * n;
        for k in 0..n {
            out[k * width + plane] = dst[start + k];
        }
    }
    out[n * width..].copy_from_slice(&dst[width * n..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(delta_roundtrips_bit_for_bit, [] {
        let cases: [&[u8]; 4] = [
            &[],
            &[7],
            &[1, 2, 3, 4, 5, 6],
            &(0..=255u8).collect::<Vec<_>>(),
        ];
        for src in cases {
            let transformed = delta_forward(src);
            assert_eq!(transformed.len(), src.len());
            assert_eq!(delta_inverse(&transformed), src);
            let mut in_place = transformed.clone();
            delta_inverse_inplace(&mut in_place);
            assert_eq!(in_place, src);
        }
    });

    crate::rstest!(delta_first_byte_kept_and_adjacent_differences, [] {
        let src = [0x10u8, 0x12, 0x15, 0x11];
        let out = delta_forward(&src);
        assert_eq!(out[0], 0x10);
        assert_eq!(out[1], 0x10 ^ 0x12);
        assert_eq!(out[2], 0x12 ^ 0x15);
        assert_eq!(out[3], 0x15 ^ 0x11);
    });

    crate::rstest!(delta_zero_block_stays_zero, [] {
        let src = vec![0u8; 64];
        assert_eq!(delta_forward(&src), src);
    });

    crate::rstest!(plane_split_merge_roundtrips_bit_for_bit, [] {
        let cases: [&[u8]; 5] = [
            &[],
            &[7],
            &[1, 2, 3],
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &(0..=255u8).collect::<Vec<_>>(),
        ];
        for width in PLANAR_WIDTHS {
            for src in cases {
                let split = split_by_width(src, width).expect("split");
                assert_eq!(split.len(), src.len());
                let merged = merge_by_width(&split, width, src.len()).expect("merge");
                assert_eq!(merged, src, "width {width} roundtrip");
            }
        }
    });

    crate::rstest!(plane_split_separates_scalar_positions, [] {
        // 4 字节标量 [0x10,0x20,0x30,0x40]×2：第 0 字节聚平面 0，第 3 字节聚平面 3。
        let src = [0x10u8, 0x20, 0x30, 0x40, 0x11, 0x21, 0x31, 0x41];
        let split = split_by_width(&src, 4).expect("split");
        assert_eq!(&split[..2], &[0x10, 0x11]); // 平面 0：最低字节
        assert_eq!(&split[6..], &[0x40, 0x41]); // 平面 3：最高字节
    });

    crate::rstest!(plane_split_rejects_unsupported_width, [] {
        assert!(split_by_width(&[1, 2], 3).is_err());
        assert!(merge_by_width(&[1, 2], 3, 2).is_err());
    });

    crate::rstest!(plane_merge_rejects_length_mismatch, [] {
        let split = split_by_width(&[1, 2, 3, 4], 2).expect("split");
        assert!(merge_by_width(&split, 2, 3).is_err());
    });
}
