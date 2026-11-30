//! 线序原语：定长游标读取与小端整数读写；帧 / 流通用格式化错误工厂。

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

pub(super) fn read_u16_le(cur: &mut &[u8]) -> Result<u16> {
    Ok(u16::from_le_bytes(take(cur)?))
}

pub(super) fn read_u32_le(cur: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take(cur)?))
}

pub(super) fn put_u8(out: &mut Vec<u8>, value: u8) {
    out.push(value);
}

pub(super) fn put_u16_le(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub(super) fn put_u32_le(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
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
}
