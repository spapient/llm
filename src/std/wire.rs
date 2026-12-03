//! 字节线原语（纯叶子）：小端定位读、顺序游标（LE / BE）、链式写出器、对齐与长度前缀文本段。
//!
//! 上层容器 / 格式适配只经本模块读写字节，不在各自文件内手写偏移算术与 `to_le_bytes` 拼装；
//! 读取一律带越界判据，归 [`FrameError::Format`]，不在切片上 `unwrap`。

use crate::std::error::{bad, FrameError, Result};

// ── 字节 ────────────────────────────────────────────────────────────────────────

/// 字节序：游标按此解码多字节整数。写出器固定小端——本仓全部线格式写出为小端。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Endian {
    Le,
    Be,
}

fn at_array<const N: usize>(bytes: &[u8], at: usize, what: &str) -> Result<[u8; N]> {
    let end = at
        .checked_add(N)
        .ok_or_else(|| bad!("{what}: offset overflow"))?;
    if end > bytes.len() {
        return Err(bad!("{what}: truncated u{}", N * 8));
    }
    let mut arr = [0u8; N];
    arr.copy_from_slice(&bytes[at..end]);
    Ok(arr)
}

/// 定位读取小端 u16；越界返回格式错误。
pub(crate) fn le_u16(bytes: &[u8], at: usize, what: &str) -> Result<u16> {
    Ok(u16::from_le_bytes(at_array::<2>(bytes, at, what)?))
}

/// 定位读取小端 u32；越界返回格式错误。对外开放供 testkit fuzz 层回灌边界字节。
pub fn le_u32(bytes: &[u8], at: usize, what: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(at_array::<4>(bytes, at, what)?))
}

/// 定位读取小端 u64；越界返回格式错误。对外开放供 testkit fuzz 层回灌边界字节。
pub fn le_u64(bytes: &[u8], at: usize, what: &str) -> Result<u64> {
    Ok(u64::from_le_bytes(at_array::<8>(bytes, at, what)?))
}

/// 按对齐向上取整；`alignment <= 1` 时原样返回；溢出饱和到 `usize::MAX`。
#[must_use]
pub(crate) fn align_up(offset: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        return offset;
    }
    offset
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
        .unwrap_or(usize::MAX)
}

/// FNV-1a 32 位校验和；无外部依赖，条目字节损坏可被检出。
pub(crate) fn fnv1a32(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811C_9DC5u32, |hash, byte| {
        (hash ^ u32::from(*byte)).wrapping_mul(0x0100_0193)
    })
}

/// `u64` 长度前缀的 UTF-8 文本段（JSON 头 / Manifest 共用线序）：长度超上限、越过正文、 非 UTF-8 均归 `what` 标签的格式错误；返回 `(文本,
/// 文本段结束位置)`。
pub(crate) fn prefixed_text<'a>(
    bytes: &'a [u8],
    at: usize,
    cap: u64,
    what: &str,
) -> Result<(&'a str, usize)> {
    let len = le_u64(bytes, at, what)?;
    if len > cap {
        return Err(bad!("{what}: section exceeds size cap"));
    }
    let start = at + 8;
    let end = start
        .checked_add(len as usize)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| bad!("{what}: section overruns body"))?;
    let text =
        std::str::from_utf8(&bytes[start..end]).map_err(|_| bad!("{what}: section not utf-8"))?;
    Ok((text, end))
}

/// 定宽原语读取：每个方法按当前字节序解码并推进游标。
macro_rules! cursor_prims {
    ($($name:ident -> $t:ty),* $(,)?) => {
        $(pub fn $name(&mut self) -> Result<$t> {
            self.decode(<$t>::from_le_bytes, <$t>::from_be_bytes)
        })*
    };
}

/// 顺序读取游标：按 [`Endian`] 解码多字节整数，越界归格式错误并带上 `what` 标签。
pub struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    endian: Endian,
    what: &'static str,
}

impl<'a> Cursor<'a> {
    /// 小端游标；`what` 作为全部越界错误的格式标签。
    pub fn le(bytes: &'a [u8], what: &'static str) -> Self {
        Self {
            bytes,
            pos: 0,
            endian: Endian::Le,
            what,
        }
    }

    pub(crate) fn set_endian(&mut self, endian: Endian) {
        self.endian = endian;
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn seek(&mut self, pos: usize) -> Result<()> {
        if pos > self.bytes.len() {
            return Err(self.fail("seek beyond end"));
        }
        self.pos = pos;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn rest(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| self.fail("truncated"))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    cursor_prims! {
        u32 -> u32, u64 -> u64, f32 -> f32, f64 -> f64
    }

    fn decode<const N: usize, T>(
        &mut self,
        le: fn([u8; N]) -> T,
        be: fn([u8; N]) -> T,
    ) -> Result<T> {
        let raw = self.take(N)?;
        let mut buf = [0u8; N];
        buf.copy_from_slice(raw);
        Ok(if self.endian == Endian::Be {
            be(buf)
        } else {
            le(buf)
        })
    }

    /// 任意宽度（0..=8 字节）整数：按当前字节序解码，`signed` 时按符号位向高位扩展。
    pub fn int(&mut self, width: usize, signed: bool) -> Result<i64> {
        if width > 8 {
            return Err(self.fail("integer width"));
        }
        let mut buf = [0u8; 8];
        buf[..width].copy_from_slice(self.take(width)?);
        if self.endian == Endian::Be {
            buf[..width].reverse();
        }
        if signed && width > 0 && buf[width - 1] & 0x80 != 0 {
            buf[width..].fill(0xFF);
        }
        Ok(i64::from_le_bytes(buf))
    }

    /// 取 `len` 字节 UTF-8 文本并推进；非 UTF-8 归格式错误。
    pub fn text(&mut self, len: usize) -> Result<String> {
        std::str::from_utf8(self.take(len)?)
            .map(str::to_string)
            .map_err(|_| self.fail("string not utf-8"))
    }

    /// `u64` 长度前缀 + UTF-8 文本（与 [`Writer::text_len_u64`] 同一线序）。
    pub fn text_len_u64(&mut self) -> Result<String> {
        let len = self.usize()?;
        self.text(len)
    }

    /// `u64` → `usize`；超出平台宽度归格式错误。
    pub fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| self.fail("length overflow"))
    }

    /// `u32` → `usize`；与 [`Self::usize`] 同一判据，用于 32 位长度字段。
    pub fn usize32(&mut self) -> Result<usize> {
        usize::try_from(self.u32()?).map_err(|_| self.fail("length overflow"))
    }

    /// `rank` 个 `u64` 维度（GGUF / L2MF 形状线序；与 [`Writer::dims`] 对称）。
    pub fn dims(&mut self, rank: usize) -> Result<Vec<usize>> {
        (0..rank).map(|_| self.usize()).collect()
    }

    /// 读到下一处换行（含换行）为止的文本；无换行归格式错误。
    pub fn line(&mut self) -> Result<String> {
        let len = self
            .rest()
            .iter()
            .position(|&byte| byte == b'\n')
            .ok_or_else(|| self.fail("line terminator missing"))?;
        let text = self.text(len)?;
        self.take(1)?;
        Ok(text)
    }

    fn fail(&self, reason: &str) -> FrameError {
        bad!("{}: {reason}", self.what)
    }
}

/// 定宽小端写出：与 [`Cursor`] 的定宽读取对称。
macro_rules! writer_prims {
    ($($name:ident -> $t:ty),* $(,)?) => {
        $(pub fn $name(&mut self, value: $t) -> &mut Self {
            self.out.extend_from_slice(&value.to_le_bytes());
            self
        })*
    };
}

/// 小端写出器：把整数 / 字节段 / 文本按线序追加进目标缓冲，支持链式调用与对齐填充。
pub struct Writer<'a> {
    out: &'a mut Vec<u8>,
}

impl<'a> Writer<'a> {
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out }
    }

    pub fn u8(&mut self, value: u8) -> &mut Self {
        self.out.push(value);
        self
    }

    writer_prims! { u32 -> u32, u64 -> u64 }

    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.out.extend_from_slice(bytes);
        self
    }

    /// UTF-8 文本原样写出（不带长度前缀）。
    pub fn text(&mut self, text: &str) -> &mut Self {
        self.bytes(text.as_bytes())
    }

    /// `u64` 长度前缀 + UTF-8 文本（GGUF / L2MF 字符串线序）。
    pub fn text_len_u64(&mut self, text: &str) -> &mut Self {
        self.u64(text.len() as u64).text(text)
    }

    /// 形状各维按 `u64` 写出（与 [`Cursor::dims`] 对称）；秩由调用方按各自线序先写。
    pub fn dims(&mut self, shape: &[usize]) -> &mut Self {
        for dim in shape {
            self.u64(*dim as u64);
        }
        self
    }
}

// ── 区间源端口 ────────────────────────────────────────────────────────────────

/// 只读区间源：按偏移 / 长度把一段字节拷进调用方缓冲，不要求整包驻留。
///
/// 基础层通用契约：内存 / 文件 / mmap / 远程后端各自适配；上层惰性后端在此之上补
/// 空判定、并发等语义。解析中央目录等只读回路只依赖本端口，不反向绑定具体后端。
pub(crate) trait RangeSource {
    /// 源承载的总字节数。
    fn len(&self) -> usize;

    /// 把 `[offset, offset + len)` 段拷进 `out`；`out` 长度须等于 `len`。
    ///
    /// 越界、溢出或容量不符返回 [`FrameError::Format`]；读不出来由具体后端给类别。
    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── 字节 ──

    crate::rstest!(cursor_reads_le_then_switches_to_be, [] {
        let bytes = [0x01u8, 0x02, 0x03, 0x04, 0x01, 0x02];
        let mut cur = Cursor::le(&bytes, "test");
        assert_eq!(cur.int(2, false).expect("le u16"), 0x0201);
        cur.set_endian(Endian::Be);
        assert_eq!(cur.int(2, false).expect("be u16"), 0x0304);
        assert_eq!(cur.rest(), &[0x01, 0x02]);
    });

    crate::rstest!(cursor_truncation_carries_label, [] {
        let bytes = [0u8; 3];
        let mut cur = Cursor::le(&bytes, "demo");
        let err = cur.u32().expect_err("truncated");
        assert!(matches!(err, FrameError::Format(ref m) if m.starts_with("demo: ")));
        assert_eq!(cur.pos(), 0, "失败不推进游标");
    });

    crate::rstest!(cursor_int_sign_extends_and_dims_roundtrip, [] {
        let mut cur = Cursor::le(&[0xFE, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], "demo");
        assert_eq!(cur.int(1, true).expect("i8"), -2);
        assert_eq!(cur.int(2, false).expect("u16"), 1);
        assert_eq!(cur.dims(1).expect("dims"), vec![0]);
        let mut out = Vec::new();
        Writer::new(&mut out).dims(&[2, 3]);
        assert_eq!(Cursor::le(&out, "demo").dims(2).expect("dims"), vec![2, 3]);
    });

    crate::rstest!(cursor_line_consumes_terminator, [] {
        let mut cur = Cursor::le(b"torch\nrest", "demo");
        assert_eq!(cur.line().expect("line"), "torch");
        assert_eq!(cur.rest(), b"rest");
        assert!(Cursor::le(b"no-newline", "demo").line().is_err());
    });

    crate::rstest!(writer_emits_le_and_pads, [] {
        let mut out = Vec::new();
        {
            let mut w = Writer::new(&mut out);
            w.u8(1).u32(0x0403_0201).u64(8).text_len_u64("ab");
        }
        assert_eq!(&out[..13], &[1, 1, 2, 3, 4, 8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&out[13..], b"\x02\0\0\0\0\0\0\0ab");
        assert_eq!(out.len(), 23);
    });

    crate::rstest!(align_up_saturates, [] {
        assert_eq!(align_up(0, 32), 0);
        assert_eq!(align_up(1, 32), 32);
        assert_eq!(align_up(33, 1), 33);
        assert_eq!(align_up(usize::MAX - 1, 32), usize::MAX);
    });

    crate::rstest!(fnv1a32_known_vectors, [] {
        assert_eq!(fnv1a32(b""), 0x811C_9DC5);
        assert_eq!(fnv1a32(b"a"), 0xE40C_292C);
        assert_eq!(fnv1a32(b"foobar"), 0xBF9C_F968);
    });

    crate::rstest!(prefixed_text_enforces_cap_and_body, [] {
        let mut bytes = 3u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"abc");
        assert_eq!(prefixed_text(&bytes, 0, 8, "demo").expect("text"), ("abc", 11));
        assert!(prefixed_text(&bytes, 0, 2, "demo").is_err(), "超上限");
        assert!(prefixed_text(&bytes[..9], 0, 8, "demo").is_err(), "越过正文");
        bytes[8] = 0xFF;
        assert!(prefixed_text(&bytes, 0, 8, "demo").is_err(), "非 UTF-8");
    });
}
