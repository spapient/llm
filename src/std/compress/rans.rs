//! rANS 熵编码内核：直方图归一化、定点倒数转移、8 lane 状态链、频率表序列化。

use super::wire::{
    put_u16_le, put_u32_le, read_u16_le, read_u32_le, size_mismatch, take, trailing, truncated,
};
use crate::std::error::Result;

const NSYMBOLS: usize = 256;
const LOG2_M: u32 = 16;
const TOTAL_FREQ: u32 = 1 << LOG2_M;
const LUT_LEN: usize = TOTAL_FREQ as usize;
const STATE_MIN: u32 = 1 << 23;
const NLANES: usize = 8;

#[derive(Clone, Copy, Default)]
struct Entry {
    freq: u32,
    cum: u32,
    rcp: u32,
    xmax: u32,
}

struct Table {
    freq: [u32; NSYMBOLS],
    cum: [u32; NSYMBOLS + 1],
    enc: [Entry; NSYMBOLS],
}

impl Table {
    fn build(freq: [u32; NSYMBOLS]) -> Self {
        let mut cum = [0u32; NSYMBOLS + 1];
        let mut enc = [Entry::default(); NSYMBOLS];
        let mut acc = 0u32;
        for symbol in 0..NSYMBOLS {
            let f = freq[symbol];
            cum[symbol] = acc;
            acc += f;
            let rcp = if f >= 2 {
                (1u64 << 32).div_ceil(u64::from(f)) as u32
            } else {
                0
            };
            enc[symbol] = Entry {
                freq: f,
                cum: cum[symbol],
                rcp,
                xmax: ((STATE_MIN >> LOG2_M) << 8) * f,
            };
        }
        cum[NSYMBOLS] = acc;
        Self { freq, cum, enc }
    }

    /// 64 KiB 解码符号表：槽位 `[cum[s]..cum[s+1])` 填符号 `s`。
    fn symbol_lut(&self) -> Box<[u8; LUT_LEN]> {
        let mut lut = Box::new([0u8; LUT_LEN]);
        for symbol in 0..NSYMBOLS {
            let start = self.cum[symbol] as usize;
            let end = self.cum[symbol + 1] as usize;
            if start < end {
                lut[start..end].fill(symbol as u8);
            }
        }
        lut
    }
}

/// 定点 `(x / f, x % f)`：倒数乘法求商，再修正一次取整误差。
#[inline]
fn divrem(x: u32, f: u32, rcp: u32) -> (u32, u32) {
    if f == 1 {
        return (x, 0);
    }
    let q = ((u64::from(x) * u64::from(rcp)) >> 32) as u32;
    let rem = x.wrapping_sub(q * f);
    if rem >= f {
        (q - 1, rem.wrapping_add(f))
    } else {
        (q, rem)
    }
}

/// 直方图：相邻字节分流到 8 个副本打断偏斜符号的统计依赖链，再合并。
fn histogram(src: &[u8]) -> [u32; NSYMBOLS] {
    let mut lanes = [[0u32; NSYMBOLS]; NLANES];
    let (chunks, rest) = src.as_chunks::<NLANES>();
    for chunk in chunks {
        for (way, &byte) in chunk.iter().enumerate() {
            lanes[way][byte as usize] += 1;
        }
    }
    for &byte in rest {
        lanes[0][byte as usize] += 1;
    }
    let mut out = lanes[0];
    for lane in lanes.iter().skip(1) {
        for (slot, &count) in out.iter_mut().zip(lane) {
            *slot += count;
        }
    }
    out
}

/// 归一化到总和恰为 `TOTAL_FREQ`；舍入误差并入最大符号。
fn normalize(raw: &[u32; NSYMBOLS]) -> [u32; NSYMBOLS] {
    let total: u64 = raw.iter().map(|&c| u64::from(c)).sum();
    let mut freq = [0u32; NSYMBOLS];
    if total == 0 {
        freq[0] = TOTAL_FREQ;
        return freq;
    }
    let mut sum = 0i64;
    let mut max = 0usize;
    for (symbol, &count) in raw.iter().enumerate() {
        let f = if count == 0 {
            0
        } else {
            ((u64::from(count) * u64::from(TOTAL_FREQ) + total / 2) / total).max(1) as u32
        };
        freq[symbol] = f;
        sum += i64::from(f);
        if f > freq[max] {
            max = symbol;
        }
    }
    let mut diff = i64::from(TOTAL_FREQ) - sum;
    while diff > 0 {
        freq[max] += 1;
        diff -= 1;
    }
    while diff < 0 && freq[max] > 1 {
        freq[max] -= 1;
        diff += 1;
    }
    debug_assert_eq!(diff, 0, "归一化必须吸收全部舍入误差");
    freq
}

/// 写出频率表：32 字节位图 + 在场符号 `(freq - 1)` u16 小端。
fn write_freq(out: &mut Vec<u8>, freq: &[u32; NSYMBOLS]) {
    let mut bitmap = [0u8; NSYMBOLS / 8];
    for symbol in 0..NSYMBOLS {
        if freq[symbol] != 0 {
            bitmap[symbol / 8] |= 1 << (symbol % 8);
        }
    }
    out.extend_from_slice(&bitmap);
    for &f in freq {
        if f != 0 {
            put_u16_le(out, (f - 1) as u16);
        }
    }
}

/// 读回频率表并校验总和；总和不为 `TOTAL_FREQ` 即坏流。
fn read_freq(cur: &mut &[u8]) -> Result<[u32; NSYMBOLS]> {
    let bitmap = take::<{ NSYMBOLS / 8 }>(cur)?;
    let mut freq = [0u32; NSYMBOLS];
    for symbol in 0..NSYMBOLS {
        if bitmap[symbol / 8] & (1 << (symbol % 8)) != 0 {
            freq[symbol] = u32::from(read_u16_le(cur)?) + 1;
        }
    }
    let sum = freq.iter().try_fold(0u32, |acc, &f| acc.checked_add(f));
    if sum != Some(TOTAL_FREQ) {
        return Err(crate::std::error::FrameError::Format(
            "compress rans: frequency sum does not equal 65536".into(),
        ));
    }
    Ok(freq)
}

/// 编码一个符号：先把状态高位字节压入 lane 缓冲，再推进状态。
#[inline]
fn emit(buf: &mut Vec<u8>, state: &mut u32, entry: Entry) {
    while *state >= entry.xmax {
        buf.push((*state & 0xFF) as u8);
        *state >>= 8;
    }
    let (q, rem) = divrem(*state, entry.freq, entry.rcp);
    *state = (q << LOG2_M) + rem + entry.cum;
}

fn encode_lanes(src: &[u8], table: &Table) -> ([u32; NLANES], [Vec<u8>; NLANES]) {
    let mut states = [STATE_MIN; NLANES];
    let per = src.len().div_ceil(NLANES);
    let cap = per.saturating_mul(3).saturating_add(8);
    let mut bufs: [Vec<u8>; NLANES] = std::array::from_fn(|_| Vec::with_capacity(cap));
    for (i, &byte) in src.iter().enumerate() {
        let lane = i & (NLANES - 1);
        emit(&mut bufs[lane], &mut states[lane], table.enc[byte as usize]);
    }
    (states, bufs)
}

/// 压缩为自描述 rANS 帧体（不含外层标记字节）。
pub(crate) fn encode_rans(src: &[u8]) -> Vec<u8> {
    let table = Table::build(normalize(&histogram(src)));
    let (states, mut bufs) = encode_lanes(src, &table);

    let meta = 4 + NSYMBOLS / 8 + 2 * NSYMBOLS + 4 * NLANES + 4 * NLANES;
    let payload: usize = bufs.iter().map(|buf| buf.len()).sum();
    let mut out = Vec::with_capacity(meta + payload);
    put_u32_le(&mut out, u32::try_from(src.len()).unwrap_or(u32::MAX));
    write_freq(&mut out, &table.freq);
    for state in states {
        put_u32_le(&mut out, state);
    }
    for buf in &bufs {
        put_u32_le(&mut out, u32::try_from(buf.len()).unwrap_or(u32::MAX));
    }
    // 解码顺序相反：逐条翻转后再落盘。
    for buf in &mut bufs {
        buf.reverse();
        out.extend_from_slice(buf);
    }
    out
}

/// rANS 帧严格更小时返回熵编码体，否则返回原样块；`(是否熵编码, 产出体)`。
/// 单块与块级聚合共用同一条择优口径，阈值只在此处一处。
pub(crate) fn pick_entropy(block: &[u8]) -> (bool, Vec<u8>) {
    let frame = encode_rans(block);
    if frame.len() < block.len() {
        (true, frame)
    } else {
        (false, block.to_vec())
    }
}

/// 解码端重规范化：状态不足 `STATE_MIN` 时补 1–2 字节。
#[inline]
fn renorm(state: &mut u32, stream: &mut &[u8]) -> Result<()> {
    for _ in 0..2 {
        if *state >= STATE_MIN {
            return Ok(());
        }
        let Some((&byte, rest)) = stream.split_first() else {
            return Err(truncated());
        };
        *state = (*state << 8) | u32::from(byte);
        *stream = rest;
    }
    Ok(())
}

/// 解码单个符号：查表定符号，回退状态后重规范化。
#[inline]
fn decode_one(
    state: &mut u32,
    stream: &mut &[u8],
    table: &Table,
    lut: &[u8; LUT_LEN],
    dst: &mut [u8],
    at: usize,
) -> Result<()> {
    let slot = *state & (TOTAL_FREQ - 1);
    let symbol = lut[slot as usize] as usize;
    dst[at] = symbol as u8;
    *state = table.freq[symbol] * (*state >> LOG2_M) + slot - table.cum[symbol];
    renorm(state, stream)
}

/// 解码 rANS 帧体到 `dst`；`dst` 长度即期望原长。
pub(crate) fn decode_rans(body: &[u8], dst: &mut [u8]) -> Result<()> {
    let mut cur = body;
    let src_len = read_u32_le(&mut cur)? as usize;
    if src_len != dst.len() {
        return Err(size_mismatch(src_len, dst.len()));
    }
    let table = Table::build(read_freq(&mut cur)?);

    let mut states = [0u32; NLANES];
    for state in &mut states {
        *state = read_u32_le(&mut cur)?;
    }
    let mut lens = [0usize; NLANES];
    for len in &mut lens {
        *len = read_u32_le(&mut cur)? as usize;
    }
    let mut streams: [&[u8]; NLANES] = [&[]; NLANES];
    for (stream, &len) in streams.iter_mut().zip(&lens) {
        let (head, rest) = cur.split_at_checked(len).ok_or_else(truncated)?;
        *stream = head;
        cur = rest;
    }
    if !cur.is_empty() {
        return Err(trailing(cur.len()));
    }

    let lut = table.symbol_lut();
    for at in (0..dst.len()).rev() {
        let lane = at & (NLANES - 1);
        decode_one(&mut states[lane], &mut streams[lane], &table, &lut, dst, at)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::compress::support::{random, skew};

    crate::rstest!(rans_direct_skew_roundtrips, [] {
        let bytes = skew(1024);
        let frame = encode_rans(&bytes);
        let mut out = vec![0u8; bytes.len()];
        decode_rans(&frame, &mut out).expect("direct rans decode");
        assert_eq!(out, bytes);
    });

    crate::rstest!(rans_direct_wide_roundtrips, [] {
        let bytes = random(0xABCDEF, 2048);
        let frame = encode_rans(&bytes);
        let mut out = vec![0u8; bytes.len()];
        decode_rans(&frame, &mut out).expect("wide distribution direct rans decode");
        assert_eq!(out, bytes);
    });

    crate::rstest!(rans_normalize_sums_to_total, [] {
        let mut raw = [0u32; NSYMBOLS];
        raw[0] = 100;
        raw[1] = 200;
        let freq = normalize(&raw);
        assert_eq!(freq.iter().sum::<u32>(), TOTAL_FREQ);
        assert!(freq[0] > 0 && freq[1] > 0);
    });

    crate::rstest!(rans_divrem_exact_division, [] {
        assert_eq!(divrem(10, 1, 0), (10, 0));
        let f = 3u32;
        let rcp = ((1u64 << 32).div_ceil(f as u64)) as u32;
        assert_eq!(divrem(10, f, rcp), (3, 1));
    });

    crate::rstest!(rans_histogram_counts_lanes, [] {
        let src = vec![7u8; 256];
        let hist = histogram(&src);
        assert_eq!(hist[7], 256);
        assert_eq!(hist.iter().sum::<u32>(), 256);
    });
}
