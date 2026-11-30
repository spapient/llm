//! 无损字节编解码基座：定宽位打包、rANS 熵帧、块级并行聚合与帧尾 CRC-32。
//!
//! 本层只承担「不可信字节流 ↔ 自描述帧」职责，不绑定张量 / 权重 / 设备语义；结构校验
//! （标记闭集、长度对账、频率总和、截断与尾部余量）全部在本层完成，错误归一到
//! [`FrameError`]。不引入第三方压缩依赖，全程纯安全 Rust。
//!
//! 外层布局：`魔数 4B | 描述符 1B | 标记 1B | 块体 | 可选 CRC-32 4B`。描述符高 nibble
//! 存版本，bit0 为帧尾校验和；标记闭集：Store 原样 / Rans 熵帧 / Zero 全零 / Tans 保留
//! 未编译 / Parallel 块级聚合。[`compress`] 先判全零，再在单块 rANS 与块级聚合间择优，
//! 帧体不严格更小时回退原样存储，保证不放大输入。

use crate::std::error::{FrameError, Result};
use std::thread;

// ── CRC-32（IEEE 802.3 反射多项式 `0xEDB8_8320`，八路查表） ──────────────────

const POLY: u32 = 0xEDB8_8320;
static TABLE: [[u32; 256]; 8] = crc_table();

const fn crc_table() -> [[u32; 256]; 8] {
    let mut slice = [[0u32; 256]; 8];
    let mut idx = 0;
    while idx < 256 {
        let mut value = idx as u32;
        let mut bit = 0;
        while bit < 8 {
            value = (value >> 1) ^ (POLY & 0u32.wrapping_sub(value & 1));
            bit += 1;
        }
        slice[0][idx] = value;
        idx += 1;
    }
    let mut level = 1;
    while level < 8 {
        let mut idx = 0;
        while idx < 256 {
            let previous = slice[level - 1][idx];
            slice[level][idx] = (previous >> 8) ^ slice[0][(previous & 0xFF) as usize];
            idx += 1;
        }
        level += 1;
    }
    slice
}

/// 一次性摘要（初始与末态取反）。
#[must_use]
#[inline]
pub fn crc32(bytes: &[u8]) -> u32 {
    Crc32::new().update(bytes).finish()
}

/// 从已有内部状态续算分段字节；返回内部状态，取结果时再取反。
#[must_use]
#[inline]
pub fn update(mut crc: u32, bytes: &[u8]) -> u32 {
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        let head = crc ^ u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        let tail = u32::from_le_bytes([word[4], word[5], word[6], word[7]]);
        crc = TABLE[7][(head & 0xFF) as usize]
            ^ TABLE[6][((head >> 8) & 0xFF) as usize]
            ^ TABLE[5][((head >> 16) & 0xFF) as usize]
            ^ TABLE[4][(head >> 24) as usize]
            ^ TABLE[3][(tail & 0xFF) as usize]
            ^ TABLE[2][((tail >> 8) & 0xFF) as usize]
            ^ TABLE[1][((tail >> 16) & 0xFF) as usize]
            ^ TABLE[0][(tail >> 24) as usize];
    }
    for byte in rest {
        crc = TABLE[0][((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

/// 流式 CRC 状态：跨多次追加续算。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crc32 {
    state: u32,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    pub fn new() -> Self {
        Self { state: !0 }
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) -> &mut Self {
        self.state = update(self.state, bytes);
        self
    }

    #[must_use]
    #[inline]
    pub fn finish(self) -> u32 {
        !self.state
    }
}

// ── 线序原语：定长游标读取与小端整数读写，统一截断错误出口 ──────────────────────

fn truncated() -> FrameError {
    FrameError::Format("compress wire: truncated frame".into())
}

fn take<const N: usize>(cur: &mut &[u8]) -> Result<[u8; N]> {
    let (head, rest) = cur.split_first_chunk::<N>().ok_or_else(truncated)?;
    *cur = rest;
    Ok(*head)
}

fn read_u8(cur: &mut &[u8]) -> Result<u8> {
    let (head, rest) = cur.split_first().ok_or_else(truncated)?;
    *cur = rest;
    Ok(*head)
}

fn read_u16_le(cur: &mut &[u8]) -> Result<u16> {
    Ok(u16::from_le_bytes(take(cur)?))
}

fn read_u32_le(cur: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take(cur)?))
}

fn put_u8(out: &mut Vec<u8>, value: u8) {
    out.push(value);
}

fn put_u16_le(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u32_le(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

// ── 定宽位打包（LSB-first，位宽 1..=32） ──────────────────────────────────────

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

// ── rANS 熵编码内核：直方图归一化、定点倒数转移、8 lane 状态链、频率表序列化 ──────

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
        return Err(FrameError::Format(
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

// ── 块级独立流并行聚合：切块、块表索引与并发调度，熵内核复用 rANS ─────────────────

const KIND_RANS: u8 = 0;
const KIND_STORE: u8 = 1;

/// 并行聚合装配边界；字段均为输入，不在调度器内回退硬编码策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressParallelConfig {
    enabled: bool,
    block_size: usize,
    min_parallel: usize,
    max_workers: usize,
}

impl Default for CompressParallelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            block_size: 64 * 1024,
            min_parallel: 256 * 1024,
            max_workers: 0,
        }
    }
}

impl CompressParallelConfig {
    pub const MAX_WORKERS: usize = 64;

    fn validate(block_size: usize, min_parallel: usize, max_workers: usize) -> Result<()> {
        if block_size == 0 || min_parallel == 0 || max_workers > Self::MAX_WORKERS {
            return Err(FrameError::Format(format!(
                "compress parallel: invalid boundary block_size={block_size} min_parallel={min_parallel} max_workers={max_workers}"
            )));
        }
        Ok(())
    }

    pub fn new(block_size: usize, min_parallel: usize, max_workers: usize) -> Result<Self> {
        Self::validate(block_size, min_parallel, max_workers)?;
        Ok(Self {
            enabled: true,
            block_size,
            min_parallel,
            max_workers,
        })
    }

    pub(crate) fn from_fields(
        enabled: bool,
        block_size: usize,
        min_parallel: usize,
        max_workers: usize,
    ) -> Result<Self> {
        Self::validate(block_size, min_parallel, max_workers)?;
        Ok(Self {
            enabled,
            block_size,
            min_parallel,
            max_workers,
        })
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }
    #[must_use]
    pub fn block_size(&self) -> usize {
        self.block_size
    }
    #[must_use]
    pub fn min_parallel(&self) -> usize {
        self.min_parallel
    }
    #[must_use]
    pub fn max_workers(&self) -> usize {
        self.max_workers
    }
}

/// 解码块条目：载荷偏移、压缩长、原始长与块类型。
struct BlockEntry {
    payload_off: usize,
    comp_len: usize,
    orig_len: usize,
    kind: u8,
}

fn plan(src: &[u8], block_size: usize) -> Vec<(usize, usize)> {
    (0..src.len())
        .step_by(block_size)
        .map(|at| (at, block_size.min(src.len() - at)))
        .collect()
}

/// 并发 worker 数：自动取可用并行度，再与块数、上限取小；`max_workers=0` 为自动。
fn worker_count(blocks: usize, max_workers: usize) -> usize {
    if blocks <= 1 {
        return 1;
    }
    let auto = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let cap = if max_workers == 0 { auto } else { max_workers };
    cap.min(blocks).max(1)
}

fn join_or_resume<T>(handle: thread::ScopedJoinHandle<'_, T>) -> T {
    match handle.join() {
        Ok(value) => value,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// 编码单块：rANS 帧严格更小时走熵编码，否则原样存储。返回 `(kind, body)`。
fn encode_block(block: &[u8]) -> (u8, Vec<u8>) {
    let frame = encode_rans(block);
    if frame.len() < block.len() {
        (KIND_RANS, frame)
    } else {
        (KIND_STORE, block.to_vec())
    }
}

/// 编码为聚合帧体（不含外层标记）；不足并行条件或单块时返回 `None`。
pub(crate) fn encode_parallel(src: &[u8], config: &CompressParallelConfig) -> Option<Vec<u8>> {
    if src.len() < config.min_parallel {
        return None;
    }
    let ranges = plan(src, config.block_size);
    if ranges.len() < 2 {
        return None;
    }

    let blocks: Vec<&[u8]> = ranges.iter().map(|&(at, len)| &src[at..at + len]).collect();
    let workers = worker_count(blocks.len(), config.max_workers());

    let blocks = &blocks;
    let encoded: Vec<Option<(u8, Vec<u8>)>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                scope.spawn(move || {
                    (worker..blocks.len())
                        .step_by(workers)
                        .map(|index| (index, encode_block(blocks[index])))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut owned: Vec<Option<(u8, Vec<u8>)>> = (0..blocks.len()).map(|_| None).collect();
        for handle in handles {
            for (index, block) in join_or_resume(handle) {
                owned[index] = Some(block);
            }
        }
        owned
    });

    // 任一槽位未回填属调度不变量破坏；退化为单块路径，不产出错位聚合帧。
    let encoded = encoded
        .into_iter()
        .collect::<Option<Vec<(u8, Vec<u8>)>>>()?;
    let mut payload_len = 0usize;
    let entries: Vec<(u32, u32, u8)> = ranges
        .iter()
        .zip(&encoded)
        .map(|(&(_, len), (kind, body))| {
            payload_len += body.len();
            (
                u32::try_from(body.len()).unwrap_or(u32::MAX),
                u32::try_from(len).unwrap_or(u32::MAX),
                *kind,
            )
        })
        .collect();

    let meta = 4 + entries.len() * (4 + 4 + 1);
    let mut out = Vec::with_capacity(meta + payload_len);
    put_u32_le(&mut out, u32::try_from(entries.len()).unwrap_or(u32::MAX));
    for &(comp_len, orig_len, kind) in &entries {
        put_u32_le(&mut out, orig_len);
        put_u32_le(&mut out, comp_len);
        put_u8(&mut out, kind);
    }
    for (_, body) in &encoded {
        out.extend_from_slice(body);
    }
    Some(out)
}

/// 解码聚合帧体到 `dst`；`dst` 长度即期望原长。
pub(crate) fn decode_parallel(body: &[u8], dst: &mut [u8]) -> Result<()> {
    let mut cur = body;
    let block_count = read_u32_le(&mut cur)? as usize;

    // 每条目元数据 9 字节；预留容量按剩余字节上界截断，拒绝超大计数过量预留。
    let meta_cap = cur.len() / 9;
    let mut entries: Vec<BlockEntry> = Vec::with_capacity(block_count.min(meta_cap));
    let mut payload_off = 0usize;
    let mut total_orig = 0usize;
    for _ in 0..block_count {
        let orig_len = read_u32_le(&mut cur)? as usize;
        let comp_len = read_u32_le(&mut cur)? as usize;
        let kind = read_u8(&mut cur)?;
        total_orig = total_orig.checked_add(orig_len).ok_or_else(|| {
            FrameError::Format("compress parallel: original length overflow".into())
        })?;
        let next_off = payload_off.checked_add(comp_len).ok_or_else(|| {
            FrameError::Format("compress parallel: payload offset overflow".into())
        })?;
        entries.push(BlockEntry {
            payload_off,
            comp_len,
            orig_len,
            kind,
        });
        payload_off = next_off;
    }

    if total_orig != dst.len() {
        return Err(size_mismatch(total_orig, dst.len()));
    }
    if cur.len() != payload_off {
        return Err(trailing(cur.len()));
    }
    let payload = cur;

    // 前缀原始长：各块在 dst 中的起始偏移，解码前一次算定。
    let dst_off: Vec<usize> = {
        let mut off = 0usize;
        entries
            .iter()
            .map(|entry| {
                let start = off;
                off += entry.orig_len;
                start
            })
            .collect()
    };

    let workers = worker_count(block_count, 0);
    let entries = &entries;
    let dst_off = &dst_off;
    let payload = &payload;
    let outputs: Vec<(usize, Result<Vec<u8>>)> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                scope.spawn(move || {
                    (worker..block_count)
                        .step_by(workers)
                        .map(|index| {
                            let entry = &entries[index];
                            let body =
                                &payload[entry.payload_off..entry.payload_off + entry.comp_len];
                            let decoded = match entry.kind {
                                KIND_RANS => {
                                    let mut out = vec![0u8; entry.orig_len];
                                    decode_rans(body, &mut out).map(|()| out)
                                }
                                KIND_STORE => {
                                    if body.len() != entry.orig_len {
                                        Err(size_mismatch(body.len(), entry.orig_len))
                                    } else {
                                        Ok(body.to_vec())
                                    }
                                }
                                other => Err(unknown_mark(other)),
                            };
                            (index, decoded)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut owned: Vec<(usize, Result<Vec<u8>>)> = Vec::with_capacity(block_count);
        for handle in handles {
            owned.extend(join_or_resume(handle));
        }
        owned
    });

    for (index, decoded) in outputs {
        let block = decoded?;
        let entry = &entries[index];
        dst[dst_off[index]..dst_off[index] + entry.orig_len].copy_from_slice(&block);
    }
    Ok(())
}

// ── 外层容器帧 ──────────────────────────────────────────────────────────────────

const STORE: u8 = 0;
const RANS: u8 = 1;
const ZERO: u8 = 2;
const TANS: u8 = 3;
const PARALLEL: u8 = 4;

const MAGIC: [u8; 4] = [0xAD, 0x47, 0x31, 0xC0];
const VERSION: u8 = 1;
const FLAG_CHECKSUM: u8 = 0x1;

fn unknown_mark(code: u8) -> FrameError {
    FrameError::Format(format!("compress: unknown mark {code}"))
}

fn size_mismatch(declared: usize, actual: usize) -> FrameError {
    FrameError::Format(format!(
        "compress: size mismatch declared {declared}, buffer {actual}"
    ))
}

fn trailing(extra: usize) -> FrameError {
    FrameError::Format(format!("compress: {extra} trailing bytes after frame body"))
}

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
    let frame = encode_rans(src);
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

    const HEADER: usize = MAGIC.len() + 2;
    const TRAILER: usize = 4;
    const NSYMBOLS_BITS: usize = 256 / 8;

    fn roundtrip(bytes: &[u8]) -> Vec<u8> {
        let frame = compress(bytes);
        let mut out = vec![0u8; bytes.len()];
        decompress(&frame, &mut out).expect("valid frame decodes");
        out
    }

    fn mark_of(frame: &[u8]) -> u8 {
        frame[HEADER - 1]
    }

    fn random(seed: u64, len: usize) -> Vec<u8> {
        let mut next = crate::test::splitmix_bytes(seed);
        (0..len).map(|_| next()).collect()
    }

    fn skew(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| if i % 10 == 0 { (i >> 3) as u8 } else { 0 })
            .collect()
    }

    fn blocky(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i / 16) as u8).collect()
    }

    crate::rstest!(crc_frozen_vectors, [] {
        let vectors: [(&str, u32); 4] = [
            ("", 0x0000_0000),
            ("123456789", 0xCBF4_3926),
            ("a", 0xE8B7_BE43),
            ("abc", 0x3524_41C2),
        ];
        for (input, expected) in vectors {
            assert_eq!(crc32(input.as_bytes()), expected);
        }
    });

    crate::rstest!(crc_chunked_matches_one_shot, [] {
        let data: Vec<u8> = (0u8..=250).collect();
        let whole = crc32(&data);
        let mut state = !0u32;
        for chunk in data.chunks(7) {
            state = update(state, chunk);
        }
        assert_eq!(!state, whole);
        let mut streaming = Crc32::new();
        for chunk in data.chunks(7) {
            streaming.update(chunk);
        }
        assert_eq!(streaming.finish(), whole);
    });

    crate::rstest!(crc_default_matches_new, [] {
        assert_eq!(Crc32::default(), Crc32::new());
    });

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

    crate::rstest!(parallel_default_valid, [] {
        let cfg = CompressParallelConfig::default();
        assert!(cfg.enabled());
        assert_eq!(cfg.block_size(), 64 * 1024);
        assert_eq!(cfg.min_parallel(), 256 * 1024);
        assert_eq!(cfg.max_workers(), 0);
    });

    crate::rstest!(parallel_rejects_zero_boundaries, [] {
        assert!(CompressParallelConfig::new(0, 256, 2).is_err());
        assert!(CompressParallelConfig::new(1024, 0, 2).is_err());
        assert!(CompressParallelConfig::new(1024, 256, 100).is_err());
    });

    crate::rstest!(parallel_roundtrips_multi_block, [] {
        let cfg = CompressParallelConfig::new(1024, 512, 2).expect("boundaries valid");
        let bytes = skew(4096);
        let body = encode_parallel(&bytes, &cfg).expect("aggregate body produced");
        let mut out = vec![0u8; bytes.len()];
        decode_parallel(&body, &mut out).expect("aggregate decodes");
        assert_eq!(out, bytes);
    });

    crate::rstest!(parallel_mixed_kinds_roundtrip, [] {
        let cfg = CompressParallelConfig::new(777, 256, 4).expect("boundaries valid");
        let bytes = random(0xABCDEF, 3000);
        let body = encode_parallel(&bytes, &cfg).expect("aggregate body produced");
        let mut out = vec![0u8; bytes.len()];
        decode_parallel(&body, &mut out).expect("mixed aggregate decodes");
        assert_eq!(out, bytes);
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

    crate::rstest!(parallel_huge_block_count_rejected, [] {
        let mut body = Vec::new();
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut out = Vec::new();
        assert!(decode_parallel(&body, &mut out).is_err());
    });

    crate::rstest!(parallel_unknown_block_kind_rejected, [] {
        let mut body = Vec::new();
        body.extend_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.push(9);
        let mut out = Vec::new();
        assert!(decode_parallel(&body, &mut out).is_err());
    });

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
