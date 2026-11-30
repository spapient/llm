//! 压缩子模块测试共享辅助（仅测试编译）。

/// 帧头长度：魔数 4B + 描述符 1B + 标记 1B。
pub(crate) const HEADER: usize = 4 + 2;
/// CRC-32 帧尾长度。
pub(crate) const TRAILER: usize = 4;
/// 频率表位图段长度：256 符号 / 8。
pub(crate) const NSYMBOLS_BITS: usize = 256 / 8;

pub(crate) fn random(seed: u64, len: usize) -> Vec<u8> {
    let mut next = crate::test::splitmix_bytes(seed);
    (0..len).map(|_| next()).collect()
}

pub(crate) fn skew(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| if i % 10 == 0 { (i >> 3) as u8 } else { 0 })
        .collect()
}

pub(crate) fn blocky(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i / 16) as u8).collect()
}
