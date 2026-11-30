//! 无损字节编解码基座：定宽位打包、rANS 熵帧、块级并行聚合与帧尾 CRC-32。
//!
//! 本层只承担「不可信字节流 ↔ 自描述帧」职责，不绑定张量 / 权重 / 设备语义；结构校验
//! （标记闭集、长度对账、频率总和、截断与尾部余量）全部在本层完成，错误归一到
//! [`FrameError`]。不引入第三方压缩依赖，全程纯安全 Rust。
//!
//! 子模块按正交职责切分：
//!
//! - [`crc`]：CRC-32 八路查表摘要；
//! - [`wire`]：小端游标读写、定宽位打包与帧/流通用错误工厂；
//! - [`rans`]：rANS 熵编码内核；
//! - [`parallel`]：块级独立流并行聚合；
//! - [`frame`]：外层容器帧（魔数 / 版本 / 标记 / 可选校验和）。
//!
//! 外层布局：`魔数 4B | 描述符 1B | 标记 1B | 块体 | 可选 CRC-32 4B`。描述符高 nibble
//! 存版本，bit0 为帧尾校验和；标记闭集：Store 原样 / Rans 熵帧 / Zero 全零 / Tans 保留
//! 未编译 / Parallel 块级聚合。[`compress`] 先判全零，再在单块 rANS 与块级聚合间择优，
//! 帧体不严格更小时回退原样存储，保证不放大输入。

mod crc;
mod frame;
mod parallel;
mod rans;
mod wire;

pub use crc::{crc32, Crc32};
pub use frame::{compress, compress_with, decompress, mark_code, CodecConfig, FrameConfig};
pub use parallel::CompressParallelConfig;
pub use wire::{pack_bits, unpack_bits};

#[cfg(test)]
mod support {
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
}
