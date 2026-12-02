//! 无损字节编解码域模块（与 `shape`、`storage`、`dtype` 平级的叶子层）。
//!
//! 本层只承担「不可信字节流 ↔ 自描述帧」职责，不绑定张量 / 权重 / 设备语义；结构校验
//! （标记闭集、长度对账、频率总和、截断与尾部余量）全部在本层完成，错误归一到
//! [`crate::std::error::FrameError`]。不引入第三方压缩依赖，全程纯安全 Rust。
//!
//! 子模块按正交职责切分：
//!
//! - [`wire`]：小端游标读写与帧 / 流通用错误工厂；
//! - [`rans`]：rANS 熵编码内核；
//! - [`parallel`]：块级独立流并行聚合；
//! - [`frame`]：外层容器帧（魔数 / 版本 / 标记 / 可选校验和）。
//!
//! CRC-32 帧尾摘要属中性校验原语，留在基座 [`crate::std::crc`]，本模块向下复用、不
//! 反向持有。外层布局：`魔数 4B | 描述符 1B | 标记 1B | 块体 | 可选 CRC-32 4B`。描述符
//! 高 nibble 存版本，bit0 为帧尾校验和；标记闭集：Store 原样 / Rans 熵帧 / Zero 全零 /
//! Parallel 块级聚合（码位 3 预留给未来 tANS 重新引入，当前未分配）。[`compress`] 先判全零，再在单块 rANS 与块级
//! 聚合间择优，帧体不严格更小时回退原样存储，保证不放大输入。

mod frame;
mod parallel;
mod plane;
mod rans;
mod wire;

pub use frame::{compress, compress_with, decompress, mark_code, CodecConfig, FrameConfig};
pub use parallel::CompressParallelConfig;
pub use plane::{
    delta_forward, delta_inverse, delta_inverse_inplace, merge_by_width, split_by_width,
};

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
