//! 随机数生成抽象与确定性伪随机实现（std 叶子，不回引上层）。
//!
//! [`Rng`] 端口把随机源与消费方解耦：采样、初始化、数据增强等需要可复现随机的
//! 环节只依赖端口；实现须满足 [`Send`] + [`Sync`]，可经 `Arc` 跨线程共享。
//! [`XorShift64`] 为内置确定性实现：种子固定即可复现同一条序列，状态经原子操作
//! 串行化，与采样器既有并发口径一致。

use crate::std::error::{FrameError, Result};
use std::sync::atomic::{AtomicU64, Ordering};

/// 随机源端口：产出下一个 64 位伪随机数。
///
/// 消费方只经端口取标量；`next_u32` / `next_f32` / `uniform_usize` 由默认方法
/// 派生，实现方只需提供 `next_u64`。端口要求 [`Send`] + [`Sync`]：随机句柄可被
/// 多线程共享，序列推进由实现内部串行化。
pub trait Rng: Send + Sync {
    /// 产出下一个 64 位伪随机数。
    fn next_u64(&self) -> u64;

    /// 产出下一个 32 位伪随机数（取高 32 位，避免与低位移位相关）。
    fn next_u32(&self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// 返回 `[0, 1)` 均匀浮点（53 位尾数）。
    fn next_f32(&self) -> f32 {
        let bits = self.next_u64() >> 11;
        bits as f32 / (1u64 << 53) as f32
    }

    /// 返回 `[0, len)` 均匀下标；拒绝采样消除取模偏差。`len = 0` 报内部错误。
    fn uniform_usize(&self, len: usize) -> Result<usize> {
        if len == 0 {
            return Err(FrameError::InvalidState("rng range is empty".into()));
        }
        let modulus = len as u64;
        // 拒绝区间：`MAX - 余数` 之后的取值在模除后映射到偏多的低位，重抽消除偏差；
        // 余数为 0 时阈值退化为 `MAX`，所有取值均接受，不回绕到 0。
        let threshold = u64::MAX - (u64::MAX % modulus);
        loop {
            let value = self.next_u64();
            if value <= threshold {
                return Ok((value % modulus) as usize);
            }
        }
    }
}

/// xorshift64* 确定性伪随机源；种子 `0` 经非零偏移避免落入全零死状态。
pub struct XorShift64 {
    state: AtomicU64,
}

impl XorShift64 {
    /// 由种子构造；叠加固定常数后若落入全零死状态则置 1，不抹除种子低位熵。
    pub fn new(seed: u64) -> Self {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        if state == 0 {
            state = 1;
        }
        Self {
            state: AtomicU64::new(state),
        }
    }
}

impl Default for XorShift64 {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Rng for XorShift64 {
    fn next_u64(&self) -> u64 {
        let mut x = self.state.load(Ordering::Relaxed);
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state.store(x, Ordering::Relaxed);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(rng_same_seed_reproduces_sequence, [] {
        let a = XorShift64::new(42);
        let b = XorShift64::new(42);
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
    });

    crate::rstest!(rng_different_seeds_diverge, [] {
        let a = XorShift64::new(1);
        let b = XorShift64::new(2);
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        assert_ne!(seq_a, seq_b);
    });

    crate::rstest!(zero_seed_escapes_dead_state, [] {
        let rng = XorShift64::new(0);
        assert_ne!(rng.next_u64(), 0);
        assert_ne!(rng.next_u64(), 0);
    });

    crate::rstest!(next_f32_in_unit_interval, [] {
        let rng = XorShift64::new(7);
        for _ in 0..100 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "f32 out of [0,1): {v}");
        }
    });

    crate::rstest!(uniform_usize_within_bounds, [] {
        let rng = XorShift64::new(11);
        for _ in 0..500 {
            let pick = rng.uniform_usize(5).expect("uniform");
            assert!(pick < 5, "pick out of range: {pick}");
        }
    });

    crate::rstest!(uniform_usize_rejects_empty_range, [] {
        let rng = XorShift64::default();
        assert!(rng.uniform_usize(0).is_err());
    });

    crate::rstest!(uniform_usize_unit_range_stays_zero, [] {
        // 余数为 0 的整除边界：阈值不回绕，恒返回唯一合法下标 0。
        let rng = XorShift64::new(99);
        for _ in 0..50 {
            assert_eq!(rng.uniform_usize(1).expect("unit range"), 0);
        }
    });

    crate::rstest!(rng_is_send_sync, [] {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<XorShift64>();
    });
}
