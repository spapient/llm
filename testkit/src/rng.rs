//! 确定性伪随机源：属性抽查、模糊变异与 bootstrap 重采样共用同一套可复现序列。
//!
//! [`Rng`] 为 xorshift64* 状态机；同一种子派生同一序列，失败用例可按种子复现。
//! 有界取值**取输出高位**并经拒绝采样剔除取模尾段偏置，维度 / 索引等有界选择分布均匀。
//! 不引入外部随机依赖。

/// 确定性 PRNG（xorshift64*）。
#[derive(Clone, Copy, Debug)]
pub struct Rng(u64);

impl Rng {
    /// 种子规范化：0 映射到 1，避免退化成恒定输出。
    pub fn seed(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_4300_0000_0000)
    }

    /// 取 `0..bound` 内的有界整数；`bound <= 1` 时返回 0。
    ///
    /// **只取输出最高位段**：xorshift64* 的输出是 `state * 0x2545_4300_0000_0000`，该乘法让
    /// 输出的低 40 位结构性为零——直接 `% bound` 会恒返回 0。这是曾潜伏全仓的真实缺陷：
    /// 属性层只生成 `rank=1, dim=1` 的退化形状、模糊变异恒选同一算子，整层形同虚设。
    /// 修法是按 `bound` 所需位数 `bits` 取最高的 `bits` 位（`>> (64 - bits)`），既避开零段、
    /// 又对任意 `bound` 都用满熵；随后拒绝采样剔除取模尾段，消除非 2 的幂的偏置。
    pub fn below(&mut self, bound: usize) -> usize {
        match bound {
            0 | 1 => 0,
            bound => {
                let bound = bound as u64;
                let bits = (64 - (bound - 1).leading_zeros()).max(1);
                let limit = u64::MAX - (u64::MAX % bound);
                loop {
                    let value = self.next_u64() >> (64 - bits);
                    if value < limit {
                        return (value % bound) as usize;
                    }
                }
            }
        }
    }

    /// 从固定候选集里等概挑一个。
    pub fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    // 回归用例：曾因取低位导致 below(8) 恒为 0。有界取值必须覆盖全部桶且分布均匀。
    rstest!(below_covers_every_bucket, [] {
        let mut rng = Rng::seed(0x5EED);
        let mut hist = [0usize; 8];
        for _ in 0..4096 {
            hist[rng.below(8)] += 1;
        }
        for (i, count) in hist.iter().enumerate() {
            assert!(*count > 300, "bucket {i} starved: {hist:?}");
        }
        assert!(hist.iter().all(|c| *c < 1400), "bucket over-represented: {hist:?}");
    });

    rstest!(below_small_bounds_vary, [] {
        let mut rng = Rng::seed(0x5EED);
        let seen: std::collections::HashSet<usize> = (0..256).map(|_| rng.below(4)).collect();
        assert_eq!(seen.len(), 4, "below(4) must reach every bucket");
        let seen2: std::collections::HashSet<usize> = (0..64).map(|_| rng.below(2)).collect();
        assert_eq!(seen2.len(), 2, "below(2) must reach every bucket");
    });

    rstest!(below_edge_bounds, [] {
        let mut rng = Rng::seed(1);
        assert_eq!(rng.below(0), 0);
        assert_eq!(rng.below(1), 0);
    });

    rstest!(same_seed_same_sequence, [] {
        let mut a = Rng::seed(42);
        let mut b = Rng::seed(42);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(a.below(1000), b.below(1000));
        }
    });
}
