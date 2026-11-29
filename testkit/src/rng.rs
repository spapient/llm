//! 确定性伪随机源：属性抽查、模糊变异与 bootstrap 重采样共用同一套可复现序列。
//!
//! [`Rng`] 为 xorshift64* 状态机；同一种子派生同一序列，失败用例可按种子复现。
//! 取值经拒绝采样剔除取模尾段偏置，维度 / 索引等有界选择分布均匀。不引入外部随机依赖。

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
    /// 拒绝采样剔除超出完整模数区间的尾段，消除取模在 `bound` 非 2 的幂时的分布偏置。
    pub fn below(&mut self, bound: usize) -> usize {
        match bound {
            0 | 1 => 0,
            bound => {
                let bound = bound as u64;
                let limit = u64::MAX - (u64::MAX % bound);
                loop {
                    let value = self.next_u64();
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
