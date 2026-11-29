//! 基准测量原语：轮次配置与逐轮时长样本统计，供 bench / iai 两个 harness 共用。
//!
//! 本层只持有与被测业务无关的计时原语：环境变量轮次覆盖、时长样本收集与 min / median /
//! mean / max 纳秒汇总；用例契约、报告格式与登记宏归各 harness 自身，避免两套 harness 各抄
//! 一份统计逻辑。计时走 [`std::time::Instant`]，不引 criterion / iai 等外部基准框架。

use std::time::{Duration, Instant};

/// 读取基准轮次环境变量；缺失、非法或小于 1 时回退缺省值（至少跑 1 轮）。
pub fn rounds(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
        .max(1)
}

/// 计时一次例程并返回墙钟耗时；例程产出由调用方以 `let _ =` 约束消除，黑盒防优化留 P2。
pub fn time_once<F: FnOnce()>(routine: F) -> Duration {
    let start = Instant::now();
    routine();
    start.elapsed()
}

/// 逐轮时长样本集合；收集与统计分离，不绑定具体 harness 的报告口径。
#[derive(Clone, Debug, Default)]
pub struct Samples {
    durations: Vec<Duration>,
}

impl Samples {
    /// 按预期轮次预留容量，避免收集期重复扩容。
    pub fn with_capacity(iterations: usize) -> Self {
        Self {
            durations: Vec::with_capacity(iterations),
        }
    }

    /// 纳入一轮耗时。
    pub fn push(&mut self, elapsed: Duration) {
        self.durations.push(elapsed);
    }

    /// 均值纳秒；空样本返回 0。
    pub fn mean_ns(&self) -> u64 {
        if self.durations.is_empty() {
            return 0;
        }
        let total: Duration = self.durations.iter().sum();
        (total.as_nanos() as u64) / self.durations.len() as u64
    }

    /// 最小单轮纳秒；空样本返回 0。
    pub fn min_ns(&self) -> u64 {
        self.durations
            .iter()
            .map(|duration| duration.as_nanos() as u64)
            .min()
            .unwrap_or(0)
    }

    /// 最大单轮纳秒；空样本返回 0。
    pub fn max_ns(&self) -> u64 {
        self.durations
            .iter()
            .map(|duration| duration.as_nanos() as u64)
            .max()
            .unwrap_or(0)
    }

    /// 中位纳秒；偶数样本取中间两档纳秒均值；空样本返回 0。
    pub fn median_ns(&self) -> u64 {
        if self.durations.is_empty() {
            return 0;
        }
        let mut sorted = self.durations.clone();
        sorted.sort_unstable();
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[mid].as_nanos() as u64
        } else {
            let lower = sorted[mid - 1].as_nanos();
            let upper = sorted[mid].as_nanos();
            ((lower + upper) / 2) as u64
        }
    }
}
