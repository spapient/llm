//! 基准测量原语：防优化采样、分位汇总、吞吐换算与确定性区间统计。
//!
//! 本层只持有与被测业务无关的计时 / 统计原语：环境变量轮次覆盖、逐轮样本采集、
//! min / max / mean 与分位档位汇总、速率换算，以及固定种子的 bootstrap 置信区间与
//! A/B 门槛裁决。用例契约、报告格式与登记宏归各 harness 自身，避免两套 harness 各抄一份。
//!
//! 计时走 [`std::time::Instant`]；routine 返回值经 [`black_box`] 防止 release 下被优化消除；
//! 不引 criterion / iai 等外部基准框架。

use std::hint::black_box;
use std::time::{Duration, Instant};

use crate::rng::Rng;

/// 中位延迟分位（50%）。
pub const P50: f64 = 0.50;
/// 95 分位延迟。
pub const P95: f64 = 0.95;
/// 99 分位尾延迟。
pub const P99: f64 = 0.99;
/// 99.9 分位尾延迟（p999）。
pub const P999: f64 = 0.999;

/// 标准尾延迟档位：中位、95、99、99.9 分位；调用方可另传切片覆盖这套默认档。
pub const STANDARD_QUANTILES: [f64; 4] = [P50, P95, P99, P999];

/// 每 GiB 的字节数（`2^30`）；带宽换算按二进制 Mi/Gi 口径，避免十进制 GB 与二进制 GiB 混用。
pub const BYTES_PER_GIB: f64 = (1u64 << 30) as f64;

/// 读取基准轮次环境变量；缺失、非法或小于 1 时回退缺省值（至少跑 1 轮）。
pub fn rounds(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
        .max(1)
}

/// 逐轮执行 `routine` 并采集单次耗时；先跑 `warmup` 轮预热（不计入样本），再采集 `rounds` 个样本。
///
/// 每轮耗时由独立的 `Instant` 边界包裹，轮次间不批量聚合计时；routine 返回值经
/// [`black_box`] 逃逸优化器视野，避免无副作用待测代码在 release 下被消除。返回样本保持
/// 采集顺序，分位汇总时再排序。
pub fn sample<F: FnMut() -> R, R>(mut routine: F, rounds: usize, warmup: usize) -> Vec<Duration> {
    for _ in 0..warmup {
        routine();
    }
    (0..rounds)
        .map(|_| {
            let start = Instant::now();
            let value = routine();
            let elapsed = start.elapsed();
            black_box(value);
            elapsed
        })
        .collect()
}

/// 按迭代序号驱动一轮待测步骤的采样闭包；序号在暖身后自增，供 bench / iai 共用同一计数口径。
///
/// 与 [`sample`] 的区别：步骤只吃当前轮次 `iter`、无返回值，计数由本原语持有，
/// 避免两个 harness 各写一遍 `iter += 1` 的闭包样板。
pub fn sample_step<F: FnMut(u64)>(mut step: F, rounds: usize, warmup: usize) -> Vec<Duration> {
    let mut iter = 0_u64;
    sample(
        || {
            step(iter);
            iter += 1;
        },
        rounds,
        warmup,
    )
}

/// 样本在给定比例（`0..=1`）处的线性插值分位；空样本返回 [`Duration::ZERO`]。
///
/// 输入须已按升序排序，本函数不复制排序；比例越界时夹到 `[0, 1]`。插值在相邻两样本间按
/// 纳秒浮点线性混合，落回非负时长。
pub fn percentile(sorted: &[Duration], ratio: f64) -> Duration {
    let Some(&first) = sorted.first() else {
        return Duration::ZERO;
    };
    if sorted.len() == 1 {
        return first;
    }
    let position = ratio.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(sorted.len() - 1);
    lerp(sorted[lower], sorted[upper], position - lower as f64)
}

/// 按给定档位批量计算分位；档位与返回结果一一对应，顺序沿用 `ratios`。输入须已升序。
pub fn percentiles(sorted: &[Duration], ratios: &[f64]) -> Vec<Duration> {
    ratios
        .iter()
        .map(|&ratio| percentile(sorted, ratio))
        .collect()
}

/// 两时长按 `t ∈ [0,1]` 线性插值；以纳秒浮点混合，结果夹回非负。
fn lerp(a: Duration, b: Duration, t: f64) -> Duration {
    let nanos = a.as_nanos() as f64 + t * (b.as_nanos() as f64 - a.as_nanos() as f64);
    Duration::from_nanos(nanos.max(0.0) as u64)
}

/// 延迟分布汇总：最小、最大、算术均值与按配置档位计算的分位列表；空样本返回 `None`。
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// 最快样本。
    pub min: Duration,
    /// 最慢样本。
    pub max: Duration,
    /// 算术平均延迟。
    pub mean: Duration,
    /// `(档位比例, 分位时长)`，对齐调用方传入的档位顺序。
    pub quantiles: Vec<(f64, Duration)>,
}

impl Summary {
    /// 按调用方给定档位汇总；拷贝一份排序，不改动调用方样本顺序。空样本返回 `None`。
    pub fn summarize(samples: &[Duration], ratios: &[f64]) -> Option<Self> {
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let min = *sorted.first()?;
        let max = *sorted.last()?;
        let count = sorted.len() as f64;
        let total_nanos: f64 = sorted.iter().map(|d| d.as_nanos() as f64).sum::<f64>();
        let mean = Duration::from_nanos((total_nanos / count).max(0.0) as u64);
        let values = percentiles(&sorted, ratios);
        let quantiles = ratios.iter().copied().zip(values).collect();
        Some(Self {
            min,
            max,
            mean,
            quantiles,
        })
    }

    /// 按 [`STANDARD_QUANTILES`] 标准档位汇总的便捷入口。
    pub fn summarize_standard(samples: &[Duration]) -> Option<Self> {
        Self::summarize(samples, &STANDARD_QUANTILES)
    }

    /// 取中位（P50）分位；汇总时未登记 P50 档则回退均值。
    pub fn median(&self) -> Duration {
        self.quantiles
            .iter()
            .find(|&(ratio, _)| (*ratio - P50).abs() < f64::EPSILON)
            .map(|(_, d)| *d)
            .unwrap_or(self.mean)
    }
}

/// 单次 routine 调用的工作量口径：操作数与缓冲字节；thr 速率换算的分子来源。
///
/// `ops` 按族语义登记（逐元素 1/元素、GEMM 为 MAC 数等），`bytes` 为输入加输出缓冲字节；
/// 两值相互独立，未声明的口径保持 0，不补零速率。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Workload {
    /// 每轮完成的操作数（MAC/元素/次）。
    pub ops: u64,
    /// 每轮搬运的字节数。
    pub bytes: u64,
}

/// 吞吐报告：单流 ops/s、bytes/s 与二进制 GiB/s；不包含并发饱和口径。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrReport {
    pub ops_per_sec: f64,
    pub bytes_per_sec: f64,
    pub gibibytes_per_sec: f64,
}

/// 每秒完成操作数 `ops / elapsed`；耗时为零时返回 [`f64::INFINITY`]。
pub fn ops_per_sec(ops: u64, elapsed: Duration) -> f64 {
    rate(ops as f64, elapsed)
}

/// 每秒处理字节数 `bytes / elapsed`；耗时为零时返回 [`f64::INFINITY`]。
pub fn bytes_per_sec(bytes: u64, elapsed: Duration) -> f64 {
    rate(bytes as f64, elapsed)
}

/// 把字节速率换算为 GiB/s（二进制 `2^30` 口径）。
pub fn gibibytes_per_sec(bytes_per_sec: f64) -> f64 {
    bytes_per_sec / BYTES_PER_GIB
}

/// 工作量除以耗时秒数；零耗时记为无穷大，避免除零回退到零速率。
fn rate(work: f64, elapsed: Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 {
        f64::INFINITY
    } else {
        work / secs
    }
}

/// 工作量累乘与速率换算的纯函数：与墙钟采样解耦，便于单测固定耗时核对缩放口径。
pub fn report_thr(work: Workload, rounds: u64, elapsed: Duration) -> ThrReport {
    let ops = rounds.saturating_mul(work.ops);
    let bytes = rounds.saturating_mul(work.bytes);
    let bytes_per_sec = bytes_per_sec(bytes, elapsed);
    ThrReport {
        ops_per_sec: ops_per_sec(ops, elapsed),
        bytes_per_sec,
        gibibytes_per_sec: gibibytes_per_sec(bytes_per_sec),
    }
}

/// 时长自适应单位格式化：ns / µs / ms / s；纯展示，不参与统计。
pub fn fmt_duration(d: Duration) -> String {
    let nanos = d.as_nanos();
    match nanos {
        ..1_000 => format!("{nanos}ns"),
        1_000..1_000_000 => format!("{:.1}µs", nanos as f64 / 1_000.0),
        1_000_000..1_000_000_000 => format!("{:.2}ms", nanos as f64 / 1_000_000.0),
        _ => format!("{:.2}s", d.as_secs_f64()),
    }
}

/// 分位比例档位标签：标准档映射 `p50/p95/p99/p999`，其余按百分比保留一位小数。
pub fn quantile_label(ratio: f64) -> String {
    match ratio {
        P50 => "p50".to_string(),
        P95 => "p95".to_string(),
        P99 => "p99".to_string(),
        P999 => "p999".to_string(),
        other => format!("p{:.1}", other * 100.0),
    }
}

/// 把汇总分位拼成报告行尾串：`p50=.. p95=.. p99=.. p999=..`，档位顺序沿用汇总清单。
///
/// bench 与 iai 报告行共用同一套分位标签 / 单位口径，避免两层各抄一遍拼接映射。
pub fn quantiles_tail(summary: &Summary) -> String {
    summary
        .quantiles
        .iter()
        .map(|&(ratio, duration)| format!("{}={}", quantile_label(ratio), fmt_duration(duration)))
        .collect::<Vec<_>>()
        .join(" ")
}

// ── 区间统计：确定性 bootstrap 重采样与 A/B 门槛裁决 ──────────────────────────

/// 重采样统计量：从一轮样本提取汇总值（中位 / 均值），供 bootstrap 重复估计。
pub type Statistic = fn(&[Duration]) -> Duration;

/// 中位延迟统计量（P50）。
pub fn median_stat(samples: &[Duration]) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    percentile(&sorted, P50)
}

/// 算术均值统计量；空样本返回零时长。
pub fn mean_stat(samples: &[Duration]) -> Duration {
    if samples.is_empty() {
        return Duration::ZERO;
    }
    let total: f64 = samples.iter().map(|d| d.as_nanos() as f64).sum::<f64>();
    Duration::from_nanos((total / samples.len() as f64).max(0.0) as u64)
}

/// 有放回重采样一份同长样本序列；索引由 `rng` 按序产生，序列可复现。
fn resample(rng: &mut Rng, samples: &[Duration]) -> Vec<Duration> {
    (0..samples.len())
        .map(|_| samples[rng.below(samples.len())])
        .collect()
}

/// 单样本集的 bootstrap 置信区间：点估计与重采样分布的双侧分位界。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootstrapCi {
    /// 原样本统计量点估计。
    pub estimate: Duration,
    /// 区间下界（低延迟侧）。
    pub low: Duration,
    /// 区间上界（高延迟侧）。
    pub high: Duration,
}

/// 对单样本集做有放回重采样，估计 `stat` 的双侧置信区间。
///
/// `rounds` 为重采样次数；`seed` 固定随机序列；`confidence` 取 `0..=1`（如 0.95）。
/// 样本为空返回 `None`；单样本或零轮次区间退化为点估计。
pub fn bootstrap_ci(
    samples: &[Duration],
    stat: Statistic,
    rounds: usize,
    seed: u64,
    confidence: f64,
) -> Option<BootstrapCi> {
    if samples.is_empty() {
        return None;
    }
    let estimate = stat(samples);
    if rounds == 0 || samples.len() == 1 {
        return Some(BootstrapCi {
            estimate,
            low: estimate,
            high: estimate,
        });
    }
    let mut rng = Rng::seed(seed);
    let mut boot: Vec<Duration> = (0..rounds)
        .map(|_| stat(&resample(&mut rng, samples)))
        .collect();
    boot.sort_unstable();
    let (low, high) = two_tailed(&boot, confidence);
    Some(BootstrapCi {
        estimate,
        low,
        high,
    })
}

/// A/B 裁决方向：候选相对基线是否越过预登记的改善 / 退化门槛。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    /// 改善区间下界高于改善门槛。
    Improved,
    /// 退化区间上界低于负向门槛。
    Regressed,
    /// 区间跨门槛，样本不足以裁决。
    Inconclusive,
}

/// 两组延迟样本的对比区间与裁决；`delta = baseline − candidate`，正值表示候选更快。
///
/// 差值可正可负，故区间与点估计以有符号纳秒承载（`Duration` 不表达负时长）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompareCi {
    /// 点估计差值纳秒（基线减候选；正为改善）。
    pub delta_ns: i64,
    /// 差值区间下界纳秒。
    pub low_ns: i64,
    /// 差值区间上界纳秒。
    pub high_ns: i64,
    /// 门槛裁决结论。
    pub decision: Decision,
}

/// 对比基线与候选两组延迟样本，配对 bootstrap 差值区间并按门槛裁决。
///
/// `gate` 为采样前登记的最小有效改善时长（非负）；区间下界超过 `gate` 判改善，上界低于
/// `−gate` 判退化，其余为 [`Decision::Inconclusive`]。任一组为空返回 `None`。
pub fn compare_latency(
    baseline: &[Duration],
    candidate: &[Duration],
    stat: Statistic,
    rounds: usize,
    seed: u64,
    confidence: f64,
    gate: Duration,
) -> Option<CompareCi> {
    if baseline.is_empty() || candidate.is_empty() {
        return None;
    }
    let base_ns = stat(baseline).as_nanos() as i64;
    let cand_ns = stat(candidate).as_nanos() as i64;
    let delta_ns = base_ns - cand_ns;
    let (low_ns, high_ns) = paired_diff_bounds(
        baseline, candidate, stat, rounds, seed, confidence, delta_ns,
    );
    let decision = decide(low_ns, high_ns, gate.as_nanos() as i64);
    Some(CompareCi {
        delta_ns,
        low_ns,
        high_ns,
        decision,
    })
}

/// 配对 bootstrap 差值区间；零轮次退化为点估计差值。
fn paired_diff_bounds(
    baseline: &[Duration],
    candidate: &[Duration],
    stat: Statistic,
    rounds: usize,
    seed: u64,
    confidence: f64,
    delta_ns: i64,
) -> (i64, i64) {
    if rounds == 0 {
        return (delta_ns, delta_ns);
    }
    let mut rng = Rng::seed(seed);
    let mut diffs: Vec<i64> = (0..rounds)
        .map(|_| {
            let b = resample(&mut rng, baseline);
            let c = resample(&mut rng, candidate);
            stat(&b).as_nanos() as i64 - stat(&c).as_nanos() as i64
        })
        .collect();
    diffs.sort_unstable();
    two_tailed_i64(&diffs, confidence)
}

/// 按预登记门槛裁决差值区间：下界越过正门槛改善，上界跌破负门槛退化，否则不确定。
fn decide(low_ns: i64, high_ns: i64, gate_ns: i64) -> Decision {
    if low_ns > gate_ns {
        Decision::Improved
    } else if high_ns < -gate_ns {
        Decision::Regressed
    } else {
        Decision::Inconclusive
    }
}

/// 双侧分位界（有符号纳秒）：输入须已升序；`confidence` 裁剪到 `0..=1`。
fn two_tailed_i64(sorted: &[i64], confidence: f64) -> (i64, i64) {
    let alpha = (1.0 - confidence.clamp(0.0, 1.0)).max(0.0);
    let low = percentile_i64(sorted, alpha / 2.0);
    let high = percentile_i64(sorted, 1.0 - alpha / 2.0);
    (low, high)
}

/// 有符号纳秒线性插值分位；空样本返回 0。
fn percentile_i64(sorted: &[i64], ratio: f64) -> i64 {
    let Some(&first) = sorted.first() else {
        return 0;
    };
    if sorted.len() == 1 {
        return first;
    }
    let position = ratio.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(sorted.len() - 1);
    let t = position - lower as f64;
    let lo = sorted[lower];
    let hi = sorted[upper];
    lo + ((hi - lo) as f64 * t).round() as i64
}

/// 双侧分位界：输入须已升序；`confidence` 裁剪到 `0..=1`。
fn two_tailed(sorted: &[Duration], confidence: f64) -> (Duration, Duration) {
    let alpha = (1.0 - confidence.clamp(0.0, 1.0)).max(0.0);
    let low = percentile(sorted, alpha / 2.0);
    let high = percentile(sorted, 1.0 - alpha / 2.0);
    (low, high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    fn durations(samples: &[u64]) -> Vec<Duration> {
        samples.iter().map(|&n| Duration::from_nanos(n)).collect()
    }

    rstest!(percentile_matches_ranked_samples, [] {
        let sorted = durations(&[10, 20, 30, 40, 50]);
        for (ratio, expected) in [(P50, 30), (P95, 48), (P99, 49), (P999, 49), (0.0, 10), (1.0, 50)] {
            assert_eq!(
                percentile(&sorted, ratio),
                Duration::from_nanos(expected),
                "分位 {ratio} 不符"
            );
        }
    });

    rstest!(percentile_empty_and_single, [] {
        assert_eq!(percentile(&[], P99), Duration::ZERO);
        let single = durations(&[42]);
        assert_eq!(percentile(&single, P99), Duration::from_nanos(42));
    });

    rstest!(summarize_keeps_min_mean_max_monotonic, [] {
        let samples = durations(&[20, 10, 40, 30, 50]);
        let report = Summary::summarize_standard(&samples).expect("非空样本");
        assert_eq!(report.min, Duration::from_nanos(10));
        assert_eq!(report.max, Duration::from_nanos(50));
        assert_eq!(report.mean, Duration::from_nanos(30));
        let quantiles: Vec<Duration> = report.quantiles.iter().map(|&(_, d)| d).collect();
        assert_eq!(quantiles.len(), STANDARD_QUANTILES.len());
        assert!(quantiles.windows(2).all(|w| w[0] <= w[1]));
    });

    rstest!(summarize_empty_is_none, [] {
        assert_eq!(Summary::summarize_standard(&[]), None);
    });

    rstest!(sample_runs_warmup_then_rounds, [] {
        let mut calls = 0_u32;
        let samples = sample(|| calls += 1, 7, 3);
        assert_eq!(calls, 10);
        assert_eq!(samples.len(), 7);
    });

    rstest!(sample_step_passes_increasing_iter, [] {
        let mut seen: Vec<u64> = Vec::new();
        let samples = sample_step(|iter| seen.push(iter), 5, 2);
        // 暖身轮同样驱动序号自增，样本轮接续计数；样本数只取 rounds。
        assert_eq!(seen, &[0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(samples.len(), 5);
    });

    rstest!(quantiles_tail_labels_standard, [] {
        let report = Summary::summarize_standard(&durations(&[10, 20, 30])).expect("非空样本");
        let tail = quantiles_tail(&report);
        for label in ["p50=", "p95=", "p99=", "p999="] {
            assert!(tail.contains(label));
        }
    });

    rstest!(sample_black_boxes_return_value, [] {
        // 返回值被采集进样本外的黑盒；routine 产出不允许被消除。
        let mut acc = 0_u64;
        let samples = sample(|| {
            acc += 1;
            acc
        }, 5, 1);
        assert_eq!(samples.len(), 5);
        assert_eq!(acc, 6);
    });

    rstest!(rate_divides_work_by_elapsed, [] {
        let elapsed = Duration::from_secs(2);
        assert_eq!(ops_per_sec(40, elapsed), 20.0);
        assert_eq!(
            bytes_per_sec(8_589_934_592, Duration::from_secs(1)),
            8.0 * BYTES_PER_GIB
        );
        assert_eq!(gibibytes_per_sec(8.0 * BYTES_PER_GIB), 8.0);
        assert!(ops_per_sec(1, Duration::ZERO).is_infinite());
    });

    rstest!(thr_report_scales_workload, [] {
        let work = Workload { ops: 4, bytes: 8 };
        let report = report_thr(work, 3, Duration::from_secs(2));
        assert_eq!(report.ops_per_sec, 6.0);
        assert_eq!(report.bytes_per_sec, 12.0);
        assert_eq!(report.gibibytes_per_sec, 12.0 / BYTES_PER_GIB);
    });

    rstest!(bootstrap_constant_degenerates_to_point, [] {
        let samples = durations(&[500, 500, 500]);
        let ci = bootstrap_ci(&samples, median_stat, 100, 42, 0.95).expect("非空样本");
        assert_eq!(ci.estimate, Duration::from_nanos(500));
        assert_eq!(ci.low, ci.estimate);
        assert_eq!(ci.high, ci.estimate);
    });

    rstest!(median_and_mean_statistics, [] {
        let samples = durations(&[10, 20, 30]);
        assert_eq!(median_stat(&samples), Duration::from_nanos(20));
        assert_eq!(mean_stat(&samples), Duration::from_nanos(20));
    });

    rstest!(bootstrap_same_seed_is_reproducible, [] {
        let samples = durations(&[10, 20, 30, 20, 15]);
        let a = bootstrap_ci(&samples, median_stat, 64, 7, 0.95).expect("非空");
        let b = bootstrap_ci(&samples, median_stat, 64, 7, 0.95).expect("非空");
        assert_eq!(a, b);
    });

    rstest!(compare_faster_is_improved, [] {
        let baseline = durations(&[1000; 12]);
        let candidate = durations(&[100; 12]);
        let cmp = compare_latency(
            &baseline,
            &candidate,
            median_stat,
            64,
            1,
            0.95,
            Duration::from_nanos(50),
        )
        .expect("两组非空");
        assert_eq!(cmp.decision, Decision::Improved);
        assert!(cmp.low_ns > 50);
    });

    rstest!(compare_slower_is_regressed, [] {
        let baseline = durations(&[100; 12]);
        let candidate = durations(&[1000; 12]);
        let cmp = compare_latency(
            &baseline,
            &candidate,
            median_stat,
            64,
            1,
            0.95,
            Duration::from_nanos(50),
        )
        .expect("两组非空");
        assert_eq!(cmp.decision, Decision::Regressed);
        assert!(cmp.high_ns < -50);
    });

    rstest!(compare_overlapping_is_inconclusive, [] {
        let mixed = durations(&[100, 1000, 100, 1000, 100, 1000]);
        let cmp = compare_latency(
            &mixed,
            &mixed,
            median_stat,
            64,
            1,
            0.95,
            Duration::from_nanos(50),
        )
        .expect("两组非空");
        assert_eq!(cmp.decision, Decision::Inconclusive);
    });

    rstest!(compare_empty_group_returns_none, [] {
        let one = durations(&[10]);
        assert!(compare_latency(&one, &[], median_stat, 8, 1, 0.95, Duration::ZERO).is_none());
    });
}
