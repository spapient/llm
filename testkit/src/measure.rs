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

/// 逐轮采样并按标准档位汇总；返回汇总与原始样本（吞吐换算复用样本总耗时）。
pub fn sample_summary<F: FnMut(u64)>(
    step: F,
    rounds: usize,
    warmup: usize,
) -> (Summary, Vec<Duration>) {
    let samples = sample_step(step, rounds, warmup);
    let summary = Summary::summarize_standard(&samples).expect("非空样本");
    (summary, samples)
}

/// 样本在给定比例（`0..=1`）处的线性插值分位；空样本返回 [`Duration::ZERO`]。
///
/// 输入须已按升序排序，本函数不复制排序；比例越界时夹到 `[0, 1]`。插值在相邻两样本间按
/// 纳秒浮点线性混合，落回非负时长。
pub fn percentile(sorted: &[Duration], ratio: f64) -> Duration {
    let Some((lower, upper, t)) = ranked_bounds(sorted.len(), ratio) else {
        return Duration::ZERO;
    };
    lerp(sorted[lower], sorted[upper], t)
}

/// 分位插值的排名边界：`(下界下标, 上界下标, 区间插值系数)`；空样本返回 `None`。
fn ranked_bounds(len: usize, ratio: f64) -> Option<(usize, usize, f64)> {
    if len == 0 {
        return None;
    }
    let position = ratio.clamp(0.0, 1.0) * (len - 1) as f64;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(len - 1);
    Some((lower, upper, position - lower as f64))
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
    /// Tukey IQR 异常值分类（见 [`Outliers`]）；样本不足 4 个时各项为 0。
    pub outliers: Outliers,
    /// 剔除异常值后的中位数：比原始 P50 更抗噪，是 A/B 比较推荐口径。
    pub robust_median: Duration,
}

impl Summary {
    /// 按调用方给定档位汇总；拷贝一份排序，不改动调用方样本顺序。空样本返回 `None`。
    ///
    /// 异常值按 Tukey 的 `1.5 × IQR`（mild）/ `3 × IQR`（severe） fence 分类并计数，
    /// **只标记、不剔除**原始统计量（`min`/`max`/`mean`/`quantiles` 保持全样本口径），
    /// 额外提供 [`Self::robust_median`] 作抗噪对照。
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
        let outliers = Outliers::classify(&sorted);
        let kept: Vec<Duration> = sorted
            .iter()
            .copied()
            .filter(|d| !outliers.is_outlier(*d))
            .collect();
        let robust_median = if kept.is_empty() {
            percentile(&sorted, P50)
        } else {
            percentile(&kept, P50)
        };
        Some(Self {
            min,
            max,
            mean,
            quantiles,
            outliers,
            robust_median,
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

    /// 异常值占比（`0..=1`）：全样本中落在 fence 之外的样本比例。
    pub fn outlier_ratio(&self) -> f64 {
        self.outliers.ratio()
    }
}

/// Tukey IQR 异常值分类结果：按 fence 位置分低/高侧，按越过 `1.5×`/`3×` IQR 分 mild/severe。
///
/// 对齐 criterion 的 `outliers` 报告：`low_severe`/`low_mild`/`high_mild`/`high_severe`
/// 四格计数加 fence 位置。设计目的不是删样本（删样本会掩盖噪声），而是**把噪声可见化**：
/// 报告行透出 `out=±m/±s` 后，一次 p999 抖动立刻能区分「真实尾延迟」与「两次调度抖动」。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outliers {
    /// 下 fence（`Q1 − 1.5×IQR`，纳秒，夹到 0）。
    pub low_fence_ns: u64,
    /// 上 fence（`Q3 + 1.5×IQR`，纳秒）。
    pub high_fence_ns: u64,
    /// 严重下界（`Q1 − 3×IQR`，纳秒，夹到 0）。
    pub low_severe_fence_ns: u64,
    /// 严重上界（`Q3 + 3×IQR`，纳秒）。
    pub high_severe_fence_ns: u64,
    /// 低于 `low_severe_fence` 的样本数。
    pub low_severe: usize,
    /// 低于 `low_fence` 但未到 severe 的样本数。
    pub low_mild: usize,
    /// 高于 `high_fence` 但未到 severe 的样本数。
    pub high_mild: usize,
    /// 高于 `high_severe_fence` 的样本数。
    pub high_severe: usize,
    /// 参与分类的样本总数。
    pub total: usize,
}

impl Outliers {
    /// Tukey fence 倍数：mild 用 `1.5×IQR`。
    pub const MILD_FACTOR: f64 = 1.5;
    /// Tukey fence 倍数：severe 用 `3×IQR`。
    pub const SEVERE_FACTOR: f64 = 3.0;

    /// 对**已升序**样本做 Tukey IQR 分类；样本不足 4 个时四分位无意义，返回全零（无异常值）。
    pub fn classify(sorted: &[Duration]) -> Self {
        let total = sorted.len();
        if total < 4 {
            return Self {
                total,
                ..Self::default()
            };
        }
        let q1 = percentile(sorted, 0.25).as_nanos() as f64;
        let q3 = percentile(sorted, 0.75).as_nanos() as f64;
        let iqr = q3 - q1;
        let fence = |factor: f64, upper: bool| -> u64 {
            let v = if upper {
                q3 + factor * iqr
            } else {
                q1 - factor * iqr
            };
            v.max(0.0).round() as u64
        };
        let low_fence_ns = fence(Self::MILD_FACTOR, false);
        let high_fence_ns = fence(Self::MILD_FACTOR, true);
        let low_severe_fence_ns = fence(Self::SEVERE_FACTOR, false);
        let high_severe_fence_ns = fence(Self::SEVERE_FACTOR, true);
        let mut out = Self {
            low_fence_ns,
            high_fence_ns,
            low_severe_fence_ns,
            high_severe_fence_ns,
            low_severe: 0,
            low_mild: 0,
            high_mild: 0,
            high_severe: 0,
            total,
        };
        for d in sorted {
            let ns = d.as_nanos() as u64;
            if ns < low_severe_fence_ns {
                out.low_severe += 1;
            } else if ns < low_fence_ns {
                out.low_mild += 1;
            } else if ns > high_severe_fence_ns {
                out.high_severe += 1;
            } else if ns > high_fence_ns {
                out.high_mild += 1;
            }
        }
        out
    }

    /// 是否为异常值（任一侧、任一级）；fence 为 0 的退化情形下只按 severe 上界判。
    pub fn is_outlier(&self, d: Duration) -> bool {
        if self.total < 4 {
            return false;
        }
        let ns = d.as_nanos() as u64;
        ns < self.low_fence_ns || ns > self.high_fence_ns
    }

    /// 异常值总数（mild + severe，两侧）。
    pub fn count(&self) -> usize {
        self.low_severe + self.low_mild + self.high_mild + self.high_severe
    }

    /// 异常值占比 `count / total`；`total` 为 0 时返回 0。
    pub fn ratio(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.count() as f64 / self.total as f64
        }
    }

    /// 严重异常值（两侧）数：调度抖动 / 页错误 / 频率骤降的强信号。
    pub fn severe(&self) -> usize {
        self.low_severe + self.high_severe
    }

    /// 报告行片段：`out=low:mild/severe high:mild/severe`，例如 `out=0:1/0 1:0/0`；
    /// 无异常值时返回 `out=0`，避免报告行被零值撑长。
    pub fn tail(&self) -> String {
        if self.count() == 0 {
            return "out=0".to_string();
        }
        format!(
            "out=-{}/{} +{}/{}",
            self.low_mild, self.low_severe, self.high_mild, self.high_severe
        )
    }
}

/// 低延迟/抖动判定：异常值占比超过 `threshold`（默认 10%）时，认为本轮样本噪声过大，
/// 均值与 p999 不可信，报告行应标记而非静默采纳。
pub const NOISY_OUTLIER_RATIO: f64 = 0.10;

/// 判断汇总是否「噪声样本」（异常值占比超阈值或 severe 异常值 ≥ 2）。
pub fn is_noisy(summary: &Summary) -> bool {
    summary.outlier_ratio() > NOISY_OUTLIER_RATIO || summary.outliers.severe() >= 2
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

/// 把汇总分位拼成报告行尾串：`p50=.. p95=.. p99=.. p999=.. out=..`，档位顺序沿用汇总清单。
///
/// bench 与 iai 报告行共用同一套分位标签 / 单位口径，避免两层各抄一遍拼接映射。
/// 末尾追加 Tukey 异常值片段（见 [`Outliers::tail`]）；噪声样本再追加 `NOISY` 标记，
/// 让「p999 抖动」与「真实尾延迟」在报告行上一眼可分。
pub fn quantiles_tail(summary: &Summary) -> String {
    let mut tail: Vec<String> = summary
        .quantiles
        .iter()
        .map(|&(ratio, duration)| format!("{}={}", quantile_label(ratio), fmt_duration(duration)))
        .collect();
    tail.push(summary.outliers.tail());
    if is_noisy(summary) {
        tail.push("NOISY".to_string());
    }
    tail.join(" ")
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
    let (low, high) = two_tailed(&boot, confidence, percentile);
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
    two_tailed(&diffs, confidence, percentile_i64)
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

/// 有符号纳秒线性插值分位；空样本返回 0。
fn percentile_i64(sorted: &[i64], ratio: f64) -> i64 {
    let Some((lower, upper, t)) = ranked_bounds(sorted.len(), ratio) else {
        return 0;
    };
    let lo = sorted[lower];
    let hi = sorted[upper];
    lo + ((hi - lo) as f64 * t).round() as i64
}

/// 双侧分位界：输入须已升序；`confidence` 裁剪到 `0..=1`，分位取档委托 `pick`。
fn two_tailed<T>(sorted: &[T], confidence: f64, pick: impl Fn(&[T], f64) -> T) -> (T, T) {
    let alpha = (1.0 - confidence.clamp(0.0, 1.0)).max(0.0);
    (pick(sorted, alpha / 2.0), pick(sorted, 1.0 - alpha / 2.0))
}

// ── 两样本显著性：方差 / 效应量 / Welch 裁决（零外部统计依赖） ────────────────

/// 显著性裁决默认显著性水平（双侧 p 阈值）。
pub const DEFAULT_ALPHA: f64 = 0.05;
/// 最小可接受效应量（Cohen's d）：小效应 0.2，低于此即便统计显著也判噪声。
pub const MIN_EFFECT_D: f64 = 0.2;

/// 单组样本的汇总统计：样本量、均值与样本方差（`n−1` 口径）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleStats {
    /// 样本数。
    pub n: usize,
    /// 算术均值。
    pub mean: f64,
    /// 样本方差（除以 `n−1`）；单样本为 0。
    pub variance: f64,
}

impl SampleStats {
    /// 计算样本统计；空样本返回 `None`。
    pub fn compute(samples: &[f64]) -> Option<Self> {
        let n = samples.len();
        if n == 0 {
            return None;
        }
        let mean = samples.iter().sum::<f64>() / n as f64;
        let variance = if n < 2 {
            0.0
        } else {
            let ss = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
            ss / (n - 1) as f64
        };
        Some(Self { n, mean, variance })
    }
}

/// 标准正态分布 CDF：`Φ(z)`，经 Abramowitz–Stegun erf 近似（误差 < 1.5e-7）。
fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))
}

/// 误差函数近似（A&S 7.1.26，有理逼近）；零外部数学依赖。
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    sign * (1.0 - approx_erfc(x.abs()))
}

/// 补误差函数逼近；`x ≥ 0`。
fn approx_erfc(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.470_47 * x);
    let coeff = 0.254_829_2 * t - 0.284_496_7 * t * t + 1.421_413_7 * t * t * t;
    coeff * (-x * x).exp()
}

/// 两组样本的 Welch 显著性裁决结果。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Significance {
    /// 样本量 `(n_a, n_b)`。
    pub n: (usize, usize),
    /// 均值 `(mean_a, mean_b)`。
    pub means: (f64, f64),
    /// 均值差 `mean_a − mean_b`。
    pub mean_diff: f64,
    /// Welch t 统计量。
    pub t: f64,
    /// Welch–Satterthwaite 自由度。
    pub df: f64,
    /// 双侧 p 值（正态近似）。
    pub p_value: f64,
    /// Cohen's d 合并标准差标准化效应量。
    pub cohens_d: f64,
    /// 是否同时满足 `p < alpha` 与 `|d| ≥ min_effect`。
    pub significant: bool,
}

impl Significance {
    /// 差值方向：`a` 高于 `b` 为正。
    pub fn direction(&self) -> f64 {
        self.mean_diff.signum()
    }
}

/// 对两组浮点样本做 Welch 两样本 t 检验 + Cohen's d 效应量裁决。
///
/// 与配对 bootstrap 区间互补：这里给出可解析的方差 / 显著性 / 效应量口径，回答
/// 「观测到的差值是真实差异还是抽样噪声」。任一组为空、或两组都不足 2 个样本返回 `None`；
/// 方差与均值差同口径（纳秒或任意统一浮点单位）。
///
/// - `alpha`：双侧 p 阈值（裁剪到 `0..1`）；
/// - `min_effect`：最小 Cohen's d，低于该效应量即便显著也判不显著，避免「大样本噪声显著」。
pub fn significance(a: &[f64], b: &[f64], alpha: f64, min_effect: f64) -> Option<Significance> {
    let sa = SampleStats::compute(a)?;
    let sb = SampleStats::compute(b)?;
    if sa.n < 2 || sb.n < 2 {
        return None;
    }
    let mean_diff = sa.mean - sb.mean;
    let var_a_n = sa.variance / sa.n as f64;
    let var_b_n = sb.variance / sb.n as f64;
    let se_sq = var_a_n + var_b_n;
    let t = if se_sq <= f64::EPSILON {
        if mean_diff.abs() <= f64::EPSILON {
            0.0
        } else {
            f64::INFINITY.copysign(mean_diff)
        }
    } else {
        mean_diff / se_sq.sqrt()
    };
    // Welch–Satterthwaite 自由度；分母为 0 时回退较小样本量。
    let df_denom =
        (var_a_n * var_a_n) / (sa.n - 1) as f64 + (var_b_n * var_b_n) / (sb.n - 1) as f64;
    let df = if df_denom <= f64::EPSILON {
        (sa.n - 1).min(sb.n - 1) as f64
    } else {
        se_sq.powi(2) / df_denom
    };
    let p_value = if t.is_infinite() {
        0.0
    } else if t.is_nan() {
        1.0
    } else {
        2.0 * (1.0 - normal_cdf(t.abs()))
    };
    let pooled_var = ((sa.n - 1) as f64 * sa.variance + (sb.n - 1) as f64 * sb.variance)
        / (sa.n + sb.n - 2) as f64;
    let pooled_sd = pooled_var.sqrt();
    let cohens_d = if pooled_sd <= f64::EPSILON {
        // 两组都零方差：差值非零即效应量无穷大（不存在组内离散）。
        if mean_diff.abs() <= f64::EPSILON {
            0.0
        } else {
            f64::INFINITY.copysign(mean_diff)
        }
    } else {
        mean_diff / pooled_sd
    };
    let alpha = alpha.clamp(0.0, 1.0);
    let significant = p_value < alpha && cohens_d.abs() >= min_effect;
    Some(Significance {
        n: (sa.n, sb.n),
        means: (sa.mean, sb.mean),
        mean_diff,
        t,
        df,
        p_value,
        cohens_d,
        significant,
    })
}

/// 便捷入口：时长样本转纳秒浮点后做显著性裁决。
pub fn significance_latency(
    baseline: &[Duration],
    candidate: &[Duration],
    alpha: f64,
    min_effect: f64,
) -> Option<Significance> {
    let a: Vec<f64> = baseline.iter().map(|d| d.as_nanos() as f64).collect();
    let b: Vec<f64> = candidate.iter().map(|d| d.as_nanos() as f64).collect();
    significance(&a, &b, alpha, min_effect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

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

    // ── Tukey IQR 异常值分类 ──────────────────────────────────────────────

    rstest!(outliers_clean_sample_has_none, [] {
        let sorted = durations(&[100, 102, 104, 106, 108, 110, 112]);
        let out = Outliers::classify(&sorted);
        assert_eq!(out.count(), 0, "clean sample: {out:?}");
        assert_eq!(out.tail(), "out=0");
        assert!(!out.is_outlier(Duration::from_nanos(105)));
    });

    rstest!(outliers_flags_high_spike_as_severe, [] {
        // 7 个 100ns + 两个 10_000ns 尖峰：Q1=Q3=100 → IQR=0 → 任何偏离都是 severe。
        let sorted = durations(&[100, 100, 100, 100, 100, 100, 100, 10_000, 10_000]);
        let out = Outliers::classify(&sorted);
        assert_eq!(out.high_severe, 2, "{out:?}");
        assert_eq!(out.high_mild, 0);
        assert_eq!(out.count(), 2);
        assert!(out.is_outlier(Duration::from_nanos(10_000)));
        assert!(!out.is_outlier(Duration::from_nanos(100)));
        assert_eq!(out.tail(), "out=-0/0 +0/2");
    });

    rstest!(outliers_low_side_is_classified, [] {
        // 低位侧离群：大部分 1000，一个 10。
        let sorted = durations(&[10, 1000, 1000, 1000, 1000, 1000, 1000]);
        let out = Outliers::classify(&sorted);
        assert_eq!(out.low_severe + out.low_mild, 1, "{out:?}");
        assert_eq!(out.high_severe + out.high_mild, 0);
    });

    rstest!(outliers_mild_vs_severe_fence, [] {
        // 12 样本线性插值：P25=100, P75=205 (200 与 220 按 0.25 插值), IQR=105
        // → mild 上界 205+1.5×105=362.5→363, severe 上界 205+3×105=520。
        let sorted = durations(&[80, 100, 100, 100, 100, 200, 200, 200, 200, 220, 400, 600]);
        let out = Outliers::classify(&sorted);
        assert_eq!(out.high_fence_ns, 363);
        assert_eq!(out.high_severe_fence_ns, 520);
        assert_eq!(out.high_mild, 1, "400 is mild: {out:?}");
        assert_eq!(out.high_severe, 1, "600 is severe: {out:?}");
    });

    rstest!(outliers_small_sample_degenerates, [] {
        for n in 0..4 {
            let sorted = durations(&vec![100; n]);
            let out = Outliers::classify(&sorted);
            assert_eq!(out.count(), 0, "n={n}");
            assert_eq!(out.total, n);
            assert!(!out.is_outlier(Duration::from_nanos(100)));
        }
    });

    rstest!(outliers_ratio_and_severe_counts, [] {
        let sorted = durations(&[100, 100, 100, 100, 100, 100, 100, 10_000]);
        let out = Outliers::classify(&sorted);
        assert_eq!(out.total, 8);
        assert_eq!(out.severe(), 1);
        assert!((out.ratio() - 0.125).abs() < 1e-9);
        assert_eq!(Outliers::default().ratio(), 0.0);
    });

    rstest!(summary_carries_outliers_and_robust_median, [] {
        let samples = durations(&[100, 102, 104, 106, 108, 110, 112, 50_000]);
        let s = Summary::summarize_standard(&samples).expect("非空");
        assert_eq!(s.outliers.high_severe, 1);
        assert_eq!(s.max, Duration::from_nanos(50_000), "原始 max 保留全样本口径");
        assert_eq!(s.median(), Duration::from_nanos(107), "原始 P50 不受剔除影响");
        // robust_median 剔除尖峰后重算：7 个干净样本 [100..112] 的 P50 是第 4 个 = 106。
        assert_eq!(s.robust_median, Duration::from_nanos(106));
        // 与全样本 P50 对照：尖峰把原始中位拉到 107，robust 口径不受影响。
        assert_ne!(s.robust_median, s.median());
        assert!(s.outlier_ratio() > 0.0);
    });

    rstest!(noisy_flagged_when_outliers_dominate, [] {
        // 10 个样本中 2 个 severe → is_noisy。
        let samples = durations(&[100, 100, 100, 100, 100, 100, 100, 100, 9_000, 9_000]);
        let s = Summary::summarize_standard(&samples).expect("非空");
        assert!(is_noisy(&s), "severe=2 should flag noisy");
        assert!(quantiles_tail(&s).contains("NOISY"));

        let clean = durations(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        let s2 = Summary::summarize_standard(&clean).expect("非空");
        assert!(!is_noisy(&s2));
        assert!(!quantiles_tail(&s2).contains("NOISY"));
    });

    rstest!(quantiles_tail_includes_outliers_segment, [] {
        let report = Summary::summarize_standard(&durations(&[10, 20, 30])).expect("非空");
        let tail = quantiles_tail(&report);
        assert!(tail.contains("out=0"), "tail={tail}");
        assert!(tail.ends_with("out=0"), "no NOISY suffix on clean sample");
    });

    // ── 两样本显著性裁决 ────────────────────────────────────────────────────

    rstest!(stats_mean_and_variance, [] {
        let s = SampleStats::compute(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).expect("非空");
        assert_eq!(s.n, 8);
        assert!((s.mean - 5.0).abs() < 1e-9);
        assert!((s.variance - 4.571_428_57).abs() < 1e-6);
        assert!(SampleStats::compute(&[]).is_none());
    });

    rstest!(significance_separated_groups_is_significant, [] {
        // 两组低方差、间隔远：效应量大、p 低。
        let a = vec![100.0; 32];
        let b = vec![120.0; 32];
        let sig = significance(&a, &b, DEFAULT_ALPHA, MIN_EFFECT_D).expect("两组非空");
        assert!(sig.significant, "{sig:?}");
        assert!(sig.p_value < 0.05, "{sig:?}");
        assert!(sig.cohens_d.abs() > MIN_EFFECT_D, "{sig:?}");
        assert!(sig.mean_diff < 0.0);
    });

    rstest!(significance_overlapping_noise_not_significant, [] {
        // 同分布高方差样本：差值落在噪声内，不显著。
        let a = vec![100.0, 101.0, 99.0, 100.0, 102.0, 98.0, 100.0, 101.0];
        let b = vec![101.0, 100.0, 102.0, 99.0, 100.0, 101.0, 99.0, 100.0];
        let sig = significance(&a, &b, DEFAULT_ALPHA, MIN_EFFECT_D).expect("两组非空");
        assert!(!sig.significant, "{sig:?}");
        assert!(sig.p_value >= 0.05, "{sig:?}");
    });

    rstest!(significance_small_sample_returns_none, [] {
        assert!(significance(&[1.0], &[2.0], DEFAULT_ALPHA, MIN_EFFECT_D).is_none());
        assert!(significance(&[], &[2.0, 3.0], DEFAULT_ALPHA, MIN_EFFECT_D).is_none());
    });

    rstest!(significance_latency_converts_nanos, [] {
        let base = durations(&[1000; 16]);
        let cand = durations(&[2000; 16]);
        let sig = significance_latency(&base, &cand, DEFAULT_ALPHA, MIN_EFFECT_D)
            .expect("两组非空");
        assert!(sig.significant, "{sig:?}");
        assert_eq!(sig.n, (16, 16));
    });
}
