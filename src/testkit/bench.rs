//! 性能基准层：release 下经 `--ignored` 触发的自研 wall-clock 计时 harness。
//!
//! 对齐 xtask `bench` 阶段：基准用例登记为 `#[ignore]` 测试函数，常规 `cargo test` 跳过；
//! `cargo test --release -- --ignored --nocapture` 逐例计时，报告行经 `eprintln!` 透出。
//! 不引 criterion：样本经 [`measure::sample`] 防优化采集，分位 / 速率 / 区间统计归
//! [`crate::testkit::measure`]；报告行解析、基线建档与回归裁决由公共层
//! [`crate::baseline`] 承载，xtask 门禁阶段复用同一套纯函数。
//!
//! 待测边界夹具统一实现 [`crate::testkit::cases::Boundary`]，本层只保留报告模型与登记宏，
//! 不为每个夹具重复书写 harness trait 实现。

use std::time::Duration;

use crate::testkit::cases::Boundary;
use crate::testkit::measure::{self, fmt_duration, quantile_label, Summary, ThrReport, Workload};

const DEFAULT_WARMUP: u64 = 100;
const DEFAULT_ITERATIONS: u64 = 1000;

/// 计时报告：分布汇总、吞吐速率与工作量口径。
#[derive(Clone, Debug)]
pub struct BenchReport {
    /// 用例名。
    pub name: String,
    /// 采样轮次。
    pub iterations: u64,
    /// 暖身轮次（不计入样本）。
    pub warmup: u64,
    /// 延迟分布汇总（min / max / mean / 标准分位）。
    pub summary: Summary,
    /// 吞吐报告；未声明字节工作量时为 `None`。
    pub thr: Option<ThrReport>,
}

/// 跑一个基准：先暖身不计入，再防优化采集计时样本，产出分布与吞吐报告；报告同时打到 stderr。
pub fn run<B: Boundary>(case: &mut B) -> BenchReport {
    let warmup = measure::rounds("LLM2_BENCH_WARMUP", DEFAULT_WARMUP) as usize;
    let iterations = measure::rounds("LLM2_BENCH_ITERS", DEFAULT_ITERATIONS) as usize;

    let mut iter = 0_u64;
    let samples = measure::sample(
        || {
            case.step(iter);
            iter += 1;
        },
        iterations,
        warmup,
    );

    let summary = Summary::summarize_standard(&samples).expect("非空样本");
    let bytes = case.bytes_per_iter() as u64;
    let elapsed: Duration = samples.iter().sum();
    let thr = (bytes > 0)
        .then(|| measure::report_thr(Workload { ops: 1, bytes }, iterations as u64, elapsed));

    let report = BenchReport {
        name: B::LABEL.to_string(),
        iterations: iterations as u64,
        warmup: warmup as u64,
        summary,
        thr,
    };
    emit(&report);
    report
}

/// 基准用例登记宏：生成 `#[ignore]` 测试函数；常规 `cargo test` 跳过，
/// release 下 `cargo test --release -- --ignored --nocapture` 触发计时。
#[macro_export]
macro_rules! bench {
    ($name:ident, $case:expr) => {
        #[test]
        #[ignore = "release benchmark: cargo test --release -- --ignored --nocapture"]
        fn $name() {
            let mut case = $case;
            $crate::testkit::bench::run(&mut case);
        }
    };
}

fn emit(report: &BenchReport) {
    let tail = report
        .summary
        .quantiles
        .iter()
        .map(|&(ratio, duration)| format!("{}={}", quantile_label(ratio), fmt_duration(duration)))
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "[{}] n={} warmup={} min={} mean={} {tail}",
        report.name,
        report.iterations,
        report.warmup,
        fmt_duration(report.summary.min),
        fmt_duration(report.summary.mean),
    );
    if let Some(thr) = &report.thr {
        eprintln!(
            "[{}] {:.3} ops/s {:.3} GiB/s",
            report.name, thr.ops_per_sec, thr.gibibytes_per_sec,
        );
    }
}

#[cfg(test)]
mod cases {
    use crate::testkit::cases as boundary;

    crate::bench!(shape_arithmetic, boundary::ShapeArithmetic);
    crate::bench!(archive_parse, boundary::ArchiveParse::load());
    crate::bench!(dispatch_select, boundary::DispatchSelect::load());
    crate::bench!(weight_shard, boundary::WeightShard::load());
    crate::bench!(paged_kv_cycle, boundary::PagedKvCycle::load());
    crate::bench!(format_detect, boundary::FormatDetect::load());
}
