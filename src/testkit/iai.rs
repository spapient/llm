//! 确定性基准层（iai 口径）：固定轮次、无暖身，逐轮采样后出 min / median / mean / max 与分位。
//!
//! 与 [`crate::testkit::bench`] 的分工：bench 是 wall-clock harness——暖身 + 均值 / 最优 + 吞吐
//! 推算；iai 口径贴近 iai 框架的确定性定位：不做统计回归、不按机器抖动选最优，固定样本量内
//! 汇总分布档位（最小 / 中位 / 均值 / 最大），便于跨提交稳定对比极小操作。不引 iai crate，
//! 计时与防优化采集归 [`crate::testkit::measure`]。
//!
//! 待测边界夹具统一实现 [`crate::testkit::cases::Boundary`]；用例登记为 `#[ignore]` 测试
//! （`iai_` 前缀），常规 `cargo test` 跳过；release 下
//! `cargo test --release -- --ignored --nocapture iai` 只跑本层用例，对齐 xtask `iai` 阶段。
//! 用例只覆盖纯逻辑边界；设备侧内核时延依赖真实后端。

use crate::testkit::cases::Boundary;
use crate::testkit::measure::{self, fmt_duration, quantile_label, Summary};

const DEFAULT_ITERS: u64 = 100;

/// 确定性报告：固定样本量的分布档位，统一纳秒口径。
#[derive(Clone, Debug)]
pub struct IaiReport {
    /// 用例名。
    pub name: String,
    /// 采样轮次。
    pub iterations: u64,
    /// 延迟分布汇总（min / max / mean / 标准分位）。
    pub summary: Summary,
}

/// 跑一个基准：固定轮次逐轮防优化计时（不做暖身），汇总分布档位并把报告打到 stderr。
pub fn run<B: Boundary>(case: &mut B) -> IaiReport {
    let iterations = measure::rounds("LLM2_IAI_ITERS", DEFAULT_ITERS) as usize;

    let mut iter = 0_u64;
    let samples = measure::sample(
        || {
            case.step(iter);
            iter += 1;
        },
        iterations,
        0,
    );

    let summary = Summary::summarize_standard(&samples).expect("非空样本");
    let report = IaiReport {
        name: B::LABEL.to_string(),
        iterations: iterations as u64,
        summary,
    };
    emit(&report);
    report
}

/// 基准用例登记宏：生成 `#[ignore]` 测试函数；常规 `cargo test` 跳过，
/// release 下按 `iai` 过滤器触发确定性计时。传入的用例标识须带 `iai_` 前缀。
#[macro_export]
macro_rules! iai {
    ($name:ident, $case:expr) => {
        #[test]
        #[ignore = "release deterministic benchmark: cargo test --release -- --ignored --nocapture iai"]
        fn $name() {
            let mut case = $case;
            $crate::testkit::iai::run(&mut case);
        }
    };
}

fn emit(report: &IaiReport) {
    let tail = report
        .summary
        .quantiles
        .iter()
        .map(|&(ratio, duration)| format!("{}={}", quantile_label(ratio), fmt_duration(duration)))
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "[{}] n={} min={} median={} mean={} max={} {tail}",
        report.name,
        report.iterations,
        fmt_duration(report.summary.min),
        fmt_duration(report.summary.median()),
        fmt_duration(report.summary.mean),
        fmt_duration(report.summary.max),
    );
}

#[cfg(test)]
mod cases {
    use crate::testkit::cases as boundary;

    crate::iai!(iai_shape_arithmetic, boundary::ShapeArithmetic);
    crate::iai!(iai_archive_parse, boundary::ArchiveParse::load());
    crate::iai!(iai_dispatch_select, boundary::DispatchSelect::load());
    crate::iai!(iai_format_detect, boundary::FormatDetect::load());
}
