//! 确定性基准层（iai 口径）：固定轮次、无暖身，逐轮采样后出 min / median / mean / max 纳秒。
//!
//! 与 [`crate::testkit::bench`] 的分工：bench 是 wall-clock harness——暖身 + 均值 / 最优 + 吞吐
//! 推算；iai 口径贴近 iai 框架的确定性定位：不做统计回归、不按机器抖动选最优，固定样本量内
//! 汇总分布档位（最小 / 中位 / 均值 / 最大），便于跨提交稳定对比极小操作。不引 iai crate，
//! 计时仍走 [`std::time::Instant`]。
//!
//! 计时原语归 [`crate::testkit::measure`]，待测边界夹具归 [`crate::testkit::cases`]；本层只
//! 保留用例契约、确定性报告与登记宏。用例登记为 `#[ignore]` 测试（`iai_` 前缀），常规
//! `cargo test` 跳过；release 下 `cargo test --release -- --ignored --nocapture iai` 只跑本层
//! 用例，对齐 xtask `iai` 阶段。用例只覆盖纯逻辑边界；设备侧内核时延依赖真实后端。

use crate::testkit::measure::{self, Samples};

/// iai 基准用例：待测操作；构造器负责一次性准备（装载档案、建注册表），
/// [`run`](IaiCase::run) 内只留待测操作。
pub trait IaiCase {
    /// 用例名（报告行定位用）。
    fn name(&self) -> &str;

    /// 执行第 `iter` 轮；可变接收者容纳有状态用例。
    fn run(&mut self, iter: u64);
}

/// 确定性报告：固定样本量的分布档位，统一纳秒。
#[derive(Clone, Debug)]
pub struct IaiReport {
    /// 用例名。
    pub name: String,
    /// 采样轮次。
    pub iterations: u64,
    /// 均值纳秒。
    pub mean_ns: u64,
    /// 中位纳秒。
    pub median_ns: u64,
    /// 最小单轮纳秒。
    pub min_ns: u64,
    /// 最大单轮纳秒。
    pub max_ns: u64,
}

const DEFAULT_ITERS: u64 = 100;

/// 跑一个基准：固定轮次逐轮计时（不做暖身），汇总分布档位并把报告打到 stderr。
pub fn run<C: IaiCase>(case: &mut C) -> IaiReport {
    let iterations = measure::rounds("LLM2_IAI_ITERS", DEFAULT_ITERS);
    let mut samples = Samples::with_capacity(iterations as usize);

    for iter in 0..iterations {
        samples.push(measure::time_once(|| case.run(iter)));
    }

    let report = IaiReport {
        name: case.name().to_string(),
        iterations,
        mean_ns: samples.mean_ns(),
        median_ns: samples.median_ns(),
        min_ns: samples.min_ns(),
        max_ns: samples.max_ns(),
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
    eprintln!(
        "iai  {:<28} n={:<5} min={:>8} median={:>8} mean={:>8} max={:>8} ns",
        report.name,
        report.iterations,
        report.min_ns,
        report.median_ns,
        report.mean_ns,
        report.max_ns,
    );
}

#[cfg(test)]
mod cases {
    use super::*;
    use crate::testkit::cases as boundary;

    impl IaiCase for boundary::ShapeArithmetic {
        fn name(&self) -> &str {
            boundary::ShapeArithmetic::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    impl IaiCase for boundary::ArchiveParse {
        fn name(&self) -> &str {
            boundary::ArchiveParse::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    impl IaiCase for boundary::DispatchSelect {
        fn name(&self) -> &str {
            boundary::DispatchSelect::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    impl IaiCase for boundary::FormatDetect {
        fn name(&self) -> &str {
            boundary::FormatDetect::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    crate::iai!(iai_shape_arithmetic, boundary::ShapeArithmetic);
    crate::iai!(iai_archive_parse, boundary::ArchiveParse::load());
    crate::iai!(iai_dispatch_select, boundary::DispatchSelect::load());
    crate::iai!(iai_format_detect, boundary::FormatDetect::load());
}
