//! 确定性基准层（iai 口径）：固定轮次、无暖身，逐轮采样后出 min / median / mean / max 与分位。
//!
//! 与 [`crate::bench`] 的分工：bench 是 wall-clock harness——暖身 + 均值 / 最优 + 吞吐
//! 推算；iai 口径贴近 iai 框架的确定性定位：不做统计回归、不按机器抖动选最优，固定样本量内
//! 汇总分布档位（最小 / 中位 / 均值 / 最大），便于跨提交稳定对比极小操作。不引 iai crate，
//! 计时与防优化采集归 [`crate::measure`]。
//!
//! 待测边界夹具统一实现 [`crate::cases::Boundary`]；用例登记为 `#[ignore]` 测试
//! （`iai_` 前缀），常规 `cargo test` 跳过；release 下
//! `cargo test --release -- --ignored --nocapture iai` 只跑本层用例，对齐 xtask `iai` 阶段。
//! 用例只覆盖纯逻辑边界；设备侧内核时延依赖真实后端。

use crate::archive::{CaseSpec, Defaults};
use crate::cases as fixtures;
use crate::cases::{Boundary, BoundaryOp};
use crate::gate::GateConfig;
use crate::measure::{self, fmt_duration, Summary};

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
    let gate = GateConfig::resolved();
    let iterations = measure::rounds("LLM2_IAI_ITERS", gate.iai.iterations);
    run_named(B::LABEL, case, iterations)
}

/// 按显式口径跑一个确定性基准：用例名与轮次由调用方（用例档案）给定；恒不暖身。
pub fn run_named<B: BoundaryOp>(name: &str, case: &mut B, rounds: u64) -> IaiReport {
    let iterations = rounds.max(1) as usize;
    let samples = measure::sample_step(|iter| case.step(iter), iterations, 0);

    let summary = Summary::summarize_standard(&samples).expect("非空样本");
    let report = IaiReport {
        name: name.to_string(),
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
            $crate::iai::run(&mut case);
        }
    };
}

/// 跑一条档案用例：按执行体名构造夹具，套用档案轮次与工作量口径（确定性层不暖身）。
pub fn run_case(spec: &CaseSpec, defaults: &Defaults) -> IaiReport {
    let inner = fixtures::boundary(&spec.executor, spec)
        .unwrap_or_else(|| panic!("unknown iai executor {:?}", spec.executor));
    let mut case = fixtures::Metered::new(inner, spec);
    run_named(&spec.name, &mut case, spec.rounds(defaults))
}

fn emit(report: &IaiReport) {
    let tail = measure::quantiles_tail(&report.summary);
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
    use crate::archive::{Layer, TestArchive};

    /// 档案驱动入口：`.cargo/testkit/test.toml` 中 `layer = "iai"` 的每条 `[[cases]]` 各跑一次
    /// 固定轮次确定性计时。**加一条配置即加一个用例**，无需改本文件。
    #[test]
    #[ignore = "release deterministic benchmark: cargo test --release -- --ignored --nocapture iai"]
    fn iai_archive() {
        let archive = TestArchive::load().expect("test archive loads");
        let specs = archive.layer(Layer::Iai);
        assert!(!specs.is_empty(), "iai layer declares cases");
        for spec in specs {
            super::run_case(spec, &archive.defaults);
        }
    }
}
