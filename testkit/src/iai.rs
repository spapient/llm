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
///
/// 报告主键取 `iai_<LABEL>`，与档案 iaí 实例名同约定，避免确定性样本与 bench
/// wall-clock 基线在同一归档行互相覆盖。
pub fn run<B: Boundary>(case: &mut B) -> IaiReport {
    let gate = GateConfig::resolved();
    let iterations = measure::rounds("LLM_IAI_ITERS", gate.iai.iterations);
    run_named(&format!("iai_{}", B::LABEL), case, iterations)
}

/// 按显式口径跑一个确定性基准：用例名与轮次由调用方（用例档案）给定；恒不暖身。
pub fn run_named<B: BoundaryOp>(name: &str, case: &mut B, rounds: u64) -> IaiReport {
    run_dyn(name, case, rounds)
}

/// 对象安全入口：档案注册表产出 `Box<dyn BoundaryOp>` 后经此分发；与泛型同一套固定样本采样。
pub fn run_dyn(name: &str, case: &mut dyn BoundaryOp, rounds: u64) -> IaiReport {
    let iterations = rounds.max(1) as usize;
    let (summary, _) = measure::sample_summary(|iter| case.step(iter), iterations, 0);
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
mod tests {
    use super::*;
    use crate::cases::{
        boundary, ArchiveParse, CrcAbsorb, FormatDetect, FormatRoundtrip, JsonRoundtrip, RngSample,
        SamplerSample, Sha256Digest, ShapeArithmetic,
    };
    use crate::gate::{CaseArchive, Layer};

    iai!(iai_crc32_absorb, CrcAbsorb::new());
    iai!(iai_sha256_digest, Sha256Digest::new());
    iai!(iai_rng_sample, RngSample::new());
    iai!(iai_json_roundtrip, JsonRoundtrip::new());
    iai!(iai_shape_arithmetic, ShapeArithmetic::new());
    iai!(iai_format_detect, FormatDetect::new());
    iai!(iai_archive_parse, ArchiveParse::new());
    iai!(iai_format_roundtrip, FormatRoundtrip::new());
    iai!(iai_sampler_sample, SamplerSample::new());

    /// 档案驱动汇总入口：遍历 iai 层全部用例，按执行体名经注册表取夹具；轮次取用例
    /// 显式声明，否则回退门禁 iai 固定轮次（无暖身）。未注册用例逐条告警并在末尾断言
    /// 归零，不在运行期静默空跑。
    #[test]
    #[ignore = "release archive-driven deterministic benchmark: cargo test --release -- --ignored --nocapture iai"]
    fn archive_driven() {
        let archive = CaseArchive::load().expect("case archive loads");
        let gate = GateConfig::resolved();
        let mut skipped = 0usize;
        for spec in archive.layer(Layer::Iai) {
            let Some(mut case) = boundary(&spec.executor, Some(spec)) else {
                skipped += 1;
                eprintln!(
                    "[skip] {}: executor {:?} unregistered",
                    spec.name, spec.executor
                );
                continue;
            };
            let rounds = spec
                .rounds
                .or(Some(gate.iai.iterations))
                .unwrap_or(gate.iai.iterations);
            run_dyn(&spec.name, case.as_mut(), rounds);
        }
        assert_eq!(skipped, 0, "{skipped} iai executor(s) unregistered");
    }
}
