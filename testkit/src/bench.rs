//! 性能基准层：release 下经 `--ignored` 触发的自研 wall-clock 计时 harness。
//!
//! 对齐 xtask `bench` 阶段：基准用例登记为 `#[ignore]` 测试函数，常规 `cargo test` 跳过；
//! `cargo test --release -- --ignored --nocapture` 逐例计时，报告行经 `eprintln!` 透出。
//! 不引 criterion：样本经 [`measure::sample`] 防优化采集，分位 / 速率 / 区间统计归
//! [`crate::measure`]；报告行解析、基线建档与回归裁决由
//! [`crate::baseline`] 承载，xtask 门禁阶段复用同一套纯函数。
//!
//! 待测边界夹具统一实现 [`crate::cases::Boundary`]，本层只保留报告模型与登记宏，
//! 不为每个夹具重复书写 harness trait 实现。

use std::time::Duration;

use crate::cases::{Boundary, BoundaryOp};
use crate::gate::GateConfig;
use crate::measure::{self, fmt_duration, Summary, ThrReport, Workload};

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
///
/// 轮次 / 暖身取门禁口径并允许环境变量覆盖；用例名取执行体标签。
pub fn run<B: Boundary>(case: &mut B) -> BenchReport {
    let gate = GateConfig::resolved();
    let warmup = measure::rounds("LLM_BENCH_WARMUP", gate.bench.warmup);
    let iterations = measure::rounds("LLM_BENCH_ITERS", gate.bench.iterations);
    run_named(B::LABEL, case, iterations, warmup)
}

/// 按显式口径跑一个基准：用例名、轮次与暖身由调用方（用例档案）给定。
pub fn run_named<B: BoundaryOp>(name: &str, case: &mut B, rounds: u64, warmup: u64) -> BenchReport {
    run_dyn(name, case, rounds, warmup)
}

/// 对象安全入口：档案注册表产出 `Box<dyn BoundaryOp>` 后经此分发；与泛型单态化同一套采样与报告。
pub fn run_dyn(name: &str, case: &mut dyn BoundaryOp, rounds: u64, warmup: u64) -> BenchReport {
    let iterations = rounds.max(1) as usize;
    let warmup = warmup as usize;
    let (summary, samples) = measure::sample_summary(|iter| case.step(iter), iterations, warmup);
    let bytes = case.bytes_per_iter() as u64;
    let ops = case.ops_per_iter();
    let elapsed: Duration = samples.iter().sum();
    let thr = (bytes > 0 || ops > 0)
        .then(|| measure::report_thr(Workload { ops, bytes }, iterations as u64, elapsed));

    let report = BenchReport {
        name: name.to_string(),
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
            $crate::bench::run(&mut case);
        }
    };
}

/// 报告行纯渲染：与墙钟采集解耦，快照黄金样本锁定布局用；`emit` 仅逐行透传。
pub fn render_lines(report: &BenchReport) -> Vec<String> {
    let tail = measure::quantiles_tail(&report.summary);
    let mut lines = vec![format!(
        "[{}] n={} warmup={} min={} mean={} {tail}",
        report.name,
        report.iterations,
        report.warmup,
        fmt_duration(report.summary.min),
        fmt_duration(report.summary.mean),
    )];
    if let Some(thr) = &report.thr {
        lines.push(format!(
            "[{}] {:.3} ops/s {:.3} GiB/s",
            report.name, thr.ops_per_sec, thr.gibibytes_per_sec,
        ));
    }
    lines
}

fn emit(report: &BenchReport) {
    for line in render_lines(report) {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases::{
        boundary, ArchiveParse, CrcAbsorb, FormatDetect, FormatRoundtrip, JsonRoundtrip,
        PagedKvCycle, RngSample, SamplerSample, Sha256Digest, ShapeArithmetic, WeightShard,
    };
    use crate::gate::{CaseArchive, Layer};

    bench!(crc32_absorb, CrcAbsorb::new());
    bench!(sha256_digest, Sha256Digest::new());
    bench!(rng_sample, RngSample::new());
    bench!(json_roundtrip, JsonRoundtrip::new());
    bench!(shape_arithmetic, ShapeArithmetic::new());
    bench!(format_detect, FormatDetect::new());
    bench!(archive_parse, ArchiveParse::new());
    bench!(weight_shard, WeightShard::new());
    bench!(format_roundtrip, FormatRoundtrip::new());
    bench!(sampler_sample, SamplerSample::new());
    bench!(paged_kv_cycle, PagedKvCycle::new());

    /// 档案驱动汇总入口：遍历 bench 层全部用例，按执行体名经注册表取夹具；
    /// 轮次 / 暖身走用例 → 档案缺省 → 门禁三级回退。未注册用例逐条告警并在末尾断言
    /// 归零——注册闭合由 [`crate::cases::tests`] 一致性测试在常规测试下强制，本入口
    /// 不在运行期静默空跑。
    #[test]
    #[ignore = "release archive-driven benchmark: cargo test --release -- --ignored --nocapture"]
    fn archive_driven() {
        let archive = CaseArchive::load().expect("case archive loads");
        let mut skipped = 0usize;
        for spec in archive.layer(Layer::Bench) {
            let Some(mut case) = boundary(&spec.executor, Some(spec)) else {
                skipped += 1;
                eprintln!(
                    "[skip] {}: executor {:?} unregistered",
                    spec.name, spec.executor
                );
                continue;
            };
            let rounds = spec.rounds(&archive.defaults);
            let warmup = spec.warmup(&archive.defaults);
            run_dyn(&spec.name, case.as_mut(), rounds, warmup);
        }
        assert_eq!(skipped, 0, "{skipped} bench executor(s) unregistered");
    }
}
