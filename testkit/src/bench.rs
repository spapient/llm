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

use crate::archive::{CaseSpec, Defaults};
use crate::cases as fixtures;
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
    let warmup = measure::rounds("LLM2_BENCH_WARMUP", gate.bench.warmup);
    let iterations = measure::rounds("LLM2_BENCH_ITERS", gate.bench.iterations);
    run_named(B::LABEL, case, iterations, warmup)
}

/// 按显式口径跑一个基准：用例名、轮次与暖身由调用方（用例档案）给定。
pub fn run_named<B: BoundaryOp>(name: &str, case: &mut B, rounds: u64, warmup: u64) -> BenchReport {
    let iterations = rounds.max(1) as usize;
    let warmup = warmup as usize;
    let samples = measure::sample_step(|iter| case.step(iter), iterations, warmup);

    let summary = Summary::summarize_standard(&samples).expect("非空样本");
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

/// 跑一条档案用例：按执行体名构造夹具，套用档案的轮次 / 暖身与工作量口径。
pub fn run_case(spec: &CaseSpec, defaults: &Defaults) -> BenchReport {
    let inner = fixtures::boundary(&spec.executor, spec)
        .unwrap_or_else(|| panic!("unknown bench executor {:?}", spec.executor));
    let mut case = fixtures::Metered::new(inner, spec);
    run_named(
        &spec.name,
        &mut case,
        spec.rounds(defaults),
        spec.warmup(defaults),
    )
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

fn emit(report: &BenchReport) {
    let tail = measure::quantiles_tail(&report.summary);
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
    use crate::archive::{Layer, TestArchive};

    /// 档案驱动入口：`.cargo/testkit/test.toml` 中 `layer = "bench"` 的每条 `[[cases]]` 各计一次时，
    /// 逐条透出标准报告行供基线建档。**加一条配置即加一个基准**，无需改本文件。
    #[test]
    #[ignore = "release benchmark: cargo test --release -- --ignored --nocapture bench"]
    fn bench_archive() {
        let archive = TestArchive::load().expect("test archive loads");
        let specs = archive.layer(Layer::Bench);
        assert!(!specs.is_empty(), "bench layer declares cases");
        for spec in specs {
            super::run_case(spec, &archive.defaults);
        }
    }
}
