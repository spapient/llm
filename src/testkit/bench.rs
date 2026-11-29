//! 性能基准层：release 下经 `--ignored` 触发的自研 wall-clock 计时 harness。
//!
//! 对齐 xtask `bench` 阶段：基准用例登记为 `#[ignore]` 测试函数，常规 `cargo test` 跳过；
//! `cargo test --release -- --ignored --nocapture` 逐例计时，报告行经 `eprintln!` 透出。
//! 不引 criterion：骨架阶段只做 wall-clock 均值 / 最优与吞吐推算；统计显著性、回归基线
//! 比对与火焰图采样留 P2。
//!
//! 计时原语（轮次配置、样本统计）归 [`crate::testkit::measure`]；待测边界夹具归
//! [`crate::testkit::cases`]，本层只保留用例契约、报告模型与登记宏。

use std::time::Instant;

use crate::testkit::measure::{self, Samples};

/// 单个基准用例：待测操作 + 每轮工作量。构造器负责一次性准备（装载档案、建注册表），
/// [`run`](BenchCase::run) 内只留待测操作。
pub trait BenchCase {
    /// 用例名（报告行定位用）。
    fn name(&self) -> &str;

    /// 执行第 `iter` 轮；可变接收者容纳有状态用例（如 KV 块分配 / 释放循环）。
    fn run(&mut self, iter: u64);

    /// 每轮处理的元素 / 字节规模；0 表示只报延迟，不推算吞吐。
    fn work_per_iter(&self) -> usize {
        0
    }
}

/// 计时报告：均值 / 最优单轮时延、吞吐与工作量。
#[derive(Clone, Debug)]
pub struct BenchReport {
    /// 用例名。
    pub name: String,
    /// 采样轮次。
    pub iterations: u64,
    /// 暖身轮次（不计入样本）。
    pub warmup: u64,
    /// 均值 ns/iter。
    pub ns_per_iter: u64,
    /// 最优单轮 ns/iter。
    pub best_ns_per_iter: u64,
    /// 单流 ops/s。
    pub ops_per_sec: f64,
    /// 吞吐字节速率（MB/s 口径）；无工作量时为 `None`。
    pub bytes_per_sec: Option<f64>,
}

const DEFAULT_WARMUP: u64 = 100;
const DEFAULT_ITERATIONS: u64 = 1000;

/// 跑一个基准：先暖身不计入，再计时迭代并产出报告；报告同时打到 stderr。
pub fn run<C: BenchCase>(case: &mut C) -> BenchReport {
    let warmup = measure::rounds("LLM2_BENCH_WARMUP", DEFAULT_WARMUP);
    let iterations = measure::rounds("LLM2_BENCH_ITERS", DEFAULT_ITERATIONS);

    for iter in 0..warmup {
        case.run(iter);
    }

    let mut samples = Samples::with_capacity(iterations as usize);
    let start = Instant::now();
    for iter in 0..iterations {
        samples.push(measure::time_once(|| case.run(iter)));
    }
    let total = start.elapsed();

    let elapsed_secs = total.as_secs_f64().max(f64::MIN_POSITIVE);
    let ns_per_iter = (total.as_nanos() as u64) / iterations.max(1);
    let best_ns_per_iter = samples.min_ns();
    let ops_per_sec = iterations as f64 / elapsed_secs;
    let bytes_per_sec = (case.work_per_iter() > 0)
        .then(|| case.work_per_iter() as f64 * iterations as f64 / elapsed_secs);

    let report = BenchReport {
        name: case.name().to_string(),
        iterations,
        warmup,
        ns_per_iter,
        best_ns_per_iter,
        ops_per_sec,
        bytes_per_sec,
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
    let throughput = report
        .bytes_per_sec
        .map(|bytes| format!("  {:.2} MB/s", bytes / 1e6))
        .unwrap_or_default();
    eprintln!(
        "bench {:<28} n={:<5} warmup={:<4} {:>10} ns/iter (best {:>8})  {:>10.2} ops/s{}",
        report.name,
        report.iterations,
        report.warmup,
        report.ns_per_iter,
        report.best_ns_per_iter,
        report.ops_per_sec,
        throughput
    );
}

#[cfg(test)]
mod cases {
    use super::*;
    use crate::testkit::cases as boundary;

    impl BenchCase for boundary::ShapeArithmetic {
        fn name(&self) -> &str {
            boundary::ShapeArithmetic::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    impl BenchCase for boundary::ArchiveParse {
        fn name(&self) -> &str {
            boundary::ArchiveParse::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }

        fn work_per_iter(&self) -> usize {
            self.work()
        }
    }

    impl BenchCase for boundary::DispatchSelect {
        fn name(&self) -> &str {
            boundary::DispatchSelect::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    impl BenchCase for boundary::WeightShard {
        fn name(&self) -> &str {
            boundary::WeightShard::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    impl BenchCase for boundary::PagedKvCycle {
        fn name(&self) -> &str {
            boundary::PagedKvCycle::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    impl BenchCase for boundary::FormatDetect {
        fn name(&self) -> &str {
            boundary::FormatDetect::LABEL
        }

        fn run(&mut self, iter: u64) {
            self.step(iter);
        }
    }

    crate::bench!(shape_arithmetic, boundary::ShapeArithmetic);
    crate::bench!(archive_parse, boundary::ArchiveParse::load());
    crate::bench!(dispatch_select, boundary::DispatchSelect::load());
    crate::bench!(weight_shard, boundary::WeightShard::load());
    crate::bench!(paged_kv_cycle, boundary::PagedKvCycle::load());
    crate::bench!(format_detect, boundary::FormatDetect::load());
}
