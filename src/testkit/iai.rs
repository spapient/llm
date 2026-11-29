//! 确定性基准层（iai 口径）：固定轮次、无暖身，逐轮采样后出 min / median / mean / max 纳秒。
//!
//! 与 [`crate::testkit::bench`] 的分工：bench 是 wall-clock harness——暖身 + 均值 / 最优 + 吞吐
//! 推算；iai 口径贴近 iai 框架的确定性定位：不做统计回归、不按机器抖动选最优，固定样本量内
//! 汇总分布档位（最小 / 中位 / 均值 / 最大），便于跨提交稳定对比极小操作。不引 iai crate，
//! 计时仍走 [`std::time::Instant`]。
//!
//! 用例登记为 `#[ignore]` 测试（`iai_` 前缀），常规 `cargo test` 跳过；release 下
//! `cargo test --release -- --ignored --nocapture iai` 只跑本层用例，对齐 xtask `iai` 阶段。
//! 用例只覆盖纯逻辑边界；设备侧内核时延依赖真实后端，不在本层冒充测量结论。

use std::time::{Duration, Instant};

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
    let iterations = env_rounds("LLM2_IAI_ITERS", DEFAULT_ITERS);
    let mut samples: Vec<Duration> = Vec::with_capacity(iterations as usize);

    for iter in 0..iterations {
        let start = Instant::now();
        case.run(iter);
        samples.push(start.elapsed());
    }

    let total: Duration = samples.iter().sum();
    let mean = Duration::from_nanos(total.as_nanos() as u64 / iterations.max(1));
    samples.sort_unstable();
    let median = median(&samples);
    let min = samples[0];
    let max = samples[samples.len() - 1];

    let report = IaiReport {
        name: case.name().to_string(),
        iterations,
        mean_ns: mean.as_nanos() as u64,
        median_ns: median.as_nanos() as u64,
        min_ns: min.as_nanos() as u64,
        max_ns: max.as_nanos() as u64,
    };
    emit(&report);
    report
}

/// 环境变量覆盖轮次；缺失、非法或小于 1 时回退缺省。
fn env_rounds(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
        .max(1)
}

/// 已升序样本的中位时长；偶数样本取中间两档纳秒均值。
fn median(sorted: &[Duration]) -> Duration {
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        let lower = sorted[mid - 1].as_nanos();
        let upper = sorted[mid].as_nanos();
        Duration::from_nanos(((lower + upper) / 2) as u64)
    }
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
    use crate::config::archive::parse_operators;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::format::detect;
    use crate::pipeline::dispatch::Dispatcher;
    use crate::std::shape::{MemoryLayout, Shape, Strides};
    use crate::testkit::unit::{fixture_operators_text, fixture_profile};

    const SHAPES: [&[usize]; 4] = [&[2, 3, 4], &[16, 32], &[1, 512, 7], &[8, 8, 8, 8]];

    /// 形状元素数推算 + 行主序步长推导。
    struct ShapeArithmetic;

    impl IaiCase for ShapeArithmetic {
        fn name(&self) -> &str {
            "iai_shape_numel_strides"
        }

        fn run(&mut self, iter: u64) {
            let dims = SHAPES[iter as usize % SHAPES.len()];
            let shape = Shape::new(dims);
            let _ = shape.numel_checked();
            let _ = Strides::row_major(&shape);
        }
    }

    /// 算子行式档案解析（文本一次性载入，每轮解析）。
    struct ArchiveParse {
        text: String,
    }

    impl ArchiveParse {
        fn load() -> Self {
            Self {
                text: fixture_operators_text(),
            }
        }
    }

    impl IaiCase for ArchiveParse {
        fn name(&self) -> &str {
            "iai_operators_archive_parse"
        }

        fn run(&mut self, _iter: u64) {
            let _ = parse_operators(&self.text);
        }
    }

    /// 按名选核：画像配置已灌入，每轮走偏好链匹配。
    struct DispatchSelect {
        dispatcher: Dispatcher,
    }

    impl DispatchSelect {
        fn load() -> Self {
            Self {
                dispatcher: Dispatcher::from_profile(&fixture_profile()),
            }
        }
    }

    impl IaiCase for DispatchSelect {
        fn name(&self) -> &str {
            "iai_dispatch_select_by_name"
        }

        fn run(&mut self, _iter: u64) {
            let _ = self.dispatcher.select_name(
                "matmul",
                DeviceId::cpu(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[],
            );
        }
    }

    /// 格式魔数 / 头识别。
    struct FormatDetect {
        buffers: [Vec<u8>; 3],
    }

    impl FormatDetect {
        fn load() -> Self {
            let zeros = vec![0u8; 16];
            let mut gguf = zeros.clone();
            gguf[0..4].copy_from_slice(b"GGUF");
            let mut l2mf = zeros.clone();
            l2mf[0..4].copy_from_slice(b"L2MF");
            Self {
                buffers: [zeros, gguf, l2mf],
            }
        }
    }

    impl IaiCase for FormatDetect {
        fn name(&self) -> &str {
            "iai_format_detect"
        }

        fn run(&mut self, iter: u64) {
            let buffer = &self.buffers[iter as usize % self.buffers.len()];
            let _ = detect(buffer);
        }
    }

    crate::iai!(iai_shape_arithmetic, ShapeArithmetic);
    crate::iai!(iai_archive_parse, ArchiveParse::load());
    crate::iai!(iai_dispatch_select, DispatchSelect::load());
    crate::iai!(iai_format_detect, FormatDetect::load());
}
