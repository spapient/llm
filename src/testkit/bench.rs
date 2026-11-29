//! 性能基准层：release 下经 `--ignored` 触发的自研计时 harness。
//!
//! 对齐 xtask `bench` 阶段：基准用例登记为 `#[ignore]` 测试函数，常规 `cargo test` 跳过；
//! `cargo test --release -- --ignored --nocapture` 逐例计时，报告行经 `eprintln!` 透出。
//! 不引 criterion：骨架阶段只做 wall-clock 均值 / 最优与吞吐推算；统计显著性、回归基线
//! 比对与火焰图采样留 P2。
//!
//! 用例只覆盖纯逻辑边界（形状算术、档案解析、选核、分片、KV 簿籍、格式识别）；设备侧
//! 内核时延依赖真实后端，不在本层冒充测量结论。

use crate::std::shape::{MemoryLayout, Shape, Strides};
use std::time::{Duration, Instant};

/// 单个基准用例：待测操作 + 每轮工作量。构造器负责一次性准备（装载档案、建注册表），
/// [`run`](Benchmark::run) 内只留待测操作。
pub trait Benchmark {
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
pub struct Report {
    pub name: String,
    pub iterations: u64,
    pub warmup: u64,
    pub ns_per_iter: u64,
    pub best_ns_per_iter: u64,
    pub ops_per_sec: f64,
    pub bytes_per_sec: Option<f64>,
}

const DEFAULT_WARMUP: u64 = 100;
const DEFAULT_ITERATIONS: u64 = 1000;

/// 跑一个基准：先暖身不计入，再计时迭代并产出报告；报告同时打到 stderr。
pub fn run<B: Benchmark>(bench: &mut B) -> Report {
    let warmup = env_rounds("LLM2_BENCH_WARMUP", DEFAULT_WARMUP);
    let iterations = env_rounds("LLM2_BENCH_ITERS", DEFAULT_ITERATIONS);

    for iter in 0..warmup {
        bench.run(iter);
    }

    let start = Instant::now();
    let mut best = Duration::MAX;
    for iter in 0..iterations {
        let round_start = Instant::now();
        bench.run(iter);
        let elapsed = round_start.elapsed();
        if elapsed < best {
            best = elapsed;
        }
    }
    let total = start.elapsed();

    let total_ns = total.as_nanos() as u64;
    let ns_per_iter = total_ns / iterations.max(1);
    let best_ns_per_iter = best.as_nanos() as u64;
    let elapsed_secs = total.as_secs_f64().max(f64::MIN_POSITIVE);
    let ops_per_sec = iterations as f64 / elapsed_secs;
    let bytes_per_sec = (bench.work_per_iter() > 0)
        .then(|| bench.work_per_iter() as f64 * iterations as f64 / elapsed_secs);

    let report = Report {
        name: bench.name().to_string(),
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

fn env_rounds(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
        .max(1)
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

fn emit(report: &Report) {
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
mod benches {
    use super::*;
    use crate::config::archive::parse_operators;
    use crate::config::ProfileConfig;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
    use crate::format::detect;
    use crate::pipeline::dispatch::Dispatcher;
    use crate::testkit::unit::fixture_view;
    use crate::weight::{FormatKind, WeightBag, WeightEntry};

    const SHAPES: [&[usize]; 4] = [&[2, 3, 4], &[16, 32], &[1, 512, 7], &[8, 8, 8, 8]];

    /// 形状元素数推算 + 行主序步长推导。
    struct ShapeArithmetic;

    impl Benchmark for ShapeArithmetic {
        fn name(&self) -> &str {
            "shape_numel_strides"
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
            let path = format!("{}/.cargo/device/operators.ops", env!("CARGO_MANIFEST_DIR"));
            let text = std::fs::read_to_string(&path).expect("operators.ops readable");
            Self { text }
        }
    }

    impl Benchmark for ArchiveParse {
        fn name(&self) -> &str {
            "operators_archive_parse"
        }

        fn run(&mut self, _iter: u64) {
            let _ = parse_operators(&self.text);
        }

        fn work_per_iter(&self) -> usize {
            self.text.len()
        }
    }

    /// 按名选核：画像配置已灌入，每轮走偏好链匹配。
    struct DispatchSelect {
        dispatcher: Dispatcher,
    }

    impl DispatchSelect {
        fn load() -> Self {
            let path = format!("{}/.cargo/device/device.toml", env!("CARGO_MANIFEST_DIR"));
            let profile = ProfileConfig::load_device_file(&path).expect("profile loads");
            Self {
                dispatcher: Dispatcher::from_profile(&profile),
            }
        }
    }

    impl Benchmark for DispatchSelect {
        fn name(&self) -> &str {
            "dispatch_select_by_name"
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

    /// 权重包首维二分片（零拷贝视图切片簿籍）。
    struct WeightShard {
        bag: WeightBag,
    }

    impl WeightShard {
        fn load() -> Self {
            let view = fixture_view(&[8, 4]).expect("fixture view");
            let mut bag = WeightBag::new(FormatKind::L2m);
            bag.insert("w", WeightEntry::new(view));
            Self { bag }
        }
    }

    impl Benchmark for WeightShard {
        fn name(&self) -> &str {
            "weight_shard_split"
        }

        fn run(&mut self, iter: u64) {
            let rank = iter % 2;
            let _ = self.bag.slice_shard(0, rank as u32, 2);
        }
    }

    /// KV 块分配 → 释放簿籍循环。
    struct PagedKvCycle {
        manager: PagedKvManager,
    }

    impl PagedKvCycle {
        fn load() -> Self {
            let config = PagedKvConfig {
                block_size: 4,
                num_blocks: 64,
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 1,
                dtype: DType::F32,
            };
            Self {
                manager: PagedKvManager::new(config),
            }
        }
    }

    impl Benchmark for PagedKvCycle {
        fn name(&self) -> &str {
            "paged_kv_alloc_free"
        }

        fn run(&mut self, iter: u64) {
            let req = iter + 1;
            if self.manager.alloc(req, 4).is_ok() {
                self.manager.free(req);
            }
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

    impl Benchmark for FormatDetect {
        fn name(&self) -> &str {
            "format_detect"
        }

        fn run(&mut self, iter: u64) {
            let buffer = &self.buffers[iter as usize % self.buffers.len()];
            let _ = detect(buffer);
        }
    }

    crate::bench!(shape_arithmetic, ShapeArithmetic);
    crate::bench!(archive_parse, ArchiveParse::load());
    crate::bench!(dispatch_select, DispatchSelect::load());
    crate::bench!(weight_shard, WeightShard::load());
    crate::bench!(paged_kv_cycle, PagedKvCycle::load());
    crate::bench!(format_detect, FormatDetect::load());
}
