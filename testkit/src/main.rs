//! 性能取证独立入口：在 binary 根部安装计数分配器，按夹具名跑若干轮并输出分配计数基线。
//!
//! 全局分配器只能在最终 binary 根部声明（依赖 lib 内声明被忽略）；本入口即为计数取证进程。
//! lib 单测进程不替换全局分配器，[`llm::alloc::measure::measure`] 在其中返回 `None` 的防空过
//! 语义保持不变。本入口只采集主机参考路径的分配流量，不触设备侧句柄。

use llm::alloc::measure::{self, CountingAlloc};
use testkit::cases::{self, EXECUTORS};
use testkit::gate::{CaseSpec, Layer};

/// 计数分配器：透传 System 并累加当前线程分配流量。
#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc::new();

fn main() {
    std::process::exit(run(std::env::args().skip(1).collect()));
}

/// 解析参数并跑一轮取证；未知执行体退出码 `2`，分配器未激活退出码 `1`，成功 `0`。
fn run(args: Vec<String>) -> i32 {
    CountingAlloc::mark_active();
    let Some(executor) = args.first().cloned() else {
        print_list();
        return 0;
    };
    let rounds = args
        .get(1)
        .and_then(|raw| raw.parse::<u64>().ok())
        .unwrap_or(100);

    let spec = CaseSpec {
        name: executor.clone(),
        area: "bench".into(),
        layer: Layer::Bench,
        executor: executor.clone(),
        format: None,
        shape: None,
        op: None,
        rounds: Some(rounds),
        warmup: Some(0),
        seed: None,
        samples: None,
        mutations: None,
        ops: None,
        bytes: None,
    };
    let Some(mut case) = cases::boundary(&executor, &spec) else {
        eprintln!("unknown boundary '{executor}'; available: {}", list());
        return 2;
    };

    let Some((stats, ())) = measure::measure(|| {
        for iter in 0..rounds {
            case.step(iter);
        }
    }) else {
        eprintln!("counting allocator not active");
        return 1;
    };

    println!(
        "[{executor}] rounds={rounds} allocs={} frees={} bytes={}",
        stats.alloc_count, stats.free_count, stats.requested_bytes
    );
    0
}

/// 已登记执行体键清单，供未知命令提示复用。
fn list() -> String {
    EXECUTORS.join(", ")
}

fn print_list() {
    println!("usage: testkit <boundary> [rounds]");
    println!("boundaries: {}", list());
}
