//! GPU 前向性能基准（手动触发，不进常规测试套件）。
//!
//! 用法：`cargo test --features <后端> --lib bench -- --ignored --nocapture`
//! 例：`cargo test --features metal-mps --lib bench -- --ignored --nocapture`（Apple）；
//! `cargo test --features cuda --lib bench -- --ignored --nocapture`（NVIDIA）；
//! `cargo test --features musa --lib bench -- --ignored --nocapture`（摩尔线程，待真机）。
//!
//! 量化每次 `forward` 的端到端延迟（含 host↔device 拷贝与桥内资源分配/对象创建），
//! 用于「桥内资源复用」等优化的前后对比。小矩阵主要暴露固定开销（分配/拷贝/对象创建），
//! 大矩阵主要暴露有效算力。只统计厂商 GPU 内核（strategy = vendor），非厂商路径直接跳过。

use crate::contract::ExecutionContext;
use crate::device::{DeviceId, Vendor};
use crate::dtype::DType;
use crate::prof::operator::OpKind;
use crate::reference::host::write_view;
use crate::std::shape::MemoryLayout;
use crate::strategy::KernelStrategy;
use std::time::Instant;

struct GpuCtx(DeviceId);
impl ExecutionContext for GpuCtx {
    fn device(&self) -> DeviceId {
        self.0.clone()
    }
}

/// 测某厂商 GPU matmul 在 (m,k,n) 下每次 forward 的平均延迟与有效 GFLOP/s。
fn bench_matmul(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let gpu = DeviceId::gpu(Vendor::new(vendor), 0);
    let a = write_view(&[m, k], &vec![0.5f32; m * k], gpu.clone()).expect("a view");
    let b = write_view(&[k, n], &vec![0.25f32; k * n], gpu.clone()).expect("b view");
    let Ok(kernel) = dispatcher.select(
        OpKind::Matmul,
        gpu.clone(),
        DType::F32,
        MemoryLayout::RowMajor,
        &[a.clone(), b.clone()],
    ) else {
        eprintln!("[bench] {vendor}: 无可用内核，跳过");
        return;
    };
    if kernel.strategy() != KernelStrategy::Vendor {
        eprintln!("[bench] {vendor}: 未命中厂商 GPU 内核（strategy={:?}），跳过", kernel.strategy());
        return;
    }
    let ctx = GpuCtx(gpu);
    for _ in 0..5 {
        let _ = kernel.forward(&ctx, &[a.clone(), b.clone()]).expect("warmup forward");
    }
    let start = Instant::now();
    for _ in 0..iters {
        let _ = kernel.forward(&ctx, &[a.clone(), b.clone()]).expect("forward");
    }
    let el = start.elapsed();
    let per = el / iters as u32;
    let gflops = 2.0 * (m * k * n) as f64 / per.as_secs_f64() / 1e9;
    eprintln!(
        "[bench] {vendor} matmul {m}×{k}×{n}: {:>10.1?}/iter  (~{gflops:.1} GFLOP/s, {iters} iters)",
        per
    );
}

fn run(vendor: &str) {
    // 小矩阵暴露固定开销，大矩阵暴露有效算力。
    bench_matmul(vendor, 64, 64, 64, 200);
    bench_matmul(vendor, 256, 256, 256, 100);
    bench_matmul(vendor, 512, 512, 512, 50);
    bench_matmul(vendor, 1024, 1024, 1024, 20);
    bench_matmul(vendor, 2048, 2048, 2048, 10);
    bench_matmul(vendor, 4096, 4096, 4096, 5);
}

#[test]
#[ignore]
fn bench_metal() {
    #[cfg(all(feature = "metal-mps", target_vendor = "apple"))]
    run("apple");
}

#[test]
#[ignore]
fn bench_cuda() {
    #[cfg(feature = "cuda")]
    run("nvidia");
}

#[test]
#[ignore]
fn bench_musa() {
    #[cfg(feature = "musa")]
    run("mthreads");
}
