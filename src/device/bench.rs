//! GPU 前向性能基准（手动触发，不进常规测试套件）。
//!
//! 用法：`cargo test --features <后端> --lib bench -- --ignored --nocapture`
//! 例：`cargo test --features metal-mps --lib bench -- --ignored --nocapture`（Apple）；
//! `cargo test --features cuda --lib bench -- --ignored --nocapture`（NVIDIA）；
//! `cargo test --features musa --lib bench -- --ignored --nocapture`（摩尔线程，待真机）；
//! `cargo test --release --features opencl --lib bench_opencl -- --ignored --nocapture`
//! （Intel 核显 OpenCL，建议单 feature 避免与 sycl 互抢；UHD750 实测见 src/device/README.md）；
//! `cargo test --release --lib bench_cpu -- --ignored --nocapture`（native CPU 参考基线，
//! 用于量化 GPU L4 接通的加速比）。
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
/// f16 档输入在准备阶段 cast（真实推理中权重/激活本就 fp16），forward 内零转换。
#[allow(dead_code)] // 仅各 feature 门控的手动 bench 入口调用；零后端构建未引用
fn bench_matmul(vendor: &str, dtype: DType, m: usize, k: usize, n: usize, iters: usize) {
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let gpu = DeviceId::gpu(Vendor::new(vendor), 0);
    let (a, b) = match dtype {
        DType::F16 => {
            let ah = crate::dtype::float::f32_to_f16(0.5f32);
            let bh = crate::dtype::float::f32_to_f16(0.25f32);
            let sa = crate::storage::Storage::from_host_u16(vec![ah; m * k], gpu.clone());
            let sb = crate::storage::Storage::from_host_u16(vec![bh; k * n], gpu.clone());
            let a =
                crate::tensor::TensorView::contiguous(sa, crate::std::shape::Shape::new(&[m, k]))
                    .expect("a view");
            let b =
                crate::tensor::TensorView::contiguous(sb, crate::std::shape::Shape::new(&[k, n]))
                    .expect("b view");
            (a, b)
        }
        _ => {
            let a = write_view(&[m, k], &vec![0.5f32; m * k], gpu.clone()).expect("a view");
            let b = write_view(&[k, n], &vec![0.25f32; k * n], gpu.clone()).expect("b view");
            (a, b)
        }
    };
    let Ok(kernel) = dispatcher.select(
        OpKind::Matmul,
        gpu.clone(),
        dtype,
        MemoryLayout::RowMajor,
        &[a.clone(), b.clone()],
    ) else {
        eprintln!("[bench] {vendor} {dtype:?}: 无可用内核，跳过");
        return;
    };
    if kernel.strategy() != KernelStrategy::Vendor {
        eprintln!(
            "[bench] {vendor} {dtype:?}: 未命中厂商 GPU 内核（strategy={:?}），跳过",
            kernel.strategy()
        );
        return;
    }
    let ctx = GpuCtx(gpu);
    for _ in 0..5 {
        let _ = kernel
            .forward(&ctx, &[a.clone(), b.clone()])
            .expect("warmup forward");
    }
    let mut best = std::time::Duration::MAX;
    let start = Instant::now();
    for _ in 0..iters {
        // 逐次计时：均值反映稳定吞吐，最小值剔除 iGPU 显示合成/调度抖动，
        // 与「峰值实测」口径一致（min-of-N）。
        let t0 = Instant::now();
        let _ = kernel
            .forward(&ctx, &[a.clone(), b.clone()])
            .expect("forward");
        best = best.min(t0.elapsed());
    }
    let el = start.elapsed();
    let per = el / iters as u32;
    let gflops = 2.0 * (m * k * n) as f64 / per.as_secs_f64() / 1e9;
    let peak = 2.0 * (m * k * n) as f64 / best.as_secs_f64() / 1e9;
    eprintln!(
        "[bench] {vendor} {dtype:?} matmul {m}×{k}×{n}: {:>10.1?}/iter  (~{gflops:.1} GFLOP/s avg, {peak:.1} GFLOP/s min {:?}, {iters} iters)",
        per, best
    );
}

#[allow(dead_code)] // 仅各 feature 门控的手动 bench 入口调用；零后端构建未引用
fn run(vendor: &str) {
    // 小矩阵暴露固定开销，大矩阵暴露有效算力。
    bench_matmul(vendor, DType::F32, 64, 64, 64, 200);
    bench_matmul(vendor, DType::F32, 256, 256, 256, 100);
    bench_matmul(vendor, DType::F32, 512, 512, 512, 50);
    bench_matmul(vendor, DType::F32, 1024, 1024, 1024, 20);
    bench_matmul(vendor, DType::F32, 2048, 2048, 2048, 10);
    bench_matmul(vendor, DType::F32, 4096, 4096, 4096, 5);
    // fp16：厂商 fp16 内核（Apple GPU fp16 算力为 fp32 两倍）。
    bench_matmul(vendor, DType::F16, 1024, 1024, 1024, 20);
    bench_matmul(vendor, DType::F16, 2048, 2048, 2048, 10);
    bench_matmul(vendor, DType::F16, 4096, 4096, 4096, 5);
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

/// CPU 参考基线：opencl/sycl L4 之前，gpu:intel:0 只能回退到这条 native 参考路径，
/// 用于量化「GPU 内核接通」带来的加速比（同机同形状对比）。
#[test]
#[ignore]
fn bench_cpu() {
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let cpu = DeviceId::cpu();
    for (m, k, n, iters) in [(256usize, 256usize, 256usize, 3), (1024, 1024, 1024, 2)] {
        let a = write_view(&[m, k], &vec![0.5f32; m * k], cpu.clone()).expect("a view");
        let b = write_view(&[k, n], &vec![0.25f32; k * n], cpu.clone()).expect("b view");
        let kernel = dispatcher
            .select(
                OpKind::Matmul,
                cpu.clone(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[a.clone(), b.clone()],
            )
            .expect("cpu select");
        let ctx = GpuCtx(cpu.clone());
        let _ = kernel
            .forward(&ctx, &[a.clone(), b.clone()])
            .expect("warmup");
        let start = Instant::now();
        for _ in 0..iters {
            let _ = kernel
                .forward(&ctx, &[a.clone(), b.clone()])
                .expect("forward");
        }
        let per = start.elapsed() / iters;
        let gflops = 2.0 * (m * k * n) as f64 / per.as_secs_f64() / 1e9;
        eprintln!(
            "[bench] cpu reference F32 matmul {m}×{k}×{n}: {:>10.1?}/iter (~{gflops:.2} GFLOP/s)",
            per
        );
    }
}

#[test]
#[ignore]
fn bench_sycl() {
    #[cfg(feature = "sycl")]
    run("intel");
}

/// OpenCL（Intel 核显）：建议单 feature 运行，避免与 sycl 的 vendor 内核互相抢占：
/// `cargo test --features opencl --lib bench_opencl -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_opencl() {
    #[cfg(feature = "opencl")]
    run("intel");
}
