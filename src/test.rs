//! 测试登记原语与 lib 测试树共享夹具。
//!
//! - [`rstest!`]：常规单测入口宏——用例只经本宏生成，测试源码禁止裸写 `#[test]`；
//!   参数由调用方字面量直接传入，宏只负责登记入口。
//! - [`bench_case!`]：手动真机基准入口宏——生成 `#[ignore]` 用例，release 下经
//!   `--ignored` 触发；设备 / 基线基准因需挂后端 feature，不能进不挂 feature 的 testkit，
//!   故就近留在 lib 测试基座。
//! - 共享夹具（`#[cfg(test)]`）：主机 CPU 存储 / 连续视图构造与维度断言，收敛自各业务模块
//!   的 `#[cfg(test)] mod tests`；CPU 参考夹具不触设备句柄，设备基准夹具例外（feature 门控）。
//!
//! 跨层 harness（属性 / 模糊 / 回路 / 覆盖率，以及 CPU 中立基准）外置到工作区成员 crate
//! `testkit`，单向依赖本 crate；本文件只保留 lib 测试树自包含所需的最小原语。
//!
//! 用法（示意，不参与编译）：
//! ```text
//! rstest!(shape_numel, [[2, 3, 4], 24] {
//!     let shape = Shape::new(&[2, 3, 4]);
//!     assert_eq!(shape.numel_checked().expect("numel"), 24);
//! });
//! ```

#[macro_export]
macro_rules! rstest {
    ($name:ident, [$( $arg:expr ),*] $body:block) => {
        #[test]
        fn $name() {
            let _ = ($( $arg ),*);
            $body
        }
    };
}

/// 手动真机基准登记宏：生成 `#[test] #[ignore]` 入口，常规 `cargo test` 跳过；
/// release 下 `cargo test --release --features <栈> --lib <name> -- --ignored --nocapture` 触发。
/// 与 [`rstest!`] 并列：常规单测走 `rstest!`，设备 / 基线手动基准走本宏。
#[macro_export]
macro_rules! bench_case {
    ($name:ident, $body:block) => {
        #[test]
        #[ignore = "release benchmark: cargo test --release --features <stack> -- --ignored --nocapture"]
        fn $name() $body
    };
}

#[cfg(test)]
use crate::api::ExecutionContext;
#[cfg(test)]
use crate::device::registry::{DeviceArchive, DriverArchive, FirmwareArchive, FrameworkArchive};
#[cfg(test)]
use crate::dtype::DType;
#[cfg(test)]
use crate::identity::DeviceId;
#[cfg(test)]
use crate::identity::Vendor;
#[cfg(test)]
use crate::meta::archive_paths;
#[cfg(test)]
use crate::pipeline::register_reference;
#[cfg(test)]
use crate::prof::operator::OpKind;
#[cfg(test)]
use crate::reference::host::write_view;
#[cfg(test)]
use crate::registry::Dispatcher;
#[cfg(test)]
use crate::shape::MemoryLayout;
#[cfg(test)]
use crate::shape::Shape;
#[cfg(test)]
use crate::std::error::{FrameError, Result};
#[cfg(test)]
use crate::std::toml::load_table;
#[cfg(test)]
use crate::storage::Storage;
#[cfg(test)]
use crate::strategy::KernelStrategy;
#[cfg(test)]
use crate::tensor::TensorView;
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::time::{Duration, Instant};

/// 随仓设备 / 栈 / 驱动 / 固件档案夹具：测试与装配入口共享同一路径事实源，断言回查条目
/// 自身字段，不在测试里内联第二份设备画像。
#[cfg(test)]
pub(crate) fn fixture_archives() -> Result<(
    DeviceArchive,
    FrameworkArchive,
    DriverArchive,
    FirmwareArchive,
)> {
    fn load(path: &std::path::Path) -> Result<crate::std::toml::Table> {
        let text = path.to_str().ok_or_else(|| {
            FrameError::Format(format!("{}: archive path not utf-8", path.display()))
        })?;
        load_table(text)
    }
    let paths = archive_paths();
    Ok((
        DeviceArchive::from_table(&load(&paths.device)?)?,
        FrameworkArchive::from_table(&load(&paths.framework)?)?,
        DriverArchive::load(paths)?,
        FirmwareArchive::from_table(&load(&paths.firmware)?)?,
    ))
}

/// 主机 CPU 存储：按元素数 × 单元素字节申请；量化类型按 1B 下限估算。
#[cfg(test)]
fn fixture_storage(dims: &[usize], dtype: DType) -> Result<Arc<Storage>> {
    let numel: usize = dims.iter().product();
    let bytes = numel * dtype.scalar_bytes().max(1);
    Storage::alloc(bytes, dtype, DeviceId::cpu(), 1)
}

/// 主机连续行主序视图（F32）。
#[cfg(test)]
pub(crate) fn fixture_view(dims: &[usize]) -> Result<TensorView> {
    let storage = fixture_storage(dims, DType::F32)?;
    TensorView::contiguous(storage, Shape::new(dims))
}

/// 断言视图形状与期望维度逐维一致。
#[cfg(test)]
pub(crate) fn assert_dims(view: &TensorView, expected: &[usize]) {
    assert_eq!(view.shape().dims(), expected);
}

/// 主机连续 F32 视图：按小端元素列表构造（测试夹具，不触设备侧句柄）。
#[cfg(test)]
pub(crate) fn fixture_f32(dims: &[usize], elems: &[f32]) -> TensorView {
    let mut bytes = Vec::with_capacity(elems.len() * 4);
    for e in elems {
        bytes.extend_from_slice(&e.to_le_bytes());
    }
    let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(dims)).expect("view")
}

/// 读回连续 F32 视图的小端元素列表（测试夹具）。
#[cfg(test)]
pub(crate) fn read_f32(view: &TensorView) -> Vec<f32> {
    let bytes = view.storage().host_bytes().expect("host bytes");
    (0..view.numel_checked().expect("numel"))
        .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
        .collect()
}

/// 数值对拍：长度逐元素一致后按绝对 + 相对容差断言；`label` 标识后端便于定位失配索引。
/// 仅各后端 feature 的测试 mod 调用；零后端默认构建下无引用，故放宽 dead_code。
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol + tol * e.abs(),
            "index {i}: {label} {a} vs reference {e}"
        );
    }
}

/// splitmix64 伪随机字节源：固定种子，失败 witness 可回查（测试夹具）。
#[cfg(test)]
pub(crate) fn splitmix_bytes(seed: u64) -> impl FnMut() -> u8 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        (z ^ (z >> 31)) as u8
    }
}

/// 主机 CPU 参考注册表：登记全部参考内核，供测试经擦除 `&dyn KernelRegistry` 派发。
#[cfg(test)]
pub(crate) fn fixture_reference_registry() -> Dispatcher {
    let mut registry = Dispatcher::new();
    register_reference(&mut registry, DeviceId::cpu());
    registry
}

/// 主机 CPU 原生执行上下文：测试前向统一复用，避免每用例重复构造设备与框架。
#[cfg(test)]
pub(crate) fn fixture_cpu_ctx() -> crate::context::Context {
    crate::context::Context::new(DeviceId::cpu(), crate::identity::Framework::native())
}

// ── 设备 / 基线手动基准夹具（feature 门控，release + `--ignored` 触发）─────────────
// 与主机 CPU 参考路径夹具不同，本段触设备厂商句柄；无对应 feature / 真机时入口空跑跳过。

/// 最小执行上下文：只回绑设备标识，供厂商内核前向调用。各后端测试 mod 共用。
#[cfg(test)]
pub(crate) struct GpuCtx(pub(crate) DeviceId);

#[cfg(test)]
impl ExecutionContext for GpuCtx {
    fn device(&self) -> DeviceId {
        self.0.clone()
    }
}

/// 随仓 framework 档案夹具：各后端测试 mod 共用同一 toml 事实源，不内联第二份装载样板。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控测试 mod 调用；零后端构建未引用
pub(crate) fn fixture_frameworks() -> FrameworkArchive {
    let paths = archive_paths();
    let table =
        load_table(paths.framework.to_str().expect("utf-8")).expect("framework archive parses");
    FrameworkArchive::from_table(&table).expect("framework archive valid")
}

/// 绑定指定设备的连续 F32 视图：厂商后端测试入参夹具。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控测试 mod 调用；零后端构建未引用
pub(crate) fn gpu_f32_view(device: DeviceId, dims: &[usize], elems: &[f32]) -> TensorView {
    write_view(dims, elems, device).expect("view")
}

/// 测某厂商 GPU matmul 在 (m,k,n) 下每次 forward 的平均延迟与有效 GFLOP/s。
/// f16 档输入在准备阶段 cast（真实推理中权重 / 激活本就 fp16），forward 内零转换。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_matmul(vendor: &str, dtype: DType, m: usize, k: usize, n: usize, iters: usize) {
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let gpu = DeviceId::gpu(Vendor::new(vendor), 0);
    let (a, b) = match dtype {
        DType::F16 => {
            let ah = crate::dtype::float::f32_to_f16(0.5f32);
            let bh = crate::dtype::float::f32_to_f16(0.25f32);
            let sa = Storage::from_host_u16(vec![ah; m * k], gpu.clone());
            let sb = Storage::from_host_u16(vec![bh; k * n], gpu.clone());
            let a = TensorView::contiguous(sa, Shape::new(&[m, k])).expect("a view");
            let b = TensorView::contiguous(sb, Shape::new(&[k, n])).expect("b view");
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
    let mut forward = || kernel.forward(&ctx, &[a.clone(), b.clone()]).map(|_| ());
    warmup(5, &mut forward);
    let (per, best) = per_iter(iters, &mut forward);
    let id = format!(
        "gpu_{}_matmul_{}_{}",
        Vendor::new(vendor).as_str(),
        m,
        dtype.as_str()
    );
    report(&id, iters, 2 * m * k * n, per, best);
}

/// 张量并行对照：`tensor_world = 2` 装配后对同一 `m×k×n` 计时，报告行 `id` 带 `tp2`，
/// 与单卡行并列归档；本栈不足两张卡时如实跳过（此时选到的仍是单卡内核）。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_tensor_parallel(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
    let two_cards = crate::pipeline::backend_stacks()
        .iter()
        .any(|(devices, _)| devices.len() >= 2 && devices[0].vendor.as_str() == vendor);
    if !two_cards {
        eprintln!("[bench] {vendor} tp2: 本栈不足两张卡，跳过");
        return;
    }
    let mut profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    profile.parallel.tensor_world = 2;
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
        eprintln!("[bench] {vendor} tp2: 无可用内核，跳过");
        return;
    };
    let ctx = GpuCtx(gpu);
    let mut forward = || kernel.forward(&ctx, &[a.clone(), b.clone()]).map(|_| ());
    warmup(3, &mut forward);
    let (per, best) = per_iter(iters, &mut forward);
    let id = format!("gpu_{}_tp2_matmul_{m}_f32", Vendor::new(vendor).as_str());
    report(&id, iters, 2 * m * k * n, per, best);
}

/// 权重常驻对照：无状态 `forward([a, b])` 每轮重新上传 B，常驻 `bind(b)` 一次后每轮只搬 A/C。
/// 解码形状（M 小、权重 64 MB）下无状态耗时由权重上传主导，是常驻收益的直接判据。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_resident(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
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
        eprintln!("[bench] {vendor} resident: 无可用内核，跳过");
        return;
    };
    if kernel.strategy() != KernelStrategy::Vendor {
        eprintln!("[bench] {vendor} resident: 未命中厂商 GPU 内核，跳过");
        return;
    }
    let ctx = GpuCtx(gpu);
    let mut stateless = || kernel.forward(&ctx, &[a.clone(), b.clone()]).map(|_| ());
    warmup(3, &mut stateless);
    let (stateless_per, _) = per_iter(iters, &mut stateless);
    let Some(bound) = kernel.bind(&b).expect("bind") else {
        eprintln!("[bench] {vendor} resident: 桥缺常驻符号，跳过");
        return;
    };
    let mut resident = || bound.forward(&ctx, &a).map(|_| ());
    warmup(3, &mut resident);
    let (resident_per, resident_best) = per_iter(iters, &mut resident);
    let id = format!(
        "gpu_{}_resident_matmul_{m}_f32",
        Vendor::new(vendor).as_str()
    );
    let speedup = stateless_per.as_secs_f64() / resident_per.as_secs_f64();
    report(&id, iters, 2 * m * k * n, resident_per, resident_best);
    eprintln!(
        "[{id}] stateless={:.0}ns resident={:.0}ns speedup={speedup:.2}x",
        stateless_per.as_nanos(),
        resident_per.as_nanos()
    );
}

/// f16 权重常驻对照：镜像 [`bench_resident`]，`llm_hgemm_idx`（常驻）vs `llm_hgemm`
/// （无状态每轮重传 B）。验证 W-5 收益边界：固定开销区间（M 小）与带宽区间（M 大）。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_resident_f16(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
    use crate::dtype::float::f32_to_f16;
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let gpu = DeviceId::gpu(Vendor::new(vendor), 0);
    let ah: Vec<u16> = vec![f32_to_f16(0.5f32); m * k];
    let bh: Vec<u16> = vec![f32_to_f16(0.25f32); k * n];
    let a = crate::tensor::TensorView::contiguous(
        crate::storage::Storage::from_host_u16(ah, gpu.clone()),
        crate::shape::Shape::new(&[m, k]),
    )
    .expect("a view");
    let b = crate::tensor::TensorView::contiguous(
        crate::storage::Storage::from_host_u16(bh, gpu.clone()),
        crate::shape::Shape::new(&[k, n]),
    )
    .expect("b view");
    let Ok(kernel) = dispatcher.select(
        OpKind::Matmul,
        gpu.clone(),
        DType::F16,
        MemoryLayout::RowMajor,
        &[a.clone(), b.clone()],
    ) else {
        eprintln!("[bench] {vendor} resident-f16: 无可用内核，跳过");
        return;
    };
    if kernel.strategy() != KernelStrategy::Vendor {
        eprintln!("[bench] {vendor} resident-f16: 未命中厂商 GPU 内核，跳过");
        return;
    }
    let ctx = GpuCtx(gpu);
    let mut stateless = || kernel.forward(&ctx, &[a.clone(), b.clone()]).map(|_| ());
    warmup(3, &mut stateless);
    let (stateless_per, _) = per_iter(iters, &mut stateless);
    let Some(bound) = kernel.bind(&b).expect("bind") else {
        eprintln!("[bench] {vendor} resident-f16: 桥缺 f16 常驻符号，跳过");
        return;
    };
    let mut resident = || bound.forward(&ctx, &a).map(|_| ());
    warmup(3, &mut resident);
    let (resident_per, resident_best) = per_iter(iters, &mut resident);
    let id = format!(
        "gpu_{}_resident_matmul_{m}_f16",
        Vendor::new(vendor).as_str()
    );
    let speedup = stateless_per.as_secs_f64() / resident_per.as_secs_f64();
    report(&id, iters, 2 * m * k * n, resident_per, resident_best);
    eprintln!(
        "[{id}] stateless={:.0}ns resident={:.0}ns speedup={speedup:.2}x",
        stateless_per.as_nanos(),
        resident_per.as_nanos()
    );
}

/// 张量并行常驻对照：`tensor_world = 2` 装配后 `bind` 一次（各卡权重列段驻卡），每轮只搬
/// A / C 并主机侧拼接，与单卡常驻同形状并列归档；本栈不足两张卡时跳过。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_tp_resident(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
    let two_cards = crate::pipeline::backend_stacks()
        .iter()
        .any(|(devices, _)| devices.len() >= 2 && devices[0].vendor.as_str() == vendor);
    if !two_cards {
        eprintln!("[bench] {vendor} tp2-resident: 本栈不足两张卡，跳过");
        return;
    }
    let mut profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    profile.parallel.tensor_world = 2;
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
        eprintln!("[bench] {vendor} tp2-resident: 无可用内核，跳过");
        return;
    };
    let Some(bound) = kernel.bind(&b).expect("bind") else {
        eprintln!("[bench] {vendor} tp2-resident: 桥缺常驻符号，跳过");
        return;
    };
    let ctx = GpuCtx(gpu);
    let mut resident = || bound.forward(&ctx, &a).map(|_| ());
    warmup(3, &mut resident);
    let (per, best) = per_iter(iters, &mut resident);
    let id = format!(
        "gpu_{}_tp2_resident_matmul_{m}_f32",
        Vendor::new(vendor).as_str()
    );
    report(&id, iters, 2 * m * k * n, per, best);
}

/// f16 张量并行常驻对照：镜像 [`bench_tp_resident`]，f16 两卡列并行常驻（W-6）vs 单卡
/// f16 常驻同形状并列归档；本栈不足两张卡时跳过。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_tp_resident_f16(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
    use crate::dtype::float::f32_to_f16;
    let two_cards = crate::pipeline::backend_stacks()
        .iter()
        .any(|(devices, _)| devices.len() >= 2 && devices[0].vendor.as_str() == vendor);
    if !two_cards {
        eprintln!("[bench] {vendor} tp2-resident-f16: 本栈不足两张卡，跳过");
        return;
    }
    let mut profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    profile.parallel.tensor_world = 2;
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let gpu = DeviceId::gpu(Vendor::new(vendor), 0);
    let ah: Vec<u16> = vec![f32_to_f16(0.5f32); m * k];
    let bh: Vec<u16> = vec![f32_to_f16(0.25f32); k * n];
    let a = crate::tensor::TensorView::contiguous(
        crate::storage::Storage::from_host_u16(ah, gpu.clone()),
        crate::shape::Shape::new(&[m, k]),
    )
    .expect("a view");
    let b = crate::tensor::TensorView::contiguous(
        crate::storage::Storage::from_host_u16(bh, gpu.clone()),
        crate::shape::Shape::new(&[k, n]),
    )
    .expect("b view");
    let Ok(kernel) = dispatcher.select(
        OpKind::Matmul,
        gpu.clone(),
        DType::F16,
        MemoryLayout::RowMajor,
        &[a.clone(), b.clone()],
    ) else {
        eprintln!("[bench] {vendor} tp2-resident-f16: 无可用内核，跳过");
        return;
    };
    let Some(bound) = kernel.bind(&b).expect("bind") else {
        eprintln!("[bench] {vendor} tp2-resident-f16: 桥缺 f16 常驻符号，跳过");
        return;
    };
    let ctx = GpuCtx(gpu);
    let mut resident = || bound.forward(&ctx, &a).map(|_| ());
    warmup(3, &mut resident);
    let (per, best) = per_iter(iters, &mut resident);
    let id = format!(
        "gpu_{}_tp2_resident_matmul_{m}_f16",
        Vendor::new(vendor).as_str()
    );
    report(&id, iters, 2 * m * k * n, per, best);
}

/// 线性层常驻对照：层生产路径 `Linear::forward_one` 无状态（每轮重传权重）vs
/// `bind_resident`（权重驻卡）对照，判据同 [`bench_resident`]。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_linear_resident(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
    use crate::nn::layer::Layer;
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let gpu = DeviceId::gpu(Vendor::new(vendor), 0);
    let x = write_view(&[m, k], &vec![0.5f32; m * k], gpu.clone()).expect("x view");
    let w = write_view(&[k, n], &vec![0.25f32; k * n], gpu.clone()).expect("w view");
    let layer = crate::nn::basic::Linear::new(
        "bench-linear",
        crate::prof::parameter::Parameter::frozen("w", w),
        None,
    )
    .expect("linear builds");
    let ctx = GpuCtx(gpu);
    let mut stateless = || layer.forward_one(&ctx, &dispatcher, &x).map(|_| ());
    warmup(3, &mut stateless);
    let (stateless_per, _) = per_iter(iters, &mut stateless);
    layer
        .bind_resident(&ctx, &dispatcher, &x)
        .expect("bind resident");
    let mut resident = || layer.forward_one(&ctx, &dispatcher, &x).map(|_| ());
    warmup(3, &mut resident);
    let (resident_per, resident_best) = per_iter(iters, &mut resident);
    let id = format!(
        "gpu_{}_linear_resident_matmul_{m}_f32",
        Vendor::new(vendor).as_str()
    );
    let speedup = stateless_per.as_secs_f64() / resident_per.as_secs_f64();
    report(&id, iters, 2 * m * k * n, resident_per, resident_best);
    eprintln!(
        "[{id}] stateless={:.0}ns resident={:.0}ns speedup={speedup:.2}x",
        stateless_per.as_nanos(),
        resident_per.as_nanos()
    );
}

/// f16 线性层常驻对照：镜像 [`bench_linear_resident`]，层生产路径 `forward_one` 无状态
/// （每轮重传权重）vs `bind_resident`（权重驻卡）对照，权重 / 激活均为 f16。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn bench_linear_resident_f16(vendor: &str, m: usize, k: usize, n: usize, iters: usize) {
    use crate::dtype::float::f32_to_f16;
    use crate::nn::layer::Layer;
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let gpu = DeviceId::gpu(Vendor::new(vendor), 0);
    let xh: Vec<u16> = vec![f32_to_f16(0.5f32); m * k];
    let wh: Vec<u16> = vec![f32_to_f16(0.25f32); k * n];
    let x = crate::tensor::TensorView::contiguous(
        crate::storage::Storage::from_host_u16(xh, gpu.clone()),
        crate::shape::Shape::new(&[m, k]),
    )
    .expect("x view");
    let w = crate::tensor::TensorView::contiguous(
        crate::storage::Storage::from_host_u16(wh, gpu.clone()),
        crate::shape::Shape::new(&[k, n]),
    )
    .expect("w view");
    let layer = crate::nn::basic::Linear::new(
        "bench-linear-f16",
        crate::prof::parameter::Parameter::frozen("w", w),
        None,
    )
    .expect("linear builds");
    let ctx = GpuCtx(gpu);
    let mut stateless = || layer.forward_one(&ctx, &dispatcher, &x).map(|_| ());
    warmup(3, &mut stateless);
    let (stateless_per, _) = per_iter(iters, &mut stateless);
    layer
        .bind_resident(&ctx, &dispatcher, &x)
        .expect("bind resident");
    let mut resident = || layer.forward_one(&ctx, &dispatcher, &x).map(|_| ());
    warmup(3, &mut resident);
    let (resident_per, resident_best) = per_iter(iters, &mut resident);
    let id = format!(
        "gpu_{}_linear_resident_matmul_{m}_f16",
        Vendor::new(vendor).as_str()
    );
    let speedup = stateless_per.as_secs_f64() / resident_per.as_secs_f64();
    report(&id, iters, 2 * m * k * n, resident_per, resident_best);
    eprintln!(
        "[{id}] stateless={:.0}ns resident={:.0}ns speedup={speedup:.2}x",
        stateless_per.as_nanos(),
        resident_per.as_nanos()
    );
}

/// 预热 `n` 次；任一次前向失败即 panic（后续计时不可信）。
#[cfg(test)]
fn warmup(n: usize, forward: &mut impl FnMut() -> Result<()>) {
    for _ in 0..n {
        forward().expect("warmup forward");
    }
}

/// 逐次计时：均值反映稳定吞吐，最小值剔除 iGPU 显示合成 / 调度抖动（min-of-N）。
#[cfg(test)]
fn per_iter(iters: usize, forward: &mut impl FnMut() -> Result<()>) -> (Duration, Duration) {
    let mut best = Duration::MAX;
    let start = Instant::now();
    for _ in 0..iters {
        let t0 = Instant::now();
        forward().expect("forward");
        best = best.min(t0.elapsed());
    }
    (start.elapsed() / iters as u32, best)
}

/// 基准报告行：延迟主指标取均值（手动真机路径无分位采样，p999 同档回填）；吞吐行单独打印在
/// 非解析后缀，`GFLOPS` 不含 `ops/s`，不会被误归为吞吐档。`flops` 为单次前向的浮点运算数。
#[cfg(test)]
fn report(id: &str, iters: usize, flops: usize, per: Duration, best: Duration) {
    let gflops = |elapsed: Duration| flops as f64 / elapsed.as_secs_f64() / 1e9;
    let per_ns = per.as_nanos() as f64;
    eprintln!("[{id}] n={iters} mean={per_ns:.0}ns p999={per_ns:.0}ns");
    eprintln!(
        "[{id}] avg {:.1} GFLOPS peak {:.1} GFLOPS min {best:?}",
        gflops(per),
        gflops(best)
    );
}

/// 一档形状序列：小矩阵暴露固定开销，大矩阵暴露有效算力；附 fp16 厂商内核档。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run(vendor: &str) {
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

/// CPU 参考基线：opencl/sycl L4 之前，gpu:intel:0 只能回退 native 参考路径，
/// 用于量化「GPU 内核接通」带来的加速比（同机同形状对比）。
#[cfg(test)]
fn cpu_baseline() {
    let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
    let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
    let cpu = DeviceId::cpu();
    // 选中 CPU 参考内核，预热后计时 `iters` 轮；`unit` 为每轮工作量（FLOP 或元素数），按 1e9 折算报告。
    let bench =
        |kind: OpKind, name: &str, inputs: &[TensorView], iters: u32, unit: f64, label: &str| {
            let kernel = dispatcher
                .select(
                    kind,
                    cpu.clone(),
                    DType::F32,
                    MemoryLayout::RowMajor,
                    inputs,
                )
                .expect("cpu select");
            let ctx = GpuCtx(cpu.clone());
            let _ = kernel.forward(&ctx, inputs).expect("warmup");
            let start = Instant::now();
            for _ in 0..iters {
                let _ = kernel.forward(&ctx, inputs).expect("forward");
            }
            let per = start.elapsed() / iters;
            eprintln!(
                "[bench] cpu reference F32 {name}: {per:>10.1?}/iter (~{:.2} {label})",
                unit / per.as_secs_f64() / 1e9
            );
        };
    for (m, k, n, iters) in [(256usize, 256, 256, 3), (1024, 1024, 1024, 2)] {
        let a = write_view(&[m, k], &vec![0.5f32; m * k], cpu.clone()).expect("a view");
        let b = write_view(&[k, n], &vec![0.25f32; k * n], cpu.clone()).expect("b view");
        bench(
            OpKind::Matmul,
            &format!("matmul {m}×{k}×{n}"),
            &[a, b],
            iters,
            2.0 * (m * k * n) as f64,
            "GFLOP/s",
        );
    }
    // gemv 与 softmax（词表规模 256×32000）同为行独立内核，与矩阵乘共用行并行调度。
    let (m, k) = (4096usize, 4096);
    let a = write_view(&[m, k], &vec![0.5f32; m * k], cpu.clone()).expect("a view");
    let x = write_view(&[k], &vec![0.25f32; k], cpu.clone()).expect("x view");
    bench(
        OpKind::Gemv,
        "gemv 4096×4096",
        &[a, x],
        3,
        2.0 * (m * k) as f64,
        "GFLOP/s",
    );
    let (rows, d) = (256usize, 32000);
    let x = write_view(&[rows, d], &vec![0.5f32; rows * d], cpu.clone()).expect("x view");
    bench(
        OpKind::Softmax,
        "softmax 256×32000",
        &[x],
        3,
        (rows * d) as f64,
        "Gelem/s",
    );
}

bench_case!(gpu_metal, {
    #[cfg(all(feature = "metal-mps", target_vendor = "apple"))]
    run("apple");
});

bench_case!(gpu_cuda, {
    #[cfg(feature = "cuda")]
    run("nvidia");
});

bench_case!(gpu_musa, {
    #[cfg(feature = "musa")]
    run("mthreads");
});

/// 常驻对照共享形状表（解码形状 → 中型方阵；iters 随形状递减）。
#[cfg(test)]
const RESIDENT_SHAPES: &[(usize, usize, usize, usize)] = &[
    (1, 4096, 4096, 20),
    (16, 4096, 4096, 20),
    (64, 4096, 4096, 10),
    (1024, 1024, 1024, 10),
];

/// 张量并行档形状表（方阵 → 解码形状）。
#[cfg(test)]
const TP_SHAPES: &[(usize, usize, usize, usize)] = &[
    (1024, 1024, 1024, 20),
    (2048, 2048, 2048, 10),
    (4096, 4096, 4096, 5),
    // 解码形状：M 很小、权重很大，耗时由权重上传主导，是并行最可能见效的场景。
    (1, 4096, 4096, 20),
    (16, 4096, 4096, 20),
];

/// 张量并行档：同一形状下单卡内核与 `tensor_world = 2` 分片内核对照。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run_tensor_parallel(vendor: &str) {
    for &(m, k, n, iters) in TP_SHAPES {
        bench_matmul(vendor, DType::F32, m, k, n, iters);
        bench_tensor_parallel(vendor, m, k, n, iters);
    }
}

bench_case!(gpu_tp_cuda, {
    #[cfg(feature = "cuda")]
    run_tensor_parallel("nvidia");
});

bench_case!(gpu_tp_musa, {
    #[cfg(feature = "musa")]
    run_tensor_parallel("mthreads");
});

/// 权重常驻档：解码与小批量形状无状态 vs 常驻对照（判据见 [`bench_resident`]）。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run_resident(vendor: &str) {
    for &(m, k, n, iters) in RESIDENT_SHAPES {
        bench_resident(vendor, m, k, n, iters);
    }
}

bench_case!(gpu_resident_cuda, {
    #[cfg(feature = "cuda")]
    run_resident("nvidia");
});

bench_case!(gpu_resident_musa, {
    #[cfg(feature = "musa")]
    run_resident("mthreads");
});

/// f16 权重常驻档：与 f32 同形状并列，验证 W-5 收益边界（判据见 [`bench_resident_f16`]）。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run_resident_f16(vendor: &str) {
    for &(m, k, n, iters) in RESIDENT_SHAPES {
        bench_resident_f16(vendor, m, k, n, iters);
    }
}

bench_case!(gpu_resident_f16_cuda, {
    #[cfg(feature = "cuda")]
    run_resident_f16("nvidia");
});

bench_case!(gpu_resident_f16_musa, {
    #[cfg(feature = "musa")]
    run_resident_f16("mthreads");
});

/// 张量并行常驻档：`tensor_world = 2` 常驻分片 vs 同形状单卡常驻对照（判据见 [`bench_tp_resident`]）。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run_tp_resident(vendor: &str) {
    for &(m, k, n, iters) in RESIDENT_SHAPES {
        bench_resident(vendor, m, k, n, iters);
        bench_tp_resident(vendor, m, k, n, iters);
    }
}

bench_case!(gpu_tp_resident_cuda, {
    #[cfg(feature = "cuda")]
    run_tp_resident("nvidia");
});

bench_case!(gpu_tp_resident_musa, {
    #[cfg(feature = "musa")]
    run_tp_resident("mthreads");
});

/// f16 张量并行常驻档：`tensor_world = 2` 常驻分片 vs 同形状单卡 f16 常驻对照
/// （判据见 [`bench_tp_resident_f16`]，W-6）。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run_tp_resident_f16(vendor: &str) {
    for (m, k, n, iters) in [
        (1, 4096, 4096, 20),
        (16, 4096, 4096, 20),
        (64, 4096, 4096, 10),
        (1024, 1024, 1024, 10),
    ] {
        bench_resident_f16(vendor, m, k, n, iters);
        bench_tp_resident_f16(vendor, m, k, n, iters);
    }
}

bench_case!(gpu_tp_resident_f16_cuda, {
    #[cfg(feature = "cuda")]
    run_tp_resident_f16("nvidia");
});

bench_case!(gpu_tp_resident_f16_musa, {
    #[cfg(feature = "musa")]
    run_tp_resident_f16("mthreads");
});

/// 线性层常驻档：层生产路径（`Linear::forward_one`）无状态 vs `bind_resident` 对照。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run_linear_resident(vendor: &str) {
    for &(m, k, n, iters) in &RESIDENT_SHAPES[..3] {
        bench_linear_resident(vendor, m, k, n, iters);
    }
}

bench_case!(gpu_linear_resident_cuda, {
    #[cfg(feature = "cuda")]
    run_linear_resident("nvidia");
});

bench_case!(gpu_linear_resident_musa, {
    #[cfg(feature = "musa")]
    run_linear_resident("mthreads");
});

/// f16 线性层常驻档：层生产路径无状态 vs `bind_resident` 对照（判据见 [`bench_linear_resident_f16`]）。
#[cfg(test)]
#[allow(dead_code)] // 仅各 feature 门控的手动基准入口调用；零后端构建未引用
fn run_linear_resident_f16(vendor: &str) {
    for &(m, k, n, iters) in &RESIDENT_SHAPES[..3] {
        bench_linear_resident_f16(vendor, m, k, n, iters);
    }
}

bench_case!(gpu_linear_resident_f16_cuda, {
    #[cfg(feature = "cuda")]
    run_linear_resident_f16("nvidia");
});

bench_case!(gpu_linear_resident_f16_musa, {
    #[cfg(feature = "musa")]
    run_linear_resident_f16("mthreads");
});

bench_case!(bench_cpu, {
    cpu_baseline();
});

bench_case!(gpu_sycl, {
    #[cfg(feature = "sycl")]
    run("intel");
});

// OpenCL（Intel 核显）：建议单 feature 运行，避免与 sycl 的 vendor 内核互相抢占。
bench_case!(gpu_opencl, {
    #[cfg(feature = "opencl")]
    run("intel");
});

bench_case!(gpu_vulkan, {
    #[cfg(feature = "vulkan")]
    run("intel");
});

#[cfg(test)]
mod tests {
    use super::*;

    rstest!(fixture_f32_roundtrips_through_read_f32, [] {
        let view = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_dims(&view, &[2, 3]);
        assert_eq!(read_f32(&view), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    });

    rstest!(assert_close_within_tolerance_passes, [] {
        // 绝对 + 相对容差内：偏大相对值与小绝对偏差均放行。
        assert_close(&[1.0, 2.0], &[1.05, 2.0], 0.1, "t");
        assert_close(&[1000.0], &[1001.0], 0.002, "t");
    });

    rstest!(assert_close_flags_out_of_tolerance, [] {
        let drifted = std::panic::catch_unwind(|| assert_close(&[0.0, 0.0], &[0.5, 0.0], 1e-6, "t"));
        assert!(drifted.is_err(), "element 0 exceeds tolerance");
    });

    rstest!(assert_close_flags_length_mismatch, [] {
        let mismatched = std::panic::catch_unwind(|| assert_close(&[1.0, 2.0], &[1.0], 1e-6, "t"));
        assert!(mismatched.is_err(), "length mismatch must panic");
    });

    rstest!(splitmix_bytes_reproducible_per_seed, [] {
        let mut a = splitmix_bytes(42);
        let va: Vec<u8> = (0..16).map(|_| a()).collect();
        let mut b = splitmix_bytes(42);
        let vb: Vec<u8> = (0..16).map(|_| b()).collect();
        assert_eq!(va, vb, "same seed reproduces same stream");

        let mut c = splitmix_bytes(43);
        let vc: Vec<u8> = (0..16).map(|_| c()).collect();
        assert_ne!(va, vc, "different seed yields a different stream");
    });

    rstest!(fixture_reference_registry_and_cpu_ctx_construct, [] {
        let _registry = fixture_reference_registry();
        let _ctx = fixture_cpu_ctx();
    });
}
