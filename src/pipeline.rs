//! 设备阶段编排：图绑定到设备上下文，按阶段流水执行。
//!
//! - 单设备：一个阶段持有编译后的图与执行上下文；
//! - 流水并行：多阶段分布在不同 rank 或本进程的不同显卡（[`DevicePipeline::bind_on`]），
//!   微批沿阶段接力，相邻阶段换卡时显式搬运激活；
//! - 张量并行：矩阵乘按卡切分、各卡并发计算后拼接 / 求和（[`ShardedKernel`]），由画像
//!   `tensor_world` 驱动装配（[`register_tensor_parallel`]）；
//! - 数据并行的通信点在算子层（`OpKind::AllReduce` 等），不在本层重复。

use crate::api::{
    BoundOperator, ExecutionContext, Kernel, KernelRegistry, OpKey, Operator, P2PCommunicator,
};
use crate::context::Context;
use crate::device::{FrameworkArchive, KernelArchive};
use crate::dtype::DType;
use crate::graph::{Executable, Graph, Pass, VMExecutor};
use crate::identity::DeviceId;
use crate::prof::operator::{OpDef, OpKind};
use crate::profile::{ParallelConfig, ProfileConfig};
use crate::reference::host::read_view;
use crate::reference::{reference_factory, KernelFactoryFn};
use crate::registry::Dispatcher;
use crate::shape::{MemoryLayout, Shape};
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::strategy::KernelStrategy;
use crate::tensor::{first_view, TensorView};
use std::sync::{mpsc, Arc, Mutex};

/// 单个流水阶段：一段图 + 绑定的设备上下文。
pub struct PipelineStage {
    pub index: u32,
    pub graph: Graph,
    pub context: Context,
    pub executable: Option<Executable>,
}

impl PipelineStage {
    pub fn new(index: u32, graph: Graph, context: Context) -> Self {
        Self {
            index,
            graph,
            context,
            executable: None,
        }
    }
}

/// 已编译后端栈：桥枚举的显卡清单 + 厂商工厂（每栈一项，卡号即枚举序，不写死 0 号）；
/// 栈名 / 标签前缀 / 内核符号由档案与 factory 自身声明，装配侧不写按栈分支。
pub fn backend_stacks() -> Vec<(Vec<DeviceId>, KernelFactoryFn)> {
    vec![
        #[cfg(all(feature = "metal-mps", target_vendor = "apple"))]
        (
            crate::device::driver::metal_devices(),
            crate::device::driver::metal_factory,
        ),
        #[cfg(feature = "cuda")]
        (
            crate::device::driver::cuda_devices(),
            crate::device::driver::cuda_factory,
        ),
        #[cfg(feature = "musa")]
        (
            crate::device::driver::musa_devices(),
            crate::device::driver::musa_factory,
        ),
        #[cfg(feature = "sycl")]
        (
            crate::device::driver::sycl_devices(),
            crate::device::driver::sycl_factory,
        ),
        #[cfg(feature = "opencl")]
        (
            crate::device::driver::opencl_devices(),
            crate::device::driver::opencl_factory,
        ),
        #[cfg(feature = "vulkan")]
        (
            crate::device::driver::vulkan_devices(),
            crate::device::driver::vulkan_factory,
        ),
    ]
}

/// 各栈逐卡展开的 `(设备, 工厂)` 清单：装配侧一次遍历即完成全部显卡的内核登记。
pub fn backend_factories() -> Vec<(DeviceId, KernelFactoryFn)> {
    backend_stacks()
        .into_iter()
        .flat_map(|(devices, factory)| devices.into_iter().map(move |device| (device, factory)))
        .collect()
}

/// 装配生产调度器：画像算子配置 + `registry.toml` 配置驱动的内核登记。
///
/// 参考档是策略链末位 oracle：后端 / 厂商内核实现同一
/// [`Kernel`](crate::api::Kernel) 后经 `register` 精确键登记，优先于
/// 参考回退；未命中精确键时由参考内核兜底，保证同输入可复算。内核清单 / 后端门控 /
/// 兜底轨均由内核注册表档案决定，按本机已编译 feature 门控登记。
pub fn assemble_dispatcher(profile: &ProfileConfig) -> Dispatcher {
    let mut dispatcher = Dispatcher::from_profile(profile);
    // native 参考兜底：reference_factory 只认 ref-* 键，厂商条目返回 None 跳过。
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        profile.device.device.clone(),
        &profile.frameworks,
        reference_factory,
    );
    // 张量并行：画像声明并行度且显卡足够时，跨卡分片内核先于单卡内核登记（同键队首）。
    register_tensor_parallel(&mut dispatcher, profile);
    // 已编译后端栈：逐卡登记厂商内核。
    for (device, factory) in backend_factories() {
        register_kernels(
            &mut dispatcher,
            &profile.kernels,
            device,
            &profile.frameworks,
            factory,
        );
    }
    dispatcher
}

/// 配置驱动的内核装配：按 `registry.toml` 逐条登记，后端门控、注入工厂按名实例化、
/// 兜底 / 精确双轨与精度集合均由配置决定。`native` 参考路径常驻；其余后端须本机已编译
/// feature（`compiled`）。工厂未提供的内核名骨架期跳过，不伪接通。装配遍历 / 门控 / 双轨
/// 逻辑与具体后端解耦：新增内核只改档案 + 工厂键，新增后端只注入其工厂，本函数不动。
pub fn register_kernels(
    dispatcher: &mut Dispatcher,
    archive: &KernelArchive,
    device: DeviceId,
    frameworks: &FrameworkArchive,
    factory: KernelFactoryFn,
) {
    let layout = MemoryLayout::RowMajor;
    for entry in &archive.kernels {
        if entry.backend != "native"
            && !crate::device::framework::compiled(&entry.backend, frameworks)
        {
            continue;
        }
        if entry.fallback {
            // 族兜底按 kind 登记（精度无关）；取首档精度构造实例。
            let dtype = entry.dtypes.first().copied().unwrap_or(DType::F32);
            if let Some(kernel) = factory(&entry.name, device.clone(), dtype, layout) {
                dispatcher.register_fallback(entry.kind.clone(), kernel);
            }
        } else {
            // 精确键按配置精度集合逐档登记；空表回退 F32。
            let dtypes = if entry.dtypes.is_empty() {
                &[DType::F32][..]
            } else {
                &entry.dtypes[..]
            };
            for &dtype in dtypes {
                if let Some(kernel) = factory(&entry.name, device.clone(), dtype, layout) {
                    dispatcher.register(kernel);
                }
            }
        }
    }
}

/// 把随仓参考内核登记为各算子族回退实现（配置驱动）。
///
/// 参考档在策略链中作为对拍基准：硬件 / 库内核同键命中时优先，未命中精确键回退到本实现。
/// 登记清单由 `registry.toml` 决定（native 后端常驻），不再硬编码类型清单；
/// 上层 `Dispatcher` 只见 [`Kernel`](crate::api::Kernel) 抽象。
pub fn register_reference(dispatcher: &mut Dispatcher, device: DeviceId) {
    let archive = crate::device::registry::shipped_kernel_archive();
    register_kernels(
        dispatcher,
        &archive,
        device,
        &FrameworkArchive::default(),
        reference_factory,
    );
}

// ── 张量并行：矩阵乘按卡切分，各卡并发计算，主机侧合并 ────────────────────────────

/// 张量并行切分方案（二元矩阵乘 C = A·B）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shard {
    /// 列并行：B 沿末维切列，C_i = A·B_i，分片输出沿末维拼接；归约维不切，数值口径同单卡。
    Column,
    /// 行并行：A 沿归约维、B 沿行切段，C = Σ A_i·B_i，分片输出逐元素求和；部分积求和序异于单卡。
    Row,
}

/// 分片线程的执行上下文：只携带分片所在显卡（厂商内核仅凭设备号绑卡）。
#[derive(Clone)]
struct ShardContext(DeviceId);

impl ExecutionContext for ShardContext {
    fn device(&self) -> DeviceId {
        self.0.clone()
    }
}

/// 张量并行内核：分片内核各绑一张卡并发计算，主机侧按 [`Shard`] 切片输入、合并输出。
///
/// 分片 0 留在调用线程，其余各起一线程。分片输入为主机连续 f32（厂商内核本就经主机
/// 上行）；无状态路径每轮重切权重，常驻路径经 [`Kernel::bind`] 把列段一次性驻卡
/// （见 [`BoundShardedKernel`]）。
pub struct ShardedKernel {
    def: OpDef,
    key: OpKey,
    shards: Vec<(DeviceId, Arc<dyn Kernel>)>,
    shard: Shard,
}

impl ShardedKernel {
    /// 以分片 0 所在卡为键登记；`shards` 至少两片且同一算子族（装配侧按单一内核条目构造）。
    pub fn new(
        name: &str,
        dtype: DType,
        layout: MemoryLayout,
        shards: Vec<(DeviceId, Arc<dyn Kernel>)>,
        shard: Shard,
    ) -> Self {
        let kind = OpKind::Matmul;
        Self {
            def: OpDef::new(kind.clone(), name),
            key: OpKey {
                kind,
                device: shards[0].0.clone(),
                dtype,
                layout,
            },
            shards,
            shard,
        }
    }

    /// 分片输出取首视图并物化为主机中转（列并行 f32 / f16 两轨，行并行仅 f32；合并步骤按
    /// dtype 拼接 / 求和）。
    fn host(outputs: Vec<TensorView>) -> Result<ShardHost> {
        let view = first_view(outputs, "tensor parallel shard")?;
        match view.dtype() {
            DType::F32 => Ok(ShardHost::F32(read_view::<f32>(&view)?.elems)),
            DType::F16 => {
                let bytes = view
                    .storage()
                    .host_bytes()
                    .ok_or_else(|| FrameError::InvalidState("f16 shard output not host".into()))?;
                Ok(ShardHost::F16(host_u16(bytes)))
            }
            other => Err(FrameError::InvalidState(format!(
                "tensor parallel shard: unsupported shard dtype {other:?}"
            ))),
        }
    }

    /// 行主序二维主机块的行段 `[off..off+len)`：连续内存，物化到 `device`（行并行专用，仅 f32）。
    fn rows(
        elems: &[f32],
        cols: usize,
        span: (usize, usize),
        device: DeviceId,
    ) -> Result<TensorView> {
        let (off, len) = span;
        TensorView::contiguous(
            Storage::from_host_f32(elems[off * cols..(off + len) * cols].to_vec(), device),
            Shape::new(&[len, cols]),
        )
    }

    /// 行主序二维主机块的列段 `[off..off+len)`：逐行取列区间，物化到 `device`。
    fn columns(
        elems: &[f32],
        cols: usize,
        span: (usize, usize),
        device: DeviceId,
    ) -> Result<TensorView> {
        let rows = elems.len() / cols;
        TensorView::contiguous(
            Storage::from_host_f32(column_span(elems, cols, span), device),
            Shape::new(&[rows, span.1]),
        )
    }

    /// f16 列段物化：u16 位模式零拷贝（无解码），与 [`Self::columns`] 仅存储层差异。
    fn columns_u16(
        elems: &[u16],
        cols: usize,
        span: (usize, usize),
        device: DeviceId,
    ) -> Result<TensorView> {
        let rows = elems.len() / cols;
        TensorView::contiguous(
            Storage::from_host_u16(column_span(elems, cols, span), device),
            Shape::new(&[rows, span.1]),
        )
    }
}

/// 分片输出物化到主机后的中转：列并行 f32 / f16 两轨（行并行仅 f32）。
enum ShardHost {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

impl ShardHost {
    /// 物化回设备视图（分片拼接结果，`[m, n]` 行主序）。
    fn into_view(self, device: DeviceId, dims: &[usize]) -> Result<TensorView> {
        let storage = match self {
            ShardHost::F32(elems) => Storage::from_host_f32(elems, device),
            ShardHost::F16(elems) => Storage::from_host_u16(elems, device),
        };
        TensorView::contiguous(storage, Shape::new(dims))
    }
}

/// 主机字节解析为 f16 位模式（u16 小端）；长度非偶数即视图损坏。
fn host_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// 行主序二维主机块的列段 `[off..off+len)`：逐行取列区间（类型无关的纯抽取）。
fn column_span<E: Copy>(elems: &[E], cols: usize, span: (usize, usize)) -> Vec<E> {
    let (off, len) = span;
    elems
        .chunks_exact(cols)
        .flat_map(|row| row[off..off + len].iter().copied())
        .collect()
}

/// 把 `total` 均分给 `parts` 片（余数分给前几片）。
fn widths(total: usize, parts: usize) -> Vec<usize> {
    let (base, rem) = (total / parts, total % parts);
    (0..parts).map(|i| base + usize::from(i < rem)).collect()
}

/// 各片的 `[起点, 长度)`。
fn spans(widths: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut off = 0;
    widths.iter().map(move |&w| {
        let span = (off, w);
        off += w;
        span
    })
}

/// 列并行拼接：各分片输出 `[m, w_i]` 逐行写入输出行的对应列段（f32 / f16 两轨）。
fn concat_columns(parts: Vec<ShardHost>, m: usize, widths: &[usize]) -> ShardHost {
    match parts.first() {
        Some(ShardHost::F32(_)) => {
            let parts: Vec<Vec<f32>> = parts
                .into_iter()
                .map(|p| match p {
                    ShardHost::F32(e) => e,
                    _ => unreachable!("dtype 一致由调用方保证"),
                })
                .collect();
            ShardHost::F32(concat_span(&parts, m, widths))
        }
        _ => {
            let parts: Vec<Vec<u16>> = parts
                .into_iter()
                .map(|p| match p {
                    ShardHost::F16(e) => e,
                    _ => unreachable!("dtype 一致由调用方保证"),
                })
                .collect();
            ShardHost::F16(concat_span(&parts, m, widths))
        }
    }
}

/// 拼接实现：各分片 `[m, w_i]` 逐行写入输出行的对应列段（元素类型无关）。
fn concat_span<E: Copy + Default>(parts: &[Vec<E>], m: usize, widths: &[usize]) -> Vec<E> {
    let n: usize = widths.iter().sum();
    let mut out = vec![E::default(); m * n];
    let mut col = 0;
    for (part, &w) in parts.iter().zip(widths) {
        for r in 0..m {
            out[r * n + col..r * n + col + w].copy_from_slice(&part[r * w..(r + 1) * w]);
        }
        col += w;
    }
    out
}

/// 行并行归约：首片原地累加其余各片（部分积逐元素求和）。
fn sum_parts(mut parts: Vec<Vec<f32>>) -> Vec<f32> {
    let mut out = parts.remove(0);
    for part in &parts {
        for (acc, v) in out.iter_mut().zip(part) {
            *acc += *v;
        }
    }
    out
}

impl Operator for ShardedKernel {
    fn def(&self) -> &OpDef {
        &self.def
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let [a, b] = inputs else {
            return Err(FrameError::InvalidState(format!(
                "tensor parallel matmul: expected 2 inputs, got {}",
                inputs.len()
            )));
        };
        let (da, db) = (a.shape().dims(), b.shape().dims());
        if da.len() != 2 || db.len() != 2 || da[1] != db[0] {
            return Err(FrameError::shape_mismatch(&[2, 2], &[da.len(), db.len()]));
        }
        let (m, k, n) = (da[0], da[1], db[1]);
        // 列并行 f32/f16 双轨；行并行（归约维切分）首版仅 f32。
        let f16 = b.dtype() == DType::F16;
        if f16 && self.shard != Shard::Column {
            return Err(FrameError::InvalidState(
                "tensor parallel matmul: f16 仅列并行，行并行须 f32".into(),
            ));
        }
        let b_host = if f16 {
            ShardHost::F16(host_u16(b.storage().host_bytes().ok_or_else(|| {
                FrameError::InvalidState("f16 weight not host".into())
            })?))
        } else {
            ShardHost::F32(read_view::<f32>(b)?.elems)
        };
        let a_host = match self.shard {
            Shard::Row => Some(read_view::<f32>(a)?.elems),
            Shard::Column => None,
        };
        // 切分宽度：列并行切 n（权重按列），行并行切 k（归约维）。
        let widths = widths(
            match self.shard {
                Shard::Column => n,
                Shard::Row => k,
            },
            self.shards.len(),
        );
        let parts: Vec<[TensorView; 2]> = spans(&widths)
            .zip(&self.shards)
            .map(|(span, (device, _))| {
                Ok(match (&self.shard, &b_host) {
                    // A 整份共用（零拷贝），B 按列段物化到分片所在卡。
                    (Shard::Column, ShardHost::F32(elems)) => {
                        [a.clone(), Self::columns(elems, n, span, device.clone())?]
                    }
                    (Shard::Column, ShardHost::F16(elems)) => [
                        a.clone(),
                        Self::columns_u16(elems, n, span, device.clone())?,
                    ],
                    (Shard::Row, ShardHost::F32(elems)) => [
                        Self::columns(
                            a_host.as_deref().expect("row shard"),
                            k,
                            span,
                            device.clone(),
                        )?,
                        Self::rows(elems, n, span, device.clone())?,
                    ],
                    (Shard::Row, ShardHost::F16(_)) => unreachable!("入口已拦截 f16 行并行"),
                })
            })
            .collect::<Result<_>>()?;
        let outs = std::thread::scope(|scope| -> Result<Vec<ShardHost>> {
            let remote: Vec<_> = parts[1..]
                .iter()
                .zip(&self.shards[1..])
                .map(|(views, (device, kernel))| {
                    let views = views.clone();
                    scope.spawn(move || kernel.forward(&ShardContext(device.clone()), &views))
                })
                .collect();
            let mut outs = vec![Self::host(self.shards[0].1.forward(ctx, &parts[0])?)?];
            for handle in remote {
                let outputs = handle.join().map_err(|_| {
                    FrameError::InvalidState("tensor parallel shard panicked".into())
                })??;
                outs.push(Self::host(outputs)?);
            }
            Ok(outs)
        })?;
        let out = match self.shard {
            Shard::Column => concat_columns(outs, m, &widths),
            Shard::Row => ShardHost::F32(sum_parts(
                outs.into_iter()
                    .map(|p| match p {
                        ShardHost::F32(e) => e,
                        _ => unreachable!("行并行仅 f32"),
                    })
                    .collect(),
            )),
        };
        Ok(vec![out.into_view(ctx.device(), &[m, n])?])
    }
}

impl Kernel for ShardedKernel {
    fn key(&self) -> OpKey {
        self.key.clone()
    }

    fn strategy(&self) -> KernelStrategy {
        self.shards[0].1.strategy()
    }

    /// 相对代价按分片数摊薄；分片代价缺省 0 时与单卡内核同序，装配侧先于单卡登记即队首。
    fn autotune_cost(&self, inputs: &[TensorView]) -> f64 {
        self.shards[0].1.autotune_cost(inputs) / self.shards.len() as f64
    }

    /// 列并行常驻：B 各列段在 `bind` 时一次性上传到所属卡，之后每轮只搬 A / C，主机侧仅
    /// 拼接分片输出（f32 / f16 双轨，W-6）。任一卡不支持常驻（参考内核 / 桥缺符号）则
    /// 整体回退无状态。行并行首版不常驻：部分积主机求和前仍须逐轮搬运 A 列段，常驻收益被掩盖。
    fn bind(&self, b: &TensorView) -> Result<Option<Arc<dyn BoundOperator>>> {
        if self.shard != Shard::Column || !matches!(b.dtype(), DType::F32 | DType::F16) {
            return Ok(None);
        }
        let dims = b.shape().dims();
        if dims.len() != 2 {
            return Ok(None);
        }
        let f16 = b.dtype() == DType::F16;
        let b_host = if f16 {
            ShardHost::F16(host_u16(b.storage().host_bytes().ok_or_else(|| {
                FrameError::InvalidState("f16 weight not host".into())
            })?))
        } else {
            ShardHost::F32(read_view::<f32>(b)?.elems)
        };
        let (k, n) = (dims[0], dims[1]);
        let widths = widths(n, self.shards.len());
        let mut parts = Vec::with_capacity(self.shards.len());
        for (span, (device, kernel)) in spans(&widths).zip(&self.shards) {
            let shard_view = match &b_host {
                ShardHost::F32(elems) => Self::columns(elems, n, span, device.clone())?,
                ShardHost::F16(elems) => Self::columns_u16(elems, n, span, device.clone())?,
            };
            let Some(bound) = kernel.bind(&shard_view)? else {
                return Ok(None);
            };
            parts.push((device.clone(), bound));
        }
        let workers = parts[1..]
            .iter()
            .map(|(device, bound)| ShardWorker::spawn(device.clone(), bound.clone()))
            .collect();
        Ok(Some(Arc::new(BoundShardedKernel {
            parts,
            workers,
            widths,
            k,
            n,
        })))
    }
}

/// 列并行常驻前向句柄：`bind` 时各分片权重列段已驻卡，`forward` 每轮并发搬运 A / C 后
/// 主机侧拼接。远程分片各配一个 bind 时建好的常驻 worker（免每轮建线程）；分片 0 留在
/// 调用线程。`Drop` 关掉 job 通道后 join 全部 worker。
struct BoundShardedKernel {
    parts: Vec<(DeviceId, Arc<dyn BoundOperator>)>,
    workers: Vec<ShardWorker>,
    widths: Vec<usize>,
    k: usize,
    n: usize,
}

/// 常驻分片 worker：job 通道收激活视图，结果通道回主机 f32 / f16 分片输出。
/// `out` 以 `Mutex` 包一层：`Receiver` 只 `Send` 不 `Sync`，句柄须过 `Port` 的 `Send + Sync` 界。
struct ShardWorker {
    job: mpsc::Sender<TensorView>,
    out: Mutex<mpsc::Receiver<Result<ShardHost>>>,
    handle: std::thread::JoinHandle<()>,
}

impl ShardWorker {
    fn spawn(device: DeviceId, bound: Arc<dyn BoundOperator>) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<TensorView>();
        let (out_tx, out_rx) = mpsc::channel::<Result<ShardHost>>();
        let handle = std::thread::spawn(move || {
            while let Ok(x) = job_rx.recv() {
                let out = bound
                    .forward(&ShardContext(device.clone()), &x)
                    .and_then(ShardedKernel::host);
                let _ = out_tx.send(out);
            }
        });
        Self {
            job: job_tx,
            out: Mutex::new(out_rx),
            handle,
        }
    }
}

impl Drop for BoundShardedKernel {
    fn drop(&mut self) {
        let workers = std::mem::take(&mut self.workers);
        for worker in workers {
            drop(worker.job); // 先丢 job 通道通知退出（worker 阻塞在 recv，须先于 join）
            let _ = worker.handle.join();
        }
    }
}

impl BoundOperator for BoundShardedKernel {
    fn forward(&self, ctx: &dyn ExecutionContext, x: &TensorView) -> Result<Vec<TensorView>> {
        let dims = x.shape().dims();
        if dims.len() != 2 || dims[1] != self.k {
            return Err(FrameError::shape_mismatch(
                &[2, self.k],
                &[dims.len(), dims[1]],
            ));
        }
        let m = dims[0];
        let mut dispatched = 0usize;
        for worker in &self.workers {
            if worker.job.send(x.clone()).is_err() {
                return Err(self.drain(
                    dispatched,
                    FrameError::InvalidState("tensor parallel resident shard worker gone".into()),
                ));
            }
            dispatched += 1;
        }
        let first = match self.parts[0].1.forward(ctx, x) {
            Ok(outputs) => match ShardedKernel::host(outputs) {
                Ok(host) => host,
                Err(e) => return Err(self.drain(dispatched, e)),
            },
            Err(e) => return Err(self.drain(dispatched, e)),
        };
        let mut outs = vec![first];
        for worker in &self.workers {
            let outputs = worker
                .out
                .lock()
                .map_err(|_| {
                    FrameError::InvalidState("tensor parallel resident shard worker gone".into())
                })?
                .recv()
                .map_err(|_| {
                    FrameError::InvalidState("tensor parallel resident shard worker gone".into())
                })??;
            outs.push(outputs);
        }
        let out = concat_columns(outs, m, &self.widths);
        Ok(vec![out.into_view(ctx.device(), &[m, self.n])?])
    }
}

impl BoundShardedKernel {
    /// 错误路径清空前 `sent` 个已派发远端的结果并按序丢弃：job/out 通道对齐，
    /// 下一次前向不读到陈旧结果。worker 全灭后句柄不可复用，调用方应 rebind。
    fn drain(&self, sent: usize, e: FrameError) -> FrameError {
        for worker in &self.workers[..sent.min(self.workers.len())] {
            if let Ok(out) = worker.out.lock() {
                let _ = out.recv();
            }
        }
        e
    }
}

/// 各已编译栈的前 `degree` 张卡（卡号即桥枚举序）；不足 `degree` 张的栈不参与。
fn card_groups(degree: usize) -> impl Iterator<Item = (Vec<DeviceId>, KernelFactoryFn)> {
    backend_stacks()
        .into_iter()
        .filter_map(move |(devices, factory)| {
            (devices.len() >= degree).then(|| (devices[..degree].to_vec(), factory))
        })
}

/// 张量并行装配：画像 `tensor_world ≥ 2` 且某栈显卡数足够时，把该栈的 f32 / f16 矩阵乘
/// 包成跨卡 [`ShardedKernel`]（列并行，f16 行并行不支持）。后端门控与单卡登记同口径
/// （`frameworks` 未放行的后端条目不并行）；分片内核由各卡工厂直接实例化，任一卡缺该内核
/// （参考条目 / 未接通的栈）则该条目不并行。须先于单卡内核登记：同键候选按策略档位、代价
/// 稳定排序，同档位时队首即分片内核。
pub fn register_tensor_parallel(dispatcher: &mut Dispatcher, profile: &ProfileConfig) {
    let degree = profile.parallel.tensor_world.max(1) as usize;
    if degree < 2 {
        return;
    }
    let layout = MemoryLayout::RowMajor;
    let entries: Vec<&str> = profile
        .kernels
        .kernels
        .iter()
        .filter(|entry| {
            !entry.fallback
                && entry.kind == OpKind::Matmul
                && entry.dtypes.contains(&DType::F32)
                && (entry.backend == "native"
                    || crate::device::framework::compiled(&entry.backend, &profile.frameworks))
        })
        .map(|entry| entry.name.as_str())
        .collect();
    for (devices, factory) in card_groups(degree) {
        for name in &entries {
            let shards: Option<Vec<_>> = devices
                .iter()
                .map(|device| {
                    factory(name, device.clone(), DType::F32, layout)
                        .map(|kernel| (device.clone(), kernel))
                })
                .collect();
            if let Some(shards) = shards {
                dispatcher.register(Arc::new(ShardedKernel::new(
                    name,
                    DType::F32,
                    layout,
                    shards,
                    Shard::Column,
                )));
            }
        }
    }
}

// ── 流水并行：阶段绑卡，微批沿阶段接力 ───────────────────────────────────────────

/// 单层线性阶段图：输入 x 与常量权重 w 相乘，输出挂在图输出端。
pub fn linear_stage(x: &TensorView, w: &TensorView, name: &str) -> Graph {
    let mut graph = Graph::default();
    let input = graph.add_node(OpDef::new(OpKind::Sqrt, name), Vec::new(), "x");
    let weight = graph.add_constant_node(format!("{name}.w"), w.clone());
    let mut def = OpDef::new(OpKind::Matmul, "ref-matmul");
    def.outputs = vec![Shape::new(&[x.shape().dims()[0], w.shape().dims()[1]])];
    let mm = graph.add_node(
        def,
        vec![
            crate::graph::Edge {
                node: input,
                slot: 0,
            },
            crate::graph::Edge {
                node: weight,
                slot: 0,
            },
        ],
        "mm",
    );
    graph.set_inputs(vec![crate::graph::Edge {
        node: input,
        slot: 0,
    }]);
    graph.set_outputs(vec![crate::graph::Edge { node: mm, slot: 0 }]);
    graph
}

/// 激活换卡：连续主机视图按原始字节重归属到目标卡（精度不变）；已在该卡则原样返回。
/// 设备驻留存储的下载 / 上传属后续接线，遇到即显式报错。
fn rehome(tensor: &TensorView, device: DeviceId) -> Result<TensorView> {
    if tensor.storage().device() == device {
        return Ok(tensor.clone());
    }
    if !tensor.is_contiguous() || tensor.layout() != MemoryLayout::RowMajor {
        return Err(FrameError::InvalidState(
            "pipeline stage handoff requires contiguous activation".into(),
        ));
    }
    let numel = tensor.numel_checked()?;
    let width = tensor.dtype().scalar_bytes();
    let bytes = tensor.storage().host_bytes().ok_or_else(|| {
        FrameError::InvalidState("pipeline stage cannot move device-resident activation".into())
    })?;
    let start = tensor.elem_offset() * width;
    let moved = Storage::from_host(
        bytes[start..start + numel * width].to_vec(),
        tensor.dtype(),
        device,
    );
    TensorView::contiguous(moved, tensor.shape().clone())
}

/// 设备流水：阶段序列 + 共享选核注册表抽象 + 并行配置。
///
/// 字段持 `dyn KernelRegistry` trait 对象；具体注册表只在装配桥 [`assemble_dispatcher`]
/// 构造，流水层不依赖 `Dispatcher` 结构或厂商内核。
pub struct DevicePipeline {
    stages: Vec<PipelineStage>,
    registry: Box<dyn KernelRegistry>,
    parallel: ParallelConfig,
}

impl DevicePipeline {
    pub fn new<R: KernelRegistry + 'static>(registry: R, parallel: ParallelConfig) -> Self {
        Self {
            stages: Vec::new(),
            registry: Box::new(registry),
            parallel,
        }
    }

    /// 把图绑定到阶段上下文（编译在首次执行或显式 `compile` 时完成）。
    pub fn bind(&mut self, graph: Graph, context: Context) -> Result<()> {
        let index = self.stages.len() as u32;
        self.stages.push(PipelineStage::new(index, graph, context));
        Ok(())
    }

    /// 流水并行阶段：图在上下文所绑显卡上选核并编译，阶段即占用该卡；多阶段绑不同显卡
    /// 即进程内流水（张量并行阶段则在该卡键上选到跨卡分片内核）。
    pub fn bind_on(
        &mut self,
        mut graph: Graph,
        context: Context,
        dtype: DType,
        layout: MemoryLayout,
    ) -> Result<()> {
        graph.attach_from_selector(&*self.registry, context.device(), dtype, layout)?;
        // 生产优化链（默认开）：常量折叠 → 死分支/CSE/逐元素+GEMM epilogue 融合，再发射。
        // 全为语义保持 pass，编译期消除中间物化与逐节点发射；任一步失败报错不静默降级。
        crate::graph::ConstantFolding::new(context.clone()).run(&mut graph)?;
        crate::graph::optimize_graph(&mut graph)?;
        let executable = graph.lower()?;
        let index = self.stages.len() as u32;
        self.stages.push(PipelineStage {
            index,
            graph,
            context,
            executable: Some(executable),
        });
        Ok(())
    }

    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    pub fn parallel(&self) -> &ParallelConfig {
        &self.parallel
    }

    /// 选核注册表抽象：图编译（Graph → Executable）时按算子 / 设备 / 精度绑定内核；
    /// 上层经 [`KernelRegistry`] 契约取核，不接触具体注册表结构。
    pub fn registry(&self) -> &dyn KernelRegistry {
        &*self.registry
    }

    /// 单微批执行：见 [`Self::forward_batch`]。
    pub fn forward(
        &mut self,
        inputs: &[TensorView],
        comm: Option<&dyn P2PCommunicator>,
    ) -> Result<Vec<TensorView>> {
        self.forward_batch(vec![inputs.to_vec()], comm)?
            .pop()
            .ok_or_else(|| FrameError::InvalidState("pipeline produced no output".into()))
    }

    /// 微批流水：各阶段各占一线程、绑各自显卡，微批沿阶段接力；相邻阶段换卡时把激活
    /// 搬运到下一阶段的卡。末阶段之后仍有 rank（末阶段序号 + 1 < `pipeline_world`）时须给
    /// 通信组，输出同时发送到下一 rank；全部阶段在本进程时无需通信组。
    /// 返回顺序与输入微批一致；无阶段时原样返回。
    pub fn forward_batch(
        &mut self,
        batch: Vec<Vec<TensorView>>,
        comm: Option<&dyn P2PCommunicator>,
    ) -> Result<Vec<Vec<TensorView>>> {
        let stages: Vec<(Executable, Context)> = self
            .stages
            .iter()
            .map(|stage| {
                stage
                    .executable
                    .clone()
                    .map(|executable| (executable, stage.context.clone()))
                    .ok_or_else(|| {
                        FrameError::InvalidState(format!(
                            "pipeline stage {} has no compiled executable",
                            stage.index
                        ))
                    })
            })
            .collect::<Result<_>>()?;
        if stages.is_empty() {
            return Ok(batch);
        }
        let declared = self.parallel.is_pipeline_parallel();
        std::thread::scope(|scope| -> Result<Vec<Vec<TensorView>>> {
            let (feed, head) = mpsc::channel::<Vec<TensorView>>();
            // 通道链：首阶段吃输入流，每个阶段的输出通道即下一阶段的上游，末段通道收集结果。
            let mut upstream = Some(head);
            let mut workers = Vec::new();
            let last = stages.len() - 1;
            for (i, (executable, context)) in stages.iter().enumerate() {
                let receiver = upstream.take().expect("每个阶段各有一条上游通道");
                let (sender, next) = mpsc::channel();
                upstream = Some(next);
                // 非末阶段：换卡搬运后转发给下一阶段；末阶段之后若仍有 rank，则经通信组
                // 发送到下一 rank。
                let next_device = (i < last).then(|| stages[i + 1].1.device());
                let rank = (declared && i == last && i as u32 + 1 < self.parallel.pipeline_world)
                    .then_some(i as u32 + 1);
                let executable = executable.clone();
                let context = context.clone();
                workers.push(scope.spawn(move || {
                    let mut executor = VMExecutor::new(context);
                    for inputs in receiver {
                        let outputs = executor.run(&executable, &inputs)?;
                        let outputs = match next_device.clone() {
                            Some(device) => outputs
                                .iter()
                                .map(|tensor| rehome(tensor, device.clone()))
                                .collect::<Result<_>>()?,
                            None => outputs,
                        };
                        if let Some(rank) = rank {
                            let communicator = comm.ok_or_else(|| {
                                FrameError::InvalidState(
                                    "pipeline parallel stage requires a communicator".into(),
                                )
                            })?;
                            for tensor in &outputs {
                                communicator.send(tensor, rank)?;
                            }
                        }
                        sender.send(outputs).map_err(|_| {
                            FrameError::InvalidState("pipeline stage exited early".into())
                        })?;
                    }
                    Ok::<(), FrameError>(())
                }));
            }
            for inputs in batch {
                feed.send(inputs)
                    .map_err(|_| FrameError::InvalidState("pipeline stage exited early".into()))?;
            }
            drop(feed);
            for worker in workers {
                worker
                    .join()
                    .map_err(|_| FrameError::InvalidState("pipeline stage panicked".into()))??;
            }
            Ok(upstream
                .take()
                .expect("末阶段输出通道")
                .try_iter()
                .collect())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use crate::dtype::DType;
    use crate::identity::Vendor;
    use crate::prof::operator::OpKind;
    use crate::profile::ParallelConfig;
    use crate::shape::{MemoryLayout, Shape};
    use crate::storage::Storage;
    use crate::tensor::TensorView;
    use crate::test::{fixture_cpu_ctx, fixture_reference_registry};
    use std::sync::mpsc::{Receiver, Sender};
    use std::time::Duration;

    crate::rstest!(assemble_wires_reference_fallback, [] {
        let profile = ProfileConfig::load_shipped().expect("archives load");
        let dispatcher = assemble_dispatcher(&profile);
        let ctx = Context::from_profile(&profile);

        let storage = Storage::from_host(vec![0u8; 2 * 3 * 4], DType::F32, ctx.device());
        let input = TensorView::contiguous(storage, Shape::new(&[2, 3])).expect("view");
        let outs = dispatcher
            .run(
                OpKind::Silu,
                &ctx,
                std::slice::from_ref(&input),
                MemoryLayout::RowMajor,
            )
            .expect("reference fallback selected");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].shape(), input.shape());
    });

    crate::rstest!(pipeline_bind_appends_stage_and_exposes_accessors, [] {
        let registry = fixture_reference_registry();
        let mut pipe = DevicePipeline::new(registry, ParallelConfig::default());
        let ctx = fixture_cpu_ctx();
        pipe.bind(Graph::default(), ctx.clone())
            .expect("bind stage 1");
        pipe.bind(Graph::default(), ctx).expect("bind stage 2");

        assert_eq!(pipe.stage_count(), 2);
        assert!(!pipe.parallel().is_pipeline_parallel());
        // 注册表抽象可取，流水层不依赖具体 Dispatcher 结构。
        let _ = pipe.registry();
    });

    crate::rstest!(pipeline_forward_rejects_uncompiled_stage, [] {
        let registry = fixture_reference_registry();
        let mut pipe = DevicePipeline::new(registry, ParallelConfig::default());
        let ctx = fixture_cpu_ctx();
        pipe.bind(Graph::default(), ctx).expect("bind stage");

        // 阶段未编译出 Executable：显式报错，不克隆空产物静默返回空输出。
        assert!(pipe.forward(&[], None).is_err());
    });

    /// 测试用伪厂商两张“卡”：只做设备标签（参考内核不按卡号分支）。
    fn probe_card(index: u32) -> DeviceId {
        DeviceId::gpu(Vendor::new("probe"), index)
    }

    fn f32_view(device: DeviceId, dims: &[usize], seed: f32) -> TensorView {
        let numel = dims.iter().product();
        let elems = (0..numel)
            .map(|i| ((i as f32 * 0.37 + seed) % 1.0) - 0.5)
            .collect();
        TensorView::contiguous(Storage::from_host_f32(elems, device), Shape::new(dims))
            .expect("view")
    }

    fn reference_shards() -> Vec<(DeviceId, Arc<dyn Kernel>)> {
        (0..2)
            .map(|index| {
                let device = probe_card(index);
                let kernel = reference_factory(
                    "ref-matmul",
                    device.clone(),
                    DType::F32,
                    MemoryLayout::RowMajor,
                )
                .expect("reference kernel");
                (device, kernel)
            })
            .collect()
    }

    crate::rstest!(tensor_parallel_column_and_row_match_single_card, [] {
        let ctx = fixture_cpu_ctx();
        // 9 与 5 均不能被 2 整除：覆盖不均匀切分。
        let a = f32_view(ctx.device(), &[7, 5], 0.1);
        let b = f32_view(ctx.device(), &[5, 9], 0.2);
        let single = reference_factory("ref-matmul", ctx.device(), DType::F32, MemoryLayout::RowMajor)
            .expect("single-card kernel");
        let expected = crate::test::read_f32(
            &single
                .forward(&ctx, &[a.clone(), b.clone()])
                .expect("single card")[0],
        );
        let run = |shard| {
            let kernel = ShardedKernel::new(
                "ref-matmul",
                DType::F32,
                MemoryLayout::RowMajor,
                reference_shards(),
                shard,
            );
            crate::test::read_f32(&kernel.forward(&ctx, &[a.clone(), b.clone()]).expect("sharded")[0])
        };
        // 列并行不切归约维：逐元素与单卡一致；行并行为部分积求和，容差内一致。
        assert_eq!(run(Shard::Column), expected);
        crate::test::assert_close(&run(Shard::Row), &expected, 1e-5, "row parallel");
    });

    /// 探针内核：记录前向所在设备，并与另一片在通道上会合——分片若串行执行，先到者
    /// 等待超时报错。
    struct Rendezvous {
        def: OpDef,
        key: OpKey,
        mine: Sender<()>,
        theirs: std::sync::Mutex<Receiver<()>>,
    }

    impl Operator for Rendezvous {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            ctx: &dyn ExecutionContext,
            inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            let (m, n) = (inputs[0].shape().dims()[0], inputs[1].shape().dims()[1]);
            assert_eq!(ctx.device(), self.key.device);
            self.mine.send(()).expect("announce");
            self.theirs
                .lock()
                .expect("rendezvous lock")
                .recv_timeout(Duration::from_secs(5))
                .map_err(|_| FrameError::InvalidState("shards did not run concurrently".into()))?;
            let out = TensorView::contiguous(
                Storage::from_host_f32(vec![0f32; m * n], ctx.device()),
                Shape::new(&[m, n]),
            )?;
            Ok(vec![out])
        }
    }

    impl Kernel for Rendezvous {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    crate::rstest!(tensor_parallel_shards_run_concurrently, [] {
        let (tx0, rx1) = mpsc::channel();
        let (tx1, rx0) = mpsc::channel();
        let shards = [(tx0, rx0), (tx1, rx1)]
            .into_iter()
            .enumerate()
            .map(|(index, (mine, theirs))| {
                let device = probe_card(index as u32);
                let key = OpKey {
                    kind: OpKind::Matmul,
                    device: device.clone(),
                    dtype: DType::F32,
                    layout: MemoryLayout::RowMajor,
                };
                let kernel = Rendezvous {
                    def: OpDef::new(OpKind::Matmul, "ref-matmul"),
                    key,
                    mine,
                    theirs: std::sync::Mutex::new(theirs),
                };
                (device, Arc::new(kernel) as Arc<dyn Kernel>)
            })
            .collect();
        let kernel = ShardedKernel::new(
            "ref-matmul",
            DType::F32,
            MemoryLayout::RowMajor,
            shards,
            Shard::Column,
        );
        let a = f32_view(DeviceId::cpu(), &[4, 6], 0.0);
        let b = f32_view(DeviceId::cpu(), &[6, 8], 0.0);
        // 两片同时在飞才会合成功：分片确实并发而非串行。
        kernel
            .forward(&crate::test::GpuCtx(probe_card(0)), &[a, b])
            .expect("concurrent shards");
    });

    crate::rstest!(tensor_parallel_kernel_leads_candidate_queue, [] {
        let device = probe_card(0);
        let sharded = Arc::new(ShardedKernel::new(
            "ref-matmul",
            DType::F32,
            MemoryLayout::RowMajor,
            reference_shards(),
            Shard::Column,
        ));
        let mut dispatcher = Dispatcher::new();
        dispatcher.register(sharded.clone());
        register_kernels(
            &mut dispatcher,
            &crate::device::registry::shipped_kernel_archive(),
            device.clone(),
            &crate::test::fixture_frameworks(),
            reference_factory,
        );
        let picked = dispatcher
            .select(OpKind::Matmul, device, DType::F32, MemoryLayout::RowMajor, &[])
            .expect("select");
        // 同策略档位、同代价时稳定排序保留登记序：先登记的分片内核为队首。
        assert_eq!(
            Arc::as_ptr(&picked) as *const (),
            Arc::as_ptr(&sharded) as *const ()
        );
    });

    crate::rstest!(pipeline_stages_run_on_bound_cards_and_match_reference, [] {
        let (card0, card1) = (probe_card(0), probe_card(1));
        let mut dispatcher = Dispatcher::new();
        for card in [&card0, &card1] {
            register_kernels(
                &mut dispatcher,
                &crate::device::registry::shipped_kernel_archive(),
                card.clone(),
                &crate::test::fixture_frameworks(),
                reference_factory,
            );
        }
        let mut pipe = DevicePipeline::new(
            dispatcher,
            ParallelConfig {
                pipeline_world: 2,
                ..ParallelConfig::default()
            },
        );
        // 两段线性层：卡 0 算 x·W0，卡 1 算 y·W1。
        let w0 = f32_view(card0.clone(), &[4, 5], 0.3);
        let w1 = f32_view(card1.clone(), &[5, 2], 0.4);
        let x0 = f32_view(DeviceId::cpu(), &[3, 4], 0.5);
        let x1 = f32_view(DeviceId::cpu(), &[3, 4], 0.6);
        pipe.bind_on(
            linear_stage(&x0, &w0, "stage0"),
            Context::new(card0.clone(), crate::identity::Framework::native()),
            DType::F32,
            MemoryLayout::RowMajor,
        )
        .expect("stage 0");
        pipe.bind_on(
            linear_stage(&x0, &w1, "stage1"),
            Context::new(card1.clone(), crate::identity::Framework::native()),
            DType::F32,
            MemoryLayout::RowMajor,
        )
        .expect("stage 1");

        let outs = pipe
            .forward_batch(vec![vec![x0.clone()], vec![x1.clone()]], None)
            .expect("pipeline");
        assert_eq!(outs.len(), 2);
        let reference = |x: &TensorView| {
            let registry = fixture_reference_registry();
            let y = registry
                .run(OpKind::Matmul, &fixture_cpu_ctx(), &[x.clone(), w0.clone()], MemoryLayout::RowMajor)
                .expect("y")[0]
                .clone();
            crate::test::read_f32(
                &registry
                    .run(OpKind::Matmul, &fixture_cpu_ctx(), &[y, w1.clone()], MemoryLayout::RowMajor)
                    .expect("out")[0],
            )
        };
        for (out, x) in outs.iter().zip([&x0, &x1]) {
            // 结果等于两段参考矩阵乘；激活已搬运到末阶段所在的卡 1。
            crate::test::assert_close(&crate::test::read_f32(&out[0]), &reference(x), 1e-6, "pipeline");
            assert_eq!(out[0].storage().device(), card1);
        }
    });
}
