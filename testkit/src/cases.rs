//! 基准边界夹具：bench / iai 两个 harness 共用的纯逻辑待测入口与一次性装载。
//!
//! 结构体只承载状态与固有操作（标签、逐轮步骤、每轮工作量），统一实现 [`Boundary`] 契约；
//! harness 经泛型 `B: Boundary` 装配报告，不为每个夹具各写一套 trait 实现。夹具一律落在
//! 主机 CPU 参考路径，不触设备侧句柄。

use crate::gate::CaseSpec;
use crate::unit::{fixture_operators_text, fixture_profile, fixture_view};
use llm::context::Context;
use llm::device::framework::Framework;
use llm::device::DeviceId;
use llm::dtype::DType;
use llm::engine::paged_kv::{PagedKvConfig, PagedKvManager};
use llm::engine::sampler::{GreedySampler, Sampler, SamplingConfig, TopPSampler};
use llm::format::{detect, read, write, FormatKind};
use llm::prof::parameter::{Parameter, ParameterSet};
use llm::profile::parse_operators;
use llm::reference::register_reference;
use llm::registry::Dispatcher;
use llm::std::shape::{MemoryLayout, Shape, Strides};
use llm::storage::Storage;
use llm::tensor::TensorView;
use llm::train::optimizer::{AdamW, AdamWConfig, Optimizer, Sgd, SgdConfig};
use llm::weight::{WeightBag, WeightEntry};

/// 基准边界契约：待测操作 + 标签 + 归属区域 + 每轮工作量，与具体 harness（wall-clock / 确定性）解耦。
pub trait Boundary {
    /// 用例标签（报告行 / 归档记录定位用）。
    const LABEL: &'static str;

    /// 归属子系统区域（`shape` / `archive` / `dispatch` / `weight` / `kv` / `format`）。
    const AREA: &'static str;

    /// 跑一轮待测操作；可变接收者容纳有状态用例（如 KV 块分配 / 释放循环）。
    fn step(&mut self, iter: u64);

    /// 每轮搬运字节数；0 表示只报延迟，不推算吞吐。
    fn bytes_per_iter(&self) -> usize {
        0
    }

    /// 每轮完成的操作数（MAC/元素/次）；0 表示该边界不登记 ops 口径，不推算 ops/s。
    fn ops_per_iter(&self) -> u64 {
        0
    }
}

/// 对象安全的待测操作面：档案驱动入口按名取执行体后以 `dyn BoundaryOp` 持有。
///
/// [`Boundary`] 带关联常量（标签 / 区域）故非对象安全；本 trait 只暴露逐轮操作与
/// 工作量口径，由 blanket impl 自动覆盖全部 `Boundary` 实现，夹具无需二次实现。
pub trait BoundaryOp {
    /// 跑一轮待测操作。
    fn step(&mut self, iter: u64);
    /// 每轮搬运字节数。
    fn bytes_per_iter(&self) -> usize;
    /// 每轮完成的操作数。
    fn ops_per_iter(&self) -> u64;
}

impl<T: Boundary> BoundaryOp for T {
    fn step(&mut self, iter: u64) {
        Boundary::step(self, iter);
    }

    fn bytes_per_iter(&self) -> usize {
        Boundary::bytes_per_iter(self)
    }

    fn ops_per_iter(&self) -> u64 {
        Boundary::ops_per_iter(self)
    }
}

/// 边界静态元数据：标签 + 归属区域；覆盖率场景清单由此派生，避免标签 / 分类双写。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryMeta {
    /// 用例标识，对齐 [`Boundary::LABEL`]。
    pub name: &'static str,
    /// 归属子系统区域，对齐 [`Boundary::AREA`]。
    pub area: &'static str,
}

/// 已登记边界注册表；顺序即报告 / 场景展示顺序。
pub const REGISTRY: &[BoundaryMeta] = &[
    BoundaryMeta {
        name: ShapeArithmetic::LABEL,
        area: ShapeArithmetic::AREA,
    },
    BoundaryMeta {
        name: ArchiveParse::LABEL,
        area: ArchiveParse::AREA,
    },
    BoundaryMeta {
        name: DispatchSelect::LABEL,
        area: DispatchSelect::AREA,
    },
    BoundaryMeta {
        name: WeightShard::LABEL,
        area: WeightShard::AREA,
    },
    BoundaryMeta {
        name: PagedKvCycle::LABEL,
        area: PagedKvCycle::AREA,
    },
    BoundaryMeta {
        name: FormatDetect::LABEL,
        area: FormatDetect::AREA,
    },
    BoundaryMeta {
        name: SamplerSample::LABEL,
        area: SamplerSample::AREA,
    },
    BoundaryMeta {
        name: FormatRoundtrip::LABEL,
        area: FormatRoundtrip::AREA,
    },
    BoundaryMeta {
        name: OptimizerStep::LABEL,
        area: OptimizerStep::AREA,
    },
];

/// 可被 [`boundary`] 接受的执行体登记键；与下方 match 臂一一对应。展示标签见 [`REGISTRY`]。
pub const EXECUTORS: &[&str] = &[
    "shape_arithmetic",
    "archive_parse",
    "dispatch_select",
    "weight_shard",
    "paged_kv_cycle",
    "format_detect",
    "sampler_sample",
    "format_roundtrip",
    "optimizer_step",
];

const SHAPES: [&[usize]; 4] = [&[2, 3, 4], &[16, 32], &[1, 512, 7], &[8, 8, 8, 8]];

/// 形状元素数推算 + 行主序步长推导。
pub struct ShapeArithmetic;

impl Boundary for ShapeArithmetic {
    const LABEL: &'static str = "shape_numel_strides";
    const AREA: &'static str = "shape";

    fn step(&mut self, iter: u64) {
        let dims = SHAPES[iter as usize % SHAPES.len()];
        let shape = Shape::new(dims);
        let _ = shape.numel_checked();
        let _ = Strides::row_major_checked(&shape);
    }
}

/// 算子 TOML 档案解析（文本一次性载入，每轮解析）。
pub struct ArchiveParse {
    text: String,
}

impl ArchiveParse {
    /// 装载随仓算子档案文本。
    pub fn load() -> Self {
        Self {
            text: fixture_operators_text(),
        }
    }
}

impl Boundary for ArchiveParse {
    const LABEL: &'static str = "operators_archive_parse";
    const AREA: &'static str = "archive";

    fn step(&mut self, _iter: u64) {
        let _ = parse_operators(&self.text);
    }

    fn bytes_per_iter(&self) -> usize {
        self.text.len()
    }
}

/// 按名选核：画像配置已灌入，每轮走偏好链匹配。
pub struct DispatchSelect {
    dispatcher: Dispatcher,
    op: String,
}

impl DispatchSelect {
    /// 装载随仓档案并灌入调度器。
    pub fn load() -> Self {
        Self::with_op("matmul")
    }

    /// 按名选核的算子名由档案 `op` 键驱动。
    pub fn with_op(op: &str) -> Self {
        Self {
            dispatcher: Dispatcher::from_profile(&fixture_profile()),
            op: op.to_string(),
        }
    }
}

impl Boundary for DispatchSelect {
    const LABEL: &'static str = "dispatch_select_by_name";
    const AREA: &'static str = "dispatch";

    fn step(&mut self, _iter: u64) {
        let _ = self.dispatcher.select_name(
            &self.op,
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[],
        );
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 权重包首维二分片（零拷贝视图切片簿籍）。
pub struct WeightShard {
    bag: WeightBag,
}

impl WeightShard {
    /// 装载单条权重的权重包。
    pub fn load() -> Self {
        Self::with_shape(&[8, 4])
    }

    /// 权重形状由档案 `shape` 键驱动。
    pub fn with_shape(dims: &[usize]) -> Self {
        let view = fixture_view(dims).expect("fixture view");
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("w", WeightEntry::new(view)).expect("valid name");
        Self { bag }
    }
}

impl Boundary for WeightShard {
    const LABEL: &'static str = "weight_shard_split";
    const AREA: &'static str = "weight";

    fn step(&mut self, iter: u64) {
        let rank = iter % 2;
        let _ = self.bag.slice_shard(0, rank as u32, 2);
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// KV 块分配 → 释放簿籍循环。
pub struct PagedKvCycle {
    manager: PagedKvManager,
}

impl PagedKvCycle {
    /// 装载小块池 KV 管理器。
    pub fn load() -> Self {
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

impl Boundary for PagedKvCycle {
    const LABEL: &'static str = "paged_kv_alloc_free";
    const AREA: &'static str = "kv";

    fn step(&mut self, iter: u64) {
        let req = iter + 1;
        if self.manager.alloc(req, 4).is_ok() {
            self.manager.free(req);
        }
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 格式魔数 / 头识别。
pub struct FormatDetect {
    buffers: [Vec<u8>; 3],
}

impl FormatDetect {
    /// 装载零缓冲与两种已知魔数缓冲。
    pub fn load() -> Self {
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

impl Boundary for FormatDetect {
    const LABEL: &'static str = "format_detect";
    const AREA: &'static str = "format";

    fn step(&mut self, iter: u64) {
        let buffer = &self.buffers[iter as usize % self.buffers.len()];
        let _ = detect(buffer);
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 贪心 / top-p 抽取：固定 logits，逐轮切换两种采样器。
pub struct SamplerSample {
    logits: TensorView,
    greedy: GreedySampler,
    topp: TopPSampler,
    cfg: SamplingConfig,
}

impl SamplerSample {
    pub fn load() -> Self {
        let bytes: Vec<u8> = (-4..=3).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        let logits = TensorView::contiguous(storage, Shape::new(&[8])).expect("view");
        Self {
            logits,
            greedy: GreedySampler,
            topp: TopPSampler::new(1),
            cfg: SamplingConfig::default(),
        }
    }
}

impl Boundary for SamplerSample {
    const LABEL: &'static str = "sampler_sample";
    const AREA: &'static str = "engine";

    fn step(&mut self, iter: u64) {
        let _ = if iter.is_multiple_of(2) {
            self.greedy.sample(&self.logits, &self.cfg)
        } else {
            self.topp.sample(&self.logits, &self.cfg)
        };
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 权重包编解码往返：逐轮在 L2MF 与 safetensors 间写出并读回。
pub struct FormatRoundtrip {
    bag: WeightBag,
    kind: Option<FormatKind>,
}

impl FormatRoundtrip {
    pub fn load() -> Self {
        Self::build(None)
    }

    /// 钉住单一格式的往返（档案 `format` 键驱动）；`None` 时逐轮交替两种格式。
    pub fn with_format(kind: FormatKind) -> Self {
        Self::build(Some(kind))
    }

    fn build(kind: Option<FormatKind>) -> Self {
        let mut bag = WeightBag::new(kind.unwrap_or(FormatKind::L2m));
        bag.insert(
            "w.a",
            WeightEntry::new(fixture_view(&[8, 4]).expect("view")),
        )
        .expect("valid name");
        bag.insert(
            "w.b",
            WeightEntry::new(fixture_view(&[4, 8]).expect("view")),
        )
        .expect("valid name");
        Self { bag, kind }
    }
}

impl Boundary for FormatRoundtrip {
    const LABEL: &'static str = "format_roundtrip";
    const AREA: &'static str = "format";

    fn step(&mut self, iter: u64) {
        let kind = self.kind.unwrap_or(if iter.is_multiple_of(2) {
            FormatKind::L2m
        } else {
            FormatKind::SafeTensors
        });
        let mut out = Vec::new();
        if write(kind, &self.bag, &mut out).is_ok() {
            let _ = read(&out);
        }
    }

    fn bytes_per_iter(&self) -> usize {
        8 * 4 * 4 * 2
    }
}

/// 优化器步长：逐轮切换 SGD 与 AdamW，经参考注册表派发更新内核。
pub struct OptimizerStep {
    ctx: Context,
    registry: Dispatcher,
    params: ParameterSet,
    sgd: Sgd,
    adamw: AdamW,
}

impl OptimizerStep {
    pub fn load() -> Self {
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let mut param = Parameter::trainable("w", fixture_view(&[8]).expect("view"));
        param.set_grad(Some(fixture_view(&[8]).expect("view")));
        let params = ParameterSet::new(vec![param]);
        Self {
            ctx,
            registry,
            params,
            sgd: Sgd::new(SgdConfig::default()),
            adamw: AdamW::new(AdamWConfig::default()),
        }
    }
}

impl Boundary for OptimizerStep {
    const LABEL: &'static str = "optimizer_step";
    const AREA: &'static str = "train";

    fn step(&mut self, iter: u64) {
        let _ = if iter.is_multiple_of(2) {
            self.sgd.step(&mut self.params, &self.ctx, &self.registry)
        } else {
            self.adamw.step(&mut self.params, &self.ctx, &self.registry)
        };
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

// ── 档案驱动的执行体注册表 ────────────────────────────────────────────

/// 按登记名构造边界执行体；参数（格式 / 形状 / 算子名）来自用例档案。
///
/// 新增基准 / 确定性用例只需在 `.cargo/testkit/test.toml` 追加 `[[cases]]` 并指向这里已登记的
/// 执行体名；只有引入**新的待测边界**时才需要在本文件加一个夹具。
pub fn boundary(name: &str, spec: &CaseSpec) -> Option<Box<dyn BoundaryOp>> {
    let case: Box<dyn BoundaryOp> = match name {
        "shape_arithmetic" => Box::new(ShapeArithmetic),
        "archive_parse" => Box::new(ArchiveParse::load()),
        "dispatch_select" => Box::new(match &spec.op {
            Some(op) => DispatchSelect::with_op(op),
            None => DispatchSelect::load(),
        }),
        "weight_shard" => Box::new(match &spec.shape {
            Some(dims) => WeightShard::with_shape(dims),
            None => WeightShard::load(),
        }),
        "paged_kv_cycle" => Box::new(PagedKvCycle::load()),
        "format_detect" => Box::new(FormatDetect::load()),
        "sampler_sample" => Box::new(SamplerSample::load()),
        "format_roundtrip" => Box::new(match spec.format {
            Some(kind) => FormatRoundtrip::with_format(kind),
            None => FormatRoundtrip::load(),
        }),
        "optimizer_step" => Box::new(OptimizerStep::load()),
        _ => return None,
    };
    Some(case)
}

/// 按档案用例构造执行体并套用档案工作量口径；未知执行体名 panic（解析期白名单已拦截错配）。
pub fn metered_boundary(spec: &CaseSpec) -> Metered {
    let inner = boundary(&spec.executor, spec)
        .unwrap_or_else(|| panic!("unknown boundary executor {:?}", spec.executor));
    Metered::new(inner, spec)
}

/// 工作量口径覆写：档案显式声明 `ops` / `bytes` 时压过执行体自报值。
pub struct Metered {
    inner: Box<dyn BoundaryOp>,
    ops: u64,
    bytes: usize,
}

impl Metered {
    /// 包裹执行体并套用档案口径；未声明的口径沿用执行体自报值。
    pub fn new(inner: Box<dyn BoundaryOp>, spec: &CaseSpec) -> Self {
        let ops = spec.ops.unwrap_or_else(|| inner.ops_per_iter());
        let bytes = spec
            .bytes
            .map(|b| b as usize)
            .unwrap_or_else(|| inner.bytes_per_iter());
        Self { inner, ops, bytes }
    }
}

impl Boundary for Metered {
    const LABEL: &'static str = "metered";
    const AREA: &'static str = "metered";

    fn step(&mut self, iter: u64) {
        self.inner.step(iter);
    }

    fn bytes_per_iter(&self) -> usize {
        self.bytes
    }

    fn ops_per_iter(&self) -> u64 {
        self.ops
    }
}
