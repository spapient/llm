//! 基准边界夹具：bench / iai 两个 harness 共用的纯逻辑待测入口与一次性装载。
//!
//! 结构体只承载状态与固有操作（标签、逐轮步骤、每轮工作量），统一实现 [`Boundary`] 契约；
//! harness 经泛型 `B: Boundary` 装配报告，不为每个夹具各写一套 trait 实现。夹具一律落在
//! 主机 CPU 参考路径，不触设备侧句柄。

use crate::unit::{fixture_operators_text, fixture_profile, fixture_view};
use llm2::context::Context;
use llm2::device::framework::Framework;
use llm2::device::DeviceId;
use llm2::dtype::DType;
use llm2::engine::paged_kv::{PagedKvConfig, PagedKvManager};
use llm2::engine::sampler::{GreedySampler, Sampler, SamplingConfig, TopPSampler};
use llm2::format::{detect, read, write, FormatKind};
use llm2::prof::parameter::{Parameter, ParameterSet};
use llm2::profile::parse_operators;
use llm2::reference::register_reference;
use llm2::registry::Dispatcher;
use llm2::std::shape::{MemoryLayout, Shape, Strides};
use llm2::storage::Storage;
use llm2::tensor::TensorView;
use llm2::train::optimizer::{AdamW, AdamWConfig, Optimizer, Sgd, SgdConfig};
use llm2::weight::{WeightBag, WeightEntry};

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
}

impl DispatchSelect {
    /// 装载随仓档案并灌入调度器。
    pub fn load() -> Self {
        Self {
            dispatcher: Dispatcher::from_profile(&fixture_profile()),
        }
    }
}

impl Boundary for DispatchSelect {
    const LABEL: &'static str = "dispatch_select_by_name";
    const AREA: &'static str = "dispatch";

    fn step(&mut self, _iter: u64) {
        let _ = self.dispatcher.select_name(
            "matmul",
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
        let view = fixture_view(&[8, 4]).expect("fixture view");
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
}

impl FormatRoundtrip {
    pub fn load() -> Self {
        let mut bag = WeightBag::new(FormatKind::L2m);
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
        Self { bag }
    }
}

impl Boundary for FormatRoundtrip {
    const LABEL: &'static str = "format_roundtrip";
    const AREA: &'static str = "format";

    fn step(&mut self, iter: u64) {
        let kind = if iter.is_multiple_of(2) {
            FormatKind::L2m
        } else {
            FormatKind::SafeTensors
        };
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
