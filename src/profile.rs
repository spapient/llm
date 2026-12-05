//! 运行画像与算子档案：设备、精度、并行、量化、引擎预算与算子清单。
//!
//! 设计立场：
//!
//! - **全部 typed 结构化**：算子签名、内核策略、容差、基准档都是具体 struct，不是松散
//!   的键值表；编译期字段齐备，启动期 [`Config::validate`] 校验不变量。
//! - **三层合并**：内置默认值 → 档案覆盖 → 运行时覆写，[`ProfileConfig::merge`] 按层
//!   解析；算子条目按名合并，不整表冲掉。
//! - **策略可执行**：[`KernelPolicy`] 把参考档案里预留的 `strategy / tile / threads / isa`
//!   落成真实字段，dispatch 选核时按偏好链择优；回退是有向链，启动期做存在性与环路校验。
//! - **签名画像与纯判定**：[`TensorSpec`] 登记输入输出的秩 / 维度 / 精度 / 布局；画像层只存
//!   画像与不依赖运行时视图的纯判定，视图 ↔ 签名的对账编排归内核装配 / 选核边界。
//!
//! 编解码：档案走标准 TOML（公共装载原语见 [`crate::std::toml`]），装配层只写
//! “表 → typed 结构”。装载三层：内置 `Default` → `engine.toml` 引擎预算基线与
//! `profile.toml` 画像基线 → `llm.toml` 顶层覆写；设备表 / 算子清单档案同链路叠加，
//! 最后统一 [`ProfileConfig::resolve`] 校验。
//! 权重 Manifest 走 [`crate::std::json`] 最小子集，档案 JSON 大对象反序列化仍为适配点。

use std::path::Path;

use crate::compress::{CodecConfig, CompressParallelConfig, FrameConfig};
use crate::device::{
    DeviceArchive, DeviceConfig, DriverArchive, DriverBinding, FirmwareArchive, FrameworkArchive,
    KernelArchive, LinkMode,
};
use crate::meta::{archive_paths, ArchivePaths};
use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, extract, extract_array, extract_or, table_array, Table};
use crate::strategy::{KernelEligibility, KernelPolicy, KernelStrategy};

use crate::capability::CapabilityFlag;
use crate::dtype::DType;
use crate::identity::{DeviceId, IsaPreference};
use crate::prof::operator::{AttrMap, OpKind};
use crate::shape::MemoryLayout;
use crate::train::{
    LossConfig, LossSet, LrSchedulerConfig, MetricConfig, OptimizerConfig, ParamGroup, TrainConfig,
};
use std::collections::{HashMap, HashSet};

/// 配置校验契约：所有配置在构建上下文前过一遍。
pub trait Config: Sized {
    fn validate(&self) -> Result<()>;
}

// ── 引擎 / 精度 / 并行 / 量化子配置 ────────────────────────────────────────

/// 引擎运行预算：批大小、序列长度、KV 块大小、显存利用率、每步 token 预算。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineConfig {
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub block_size: usize,
    /// 0..1，参照 vLLM `gpu_memory_utilization`。
    pub gpu_memory_utilization: f32,
    /// 单步调度允许进入批的新 token 上限（连续批处理预算）。
    pub token_budget: usize,
    /// 探测到的设备总显存（字节）；`None` 时用主机占位下限，实测留 P2 探测回填。
    pub memory_bytes: Option<u64>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 32,
            max_seq_len: 4096,
            block_size: 16,
            gpu_memory_utilization: 0.9,
            token_budget: 8192,
            memory_bytes: None,
        }
    }
}

impl Config for EngineConfig {
    fn validate(&self) -> Result<()> {
        if self.block_size == 0 {
            return Err(FrameError::InvalidState("block_size must be > 0".into()));
        }
        if self.max_batch_size == 0 || self.max_seq_len == 0 {
            return Err(FrameError::InvalidState(
                "max_batch_size / max_seq_len must be > 0".into(),
            ));
        }
        if self.max_seq_len < self.block_size {
            return Err(FrameError::InvalidState(
                "max_seq_len must be >= block_size".into(),
            ));
        }
        // 正向判定 "(0,1]"：NaN 上的比较为假，自然落进拒绝分支。
        if !(self.gpu_memory_utilization > 0.0 && self.gpu_memory_utilization <= 1.0) {
            return Err(FrameError::InvalidState(
                "gpu_memory_utilization must be in (0,1]".into(),
            ));
        }
        if self.token_budget == 0 {
            return Err(FrameError::InvalidState("token_budget must be > 0".into()));
        }
        if let Some(memory) = self.memory_bytes {
            if memory == 0 {
                return Err(FrameError::InvalidState(
                    "memory_bytes must be > 0 when set".into(),
                ));
            }
        }
        Ok(())
    }
}

/// 计算精度 / 权重存储精度 / KV 缓存精度可分别指定（推理常用 bf16 计算、
/// fp8 或 int8 存 KV）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrecisionConfig {
    pub compute: DType,
    pub storage: DType,
    pub kv_cache: DType,
}

impl Default for PrecisionConfig {
    fn default() -> Self {
        Self {
            compute: DType::F32,
            storage: DType::F32,
            kv_cache: DType::F16,
        }
    }
}

impl Config for PrecisionConfig {
    fn validate(&self) -> Result<()> {
        // 激活量在浮点域执行；计算精度挂整数 / 布尔没有超越函数与除法语义。
        if !self.compute.is_float() {
            return Err(FrameError::InvalidState(format!(
                "compute dtype {} must be floating point",
                self.compute.as_str()
            )));
        }
        if matches!(self.storage, DType::Bool) {
            return Err(FrameError::InvalidState(
                "storage dtype must not be bool".into(),
            ));
        }
        // KV 缓存走浮点 / fp8 路径；整型与块量化类型不进缓存张量。
        if !self.kv_cache.is_float() {
            return Err(FrameError::InvalidState(format!(
                "kv_cache dtype {} must be floating point or fp8",
                self.kv_cache.as_str()
            )));
        }
        Ok(())
    }
}

/// 并行维度标记，用于切分注解与通信组归类。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParallelDim {
    Data,
    Tensor,
    Pipeline,
}

/// 三维并行配置：数据 / 张量 / 流水。rank/world 为各维度内坐标与规模。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParallelConfig {
    pub data_rank: u32,
    pub data_world: u32,
    pub tensor_rank: u32,
    /// 张量并行规模（>= 2 且显卡足够时，矩阵乘选用多卡分片内核）。当前内核每次调用都在
    /// 主机侧切分并重新上传权重：真机实测方阵与解码形状均慢于单卡，只用于把单次调用的
    /// 权重传输与显存占用分摊到多张卡；要获得加速，需先支持权重常驻显存。
    pub tensor_world: u32,
    pub pipeline_stage: u32,
    pub pipeline_world: u32,
}

impl ParallelConfig {
    pub fn is_data_parallel(&self) -> bool {
        self.data_world > 1
    }

    pub fn is_tensor_parallel(&self) -> bool {
        self.tensor_world > 1
    }

    pub fn is_pipeline_parallel(&self) -> bool {
        self.pipeline_world > 1
    }
}

impl Config for ParallelConfig {
    fn validate(&self) -> Result<()> {
        if self.data_rank >= self.data_world.max(1)
            || self.tensor_rank >= self.tensor_world.max(1)
            || self.pipeline_stage >= self.pipeline_world.max(1)
        {
            return Err(FrameError::InvalidState(
                "parallel rank out of range".into(),
            ));
        }
        Ok(())
    }
}

/// 量化方案。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum QuantScheme {
    #[default]
    None,
    Int8PerTensor,
    Int8PerChannel,
    GroupWiseQ4,
    GroupWiseQ6,
    Fp8E4M3,
    Fp8E5M2,
}

crate::name_enum!(QuantScheme {
    None => "none",
    Int8PerTensor => "int8_per_tensor",
    Int8PerChannel => "int8_per_channel",
    GroupWiseQ4 => "groupwise_q4",
    GroupWiseQ6 => "groupwise_q6",
    Fp8E4M3 => "fp8_e4m3",
    Fp8E5M2 => "fp8_e5m2",
});

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuantConfig {
    pub scheme: QuantScheme,
    pub group_size: usize,
}

impl QuantScheme {
    /// 方案允许的权重存储精度族；`None` 表示方案不限定存储精度。
    fn storage_family(self) -> Option<&'static [DType]> {
        match self {
            QuantScheme::None => None,
            QuantScheme::Int8PerTensor | QuantScheme::Int8PerChannel => {
                Some(&[DType::I8, DType::Q8_0])
            }
            QuantScheme::GroupWiseQ4 => Some(&[DType::Q4_0, DType::Q4_K]),
            QuantScheme::GroupWiseQ6 => Some(&[DType::Q6_K]),
            QuantScheme::Fp8E4M3 => Some(&[DType::F8E4M3]),
            QuantScheme::Fp8E5M2 => Some(&[DType::F8E5M2]),
        }
    }

    /// 该方案是否依赖分组块大小（group-wise K-quant 路径）。
    const fn is_group_wise(self) -> bool {
        matches!(self, QuantScheme::GroupWiseQ4 | QuantScheme::GroupWiseQ6)
    }
}

impl QuantConfig {
    /// 权重存储精度与量化方案是否同族；方案不限定精度时恒为通过。
    pub fn storage_matches(&self, storage: DType) -> bool {
        match self.scheme.storage_family() {
            Some(family) => family.contains(&storage),
            None => true,
        }
    }
}

impl Config for QuantConfig {
    fn validate(&self) -> Result<()> {
        if self.scheme.is_group_wise() && self.group_size == 0 {
            return Err(FrameError::InvalidState(
                "group-wise quantization requires group_size > 0".into(),
            ));
        }
        Ok(())
    }
}

// ── 算子签名画像 / 容差 / 基准档 ────────────────────────────────────────────

/// 张量签名画像：秩、维度、精度、布局约束。维度为空表示该轴长度任意。
/// 仅存声明与纯判定，不持有运行时视图；视图 ↔ 签名的对账由装配 / 选核边界拆解后调用 [`Self::matches`]。
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TensorSpec {
    pub rank: usize,
    pub dims: Vec<usize>,
    pub dtype: Option<DType>,
    pub layout: Option<MemoryLayout>,
}

impl TensorSpec {
    pub fn scalar() -> Self {
        Self {
            rank: 0,
            dims: Vec::new(),
            dtype: None,
            layout: None,
        }
    }

    /// 宽松对账（纯判定，入参由调用边界从运行时视图拆解）：秩必须一致；
    /// 维度非空时逐轴比对；精度 / 布局在登记时比对。
    pub fn matches(&self, rank: usize, dims: &[usize], dtype: DType, layout: MemoryLayout) -> bool {
        if self.rank != rank {
            return false;
        }
        if !self.dims.is_empty() && self.dims.as_slice() != dims {
            return false;
        }
        if let Some(d) = self.dtype {
            if d != dtype {
                return false;
            }
        }
        if let Some(l) = self.layout {
            if l != layout {
                return false;
            }
        }
        true
    }
}

/// 数值容差契约：整数位精确（atol=rtol=0），浮点按 `|a−e| ≤ atol + rtol·|e|`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToleranceSpec {
    pub atol: f32,
    pub rtol: f32,
}

impl Default for ToleranceSpec {
    fn default() -> Self {
        Self {
            atol: 1e-5,
            rtol: 1e-5,
        }
    }
}

impl ToleranceSpec {
    /// 按输出精度取分级默认容差：高精度收紧、低精度放宽，整数位精确。
    ///
    /// 口径对齐 `torch.testing.assert_close` 的 dtype 分级表（f32 rtol 1.3e-6、f16 1e-3、
    /// bf16 1.6e-2、f64 1e-7）；FP8 / 量化先按保守宽限放行，实际误差上界留 P2 校准。
    pub fn for_dtype(dtype: DType) -> Self {
        match dtype {
            DType::F64 => Self {
                atol: 1e-7,
                rtol: 1e-7,
            },
            DType::F32 => Self {
                atol: 1e-5,
                rtol: 1.3e-6,
            },
            DType::F16 => Self {
                atol: 1e-5,
                rtol: 1e-3,
            },
            DType::BF16 => Self {
                atol: 1e-5,
                rtol: 1.6e-2,
            },
            DType::F8E4M3 | DType::F8E5M2 => Self {
                atol: 1e-2,
                rtol: 5e-2,
            },
            dtype if crate::dtype::codec::codec(dtype).is_some() => Self {
                atol: 1e-2,
                rtol: 1e-3,
            },
            // 整型 / 布尔：逐位精确。
            _ => Self {
                atol: 0.0,
                rtol: 0.0,
            },
        }
    }

    /// 档案显式容差优先；未声明时回退到精度分级默认值。
    pub fn resolve(dtype: DType, configured: Option<Self>) -> Self {
        configured.unwrap_or_else(|| Self::for_dtype(dtype))
    }
}

/// 基准档：形状、填充值与采样口径；供 criterion / 自研 harness 复用同一工作量定义。
#[derive(Clone, Debug, PartialEq)]
pub struct BenchSpec {
    pub name: String,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub fill: f32,
    pub sample_size: usize,
    pub measure_secs: f32,
    /// 估算算子工作量（乘加 / 元素）。
    pub ops: u64,
    /// 估算输入加输出缓冲字节。
    pub bytes: u64,
}

impl BenchSpec {
    /// 采样轮次与计时时长必须为正；形状维度与工作量计数由无符号类型兜底非负。
    fn validate(&self) -> Result<()> {
        if self.sample_size == 0 {
            return Err(FrameError::InvalidState(format!(
                "bench {}: sample_size must be > 0",
                self.name
            )));
        }
        if self.measure_secs.is_nan() || self.measure_secs <= 0.0 {
            return Err(FrameError::InvalidState(format!(
                "bench {}: measure_secs must be > 0",
                self.name
            )));
        }
        Ok(())
    }
}

/// 单个算子的配置描述：签名约束、精度集合、内核策略、偏好设备 / 精度 / 布局与回退链。
///
/// 新增算子时先在此声明（名字、内置族或自定义、签名、策略、回退），再把具体内核按名
/// 绑到 dispatch 注册表；无需改动算子枚举的既有匹配逻辑。
#[derive(Clone, Debug, Default)]
pub struct OperatorConfig {
    /// 唯一算子名（自定义算子即注册表键）。
    pub name: String,
    /// 内置算子族；缺省按名字解析为 `Custom`。
    pub kind: Option<OpKind>,
    /// 允许的精度集合；空表表示随输入精度。
    pub dtypes: Vec<DType>,
    /// 候选必须具备的硬件能力标志；空表不限制。
    pub requires: Vec<CapabilityFlag>,
    /// 输入签名。
    pub inputs: Vec<TensorSpec>,
    /// 输出签名。
    pub outputs: Vec<TensorSpec>,
    /// 算子属性（激活类型、组大小、top-k 等）。
    pub attrs: AttrMap,
    /// 内核策略：偏好链 / 分块 / 线程 / 指令集。
    pub policy: KernelPolicy,
    /// 偏好设备（未指定时按运行上下文设备）。
    pub device: Option<DeviceId>,
    /// 偏好精度（未指定时取输入精度）。
    pub dtype: Option<DType>,
    /// 偏好内存布局。
    pub layout: Option<MemoryLayout>,
    /// 回退算子名链（当前算子无可用内核时逐级降级）。
    pub fallback: Vec<String>,
    /// 是否启用；禁用算子在选核时直接跳过。
    pub enabled: bool,
    /// 按精度登记的跨后端对拍容差；未登记精度回 [`ToleranceSpec::for_dtype`] 分级基线。
    pub tolerances: HashMap<DType, ToleranceSpec>,
    /// 基准档清单。
    pub bench: Vec<BenchSpec>,
}

impl OperatorConfig {
    pub fn kind(&self) -> OpKind {
        self.kind
            .clone()
            .unwrap_or_else(|| OpKind::from_name(&self.name))
    }

    /// 派生资格谓词：精度 / 能力集合来自配置；签名段（`inputs`/`outputs`）已入档，
    /// 布局集合与形状下界待装配期从签名派生，骨架期留空放行。
    pub fn eligibility(&self) -> KernelEligibility {
        KernelEligibility {
            dtypes: self.dtypes.clone(),
            layouts: Vec::new(),
            min_shape: Vec::new(),
            capability: self.requires.clone(),
        }
    }
}

/// 一组算子配置；启动时整体校验唯一性、回退可解析性与策略不变量。
#[derive(Clone, Debug, Default)]
pub struct OperatorSetConfig {
    pub ops: Vec<OperatorConfig>,
}

impl OperatorSetConfig {
    pub fn get(&self, name: &str) -> Option<&OperatorConfig> {
        self.ops.iter().find(|o| o.name == name)
    }

    /// 按名合并 overlay：同名条目用 overlay 的非默认字段覆盖，新条目直接并入。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        let mut ops = base.ops.clone();
        for next in &overlay.ops {
            match ops.iter_mut().find(|o| o.name == next.name) {
                Some(existing) => merge_operator(existing, next),
                None => ops.push(next.clone()),
            }
        }
        Self { ops }
    }
}

/// 配置 overlay 叠加：基线被覆写层按类型规则合并；叠加规则挂在实现类型上，
/// 新增子结构时为其实现 [`OverlayMerge`]，不在装配侧逐字段写条件。
trait OverlayMerge {
    /// 用 `overlay` 覆盖基线。
    fn overlay(&mut self, overlay: &Self);
}

/// 可选字段：覆写层为 `Some` 才覆盖，`None` 保留基线。
impl<T: Clone> OverlayMerge for Option<T> {
    fn overlay(&mut self, overlay: &Self) {
        if overlay.is_some() {
            *self = overlay.clone();
        }
    }
}

/// 集合字段：覆写层非空才覆盖，空表保留基线。
impl<T: Clone> OverlayMerge for Vec<T> {
    fn overlay(&mut self, overlay: &Self) {
        if !overlay.is_empty() {
            *self = overlay.clone();
        }
    }
}

/// 映射字段：覆写层非空才覆盖，空表保留基线。
impl<K: Eq + std::hash::Hash + Clone, V: Clone> OverlayMerge for HashMap<K, V> {
    fn overlay(&mut self, overlay: &Self) {
        if !overlay.is_empty() {
            *self = (*overlay).clone();
        }
    }
}

impl OverlayMerge for AttrMap {
    fn overlay(&mut self, overlay: &Self) {
        if !overlay.is_empty() {
            *self = (*overlay).clone();
        }
    }
}

/// 登记精度是否落在算子精度集合内；集合为空（随输入精度）时不限。
fn dtype_in_scope(op: &OperatorConfig, dtype: DType) -> bool {
    op.dtypes.is_empty() || op.dtypes.contains(&dtype)
}

fn merge_operator(base: &mut OperatorConfig, overlay: &OperatorConfig) {
    base.kind.overlay(&overlay.kind);
    base.dtypes.overlay(&overlay.dtypes);
    base.requires.overlay(&overlay.requires);
    base.inputs.overlay(&overlay.inputs);
    base.outputs.overlay(&overlay.outputs);
    base.attrs.overlay(&overlay.attrs);
    base.policy = overlay.policy.clone();
    base.device.overlay(&overlay.device);
    base.dtype.overlay(&overlay.dtype);
    base.layout.overlay(&overlay.layout);
    base.fallback.overlay(&overlay.fallback);
    base.enabled = overlay.enabled;
    base.tolerances.overlay(&overlay.tolerances);
    base.bench.overlay(&overlay.bench);
}

impl Config for KernelPolicy {
    fn validate(&self) -> Result<()> {
        self.validate()
    }
}

impl Config for OperatorSetConfig {
    fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for op in &self.ops {
            if !seen.insert(op.name.clone()) {
                return Err(FrameError::InvalidState(format!(
                    "duplicate operator config: {}",
                    op.name
                )));
            }
            op.policy.validate()?;
            for bench in &op.bench {
                bench.validate()?;
            }
            for spec in op.inputs.iter().chain(op.outputs.iter()) {
                if let Some(d) = spec.dtype {
                    if !dtype_in_scope(op, d) {
                        return Err(FrameError::InvalidState(format!(
                            "operator {} signature dtype {d} not in dtypes",
                            op.name
                        )));
                    }
                }
            }
            for d in op.tolerances.keys() {
                if !dtype_in_scope(op, *d) {
                    return Err(FrameError::InvalidState(format!(
                        "operator {} tolerance dtype {d} not in dtypes",
                        op.name
                    )));
                }
            }
            for next in &op.fallback {
                if self.get(next).is_none() {
                    return Err(FrameError::InvalidState(format!(
                        "operator {} fallback '{next}' not found",
                        op.name
                    )));
                }
            }
        }
        // 回退链环路检测：沿链行走，命中已访问节点即环。
        for op in &self.ops {
            let mut cursor = op.name.clone();
            let mut visited = HashSet::new();
            while let Some(next) = self.get(&cursor).and_then(|o| o.fallback.first().cloned()) {
                if !visited.insert(cursor.clone()) {
                    return Err(FrameError::InvalidState(format!(
                        "fallback cycle at operator {cursor}"
                    )));
                }
                cursor = next;
            }
        }
        Ok(())
    }
}

// ── 顶层运行画像 ────────────────────────────────────────────────────────────

/// 解析档案 `[compress]` 段：帧尾校验和开关与块级并行边界；缺段回退默认配置。
///
/// 段与字段可选；边界越界（块大小 / 阈值为 0、worker 超硬顶）由
/// [`CompressParallelConfig::from_fields`] 在装配期拒绝。
fn parse_compress(table: &Table) -> Result<CodecConfig> {
    let Some(entry) = extract::<&Table>(table, "compress") else {
        return Ok(CodecConfig::default());
    };
    crate::std::toml::reject_unknown(entry, &["checksum", "parallel"], "compress")?;
    let checksum = extract::<bool>(entry, "checksum").unwrap_or(true);

    let parallel = match extract::<&Table>(entry, "parallel") {
        Some(parallel_table) => {
            crate::std::toml::reject_unknown(
                parallel_table,
                &["enabled", "block_size", "min_parallel", "max_workers"],
                "compress.parallel",
            )?;
            let default = CompressParallelConfig::default();
            let enabled = extract::<bool>(parallel_table, "enabled").unwrap_or(true);
            let block_size =
                extract::<usize>(parallel_table, "block_size").unwrap_or(default.block_size());
            let min_parallel =
                extract::<usize>(parallel_table, "min_parallel").unwrap_or(default.min_parallel());
            let max_workers =
                extract::<usize>(parallel_table, "max_workers").unwrap_or(default.max_workers());
            CompressParallelConfig::from_fields(enabled, block_size, min_parallel, max_workers)?
        }
        None => CompressParallelConfig::default(),
    };

    Ok(CodecConfig::new(FrameConfig::new(checksum), parallel))
}

// ── 画像段（引擎 / 精度 / 并行 / 量化）TOML 装配 ─────────────────────────────

/// 画像档案顶层允许的段；其余段拒绝，避免拼写漂移被静默吞掉。
const PROFILE_ROOT_KEYS: &[&str] = &["engine", "precision", "parallel", "quant", "train"];
/// `llm.toml` 分属画像以外档案的段：`serve` / `tokenizer` 由各自装配入口经
/// [`crate::meta::overlay_table`] 消费；画像层叠加前剔除，不进根键白名单校验。
const LLM_FOREIGN_SECTIONS: &[&str] = &["serve", "tokenizer"];
/// 引擎预算段允许的键。
const ENGINE_KEYS: &[&str] = &[
    "max_batch_size",
    "max_seq_len",
    "block_size",
    "gpu_memory_utilization",
    "token_budget",
    "memory_bytes",
];
/// 精度段允许的键。
const PRECISION_KEYS: &[&str] = &["compute", "storage", "kv_cache"];
/// 并行段允许的键。
const PARALLEL_KEYS: &[&str] = &[
    "data_rank",
    "data_world",
    "tensor_rank",
    "tensor_world",
    "pipeline_stage",
    "pipeline_world",
];
/// 量化段允许的键。
const QUANT_KEYS: &[&str] = &["scheme", "group_size"];
/// 训练段允许的键；损失子段 / 组合器条目 / 优化器键白名单归 [`LossConfig`] / [`LossSet`] / [`OptimizerConfig`]。
const TRAIN_KEYS: &[&str] = &[
    "loss",
    "losses",
    "optimizer",
    "scheduler",
    "metrics",
    "param_groups",
];

fn parse_engine(table: &Table) -> Result<EngineConfig> {
    crate::std::toml::reject_unknown(table, ENGINE_KEYS, "engine")?;
    let default = EngineConfig::default();
    Ok(EngineConfig {
        max_batch_size: extract_or(table, "max_batch_size", default.max_batch_size),
        max_seq_len: extract_or(table, "max_seq_len", default.max_seq_len),
        block_size: extract_or(table, "block_size", default.block_size),
        gpu_memory_utilization: extract_or(
            table,
            "gpu_memory_utilization",
            default.gpu_memory_utilization,
        ),
        token_budget: extract_or(table, "token_budget", default.token_budget),
        memory_bytes: extract::<u64>(table, "memory_bytes"),
    })
}

fn parse_precision(table: &Table) -> Result<PrecisionConfig> {
    crate::std::toml::reject_unknown(table, PRECISION_KEYS, "precision")?;
    let default = PrecisionConfig::default();
    let compute =
        toml::enum_opt(table, "compute", "precision", DType::from_name)?.unwrap_or(default.compute);
    let storage =
        toml::enum_opt(table, "storage", "precision", DType::from_name)?.unwrap_or(default.storage);
    let kv_cache = toml::enum_opt(table, "kv_cache", "precision", DType::from_name)?
        .unwrap_or(default.kv_cache);
    Ok(PrecisionConfig {
        compute,
        storage,
        kv_cache,
    })
}

fn parse_parallel(table: &Table) -> Result<ParallelConfig> {
    crate::std::toml::reject_unknown(table, PARALLEL_KEYS, "parallel")?;
    Ok(ParallelConfig {
        data_rank: extract_or(table, "data_rank", 0),
        data_world: extract_or(table, "data_world", 0),
        tensor_rank: extract_or(table, "tensor_rank", 0),
        tensor_world: extract_or(table, "tensor_world", 0),
        pipeline_stage: extract_or(table, "pipeline_stage", 0),
        pipeline_world: extract_or(table, "pipeline_world", 0),
    })
}

fn parse_quant(table: &Table) -> Result<QuantConfig> {
    crate::std::toml::reject_unknown(table, QUANT_KEYS, "quant")?;
    let default = QuantConfig::default();
    let scheme =
        toml::enum_opt(table, "scheme", "quant", QuantScheme::from_name)?.unwrap_or(default.scheme);
    let group_size = extract_or(table, "group_size", default.group_size);
    Ok(QuantConfig { scheme, group_size })
}

fn parse_train(table: &Table) -> Result<TrainConfig> {
    toml::reject_unknown(table, TRAIN_KEYS, "train")?;
    let loss = match extract::<&Table>(table, "loss") {
        Some(entry) => LossConfig::from_table(entry, "train.loss")?,
        None => LossConfig::default(),
    };
    let set = match extract::<&Table>(table, "losses") {
        Some(entry) => Some(LossSet::from_table(entry, "train.losses")?),
        None => None,
    };
    let optimizer = match extract::<&Table>(table, "optimizer") {
        Some(entry) => OptimizerConfig::from_table(entry, "train.optimizer")?,
        None => OptimizerConfig::default(),
    };
    let scheduler = match extract::<&Table>(table, "scheduler") {
        Some(entry) => Some(LrSchedulerConfig::from_table(entry, "train.scheduler")?),
        None => None,
    };
    let metrics = match extract::<&Table>(table, "metrics") {
        Some(entry) => MetricConfig::from_table(entry, "train.metrics")?,
        None => MetricConfig::default(),
    };
    let param_groups = table_array(table, "param_groups")
        .iter()
        .map(|entry| ParamGroup::from_table(entry, "train.param_groups"))
        .collect::<Result<Vec<_>>>()?;
    Ok(TrainConfig {
        loss,
        set,
        optimizer,
        scheduler,
        metrics,
        param_groups,
    })
}
/// 取画像自有段视图：剔除他属段后的表快照，其余键仍交根键白名单校验（拼写漂移照旧拒绝）。
fn profile_sections(table: &Table) -> Table {
    table
        .iter()
        .filter(|(key, _)| !LLM_FOREIGN_SECTIONS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// 把一层画像档案叠到基线：段存在才覆盖对应子配置，段缺失保留上一层值；
/// 顶层段名过白名单。`layer` 仅用于错误信息前缀。
fn apply_profile_layer(base: &mut ProfileConfig, table: &Table, layer: &str) -> Result<()> {
    crate::std::toml::reject_unknown(table, PROFILE_ROOT_KEYS, layer)?;
    if let Some(entry) = extract::<&Table>(table, "engine") {
        base.engine = parse_engine(entry)?;
    }
    if let Some(entry) = extract::<&Table>(table, "precision") {
        base.precision = parse_precision(entry)?;
    }
    if let Some(entry) = extract::<&Table>(table, "parallel") {
        base.parallel = parse_parallel(entry)?;
    }
    if let Some(entry) = extract::<&Table>(table, "quant") {
        base.quant = parse_quant(entry)?;
    }
    if let Some(entry) = extract::<&Table>(table, "train") {
        base.train = parse_train(entry)?;
    }
    Ok(())
}

/// 顶层运行画像：各子配置 + 算子清单。`resolve` 在装配上下文前统一过校验。
///
/// 设备默认值由装配层按探测结果覆写；此处给主机 CPU 占位（见 [`DeviceConfig::default`]）。
#[derive(Clone, Debug, Default)]
pub struct ProfileConfig {
    pub device: DeviceConfig,
    pub precision: PrecisionConfig,
    pub parallel: ParallelConfig,
    pub quant: QuantConfig,
    pub engine: EngineConfig,
    pub operators: OperatorSetConfig,
    pub archive: DeviceArchive,
    /// 栈登记档案：编译门控 / 绑定元数据，与设备归属档案正交。
    pub frameworks: FrameworkArchive,
    /// L3 驱动档案：探测 / 驱动原语与库绑定，端口装配的事实源。
    pub drivers: DriverArchive,
    /// L3 固件档案：版本 / 健康 / 能力实测原语，端口装配的事实源。
    pub firmwares: FirmwareArchive,
    /// L4 内核注册表：内核实现与算子族 / 后端 / 策略的绑定关系。
    pub kernels: KernelArchive,
    pub compress: CodecConfig,
    /// 训练子系统配置：损失族 / 归约 / 权重档案。
    pub train: TrainConfig,
}

impl ProfileConfig {
    /// 三层合并：`base`（默认 / 档案）被 `overlay`（运行时覆写）覆盖；算子按名合并。
    pub fn merge(base: &Self, overlay: &Self) -> Self {
        Self {
            device: overlay.device.clone(),
            precision: overlay.precision,
            parallel: overlay.parallel,
            quant: overlay.quant,
            engine: overlay.engine,
            operators: OperatorSetConfig::merge(&base.operators, &overlay.operators),
            archive: DeviceArchive::merge(&base.archive, &overlay.archive),
            frameworks: FrameworkArchive::merge(&base.frameworks, &overlay.frameworks),
            drivers: DriverArchive::merge(&base.drivers, &overlay.drivers),
            firmwares: FirmwareArchive::merge(&base.firmwares, &overlay.firmwares),
            kernels: KernelArchive::merge(&base.kernels, &overlay.kernels),
            compress: overlay.compress,
            train: overlay.train.clone(),
        }
    }

    /// 校验全部子配置与算子清单；子配置内部不变量 + 跨配置一致性（量化方案 ↔ 存储精度）。
    pub fn resolve(self) -> Result<Self> {
        self.precision.validate()?;
        self.parallel.validate()?;
        self.quant.validate()?;
        self.engine.validate()?;
        self.train.validate()?;
        if !self.quant.storage_matches(self.precision.storage) {
            return Err(FrameError::InvalidState(format!(
                "quant scheme {:?} incompatible with storage dtype {}",
                self.quant.scheme,
                self.precision.storage.as_str()
            )));
        }
        self.operators.validate()?;
        self.archive.validate()?;
        self.frameworks.validate()?;
        self.drivers.validate()?;
        self.firmwares.validate()?;
        self.kernels.validate()?;
        self.reconcile()?;
        Ok(self)
    }

    /// 跨档案引用完整性对账（配置契约，对标 JSON Schema `$ref` 解析 + 外键约束）：
    /// 内核绑定 / 驱动 / 固件条目必须落在已登记的算子 / 栈内，精度 / 策略须与算子画像
    /// 一致，符号绑定族须与链接模式一致。设备档案 `frameworks` 为开放标签（声明设备能力，
    /// 可指向尚未登记的栈），不参与强引用约束；其余档案间的引用必须可解析。
    fn reconcile(&self) -> Result<()> {
        // 驱动 / 固件条目按栈名引用栈登记档案。
        for entry in &self.drivers.drivers {
            let Some(framework) = self.frameworks.get(&entry.name) else {
                return Err(FrameError::InvalidState(format!(
                    "driver {} references unregistered framework",
                    entry.name
                )));
            };
            // 符号来源族 ↔ 链接模式一致性：cudarc/libloading 走运行期装载，objc2-metal 走系统 framework。
            let expected = match entry.binding {
                DriverBinding::Cudarc | DriverBinding::Libloading => LinkMode::DynamicLoading,
                DriverBinding::Objc2Metal => LinkMode::SystemFramework,
            };
            if framework.link != expected {
                return Err(FrameError::InvalidState(format!(
                    "driver {} binding {:?} inconsistent with framework link {:?}",
                    entry.name, entry.binding, framework.link
                )));
            }
        }
        for entry in &self.firmwares.firmwares {
            if self.frameworks.get(&entry.name).is_none() {
                return Err(FrameError::InvalidState(format!(
                    "firmware {} references unregistered framework",
                    entry.name
                )));
            }
        }
        // 内核绑定按算子族 / 后端 / 精度 / 策略引用算子画像与栈登记档案。
        for entry in &self.kernels.kernels {
            let Some(op) = self.operators.ops.iter().find(|op| op.kind() == entry.kind) else {
                return Err(FrameError::InvalidState(format!(
                    "kernel {} binds unregistered operator kind {}",
                    entry.name,
                    entry.kind.as_str()
                )));
            };
            if entry.backend != "native" && self.frameworks.get(&entry.backend).is_none() {
                return Err(FrameError::InvalidState(format!(
                    "kernel {} targets unregistered backend {}",
                    entry.name, entry.backend
                )));
            }
            for dtype in &entry.dtypes {
                if !dtype_in_scope(op, *dtype) {
                    return Err(FrameError::InvalidState(format!(
                        "kernel {} dtype {} outside operator {} scope",
                        entry.name,
                        dtype.as_str(),
                        op.name
                    )));
                }
            }
            // 策略偏好链空表等价 [Reference]；内核档位须落在算子偏好链内。
            let chain = &op.policy.strategy;
            let in_chain = if chain.is_empty() {
                entry.strategy == KernelStrategy::Reference
            } else {
                chain.contains(&entry.strategy)
            };
            if !in_chain {
                return Err(FrameError::InvalidState(format!(
                    "kernel {} strategy {:?} outside operator {} preference chain",
                    entry.name, entry.strategy, op.name
                )));
            }
        }
        Ok(())
    }

    /// 从档案布局锚点装配：设备表 + 算子画像档案 → 画像基线档案 → 顶层用户覆写，逐层叠加后统一校验。
    /// 档案路径由 [`ArchivePaths`] 显式声明（`Cargo.toml` 的 `[package.metadata.paths]`），不按同目录推导；
    /// 算子档案、画像档案与覆写档案缺失时退空表（档案可选），解析错误带路径上报。
    pub fn load_device_file(paths: &ArchivePaths) -> Result<Self> {
        let device_table = toml::load_table(&paths.device)?;
        let archive = DeviceArchive::from_table(&device_table)?;
        let operators = load_operators_file(&paths.operators)?;
        let frameworks = FrameworkArchive::from_table(&toml::load_table(&paths.framework)?)?;
        let drivers = DriverArchive::load(paths)?;
        let firmwares = FirmwareArchive::from_table(&toml::load_table(&paths.firmware)?)?;
        let kernels = KernelArchive::from_table(&toml::load_table(&paths.registry)?)?;
        let engine_table = toml::load_table(&paths.engine)?;
        let profile_table = toml::load_table(&paths.profile)?;
        let llm_table = toml::load_table(&paths.llm)?;

        let mut profile = Self {
            device: archive.active.clone(),
            precision: PrecisionConfig::default(),
            parallel: ParallelConfig::default(),
            quant: QuantConfig::default(),
            engine: EngineConfig::default(),
            operators,
            archive,
            frameworks,
            drivers,
            firmwares,
            kernels,
            compress: parse_compress(&device_table)?,
            train: TrainConfig::default(),
        };
        // 引擎预算基线归独立 `engine.toml`（顶层直写，不包段）；画像基线与顶层覆写再叠加。
        profile.engine = parse_engine(&engine_table)?;
        apply_profile_layer(&mut profile, &profile_table, "profile archive")?;
        apply_profile_layer(&mut profile, &profile_sections(&llm_table), "llm archive")?;
        profile.resolve()
    }

    /// 取项目配置锚定的随仓档案装配；测试、夹具与装配入口共用同一路径事实源。
    pub fn load_shipped() -> Result<Self> {
        Self::load_device_file(archive_paths())
    }
}

// ── 算子档案 TOML 装配 ────────────────────────────────────────────────────────

/// 根表允许的顶层键；其余键拒绝，避免拼写漂移被静默吞掉。
const ROOT_KEYS: &[&str] = &["operator", "tolerance", "meta"];
/// 算子条目允许的键。
const OPERATOR_KEYS: &[&str] = &[
    "name", "kind", "dtypes", "requires", "enabled", "fallback", "device", "dtype", "layout",
    "strategy", "tile_m", "tile_n", "tile_k", "threads", "isa", "attrs", "bench", "inputs",
    "outputs",
];
/// 张量签名槽位允许的键。
const SPEC_KEYS: &[&str] = &["dims", "dtype", "layout"];
/// 基准档允许的键。
const BENCH_KEYS: &[&str] = &[
    "name",
    "m",
    "k",
    "n",
    "fill",
    "sample_size",
    "measure_secs",
    "ops",
    "bytes",
];
/// 容差子表允许的键。
const TOLERANCE_KEYS: &[&str] = &["atol", "rtol"];

/// 解析算子清单档案文本（标准 TOML）。
///
/// # Errors
///
/// TOML 语法非法、必填 `name` 缺失、精度 / 策略 / 布局 / 设备名无法解析，或数值字段类型
/// 不符时返回 [`FrameError::Format`]。
pub fn parse_operators(text: &str) -> Result<OperatorSetConfig> {
    let root = toml::parse(text)?;
    toml::reject_unknown(&root, ROOT_KEYS, "operator archive")?;
    crate::meta::validate_meta(extract::<&Table>(&root, "meta"), "operator archive")?;
    let tolerances = parse_tolerances(extract::<&Table>(&root, "tolerance"))?;

    let mut ops: Vec<OperatorConfig> = table_array(&root, "operator")
        .iter()
        .map(|table| parse_operator(table))
        .collect::<Result<Vec<_>>>()?;

    // 容差按精度关联到算子：精度集合非空时仅收交集，空集合视为全精度接受；
    // 按键筛选，不依赖 HashMap 迭代序覆盖单值。
    for op in &mut ops {
        op.tolerances = if op.dtypes.is_empty() {
            tolerances.clone()
        } else {
            tolerances
                .iter()
                .filter(|(dtype, _)| op.dtypes.contains(dtype))
                .map(|(dtype, tol)| (*dtype, *tol))
                .collect()
        };
    }

    Ok(OperatorSetConfig { ops })
}

/// 读入算子档案文件；路径契约同 [`crate::std::toml::load_table`]，文件缺失返回空清单
/// （档案可选），解析错误带路径上报。
pub fn load_operators_file(path: impl AsRef<Path>) -> Result<OperatorSetConfig> {
    let Ok(contents) = std::fs::read_to_string(&path) else {
        return Ok(OperatorSetConfig::default());
    };
    parse_operators(&contents).map_err(|cause| {
        FrameError::Format(format!("operators {}: {cause}", path.as_ref().display()))
    })
}

fn parse_operator(table: &Table) -> Result<OperatorConfig> {
    let name = toml::required_str(table, "name", "operator")?;
    toml::reject_unknown(table, OPERATOR_KEYS, &format!("operator '{name}'"))?;
    let kind = extract::<String>(table, "kind").map(|raw| OpKind::from_name(&raw));
    let dtypes = toml::enum_list(table, "dtypes", &name, "dtype", DType::from_name)?;
    let requires = toml::enum_list(
        table,
        "requires",
        &name,
        "capability",
        CapabilityFlag::from_name,
    )?;
    let strategy = toml::enum_list(
        table,
        "strategy",
        &name,
        "strategy",
        KernelStrategy::from_name,
    )?;
    let layout = toml::enum_opt(table, "layout", &name, MemoryLayout::from_name)?;
    let dtype = toml::enum_opt(table, "dtype", &name, DType::from_name)?;
    let isa = toml::enum_opt(table, "isa", &name, IsaPreference::from_name)?.unwrap_or_default();
    let device =
        match extract::<String>(table, "device") {
            Some(raw) => Some(DeviceId::parse(&raw).ok_or_else(|| {
                FrameError::Format(format!("operator {name}: unknown device {raw}"))
            })?),
            None => None,
        };
    let bench = table_array(table, "bench")
        .into_iter()
        .map(parse_bench)
        .collect::<Result<Vec<_>>>()?;
    let inputs = parse_specs(table, "inputs", &name)?;
    let outputs = parse_specs(table, "outputs", &name)?;

    Ok(OperatorConfig {
        name,
        kind,
        dtypes,
        requires,
        inputs,
        outputs,
        attrs: AttrMap::from_toml(extract::<&Table>(table, "attrs")),
        policy: KernelPolicy {
            strategy,
            tile_m: extract_or(table, "tile_m", 0),
            tile_n: extract_or(table, "tile_n", 0),
            tile_k: extract_or(table, "tile_k", 0),
            threads: extract_or(table, "threads", 0),
            isa,
        },
        device,
        dtype,
        layout,
        fallback: extract_array::<String>(table, "fallback"),
        enabled: extract::<bool>(table, "enabled").unwrap_or(true),
        tolerances: HashMap::new(),
        bench,
    })
}

/// 解析张量签名槽位清单（`inputs` / `outputs` 行内表数组或嵌套表数组）；秩由 `dims` 长度派生，
/// `dims` 留空表示各轴长度不限，仅对账秩/精度/布局。
fn parse_specs(table: &Table, key: &str, owner: &str) -> Result<Vec<TensorSpec>> {
    table_array(table, key)
        .iter()
        .map(|spec| {
            toml::reject_unknown(spec, SPEC_KEYS, &format!("{owner} {key}"))?;
            let dims = extract_array::<usize>(spec, "dims");
            let dtype = toml::enum_opt(spec, "dtype", owner, DType::from_name)?;
            let layout = toml::enum_opt(spec, "layout", owner, MemoryLayout::from_name)?;
            Ok(TensorSpec {
                rank: dims.len(),
                dims,
                dtype,
                layout,
            })
        })
        .collect()
}

fn parse_bench(table: &Table) -> Result<BenchSpec> {
    toml::reject_unknown(table, BENCH_KEYS, "bench spec")?;
    Ok(BenchSpec {
        name: extract_or(table, "name", String::new()),
        m: extract_or(table, "m", 0),
        k: extract_or(table, "k", 0),
        n: extract_or(table, "n", 0),
        fill: extract_or(table, "fill", 0.0),
        sample_size: extract_or(table, "sample_size", 100),
        measure_secs: extract_or(table, "measure_secs", 5.0),
        ops: extract_or(table, "ops", 0),
        bytes: extract_or(table, "bytes", 0),
    })
}

fn parse_tolerances(table: Option<&Table>) -> Result<HashMap<DType, ToleranceSpec>> {
    let mut map = HashMap::new();
    let Some(table) = table else {
        return Ok(map);
    };
    for (name, value) in table {
        let Some(tol_table) = value.as_table() else {
            continue;
        };
        let dtype = DType::from_name(name)
            .ok_or_else(|| FrameError::Format(format!("tolerance: unknown dtype {name}")))?;
        toml::reject_unknown(tol_table, TOLERANCE_KEYS, &format!("tolerance '{name}'"))?;
        let atol = extract_or(tol_table, "atol", ToleranceSpec::default().atol);
        let rtol = extract_or(tol_table, "rtol", ToleranceSpec::default().rtol);
        map.insert(dtype, ToleranceSpec { atol, rtol });
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::{DeviceKind, IsaPreference};
    use crate::shape::MemoryLayout;
    use crate::std::toml::parse;
    use crate::train::CombineOp;
    use crate::train::LrScheduleKind;
    use crate::train::LrSchedulerConfig;
    use crate::train::OptimizerKind;

    // ── 跨档案引用完整性对账（配置契约）：随仓档案正例 + 逐规则负例 ──────────

    fn shipped_profile() -> ProfileConfig {
        ProfileConfig::load_shipped().expect("shipped archives load")
    }

    crate::rstest!(shipped_archives_reconcile, [] {
        // 随仓六档案引用完整性自洽：内核绑定 / 驱动 / 固件全部落在已登记算子 / 栈内。
        shipped_profile().reconcile().expect("shipped archives reconcile");
    });

    crate::rstest!(kernel_unknown_kind_rejected, [] {
        let mut profile = shipped_profile();
        let mut kernel = profile.kernels.kernels[0].clone();
        kernel.name = "ref-bogus".into();
        kernel.kind = OpKind::from_name("totally_unknown_op");
        kernel.fallback = false;
        profile.kernels.kernels.push(kernel);
        assert!(profile.reconcile().is_err());
    });

    crate::rstest!(kernel_unregistered_backend_rejected, [] {
        let mut profile = shipped_profile();
        profile.kernels.kernels[0].backend = "bogus_backend".into();
        assert!(profile.reconcile().is_err());
    });

    crate::rstest!(kernel_dtype_out_of_scope_rejected, [] {
        let mut profile = shipped_profile();
        // ref-matmul 绑定 matmul（允许 f32/f16/bf16）；f64 越界。
        profile.kernels.kernels[0].dtypes = vec![DType::F64];
        assert!(profile.reconcile().is_err());
    });

    crate::rstest!(kernel_strategy_out_of_chain_rejected, [] {
        let mut profile = shipped_profile();
        // ref-add 绑定 add（偏好链 reference/vectorized）；vendor 越界。
        let idx = profile.kernels.kernels.iter().position(|k| k.name == "ref-add").expect("ref-add");
        profile.kernels.kernels[idx].strategy = KernelStrategy::Vendor;
        assert!(profile.reconcile().is_err());
    });

    crate::rstest!(driver_unregistered_framework_rejected, [] {
        let mut profile = shipped_profile();
        profile.drivers.drivers[0].name = "bogus_stack".into();
        assert!(profile.reconcile().is_err());
    });

    crate::rstest!(driver_binding_link_mismatch_rejected, [] {
        let mut profile = shipped_profile();
        // cuda 链接模式 dynamic-loading；objc2-metal 族要求 system-framework，不一致。
        let idx = profile.drivers.drivers.iter().position(|d| d.name == "cuda").expect("cuda driver");
        profile.drivers.drivers[idx].binding = DriverBinding::Objc2Metal;
        assert!(profile.reconcile().is_err());
    });

    crate::rstest!(firmware_unregistered_framework_rejected, [] {
        let mut profile = shipped_profile();
        profile.firmwares.firmwares[0].name = "bogus_stack".into();
        assert!(profile.reconcile().is_err());
    });

    fn sample_bench(sample_size: usize, measure_secs: f32) -> BenchSpec {
        BenchSpec {
            name: "bench".into(),
            m: 1,
            k: 1,
            n: 1,
            fill: 0.0,
            sample_size,
            measure_secs,
            ops: 1,
            bytes: 1,
        }
    }

    crate::rstest!(profile_defaults_valid, [] {
        let profile = ProfileConfig::default();
        profile.resolve().expect("default profile must validate");
    });

    crate::rstest!(quant_storage_mismatch_rejected, [] {
        let profile = ProfileConfig {
            quant: QuantConfig {
                scheme: QuantScheme::Int8PerTensor,
                ..Default::default()
            },
            precision: PrecisionConfig {
                storage: DType::F32,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(profile.resolve().is_err());
    });

    crate::rstest!(operator_fallback_chain, [] {
        let set = OperatorSetConfig {
            ops: vec![
                OperatorConfig {
                    name: "moe_route_v2".into(),
                    dtypes: vec![DType::F32],
                    fallback: vec!["route_topk".into()],
                    enabled: true,
                    ..Default::default()
                },
                OperatorConfig {
                    name: "route_topk".into(),
                    kind: Some(OpKind::RouteTopK),
                    enabled: true,
                    ..Default::default()
                },
            ],
        };
        set.validate().expect("fallback chain resolves");
    });

    crate::rstest!(operator_fallback_unknown_rejected, [] {
        let set = OperatorSetConfig {
            ops: vec![OperatorConfig {
                name: "ghost".into(),
                fallback: vec!["no_such_op".into()],
                enabled: true,
                ..Default::default()
            }],
        };
        assert!(set.validate().is_err());
    });

    crate::rstest!(shipped_device_archive_loads, [] {
        let profile = ProfileConfig::load_shipped()
            .expect("shipped device.toml loads and validates");
        let models: Vec<&str> = profile.archive.devices.iter().map(|d| d.model.as_str()).collect();
        assert!(models.contains(&"Intel Core / Xeon"));
        assert!(models.contains(&"AMD Ryzen / EPYC"));
        assert!(models.contains(&"Arm Cortex / Neoverse"));
        assert!(models.contains(&"Apple M5 Pro CPU"));
        assert!(models.contains(&"Apple Neural Engine"));
        assert!(models.contains(&"NVIDIA RTX A3000 12GB Laptop GPU"));
        assert!(models.contains(&"Tesla V100-SXM2-32GB"));
        assert!(models.contains(&"Tesla V100-PCIE-32GB"));
        assert!(models.contains(&"NVIDIA A800-SXM4-80GB"));
        assert!(models.contains(&"NVIDIA GeForce RTX 3080 Ti"));
        assert!(models.contains(&"Intel(R) UHD Graphics 750"));
        assert!(models.contains(&"Ascend 910B"));
        assert!(models.contains(&"Dimensity 9300 APU"));
        assert!(models.contains(&"Hygon DCU3"));
        assert_eq!(profile.archive.devices.len(), 27);
        let t600 = profile.archive.devices.iter().find(|d| d.model == "T600").unwrap();
        assert_eq!(t600.optimal_framework, Some("cuda".to_string()));
        assert_eq!(t600.optimal_isa, Some(IsaPreference::Vendor));
        // 五机实卡画像逐条对账：型号取各机 cudaGetDeviceProperties.name / vulkaninfo deviceName
        // 逐字实测（2026-12-04，win / bjb1 / nmb2 / v100），须与运行时探测输出一致才能精匹配。
        // (厂商, 型号, 架构, 显存 MiB, SM/EU 数, 含 BF16, 支持栈, 最优栈)
        type Card<'a> = (
            &'a str,
            &'a str,
            &'a str,
            Option<u64>,
            u32,
            bool,
            &'a [&'a str],
            &'a str,
        );
        let real_cards: [Card<'_>; 5] = [
            (
                "nvidia",
                "NVIDIA RTX A3000 12GB Laptop GPU",
                "sm86",
                Some(12288),
                32,
                true,
                &["cuda"],
                "cuda",
            ),
            (
                "intel",
                "Intel(R) UHD Graphics 750",
                "gen12",
                None,
                32,
                false,
                &["sycl", "opencl", "vulkan"],
                "sycl",
            ),
            ("nvidia", "Tesla V100-PCIE-32GB", "sm70", Some(32768), 80, false, &["cuda"], "cuda"),
            ("nvidia", "NVIDIA A800-SXM4-80GB", "sm80", Some(81920), 108, true, &["cuda"], "cuda"),
            (
                "nvidia",
                "NVIDIA GeForce RTX 3080 Ti",
                "sm86",
                Some(12288),
                80,
                true,
                &["cuda"],
                "cuda",
            ),
        ];
        for (vendor, model, arch, memory_mb, units, bf16, frameworks, optimal) in real_cards {
            let entry = profile
                .archive
                .device(DeviceKind::Gpu, vendor, model)
                .unwrap_or_else(|| panic!("shipped device.toml lacks {model}"));
            assert_eq!(entry.arch.as_deref(), Some(arch), "{model} arch");
            assert_eq!(entry.memory_mb, memory_mb, "{model} memory_mb");
            assert_eq!(entry.compute_units, Some(units), "{model} compute_units");
            assert_eq!(entry.dtypes.contains(&DType::BF16), bf16, "{model} bf16");
            assert_eq!(entry.accelerator.is_some(), vendor == "nvidia", "{model} accelerator");
            let listed: Vec<&str> = entry.frameworks.iter().map(String::as_str).collect();
            assert_eq!(listed, frameworks, "{model} frameworks");
            assert_eq!(entry.optimal_framework.as_deref(), Some(optimal), "{model} optimal");
        }
        let v100 = profile
            .archive
            .devices
            .iter()
            .find(|d| d.model == "Tesla V100-SXM2-32GB")
            .unwrap();
        assert_eq!(v100.arch.as_deref(), Some("sm70"));
        assert_eq!(v100.memory_mb, Some(32768));
        assert_eq!(v100.compute_units, Some(80));
        assert!(!v100.dtypes.contains(&DType::BF16));
        let s4000 = profile
            .archive
            .devices
            .iter()
            .find(|d| d.model == "MTT S4000")
            .unwrap();
        assert_eq!(s4000.vendor, "mthreads");
        assert_eq!(s4000.arch.as_deref(), Some("mu2"));
        assert_eq!(s4000.memory_mb, Some(49152));
        assert_eq!(s4000.compute_units, Some(56));
        assert!(s4000.dtypes.contains(&DType::BF16));
        let ane = profile
            .archive
            .devices
            .iter()
            .find(|d| d.model == "Apple Neural Engine")
            .unwrap();
        assert_eq!(ane.accelerator, Some("ane".to_string()));
    });

    crate::rstest!(shipped_operator_loader_loads, [] {
        let profile = ProfileConfig::load_shipped()
            .expect("shipped device + operator archives load and validate");
        assert_eq!(profile.operators.ops.len(), 36);

        let matmul = profile.operators.get("matmul").expect("matmul present");
        assert!(matmul.enabled);
        assert_eq!(
            matmul.policy.strategy,
            vec![KernelStrategy::Reference, KernelStrategy::Blas, KernelStrategy::Vendor]
        );
        assert_eq!(matmul.bench.len(), 1);

        let gemv = profile.operators.get("gemv").expect("gemv present");
        assert_eq!(gemv.fallback, vec!["matmul"]);
        let attention = profile.operators.get("attention").expect("attention present");
        assert_eq!(attention.fallback, vec!["matmul"]);

        let rms = profile.operators.get("rms_norm").expect("rms_norm present");
        assert_eq!(rms.attrs.f32("eps"), Some(1e-5));
        assert_eq!(gemv.bench.len(), 1);
        assert_eq!(attention.bench.len(), 1);

        let ops_path = archive_paths().operators.clone();
        let text = std::fs::read_to_string(ops_path).expect("ops file reads");
        let set = parse_operators(&text).expect("shipped archive parses");
        assert_eq!(set.ops.len(), profile.operators.ops.len());
        for original in &profile.operators.ops {
            let restored = set.get(&original.name).expect("name present in archive");
            assert_eq!(restored.bench.len(), original.bench.len());
        }
    });

    crate::rstest!(dtype_preference_filter, [] {
        let op = OperatorConfig {
            name: "qmatmul".into(),
            dtypes: vec![DType::F32, DType::I32],
            enabled: true,
            ..Default::default()
        };
        assert!(op
            .eligibility()
            .matches(DType::F32, MemoryLayout::RowMajor, &[], None));
        assert!(!op
            .eligibility()
            .matches(DType::F16, MemoryLayout::RowMajor, &[], None));
    });

    crate::rstest!(compress_empty_table_falls_back_to_default, [] {
        let table: Table = parse("").expect("empty table valid");
        let cfg = parse_compress(&table).expect("default compress config parses");
        assert_eq!(cfg, CodecConfig::default());
    });

    crate::rstest!(compress_section_fields_override_defaults, [] {
        let table: Table = parse(
            "[compress]\nchecksum = false\n[compress.parallel]\nenabled = false\nblock_size = 2048\nmin_parallel = 8192\nmax_workers = 3\n",
        )
        .expect("toml valid");
        let cfg = parse_compress(&table).expect("override parses");
        assert!(!cfg.frame().checksum());
        let parallel = cfg.parallel();
        assert!(!parallel.enabled());
        assert_eq!(parallel.block_size(), 2048);
        assert_eq!(parallel.min_parallel(), 8192);
        assert_eq!(parallel.max_workers(), 3);
    });

    crate::rstest!(compress_rejects_unknown_section_key, [] {
        let table: Table = parse("[compress]\nbogus = 1").expect("toml valid");
        assert!(parse_compress(&table).is_err());
    });

    crate::rstest!(compress_rejects_invalid_parallel_boundary, [] {
        let table: Table = parse("[compress.parallel]\nblock_size = 0").expect("toml valid");
        assert!(parse_compress(&table).is_err());
    });

    crate::rstest!(shipped_compress_archive_loads_defaults, [] {
        let profile = ProfileConfig::load_shipped().expect("shipped profile loads");
        assert!(profile.compress.frame().checksum());
        let parallel = profile.compress.parallel();
        assert!(parallel.enabled());
        assert_eq!(parallel.block_size(), 64 * 1024);
        assert_eq!(parallel.min_parallel(), 256 * 1024);
        assert_eq!(parallel.max_workers(), 0);
    });

    crate::rstest!(engine_default_valid, [] {
        EngineConfig::default().validate().expect("default engine valid");
    });

    crate::rstest!(engine_archive_parses_top_level_fields, [] {
        // 独立 `engine.toml` 顶层直写，不包 `[engine]` 段。
        let table: Table = parse(
            "max_batch_size = 16\nmax_seq_len = 2048\nblock_size = 32\ngpu_memory_utilization = 0.75\ntoken_budget = 4096\n",
        )
        .expect("toml valid");
        let cfg = parse_engine(&table).expect("top-level engine parses");
        assert_eq!(cfg.max_batch_size, 16);
        assert_eq!(cfg.max_seq_len, 2048);
        assert_eq!(cfg.block_size, 32);
        assert_eq!(cfg.gpu_memory_utilization, 0.75);
        assert_eq!(cfg.token_budget, 4096);
        assert!(cfg.memory_bytes.is_none());
    });

    crate::rstest!(shipped_engine_archive_loads_baseline, [] {
        let profile = ProfileConfig::load_shipped().expect("shipped profile loads");
        let engine = &profile.engine;
        assert_eq!(engine.max_batch_size, 32);
        assert_eq!(engine.max_seq_len, 4096);
        assert_eq!(engine.block_size, 16);
        assert_eq!(engine.gpu_memory_utilization, 0.9);
        assert_eq!(engine.token_budget, 8192);
    });

    crate::rstest!(engine_rejects_zero_utilization, [] {
        let cfg = EngineConfig {
            gpu_memory_utilization: 0.0,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
        // NaN 不落在 (0,1] 内，同样拒绝。
        let nan = EngineConfig {
            gpu_memory_utilization: f32::NAN,
            ..Default::default()
        };
        assert!(nan.validate().is_err());
    });

    crate::rstest!(engine_rejects_zero_memory_bytes, [] {
        let cfg = EngineConfig {
            memory_bytes: Some(0),
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(engine_rejects_seq_smaller_than_block, [] {
        let cfg = EngineConfig {
            max_seq_len: 8,
            block_size: 16,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(precision_default_valid, [] {
        PrecisionConfig::default()
            .validate()
            .expect("default precision valid");
    });

    crate::rstest!(precision_rejects_non_float_compute, [] {
        let cfg = PrecisionConfig {
            compute: DType::I32,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(precision_rejects_bool_storage, [] {
        let cfg = PrecisionConfig {
            storage: DType::Bool,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(precision_rejects_int_kv, [] {
        let cfg = PrecisionConfig {
            kv_cache: DType::I8,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(quant_groupwise_requires_group_size, [] {
        let cfg = QuantConfig {
            scheme: QuantScheme::GroupWiseQ4,
            group_size: 0,
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(quant_groupwise_with_size_valid, [] {
        let cfg = QuantConfig {
            scheme: QuantScheme::GroupWiseQ6,
            group_size: 64,
        };
        cfg.validate().expect("groupwise with size valid");
    });

    crate::rstest!(quant_storage_family_match, [] {
        let int8 = QuantConfig {
            scheme: QuantScheme::Int8PerChannel,
            group_size: 0,
        };
        assert!(int8.storage_matches(DType::I8));
        assert!(!int8.storage_matches(DType::F32));

        let q4 = QuantConfig {
            scheme: QuantScheme::GroupWiseQ4,
            group_size: 64,
        };
        assert!(q4.storage_matches(DType::Q4_K));

        let none = QuantConfig::default();
        assert!(none.storage_matches(DType::F32));
    });

    crate::rstest!(strategy_name_roundtrip, [] {
        for v in [
            KernelStrategy::Reference,
            KernelStrategy::Vectorized,
            KernelStrategy::Blas,
            KernelStrategy::Vendor,
        ] {
            assert_eq!(KernelStrategy::from_name(v.as_str()), Some(v));
        }
    });

    crate::rstest!(bench_rejects_zero_sample_size, [] {
        assert!(sample_bench(0, 5.0).validate().is_err());
    });

    crate::rstest!(bench_rejects_nonpositive_duration, [] {
        assert!(sample_bench(100, 0.0).validate().is_err());
        assert!(sample_bench(100, f32::NAN).validate().is_err());
    });

    crate::rstest!(bench_valid_sample, [] {
        sample_bench(100, 5.0).validate().expect("bench valid");
    });

    crate::rstest!(eligibility_dtype_filter, [] {
        let e = KernelEligibility {
            dtypes: vec![DType::F32],
            ..Default::default()
        };
        assert!(e.matches(DType::F32, MemoryLayout::RowMajor, &[2, 3], None));
        assert!(!e.matches(DType::F16, MemoryLayout::RowMajor, &[2, 3], None));
        assert_eq!(
            e.explain(DType::F16, MemoryLayout::RowMajor, &[2, 3], None),
            Some("dtype")
        );
    });

    crate::rstest!(eligibility_layout_and_shape, [] {
        let e = KernelEligibility {
            layouts: vec![MemoryLayout::ColMajor],
            min_shape: vec![4, 4],
            ..Default::default()
        };
        assert!(e.matches(DType::F32, MemoryLayout::ColMajor, &[8, 8], None));
        assert!(!e.matches(DType::F32, MemoryLayout::RowMajor, &[8, 8], None));
        assert_eq!(
            e.explain(DType::F32, MemoryLayout::RowMajor, &[8, 8], None),
            Some("layout")
        );
        assert!(!e.matches(DType::F32, MemoryLayout::ColMajor, &[2, 8], None));
        assert_eq!(
            e.explain(DType::F32, MemoryLayout::ColMajor, &[2, 8], None),
            Some("shape")
        );
    });

    crate::rstest!(eligibility_capability_gate, [] {
        let e = KernelEligibility {
            capability: vec![CapabilityFlag::TensorCore],
            ..Default::default()
        };
        let with_tc = crate::capability::Capability::default()
            .with(CapabilityFlag::TensorCore);
        let bare = crate::capability::Capability::default();
        assert!(e.matches(DType::F32, MemoryLayout::RowMajor, &[], Some(&with_tc)));
        assert!(!e.matches(DType::F32, MemoryLayout::RowMajor, &[], Some(&bare)));
        assert!(!e.matches(DType::F32, MemoryLayout::RowMajor, &[], None));
        assert_eq!(
            e.explain(DType::F32, MemoryLayout::RowMajor, &[], Some(&bare)),
            Some("capability")
        );
        assert_eq!(
            e.explain(DType::F32, MemoryLayout::RowMajor, &[], None),
            Some("capability")
        );
    });

    crate::rstest!(eligibility_empty_relaxes_all, [] {
        let e = KernelEligibility::default();
        assert!(e.matches(DType::I8, MemoryLayout::ColMajor, &[], None));
        assert!(e
            .explain(DType::I8, MemoryLayout::ColMajor, &[], None)
            .is_none());
    });

    crate::rstest!(rejects_signature_dtype_out_of_scope, [] {
        let set = OperatorSetConfig {
            ops: vec![OperatorConfig {
                name: "x".into(),
                dtypes: vec![DType::F32],
                inputs: vec![TensorSpec {
                    rank: 2,
                    dims: vec![2, 2],
                    dtype: Some(DType::F16),
                    layout: None,
                }],
                ..Default::default()
            }],
        };
        assert!(set.validate().is_err());
    });

    crate::rstest!(rejects_tolerance_dtype_out_of_scope, [] {
        let mut tolerances = HashMap::new();
        tolerances.insert(DType::I8, ToleranceSpec::default());
        let set = OperatorSetConfig {
            ops: vec![OperatorConfig {
                name: "x".into(),
                dtypes: vec![DType::F32],
                tolerances,
                ..Default::default()
            }],
        };
        assert!(set.validate().is_err());
    });

    crate::rstest!(overlay_merge_field_rules, [] {
        let base = OperatorConfig {
            name: "a".into(),
            dtypes: vec![DType::F32],
            dtype: None,
            fallback: vec!["old".into()],
            bench: vec![sample_bench(100, 5.0)],
            ..Default::default()
        };
        let overlay = OperatorConfig {
            name: "a".into(),
            dtypes: vec![DType::F16],
            dtype: Some(DType::F32),
            fallback: Vec::new(),
            bench: Vec::new(),
            ..Default::default()
        };
        let set = OperatorSetConfig::merge(
            &OperatorSetConfig { ops: vec![base] },
            &OperatorSetConfig { ops: vec![overlay] },
        );
        let a = set.get("a").expect("merged present");
        assert_eq!(a.dtypes, vec![DType::F16]);
        assert_eq!(a.fallback, vec!["old"]);
        assert_eq!(a.bench.len(), 1);
        assert_eq!(a.dtype, Some(DType::F32));

        let fresh = OperatorConfig {
            name: "b".into(),
            enabled: true,
            ..Default::default()
        };
        let merged = OperatorSetConfig::merge(
            &set,
            &OperatorSetConfig { ops: vec![fresh] },
        );
        assert_eq!(merged.ops.len(), 2);
    });

    const SAMPLE: &str = r#"
[tolerance.f32]
atol = 1e-5
rtol = 1e-5

[[operator]]
name = "matmul"
kind = "matmul"
dtypes = ["f32", "i32"]
requires = ["tensor_core"]
enabled = true
strategy = ["reference", "blas"]
tile_m = 32
tile_n = 32
tile_k = 32
threads = 4
isa = "avx2"
inputs = [
    { dims = [2, 2], dtype = "f32" },
    { dims = [2, 2], dtype = "f32" },
]
outputs = [{ dims = [2, 2], dtype = "f32" }]

[operator.attrs]
eps = 1e-5
heads = 8

[[operator.bench]]
name = "square_256"
m = 256
k = 256
n = 256
fill = 0.0
sample_size = 100
measure_secs = 5.0
ops = 16777216
bytes = 786432

[[operator]]
name = "moe_route_v2"
fallback = ["matmul"]
dtype = "f32"
layout = "row_major"
"#;

    crate::rstest!(archive_parse_operators, [] {
        let set = parse_operators(SAMPLE).expect("sample archive parses");
        assert_eq!(set.ops.len(), 2);
        let matmul = set.get("matmul").expect("matmul present");
        assert_eq!(matmul.dtypes, vec![DType::F32, DType::I32]);
        assert_eq!(
            matmul.policy.strategy,
            vec![KernelStrategy::Reference, KernelStrategy::Blas]
        );
        assert_eq!(matmul.policy.tile_m, 32);
        assert_eq!(matmul.requires, vec![CapabilityFlag::TensorCore]);
        assert_eq!(matmul.policy.isa, IsaPreference::Avx2);
        assert_eq!(matmul.attrs.f32("eps"), Some(1e-5));
        assert_eq!(matmul.attrs.i64("heads"), Some(8));
        assert_eq!(matmul.inputs.len(), 2);
        assert_eq!(matmul.inputs[0].rank, 2);
        assert_eq!(matmul.inputs[0].dims, vec![2, 2]);
        assert_eq!(matmul.inputs[0].dtype, Some(DType::F32));
        assert_eq!(matmul.outputs.len(), 1);
        assert_eq!(matmul.outputs[0].dims, vec![2, 2]);
        assert!(matmul.tolerances.contains_key(&DType::F32));
        assert_eq!(matmul.bench.len(), 1);

        let route = set.get("moe_route_v2").expect("route present");
        assert_eq!(route.fallback, vec!["matmul"]);
        assert_eq!(route.layout, Some(MemoryLayout::RowMajor));
    });

    crate::rstest!(archive_rejects_unknown_dtype, [] {
        let bad = r#"[[operator]]
name = "x"
dtypes = ["f99"]
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_capability, [] {
        let bad = r#"[[operator]]
name = "x"
requires = ["tensor_turbo"]
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_operator_key, [] {
        let bad = r#"[[operator]]
name = "x"
typo_field = 1
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_bench_key, [] {
        let bad = r#"[[operator]]
name = "x"
[[operator.bench]]
name = "b"
duration = 5.0
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_spec_key, [] {
        let bad = r#"[[operator]]
name = "x"
inputs = [{ dims = [2, 2], shape = "row" }]
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_tolerance_key, [] {
        let bad = r#"
[tolerance.f32]
abstol = 1e-5
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_root_key, [] {
        let bad = r#"
unknown_section = 1
[[operator]]
name = "x"
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(profile_layer_parses_section_fields, [] {
        let table: Table = parse(
            "[engine]\nmax_batch_size = 16\n[precision]\ncompute = \"bf16\"\nstorage = \"bf16\"\n[quant]\nscheme = \"groupwise_q4\"\ngroup_size = 64\n[parallel]\ntensor_world = 2\n",
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        assert_eq!(base.engine.max_batch_size, 16);
        assert_eq!(base.precision.compute, DType::BF16);
        assert_eq!(base.precision.storage, DType::BF16);
        assert_eq!(base.quant.scheme, QuantScheme::GroupWiseQ4);
        assert_eq!(base.quant.group_size, 64);
        assert_eq!(base.parallel.tensor_world, 2);
    });

    crate::rstest!(parallel_layer_parses_six_coordinate_fields, [] {
        let table: Table = parse(
            "[parallel]\ndata_rank = 1\ndata_world = 4\ntensor_rank = 2\ntensor_world = 3\npipeline_stage = 0\npipeline_world = 2\n",
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        let parallel = &base.parallel;
        assert_eq!(parallel.data_rank, 1);
        assert_eq!(parallel.data_world, 4);
        assert_eq!(parallel.tensor_rank, 2);
        assert_eq!(parallel.tensor_world, 3);
        assert_eq!(parallel.pipeline_stage, 0);
        assert_eq!(parallel.pipeline_world, 2);
        parallel
            .validate()
            .expect("parsed coordinates inside range");
    });

    crate::rstest!(profile_layer_missing_section_keeps_base, [] {
        let table: Table = parse("[engine]\nblock_size = 32\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        assert_eq!(base.engine.block_size, 32);
        assert_eq!(base.precision, PrecisionConfig::default());
        assert_eq!(base.quant, QuantConfig::default());
    });

    crate::rstest!(train_layer_parses_loss_config, [] {
        let table: Table = parse(
            "[train.loss]\nkind = \"cross_entropy\"\nreduction = \"sum\"\nweight = 0.5\n",
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        let loss = &base.train.loss;
        assert_eq!(loss.kind.as_str(), "cross_entropy");
        assert_eq!(loss.reduction.as_str(), "sum");
        assert_eq!(loss.weight, 0.5);
        loss.validate().expect("parsed loss inside range");
    });

    crate::rstest!(train_layer_rejects_unknown_loss_kind, [] {
        let table: Table = parse("[train.loss]\nkind = \"bogus\"\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        assert!(apply_profile_layer(&mut base, &table, "test layer").is_err());
    });

    crate::rstest!(train_layer_parses_loss_set, [] {
        let table: Table = parse(
            "[train.losses]\nreduction = \"sum\"\n[[train.losses.items]]\nkind = \"kl_div\"\ntemperature = 2.0\nweight = 0.25\n",
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        let set = base.train.set.expect("loss set present");
        assert_eq!(set.reduction.as_str(), "sum");
        assert_eq!(set.items.len(), 1);
        assert_eq!(set.items[0].kind.as_str(), "kl_div");
        assert_eq!(set.items[0].temperature, Some(2.0));
        set.validate().expect("set inside range");
    });

    crate::rstest!(train_layer_parses_optimizer, [] {
        let table: Table = parse(
            "[train.optimizer]\nkind = \"sgd\"\nlr = 0.01\nmomentum = 0.9\nnesterov = true\n",
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        let opt = &base.train.optimizer;
        assert_eq!(opt.kind(), OptimizerKind::Sgd);
        match opt {
            OptimizerConfig::Sgd(sgd) => {
                assert_eq!(sgd.lr, 0.01);
                assert_eq!(sgd.momentum, 0.9);
                assert!(sgd.nesterov);
            }
            OptimizerConfig::AdamW(_) => panic!("expected sgd optimizer"),
        }
        opt.validate().expect("optimizer inside range");
    });

    crate::rstest!(train_layer_rejects_unknown_optimizer_kind, [] {
        let table: Table = parse("[train.optimizer]\nkind = \"bogus\"\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        assert!(apply_profile_layer(&mut base, &table, "test layer").is_err());
    });

    crate::rstest!(train_layer_parses_scheduler, [] {
        let table: Table = parse(
            "[train.scheduler]\nkind = \"linear\"\nstart = 0.0\nend = 1.0\ntotal = 100\n",
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        let Some(scheduler) = &base.train.scheduler else {
            panic!("scheduler present");
        };
        assert_eq!(scheduler.kind(), LrScheduleKind::Linear);
        scheduler.validate().expect("scheduler inside range");
    });

    crate::rstest!(train_layer_parses_metrics, [] {
        let table: Table = parse("[train.metrics]\ntop_k = 5\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        assert_eq!(base.train.metrics.top_k, 5);
        base.train.metrics.validate().expect("metrics inside range");
        // 缺段回退默认（top_k = 1）。
        let mut base = ProfileConfig::default();
        let table: Table = parse("[train.optimizer]\nkind = \"sgd\"\n").expect("toml valid");
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        assert_eq!(base.train.metrics.top_k, 1);
        // 未知键照旧拒绝。
        let table: Table = parse("[train.metrics]\nk = 5\n").expect("toml valid");
        assert!(apply_profile_layer(&mut base, &table, "test layer").is_err());
    });

    crate::rstest!(train_layer_parses_param_groups, [] {
        let table: Table = parse(
            "[[train.param_groups]]\nnames = [\"w\"]\nlr_mult = 0.5\nweight_decay = 0.0\n",
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        assert_eq!(base.train.param_groups.len(), 1);
        assert_eq!(base.train.param_groups[0].names, vec!["w"]);
        assert_eq!(base.train.param_groups[0].lr_mult, Some(0.5));
        base.train.validate().expect("groups inside range");
        // 缺 names 拒绝。
        let table: Table =
            parse("[[train.param_groups]]\nlr_mult = 0.5\n").expect("toml valid");
        assert!(apply_profile_layer(&mut base, &table, "test layer").is_err());
    });

    crate::rstest!(train_layer_parses_composed_scheduler, [] {
        let table: Table = parse(
            r#"
[train.scheduler]
op = "mean"
[[train.scheduler.children]]
kind = "warmup"
steps = 2
[[train.scheduler.children]]
kind = "constant"
"#,
        )
        .expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &table, "test layer").expect("layer applies");
        let Some(scheduler) = &base.train.scheduler else {
            panic!("scheduler present");
        };
        assert_eq!(scheduler.kind(), LrScheduleKind::Composed);
        match scheduler {
            LrSchedulerConfig::Composed { inner, op } => {
                assert_eq!(inner.len(), 2);
                assert_eq!(*op, CombineOp::Mean);
            }
            other => panic!("expected composed, got {other:?}"),
        }
        scheduler.validate().expect("scheduler inside range");
    });

    crate::rstest!(profile_layer_rejects_unknown_section, [] {
        let table: Table = parse("[bogus]\nx = 1\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        assert!(apply_profile_layer(&mut base, &table, "test layer").is_err());
    });

    crate::rstest!(profile_layer_rejects_unknown_key, [] {
        let table: Table = parse("[engine]\nslots = 8\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        assert!(apply_profile_layer(&mut base, &table, "test layer").is_err());
    });

    crate::rstest!(llm_archive_foreign_sections_kept_out_of_profile, [] {
        let table: Table = parse("[serve]\nport = 8081\n\n[tokenizer]\neos = 3\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &profile_sections(&table), "llm archive")
            .expect("foreign sections tolerated");
        let typo: Table = parse("[serv]\nport = 8081\n").expect("toml valid");
        assert!(apply_profile_layer(&mut base, &profile_sections(&typo), "llm archive").is_err());
    });

    crate::rstest!(llm_archive_foreign_sections_do_not_break_assembly, [] {
        let mut paths = archive_paths().clone();
        let dir = std::env::temp_dir().join(format!("llm-profile-foreign-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        paths.llm = dir.join("llm.toml");
        std::fs::write(&paths.llm, "[serve]\nport = 8081\n\n[tokenizer]\neos = 3\n")
            .expect("user archive");
        let profile = ProfileConfig::load_device_file(&paths);
        let _ = std::fs::remove_dir_all(&dir);
        profile.expect("foreign sections do not break profile assembly");
    });

    crate::rstest!(profile_layer_rejects_unknown_quant_scheme, [] {
        let table: Table = parse("[quant]\nscheme = \"no_such_scheme\"\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        assert!(apply_profile_layer(&mut base, &table, "test layer").is_err());
    });

    crate::rstest!(profile_llm_layer_wins_over_profile_layer, [] {
        let profile_layer =
            parse("[engine]\nmax_batch_size = 8\n[precision]\ncompute = \"f16\"\n").expect("toml valid");
        let llm_layer = parse("[engine]\nmax_batch_size = 4\n").expect("toml valid");
        let mut base = ProfileConfig::default();
        apply_profile_layer(&mut base, &profile_layer, "profile").expect("profile applies");
        apply_profile_layer(&mut base, &llm_layer, "llm").expect("llm applies");
        assert_eq!(base.engine.max_batch_size, 4);
        assert_eq!(base.precision.compute, DType::F16);
    });

    crate::rstest!(quant_scheme_name_roundtrip, [] {
        for scheme in [
            QuantScheme::None,
            QuantScheme::Int8PerTensor,
            QuantScheme::Int8PerChannel,
            QuantScheme::GroupWiseQ4,
            QuantScheme::GroupWiseQ6,
            QuantScheme::Fp8E4M3,
            QuantScheme::Fp8E5M2,
        ] {
            assert_eq!(QuantScheme::from_name(scheme.as_str()), Some(scheme));
        }
        assert!(QuantScheme::from_name("fp16").is_none());
    });

    crate::rstest!(shipped_profile_archive_loads_baseline, [] {
        let profile = ProfileConfig::load_shipped().expect("profile archives load");
        assert_eq!(profile.engine.max_batch_size, 32);
        assert_eq!(profile.engine.block_size, 16);
        assert_eq!(profile.precision.compute, DType::F32);
        assert_eq!(profile.precision.storage, DType::F32);
        assert_eq!(profile.quant.scheme, QuantScheme::None);
        profile.resolve().expect("baseline profile validates");
    });

    // 基线档案与代码 `Default` 兜底层必须一致：任一侧改值不同步即在此失败，
    // 防止三层装载（Default → 基线 → 覆写）出现静默漂移。
    crate::rstest!(shipped_baseline_matches_code_default, [] {
        let profile = ProfileConfig::load_shipped().expect("profile archives load");
        let default = ProfileConfig::default();
        assert_eq!(profile.engine, default.engine);
        assert_eq!(profile.precision, default.precision);
        assert_eq!(profile.parallel, default.parallel);
        assert_eq!(profile.quant, default.quant);
    });

    crate::rstest!(tolerance_baseline_graded_by_quant_and_fp8, [] {
        // 量化族走块尺度宽限基线，FP8 独立档；未登记精度不回落到 f32 收紧值。
        for q in [DType::Q8_0, DType::Q4_0, DType::Q5_K, DType::Q8_K] {
            let t = ToleranceSpec::for_dtype(q);
            assert!(t.atol > 1e-3 && t.rtol > 1e-6, "{q:?} quant baseline");
        }
        let f8 = ToleranceSpec::for_dtype(DType::F8E4M3);
        assert!(f8.atol >= 1e-2);
    });

    crate::rstest!(shipped_profile_matmul_carries_quant_tolerance, [] {
        let profile = ProfileConfig::load_shipped().expect("profile archives load");
        let matmul = profile.operators.get("matmul").expect("matmul profile");
        let q8 = matmul
            .tolerances
            .get(&DType::Q8_0)
            .expect("q8_0 tolerance registered");
        assert!(q8.atol > 0.0);
    });

    // ── 三维并行坐标：维度判定 + rank/world 越界校验 ──────────────────────────

    crate::rstest!(parallel_default_single_node_valid, [] {
        let cfg = ParallelConfig::default();
        assert!(!cfg.is_data_parallel());
        assert!(!cfg.is_tensor_parallel());
        assert!(!cfg.is_pipeline_parallel());
        cfg.validate().expect("single-node defaults validate");
    });

    crate::rstest!(parallel_flags_by_world_size, [] {
        let data = ParallelConfig {
            data_world: 2,
            ..Default::default()
        };
        assert!(data.is_data_parallel());
        assert!(!data.is_tensor_parallel());
        assert!(!data.is_pipeline_parallel());

        let tensor = ParallelConfig {
            tensor_world: 2,
            ..Default::default()
        };
        assert!(tensor.is_tensor_parallel());
        assert!(!tensor.is_data_parallel());

        let pipeline = ParallelConfig {
            pipeline_world: 2,
            ..Default::default()
        };
        assert!(pipeline.is_pipeline_parallel());
        assert!(!pipeline.is_tensor_parallel());
    });

    crate::rstest!(parallel_rank_below_world_valid, [] {
        let cfg = ParallelConfig {
            data_rank: 1,
            data_world: 4,
            tensor_rank: 2,
            tensor_world: 3,
            pipeline_stage: 0,
            pipeline_world: 2,
        };
        cfg.validate().expect("ranks inside world bounds validate");
    });

    crate::rstest!(parallel_zero_world_tolerates_zero_rank, [] {
        // world=0（未启用该维度）时按 max(1) 兜底，rank=0 不判越界。
        let cfg = ParallelConfig::default();
        cfg.validate().expect("zero world with zero rank validates");
    });

    crate::rstest!(parallel_data_rank_out_of_range_rejected, [] {
        let cfg = ParallelConfig {
            data_rank: 2,
            data_world: 2,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(parallel_tensor_rank_out_of_range_rejected, [] {
        let cfg = ParallelConfig {
            tensor_rank: 1,
            tensor_world: 1,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(parallel_pipeline_stage_out_of_range_rejected, [] {
        let cfg = ParallelConfig {
            pipeline_stage: 3,
            pipeline_world: 3,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    // ── 容差表双向校验（宪法 T3/Q4）：`.cargo/tolerances.toml` 各档 == `for_dtype` 代码默认 ──

    fn load_tolerance_table() -> crate::std::toml::Table {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".cargo/tolerances.toml");
        crate::std::toml::load_table(&path).expect("容差表可装载")
    }

    /// 逐档比对容差表与 `for_dtype` 代码默认；任一不一致返回失配描述。双向校验与 canary 共用。
    fn tolerance_table_check(table: &crate::std::toml::Table) -> std::result::Result<(), String> {
        let cases: [(&str, DType); 7] = [
            ("f64", DType::F64),
            ("f32", DType::F32),
            ("f16", DType::F16),
            ("bf16", DType::BF16),
            ("f8", DType::F8E4M3),
            ("quant", DType::Q4_0),
            ("exact", DType::I32),
        ];
        for (key, dtype) in cases {
            let node = table
                .get(key)
                .ok_or_else(|| format!("容差表缺 [{key}] 段"))?;
            let atol = node
                .get("atol")
                .and_then(crate::std::toml::Value::as_float)
                .ok_or_else(|| format!("[{key}] 缺 atol"))? as f32;
            let rtol = node
                .get("rtol")
                .and_then(crate::std::toml::Value::as_float)
                .ok_or_else(|| format!("[{key}] 缺 rtol"))? as f32;
            let spec = ToleranceSpec::for_dtype(dtype);
            if atol != spec.atol || rtol != spec.rtol {
                return Err(format!(
                    "[{key}] 表(atol={atol}, rtol={rtol}) != for_dtype(atol={}, rtol={})",
                    spec.atol, spec.rtol
                ));
            }
        }
        // 同档变体须与代表档一致：F8E5M2 与 F8E4M3 同档，Bool 与整型逐位精确。
        if ToleranceSpec::for_dtype(DType::F8E5M2) != ToleranceSpec::for_dtype(DType::F8E4M3) {
            return Err("F8E5M2 与 F8E4M3 容差档不一致".into());
        }
        if ToleranceSpec::for_dtype(DType::Bool) != ToleranceSpec::for_dtype(DType::I32) {
            return Err("Bool 与整型应为逐位精确同档".into());
        }
        Ok(())
    }

    crate::rstest!(tolerance_table_matches_for_dtype_defaults, [] {
        let table = load_tolerance_table();
        tolerance_table_check(&table).expect("容差表各档须与 for_dtype 代码默认一致");
    });

    // Q6 自证：故意把 f32 档 atol 改错，校验必须报错，证明双向校验能检出漂移。
    crate::rstest!(tolerance_table_canary_detects_drift, [] {
        let mut table = load_tolerance_table();
        table
            .get_mut("f32")
            .and_then(crate::std::toml::Value::as_table_mut)
            .expect("f32 段为表")
            .insert("atol".into(), crate::std::toml::Value::Float(9.9));
        assert!(
            tolerance_table_check(&table).is_err(),
            "canary：被篡改的容差表必须被双向校验检出"
        );
    });
}
