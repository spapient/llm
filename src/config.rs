//! 配置化 v2：设备、精度、并行、量化、引擎预算与算子清单。
//!
//! 设计立场（对照参考内核层档案的不足做了强化）：
//!
//! - **全部 typed 结构化**：算子签名、内核策略、容差、基准档都是具体 struct，不是松散
//!   的键值表；编译期字段齐备，启动期 [`Config::validate`] 校验不变量。
//! - **三层合并**：内置默认值 → 档案覆盖 → 运行时覆写，[`ProfileConfig::merge`] 按层
//!   解析；算子条目按名合并，不整表冲掉。
//! - **策略可执行**：[`KernelPolicy`] 把参考档案里预留的 `strategy / tile / threads /
//!   isa` 落成真实字段，dispatch 选核时按偏好链择优；回退是有向链，启动期做存在性与
//!   环路校验。
//! - **签名可对账**：[`TensorSpec`] 登记输入输出的秩 / 维度 / 精度 / 布局，供图校验与
//!   跨后端对拍比对；档案与内核签名漂移在启动期暴露。
//!
//! 编解码：设备档案走标准 TOML（公共装载原语见 [`crate::std::toml`]），装配层只写
//! “表 → typed 结构”；算子档案的行式解析器见 [`crate::std::parse`]；JSON codec 仍为适配点。

use crate::device::framework::{Framework, FrameworkRegistry};
use crate::device::{DeviceArchive, DeviceId, FrameworkAdapter};
use crate::dtype::DType;
use crate::prof::operator::{AttrMap, OpKind};
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use std::collections::HashSet;
use std::sync::Arc;

// ── 设备 / 精度 / 并行 / 量化 / 引擎 ──────────────────────────────────

/// 设备与框架绑定配置。
#[derive(Clone, Debug)]
pub struct DeviceConfig {
    pub device: DeviceId,
    pub framework: Framework,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            device: DeviceId::cpu(),
            framework: Framework::native(),
        }
    }
}

/// 精度配置：计算精度 / 权重存储精度 / KV 缓存精度可分别指定（推理常用 bf16 计算、
/// fp8 或 int8 存 KV）。
#[derive(Clone, Copy, Debug)]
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

/// 并行维度标记，用于切分注解与通信组归类。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParallelDim {
    Data,
    Tensor,
    Pipeline,
}

/// 三维并行配置：数据 / 张量 / 流水。rank/world 为各维度内坐标与规模。
#[derive(Clone, Copy, Debug, Default)]
pub struct ParallelConfig {
    pub data_rank: u32,
    pub data_world: u32,
    pub tensor_rank: u32,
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

#[derive(Clone, Copy, Debug, Default)]
pub struct QuantConfig {
    pub scheme: QuantScheme,
    pub group_size: usize,
}

/// 引擎运行预算：批大小、序列长度、KV 块大小、显存利用率、每步 token 预算。
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub block_size: usize,
    /// 0..1，参照 vLLM `gpu_memory_utilization`。
    pub gpu_memory_utilization: f32,
    /// 单步调度允许进入批的新 token 上限（连续批处理预算）。
    pub token_budget: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 32,
            max_seq_len: 4096,
            block_size: 16,
            gpu_memory_utilization: 0.9,
            token_budget: 8192,
        }
    }
}

/// 配置校验契约：所有配置在构建上下文前过一遍。
pub trait Config: Sized {
    fn validate(&self) -> Result<()>;
}

impl Config for EngineConfig {
    fn validate(&self) -> Result<()> {
        if self.block_size == 0 {
            return Err(FrameError::InvalidState("block_size must be > 0".into()));
        }
        if !(0.0..=1.0).contains(&self.gpu_memory_utilization) {
            return Err(FrameError::InvalidState(
                "gpu_memory_utilization must be in (0,1]".into(),
            ));
        }
        if self.token_budget == 0 {
            return Err(FrameError::InvalidState("token_budget must be > 0".into()));
        }
        if self.max_batch_size == 0 || self.max_seq_len == 0 {
            return Err(FrameError::InvalidState(
                "max_batch_size / max_seq_len must be > 0".into(),
            ));
        }
        Ok(())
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

impl Config for QuantConfig {
    fn validate(&self) -> Result<()> {
        if self.scheme != QuantScheme::None && self.group_size == 0 {
            return Err(FrameError::InvalidState(
                "quant group_size must be > 0 when scheme is set".into(),
            ));
        }
        Ok(())
    }
}

// ── 内核策略 ──────────────────────────────────────────────────────────

/// 内核实现策略档位；dispatch 按 [`KernelPolicy::strategy`] 偏好链择优。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelStrategy {
    /// 主机朴素参考实现（对拍基准）。
    Reference,
    /// 向量化标量内核（SIMD 自动向量化 / 手写 intrinsics）。
    Vectorized,
    /// 接入厂商 BLAS / 算子库。
    Blas,
    /// 厂商专属加速内核（tensor core / NPU 指令等）。
    Vendor,
}

impl KernelStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            KernelStrategy::Reference => "reference",
            KernelStrategy::Vectorized => "vectorized",
            KernelStrategy::Blas => "blas",
            KernelStrategy::Vendor => "vendor",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "reference" => KernelStrategy::Reference,
            "vectorized" => KernelStrategy::Vectorized,
            "blas" => KernelStrategy::Blas,
            "vendor" => KernelStrategy::Vendor,
            _ => return None,
        })
    }
}

/// 指令集 / 硬件路径偏好；`Auto` 由后端能力画像决定。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum IsaPreference {
    #[default]
    Auto,
    Neon,
    Avx2,
    Avx512,
    Sse,
    Vendor,
}

impl IsaPreference {
    pub fn as_str(&self) -> &'static str {
        match self {
            IsaPreference::Auto => "auto",
            IsaPreference::Neon => "neon",
            IsaPreference::Avx2 => "avx2",
            IsaPreference::Avx512 => "avx512",
            IsaPreference::Sse => "sse",
            IsaPreference::Vendor => "vendor",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "auto" => IsaPreference::Auto,
            "neon" => IsaPreference::Neon,
            "avx2" => IsaPreference::Avx2,
            "avx512" => IsaPreference::Avx512,
            "sse" => IsaPreference::Sse,
            "vendor" => IsaPreference::Vendor,
            _ => return None,
        })
    }
}

/// 内核调优策略：偏好档位链、分块尺寸、线程数、指令集。`0` 表示取内核 / 后端默认。
#[derive(Clone, Debug)]
pub struct KernelPolicy {
    /// 策略偏好顺序（从优到次）；空表等价于 `[Reference]`。
    pub strategy: Vec<KernelStrategy>,
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    /// 线程数；0 = 自动。
    pub threads: usize,
    pub isa: IsaPreference,
}

impl Default for KernelPolicy {
    fn default() -> Self {
        Self {
            strategy: Vec::new(),
            tile_m: 0,
            tile_n: 0,
            tile_k: 0,
            threads: 0,
            isa: IsaPreference::Auto,
        }
    }
}

impl KernelPolicy {
    /// 有效策略链：空表退回参考档。
    pub fn strategy_chain(&self) -> &[KernelStrategy] {
        if self.strategy.is_empty() {
            &[KernelStrategy::Reference]
        } else {
            &self.strategy
        }
    }
}

impl Config for KernelPolicy {
    fn validate(&self) -> Result<()> {
        for (name, tile) in [
            ("tile_m", self.tile_m),
            ("tile_n", self.tile_n),
            ("tile_k", self.tile_k),
        ] {
            if tile == 0 {
                continue;
            }
            if tile == usize::MAX {
                return Err(FrameError::InvalidState(format!("{name} overflow")));
            }
        }
        Ok(())
    }
}

// ── 算子签名 / 容差 / 基准档 ───────────────────────────────────────────

/// 张量签名：秩、维度、精度、布局约束。维度为空表示该轴长度任意。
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

    /// 与运行时视图做宽松对账：秩必须一致；维度非空时逐轴比对；精度 / 布局在登记时比对。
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

// ── 算子声明式配置 ─────────────────────────────────────────────────────

/// 单个算子的配置描述：签名约束、精度集合、内核策略、偏好设备 / 精度 / 布局与回退链。
///
/// 新增算子时先在此声明（名字、内置族或自定义、签名、策略、回退），再把具体内核按名
/// 绑到 dispatch 注册表；无需改动算子枚举的既有匹配逻辑。
#[derive(Clone, Debug)]
pub struct OperatorConfig {
    /// 唯一算子名（自定义算子即注册表键）。
    pub name: String,
    /// 内置算子族；缺省按名字解析为 `Custom`。
    pub kind: Option<OpKind>,
    /// 允许的精度集合；空表表示随输入精度。
    pub dtypes: Vec<DType>,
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
    /// 跨后端对拍容差；缺省取 dtype 全局基线。
    pub tolerance: Option<ToleranceSpec>,
    /// 基准档清单。
    pub bench: Vec<BenchSpec>,
}

impl OperatorConfig {
    pub fn kind(&self) -> OpKind {
        self.kind
            .clone()
            .unwrap_or_else(|| OpKind::from_name(&self.name))
    }

    /// 该精度是否在允许集合内；空集合表示不限制。
    pub fn accepts_dtype(&self, dtype: DType) -> bool {
        self.dtypes.is_empty() || self.dtypes.contains(&dtype)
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
                Some(existing) => {
                    merge_operator(existing, next);
                }
                None => ops.push(next.clone()),
            }
        }
        Self { ops }
    }
}

fn merge_operator(base: &mut OperatorConfig, overlay: &OperatorConfig) {
    if overlay.kind.is_some() {
        base.kind = overlay.kind.clone();
    }
    if !overlay.dtypes.is_empty() {
        base.dtypes = overlay.dtypes.clone();
    }
    if !overlay.inputs.is_empty() {
        base.inputs = overlay.inputs.clone();
    }
    if !overlay.outputs.is_empty() {
        base.outputs = overlay.outputs.clone();
    }
    if !overlay.attrs.is_empty() {
        base.attrs = overlay.attrs.clone();
    }
    base.policy = overlay.policy.clone();
    if overlay.device.is_some() {
        base.device = overlay.device.clone();
    }
    if overlay.dtype.is_some() {
        base.dtype = overlay.dtype;
    }
    if overlay.layout.is_some() {
        base.layout = overlay.layout;
    }
    if !overlay.fallback.is_empty() {
        base.fallback = overlay.fallback.clone();
    }
    base.enabled = overlay.enabled;
    if overlay.tolerance.is_some() {
        base.tolerance = overlay.tolerance;
    }
    if !overlay.bench.is_empty() {
        base.bench = overlay.bench.clone();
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

// ── 顶层 Profile：默认 → 档案 → 覆写 三层合并 ──────────────────────────

/// 顶层运行画像：各子配置 + 算子清单。`resolve` 在装配上下文前统一过校验。
#[derive(Clone, Debug)]
pub struct ProfileConfig {
    pub device: DeviceConfig,
    pub precision: PrecisionConfig,
    pub parallel: ParallelConfig,
    pub quant: QuantConfig,
    pub engine: EngineConfig,
    pub operators: OperatorSetConfig,
    pub archive: DeviceArchive,
}

impl Default for ProfileConfig {
    fn default() -> Self {
        Self {
            // 设备默认值由装配层按探测结果覆写；此处给主机 CPU 占位。
            device: DeviceConfig {
                device: DeviceId::cpu(),
                framework: Framework::native(),
            },
            precision: PrecisionConfig::default(),
            parallel: ParallelConfig::default(),
            quant: QuantConfig::default(),
            engine: EngineConfig::default(),
            operators: OperatorSetConfig::default(),
            archive: DeviceArchive::default(),
        }
    }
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
        }
    }

    /// 校验全部子配置与算子清单。
    pub fn resolve(self) -> Result<Self> {
        self.parallel.validate()?;
        self.quant.validate()?;
        self.engine.validate()?;
        self.operators.validate()?;
        self.archive.validate()?;
        Ok(self)
    }

    /// 从设备档案文件装配：读 TOML 设备表 + 同目录算子画像档案 → 叠到默认 profile → 统一校验。
    /// 设备档案路径由装配层给定（骨架默认指向 `.cargo/device/device.toml`）；算子档案取同目录
    /// 的 `operators.ops`，缺失时退空清单（档案可选）。
    pub fn load_device_file(path: &str) -> Result<Self> {
        let table = crate::std::toml::load_table(path)?;
        let archive = DeviceArchive::from_table(&table)?;
        let ops_path = match path.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/operators.ops"),
            None => "operators.ops".to_string(),
        };
        let operators = crate::std::parse::load_operators_file(&ops_path)?;
        let overlay = Self {
            device: archive.active.clone(),
            precision: PrecisionConfig::default(),
            parallel: ParallelConfig::default(),
            quant: QuantConfig::default(),
            engine: EngineConfig::default(),
            operators,
            archive,
        };
        Self::merge(&Self::default(), &overlay).resolve()
    }

    /// 由设备档案装配框架注册表：加速器栈仅注册本机已编译对应 feature 的栈。
    pub fn registry(&self) -> FrameworkRegistry {
        FrameworkRegistry::from_archive(&Arc::new(self.archive.clone()))
    }

    /// 解析活动设备适配：遵循档案 `[active]` 段声明的设备与框架；声明栈未注册时回退设备兜底适配。
    pub fn active_adapter(&self) -> Option<Arc<dyn FrameworkAdapter>> {
        self.registry()
            .resolve(&self.device.device, self.device.framework.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(profile_defaults_valid, [] {
        let profile = ProfileConfig::default();
        profile.resolve().expect("default profile must validate");
    });

    crate::rstest!(operator_fallback_chain, [] {
        let set = OperatorSetConfig {
            ops: vec![
                OperatorConfig {
                    name: "moe_route_v2".into(),
                    kind: None,
                    dtypes: vec![DType::F32],
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    attrs: AttrMap::default(),
                    policy: KernelPolicy::default(),
                    device: None,
                    dtype: None,
                    layout: None,
                    fallback: vec!["route_topk".into()],
                    enabled: true,
                    tolerance: None,
                    bench: Vec::new(),
                },
                OperatorConfig {
                    name: "route_topk".into(),
                    kind: Some(OpKind::RouteTopK),
                    dtypes: Vec::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    attrs: AttrMap::default(),
                    policy: KernelPolicy::default(),
                    device: None,
                    dtype: None,
                    layout: None,
                    fallback: Vec::new(),
                    enabled: true,
                    tolerance: None,
                    bench: Vec::new(),
                },
            ],
        };
        set.validate().expect("fallback chain resolves");
    });

    crate::rstest!(operator_fallback_unknown_rejected, [] {
        let set = OperatorSetConfig {
            ops: vec![OperatorConfig {
                name: "ghost".into(),
                kind: None,
                dtypes: Vec::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                attrs: AttrMap::default(),
                policy: KernelPolicy::default(),
                device: None,
                dtype: None,
                layout: None,
                fallback: vec!["no_such_op".into()],
                enabled: true,
                tolerance: None,
                bench: Vec::new(),
            }],
        };
        assert!(set.validate().is_err());
    });

    crate::rstest!(shipped_device_archive_loads, [] {
        let path = format!("{}/.cargo/device/device.toml", env!("CARGO_MANIFEST_DIR"));
        let profile = ProfileConfig::load_device_file(&path)
            .expect("shipped device.toml loads and validates");
        let models: Vec<&str> = profile.archive.devices.iter().map(|d| d.model.as_str()).collect();
        assert!(models.contains(&"Intel Core / Xeon"));
        assert!(models.contains(&"AMD Ryzen / EPYC"));
        assert!(models.contains(&"Arm Cortex / Neoverse"));
        assert!(models.contains(&"Apple M5 Pro CPU"));
        assert!(models.contains(&"Apple Neural Engine"));
        assert!(models.contains(&"RTX A3000M"));
        assert!(models.contains(&"Ascend 910B"));
        assert!(models.contains(&"Dimensity 9300 APU"));
        assert!(models.contains(&"Hygon DCU3"));
        assert_eq!(profile.archive.devices.len(), 22);
        // 单栈 / 单一项省略最优字段时，由清单唯一项兜底。
        let t600 = profile.archive.devices.iter().find(|d| d.model == "T600").unwrap();
        assert_eq!(t600.optimal_framework, Some("cuda".to_string()));
        assert_eq!(t600.optimal_isa, Some(IsaPreference::Vendor));
        // 加速器只登记单元名；精度 / 核数复用设备层字段。
        let a3000m = profile
            .archive
            .devices
            .iter()
            .find(|d| d.model == "RTX A3000M")
            .unwrap();
        assert_eq!(a3000m.accelerator, Some("tensor_core".to_string()));
        let ane = profile
            .archive
            .devices
            .iter()
            .find(|d| d.model == "Apple Neural Engine")
            .unwrap();
        assert_eq!(ane.accelerator, Some("ane".to_string()));
        // 档案装配到注册表：活动设备（cpu / native）解析到 CPU 参考路径适配。
        let adapter = profile.active_adapter().expect("active device resolves an adapter");
        assert_eq!(adapter.framework(), Framework::native());
    });

    crate::rstest!(shipped_operator_archive_loads, [] {
        let path = format!("{}/.cargo/device/device.toml", env!("CARGO_MANIFEST_DIR"));
        let profile = ProfileConfig::load_device_file(&path)
            .expect("shipped device + operator archives load and validate");
        assert_eq!(profile.operators.ops.len(), 21);

        let matmul = profile.operators.get("matmul").expect("matmul present");
        assert!(matmul.enabled);
        assert_eq!(
            matmul.policy.strategy,
            vec![KernelStrategy::Reference, KernelStrategy::Blas, KernelStrategy::Vendor]
        );
        assert_eq!(matmul.bench.len(), 1);

        // 回退链目标在档案内声明；存在性与环路由 resolve 的算子校验把关。
        let gemv = profile.operators.get("gemv").expect("gemv present");
        assert_eq!(gemv.fallback, vec!["matmul"]);
    });

    crate::rstest!(dtype_preference_filter, [] {
        let op = OperatorConfig {
            name: "qmatmul".into(),
            kind: None,
            dtypes: vec![DType::F32, DType::I32],
            inputs: Vec::new(),
            outputs: Vec::new(),
            attrs: AttrMap::default(),
            policy: KernelPolicy::default(),
            device: None,
            dtype: None,
            layout: None,
            fallback: Vec::new(),
            enabled: true,
            tolerance: None,
            bench: Vec::new(),
        };
        assert!(op.accepts_dtype(DType::F32));
        assert!(!op.accepts_dtype(DType::F16));
    });
}
