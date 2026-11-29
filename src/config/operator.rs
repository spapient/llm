//! 算子声明式配置：签名约束、精度集合、内核策略、偏好设备 / 精度 / 布局与回退链。

use crate::device::framework::{Capability, CapabilityFlag};
use crate::device::{DeviceId, IsaPreference};
use crate::dtype::DType;
use crate::prof::operator::{AttrMap, OpKind};
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use std::collections::{HashMap, HashSet};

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
            DType::Q8_0 | DType::Q4_0 | DType::Q4_K | DType::Q6_K => Self {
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
        if self.measure_secs <= 0.0 {
            return Err(FrameError::InvalidState(format!(
                "bench {}: measure_secs must be > 0",
                self.name
            )));
        }
        Ok(())
    }
}

/// 内核资格谓词：声明候选可处理的精度 / 布局 / 形状下界 / 必备能力；空集合表示该维度不限制。
///
/// 纯数据 + 纯判定，不依赖后端 trait；选核前用它过滤候选，替代散落的单点条件。
/// 布局集合与形状下界待装配期从算子签名派生，骨架期空集合放行；能力画像缺失（`None`）时
/// 凡声明了必备能力即视为不满足，保守拒绝。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KernelEligibility {
    pub dtypes: Vec<DType>,
    pub layouts: Vec<MemoryLayout>,
    pub min_shape: Vec<usize>,
    pub capability: Vec<CapabilityFlag>,
}

impl KernelEligibility {
    /// 运行时输入是否满足资格：精度 / 布局逐值比对；形状下界逐轴比对；能力标志逐项核对。
    pub fn matches(
        &self,
        dtype: DType,
        layout: MemoryLayout,
        shape: &[usize],
        capability: Option<&Capability>,
    ) -> bool {
        self.explain(dtype, layout, shape, capability).is_none()
    }

    /// 返回首个不满足的约束维度（`"dtype" | "layout" | "shape" | "capability"`）；全部满足返回 `None`。
    pub fn explain(
        &self,
        dtype: DType,
        layout: MemoryLayout,
        shape: &[usize],
        capability: Option<&Capability>,
    ) -> Option<&'static str> {
        if !self.dtypes.is_empty() && !self.dtypes.contains(&dtype) {
            return Some("dtype");
        }
        if !self.layouts.is_empty() && !self.layouts.contains(&layout) {
            return Some("layout");
        }
        if self
            .min_shape
            .iter()
            .zip(shape)
            .any(|(bound, dim)| dim < bound)
        {
            return Some("shape");
        }
        if !self.capability.is_empty() {
            match capability {
                None => return Some("capability"),
                Some(cap) => {
                    if self.capability.iter().any(|flag| !cap.supports(*flag)) {
                        return Some("capability");
                    }
                }
            }
        }
        None
    }
}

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

crate::name_enum!(KernelStrategy {
    Reference => "reference",
    Vectorized => "vectorized",
    Blas => "blas",
    Vendor => "vendor",
});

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

impl crate::config::Config for KernelPolicy {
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
    if !overlay.attrs.is_empty() {
        base.attrs = overlay.attrs.clone();
    }
    base.policy = overlay.policy.clone();
    base.device.overlay(&overlay.device);
    base.dtype.overlay(&overlay.dtype);
    base.layout.overlay(&overlay.layout);
    base.fallback.overlay(&overlay.fallback);
    base.enabled = overlay.enabled;
    if !overlay.tolerances.is_empty() {
        base.tolerances = overlay.tolerances.clone();
    }
    base.bench.overlay(&overlay.bench);
}

impl crate::config::Config for OperatorSetConfig {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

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
        let with_tc = Capability {
            tensor_core: true,
            ..Default::default()
        };
        let bare = Capability::default();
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
        // 集合字段：覆写层非空才覆盖，空表保留基线。
        assert_eq!(a.dtypes, vec![DType::F16]);
        assert_eq!(a.fallback, vec!["old"]);
        assert_eq!(a.bench.len(), 1);
        // 可选字段：覆写层为 `Some` 才覆盖，`None` 保留基线。
        assert_eq!(a.dtype, Some(DType::F32));

        // 新条目直接并入，不参与字段合并。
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
}
