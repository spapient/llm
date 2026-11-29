//! 算子声明式配置：签名约束、精度集合、内核策略、偏好设备 / 精度 / 布局与回退链。

use crate::config::policy::KernelPolicy;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::prof::operator::{AttrMap, OpKind};
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use std::collections::HashSet;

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
                Some(existing) => merge_operator(existing, next),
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

    crate::rstest!(bench_rejects_zero_sample_size, [] {
        assert!(sample_bench(0, 5.0).validate().is_err());
    });

    crate::rstest!(bench_rejects_nonpositive_duration, [] {
        assert!(sample_bench(100, 0.0).validate().is_err());
    });

    crate::rstest!(bench_valid_sample, [] {
        sample_bench(100, 5.0).validate().expect("bench valid");
    });
}
