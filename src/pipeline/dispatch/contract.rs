//! 调度契约层：擦除算子 / 内核 / 选核注册表抽象 trait 与选核键。
//!
//! 本模块只定义查询与执行面，不持注册表结构；具体装配与候选顺延留在
//! [`super::registry`]。新增后端或量化变体时，上层模块签名不变，新内核实现
//! [`Kernel`] 后注册进任意注册表即可被本契约选中。

use crate::config::KernelStrategy;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::exec::{ExecutableKernel, ExecutionContext};
use crate::pipeline::context::Context;
use crate::prof::operator::{Adjoint, OpDef, OpKind};
use crate::std::error::Result;
use crate::std::shape::MemoryLayout;
use crate::tensor::TensorView;
use std::sync::Arc;

/// 可执行算子契约（擦除态）：输入输出均为视图句柄，在给定执行上下文中运行。
///
/// 单态编译期核心见 [`crate::prof::operator::KernelOp`]；本 trait 面向 dyn 注册表，
/// 由装配桥在后端 / 精度边界把 `B::Tensor<E>` 转成 [`TensorView`]。
pub trait Operator: Send + Sync {
    fn def(&self) -> &OpDef;

    fn kind(&self) -> OpKind {
        self.def().kind.clone()
    }

    /// 算子唯一名（默认取定义名；自定义算子与配置名对齐）。
    fn op_name(&self) -> String {
        self.def().name.clone()
    }

    /// 在给定上下文中执行；输入输出均为视图句柄，上下文走中立 [`ExecutionContext`] 接口。
    fn forward(&self, ctx: &dyn ExecutionContext, inputs: &[TensorView])
        -> Result<Vec<TensorView>>;

    /// 可选反向钩子：返回本算子的局部 adjoint；纯推理 / 无反传需求的算子默认 `None`。
    ///
    /// 挂载后反向图可按算子族取回同一算子的梯度规则，前向与反向通过本契约关联，
    /// 不再各自维护一套独立算子表。
    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        None
    }
}

/// 选核键：算子族 + 设备 + 精度 + 布局。形状维度进入代价估算，不进键。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OpKey {
    pub kind: OpKind,
    pub device: DeviceId,
    pub dtype: DType,
    pub layout: MemoryLayout,
}

/// 内核：算子 + 策略档位 + 可选代价评估。
pub trait Kernel: Operator + Send + Sync {
    fn key(&self) -> OpKey;

    /// 内核实现策略档位；选核按配置偏好链排序，缺省为参考实现。
    fn strategy(&self) -> KernelStrategy {
        KernelStrategy::Reference
    }

    /// 相对代价（越低越优）；默认返回 0，由注册顺序决定。
    fn autotune_cost(&self, _inputs: &[TensorView]) -> f64 {
        0.0
    }
}

/// 泛型桥：擦除算子契约天然满足中立内核句柄契约；图编译产物可直接持有 `dyn ExecutableKernel`，
/// 无需为每种内核再写一遍前向转发。
impl<K: Operator + ?Sized> ExecutableKernel for K {
    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        Operator::forward(self, ctx, inputs)
    }
}

/// 选核 / 执行抽象契约：上层（`nn` / `pipeline` / `graph`）只面向本 trait，
/// 不依赖具体注册表结构、设备内核或厂商框架。
///
/// 注册装配（`register` / `bind_named` / `register_config`）留在具体 [`super::registry::Dispatcher`]；
/// 本 trait 只下沉查询与执行面。
pub trait KernelRegistry: Send + Sync {
    /// 按算子族选核：精确键候选按策略链 / 代价排序，未命中退回族回退实现。
    fn select(
        &self,
        kind: OpKind,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>>;

    /// 按算子名选核：应用配置偏好与资格谓词，沿回退链逐级降级。
    fn select_name(
        &self,
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>>;

    /// 便捷执行：按算子族选核后立即 forward，候选依次顺延，首个成功即返回。
    fn run(
        &self,
        kind: OpKind,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>>;

    /// 便捷执行：按算子名选核后立即 forward；同算子无合格候选时走兜底选核。
    fn run_named(
        &self,
        name: &str,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>>;

    /// 读取算子配置（签名 / 偏好 / 容差 / 回退链）；未登记返回 `None`。
    fn config(&self, name: &str) -> Option<&crate::config::OperatorConfig>;
}
