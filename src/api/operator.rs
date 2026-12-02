//! 算子 / 内核族端口：执行上下文、选核键、擦除算子、内核档位与可执行句柄。
//!
//! 继承链：[`ExecutionContext`] → [`Operator`] → [`Kernel`]；[`OpKey`] 为注册精确键，
//! [`ExecutableKernel`] 是图编译产物持有的前向句柄。选核 / 执行族见 [`crate::api::dispatch`]，
//! 通信族见 [`crate::api::communicator`]。

use crate::api::contract::{Inputs, Outputs, Port, Result};
use crate::device::framework::Capability;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::prof::operator::{Adjoint, OpDef, OpKind};
use crate::shape::MemoryLayout;
use crate::strategy::KernelStrategy;

/// 执行上下文端口：内核与执行器经此读取调度所需最小环境信息。
pub trait ExecutionContext: Port {
    /// 当前执行绑定的设备标识。
    fn device(&self) -> DeviceId;

    /// 活动设备能力画像；默认无画像，由具体上下文装配适配后覆盖。
    fn capability(&self) -> Option<Capability> {
        None
    }
}

/// 内核注册与查选的精确键：算子族 + 设备 + 精度 + 布局。形状进代价估算，不进键。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OpKey {
    pub kind: OpKind,
    pub device: DeviceId,
    pub dtype: DType,
    pub layout: MemoryLayout,
}

/// 擦除态算子端口：输入输出均为视图句柄，在给定执行上下文中运行。
pub trait Operator: Port {
    /// 算子静态定义（族 / 唯一名 / 属性）。
    fn def(&self) -> &OpDef;

    /// 算子族（默认取定义族）。
    fn kind(&self) -> OpKind {
        self.def().kind.clone()
    }

    /// 算子唯一名（默认取定义名；自定义算子与配置名对齐）。
    fn op_name(&self) -> String {
        self.def().name.clone()
    }

    /// 在给定上下文中执行；输入输出均为视图句柄。
    fn forward(&self, ctx: &dyn ExecutionContext, inputs: Inputs) -> Result<Outputs>;

    /// 可选反向钩子；纯推理 / 无反传需求算子默认 `None`。
    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        None
    }
}

/// 擦除内核端口，在 [`Operator`] 之上追加选核键、策略档位与 autotune 代价。
pub trait Kernel: Operator {
    /// 内核注册精确键。
    fn key(&self) -> OpKey;

    /// 内核实现策略档位；缺省为参考实现。
    fn strategy(&self) -> KernelStrategy {
        KernelStrategy::Reference
    }

    /// 相对代价（越低越优）；默认恒 0，真实测量 / 自动调优属后续接线。
    fn autotune_cost(&self, _inputs: Inputs) -> f64 {
        0.0
    }
}

/// 图编译产物持有的前向句柄端口（只暴露 forward，不暴露算子元数据）。
pub trait ExecutableKernel: Port {
    /// 在给定执行上下文中运行；输入输出均为视图句柄。
    fn forward(&self, ctx: &dyn ExecutionContext, inputs: Inputs) -> Result<Outputs>;
}

/// 泛型桥：算子契约天然满足内核句柄契约，无需为每种内核重写前向转发。
impl<K: Operator + ?Sized> ExecutableKernel for K {
    fn forward(&self, ctx: &dyn ExecutionContext, inputs: Inputs) -> Result<Outputs> {
        Operator::forward(self, ctx, inputs)
    }
}
