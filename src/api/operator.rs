//! 算子 / 内核族端口：执行上下文、选核键、擦除算子、内核档位与可执行句柄。
//!
//! 继承链：[`ExecutionContext`] → [`Operator`] → [`Kernel`]；[`OpKey`] 为注册精确键，
//! [`ExecutableKernel`] 是图编译产物持有的前向句柄。选核 / 执行族见 [`crate::api::dispatch`]，
//! 通信族见 [`crate::api::protocol`]。

use crate::api::contract::{Inputs, Outputs, Port, Result};
use crate::capability::Capability;
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::prof::operator::{Adjoint, OpDef, OpKind};
use crate::shape::MemoryLayout;
use crate::strategy::KernelStrategy;
use crate::tensor::TensorView;
use std::sync::Arc;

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

    /// 把权重 `b` 上传到内核所在设备并返回可复用的前向句柄；不支持常驻（缺桥符号 /
    /// 精度不覆盖）时默认 `Ok(None)`，调用方保留无状态 [`Operator::forward`] 路径。
    ///
    /// 不改变前向契约：`forward([x, w])` 语义不变，本方法只提供「权重一次上传、跨调用
    /// 复用」的选做能力。句柄 `Drop` 幂等释放常驻缓冲，权重改写/替换由调用方显式 rebind。
    fn bind(&self, _b: &TensorView) -> Result<Option<Arc<dyn BoundOperator>>> {
        Ok(None)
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

/// 权重常驻前向句柄端口：权重在 [`Kernel::bind`] 时上传一次并随句柄存活，
/// 之后每次只搬激活；句柄不再被引用时幂等释放常驻缓冲。
pub trait BoundOperator: Port {
    /// 以常驻权重计算单入单出；`x` 为行主序主机连续激活视图。
    fn forward(&self, ctx: &dyn ExecutionContext, x: &TensorView) -> Result<Outputs>;

    /// 驻留轨单入单出：输出保留在设备缓冲（不下载），返回视图经
    /// [`crate::storage::Storage::from_device_released`] 持释放回调；`x` 为设备驻留
    /// 视图时其缓冲直接作本层 A（层间直连，不落 host）。默认不支持（回退主机轨）。
    fn forward_device(&self, ctx: &dyn ExecutionContext, _x: &TensorView) -> Result<TensorView> {
        Err(crate::std::error::FrameError::unsupported(ctx.device()))
    }

    /// 把驻留轨输出物化回主机连续视图（按 id 下载并随原视图 drop 释放缓冲）。
    /// 默认原样返回（主机轨输出无需物化）。
    fn materialize(&self, _ctx: &dyn ExecutionContext, v: &TensorView) -> Result<TensorView> {
        Ok(v.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::prof::operator::{OpDef, OpKind};
    use crate::shape::MemoryLayout;
    use crate::strategy::KernelStrategy;
    use std::sync::Arc;

    fn stub_def() -> OpDef {
        OpDef::new(OpKind::Custom("stub_op".into()), "stub_op")
    }

    fn stub_key(def: &OpDef) -> OpKey {
        OpKey {
            kind: def.kind.clone(),
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        }
    }

    /// 最小算子桩：只实现端口必需的 def / forward，默认钩子走 trait 缺省。
    struct StubOp {
        def: OpDef,
    }

    impl Operator for StubOp {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(&self, _ctx: &dyn ExecutionContext, _inputs: Inputs) -> Result<Outputs> {
            Ok(Vec::new())
        }
    }

    /// 最小内核桩：只覆写选核键，策略档位与代价取缺省基线。
    struct StubKernel {
        def: OpDef,
        key: OpKey,
    }

    impl Operator for StubKernel {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(&self, _ctx: &dyn ExecutionContext, _inputs: Inputs) -> Result<Outputs> {
            Ok(Vec::new())
        }
    }

    impl Kernel for StubKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    crate::rstest!(operator_default_kind_and_name_follow_def, [] {
        let op = StubOp { def: stub_def() };
        // 未覆写 kind / op_name 时，默认取值回挂定义上的族与唯一名。
        assert_eq!(op.kind(), op.def.kind);
        assert_eq!(op.op_name(), op.def.name);
    });

    crate::rstest!(kernel_default_strategy_and_cost, [] {
        let def = stub_def();
        let kernel = StubKernel {
            key: stub_key(&def),
            def,
        };
        // 未覆写策略档位与代价时，缺省为参考档、相对代价 0。
        assert_eq!(kernel.strategy(), KernelStrategy::Reference);
        assert_eq!(kernel.autotune_cost(&[]), 0.0);
    });

    crate::rstest!(executable_kernel_bridge_forwards_forward, [] {
        let def = stub_def();
        let kernel = Arc::new(StubKernel {
            key: stub_key(&def),
            def,
        });
        // 泛型桥把内核句柄上转为可执行内核端口，forward 直接转发算子契约。
        let bridge: Arc<dyn ExecutableKernel> = kernel;
        let ctx = crate::test::fixture_cpu_ctx();
        let outs = bridge.forward(&ctx, &[]).expect("bridge forwards forward");
        assert!(outs.is_empty());
    });
}
