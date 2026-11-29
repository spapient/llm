//! 执行接缝：图编译产物与内核句柄之间的中立契约层。
//!
//! 分层定位：位于 `tensor / device` 之上、`graph / pipeline` 之下。图 IR 与执行器只依赖
//! 本模块的上下文接口与内核句柄抽象，不接触 pipeline 的具体装配（`Context` 结构、
//! 注册表选择器、参考档内核）；具体上下文装配与内核注册留在 pipeline 层实现本接口。
//!
//! 上层若需要能力画像 / Stream / 缓存池等装配细节，仍取 pipeline 的具体 `Context`；
//! 内核前向契约只暴露执行器调度所需的最小访问面，避免把装配细节回灌到图层。

use crate::device::DeviceId;
use crate::std::error::Result;
use crate::tensor::TensorView;

/// 执行上下文中立接口：内核与图执行器经此读取调度所需的最小环境信息。
///
/// 具体上下文（pipeline `Context`）实现本接口；新增后端装配时只需满足设备标识访问，
/// 其余句柄 / 队列 / 池资源由具体类型自持，不进本契约。
pub trait ExecutionContext: Send + Sync {
    /// 当前执行绑定的设备标识。
    fn device(&self) -> DeviceId;
}

/// 可执行内核句柄：图编译产物只持有本契约，按寄存器帧派发改前向。
///
/// 擦除态算子契约（`pipeline::dispatch::Operator`）在装配边界落到本句柄；单态编译期
/// 核心见 `prof::operator::KernelOp`。输入输出均为视图句柄，上下文经中立接口传入。
pub trait ExecutableKernel: Send + Sync {
    /// 在给定执行上下文中运行；输入输出均为视图句柄。
    fn forward(&self, ctx: &dyn ExecutionContext, inputs: &[TensorView])
        -> Result<Vec<TensorView>>;
}
