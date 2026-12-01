//! 中立接缝契约：执行上下文、可执行内核、擦除算子 / 内核 / 选核注册表、集合通信。
//!
//! 分层定位：位于 `tensor / device` 之上、`graph / pipeline / nn / train` 之下。上层只依赖
//! 本模块的端口抽象，不接触具体上下文装配、注册表选择器或参考档内核；具体实现留在
//! [`crate::context`]、[`crate::registry`]、[`crate::reference`]。
//!
//! 所有端口方法吃擦除 [`TensorView`]；类型化（`E`-typed）通道待真实后端与类型化缓冲落地后
//! 再进泛型核心层，骨架期不预埋。

use crate::device::framework::Capability;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::prof::operator::{Adjoint, OpDef, OpKind};
use crate::profile::OperatorConfig;
use crate::std::error::Result;
use crate::std::shape::MemoryLayout;
use crate::strategy::KernelStrategy;
use crate::tensor::TensorView;
use std::sync::Arc;

// ── 执行上下文 / 可执行内核（原 `exec.rs`）─────────────────────────────────

/// 执行上下文中立接口：内核与图执行器经此读取调度所需的最小环境信息。
///
/// 具体上下文（[`crate::context::Context`]）实现本接口；新增后端装配时只需满足设备标识访问，
/// 其余句柄 / 队列 / 池资源由具体类型自持，不进本契约。
pub trait ExecutionContext: Send + Sync {
    /// 当前执行绑定的设备标识。
    fn device(&self) -> DeviceId;

    /// 活动设备能力画像；中立接口默认无画像，具体上下文装配适配后覆盖。
    fn capability(&self) -> Option<Capability> {
        None
    }
}

/// 可执行内核句柄：图编译产物只持有本契约，按寄存器帧派发改前向。
///
/// 擦除态算子契约（[`Operator`]）在装配边界落到本句柄；单态编译期核心见
/// [`crate::prof::operator::KernelOp`]。输入输出均为视图句柄，上下文经中立接口传入。
pub trait ExecutableKernel: Send + Sync {
    /// 在给定执行上下文中运行；输入输出均为视图句柄。
    fn forward(&self, ctx: &dyn ExecutionContext, inputs: &[TensorView])
        -> Result<Vec<TensorView>>;
}

// ── 集合通信（原 `comm.rs`）───────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// 集合通信族：组内坐标 + 全局聚合 / 分发动作，按并行维度分组建立。
pub trait CollectiveCommunicator: Send + Sync {
    fn rank(&self) -> u32;
    fn world(&self) -> u32;

    /// 全归约：各组按 `op` 聚合，结果到所有 rank。
    fn all_reduce(&self, x: &TensorView, op: ReduceOp) -> Result<TensorView>;

    /// 全收集：沿 `dim` 拼接各 rank 输入。
    fn all_gather(&self, x: &TensorView, dim: usize) -> Result<TensorView>;

    /// 归约散列：聚合后按块拆分回各 rank。
    fn reduce_scatter(&self, x: &TensorView, dim: usize) -> Result<TensorView>;

    /// 从 root 广播到组内。
    fn broadcast(&self, x: &mut TensorView, root: u32) -> Result<()>;
}

/// 点对点族：stage 间激活收发与阻塞同步屏障。
pub trait P2PCommunicator: Send + Sync {
    /// 点对点发送。
    fn send(&self, x: &TensorView, to: u32) -> Result<()>;
    /// 点对点接收。
    fn recv(&self, from: u32) -> Result<TensorView>;

    /// 阻塞同步屏障。
    fn barrier(&self) -> Result<()>;
}

/// 通信组组合契约：集合通信 + P2P 两族；新增后端按所实现族对齐，装配侧仍可只面向本别名。
pub trait Communicator: CollectiveCommunicator + P2PCommunicator + Send + Sync {}

impl<T: CollectiveCommunicator + P2PCommunicator + Send + Sync> Communicator for T {}

// ── 擦除算子 / 内核 / 注册表端口（原 `dispatch/contract.rs`）────────────────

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

    /// 相对代价（越低越优）。默认恒 0：当前无内核覆写，代价并列时退回注册顺序；
    /// 真实测量 / 自动调优属 P2 接线，在此之前该维度为稳定的并列扩展点，不是已生效的调度信号。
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

/// 选核 / 查询面：按算子族 / 名解析候选与配置，不触发 forward。
///
/// 上层只读查询只依赖本族；注册装配（`register` / `bind_named` /
/// `register_config`）留在具体 [`crate::registry::Dispatcher`]。
pub trait KernelSelector: Send + Sync {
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

    /// 读取算子配置（签名 / 偏好 / 容差 / 回退链）；未登记返回 `None`。
    fn config(&self, name: &str) -> Option<&OperatorConfig>;
}

/// 执行面：选核后立即 redispatch forward，候选依次顺延，首个成功即返回。
pub trait KernelRunner: Send + Sync {
    /// 便捷执行：按算子族选核后立即 forward。
    fn run(
        &self,
        kind: OpKind,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>>;

    /// 便捷执行：按算子名选核后立即 forward；同算子无合格候选时走兜底选核。
    fn run_named(
        &self,
        name: &str,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>>;
}

/// 注册表组合契约：选核 + 执行；上层（`nn` / `pipeline` / `graph`）面向本别名，
/// 不依赖具体注册表结构、设备内核或厂商框架。
pub trait KernelRegistry: KernelSelector + KernelRunner + Send + Sync {}

impl<T: KernelSelector + KernelRunner + Send + Sync> KernelRegistry for T {}
