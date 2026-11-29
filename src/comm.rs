//! 并行通信抽象：数据 / 张量 / 流水并行集合通信与点对点。
//!
//! 真实后端接 NCCL / HCCL / XCCL / MPI 或自研共享内存通道；
//! 骨架只定义语义契约与集合操作枚举。

use crate::std::error::Result;
use crate::std::scalar::Numeric;
use crate::tensor::TensorView;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// 通信组契约。rank/world 标识进程在组内坐标；集合通信按并行维度分组建立。
pub trait Communicator: Send + Sync {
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

    /// 点对点发送 / 接收（流水并行 stage 间激活传递）。
    fn send(&self, x: &TensorView, to: u32) -> Result<()>;
    fn recv(&self, from: u32) -> Result<TensorView>;

    /// 阻塞同步屏障。
    fn barrier(&self) -> Result<()>;
}

/// 元素泛型通信组：归约语义要求 `E` 具备加乘能力。擦除 [`Communicator`] 在边界做
/// 视图转换；`E` 在类型层锁定参与集合通信的精度，避免整数 / 浮点混跑进同一通道。
pub trait CommunicatorOf<E: Numeric>: Send + Sync {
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

    /// 点对点发送 / 接收。
    fn send(&self, x: &TensorView, to: u32) -> Result<()>;
    fn recv(&self, from: u32) -> Result<TensorView>;

    /// 阻塞同步屏障。
    fn barrier(&self) -> Result<()>;
}
