//! 集合 / 点对点通信端口：组内坐标 + 全局聚合分发与 stage 间激活收发。

use crate::api::contract::{Port, Result, TensorView};

/// 归约算子。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// 集合通信族：全归约 / 全收集 / 归约散列 / 广播。
pub trait CollectiveCommunicator: Port {
    /// 本进程在组内的坐标。
    fn rank(&self) -> u32;

    /// 组内进程总数。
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
pub trait P2PCommunicator: Port {
    /// 点对点发送。
    fn send(&self, x: &TensorView, to: u32) -> Result<()>;

    /// 点对点接收。
    fn recv(&self, from: u32) -> Result<TensorView>;

    /// 阻塞同步屏障。
    fn barrier(&self) -> Result<()>;
}

/// 通信组组合端口：集合通信 + P2P 两族；装配侧只面向本别名。
pub trait Communicator: CollectiveCommunicator + P2PCommunicator {}

impl<T: CollectiveCommunicator + P2PCommunicator> Communicator for T {}
