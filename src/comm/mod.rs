//! 通信侧：端口 concrete 实现、自研 RPC 帧与后端配置工厂。
//!
//! - [`local`]：进程内多 rank 通信器（共享通道矩阵 + 条件变量 rendezvous）。
//! - [`frame`]：张量线帧编解码（长度前缀 + dtype + 形状 + 载荷），供跨节点 RPC 复用。
//! - [`rpc`]：基于 `std::net` TCP 的通信器连接矩阵。
//! - [`factory`]：按 [`CommConfig`](factory::CommConfig) 选择 concrete 后端；NCCL 为 feature 门控槽位。

pub mod factory;
pub mod frame;
pub mod local;
pub mod rpc;

pub use factory::{CommBackend, CommConfig};
pub use frame::TensorFrame;
pub use local::LocalCommunicator;
pub use rpc::RpcCommunicator;
