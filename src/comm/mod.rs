//! 通信侧：端口 concrete 实现、自研 RPC 帧与后端配置工厂。
//!
//! - [`local`]：进程内多 rank 通信器（共享通道矩阵 + 条件变量 rendezvous）。
//! - [`frame`]：张量线帧编解码（长度前缀 + dtype + 形状 + 载荷），供跨节点 RPC 复用。
//! - [`envelope`]：RPC 消息信封（路由 / 序号 / 类型 / 错误体）编解码。
//! - [`connection`]：连接生命周期状态机与按 peer 分锁的连接矩阵。
//! - [`http`]：极简 HTTP/1.1 请求 / 响应字节编解码（无第三方依赖）。
//! - [`streamio`]：共享 TCP 流定长读写与长度前缀帧原语，供 rpc/connection 复用。
//! - [`rpc`]：基于 `std::net` TCP 的通信器连接矩阵。
//! - [`factory`]：按 [`CommConfig`](factory::CommConfig) 选择 concrete 后端；NCCL 为 feature 门控槽位。

pub mod connection;
pub mod envelope;
pub mod factory;
pub mod frame;
pub mod http;
pub mod local;
pub mod rpc;
pub mod streamio;

pub use connection::ConnectionTable;
pub use envelope::{Envelope, MessageKind};
pub use factory::{CommBackend, CommConfig};
pub use frame::TensorFrame;
pub use local::LocalCommunicator;
pub use rpc::RpcCommunicator;
