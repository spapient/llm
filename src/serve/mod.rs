//! 推理服务层：服务端口、协议线帧、部署配置与 TCP 传输，对接 [`Engine`] 步进回路。
//!
//! 分层定位：[`service`] 把引擎 submit / step 回路包成同步 / 流式服务端口；[`protocol`]
//! 承载请求 / 响应 / 片段的自描述线帧；[`config`] 为部署档；[`server`] 为 `std::net`
//! 传输原语。真实 HTTP/JSON 文本协议、并发调度队列、抢占取消与鉴权属后续适配点，
//! 本层不预置半成品槽位。

pub mod config;
pub mod protocol;
pub mod server;
pub mod service;

pub use config::ServeConfig;
pub use protocol::{GenerateRequest, GenerateResponse, StreamChunk};
pub use server::TcpServer;
pub use service::{EngineService, InferenceService};
