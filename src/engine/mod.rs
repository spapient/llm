//! 推理引擎：请求接入 → 调度 → 分页 KV → 流水执行 → 采样 → 输出。
//!
//! 组件对照 vLLM anatomy：请求处理器（tokenizer）、调度器（waiting/running 队列与策略）、
//! KV 缓存管理器（块池、块表、引用计数）、模型执行器（`DevicePipeline`）、
//! 输出处理器（sampler 与 detokenize）。本入口只做模块装配与类型再导出；装配回路见
//! [`engine`]。对外服务端口与线帧 DTO 归上层 `cli::transport`。

#[allow(clippy::module_inception)]
pub mod engine;
pub mod model;
pub mod paged_kv;
pub mod request;
pub mod sampler;
pub mod scheduler;
pub mod tokenizer;

pub use engine::{Engine, EngineOutput};
