//! CLI 单元根：子模块声明与进程入口再导出，本身不含解析 / 编排 / 处理器逻辑。
//!
//! 分层（自上而下，下层不反向引用上层）：
//! - [`cli`] 编排根：目录自检 → 解析 → 按表装载画像 → 动作绑定 → 退出码映射；
//! - [`cmd`] 纯解析：命令目录表、封闭动作轴、选择结果、失败分流、健康自检；
//! - [`app`] 处理器：上下文装配与各检视 Action 渲染；
//! - [`transport`] / [`wire`] 服务端连接、线帧与 HTTP 编解码；
//! - [`openai`] OpenAI 兼容外部接口的请求 / 响应线格式映射（被 `transport` 路由调用）。
//!
//! `cmd` 不依赖 `app` 与档案装载；`app` 不做参数解析与退出码编排；进程边界只在
//! `main.rs`。

pub mod app;
#[allow(clippy::module_inception)]
pub mod cli;
pub mod cmd;
pub mod openai;
pub mod protocol;
pub mod transport;
pub mod wire;

/// 进程入口薄再导出：`main.rs` 经此调用编排层 [`cli::run`]。
pub use cli::run;
