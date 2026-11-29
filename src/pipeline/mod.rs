//! 推理流水：执行上下文（`context`）、算子选核注册表（`dispatch`）、设备阶段编排（`pipeline`）。

pub mod compare;
pub mod context;
pub mod dispatch;

#[allow(clippy::module_inception)]
pub mod pipeline;
pub mod reference;

pub use pipeline::*;
