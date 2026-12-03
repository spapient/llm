//! 模型层组件：层契约 / 族标识 / 蓝图规格 / 内置层与工厂注册表。
//!
//! 分层：
//! - [`kind`]：层族标识（封闭族 + 开放自定义名）；
//! - [`spec`]：蓝图条目纯事实结构 + 装配期不变量校验；
//! - [`layer`]：擦除 [`Layer`] 契约、泛型 [`LayerCore`] 预留轨、工厂与注册表；
//! - [`layers`]：九族内置层实现与内置工厂。
//!
//! 参数存储复用 `prof::ParamStore`，nn 不自造参数容器。

pub mod assembly;
pub mod basic;
pub mod kind;
pub mod layer;
pub mod layers;
pub mod registry;
pub mod spec;
mod store;

pub use assembly::{assemble, in_proj_width, proj_splits, stack_spec, MambaArch, ProjSplit};
pub use basic::{
    Embedding, GatedMlp, Gelu, LayerNorm, Linear, Residual, RmsNorm, Sequential, Softmax,
};
pub use kind::LayerKind;
pub use layer::{Layer, LayerCore, LayerFactory, LayerRegistry};
pub use layers::{subset_state, MimoState};
pub use registry::builtin_registry;
pub use spec::{LayerSpec, OpStep, ParamSpec};
