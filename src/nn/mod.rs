//! 模型层组件：层契约 / 族标识 / 蓝图规格 / 内置层与工厂注册表。
//!
//! 分层：
//! - [`kind`]：层族标识（封闭族 + 开放自定义名）；
//! - [`spec`]：蓝图条目纯事实结构 + 装配期不变量校验；
//! - [`layer`]：擦除 [`Layer`] 契约、泛型 [`LayerCore`] 预留轨、工厂与注册表；
//! - [`basic`]：基础族内置层（线性 / 嵌入 / 归一化 / 激活 / 门控 MLP / 组合容器）；
//! - [`ssm`]：SSM/MIMO 状态空间族内置层（Mamba mixer/block/layer、MIMO mixer/block/state）。
//!
//! 参数存储复用 `prof::ParamStore`，nn 不自造参数容器。

pub mod assembly;
pub mod basic;
pub mod kind;
pub mod layer;
pub mod registry;
pub mod spec;
pub mod ssm;
mod store;
#[cfg(test)]
mod stub;

pub use assembly::{
    arch_from_table, assemble, assemble_archive, in_proj_width, load_shipped_model_arch,
    proj_splits, reference_bag, stack_spec, MambaArch, ProjSplit,
};
pub use basic::{
    Embedding, GatedMlp, Gelu, LayerNorm, Linear, Residual, RmsNorm, Sequential, Softmax,
};
pub use kind::LayerKind;
pub use layer::{Layer, LayerCore, LayerFactory, LayerRegistry};
pub use registry::builtin_registry;
pub use spec::{FamilySpec, LayerSpec, NnArchive, OpStep, ParamSpec};
pub use ssm::{subset_state, MimoState};
