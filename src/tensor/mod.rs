//! 张量模块薄入口：子模块声明与公共符号再导出。
//!
//! - [`tensorview`]：擦除视图族；
//! - [`tensor`]：后端契约与类型化包装；
//! - [`factory`]：主机侧常量填充与参考档随机张量工厂。

pub mod factory;
#[allow(clippy::module_inception)]
mod tensor;
mod tensorview;

pub use tensor::{Backend, BackendTensor, BackendTensorLike, TypedTensor};
pub use tensorview::TensorView;

pub(crate) use tensor::first_view;
