//! 运行时精度登记：原生标量、浮点、量化块布局与字节长度换算。

#[allow(clippy::module_inception)]
pub mod codec;
#[allow(clippy::module_inception)]
pub mod dtype;
pub mod float;

pub use codec::*;
pub use dtype::*;
