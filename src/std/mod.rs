//! 标准基座（纯叶子，不反向依赖 device/tensor/dtype 等上层）：统一错误类型、形状步长布局、
//! TOML 装载原语、JSON 编解码子集、中性类型转换契约、标量数值能力分层、消息目录、
//! 字节编解码基座与 SHA-256 摘要。

pub mod compress;
pub mod convert;
pub mod error;
pub mod i18n;
pub mod json;
pub mod name;
pub mod scalar;
pub mod sha2;
pub mod shape;
pub mod toml;
