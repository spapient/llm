//! 标准基座（纯叶子，不反向依赖 device/tensor/dtype 等上层）：统一错误类型、
//! TOML 装载与取值契约、JSON 编解码子集、标量数值能力分层、消息目录、
//! 字节线原语、ZIP STORED 容器几何、SHA-256 与 CRC-32 摘要、远程 Range 按需
//! 传输端口、确定性伪随机源端口、主机 f32 序列归约。
//! 形状 / 步长 / 布局几何见平级域模块 [`crate::shape`]；无损编解码见
//! 平级域模块 [`crate::compress`]；分配计量见平级域模块 [`crate::alloc`]。

pub mod coord;
pub mod crc;
pub mod error;
pub mod i18n;
pub mod json;
pub mod name;
pub mod reduce;
pub mod remote;
pub mod rng;
pub mod scalar;
pub mod sha2;
pub mod stream;
pub mod toml;
pub mod wire;
pub mod zip;
