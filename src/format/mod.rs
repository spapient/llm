//! 权重格式适配层。
//!
//! - [`FormatKind`]：支持的格式族（定义在 [`crate::weight`]，本层只做编解码适配）；
//! - [`WeightFormat`]：读 / 写契约，每种格式一个实现；
//! - [`detect`]：按文件头魔数 / 结构特征自动识别；
//! - [`read`] / [`read_as`] / [`write`]：按格式族分派到具体实现。
//!
//! 主流格式对照（调研结论见 README）：
//! - **safetensors**：8B 头长 + JSON 头 + 原始字节；无可执行代码、零拷贝 mmap、
//!   可按需懒加载；短板是缺少量化块元信息与模型结构元数据。
//! - **gguf**：魔数 + 版本 + 张量/KV 计数；类型化 KV 自描述（架构、上下文、
//!   词表、量化方案）；张量表登记类型与对齐偏移；短板是解析偏 C 中心化。
//! - **L2MF**：本仓自有权重格式，取二者之长、避二者之短，见 [`own`]。

pub mod gguf;
pub mod own;
pub mod safe_tensors;

use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;

pub use crate::weight::FormatKind;

/// 格式编解码契约。
pub trait WeightFormat: Send + Sync {
    fn kind(&self) -> FormatKind;
    fn read(&self, bytes: &[u8]) -> Result<WeightBag>;
    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()>;
}

/// 按字节头自动识别格式。识别失败返回显式错误。
pub fn detect(bytes: &[u8]) -> Result<FormatKind> {
    if bytes.len() < 8 {
        return Err(FrameError::Format("file too short to identify".into()));
    }
    if &bytes[0..4] == b"GGUF" {
        return Ok(FormatKind::Gguf);
    }
    if &bytes[0..4] == b"L2MF" {
        return Ok(FormatKind::L2m);
    }
    // safetensors：前 8B 为小头 u64 头长，头字节应为 '{'。
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if header_len > 0 && 8 + header_len <= bytes.len() && bytes[8] == b'{' {
        return Ok(FormatKind::SafeTensors);
    }
    Err(FrameError::Format("unknown weight format".into()))
}

/// 按文件头自动识别并读取。
pub fn read(bytes: &[u8]) -> Result<WeightBag> {
    read_as(detect(bytes)?, bytes)
}

/// 按指定格式族读取。
pub fn read_as(kind: FormatKind, bytes: &[u8]) -> Result<WeightBag> {
    match kind {
        FormatKind::SafeTensors => safe_tensors::SafeTensorsFormat.read(bytes),
        FormatKind::Gguf => gguf::GgufFormat.read(bytes),
        FormatKind::L2m => own::L2mFormat.read(bytes),
    }
}

/// 以指定格式族写出。
pub fn write(kind: FormatKind, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
    match kind {
        FormatKind::SafeTensors => safe_tensors::SafeTensorsFormat.write(bag, out),
        FormatKind::Gguf => gguf::GgufFormat.write(bag, out),
        FormatKind::L2m => own::L2mFormat.write(bag, out),
    }
}
