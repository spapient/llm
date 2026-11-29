//! GGUF 读写骨架（llama.cpp 生态自描述格式）。
//!
//! 磁盘布局：
//! ```text
//! [magic u32 = 0x46554747]["GGUF"]
//! [version u32][tensor_count u64][kv_count u64]
//! [typed KV 元数据: key(len+bytes) · type u8 · value]
//! [tensor info: name · n_dims u32 · dims u64[] · ggml_type u32 · offset u64]
//! [对齐后的张量数据段（默认 32B 对齐）]
//! ```
//! 自描述能力：架构名、上下文长度、词表、量化方案都在 KV 段；张量表登记
//! 量化类型与偏移，无需额外 config.json。

use crate::format::{FormatKind, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;

pub const GGUF_MAGIC: u32 = 0x4655_4747;
pub const DEFAULT_ALIGNMENT: usize = 32;

/// GGUF 值类型 ID。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl TryFrom<u8> for GgufValueType {
    type Error = FrameError;
    fn try_from(value: u8) -> Result<Self> {
        Ok(match value {
            0 => GgufValueType::Uint8,
            1 => GgufValueType::Int8,
            2 => GgufValueType::Uint16,
            3 => GgufValueType::Int16,
            4 => GgufValueType::Uint32,
            5 => GgufValueType::Int32,
            6 => GgufValueType::Float32,
            7 => GgufValueType::Bool,
            8 => GgufValueType::String,
            9 => GgufValueType::Array,
            10 => GgufValueType::Uint64,
            11 => GgufValueType::Int64,
            12 => GgufValueType::Float64,
            other => {
                return Err(FrameError::Format(format!(
                    "unknown gguf value type {other}"
                )))
            }
        })
    }
}

/// 张量表条目。
#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    pub offset: u64,
}

pub struct GgufFormat;

impl GgufFormat {
    /// 校验魔数并读出 `(version, tensor_count, kv_count)`。
    pub fn header(bytes: &[u8]) -> Result<(u32, u64, u64)> {
        if bytes.len() < 24 {
            return Err(FrameError::Format("gguf: header too short".into()));
        }
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        if magic != GGUF_MAGIC {
            return Err(FrameError::Format("gguf: bad magic".into()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let tensor_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let kv_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        Ok((version, tensor_count, kv_count))
    }

    /// 按对齐要求计算填充字节数。
    pub fn padding(offset: usize, alignment: usize) -> usize {
        let rem = offset % alignment;
        if rem == 0 {
            0
        } else {
            alignment - rem
        }
    }
}

impl WeightFormat for GgufFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::Gguf
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let (version, tensor_count, kv_count) = Self::header(bytes)?;
        let mut bag = WeightBag::new(FormatKind::Gguf);
        bag.set_metadata("gguf.version", version.to_string());
        bag.set_metadata("gguf.tensors", tensor_count.to_string());
        bag.set_metadata("gguf.kv", kv_count.to_string());
        // KV 段与张量表解析为适配点；数据段对齐加载。
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        let tensor_count = bag.entries().count() as u64;
        out.extend_from_slice(&tensor_count.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // kv_count 占位
        Ok(())
    }
}
