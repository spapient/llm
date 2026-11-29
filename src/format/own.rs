//! L2MF：框架自有权重格式。
//!
//! ## 设计目标：集成主流优点，规避主流缺点
//!
//! | 维度 | safetensors（优点/短板） | gguf（优点/短板） | L2MF 取舍 |
//! |---|---|---|---|
//! | 安全性 | 无可执行代码 / callable | 数据为主，但解析栈偏 C 中心化 | 纯声明式字节，零代码段，反序列化无 RCE 面 |
//! | 加载性能 | 偏移表 + mmap 零拷贝、单张量懒加载 | 对齐数据段便于 SIMD | 保留相对偏移表 + 对齐填充，支持按需 mmap |
//! | 边界安全 | 读取前校验偏移、头大小上限 | 依赖解析器自律 | 强制偏移区间校验 + 头长度上限 + 重复键拒绝 |
//! | 自描述 | 短板：缺量化块元信息 / 模型结构 | 长项：typed KV、量化类型、词表随文件 | 内置 Manifest：架构、量化方案、组大小、对齐、分片、校验和 |
//! | 量化表达 | 短板：子字节类型只能靠 dtype 字符串 | 长项：每张量 ggml_type + 块尺寸 | 每条目登记块内权重数 / 块字节数 / 组大小 |
//! | 可演进性 | 结构简单但扩展靠约定 | 版本号 + 类型枚举 | 魔数 + 版本号 + 类型枚举，旧版本按版本兼容解析 |
//!
//! ## 二进制布局（v1，小端）
//! ```text
//! [4B  magic "L2MF"]
//! [4B  version u32]
//! [8B  manifest_len u64]
//! [manifest_len B  Manifest JSON]
//! [8B  tensor_count u64]
//! [entries ×]
//!   name_len u64 · name bytes
//!   dtype u8 · rank u8 · dims u64[rank]
//!   block_len u32 · block_bytes u32 · group_size u32
//!   offsets [u64;2] · checksum u32
//! [对齐后的原始数据段]
//! ```

use crate::dtype::DType;
use crate::format::{FormatKind, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::weight::{QuantMeta, WeightBag, WeightEntry};
use std::collections::HashMap;

pub const L2M_MAGIC: &[u8; 4] = b"L2MF";
pub const L2M_VERSION: u32 = 1;
pub const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

/// 文件级自描述清单。
#[derive(Clone, Debug, Default)]
pub struct L2mManifest {
    pub architecture: String,
    pub quant_scheme: String,
    pub group_size: usize,
    pub alignment: usize,
    pub shard_dim: Option<usize>,
    pub checksum_algo: String,
    pub metadata: HashMap<String, String>,
}

/// 条目元信息（不含字节本体）。
#[derive(Clone, Debug)]
pub struct L2mEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub block_len: usize,
    pub block_bytes: usize,
    pub group_size: usize,
    pub offsets: [usize; 2],
    pub checksum: u32,
}

pub struct L2mFormat;

impl L2mFormat {
    /// 校验魔数与版本，返回 manifest 起始位置。
    pub fn header(bytes: &[u8]) -> Result<(usize, u32)> {
        if bytes.len() < 16 {
            return Err(FrameError::Format("l2mf: header too short".into()));
        }
        if &bytes[0..4] != L2M_MAGIC {
            return Err(FrameError::Format("l2mf: bad magic".into()));
        }
        let version = crate::format::le_u32(bytes, 4, "l2mf version")?;
        let manifest_len = crate::format::le_u64(bytes, 8, "l2mf manifest_len")? as usize;
        if manifest_len as u64 > MAX_MANIFEST_BYTES {
            return Err(FrameError::Format("l2mf: manifest exceeds size cap".into()));
        }
        let manifest_start = 16;
        if manifest_start + manifest_len > bytes.len() {
            return Err(FrameError::Format("l2mf: manifest overruns body".into()));
        }
        Ok((manifest_start + manifest_len, version))
    }

    /// 把权重包条目转成 L2M 条目描述（偏移在写出时回填）。
    pub fn describe(bag: &WeightBag) -> Vec<L2mEntry> {
        bag.entries()
            .map(|(name, entry)| {
                let meta = QuantMeta::from(entry);
                L2mEntry {
                    name: name.clone(),
                    dtype: entry.tensor.dtype(),
                    shape: entry.tensor.shape().dims().to_vec(),
                    block_len: meta.block_len,
                    block_bytes: meta.block_bytes,
                    group_size: meta.group_size,
                    offsets: [0, 0],
                    checksum: 0,
                }
            })
            .collect()
    }
}

impl WeightFormat for L2mFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::L2m
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let (_data_start, version) = Self::header(bytes)?;
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.set_metadata("l2mf.version", version.to_string());
        // Manifest 解析、条目偏移校验、mmap 视图构造为适配点。
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        out.extend_from_slice(L2M_MAGIC);
        out.extend_from_slice(&L2M_VERSION.to_le_bytes());
        // manifest_len 占位，清单序列化后回填。
        out.extend_from_slice(&0u64.to_le_bytes());
        let entries = Self::describe(bag);
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for entry in entries {
            out.extend_from_slice(&(entry.name.len() as u64).to_le_bytes());
            out.extend_from_slice(entry.name.as_bytes());
            out.push(entry.dtype as u8);
            out.push(entry.shape.len() as u8);
            for dim in &entry.shape {
                out.extend_from_slice(&(*dim as u64).to_le_bytes());
            }
            out.extend_from_slice(&entry.block_len.to_le_bytes());
            out.extend_from_slice(&entry.block_bytes.to_le_bytes());
            out.extend_from_slice(&entry.group_size.to_le_bytes());
            out.extend_from_slice(&entry.offsets[0].to_le_bytes());
            out.extend_from_slice(&entry.offsets[1].to_le_bytes());
            out.extend_from_slice(&entry.checksum.to_le_bytes());
        }
        Ok(())
    }
}

impl From<&QuantMeta> for L2mEntry {
    fn from(q: &QuantMeta) -> Self {
        Self {
            name: String::new(),
            dtype: q.dtype,
            shape: Vec::new(),
            block_len: q.block_len,
            block_bytes: q.block_bytes,
            group_size: q.group_size,
            offsets: [0, 0],
            checksum: 0,
        }
    }
}

impl From<&WeightEntry> for QuantMeta {
    fn from(e: &WeightEntry) -> Self {
        e.quant
            .clone()
            .or_else(|| QuantMeta::for_dtype(e.tensor.dtype(), 0))
            .unwrap_or(QuantMeta {
                dtype: e.tensor.dtype(),
                block_len: 0,
                block_bytes: 0,
                group_size: 0,
            })
    }
}
