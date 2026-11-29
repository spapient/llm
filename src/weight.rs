//! 权重包：命名张量集合 + 量化元信息 + 分片元信息 + 自由形式元数据。
//!
//! 职责：
//! - 作为模型 / 检查点与磁盘格式之间的中间表示；
//! - 支持按并行维度切片加载（张量 / 流水并行分片）；
//! - 惰性加载锚点：条目持有视图，字节段由格式层 mmap 托管。

use crate::dtype::DType;
use crate::format::{detect, FormatKind, WeightFormat};
use crate::format::{gguf, own, safe_tensors};
use crate::std::error::Result;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 量化块元信息。
#[derive(Clone, Debug)]
pub struct QuantMeta {
    pub dtype: DType,
    /// 块内权重数。
    pub block_len: usize,
    /// 块字节数。
    pub block_bytes: usize,
    /// 分组量化的组大小（逐通道 / 组wise）。
    pub group_size: usize,
}

/// 张量分片定位：沿 `dim` 切到 `rank/world` 份。
#[derive(Clone, Copy, Debug)]
pub struct ShardMeta {
    pub dim: usize,
    pub rank: u32,
    pub world: u32,
}

#[derive(Clone, Debug)]
pub struct WeightEntry {
    pub tensor: TensorView,
    pub quant: Option<QuantMeta>,
    pub shard: Option<ShardMeta>,
}

impl WeightEntry {
    pub fn new(tensor: TensorView) -> Self {
        Self {
            tensor,
            quant: None,
            shard: None,
        }
    }
}

/// 命名权重集合。
#[derive(Clone, Debug, Default)]
pub struct WeightBag {
    tensors: HashMap<String, WeightEntry>,
    metadata: HashMap<String, String>,
    format: FormatKind,
}

impl WeightBag {
    pub fn new(format: FormatKind) -> Self {
        Self {
            tensors: HashMap::new(),
            metadata: HashMap::new(),
            format,
        }
    }

    pub fn format(&self) -> FormatKind {
        self.format
    }

    pub fn insert(&mut self, name: impl Into<String>, entry: WeightEntry) {
        self.tensors.insert(name.into(), entry);
    }

    pub fn get(&self, name: &str) -> Option<&WeightEntry> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn entries(&self) -> impl Iterator<Item = (&String, &WeightEntry)> {
        self.tensors.iter()
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    /// 按维度切出本 rank 的分片视图（零拷贝切片，不复制权重字节）。
    pub fn slice_shard(&self, dim: usize, rank: u32, world: u32) -> Result<WeightBag> {
        let mut out = WeightBag::new(self.format);
        for (name, entry) in &self.tensors {
            let size = entry.tensor.shape().dim(dim);
            let chunk = size.div_ceil(world as usize);
            let start = (rank as usize) * chunk;
            let end = (start + chunk).min(size);
            let tensor = entry.tensor.slice(dim, start, end)?;
            let mut shard_entry = WeightEntry::new(tensor);
            shard_entry.quant = entry.quant.clone();
            shard_entry.shard = Some(ShardMeta { dim, rank, world });
            out.insert(name.clone(), shard_entry);
        }
        out.metadata = self.metadata.clone();
        Ok(out)
    }

    /// 按文件头自动识别并读取。
    pub fn load(bytes: &[u8]) -> Result<WeightBag> {
        let kind = detect(bytes)?;
        Self::load_as(kind, bytes)
    }

    pub fn load_as(kind: FormatKind, bytes: &[u8]) -> Result<WeightBag> {
        match kind {
            FormatKind::SafeTensors => safe_tensors::SafeTensorsFormat.read(bytes),
            FormatKind::Gguf => gguf::GgufFormat.read(bytes),
            FormatKind::L2m => own::L2mFormat.read(bytes),
        }
    }

    /// 以指定格式写出。
    pub fn save(&self, kind: FormatKind, out: &mut Vec<u8>) -> Result<()> {
        match kind {
            FormatKind::SafeTensors => safe_tensors::SafeTensorsFormat.write(self, out),
            FormatKind::Gguf => gguf::GgufFormat.write(self, out),
            FormatKind::L2m => own::L2mFormat.write(self, out),
        }
    }
}
