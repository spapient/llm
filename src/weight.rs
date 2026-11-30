//! 权重包：命名张量集合 + 量化元信息 + 分片元信息 + 自由形式元数据。
//!
//! 职责：
//! - 作为模型 / 检查点与磁盘格式之间的中间表示；
//! - 支持按并行维度切片加载（张量 / 流水并行分片）；
//! - 惰性加载锚点：条目持有视图，字节段由格式层 mmap 托管。
//!
//! 本结构只承载中性数据；具体格式编解码契约与分派在 [`crate::format`]，避免 weight
//! 与 format 双向直连。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 支持的格式族；标签记录权重包的来源 / 目标格式，编解码实现见 [`crate::format`]。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum FormatKind {
    #[default]
    L2m,
    SafeTensors,
    Gguf,
}

impl FormatKind {
    pub fn magic(self) -> Option<&'static [u8]> {
        match self {
            FormatKind::Gguf => Some(b"GGUF"),
            FormatKind::L2m => Some(b"L2MF"),
            FormatKind::SafeTensors => None,
        }
    }
}

/// 量化块元信息。块布局字段从注册 [`QuantCodec`](crate::dtype::codec::QuantCodec)
/// 派生，不在权重层手抄，避免与 codec 登记表漂移。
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

impl QuantMeta {
    /// 按精度从 codec 注册表派生块元信息；非量化精度返回 `None`。
    pub fn for_dtype(dtype: DType, group_size: usize) -> Option<Self> {
        crate::dtype::codec::codec(dtype).map(|codec| Self {
            dtype,
            block_len: codec.block_len(),
            block_bytes: codec.block_bytes(),
            group_size,
        })
    }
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

    /// 全部自由形式元数据（格式层清单往返用）。
    pub fn metadata_map(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// 按维度切出本 rank 的分片视图（零拷贝切片，不复制权重字节）。
    pub fn slice_shard(&self, dim: usize, rank: u32, world: u32) -> Result<WeightBag> {
        if world == 0 {
            return Err(FrameError::InvalidState("shard world must be > 0".into()));
        }
        if rank >= world {
            return Err(FrameError::InvalidState(format!(
                "shard rank {rank} out of range for world {world}"
            )));
        }
        let world_n = world as usize;
        let rank_n = rank as usize;
        let mut out = WeightBag::new(self.format);
        for (name, entry) in &self.tensors {
            let size = entry.tensor.shape().dim_checked(dim)?;
            let chunk = size.div_ceil(world_n);
            let start = rank_n
                .checked_mul(chunk)
                .ok_or_else(|| FrameError::InvalidState("shard start overflow".into()))?;
            let end = start
                .checked_add(chunk)
                .ok_or_else(|| FrameError::InvalidState("shard end overflow".into()))?;
            let end = end.min(size);
            let tensor = entry.tensor.slice(dim, start, end)?;
            let mut shard_entry = WeightEntry::new(tensor);
            shard_entry.quant = entry.quant.clone();
            shard_entry.shard = Some(ShardMeta { dim, rank, world });
            out.insert(name.clone(), shard_entry);
        }
        out.metadata = self.metadata.clone();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::{assert_dims, fixture_view};

    crate::rstest!(insert_and_lookup, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "weight",
            WeightEntry::new(fixture_view(&[2, 3]).expect("view")),
        );
        assert!(bag.get("weight").is_some());
        assert!(bag.names().any(|n| n == "weight"));
    });

    crate::rstest!(metadata_roundtrip, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.set_metadata("arch", "test");
        assert_eq!(bag.metadata("arch"), Some("test"));
    });

    crate::rstest!(slice_shard_split_first_dim, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w",
            WeightEntry::new(fixture_view(&[4, 2]).expect("view")),
        );

        let rank0 = bag.slice_shard(0, 0, 2).expect("shard 0");
        let rank1 = bag.slice_shard(0, 1, 2).expect("shard 1");

        let e0 = rank0.get("w").expect("entry 0");
        let e1 = rank1.get("w").expect("entry 1");
        assert_dims(&e0.tensor, &[2, 2]);
        assert_dims(&e1.tensor, &[2, 2]);
        assert_eq!(e0.shard.expect("shard").rank, 0);
        assert_eq!(e1.shard.expect("shard").world, 2);
    });

    crate::rstest!(slice_shard_rejects_zero_world, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w",
            WeightEntry::new(fixture_view(&[4, 2]).expect("view")),
        );
        assert!(bag.slice_shard(0, 0, 0).is_err());
    });

    crate::rstest!(quant_meta_derived_from_codec, [] {
        let meta = QuantMeta::for_dtype(DType::Q8_0, 64).expect("registered codec");
        assert_eq!(meta.block_len, 32);
        assert_eq!(meta.block_bytes, 34);
        assert_eq!(meta.group_size, 64);
        assert!(QuantMeta::for_dtype(DType::F32, 0).is_none());
    });

    crate::rstest!(slice_shard_rejects_rank_out_of_range, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w",
            WeightEntry::new(fixture_view(&[4, 2]).expect("view")),
        );
        assert!(bag.slice_shard(0, 2, 2).is_err());
        assert!(bag.slice_shard(0, 3, 2).is_err());
    });
}
