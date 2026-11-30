//! 分片清单：`weight_map` 解析与多分片权重包归并。
//!
//! 清单只决定分片顺序与归属，不进容器描述符登记拓扑；跨分片重名在归并期拒绝，
//! 与条目重名判据一致。清单字节的 JSON 合法不代表条目表合法，归并时仍逐条走 `insert` 校验。

use crate::std::error::{FrameError, Result};
use crate::std::json::parse;
use crate::weight::{validate_name, WeightBag};
use std::collections::{HashMap, HashSet};

/// 单条分片引用：清单文件名与其归属的张量路径。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardRef {
    file: String,
    tensors: Vec<String>,
}

impl ShardRef {
    /// 分片文件名（清单原始取值，未做路径规范化）。
    #[must_use]
    pub fn file(&self) -> &str {
        &self.file
    }

    /// 清单登记到本分片的张量路径，按字典序排列。
    #[must_use]
    pub fn tensors(&self) -> &[String] {
        &self.tensors
    }
}

/// 分片清单：按文件名升序排列的分片引用表。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardManifest {
    shards: Vec<ShardRef>,
}

impl ShardManifest {
    /// 解析 `weight_map` 清单 JSON；`metadata` 段忽略。
    ///
    /// # Errors
    /// 非 UTF-8、JSON 文法错误、根 / `weight_map` 非对象、文件取值非字符串或张量路径非法时
    /// 返回 [`FrameError::Format`]。
    pub fn parse(index: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(index)
            .map_err(|_| FrameError::Format("shard: index not utf-8".into()))?;
        let root = parse(text)?;
        let map = root
            .get("weight_map")
            .ok_or_else(|| FrameError::Format("shard: weight_map missing".into()))?;
        let entries = map
            .as_obj()
            .ok_or_else(|| FrameError::Format("shard: weight_map not an object".into()))?;

        let mut grouped: HashMap<String, Vec<String>> = HashMap::new();
        for (tensor, file) in entries {
            validate_name(tensor)?;
            let file = file
                .as_str()
                .ok_or_else(|| FrameError::Format("shard: file entry not a string".into()))?;
            grouped
                .entry(file.to_string())
                .or_default()
                .push(tensor.clone());
        }

        let mut shards: Vec<ShardRef> = grouped
            .into_iter()
            .map(|(file, mut tensors)| {
                tensors.sort();
                ShardRef { file, tensors }
            })
            .collect();
        shards.sort_by(|left, right| left.file.cmp(&right.file));

        Ok(Self { shards })
    }

    /// 分片引用表，按文件名升序。
    #[must_use]
    pub fn shards(&self) -> &[ShardRef] {
        &self.shards
    }

    /// 分片总数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.shards.len()
    }

    /// 是否没有登记任何分片。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.shards.is_empty()
    }
}

/// 按清单顺序归并已加载分片，拼接为单一权重包。
///
/// `shards` 为 `(文件名, 权重包)` 对；文件名需与清单 `weight_map` 取值一致。跨分片同名条目
/// 在归并期拒绝。元数据取自首个命中清单的分片。
///
/// # Errors
/// 清单分片缺对应权重包归 [`FrameError::NotFound`]；跨分片重名归 [`FrameError::Format`]。
pub fn merge_shards(manifest: &ShardManifest, shards: &[(&str, &WeightBag)]) -> Result<WeightBag> {
    let mut out: Option<WeightBag> = None;
    let mut seen: HashSet<String> = HashSet::new();

    for shard in manifest.shards() {
        let bag = shards
            .iter()
            .find(|(name, _)| *name == shard.file())
            .map(|(_, bag)| *bag)
            .ok_or_else(|| FrameError::NotFound(shard.file().to_string()))?;

        if out.is_none() {
            let mut seed = WeightBag::new(bag.format());
            for (key, value) in bag.metadata_map() {
                seed.set_metadata(key, value);
            }
            out = Some(seed);
        }
        let out = out.as_mut().expect("seeded above");

        for (name, entry) in bag.entries() {
            if !seen.insert(name.clone()) {
                return Err(FrameError::Format(format!(
                    "shard: duplicate entry '{name}' across shards"
                )));
            }
            out.insert(
                name.clone(),
                crate::weight::WeightEntry {
                    tensor: entry.tensor.clone(),
                    quant: entry.quant.clone(),
                    shard: entry.shard,
                },
            )?;
        }
    }

    Ok(out.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;
    use crate::weight::{FormatKind, WeightBag, WeightEntry};

    fn two_shard_index() -> Vec<u8> {
        r#"{"metadata": {"total_size": 16}, "weight_map": {"w.b": "b.safetensors", "w.a": "a.safetensors"}}"#
            .as_bytes()
            .to_vec()
    }

    fn bag(name: &str) -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(name, WeightEntry::new(fixture_f32(&[1], &[1.0])))
            .expect("valid name");
        bag
    }

    crate::rstest!(manifest_groups_and_sorts_shards, [] {
        let manifest = ShardManifest::parse(&two_shard_index()).expect("parse");
        let files: Vec<&str> = manifest.shards().iter().map(ShardRef::file).collect();
        assert_eq!(files, vec!["a.safetensors", "b.safetensors"]);
        for shard in manifest.shards() {
            let tensors = shard.tensors();
            assert!(tensors.windows(2).all(|w| w[0] <= w[1]));
        }
    });

    crate::rstest!(manifest_rejects_malformed_index, [] {
        assert!(ShardManifest::parse(b"{}").is_err());
        assert!(ShardManifest::parse(br#"{"weight_map": 1}"#).is_err());
        assert!(ShardManifest::parse(b"not json").is_err());
    });

    crate::rstest!(manifest_merge_shards_in_order, [] {
        let manifest = ShardManifest::parse(&two_shard_index()).expect("parse");
        let shards = [
            ("b.safetensors", &bag("w.b")),
            ("a.safetensors", &bag("w.a")),
        ];
        let merged = merge_shards(&manifest, &shards).expect("merge");
        let mut names: Vec<String> = merged.names().cloned().collect();
        names.sort();
        assert_eq!(names, vec!["w.a", "w.b"]);
    });

    crate::rstest!(manifest_missing_file_rejected, [] {
        let manifest = ShardManifest::parse(&two_shard_index()).expect("parse");
        let shards = [("a.safetensors", &bag("w.a"))];
        assert!(merge_shards(&manifest, &shards).is_err());
    });

    crate::rstest!(manifest_duplicate_across_shards_rejected, [] {
        let manifest = ShardManifest::parse(
            br#"{"weight_map": {"w.x": "a.safetensors", "w.y": "b.safetensors"}}"#,
        )
        .expect("parse");
        let shards = [
            ("a.safetensors", &bag("w.x")),
            ("b.safetensors", &bag("w.x")),
        ];
        assert!(merge_shards(&manifest, &shards).is_err());
    });
}
