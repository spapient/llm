//! 分片清单：`weight_map` 解析与多分片权重包归并。
//!
//! 清单只决定分片顺序与归属，不进容器描述符登记拓扑；跨分片重名在归并期拒绝，
//! 与条目重名判据一致。清单字节的 JSON 合法不代表条目表合法，归并时仍逐条走 `insert` 校验。

use crate::std::error::{FrameError, Result};
use crate::std::json::{encode, parse, Json};
use crate::weight::{entry_bytes, validate_name, WeightBag, WeightEntry};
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

/// 分片清单：按文件名升序排列的分片引用表，另张量名 → 分片文件反查路由表。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardManifest {
    shards: Vec<ShardRef>,
    route: HashMap<String, String>,
}

impl ShardManifest {
    /// 解析 `weight_map` 清单 JSON；`metadata` 段忽略。
    ///
    /// # Errors
    /// 非 UTF-8、JSON 文法错误、根 / `weight_map` 非对象、文件取值非字符串、张量路径非法
    /// 或同一张量登记到多个分片时返回 [`FrameError::Format`]。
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
        let mut route: HashMap<String, String> = HashMap::new();
        for (tensor, file) in entries {
            validate_name(tensor)?;
            let file = file
                .as_str()
                .ok_or_else(|| FrameError::Format("shard: file entry not a string".into()))?;
            if route.insert(tensor.clone(), file.to_string()).is_some() {
                return Err(FrameError::Format(format!(
                    "shard: entry '{tensor}' listed in multiple shards"
                )));
            }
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

        Ok(Self { shards, route })
    }

    /// 分片引用表，按文件名升序。
    #[must_use]
    pub fn shards(&self) -> &[ShardRef] {
        &self.shards
    }

    /// 按张量名反查归属分片文件名；清单未登记返回 `None`。
    #[must_use]
    pub fn route(&self, name: &str) -> Option<&str> {
        self.route.get(name).map(String::as_str)
    }

    /// 清单登记名集与已加载权重包条目名集双向对账：清单有而包内缺失、包内有而清单未登记
    /// 均拒绝。归并门面在装载后调用；纯校验不改动包内条目。
    ///
    /// # Errors
    /// 任一侧存在对方未登记的条目时返回 [`FrameError::Format`]。
    pub fn verify_entries(&self, bag: &WeightBag) -> Result<()> {
        let bag_names: HashSet<&str> = bag.names().map(String::as_str).collect();
        for name in self.route.keys() {
            if !bag_names.contains(name.as_str()) {
                return Err(FrameError::Format(format!(
                    "shard: entry '{name}' missing in loaded shards"
                )));
            }
        }
        for name in bag.names() {
            if !self.route.contains_key(name.as_str()) {
                return Err(FrameError::Format(format!(
                    "shard: entry '{name}' not listed in index"
                )));
            }
        }
        Ok(())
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

/// 分片打包结果：分片文件名与其权重包。
#[derive(Clone, Debug)]
pub struct ShardPack {
    /// 分片文件名（含扩展名，清单 `weight_map` 取值与之对齐）。
    pub file: String,
    /// 本分片权重包；条目名与元数据取自原包。
    pub bag: WeightBag,
}

/// 按条目驻留字节贪心打包：条目按名序遍历，当前片累计不超阈值即追加，否则另起新片；
/// 单条目超阈值仍独立成片（不拆张量）。`max_shard_bytes == 0` 表示不按字节切分，全部归一片。
///
/// 文件名规则：`{stem}-{序号:0width$}.{ext}`，序号宽度按片总数取整。
///
/// # Errors
/// 条目名 / 形状校验失败时随 [`WeightBag::insert`] 返回 [`FrameError`]。
pub fn split_bag(
    bag: &WeightBag,
    max_shard_bytes: usize,
    stem: &str,
    ext: &str,
) -> Result<Vec<ShardPack>> {
    let mut ordered: Vec<(&String, &WeightEntry)> = bag.entries().collect();
    ordered.sort_by_key(|(name, _)| *name);

    let mut groups: Vec<Vec<(&String, &WeightEntry)>> = Vec::new();
    let mut current: Vec<(&String, &WeightEntry)> = Vec::new();
    let mut current_bytes = 0usize;

    for (name, entry) in ordered {
        let bytes = entry_bytes(entry);
        let fits = max_shard_bytes == 0
            || current.is_empty()
            || current_bytes.saturating_add(bytes) <= max_shard_bytes;
        if !fits {
            groups.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push((name, entry));
        current_bytes = current_bytes.saturating_add(bytes);
    }
    if !current.is_empty() {
        groups.push(current);
    }

    let total = groups.len();
    let width = total.to_string().len();
    let mut packs = Vec::with_capacity(total);
    for (index, group) in groups.iter().enumerate() {
        let mut shard = WeightBag::empty_like(bag);
        for (name, entry) in group {
            shard.insert((*name).clone(), (*entry).clone())?;
        }
        let seq = index + 1;
        let file = format!("{stem}-{seq:0width$}.{ext}");
        packs.push(ShardPack { file, bag: shard });
    }
    Ok(packs)
}

/// 档案默认阈值分片门面：单片上限取 [`crate::weight::config::shard_max_shard_bytes`]；
/// 需要显式阈值（测试 / 定向切分）时仍走 [`split_bag`]。
///
/// # Errors
/// 条目名 / 形状校验失败时随 [`split_bag`] 返回 [`FrameError`]。
pub fn split_bag_archived(bag: &WeightBag, stem: &str, ext: &str) -> Result<Vec<ShardPack>> {
    split_bag(
        bag,
        crate::weight::config::shard_max_shard_bytes(),
        stem,
        ext,
    )
}

/// 生成分片清单 `weight_map` JSON：张量名 → 分片文件名；另记 `metadata.total_size`（工件字节总和）。
/// 对象键序列化时排序，同份打包产出确定性清单字节。
#[must_use]
pub fn encode_index(packs: &[ShardPack]) -> Vec<u8> {
    let mut map: HashMap<String, Json> = HashMap::new();
    let mut metadata: HashMap<String, Json> = HashMap::new();
    let mut total_size = 0u64;
    for pack in packs {
        for (name, entry) in pack.bag.entries() {
            map.insert(name.clone(), Json::Str(pack.file.clone()));
            total_size = total_size.saturating_add(entry_bytes(entry) as u64);
        }
    }
    metadata.insert("total_size".to_string(), Json::Num(total_size as f64));
    let mut root: HashMap<String, Json> = HashMap::new();
    root.insert("weight_map".to_string(), Json::Obj(map));
    root.insert("metadata".to_string(), Json::Obj(metadata));
    encode(&Json::Obj(root)).into_bytes()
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

        let out = out.get_or_insert_with(|| WeightBag::empty_like(bag));

        for (name, entry) in bag.entries() {
            if !seen.insert(name.clone()) {
                return Err(FrameError::Format(format!(
                    "shard: duplicate entry '{name}' across shards"
                )));
            }
            out.insert(name.clone(), entry.clone())?;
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

    crate::rstest!(manifest_routes_entry_to_shard_file, [] {
        let manifest = ShardManifest::parse(&two_shard_index()).expect("parse");
        assert_eq!(manifest.route("w.a"), Some("a.safetensors"));
        assert_eq!(manifest.route("w.b"), Some("b.safetensors"));
        assert_eq!(manifest.route("w.missing"), None);
    });

    crate::rstest!(manifest_rejects_entry_listed_in_two_shards, [] {
        assert!(ShardManifest::parse(
            br#"{"weight_map": {"w.x": "a.safetensors", "w.x": "b.safetensors"}}"#
        )
        .is_err());
    });

    crate::rstest!(manifest_verify_entries_rejects_missing_and_extra, [] {
        let manifest = ShardManifest::parse(&two_shard_index()).expect("parse");

        let partial = bag("w.a");
        assert!(manifest.verify_entries(&partial).is_err());

        let mut complete = bag("w.a");
        let b_entry = bag("w.b").get("w.b").expect("b").clone();
        complete.insert("w.b", b_entry).expect("b");
        assert!(manifest.verify_entries(&complete).is_ok());

        let mut extra = complete.clone();
        let x_entry = bag("w.x").get("w.x").expect("x").clone();
        extra.insert("w.extra", x_entry).expect("extra");
        assert!(manifest.verify_entries(&extra).is_err());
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

    crate::rstest!(split_encodes_index_and_merge_roundtrips, [] {
        use crate::test::read_f32;
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w.a",
            WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])),
        )
        .expect("a");
        bag.insert(
            "w.b",
            WeightEntry::new(fixture_f32(&[2], &[3.0, 4.0])),
        )
        .expect("b");
        bag.insert(
            "w.c",
            WeightEntry::new(fixture_f32(&[2], &[5.0, 6.0])),
        )
        .expect("c");

        // 每片至多 8 字节（单条目大小）→ 三条目各成片。
        let packs = split_bag(&bag, 8, "model", "l2mf").expect("split");
        assert_eq!(packs.len(), 3);

        let index = encode_index(&packs);
        let manifest = ShardManifest::parse(&index).expect("parse index");
        let shards: Vec<(&str, &WeightBag)> =
            packs.iter().map(|p| (p.file.as_str(), &p.bag)).collect();
        let merged = merge_shards(&manifest, &shards).expect("merge");

        let mut names: Vec<String> = merged.names().cloned().collect();
        names.sort();
        assert_eq!(names, vec!["w.a", "w.b", "w.c"]);
        for (name, expect) in [
            ("w.a", vec![1.0, 2.0]),
            ("w.b", vec![3.0, 4.0]),
            ("w.c", vec![5.0, 6.0]),
        ] {
            let entry = merged.get(name).expect("entry");
            assert_eq!(read_f32(&entry.tensor), expect);
        }
    });

    crate::rstest!(split_zero_threshold_keeps_single_shard, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "a",
            WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])),
        )
        .expect("a");
        bag.insert(
            "b",
            WeightEntry::new(fixture_f32(&[2], &[3.0, 4.0])),
        )
        .expect("b");
        let packs = split_bag(&bag, 0, "model", "l2mf").expect("split");
        assert_eq!(packs.len(), 1);
    });

    crate::rstest!(archived_split_uses_config_default_threshold, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "a",
            WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])),
        )
        .expect("a");
        bag.insert(
            "b",
            WeightEntry::new(fixture_f32(&[2], &[3.0, 4.0])),
        )
        .expect("b");
        let packs = split_bag_archived(&bag, "model", "l2mf").expect("archived split");
        assert_eq!(packs.len(), 1);
    });

    crate::rstest!(index_bytes_are_deterministic, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "b",
            WeightEntry::new(fixture_f32(&[1], &[1.0])),
        )
        .expect("b");
        bag.insert(
            "a",
            WeightEntry::new(fixture_f32(&[1], &[2.0])),
        )
        .expect("a");
        let packs = split_bag(&bag, 0, "model", "l2mf").expect("split");
        assert_eq!(encode_index(&packs), encode_index(&packs));
    });

    crate::rstest!(split_isolates_oversized_entry_in_own_shard, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "small",
            WeightEntry::new(fixture_f32(&[1], &[1.0])),
        )
        .expect("small");
        bag.insert(
            "big",
            WeightEntry::new(fixture_f32(&[4], &[1.0, 2.0, 3.0, 4.0])),
        )
        .expect("big");
        // 阈值 5B：small 单独成片，big 超阈值独立成片。
        let packs = split_bag(&bag, 5, "model", "l2mf").expect("split");
        assert_eq!(packs.len(), 2);
    });
}
