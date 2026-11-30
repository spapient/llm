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
use crate::format::{
    align_up, host_payload, view_from_bytes, FormatKind, WeightFormat, DEFAULT_ALIGNMENT,
};
use crate::std::error::{FrameError, Result};
use crate::std::json::{encode, parse, Json};
use crate::weight::{QuantMeta, WeightBag, WeightEntry};
use std::collections::HashMap;

pub(crate) const L2M_MAGIC: &[u8; 4] = b"L2MF";
pub(crate) const L2M_VERSION: u32 = 1;
pub(crate) const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

/// 文件级自描述清单。
#[derive(Clone, Debug, Default)]
pub(crate) struct L2mManifest {
    pub(crate) architecture: String,
    pub(crate) quant_scheme: String,
    pub(crate) group_size: usize,
    pub(crate) alignment: usize,
    pub(crate) shard_dim: Option<usize>,
    pub(crate) checksum_algo: String,
    pub(crate) metadata: HashMap<String, String>,
}

/// 条目元信息（不含字节本体）。
#[derive(Clone, Debug)]
pub(crate) struct L2mEntry {
    pub(crate) name: String,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
    pub(crate) block_len: usize,
    pub(crate) block_bytes: usize,
    pub(crate) group_size: usize,
    pub(crate) offsets: [usize; 2],
    pub(crate) checksum: u32,
}

pub(crate) struct L2mFormat;

impl L2mFormat {
    /// 校验魔数与版本，返回 manifest 之后的游标位置。
    pub(crate) fn header(bytes: &[u8]) -> Result<(usize, u32)> {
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

    /// 按对齐要求计算填充字节数。
    fn padding(offset: usize, alignment: usize) -> usize {
        align_up(offset, alignment) - offset
    }

    /// FNV-1a 32 位校验和；无外部依赖，条目字节损坏可被检出。
    fn checksum(bytes: &[u8]) -> u32 {
        let mut hash = 0x811C_9DC5u32;
        for b in bytes {
            hash ^= *b as u32;
            hash = hash.wrapping_mul(0x0100_0193);
        }
        hash
    }
}

impl WeightFormat for L2mFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::L2m
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let (after_manifest, version) = Self::header(bytes)?;
        let manifest_len = crate::format::le_u64(bytes, 8, "l2mf manifest_len")? as usize;
        let manifest_text = std::str::from_utf8(&bytes[16..16 + manifest_len])
            .map_err(|_| FrameError::Format("l2mf: manifest not utf-8".into()))?;
        let manifest = manifest_from_json(&parse(manifest_text)?)?;

        let mut cursor = after_manifest;
        let tensor_count = crate::format::le_u64(bytes, cursor, "l2mf tensor_count")? as usize;
        cursor += 8;

        let mut entries = Vec::with_capacity(tensor_count);
        let mut seen: HashMap<String, ()> = HashMap::new();
        for _ in 0..tensor_count {
            let entry = read_entry(bytes, &mut cursor)?;
            if seen.insert(entry.name.clone(), ()).is_some() {
                return Err(FrameError::Format(format!(
                    "l2mf: duplicate tensor '{}'",
                    entry.name
                )));
            }
            entries.push(entry);
        }

        let alignment = manifest.alignment.max(1);
        let data_start = cursor + Self::padding(cursor, alignment);
        if data_start > bytes.len() {
            return Err(FrameError::Format(
                "l2mf: data segment overruns body".into(),
            ));
        }

        let intervals: Vec<(String, u64, u64)> = entries
            .iter()
            .map(|entry| {
                (
                    entry.name.clone(),
                    entry.offsets[0] as u64,
                    entry.offsets[1] as u64,
                )
            })
            .collect();
        crate::weight::validate_intervals(&intervals, 0)?;
        let data = &bytes[data_start..];

        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.set_metadata("l2mf.version", version.to_string());
        for (key, value) in &manifest.metadata {
            bag.set_metadata(key, value);
        }

        for entry in entries {
            let [begin, end] = entry.offsets;
            if begin > end || end > data.len() {
                return Err(FrameError::Format(format!(
                    "l2mf: offset out of bounds for '{}'",
                    entry.name
                )));
            }
            let slice = data[begin..end].to_vec();
            if Self::checksum(&slice) != entry.checksum {
                return Err(FrameError::Format(format!(
                    "l2mf: checksum mismatch for '{}'",
                    entry.name
                )));
            }
            let view = view_from_bytes(entry.dtype, &entry.shape, slice)?;
            let mut restored = WeightEntry::new(view);
            if entry.block_len > 0 {
                restored.quant = Some(QuantMeta {
                    dtype: entry.dtype,
                    block_len: entry.block_len,
                    block_bytes: entry.block_bytes,
                    group_size: entry.group_size,
                });
            }
            bag.insert(entry.name, restored)?;
        }
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let manifest = manifest_from_bag(bag);
        let manifest_text = encode(&manifest_to_json(&manifest));
        let alignment = manifest.alignment.max(1);

        // 第一遍：取字节、算校验和、按对齐排布数据段偏移。
        let mut planned: Vec<(L2mEntry, Vec<u8>)> = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, entry) in bag.entries() {
            let (dtype, shape, bytes) = host_payload(entry)?;
            let meta = QuantMeta::from(entry);
            let pad = Self::padding(data.len(), alignment);
            data.extend(std::iter::repeat_n(0u8, pad));
            let begin = data.len();
            let end = begin + bytes.len();
            data.extend_from_slice(&bytes);
            planned.push((
                L2mEntry {
                    name: name.clone(),
                    dtype,
                    shape,
                    block_len: meta.block_len,
                    block_bytes: meta.block_bytes,
                    group_size: meta.group_size,
                    offsets: [begin, end],
                    checksum: Self::checksum(&bytes),
                },
                bytes,
            ));
        }

        out.extend_from_slice(L2M_MAGIC);
        out.extend_from_slice(&L2M_VERSION.to_le_bytes());
        out.extend_from_slice(&(manifest_text.len() as u64).to_le_bytes());
        out.extend_from_slice(manifest_text.as_bytes());
        out.extend_from_slice(&(planned.len() as u64).to_le_bytes());

        let mut table = Vec::new();
        for (entry, _) in &planned {
            write_entry(entry, &mut table);
        }
        out.extend_from_slice(&table);

        let pad = Self::padding(out.len(), alignment);
        out.extend(std::iter::repeat_n(0u8, pad));
        out.extend_from_slice(&data);
        Ok(())
    }
}

fn manifest_from_bag(bag: &WeightBag) -> L2mManifest {
    let metadata = bag.metadata_map().clone();
    let architecture = metadata
        .get("arch")
        .cloned()
        .unwrap_or_else(|| "unknown".into());
    let quant_scheme = metadata
        .get("quant_scheme")
        .cloned()
        .unwrap_or_else(|| "none".into());
    let group_size = metadata
        .get("group_size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let alignment = metadata
        .get("alignment")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_ALIGNMENT);
    let shard_dim = metadata.get("shard_dim").and_then(|s| s.parse().ok());
    L2mManifest {
        architecture,
        quant_scheme,
        group_size,
        alignment,
        shard_dim,
        checksum_algo: "fnv1a32".into(),
        metadata,
    }
}

fn manifest_to_json(manifest: &L2mManifest) -> Json {
    let metadata: HashMap<String, Json> = manifest
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), Json::Str(v.clone())))
        .collect();
    Json::Obj(HashMap::from([
        (
            "architecture".into(),
            Json::Str(manifest.architecture.clone()),
        ),
        (
            "quant_scheme".into(),
            Json::Str(manifest.quant_scheme.clone()),
        ),
        ("group_size".into(), Json::Num(manifest.group_size as f64)),
        ("alignment".into(), Json::Num(manifest.alignment as f64)),
        (
            "shard_dim".into(),
            manifest
                .shard_dim
                .map(|d| Json::Num(d as f64))
                .unwrap_or(Json::Null),
        ),
        (
            "checksum_algo".into(),
            Json::Str(manifest.checksum_algo.clone()),
        ),
        ("metadata".into(), Json::Obj(metadata)),
    ]))
}

fn manifest_from_json(value: &Json) -> Result<L2mManifest> {
    let architecture = value
        .get("architecture")
        .and_then(Json::as_str)
        .unwrap_or("unknown")
        .to_string();
    let quant_scheme = value
        .get("quant_scheme")
        .and_then(Json::as_str)
        .unwrap_or("none")
        .to_string();
    let group_size = value
        .get("group_size")
        .and_then(Json::as_usize)
        .unwrap_or(0);
    let alignment = value
        .get("alignment")
        .and_then(Json::as_usize)
        .unwrap_or(DEFAULT_ALIGNMENT);
    let shard_dim = value.get("shard_dim").and_then(Json::as_usize);
    let checksum_algo = value
        .get("checksum_algo")
        .and_then(Json::as_str)
        .unwrap_or("fnv1a32")
        .to_string();
    let metadata = value
        .get("metadata")
        .and_then(Json::as_obj)
        .map(|map| {
            map.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();
    Ok(L2mManifest {
        architecture,
        quant_scheme,
        group_size,
        alignment,
        shard_dim,
        checksum_algo,
        metadata,
    })
}

fn write_entry(entry: &L2mEntry, out: &mut Vec<u8>) {
    out.extend_from_slice(&(entry.name.len() as u64).to_le_bytes());
    out.extend_from_slice(entry.name.as_bytes());
    out.push(entry.dtype as u8);
    out.push(entry.shape.len() as u8);
    for dim in &entry.shape {
        out.extend_from_slice(&(*dim as u64).to_le_bytes());
    }
    out.extend_from_slice(&(entry.block_len as u32).to_le_bytes());
    out.extend_from_slice(&(entry.block_bytes as u32).to_le_bytes());
    out.extend_from_slice(&(entry.group_size as u32).to_le_bytes());
    out.extend_from_slice(&entry.offsets[0].to_le_bytes());
    out.extend_from_slice(&entry.offsets[1].to_le_bytes());
    out.extend_from_slice(&entry.checksum.to_le_bytes());
}

fn read_entry(bytes: &[u8], cursor: &mut usize) -> Result<L2mEntry> {
    let name_len = crate::format::le_u64(bytes, *cursor, "l2mf name_len")? as usize;
    *cursor += 8;
    if *cursor + name_len > bytes.len() {
        return Err(FrameError::Format("l2mf: name overruns body".into()));
    }
    let name = std::str::from_utf8(&bytes[*cursor..*cursor + name_len])
        .map_err(|_| FrameError::Format("l2mf: name not utf-8".into()))?
        .to_string();
    *cursor += name_len;

    let dtype = DType::from_repr(at(bytes, cursor)?)
        .ok_or_else(|| FrameError::Format("l2mf: unknown dtype tag".into()))?;
    *cursor += 1;
    let rank = at(bytes, cursor)? as usize;
    *cursor += 1;
    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        let dim = crate::format::le_u64(bytes, *cursor, "l2mf dim")? as usize;
        *cursor += 8;
        shape.push(dim);
    }

    let block_len = crate::format::le_u32(bytes, *cursor, "l2mf block_len")? as usize;
    *cursor += 4;
    let block_bytes = crate::format::le_u32(bytes, *cursor, "l2mf block_bytes")? as usize;
    *cursor += 4;
    let group_size = crate::format::le_u32(bytes, *cursor, "l2mf group_size")? as usize;
    *cursor += 4;
    let begin = crate::format::le_u64(bytes, *cursor, "l2mf offset")? as usize;
    *cursor += 8;
    let end = crate::format::le_u64(bytes, *cursor, "l2mf offset")? as usize;
    *cursor += 8;
    let checksum = crate::format::le_u32(bytes, *cursor, "l2mf checksum")?;
    *cursor += 4;

    Ok(L2mEntry {
        name,
        dtype,
        shape,
        block_len,
        block_bytes,
        group_size,
        offsets: [begin, end],
        checksum,
    })
}

fn at(bytes: &[u8], cursor: &mut usize) -> Result<u8> {
    let value = bytes
        .get(*cursor)
        .copied()
        .ok_or_else(|| FrameError::Format("l2mf: truncated entry".into()))?;
    Ok(value)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::{fixture_f32, read_f32};

    fn bag() -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("w.a", WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])))
            .expect("valid name");
        bag.insert(
            "w.b",
            WeightEntry::new(fixture_f32(&[2, 2], &[3.0, 4.0, 5.0, 6.0])),
        )
        .expect("valid name");
        bag.set_metadata("arch", "llm2-test");
        bag.set_metadata("quant_scheme", "fp32");
        bag.set_metadata("group_size", "64");
        bag
    }

    crate::rstest!(l2mf_roundtrip_values_shapes_and_metadata, [] {
        let mut bytes = Vec::new();
        L2mFormat.write(&bag(), &mut bytes).expect("write");
        let back = L2mFormat.read(&bytes).expect("read");

        let a = read_f32(&back.get("w.a").expect("entry").tensor);
        let b = read_f32(&back.get("w.b").expect("entry").tensor);
        assert_eq!(a, vec![1.0, 2.0]);
        assert_eq!(b, vec![3.0, 4.0, 5.0, 6.0]);
        assert_eq!(back.get("w.b").expect("entry").tensor.shape().dims(), &[2, 2]);
        assert_eq!(back.metadata("arch"), Some("llm2-test"));
        assert_eq!(back.metadata("quant_scheme"), Some("fp32"));
        assert_eq!(back.metadata("group_size"), Some("64"));
    });

    crate::rstest!(l2mf_checksum_detects_corruption, [] {
        let mut bytes = Vec::new();
        L2mFormat.write(&bag(), &mut bytes).expect("write");
        // 翻转数据段最后一个字节；条目校验和应不匹配。
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        assert!(L2mFormat.read(&bytes).is_err());
    });

    crate::rstest!(l2mf_rejects_bad_magic, [] {
        let mut bytes = Vec::new();
        L2mFormat.write(&bag(), &mut bytes).expect("write");
        bytes[0..4].copy_from_slice(b"XXXX");
        assert!(L2mFormat.read(&bytes).is_err());
    });

    crate::rstest!(l2mf_rejects_truncated_manifest, [] {
        let mut bytes = Vec::new();
        L2mFormat.write(&bag(), &mut bytes).expect("write");
        bytes.truncate(20);
        assert!(L2mFormat.read(&bytes).is_err());
    });
}
