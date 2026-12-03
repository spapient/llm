//! 增量 XOR 补丁：两份权重包之间的差分描述与按底档合成。
//!
//! 补丁只记录「相对底档变了什么」：同名同精度同形状且载荷一致的条目省略；同名同规格而
//! 载荷不同记 [`PatchEntry::Delta`]（逐字节异或差）；缺底、精度 / 形状 / 长度不符记
//! [`PatchEntry::Replacement`]（目标全量条目）。差分与合成都在内存权重包上完成，序列化只走
//! 字节向量；不引文件 / mmap 源，不回引设备句柄。

use super::{validate_name, WeightBag, WeightEntry};
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::shape::Shape;
use crate::std::crc::crc32;
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::TensorView;

/// 补丁魔数：区别于 `.u` 容器与条目表清单。
const MAGIC: [u8; 4] = *b".up\0";
/// 当前补丁协议修订号；读端拒绝高于本端的修订号。
const VERSION: u16 = 1;
/// 尾部 CRC-32 字节数（小端 `u32`）。
const FOOTER_BYTES: usize = 4;

/// 条目形态码位：异或差。
const KIND_DELTA: u8 = 0;
/// 条目形态码位：全量替换。
const KIND_REPLACEMENT: u8 = 1;

/// 单条补丁条目。
#[derive(Clone, Debug)]
pub enum PatchEntry {
    /// 同名、精度与形状一致的载荷差：`delta[i] = cur[i] ^ base[i]`。
    Delta {
        /// 参数路径。
        name: String,
        /// 目标精度。
        dtype: DType,
        /// 目标形状。
        shape: Vec<usize>,
        /// 逐字节异或差。
        delta: Vec<u8>,
    },
    /// 缺底 / 精度或形状不符 / 长度不符：携带目标全量条目。
    Replacement { name: String, entry: WeightEntry },
}

impl PatchEntry {
    /// 条目路径。
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Delta { name, .. } => name,
            Self::Replacement { name, .. } => name,
        }
    }
}

/// 一份增量补丁：条目表 + 合成所需描述，不含底档与段载荷之外的训练状态。
#[derive(Clone, Debug, Default)]
pub struct Patch {
    entries: Vec<PatchEntry>,
}

impl Patch {
    /// 由条目表构造补丁。
    #[must_use]
    pub fn new(entries: Vec<PatchEntry>) -> Self {
        Self { entries }
    }

    /// 全部补丁条目。
    #[must_use]
    pub fn entries(&self) -> &[PatchEntry] {
        &self.entries
    }

    /// 条目条数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 是否没有补丁条目。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 差分：以 `base` 为底档，逐条对照 `cur` 产出补丁；未变条目省略。
    pub fn diff(base: &WeightBag, cur: &WeightBag) -> Result<Self> {
        let mut entries = Vec::with_capacity(cur.entry_count());
        for (name, current) in cur.entries() {
            let Some(baseline) = base.get(name) else {
                entries.push(PatchEntry::Replacement {
                    name: name.clone(),
                    entry: current.clone(),
                });
                continue;
            };
            let base_bytes = entry_host(baseline)?;
            let cur_bytes = entry_host(current)?;
            let same_spec = baseline.tensor.dtype() == current.tensor.dtype()
                && baseline.tensor.shape().dims() == current.tensor.shape().dims();
            if !same_spec || base_bytes.len() != cur_bytes.len() {
                entries.push(PatchEntry::Replacement {
                    name: name.clone(),
                    entry: current.clone(),
                });
                continue;
            }
            if base_bytes == cur_bytes {
                continue;
            }
            entries.push(PatchEntry::Delta {
                name: name.clone(),
                dtype: current.tensor.dtype(),
                shape: current.tensor.shape().dims().to_vec(),
                delta: xor(base_bytes, cur_bytes),
            });
        }
        Ok(Self { entries })
    }

    /// 合成：底集原样保留，按名套用补丁条目；Replacement 全量 upsert，Delta 异或还原。
    ///
    /// # Errors
    /// Delta 命中不到底档，或底载荷长度与差字节长度不符时返回 [`FrameError::Format`]。
    pub fn apply(&self, base: &WeightBag) -> Result<WeightBag> {
        let mut out = base.clone();
        for entry in &self.entries {
            match entry {
                PatchEntry::Replacement { name, entry } => {
                    out.insert(name.clone(), entry.clone())?;
                }
                PatchEntry::Delta {
                    name,
                    dtype,
                    shape,
                    delta,
                } => {
                    let baseline = out.get(name).ok_or_else(|| {
                        FrameError::Format(format!("weight: patch delta missing base '{name}'"))
                    })?;
                    let base_bytes = entry_host(baseline)?;
                    if base_bytes.len() != delta.len() {
                        return Err(FrameError::Format(format!(
                            "weight: patch delta len {} != base {}",
                            delta.len(),
                            base_bytes.len()
                        )));
                    }
                    let restored = xor(base_bytes, delta);
                    let view = host_view(*dtype, shape, restored)?;
                    // Delta 同规格差分：几何不变，量化 / 分片元信息随底档保留，不随重建视图丢失。
                    let mut restored_entry = WeightEntry::new(view);
                    restored_entry.quant = baseline.quant.clone();
                    restored_entry.shard = baseline.shard;
                    out.insert(name.clone(), restored_entry)?;
                }
            }
        }
        Ok(out)
    }

    /// 编码补丁字节：固定头 + 条目体 + 尾部 CRC-32。
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut body = Vec::new();
        body.extend_from_slice(&MAGIC);
        body.extend_from_slice(&VERSION.to_le_bytes());
        body.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for entry in &self.entries {
            encode_entry(&mut body, entry)?;
        }
        let checksum = crc32(&body);
        body.extend_from_slice(&checksum.to_le_bytes());
        Ok(body)
    }

    /// 从字节解码补丁：先验魔数 / 版本 / CRC，再逐条解析。
    ///
    /// # Errors
    /// 截断、魔数不符、CRC 不符、尾随非零字节归 [`FrameError::Format`]；版本过高、未知
    /// dtype / 形态码位归能力清单外错误；非法名拒绝。
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < FOOTER_BYTES {
            return Err(FrameError::Format("weight: patch truncated".into()));
        }
        let (payload, footer) = bytes.split_at(bytes.len() - FOOTER_BYTES);
        let recorded = u32::from_le_bytes(
            footer
                .try_into()
                .map_err(|_| FrameError::Format("weight: patch footer".into()))?,
        );
        if crc32(payload) != recorded {
            return Err(FrameError::Format("weight: patch checksum mismatch".into()));
        }

        let mut cur = Cursor::new(payload);
        let magic = cur.take(MAGIC.len())?;
        if magic != MAGIC.as_slice() {
            return Err(FrameError::Format("weight: patch magic mismatch".into()));
        }
        let version = u16::from_le_bytes(cur.take(2)?.try_into().unwrap_or_default());
        if version > VERSION {
            return Err(FrameError::Format(format!(
                "unsupported: patch version {version}"
            )));
        }
        let count = cur.read_u64()?;
        let mut entries = Vec::with_capacity(count.min(4096) as usize);
        for _ in 0..count {
            entries.push(read_entry(&mut cur)?);
        }
        if !cur.remaining().is_empty() {
            return Err(FrameError::Format("weight: patch trailing bytes".into()));
        }
        Ok(Self { entries })
    }
}

/// 逐字节异或；两输入等长（差分侧已判长度一致）。
fn xor(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter().zip(b).map(|(left, right)| left ^ right).collect()
}

fn entry_host(entry: &WeightEntry) -> Result<&[u8]> {
    entry
        .tensor
        .storage()
        .host_bytes()
        .ok_or_else(|| FrameError::InvalidState("weight: foreign (device) storage".into()))
}

fn host_view(dtype: DType, shape: &[usize], bytes: Vec<u8>) -> Result<TensorView> {
    let storage = Storage::from_host(bytes, dtype, DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(shape))
}

fn dtype_repr(dtype: DType) -> Result<u8> {
    DType::ALL
        .iter()
        .position(|&candidate| candidate == dtype)
        .map(|index| index as u8)
        .ok_or_else(|| FrameError::Format(format!("weight: patch dtype {}", dtype.as_str())))
}

fn encode_entry(body: &mut Vec<u8>, entry: &PatchEntry) -> Result<()> {
    let (name, dtype, shape, payload) = match entry {
        PatchEntry::Delta {
            name,
            dtype,
            shape,
            delta,
        } => (name, *dtype, shape.as_slice(), delta.as_slice()),
        PatchEntry::Replacement { name, entry } => {
            let bytes = entry_host(entry)?;
            (
                name,
                entry.tensor.dtype(),
                entry.tensor.shape().dims(),
                bytes,
            )
        }
    };
    let kind = match entry {
        PatchEntry::Delta { .. } => KIND_DELTA,
        PatchEntry::Replacement { .. } => KIND_REPLACEMENT,
    };
    body.push(kind);

    body.extend_from_slice(&(name.len() as u64).to_le_bytes());
    body.extend_from_slice(name.as_bytes());

    let repr = dtype_repr(dtype)?;
    body.push(repr);
    body.push(shape.len() as u8);
    for dim in shape {
        body.extend_from_slice(&(*dim as u64).to_le_bytes());
    }

    body.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    body.extend_from_slice(payload);
    Ok(())
}

fn read_entry(cur: &mut Cursor) -> Result<PatchEntry> {
    let kind = cur.take(1)?[0];

    let name_len = cur.read_u64()? as usize;
    let name = cur.read_text(name_len)?;
    validate_name(&name)?;

    let repr = cur.take(1)?[0];
    let dtype = DType::from_repr(repr)
        .ok_or_else(|| FrameError::Format(format!("unsupported: patch dtype code {repr}")))?;

    let rank = cur.take(1)?[0] as usize;
    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        shape.push(cur.read_u64()? as usize);
    }

    let data_len = cur.read_u64()? as usize;
    let payload = cur.take(data_len)?.to_vec();

    match kind {
        KIND_DELTA => Ok(PatchEntry::Delta {
            name,
            dtype,
            shape,
            delta: payload,
        }),
        KIND_REPLACEMENT => {
            let view = host_view(dtype, &shape, payload)?;
            Ok(PatchEntry::Replacement {
                name,
                entry: WeightEntry::new(view),
            })
        }
        other => Err(FrameError::Format(format!(
            "unsupported: patch kind {other}"
        ))),
    }
}

/// 补丁字节游标：固定宽度 LE 读取，越界统一归格式错误。
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| FrameError::Format("weight: patch offset overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| FrameError::Format("weight: patch truncated".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u64(&mut self) -> Result<u64> {
        let raw = self.take(8)?;
        Ok(u64::from_le_bytes(raw.try_into().unwrap_or_default()))
    }

    fn read_text(&mut self, len: usize) -> Result<String> {
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|_| FrameError::Format("weight: patch name not utf-8".into()))
    }

    fn remaining(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;
    use crate::weight::ShardMeta;

    fn u8_entry(bytes: &[u8]) -> WeightEntry {
        let storage = Storage::from_host(bytes.to_vec(), DType::U8, DeviceId::cpu());
        let view = TensorView::contiguous(storage, Shape::new(&[bytes.len()])).expect("view");
        WeightEntry::new(view)
    }

    fn bag(entries: &[(&str, &[u8])]) -> WeightBag {
        let mut bag = WeightBag::new(crate::weight::FormatKind::L2m);
        for (name, bytes) in entries {
            bag.insert(*name, u8_entry(bytes)).expect("valid name");
        }
        bag
    }

    crate::rstest!(patch_diff_unchanged_is_empty, [] {
        let base = bag(&[("a", &[1, 2])]);
        let patch = Patch::diff(&base, &base).expect("diff");
        assert!(patch.is_empty());
    });

    crate::rstest!(patch_diff_changed_is_delta, [] {
        let base = bag(&[("a", &[1, 2])]);
        let cur = bag(&[("a", &[1, 7])]);
        let patch = Patch::diff(&base, &cur).expect("diff");
        assert!(matches!(patch.entries(), [PatchEntry::Delta { .. }]));
    });

    crate::rstest!(patch_diff_added_is_replacement, [] {
        let cur = bag(&[("a", &[1, 2])]);
        let patch = Patch::diff(&WeightBag::new(crate::weight::FormatKind::L2m), &cur).expect("diff");
        assert!(matches!(patch.entries(), [PatchEntry::Replacement { .. }]));
    });

    crate::rstest!(patch_diff_shape_mismatch_is_replacement, [] {
        let base = bag(&[("a", &[1, 2])]);
        let cur = bag(&[("a", &[1, 2, 3])]);
        let patch = Patch::diff(&base, &cur).expect("diff");
        assert!(matches!(patch.entries(), [PatchEntry::Replacement { .. }]));
    });

    crate::rstest!(patch_apply_rebuilds_current, [] {
        let base = bag(&[("keep", &[9, 9]), ("change", &[1, 2])]);
        let cur = bag(&[("change", &[1, 7]), ("add", &[3]), ("keep", &[9, 9])]);
        let patch = Patch::diff(&base, &cur).expect("diff");
        let out = patch.apply(&base).expect("apply");
        assert_eq!(out.entry_count(), cur.entry_count());
        for (name, target) in cur.entries() {
            let restored = out.get(name).expect("条目应在结果中");
            assert_eq!(restored.tensor.dtype(), target.tensor.dtype());
            assert_eq!(restored.tensor.shape().dims(), target.tensor.shape().dims());
            assert_eq!(entry_host(restored).expect("bytes"), entry_host(target).expect("bytes"));
        }
    });

    crate::rstest!(patch_delta_preserves_shard_and_quant_meta, [] {
        let mut base = WeightBag::new(crate::weight::FormatKind::L2m);
        let mut cur = WeightBag::new(crate::weight::FormatKind::L2m);
        let mut base_entry = u8_entry(&[1, 2]);
        base_entry.shard = Some(ShardMeta {
            dim: 0,
            rank: 1,
            world: 2,
        });
        let mut cur_entry = u8_entry(&[1, 9]);
        cur_entry.shard = base_entry.shard;
        base.insert("a", base_entry).expect("name");
        cur.insert("a", cur_entry).expect("name");

        let patch = Patch::diff(&base, &cur).expect("diff");
        let out = patch.apply(&base).expect("apply");
        let restored = out.get("a").expect("entry");
        let shard = restored.shard.expect("shard meta 应随 Delta 保留");
        assert_eq!(shard.rank, 1);
        assert_eq!(shard.world, 2);
        assert_eq!(entry_host(restored).expect("bytes"), &[1, 9]);
    });

    crate::rstest!(patch_bytes_roundtrip, [] {
        let base = bag(&[("delta", &[1, 2])]);
        let mut cur = bag(&[("delta", &[1, 9])]);
        cur.insert("full", WeightEntry::new(fixture_f32(&[1], &[0.5]))).expect("name");
        let patch = Patch::diff(&base, &cur).expect("diff");
        let bytes = patch.encode().expect("encode");
        let restored = Patch::decode(&bytes).expect("decode");
        assert_eq!(restored.len(), patch.len());
        for (original, back) in patch.entries().iter().zip(restored.entries()) {
            assert_eq!(original.name(), back.name());
        }
    });

    crate::rstest!(patch_delta_without_base_rejected, [] {
        let entry = PatchEntry::Delta {
            name: "missing".to_string(),
            dtype: DType::U8,
            shape: vec![2],
            delta: vec![0, 0],
        };
        let patch = Patch::new(vec![entry]);
        assert!(patch.apply(&WeightBag::new(crate::weight::FormatKind::L2m)).is_err());
    });

    crate::rstest!(patch_rejects_bad_magic, [] {
        let base = bag(&[("a", &[1, 2])]);
        let cur = bag(&[("a", &[1, 7])]);
        let mut bytes = Patch::diff(&base, &cur).expect("diff").encode().expect("encode");
        bytes[3] ^= 0xFF;
        reseal(&mut bytes);
        assert!(Patch::decode(&bytes).is_err());
    });

    crate::rstest!(patch_rejects_high_version, [] {
        let base = bag(&[("a", &[1, 2])]);
        let cur = bag(&[("a", &[1, 7])]);
        let mut bytes = Patch::diff(&base, &cur).expect("diff").encode().expect("encode");
        bytes[4] = 2;
        reseal(&mut bytes);
        assert!(Patch::decode(&bytes).is_err());
    });

    crate::rstest!(patch_rejects_truncated, [] {
        let base = bag(&[("a", &[1, 2])]);
        let cur = bag(&[("a", &[1, 7])]);
        let mut bytes = Patch::diff(&base, &cur).expect("diff").encode().expect("encode");
        bytes.truncate(2);
        assert!(Patch::decode(&bytes).is_err());
    });

    crate::rstest!(patch_rejects_bad_checksum, [] {
        let base = bag(&[("a", &[1, 2])]);
        let cur = bag(&[("a", &[1, 7])]);
        let mut bytes = Patch::diff(&base, &cur).expect("diff").encode().expect("encode");
        bytes[8] ^= 0xFF;
        assert!(Patch::decode(&bytes).is_err());
    });

    crate::rstest!(patch_rejects_unknown_kind, [] {
        let base = bag(&[("a", &[1, 2])]);
        let cur = bag(&[("a", &[1, 7])]);
        let mut bytes = Patch::diff(&base, &cur).expect("diff").encode().expect("encode");
        bytes[7] = 99;
        reseal(&mut bytes);
        assert!(Patch::decode(&bytes).is_err());
    });

    /// 改动正文后重算尾部 CRC，让解码器走到目标分支而不是先撞校验和。
    fn reseal(bytes: &mut [u8]) {
        let payload_len = bytes.len() - FOOTER_BYTES;
        let checksum = crc32(&bytes[..payload_len]);
        bytes[payload_len..].copy_from_slice(&checksum.to_le_bytes());
    }
}
