//! 权重格式适配层（Facade + Registry）。
//!
//! - [`FormatKind`]：支持的格式族（定义在 [`crate::weight`]，本层只做编解码适配）；
//! - `WeightCodec`（crate 内可见）：读 / 写契约，每种线格式一个实现；
//! - [`detect`]：按文件头魔数 / 结构特征自动识别；
//! - [`read`] / [`read_as`] / [`write`](write())：按格式族经注册表分派到具体实现。
//!
//! ## 分层（扁平布局，文件按职责命名，单文件即一个职责域）
//!
//! ```text
//! mod.rs        门面：契约、注册表、分派
//! wire.rs       线原语：字节游标 / 写出器 · 精度 ↔ 码位表 · 记录 ↔ 条目 · 数据段布局与校验
//! stream.rs     单流直编族：Template Method 主干 + 三个索引适配器（JSON 头表 / 类型化 KV / Manifest）
//! container.rs  多成员容器族：ZIP STORED 核心 + 两个成员适配器 + 受限 pickle 栈机
//! format.rs     线格式规格档案：装载 `.cargo/format.toml`，线参数与码位表单源，适配器只留算法
//! ```
//!
//! 各线格式与文件的对应见 `README.md`。

pub(crate) mod container;
pub(crate) mod stream;
pub(crate) mod wire;

// 文件名与 `.cargo/format.toml` 对齐：本模块即该档案的装载器。
#[allow(clippy::module_inception)]
mod format;
pub(crate) use format::{limits, spec, Spec};
pub(crate) use wire::Body;

pub use crate::weight::FormatKind;

// 定界小端 u32 / u64 对外开放供 testkit fuzz 层回灌边界字节。
pub use wire::{le_u32, le_u64};

use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// 格式编解码契约。写出统一为**追加**语义（在 `out` 末尾续写整份档案）。
pub(crate) trait WeightCodec: Send + Sync {
    fn kind(&self) -> FormatKind;
    /// 按载体读入：文件映射块走零拷贝切片，内存字节走拷贝装配。
    fn read_body(&self, body: &Body<'_>) -> Result<WeightBag>;

    /// 内存字节读入（载体无 backing 块时的便捷入口）。
    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        self.read_body(&Body::Bytes(bytes))
    }
    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()>;
}

/// 格式族 → 编解码实现注册表；新增格式只在此登记一次，读 / 写分派共用同一查找表。
fn registry() -> &'static HashMap<FormatKind, Arc<dyn WeightCodec>> {
    static REG: OnceLock<HashMap<FormatKind, Arc<dyn WeightCodec>>> = OnceLock::new();
    REG.get_or_init(|| {
        let formats: Vec<Arc<dyn WeightCodec>> = vec![
            Arc::new(stream::ManifestIndex),
            Arc::new(stream::JsonIndex),
            Arc::new(stream::KvIndex),
            Arc::new(container::PickleContainer),
            Arc::new(container::ArrayContainer),
        ];
        formats.into_iter().map(|f| (f.kind(), f)).collect()
    })
}

/// 取格式族对应的编解码实现；未登记返回显式错误。
fn codec_of(kind: FormatKind) -> Result<Arc<dyn WeightCodec>> {
    registry()
        .get(&kind)
        .cloned()
        .ok_or_else(|| FrameError::Format(format!("weight format `{kind:?}` not registered")))
}

/// 按字节头自动识别格式。识别失败返回显式错误。
pub fn detect(bytes: &[u8]) -> Result<FormatKind> {
    crate::weight::probe(bytes, None)
        .ok_or_else(|| FrameError::Format("unknown weight format".into()))
}

/// 按文件头自动识别并读取。
pub fn read(bytes: &[u8]) -> Result<WeightBag> {
    read_as(detect(bytes)?, bytes)
}

/// 从文件只读映射装载整份档案：档案字节不经过 `Vec` 拷贝，识别与解析直接借用映射段。
pub fn read_file(path: &std::path::Path) -> Result<WeightBag> {
    let block = crate::storage::Storage::mmap_block(path)?;
    let codec = codec_of(detect(block.bytes())?)?;
    codec.read_body(&Body::Block(block))
}

/// 按指定格式族读取。
pub fn read_as(kind: FormatKind, bytes: &[u8]) -> Result<WeightBag> {
    codec_of(kind)?.read(bytes)
}

/// 以指定格式族写出（追加到 `out`）。
pub fn write(kind: FormatKind, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
    codec_of(kind)?.write(bag, out)
}

#[cfg(test)]
mod tests {
    use super::format::assemble;
    use super::*;
    use crate::dtype::DType;
    use crate::weight::{WeightEntry, REGISTRY};

    // ── 线格式档案 ──

    crate::rstest!(format_archive_shipped_declares_every_format, [] {
        let loaded = assemble("").expect("随仓格式档案装配");
        assert_eq!(loaded.limits.max_prealloc, 4096);
        assert_eq!(loaded.limits.max_rank, 8);
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let spec = loaded.specs.get(&kind).expect("每种格式有规格");
            assert_eq!(spec.magic, kind.magic().unwrap_or_default().to_vec());
        }
        assert_eq!(spec(FormatKind::L2m).checksum.as_deref(), Some("fnv1a32"));
        assert_eq!(spec(FormatKind::Gguf).version, 3);
        assert_eq!(
            spec(FormatKind::Gguf).alignment_key.as_deref(),
            Some("general.alignment")
        );
        assert_eq!(spec(FormatKind::Torch).index_member, "data.pkl");
        assert_eq!(spec(FormatKind::Numpy).member_suffix, ".npy");
    });

    crate::rstest!(format_archive_covers_every_format_with_dtype_table, [] {
        let loaded = assemble("").expect("内置层装配");
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let spec = loaded.specs.get(&kind).expect("每种格式有规格");
            // L2MF 用仓内精度 repr 字节，其余四种格式的码位表必须非空。
            assert_eq!(spec.dtypes.iter().count() > 0, kind != FormatKind::L2m);
        }
        assert_eq!(
            spec(FormatKind::SafeTensors).dtypes.decode("BOOL").expect("BOOL"),
            DType::Bool
        );
        assert_eq!(spec(FormatKind::Gguf).dtypes.encode(DType::Q4_K).expect("q4_k"), "12");
        assert_eq!(
            spec(FormatKind::Torch).dtypes.decode("FloatStorage").expect("storage"),
            DType::F32
        );
        assert_eq!(spec(FormatKind::Numpy).dtypes.encode(DType::F16).expect("f16"), "f2");
    });

    crate::rstest!(format_archive_overrides_wire_parameters, [] {
        let loaded = assemble(
            "[limits]\nmax_rank = 4\n\n[[formats]]\nname = \"safetensors\"\nheader_cap = 1024\nalignment = 8\nentries_aligned = true\n",
        )
        .expect("覆盖项装配");
        assert_eq!(loaded.limits.max_rank, 4);
        let spec = loaded.specs.get(&FormatKind::SafeTensors).expect("规格");
        assert_eq!(spec.header_cap, 1024);
        assert_eq!(spec.layout(), wire::Layout::of(8, true));
    });

    crate::rstest!(format_archive_overrides_dtype_table, [] {
        let loaded = assemble(
            "[[formats]]\nname = \"safetensors\"\n[formats.dtypes]\nf32 = \"F32\"\n",
        )
        .expect("码位表覆盖装配");
        let table = &loaded.specs.get(&FormatKind::SafeTensors).expect("规格").dtypes;
        assert_eq!(table.iter().count(), 1);
        assert!(table.encode(DType::F64).is_err());
    });

    crate::rstest!(format_archive_rejects_unknown_keys_and_names, [] {
        for text in [
            "[bogus]\nx = 1\n",
            "[[formats]]\nname = \"gguf\"\nbogus = 1\n",
            "[[formats]]\nname = \"onnx\"\n",
            "[limits]\nbogus = 1\n",
        ] {
            assert!(assemble(text).is_err(), "应拒绝：{text}");
        }
    });

    crate::rstest!(format_archive_rejects_bad_category_and_values, [] {
        for text in [
            "[[formats]]\nname = \"gguf\"\ncategory = \"archive\"\n",
            "[[formats]]\nname = \"gguf\"\ncategory = \"flat\"\nalignment = 0\n",
            "[[formats]]\nname = \"l2mf\"\nchecksum = \"crc32\"\n",
            "[[formats]]\nname = \"gguf\"\nmagic = \"\u{0100}\"\n",
        ] {
            assert!(assemble(text).is_err(), "应拒绝：{text}");
        }
    });

    // ── 门面分派 ──

    crate::rstest!(detect_by_magic_and_header, [] {
        let mut gguf = vec![0u8; 16];
        gguf[0..4].copy_from_slice(b"GGUF");
        assert_eq!(detect(&gguf).expect("detect"), FormatKind::Gguf);
        let mut l2mf = vec![0u8; 16];
        l2mf[0..4].copy_from_slice(b"L2MF");
        assert_eq!(detect(&l2mf).expect("detect"), FormatKind::L2m);
        let mut safe = vec![0u8; 10];
        safe[0..8].copy_from_slice(&2u64.to_le_bytes());
        safe[8] = b'{';
        safe[9] = b'}';
        assert_eq!(detect(&safe).expect("detect"), FormatKind::SafeTensors);
        assert!(detect(&[0u8; 8]).is_err());
    });

    crate::rstest!(write_appends_and_roundtrips, [] {
        use crate::test::{fixture_f32, read_f32};
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("head", WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])))
            .expect("valid name");
        bag.set_metadata("arch", "detect-roundtrip");

        let mut out = b"prefix".to_vec();
        write(FormatKind::L2m, &bag, &mut out).expect("l2mf write");
        assert!(out.starts_with(b"prefix"), "写出为追加语义");
        let back = read_as(FormatKind::L2m, &out[6..]).expect("read");
        assert_eq!(read_f32(&back.get("head").expect("entry").tensor), vec![0.5, -0.5]);
        assert_eq!(back.metadata("arch"), Some("detect-roundtrip"));

        let mut safe = Vec::new();
        write(FormatKind::SafeTensors, &bag, &mut safe).expect("safe write");
        let back_safe = read(&safe).expect("safe detect+read");
        assert_eq!(back_safe.format(), FormatKind::SafeTensors);
        assert_eq!(
            read_f32(&back_safe.get("head").expect("entry").tensor),
            vec![0.5, -0.5]
        );
    });

    #[cfg(unix)]
    crate::rstest!(read_file_maps_every_format_zero_copy, [] {
        use crate::storage::StorageKind;
        use crate::test::{fixture_f32, read_f32};
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let mut bag = WeightBag::new(kind);
            bag.insert("head", WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])))
                .expect("valid name");
            let mut archive = Vec::new();
            write(kind, &bag, &mut archive).expect("write");
            let path = std::env::temp_dir().join(format!("llm-format-{}.bin", kind.short_name()));
            std::fs::write(&path, &archive).expect("write fixture");
            let back = read_file(&path).expect("mmap read");
            assert_eq!(back.format(), kind);
            // 单数组 .npy 会把成员名归一为 "array"，按唯一条目取。
            let (_, entry) = back.entries().next().expect("entry");
            let view = &entry.tensor;
            assert_eq!(read_f32(view), vec![0.25, -0.25]);
            assert!(
                matches!(view.storage().kind(), StorageKind::Slice { .. }),
                "{} 应按映射块切片装配",
                kind.short_name()
            );
            let _ = std::fs::remove_file(&path);
        }
    });

    crate::rstest!(write_read_as_roundtrips_every_format_in_memory, [] {
        use crate::test::{fixture_f32, read_f32};
        // 跨平台内存回路：写出字节 → 同格式按字节读回，逐元素对账；不依赖 mmap 文件映射。
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let mut bag = WeightBag::new(kind);
            bag.insert(
                "head",
                WeightEntry::new(fixture_f32(&[3], &[0.5, -0.25, 0.75])),
            )
            .expect("valid entry");
            bag.set_metadata("arch", "persistence-roundtrip");

            let mut archive = Vec::new();
            write(kind, &bag, &mut archive).expect("write archive");
            let back = read_as(kind, &archive).expect("read back");

            let (_, entry) = back.entries().next().expect("roundtrip entry");
            assert_eq!(
                read_f32(&entry.tensor),
                vec![0.5, -0.25, 0.75],
                "{} tensor drifted",
                kind.short_name()
            );
        }
    });
}
