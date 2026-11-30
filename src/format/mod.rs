//! 权重格式适配层。
//!
//! - [`FormatKind`]：支持的格式族（定义在 [`crate::weight`]，本层只做编解码适配）；
//! - [`WeightFormat`]：读 / 写契约，每种格式一个实现；拓扑分类见 [`FormatKind::category`]；
//! - [`detect`]：按文件头魔数 / 结构特征自动识别；
//! - [`read`] / [`read_as`] / [`write`]：按格式族分派到具体实现。
//!
//! 分层：[`primitives`] 承载共享线协议原语与规划 / 装配助手；各线格式适配器一个文件：
//! - 单流直编：[`safetensors`]（8B 头长 + JSON 头 + 原始字节）、
//!   [`gguf`]（魔数 + 版本 + 类型化 KV / 张量表）、[`l2mf`]（本仓原生格式）。
//! - 多成员容器：[`torch`]（ZIP + 受限 pickle 栈机，
//!   pickle 栈机为 torch 私有，内联在 [`torch`] 内）、[`numpy`]（`.npy` 单数组 / `.npz` 容器）。
//! - [`archive`]：ZIP STORED 容器读写核心，供 numpy / torch 复用。

pub(crate) mod archive;
pub(crate) mod gguf;
pub(crate) mod l2mf;
pub(crate) mod numpy;
mod primitives;
pub(crate) mod safetensors;
pub(crate) mod torch;

pub use crate::weight::FormatKind;

// 共享原语对内直通；小端 u32 / u64 对外开放供 testkit fuzz 层回灌边界字节。
pub(crate) use primitives::{
    align_up, host_payload, insert_view, le_u16, plan, shape_product, view_from_bytes,
    wire_by_dtype, wire_by_key, DEFAULT_ALIGNMENT,
};
pub use primitives::{le_u32, le_u64};

use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// 格式编解码契约。
pub(crate) trait WeightFormat: Send + Sync {
    fn kind(&self) -> FormatKind;
    fn read(&self, bytes: &[u8]) -> Result<WeightBag>;
    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()>;
}

/// 格式族 → 编解码实现注册表；新增格式只在此登记一次，读 / 写分派共用同一查找表，
/// 不再各维护一条按族 `match` 分支。
fn registry() -> &'static HashMap<FormatKind, Arc<dyn WeightFormat>> {
    static REG: OnceLock<HashMap<FormatKind, Arc<dyn WeightFormat>>> = OnceLock::new();
    REG.get_or_init(|| {
        let formats: Vec<Arc<dyn WeightFormat>> = vec![
            Arc::new(safetensors::SafeTensorsFormat),
            Arc::new(gguf::GgufFormat),
            Arc::new(l2mf::L2mFormat),
            Arc::new(torch::TorchFormat),
            Arc::new(numpy::NumpyFormat),
        ];
        formats.into_iter().map(|f| (f.kind(), f)).collect()
    })
}

/// 取格式族对应的编解码实现；未登记返回显式错误。
fn format_of(kind: FormatKind) -> Result<Arc<dyn WeightFormat>> {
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
    read(block.bytes())
}

/// 按指定格式族读取。
pub fn read_as(kind: FormatKind, bytes: &[u8]) -> Result<WeightBag> {
    format_of(kind)?.read(bytes)
}

/// 以指定格式族写出。
pub fn write(kind: FormatKind, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
    format_of(kind)?.write(bag, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight::WeightEntry;

    crate::rstest!(detect_gguf_by_magic, [] {
        let mut bytes = vec![0u8; 16];
        bytes[0..4].copy_from_slice(b"GGUF");
        assert_eq!(detect(&bytes).expect("detect"), FormatKind::Gguf);
    });

    crate::rstest!(detect_l2mf_by_magic, [] {
        let mut bytes = vec![0u8; 16];
        bytes[0..4].copy_from_slice(b"L2MF");
        assert_eq!(detect(&bytes).expect("detect"), FormatKind::L2m);
    });

    crate::rstest!(detect_safetensors_by_header, [] {
        let mut bytes = vec![0u8; 10];
        bytes[0..8].copy_from_slice(&2u64.to_le_bytes());
        bytes[8] = b'{';
        bytes[9] = b'}';
        assert_eq!(detect(&bytes).expect("detect"), FormatKind::SafeTensors);
    });

    crate::rstest!(detect_unknown_rejected, [] {
        assert!(detect(&[0u8; 8]).is_err());
    });

    crate::rstest!(l2mf_write_read_roundtrip, [] {
        let bag = WeightBag::new(FormatKind::L2m);
        let mut out = Vec::new();
        write(FormatKind::L2m, &bag, &mut out).expect("write");
        let back = read_as(FormatKind::L2m, &out).expect("read");
        assert_eq!(back.format(), FormatKind::L2m);
    });

    #[cfg(unix)]
    crate::rstest!(read_file_maps_archive_zero_copy, [] {
        use crate::test::{fixture_f32, read_f32};
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "head",
            WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])),
        )
        .expect("valid name");
        let mut archive = Vec::new();
        write(FormatKind::L2m, &bag, &mut archive).expect("write");
        let path = std::env::temp_dir().join("llm-format-read-file.bin");
        std::fs::write(&path, &archive).expect("write fixture");
        let back = read_file(&path).expect("mmap read");
        assert_eq!(back.format(), FormatKind::L2m);
        assert_eq!(
            read_f32(&back.get("head").expect("entry").tensor),
            vec![0.25, -0.25]
        );
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(auto_detect_roundtrips_weight_bag, [] {
        use crate::test::{fixture_f32, read_f32};
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "head",
            WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])),
        )
        .expect("valid name");
        bag.set_metadata("arch", "detect-roundtrip");

        let mut l2mf = Vec::new();
        write(FormatKind::L2m, &bag, &mut l2mf).expect("l2mf write");
        let back_l2 = read(&l2mf).expect("l2mf detect+read");
        assert_eq!(back_l2.format(), FormatKind::L2m);
        assert_eq!(
            read_f32(&back_l2.get("head").expect("entry").tensor),
            vec![0.5, -0.5]
        );
        assert_eq!(back_l2.metadata("arch"), Some("detect-roundtrip"));

        let mut safe = Vec::new();
        write(FormatKind::SafeTensors, &bag, &mut safe).expect("safe write");
        let back_safe = read(&safe).expect("safe detect+read");
        assert_eq!(back_safe.format(), FormatKind::SafeTensors);
        assert_eq!(
            read_f32(&back_safe.get("head").expect("entry").tensor),
            vec![0.5, -0.5]
        );
    });
}
