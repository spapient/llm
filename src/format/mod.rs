//! 权重格式适配层。
//!
//! - [`FormatKind`]：支持的格式族（定义在 [`crate::weight`]，本层只做编解码适配）；
//! - [`WeightFormat`]：读 / 写契约，每种格式一个实现；
//! - [`detect`]：按文件头魔数 / 结构特征自动识别；
//! - [`read`] / [`read_as`] / [`write`]：按格式族分派到具体实现。
//!
//! 主流格式对照（调研结论见 README）：
//! - **safetensors**：8B 头长 + JSON 头 + 原始字节；无可执行代码、零拷贝 mmap、
//!   可按需懒加载；短板是缺少量化块元信息与模型结构元数据。
//! - **gguf**：魔数 + 版本 + 张量/KV 计数；类型化 KV 自描述（架构、上下文、
//!   词表、量化方案）；张量表登记类型与对齐偏移；短板是解析偏 C 中心化。
//! - **L2MF**：本仓自有权重格式，取二者之长、避二者之短，见 [`own`]。

pub mod gguf;
pub mod own;
pub mod safe_tensors;

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::shape::Shape;
use crate::storage::Storage;
use crate::tensor::TensorView;
use crate::weight::WeightBag;

pub use crate::weight::FormatKind;

/// 取视图在主机存储上的连续字节段；非连续 / 设备侧 / 越界显式报错。
pub(crate) fn view_host_bytes(view: &TensorView) -> Result<&[u8]> {
    if !view.is_contiguous() {
        return Err(FrameError::InvalidState(
            "format: non-contiguous view cannot serialize".into(),
        ));
    }
    let bytes = view
        .storage()
        .host_bytes()
        .ok_or_else(|| FrameError::InvalidState("format: foreign (device) storage".into()))?;
    let width = view.dtype().scalar_bytes().max(1);
    let numel = view.numel_checked()?;
    let len = numel
        .checked_mul(width)
        .ok_or_else(|| FrameError::InvalidState("format: byte length overflow".into()))?;
    let offset = view
        .elem_offset()
        .checked_mul(width)
        .ok_or_else(|| FrameError::InvalidState("format: offset overflow".into()))?;
    bytes
        .get(offset..offset + len)
        .ok_or_else(|| FrameError::Format("format: view bytes truncated".into()))
}

/// 从主机字节段重建连续视图（CPU 路径；mmap 零拷贝为后续适配点）。
pub(crate) fn view_from_bytes(dtype: DType, shape: &[usize], bytes: Vec<u8>) -> Result<TensorView> {
    let storage = Storage::from_host(bytes, dtype, crate::device::DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(shape))
}

/// 读取 `N` 字节小端正整数位；越界返回格式错误，不在切片上 `unwrap`。
fn le_array<const N: usize>(
    bytes: &[u8],
    at: usize,
    what: &str,
    truncated: &str,
) -> Result<[u8; N]> {
    let end = at
        .checked_add(N)
        .ok_or_else(|| FrameError::Format(format!("{what}: offset overflow")))?;
    if end > bytes.len() {
        return Err(FrameError::Format(format!("{what}: {truncated}")));
    }
    let mut arr = [0u8; N];
    arr.copy_from_slice(&bytes[at..end]);
    Ok(arr)
}

/// 小端 u32 读取，越界返回格式错误，不在切片上 `unwrap`。对外暴露供 testkit fuzz 层回灌边界字节。
pub fn le_u32(bytes: &[u8], at: usize, what: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(le_array::<4>(
        bytes,
        at,
        what,
        "truncated u32",
    )?))
}

/// 小端 u64 读取，越界返回格式错误，不在切片上 `unwrap`。对外暴露供 testkit fuzz 层回灌边界字节。
pub fn le_u64(bytes: &[u8], at: usize, what: &str) -> Result<u64> {
    Ok(u64::from_le_bytes(le_array::<8>(
        bytes,
        at,
        what,
        "truncated u64",
    )?))
}

/// 格式编解码契约。
pub trait WeightFormat: Send + Sync {
    fn kind(&self) -> FormatKind;
    fn read(&self, bytes: &[u8]) -> Result<WeightBag>;
    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()>;
}

/// 按字节头自动识别格式。识别失败返回显式错误。
pub fn detect(bytes: &[u8]) -> Result<FormatKind> {
    if bytes.len() < 8 {
        return Err(FrameError::Format("file too short to identify".into()));
    }
    for kind in [FormatKind::Gguf, FormatKind::L2m] {
        if let Some(magic) = kind.magic() {
            if bytes[0..4] == *magic {
                return Ok(kind);
            }
        }
    }
    // safetensors：前 8B 为小头 u64 头长，头字节应为 '{'。
    let header_len = le_u64(bytes, 0, "safetensors header")? as usize;
    if header_len > 0 && 8 + header_len <= bytes.len() && bytes[8] == b'{' {
        return Ok(FormatKind::SafeTensors);
    }
    Err(FrameError::Format("unknown weight format".into()))
}

/// 按文件头自动识别并读取。
pub fn read(bytes: &[u8]) -> Result<WeightBag> {
    read_as(detect(bytes)?, bytes)
}

/// 按指定格式族读取。
pub fn read_as(kind: FormatKind, bytes: &[u8]) -> Result<WeightBag> {
    match kind {
        FormatKind::SafeTensors => safe_tensors::SafeTensorsFormat.read(bytes),
        FormatKind::Gguf => gguf::GgufFormat.read(bytes),
        FormatKind::L2m => own::L2mFormat.read(bytes),
    }
}

/// 以指定格式族写出。
pub fn write(kind: FormatKind, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
    match kind {
        FormatKind::SafeTensors => safe_tensors::SafeTensorsFormat.write(bag, out),
        FormatKind::Gguf => gguf::GgufFormat.write(bag, out),
        FormatKind::L2m => own::L2mFormat.write(bag, out),
    }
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

    crate::rstest!(auto_detect_roundtrips_weight_bag, [] {
        use crate::test::{fixture_f32, read_f32};
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "head",
            WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])),
        );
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
