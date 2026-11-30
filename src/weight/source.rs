//! 读端契约：零拷贝借用与按需拷入两条路径，共用同一份长度与类型判据。
//!
//! 所有权差异不是风格差异：[`Reader`] 借出条目字节（内存切片、映射），[`Loader`] 把字节
//! 拷进调用方缓冲区（文件、压缩包、远端分块）。f32 解包只有一份类型 / 边界检查，两条路径
//! 不各写一份。[`Source`] 适配器按此取整份档案字节，不感知来源是切片、持有 Vec 还是 mmap。

use super::{entry_bytes, WeightEntry};
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};

/// 字节来源：适配器按此取整份档案字节，不感知来源是切片、持有 Vec、mmap 还是文件。
pub trait Source {
    /// 取出来源全部字节。
    fn bytes(&self) -> &[u8];
}

/// 借用切片来源：零拷贝持有一段外部字节。
#[derive(Clone, Copy, Debug)]
pub struct SourceSlice<'a>(&'a [u8]);

impl<'a> SourceSlice<'a> {
    /// 绑定一段字节。
    pub fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }
}

impl Source for SourceSlice<'_> {
    fn bytes(&self) -> &[u8] {
        self.0
    }
}

/// 持有字节来源：整份档案已物化进内存。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceOwned(Vec<u8>);

impl SourceOwned {
    /// 持有一段字节。
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }
}

impl Source for SourceOwned {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// 零拷贝后端：把条目字节借出来。
pub trait Reader {
    /// 读出条目的原始字节；长度必须与条目驻留长度一致。
    fn read(&self, entry: &WeightEntry) -> Result<&[u8]>;
}

/// 按需后端：把条目字节拷进调用方给的缓冲区。
pub trait Loader {
    /// 把条目字节写进 `out`；`out` 必须正好等于条目声明长度。
    ///
    /// 长度不符返回 [`FrameError::Format`]（调用方的错，不截断也不补零）；读不出来由具体后端给出类别。
    fn copy_into(&self, entry: &WeightEntry, out: &mut [u8]) -> Result<()>;

    /// 缓冲区长度必须与条目声明一致：短了读出半个张量，长了混入相邻条目。
    fn check_capacity(entry: &WeightEntry, out: &[u8]) -> Result<()> {
        let need = entry_bytes(entry);
        if out.len() == need {
            return Ok(());
        }
        Err(FrameError::Format(format!(
            "weight: loader capacity {} != {need}",
            out.len()
        )))
    }

    /// 分配并读出条目字节。
    fn load(&self, entry: &WeightEntry) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; entry_bytes(entry)];
        Self::check_capacity(entry, &buf)?;
        self.copy_into(entry, &mut buf)?;
        Ok(buf)
    }
}

/// 把一段小端 f32 字节解包成 `Vec<f32>`；字节数必须是 4 的整数倍。
///
/// 半字节目节在此报 [`FrameError::Format`]，不带进装配期。
pub fn decode_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(FrameError::Format(format!(
            "weight: f32 remainder {} byte(s)",
            rest.len()
        )));
    }
    Ok(words.iter().map(|word| f32::from_le_bytes(*word)).collect())
}

/// 按条目类型把已读回字节解包成 f32 驻留缓冲；借用路径与拷贝路径共用这一份判据。
pub fn decode_entry_f32(entry: &WeightEntry, bytes: &[u8]) -> Result<Vec<f32>> {
    if entry.tensor.dtype() != DType::F32 {
        return Err(FrameError::Format(format!(
            "unsupported: entry dtype {} for f32 decode",
            entry.tensor.dtype().as_str()
        )));
    }
    decode_f32(bytes)
}

/// 拷贝路径一次性读出并解包；生成循环内不再读后端，也不二次分配元素缓冲。
pub fn load_f32(entry: &WeightEntry, loader: &impl Loader) -> Result<Vec<f32>> {
    let bytes = loader.load(entry)?;
    decode_entry_f32(entry, &bytes)
}

/// 借用路径直接解包条目字节，省掉一次 `Vec<u8>` 字节拷贝。
pub fn read_f32(entry: &WeightEntry, reader: &impl Reader) -> Result<Vec<f32>> {
    let bytes = reader.read(entry)?;
    decode_entry_f32(entry, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;

    fn entry() -> WeightEntry {
        WeightEntry::new(fixture_f32(&[1], &[1.0]))
    }

    crate::rstest!(decode_f32_little_endian, [] {
        assert_eq!(decode_f32(&[0, 0, 128, 63]).expect("合法 f32"), vec![1.0]);
    });

    crate::rstest!(decode_f32_trailing_remainder_rejected, [] {
        assert!(decode_f32(&[0, 0, 128]).is_err());
    });

    crate::rstest!(decode_entry_non_f32_rejected, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 2],
            crate::dtype::DType::I8,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(storage, crate::std::shape::Shape::new(&[2]))
            .expect("view");
        let entry = WeightEntry::new(view);
        assert!(decode_entry_f32(&entry, &[1, 2]).is_err());
    });

    crate::rstest!(source_slice_returns_borrowed, [] {
        let bytes = [1u8, 2, 3];
        let source = SourceSlice::new(&bytes);
        assert_eq!(source.bytes(), &bytes);
    });

    crate::rstest!(source_owned_returns_held, [] {
        let source = SourceOwned::new(vec![1, 2, 3]);
        assert_eq!(source.bytes(), &[1, 2, 3]);
    });

    /// 内存拷入后端：按条目长度把字节拷进调用方缓冲；`fail` 置位时上抛受控错误。
    struct MemLoader {
        bytes: Vec<u8>,
        fail: bool,
    }

    impl Loader for MemLoader {
        fn copy_into(&self, entry: &WeightEntry, out: &mut [u8]) -> Result<()> {
            if self.fail {
                return Err(FrameError::InvalidState("mock loader fail".into()));
            }
            Self::check_capacity(entry, out)?;
            out.copy_from_slice(&self.bytes[..out.len()]);
            Ok(())
        }
    }

    /// 内存借用后端：直接借出条目字节切片；`fail` 置位时上抛受控错误。
    struct MemReader {
        bytes: Vec<u8>,
        fail: bool,
    }

    impl Reader for MemReader {
        fn read(&self, _entry: &WeightEntry) -> Result<&[u8]> {
            if self.fail {
                return Err(FrameError::InvalidState("mock reader fail".into()));
            }
            Ok(&self.bytes)
        }
    }

    crate::rstest!(loader_path_decodes_entry, [] {
        let entry = entry();
        let loader = MemLoader {
            bytes: vec![0, 0, 128, 63],
            fail: false,
        };
        assert_eq!(load_f32(&entry, &loader).expect("拷入路径"), vec![1.0]);
    });

    crate::rstest!(reader_path_decodes_entry, [] {
        let entry = entry();
        let reader = MemReader {
            bytes: vec![0, 0, 128, 63],
            fail: false,
        };
        assert_eq!(read_f32(&entry, &reader).expect("借用路径"), vec![1.0]);
    });

    crate::rstest!(loader_error_propagates, [] {
        let entry = entry();
        let loader = MemLoader {
            bytes: Vec::new(),
            fail: true,
        };
        assert!(load_f32(&entry, &loader).is_err());
    });

    crate::rstest!(reader_error_propagates, [] {
        let entry = entry();
        let reader = MemReader {
            bytes: Vec::new(),
            fail: true,
        };
        assert!(read_f32(&entry, &reader).is_err());
    });

    crate::rstest!(capacity_mismatch_rejected, [] {
        let entry = entry();
        let mut out = vec![0u8; 2];
        let loader = MemLoader {
            bytes: vec![0; 4],
            fail: false,
        };
        assert!(loader.copy_into(&entry, &mut out).is_err());
    });
}
