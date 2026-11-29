//! 底层内存块。`TensorView` 只是它的视图：共享 `Arc<Storage>`，
//! 视图之间不复制字节；存储的分配、复用与释放由 `context::MemoryPool` 管理。

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use std::sync::Arc;

/// 可被切片共享的内存块抽象（mmap / 外部缓冲区 /  arena 均可实现）。
pub trait MemoryBlock: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn bytes(&self) -> &[u8];
}

/// 存储归属。
pub enum StorageKind {
    /// 本进程持有并拥有的字节向量。
    Owned { bytes: Vec<u8> },
    /// 指向更大内存块的切片（零拷贝视图 / mmap 段）。
    Slice {
        base: Arc<dyn MemoryBlock>,
        byte_offset: usize,
        len: usize,
    },
    /// 设备侧不透明句柄：内核指针 / USM / 显存引用，主机侧不解引用。
    Foreign { opaque: usize },
}

impl std::fmt::Debug for StorageKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StorageKind::Owned { bytes } => write!(f, "Owned({}B)", bytes.len()),
            StorageKind::Slice {
                byte_offset, len, ..
            } => write!(f, "Slice@{byte_offset}+{len}B"),
            StorageKind::Foreign { opaque } => write!(f, "Foreign(0x{opaque:x})"),
        }
    }
}

/// 一块已分配内存：归属 + 元素精度 + 所在设备 + 对齐要求。
#[derive(Debug)]
pub struct Storage {
    kind: StorageKind,
    dtype: DType,
    device: DeviceId,
    align: usize,
    byte_len: usize,
}

impl Storage {
    /// 在指定设备上按字节数分配主机侧存储（设备侧分配走 `Foreign` 句柄路径）。
    pub fn alloc(
        byte_len: usize,
        dtype: DType,
        device: DeviceId,
        align: usize,
    ) -> Result<Arc<Self>> {
        if align == 0 {
            return Err(FrameError::InvalidState("storage align must be > 0".into()));
        }
        if device.is_cpu() {
            let bytes = vec![0u8; byte_len];
            Ok(Arc::new(Self {
                kind: StorageKind::Owned { bytes },
                dtype,
                device,
                align,
                byte_len,
            }))
        } else {
            // 设备侧：由 framework 适配返回不透明句柄，这里仅登记占用。
            Ok(Arc::new(Self {
                kind: StorageKind::Foreign { opaque: 0 },
                dtype,
                device,
                align,
                byte_len,
            }))
        }
    }

    /// 由主机字节块装配已就绪存储（参考内核产出 / 测试夹具用）；对齐按 1 处理。
    pub fn from_host(bytes: Vec<u8>, dtype: DType, device: DeviceId) -> Arc<Self> {
        let byte_len = bytes.len();
        Arc::new(Self {
            kind: StorageKind::Owned { bytes },
            dtype,
            device,
            align: 1,
            byte_len,
        })
    }

    pub fn from_block(
        base: Arc<dyn MemoryBlock>,
        byte_offset: usize,
        len: usize,
        dtype: DType,
        device: DeviceId,
    ) -> Result<Arc<Self>> {
        if byte_offset
            .checked_add(len)
            .map(|end| end > base.len())
            .unwrap_or(true)
        {
            return Err(FrameError::InvalidState(
                "storage slice out of block bounds".into(),
            ));
        }
        Ok(Arc::new(Self {
            kind: StorageKind::Slice {
                base,
                byte_offset,
                len,
            },
            dtype,
            device,
            align: 1,
            byte_len: len,
        }))
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> DeviceId {
        self.device.clone()
    }

    pub fn align(&self) -> usize {
        self.align
    }

    pub fn kind(&self) -> &StorageKind {
        &self.kind
    }

    /// 主机侧可读取字节；设备侧返回 `None`。
    pub fn host_bytes(&self) -> Option<&[u8]> {
        match &self.kind {
            StorageKind::Owned { bytes } => Some(bytes),
            StorageKind::Slice {
                base,
                byte_offset,
                len,
            } => Some(&base.bytes()[*byte_offset..*byte_offset + len]),
            StorageKind::Foreign { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceId;
    use crate::dtype::DType;

    struct Bytes(Vec<u8>);

    impl MemoryBlock for Bytes {
        fn len(&self) -> usize {
            self.0.len()
        }

        fn bytes(&self) -> &[u8] {
            &self.0
        }
    }

    crate::rstest!(alloc_cpu_owned, [] {
        let storage = Storage::alloc(16, DType::F32, DeviceId::cpu(), 1).expect("alloc");
        assert_eq!(storage.byte_len(), 16);
        assert_eq!(storage.dtype(), DType::F32);
        assert!(storage.host_bytes().is_some());
    });

    crate::rstest!(alloc_zero_align_rejected, [] {
        assert!(Storage::alloc(16, DType::F32, DeviceId::cpu(), 0).is_err());
    });

    crate::rstest!(from_block_within_bounds, [] {
        let base = Arc::new(Bytes(vec![0u8; 32]));
        let slice =
            Storage::from_block(base, 8, 16, DType::F32, DeviceId::cpu()).expect("slice");
        assert_eq!(slice.byte_len(), 16);
    });

    crate::rstest!(from_block_out_of_bounds_rejected, [] {
        let base = Arc::new(Bytes(vec![0u8; 16]));
        assert!(
            Storage::from_block(base, 8, 16, DType::F32, DeviceId::cpu()).is_err()
        );
    });
}
