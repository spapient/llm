//! 底层内存块。`TensorView` 只是它的视图：共享 `Arc<Storage>`，
//! 视图之间不复制字节；块归属（Owned / Slice / Device）与字节长度在构造期固定，
//! 复用池与跨块分配属 P2 接线边界，骨架期不经池中转。

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use std::sync::Arc;

#[cfg(unix)]
mod mmap_ffi {
    use std::ffi::c_void;

    extern "C" {
        pub(crate) fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub(crate) fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    pub(crate) const PROT_READ: i32 = 1;
    pub(crate) const MAP_PRIVATE: i32 = 2;
    pub(crate) const MAP_FAILED: *mut c_void = -1isize as *mut c_void;
}

/// 可被切片共享的内存块抽象（mmap / 外部缓冲区 /  arena 均可实现）。
pub trait MemoryBlock: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn bytes(&self) -> &[u8];
}

/// 文件只读映射块：档案字节由内核驻留，切片视图零拷贝借用，不经过 `Vec` 物化。
#[cfg(unix)]
pub struct MmapBlock {
    ptr: *const u8,
    len: usize,
}

#[cfg(unix)]
// SAFETY: 映射段只读且随 `Arc` 共享生命周期固定；裸指针仅指向内核驻留只读页，跨线程并发读不产生数据竞争。
unsafe impl Send for MmapBlock {}

#[cfg(unix)]
unsafe impl Sync for MmapBlock {}

#[cfg(unix)]
impl MmapBlock {
    /// 打开文件并映射为只读私有段；空文件返回空映射块。
    pub fn open(path: &std::path::Path) -> Result<Arc<Self>> {
        let file = std::fs::File::open(path)
            .map_err(|err| FrameError::Format(format!("mmap: open {path:?}: {err}")))?;
        let len = file
            .metadata()
            .map_err(|err| FrameError::Format(format!("mmap: stat {path:?}: {err}")))?
            .len() as usize;
        if len == 0 {
            return Ok(Arc::new(Self {
                ptr: std::ptr::null(),
                len: 0,
            }));
        }
        let fd = std::os::unix::io::AsRawFd::as_raw_fd(&file);
        let ptr = unsafe {
            // SAFETY: fd 来自已打开文件；len 由元数据取得；PROT_READ/MAP_PRIVATE 只读私有映射，失败返回 MAP_FAILED。
            mmap_ffi::mmap(
                std::ptr::null_mut(),
                len,
                mmap_ffi::PROT_READ,
                mmap_ffi::MAP_PRIVATE,
                fd,
                0,
            )
        };
        if ptr.is_null() || ptr == mmap_ffi::MAP_FAILED {
            return Err(FrameError::OutOfMemory {
                requested: len,
                available: 0,
            });
        }
        Ok(Arc::new(Self {
            ptr: ptr as *const u8,
            len,
        }))
    }
}

#[cfg(unix)]
impl MemoryBlock for MmapBlock {
    fn len(&self) -> usize {
        self.len
    }

    fn bytes(&self) -> &[u8] {
        if self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: ptr 为 open 成功返回的有效映射段，len 与映射长度一致；切片生命周期受 `Arc<Self>` 约束。
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

#[cfg(unix)]
impl Drop for MmapBlock {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: ptr 为 open 成功映射的段，len 为构造期登记的映射长度；drop 单次解除，无重复 munmap。
            unsafe {
                mmap_ffi::munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

/// 后端分配回写的不透明设备缓冲标识；零值为骨架占位，主机侧不解引用（ADR-S-001）。
/// 与 [`crate::device::framework::NativeHandle`] 的 `raw` 同口径；真实索引由后端端口回写。
pub type BufferId = usize;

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
    /// 设备常驻缓冲：仅簿籍后端回写的 [`BufferId`]，主机侧不解引用；
    /// 真实分配 / 释放由后端适配端口收口，中立层不持后端指针类型（ADR-S-001）。
    Device { buffer_id: BufferId },
}

#[cfg(any(
    feature = "metal",
    feature = "sycl",
    feature = "cuda",
    feature = "musa",
    feature = "opencl",
    feature = "vulkan",
    feature = "rocm"
))]
impl Drop for Storage {
    fn drop(&mut self) {
        // native 桥持久页锁定联动：host 内存释放前通知已加载桥按区间注销。
        // CPU / Device 无 host 注册，直接返回；Device 的 buffer 释放走后端适配端口
        // （ADR-S-005），骨架态端口缺省为 no-op，零值 buffer_id 不解引用。字段在 drop
        // 之后才释放，host 区间仍有效。
        if self.device.is_cpu() {
            return;
        }
        if let Some(bytes) = self.host_bytes() {
            crate::device::driver::host_unregister(bytes.as_ptr() as *mut u8, bytes.len());
        }
    }
}

impl std::fmt::Debug for StorageKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StorageKind::Owned { bytes } => write!(f, "Owned({}B)", bytes.len()),
            StorageKind::Slice {
                byte_offset, len, ..
            } => write!(f, "Slice@{byte_offset}+{len}B"),
            StorageKind::Device { buffer_id } => write!(f, "Device({buffer_id})"),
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
    /// 在指定设备上按字节数分配主机侧存储（设备侧分配经后端端口回写 [`BufferId`]）。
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
            // 设备侧：后端端口尚未接通（P2-1 骨架），仅以零值标识登记占用，不解引用。
            Ok(Arc::new(Self {
                kind: StorageKind::Device { buffer_id: 0 },
                dtype,
                device,
                align,
                byte_len,
            }))
        }
    }

    /// 装配一块归属设备的常驻缓冲（P2-1 标识簿籍）：仅登记后端回写的 `buffer_id`，
    /// 中立层不分配、不解引用；主机侧访问经 [`host_bytes`](Self::host_bytes) 返回 `None`。
    pub fn from_device(
        buffer_id: BufferId,
        dtype: DType,
        device: DeviceId,
        align: usize,
        byte_len: usize,
    ) -> Result<Arc<Self>> {
        if align == 0 {
            return Err(FrameError::InvalidState("storage align must be > 0".into()));
        }
        if device.is_cpu() {
            return Err(FrameError::InvalidState(
                "device storage requires a non-CPU device".into(),
            ));
        }
        Ok(Arc::new(Self {
            kind: StorageKind::Device { buffer_id },
            dtype,
            device,
            align,
            byte_len,
        }))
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

    /// 由 f32 元素向量零拷贝装配（重解释为字节，免一次全量 memcpy）。
    /// 仅 f32：其 4 字节布局无 padding，元素数 ×4 恰为字节长度。
    pub fn from_host_f32(elems: Vec<f32>, device: DeviceId) -> Arc<Self> {
        let byte_len = elems.len() * 4;
        let bytes = vec_into_bytes(elems);
        Arc::new(Self {
            kind: StorageKind::Owned { bytes },
            dtype: DType::F32,
            device,
            align: 1,
            byte_len,
        })
    }

    /// 由 f16 位模式（u16 元素）向量零拷贝装配；元素数 ×2 恰为字节长度。
    pub fn from_host_u16(elems: Vec<u16>, device: DeviceId) -> Arc<Self> {
        let byte_len = elems.len() * 2;
        let bytes = vec_into_bytes(elems);
        Arc::new(Self {
            kind: StorageKind::Owned { bytes },
            dtype: DType::F16,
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

    /// 打开文件映射为只读内存块（零拷贝来源）；非 unix 平台显式报不支持。
    pub fn mmap_block(path: &std::path::Path) -> Result<Arc<dyn MemoryBlock>> {
        #[cfg(unix)]
        {
            Ok(MmapBlock::open(path)?)
        }
        #[cfg(not(unix))]
        {
            Err(FrameError::InvalidState(
                "storage: mmap only available on unix".into(),
            ))
        }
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
            StorageKind::Device { .. } => None,
        }
    }

    /// 设备缓冲标识；主机归属块（Owned / Slice）返回 `None`。
    pub fn buffer_id(&self) -> Option<BufferId> {
        match &self.kind {
            StorageKind::Device { buffer_id } => Some(*buffer_id),
            StorageKind::Owned { .. } | StorageKind::Slice { .. } => None,
        }
    }
}

/// `Vec<T>` 零拷贝重解释为 `Vec<u8>`（元素无 padding，stride = `size_of::<T>()`），免一次全量 memcpy。
/// 仅用于 `T: Copy` 且位模式布局不依赖对齐敏感 padding 的数值类型（f32 / u16）。
fn vec_into_bytes<T: Copy>(v: Vec<T>) -> Vec<u8> {
    let stride = std::mem::size_of::<T>();
    assert!(
        v.len() <= isize::MAX as usize / stride,
        "vec byte length overflow"
    );
    let mut v = std::mem::ManuallyDrop::new(v);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: 转换前后指向同一分配；u8 对齐要求低于 T；len/cap 均按 stride 换算且未超 isize。
    unsafe { Vec::from_raw_parts(ptr as *mut u8, len * stride, cap * stride) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{DeviceId, Vendor};
    use crate::dtype::DType;

    /// 编译期守卫：`T: Send + Sync`；存储跨上下文共享，上界放松即编译失败。
    fn assert_send_sync<T: Send + Sync>() {}

    crate::rstest!(storage_is_send_sync, [] {
        assert_send_sync::<Storage>();
    });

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

    crate::rstest!(device_storage_registers_buffer_id, [] {
        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        let storage =
            Storage::from_device(7, DType::F32, gpu.clone(), 16, 64).expect("device storage");
        assert_eq!(storage.byte_len(), 64);
        assert_eq!(storage.dtype(), DType::F32);
        assert_eq!(storage.align(), 16);
        assert!(!storage.device().is_cpu());
        assert_eq!(storage.buffer_id(), Some(7));
        assert!(storage.host_bytes().is_none());
        assert!(format!("{storage:?}").contains("Device(7)"));
    });

    crate::rstest!(device_storage_zero_id_is_placeholder, [] {
        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        let storage = Storage::from_device(0, DType::F32, gpu, 1, 4).expect("placeholder");
        assert_eq!(storage.buffer_id(), Some(0));
        assert!(storage.host_bytes().is_none());
    });

    crate::rstest!(device_storage_cpu_rejected, [] {
        assert!(Storage::from_device(1, DType::F32, DeviceId::cpu(), 1, 4).is_err());
    });

    crate::rstest!(device_storage_zero_align_rejected, [] {
        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        assert!(Storage::from_device(1, DType::F32, gpu, 0, 4).is_err());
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

    #[cfg(unix)]
    crate::rstest!(mmap_block_borrows_file_bytes, [] {
        let path = std::env::temp_dir().join("llm-storage-mmap-test.bin");
        std::fs::write(&path, [1u8, 2, 3, 4, 5, 6, 7, 8]).expect("write fixture");
        let block = Storage::mmap_block(&path).expect("mmap");
        assert_eq!(block.len(), 8);
        assert_eq!(block.bytes(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        let slice = Storage::from_block(block, 2, 4, DType::U8, DeviceId::cpu()).expect("slice");
        assert_eq!(slice.host_bytes(), Some(&[3u8, 4, 5, 6][..]));
        let _ = std::fs::remove_file(&path);
    });

    #[cfg(unix)]
    crate::rstest!(mmap_missing_file_rejected, [] {
        let path = std::env::temp_dir().join("llm-storage-mmap-absent.bin");
        assert!(Storage::mmap_block(&path).is_err());
    });
}
