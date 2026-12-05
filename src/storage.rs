//! 底层内存块。`TensorView` 只是它的视图：共享 `Arc<Storage>`，
//! 视图之间不复制字节；块归属（Owned / Slice / Device）与字节长度在构造期固定，
//! 复用池与跨块分配属 P2 接线边界，骨架期不经池中转。

use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::std::error::{FrameError, Result};
use crate::std::remote::{check_range, RemoteTransport};
use crate::std::wire::RangeSource;
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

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

/// Linux 文件描述符随机访问提示：普通 read 句柄（非 mmap）用 `posix_fadvise`，非 Linux 平台无等价物，跳过。
#[cfg(target_os = "linux")]
mod fadvise_ffi {
    extern "C" {
        pub fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    pub const POSIX_FADV_RANDOM: i32 = 5;
}

/// 可被切片共享的内存块抽象（mmap / 外部缓冲区 /  arena 均可实现）。
pub trait MemoryBlock: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn bytes(&self) -> &[u8];
}

/// 按需读入后端：条目未物化时按区间把字节拷进调用方缓冲。与整块映射的 [`MemoryBlock`]
/// 正交——后者交付共享切片，前者按偏移 / 长度供给一次读入，支撑惰性条目首次访问物化。
pub trait LazySource: Send + Sync {
    /// 后端承载的总字节数。
    fn len(&self) -> usize;

    /// 后端是否为空。
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 把 `[offset, offset + len)` 段拷进 `out`；`out` 长度须等于 `len`。
    ///
    /// 越界、溢出或容量不符返回 [`FrameError::Format`]；读不出来由具体后端给类别。
    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>;
}

/// 惰性后端即满足中立区间源契约：解析回路只依赖 [`RangeSource`]，不绑定本层惰性语义。
impl<T: LazySource + ?Sized> RangeSource for T {
    fn len(&self) -> usize {
        LazySource::len(self)
    }

    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        LazySource::read_into(self, offset, len, out)
    }
}

/// 持有向量的按需读入后端：测试夹具与已物化进内存的装配路径复用。
pub struct LazyOwned(Vec<u8>);

impl LazyOwned {
    /// 持有一段字节。
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }
}

impl LazySource for LazyOwned {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        let end = check_range(self.0.len(), offset, len, out, "lazy source")?;
        out.copy_from_slice(&self.0[offset..end]);
        Ok(())
    }
}

/// 文件按需读入后端：物化时按区间 `seek` + `read_exact`，不全量映射或读入整份档案。
/// 打开句柄在构造期取得并由互斥锁复用：多次区间物化不重复 `open`；并发物化同一条目时串行化在同一把句柄上。
pub struct LazyFile {
    len: usize,
    file: Mutex<std::fs::File>,
}

impl LazyFile {
    /// 打开只读文件并登记总字节数；元数据读取失败归 [`FrameError::Format`]。
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|err| FrameError::Format(format!("lazy file: open {path:?}: {err}")))?;
        let len = file
            .metadata()
            .map_err(|err| FrameError::Format(format!("lazy file: stat {path:?}: {err}")))?
            .len() as usize;
        #[cfg(target_os = "linux")]
        {
            // 建议内核按随机访问预读；建议失败非致命，句柄已有效，继续按需读取。
            let fd = std::os::unix::io::AsRawFd::as_raw_fd(&file);
            let _ = unsafe { fadvise_ffi::posix_fadvise(fd, 0, 0, fadvise_ffi::POSIX_FADV_RANDOM) };
        }
        Ok(Self {
            len,
            file: Mutex::new(file),
        })
    }
}

impl LazySource for LazyFile {
    fn len(&self) -> usize {
        self.len
    }

    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        check_range(self.len, offset, len, out, "lazy file")?;
        let mut guard = self
            .file
            .lock()
            .map_err(|err| FrameError::Format(format!("lazy file: lock {err}")))?;
        let file = &mut *guard;
        std::io::Seek::seek(file, std::io::SeekFrom::Start(offset as u64))
            .map_err(|err| FrameError::Format(format!("lazy file: seek {err}")))?;
        std::io::Read::read_exact(file, out)
            .map_err(|err| FrameError::Format(format!("lazy file: read {err}")))?;
        Ok(())
    }
}

/// 文件只读映射块：档案字节由内核驻留，切片视图零拷贝借用，不经过 `Vec` 物化。
/// 映射地址按 `usize` 持有而非裸指针：段只读、生命周期由本类型 `Drop` 单次解除、跨线程仅并发读，
/// 故 `Send` / `Sync` 由字段自动派生，无需 `unsafe impl`；解引用只发生在 `bytes` 的单一受控点。
#[cfg(unix)]
pub struct MmapBlock {
    addr: usize,
    len: usize,
}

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
            return Ok(Arc::new(Self { addr: 0, len: 0 }));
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
            addr: ptr as usize,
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
        if self.addr == 0 {
            &[]
        } else {
            // SAFETY: addr 为 open 成功返回的有效映射段，len 与映射长度一致；切片生命周期受 `Arc<Self>` 约束。
            unsafe { std::slice::from_raw_parts(self.addr as *const u8, self.len) }
        }
    }
}

#[cfg(unix)]
impl Drop for MmapBlock {
    fn drop(&mut self) {
        if self.addr != 0 {
            // SAFETY: addr 为 open 成功映射的段，len 为构造期登记的映射长度；drop 单次解除，无重复 munmap。
            unsafe {
                mmap_ffi::munmap(self.addr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

/// mmap 按需读入后端：整包只读私有映射挂在 [`LazySource`] 端口上；物化时按区间从映射段拷进缓冲。
/// 与 [`MemoryBlock`] 即时零拷贝切片正交——本变体仍走 Lazy 物化缓存 / 淘汰 / 物化期复核口径，
/// 仅数据来源由 `seek+read` 换成内核映射段；映射生命周期随 `Arc<MmapBlock>`，Drop 复用既有 `munmap`。
#[cfg(unix)]
pub struct LazyMmap {
    block: Arc<MmapBlock>,
}

#[cfg(unix)]
impl LazyMmap {
    /// 打开文件并映射为只读私有段，包成按需读入后端；映射失败归 [`FrameError::OutOfMemory`]。
    pub fn open(path: &std::path::Path) -> Result<Arc<dyn LazySource>> {
        let block = MmapBlock::open(path)?;
        Ok(Arc::new(Self { block }))
    }
}

#[cfg(unix)]
impl LazySource for LazyMmap {
    fn len(&self) -> usize {
        self.block.len()
    }

    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        let end = check_range(self.block.len(), offset, len, out, "lazy mmap")?;
        let chunk = &self.block.bytes()[offset..end];
        out.copy_from_slice(chunk);
        Ok(())
    }
}

/// 远程按需读入后端：条目未物化时经 [`RemoteTransport`] 按 Range 取字节；端口隔离真实
/// HTTP 客户端与内存夹具。边界 / 容量校验与本地后端同口径，物化走同一 Lazy 缓存 / 复核回路。
pub struct LazyRemote {
    transport: Arc<dyn RemoteTransport>,
    len: usize,
}

impl LazyRemote {
    /// 绑定远程传输端口并登记总长；总长由端口探测取得，探测失败随端口错误上抛。
    pub fn open(transport: Arc<dyn RemoteTransport>) -> Result<Arc<dyn LazySource>> {
        let len = transport.content_len()?;
        Ok(Arc::new(Self { transport, len }))
    }
}

impl LazySource for LazyRemote {
    fn len(&self) -> usize {
        self.len
    }

    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        check_range(self.len, offset, len, out, "lazy remote")?;
        self.transport.read_range(offset, len, out)
    }
}

/// 惰性本地后端选型：文件 `seek+read`（跨平台）或整包只读 mmap（unix）。策略档案化映射此枚举，见加载回路选型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyBackend {
    /// 每次物化按区间 `seek+read_exact`，句柄复用；无整包虚拟映射，兼容非 unix。
    File,
    /// 整包只读私有映射，物化时按区间从映射段拷贝；仅 unix，适用可信静态权重文件。
    Mmap,
}

/// 按选型打开惰性本地后端；非 unix 选 [`LazyBackend::Mmap`] 显式报不支持。
pub fn lazy_source(path: &std::path::Path, backend: LazyBackend) -> Result<Arc<dyn LazySource>> {
    match backend {
        LazyBackend::File => Ok(Arc::new(LazyFile::open(path)?)),
        LazyBackend::Mmap => {
            #[cfg(unix)]
            {
                LazyMmap::open(path)
            }
            #[cfg(not(unix))]
            {
                Err(FrameError::InvalidState(
                    "storage: mmap only available on unix".into(),
                ))
            }
        }
    }
}

/// 后端分配回写的不透明设备缓冲标识；零值为骨架占位，主机侧不解引用（ADR-S-001）。
/// 与 [`crate::device::framework::NativeHandle`] 的 `raw` 同口径；真实索引由后端端口回写。
pub type BufferId = usize;

/// 归属主机的已分配缓冲：按元素类型保留原始对齐，避免在对齐 1 的 `Vec<u8>` 上派生
/// 需更高对齐的 `&[f32]` / `&[u16]` 引用——引用派生与去分配两侧对齐各自一致。
#[derive(Debug)]
pub enum OwnedBuffer {
    Bytes(Vec<u8>),
    F32(Vec<f32>),
    U16(Vec<u16>),
}

impl OwnedBuffer {
    /// 字节长度（元素数 × stride，无 padding）。
    fn byte_len(&self) -> usize {
        match self {
            OwnedBuffer::Bytes(b) => b.len(),
            OwnedBuffer::F32(v) => v.len() * std::mem::size_of::<f32>(),
            OwnedBuffer::U16(v) => v.len() * std::mem::size_of::<u16>(),
        }
    }

    /// 按位字节视图：`&[T]` → `&[u8]`，u8 对齐 1 不高于 `T`，方向安全（反向派生才越界）。
    fn bytes(&self) -> &[u8] {
        match self {
            OwnedBuffer::Bytes(b) => b,
            OwnedBuffer::F32(v) => slice_as_bytes(v.as_slice()),
            OwnedBuffer::U16(v) => slice_as_bytes(v.as_slice()),
        }
    }
}

/// `&[T]` 按位派生 `&[u8]`（`T: Copy`，布局无 padding）。
///
/// SAFETY: 调用方保证元素无 padding 且字节长度 = 元素数 × `size_of::<T>()`；u8 对齐低于 `T`，
/// 从高对齐分配取低对齐引用不违反引用有效性。
pub(crate) fn slice_as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    let byte_len = std::mem::size_of_val(slice);
    if byte_len == 0 {
        return &[];
    }
    // SAFETY: 指针指向 `slice` 分配内、长度不超分配；u8 对齐要求 ≤ `T` 对齐。
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) }
}

/// 可变字节视图：与 [`slice_as_bytes`] 同一契约，供桥按字节区间回写 host 缓冲。
///
/// SAFETY: 调用方保证元素无 padding；写方只按目标元素类型的位模式写入。
pub(crate) fn slice_as_bytes_mut<T: Copy>(slice: &mut [T]) -> &mut [u8] {
    let byte_len = std::mem::size_of_val(slice);
    if byte_len == 0 {
        return &mut [];
    }
    // SAFETY: 指针指向 `slice` 分配内、长度不超分配；u8 对齐要求 ≤ `T` 对齐。
    unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, byte_len) }
}

/// 惰性物化缓存：成功字节以 `Arc` 句柄共享（可被上层长期持有而不悬空），失败消息留档；
/// 整槽经 `RwLock` 包裹、可重置——`evict` 淘汰回退清空整槽，允许后端重载。
#[derive(Default)]
pub struct LazyCache {
    bytes: Option<Arc<[u8]>>,
    error: Option<String>,
}

/// 取共享读守卫；锁被污染时映射为不变量错误（Result 出口统一口径）。
fn read_guard<T>(lock: &RwLock<T>) -> Result<RwLockReadGuard<'_, T>> {
    lock.read()
        .map_err(|_| FrameError::InvalidState("mutex poisoned".into()))
}

/// 取独占写守卫；锁被污染时映射为不变量错误（Result 出口统一口径）。
fn write_guard<T>(lock: &RwLock<T>) -> Result<RwLockWriteGuard<'_, T>> {
    lock.write()
        .map_err(|_| FrameError::InvalidState("mutex poisoned".into()))
}

/// 存储归属。
pub enum StorageKind {
    /// 本进程持有并拥有的类型化缓冲。
    Owned { buf: OwnedBuffer },
    /// 指向更大内存块的切片（零拷贝视图 / mmap 段）。
    Slice {
        base: Arc<dyn MemoryBlock>,
        byte_offset: usize,
        len: usize,
    },
    /// 设备常驻缓冲：仅簿籍后端回写的 [`BufferId`]，主机侧不解引用；
    /// 真实分配 / 释放由后端适配端口收口，中立层不持后端指针类型（ADR-S-001）。
    /// `release` 为可选释放回调（最后一持引用 drop 时按 id 幂等回收；`None` 表示
    /// 释放仍由后端适配端口收口，如装配期簿籍缓冲）。
    Device {
        buffer_id: BufferId,
        release: Option<DeviceRelease>,
    },
    /// 惰性按需读入：字节尚未物化，首次经 [`Storage::materialized`] 从 [`LazySource`]
    /// 读入并缓存；未物化前 [`host_bytes`](Self::host_bytes) 返回 `None`，几何回退精度 × 形状推算。
    /// 缓存槽可重置：[`evict`](Self::evict) 淘汰后允许重新读入。
    Lazy {
        source: Arc<dyn LazySource>,
        offset: usize,
        len: usize,
        /// 装配期登记的条目块级校验和（FNV-1a32）；`None` 表示线格式未携带校验和，物化期跳过对账。
        checksum: Option<u32>,
        cached: Arc<RwLock<LazyCache>>,
    },
}

/// 设备缓冲释放回调：中立层仅持类型擦除闭包（簿籍语义），后端类型与调用网关
/// 留在 driver 层（ADR-S-001）。
pub type DeviceRelease = Box<dyn Fn(BufferId) + Send + Sync>;

impl Drop for Storage {
    fn drop(&mut self) {
        // native 桥持久页锁定联动：host 内存释放前通知已加载桥按区间注销。
        // CPU / Device 无 host 注册，直接返回；Device 的 buffer 释放走后端适配端口
        // （ADR-S-005），骨架态端口缺省为 no-op，零值 buffer_id 不解引用。字段在 drop
        // 之后才释放，host 区间仍有效。
        if self.device.is_cpu() {
            return;
        }
        if let StorageKind::Device {
            buffer_id,
            release: Some(release),
        } = &self.kind
        {
            // 驻留轨输出缓冲：最后一持视图 drop 即按 id 回收（driver 层闭包内幂等）。
            if *buffer_id != 0 {
                release(*buffer_id);
            }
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
        if let Some(bytes) = self.host_bytes() {
            crate::device::driver::host_unregister(bytes.as_ptr() as *mut u8, bytes.len());
        }
    }
}

impl std::fmt::Debug for StorageKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StorageKind::Owned { buf } => write!(f, "Owned({}B)", buf.byte_len()),
            StorageKind::Slice {
                byte_offset, len, ..
            } => write!(f, "Slice@{byte_offset}+{len}B"),
            StorageKind::Device { buffer_id, .. } => write!(f, "Device({buffer_id})"),
            StorageKind::Lazy { offset, len, .. } => write!(f, "Lazy@{offset}+{len}B"),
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
                kind: StorageKind::Owned {
                    buf: OwnedBuffer::Bytes(bytes),
                },
                dtype,
                device,
                align,
                byte_len,
            }))
        } else {
            // 设备侧：后端端口尚未接通（P2-1 骨架），仅以零值标识登记占用，不解引用。
            Ok(Arc::new(Self {
                kind: StorageKind::Device {
                    buffer_id: 0,
                    release: None,
                },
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
            kind: StorageKind::Device {
                buffer_id,
                release: None,
            },
            dtype,
            device,
            align,
            byte_len,
        }))
    }

    /// 设备常驻缓冲 + 释放回调：视图最后一持 drop 时按 id 回收（driver 层驻留轨
    /// 输出用；与 [`from_device`](Self::from_device) 的簿籍口径互补）。
    pub fn from_device_released(
        buffer_id: BufferId,
        release: DeviceRelease,
        dtype: DType,
        device: DeviceId,
        align: usize,
        byte_len: usize,
    ) -> Result<Arc<Self>> {
        let storage = Self::from_device(buffer_id, dtype, device, align, byte_len)?;
        let mut exclusive = storage;
        let inner = Arc::get_mut(&mut exclusive).ok_or_else(|| {
            FrameError::InvalidState("device storage release wiring failed".into())
        })?;
        if let StorageKind::Device { release: slot, .. } = &mut inner.kind {
            *slot = Some(release);
        }
        Ok(exclusive)
    }

    /// 类型化主机缓冲统一装配：字节长度与对齐由 `T` 派生，缓冲变体经构造器注入。
    fn from_host_typed<T: Copy + 'static>(
        elems: Vec<T>,
        buf: fn(Vec<T>) -> OwnedBuffer,
        dtype: DType,
        device: DeviceId,
    ) -> Arc<Self> {
        let byte_len = elems.len() * std::mem::size_of::<T>();
        Arc::new(Self {
            kind: StorageKind::Owned { buf: buf(elems) },
            dtype,
            device,
            align: std::mem::align_of::<T>(),
            byte_len,
        })
    }

    /// 由主机字节块装配已就绪存储（参考内核产出 / 测试夹具用）；对齐按 1 处理。
    pub fn from_host(bytes: Vec<u8>, dtype: DType, device: DeviceId) -> Arc<Self> {
        Self::from_host_typed(bytes, OwnedBuffer::Bytes, dtype, device)
    }

    /// 由 f32 元素向量装配（保留类型化缓冲，按 4 字节对齐派生引用；元素数 ×4 恰为字节长度）。
    pub fn from_host_f32(elems: Vec<f32>, device: DeviceId) -> Arc<Self> {
        Self::from_host_typed(elems, OwnedBuffer::F32, DType::F32, device)
    }

    /// 由 f16 位模式（u16 元素）向量装配（保留类型化缓冲，按 2 字节对齐派生引用）。
    pub fn from_host_u16(elems: Vec<u16>, device: DeviceId) -> Arc<Self> {
        Self::from_host_typed(elems, OwnedBuffer::U16, DType::F16, device)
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

    /// 由按需读入后端装配惰性存储：区间 `[offset, offset + len)` 登记在册，字节暂不读入；
    /// 首次 [`materialized`](Self::materialized) 触发后端读入并缓存。
    pub fn from_lazy(
        source: Arc<dyn LazySource>,
        offset: usize,
        len: usize,
        dtype: DType,
        device: DeviceId,
        checksum: Option<u32>,
    ) -> Result<Arc<Self>> {
        if offset
            .checked_add(len)
            .map(|end| end > source.len())
            .unwrap_or(true)
        {
            return Err(FrameError::InvalidState(
                "storage lazy range out of source bounds".into(),
            ));
        }
        let elem = dtype.byte_len(1);
        if elem == 0 || !len.is_multiple_of(elem) {
            return Err(FrameError::Format(format!(
                "storage lazy: segment {len}B not aligned to {dtype:?} element {elem}B"
            )));
        }
        Ok(Arc::new(Self {
            kind: StorageKind::Lazy {
                source,
                offset,
                len,
                checksum,
                cached: Arc::new(RwLock::new(LazyCache::default())),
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
            Err(FrameError::InvalidState(format!(
                "storage: mmap only available on unix: {}",
                path.display()
            )))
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

    /// 是否为惰性按需读入条目（供包级水位回退筛选用，不暴露内部变体匹配）。
    #[must_use]
    pub fn is_lazy(&self) -> bool {
        matches!(&self.kind, StorageKind::Lazy { .. })
    }

    /// 主机侧可读取字节；设备侧 / 未物化 Lazy 返回 `None`。
    ///
    /// 已物化 Lazy 的字节存于可重置锁槽，按借用模型不向外借裸切片（避免守卫生命周期逃逸）；
    /// 取 Lazy 字节请走 [`materialized`](Self::materialized) 所有权句柄。
    pub fn host_bytes(&self) -> Option<&[u8]> {
        match &self.kind {
            StorageKind::Owned { buf } => Some(buf.bytes()),
            StorageKind::Slice {
                base,
                byte_offset,
                len,
            } => Some(&base.bytes()[*byte_offset..*byte_offset + len]),
            StorageKind::Device { .. } | StorageKind::Lazy { .. } => None,
        }
    }

    /// 主机侧驻留字节长度：不借裸切片，仅读槽位状态即可判定 Lazy 是否已物化，供驻留计数使用。
    /// 设备侧 / 未物化 Lazy 返回 `None`。
    pub fn resident_len(&self) -> Option<usize> {
        match &self.kind {
            StorageKind::Lazy { cached, .. } => cached
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .bytes
                .as_ref()
                .map(|b| b.len()),
            _ => self.host_bytes().map(<[u8]>::len),
        }
    }

    /// 主机侧已驻留：可直接借出主机字节，或 Lazy 槽位已有缓存字节。未物化 Lazy 与设备侧返回 `false`。
    pub fn is_resident(&self) -> bool {
        self.resident_len().is_some()
    }

    /// 主机侧 f32 类型化切片；非 F32 类型化归属缓冲返回 `None`（其余路径走字节解码回退）。
    pub fn host_f32(&self) -> Option<&[f32]> {
        match &self.kind {
            StorageKind::Owned {
                buf: OwnedBuffer::F32(v),
            } => Some(v.as_slice()),
            _ => None,
        }
    }

    /// 主机侧 f16 位模式（u16）类型化切片；非 U16 类型化归属缓冲返回 `None`。
    pub fn host_u16(&self) -> Option<&[u16]> {
        match &self.kind {
            StorageKind::Owned {
                buf: OwnedBuffer::U16(v),
            } => Some(v.as_slice()),
            _ => None,
        }
    }

    /// 物化并返回所有权句柄：Lazy 从后端读入登记区间并缓存为 `Arc<[u8]>`，命中复用共享句柄；
    /// 非惰性存储把主机字节克隆为所有权句柄。句柄脱离锁槽独立存活，可被上层长期持有而不悬空。
    ///
    /// # Errors
    /// 后端读入失败（错误留档，淘汰前重试仍返回同一错误）；无主机字节且非惰性存储时返回不变量错误。
    pub fn materialized(&self) -> Result<Arc<[u8]>> {
        match &self.kind {
            StorageKind::Lazy {
                source,
                offset,
                len,
                checksum,
                cached,
            } => {
                let peek = read_guard(cached)?;
                if let Some(bytes) = peek.bytes.clone() {
                    return Ok(bytes);
                }
                if let Some(err) = peek.error.clone() {
                    return Err(FrameError::Format(format!(
                        "storage lazy materialize: {err}"
                    )));
                }
                drop(peek);
                // 读入 / 对账失败：错误留档到缓存槽并回传同一 Format 错误，evict 后可重载。
                let fail = |msg: String| -> Result<Arc<[u8]>> {
                    write_guard(cached)?.error = Some(msg.clone());
                    Err(FrameError::Format(format!(
                        "storage lazy materialize: {msg}"
                    )))
                };
                let mut buf = vec![0u8; *len];
                if let Err(err) = source.read_into(*offset, *len, &mut buf) {
                    return fail(err.to_string());
                }
                // 块级校验和在装配期不读 chunk，推迟到物化取出字节后对账；不符与读失败同槽留档，evict 后可重载。
                if let Some(expected) = checksum {
                    if crate::std::wire::fnv1a32(&buf) != *expected {
                        return fail("lazy checksum mismatch".to_string());
                    }
                }
                let mut guard = write_guard(cached)?;
                if guard.bytes.is_none() {
                    guard.bytes = Some(Arc::from(buf.into_boxed_slice()));
                    guard.error = None;
                }
                // 不变量：上方 `bytes.is_none()` 分支已写入 `Some`，已 `Some` 分支原样保留，两条路径均非空。
                Ok(guard.bytes.as_ref().expect("lazy filled").clone())
            }
            _ => self
                .host_bytes()
                .map(<[u8]>::to_vec)
                .map(Vec::into_boxed_slice)
                .map(Arc::from)
                .ok_or_else(|| {
                    FrameError::InvalidState("storage: no host bytes to materialize".into())
                }),
        }
    }

    /// 惰性条目显式物化：从后端读入登记区间并缓存；已物化返回缓存字节，物化失败返回缓存错误。
    /// 非惰性存储直接返回主机字节；无主机字节返回不变量错误。
    ///
    /// 裸借用出口不支持 Lazy：可重置锁槽内的字节不能借局部守卫逃逸到 `self` 生命周期；
    /// Lazy 请改走 [`materialized`](Self::materialized) 所有权句柄。
    pub fn materialize(&self) -> Result<&[u8]> {
        match &self.kind {
            StorageKind::Lazy { .. } => Err(FrameError::InvalidState(
                "storage: lazy bytes via materialized() handle, not materialize()".into(),
            )),
            _ => self.host_bytes().ok_or_else(|| {
                FrameError::InvalidState("storage: no host bytes to materialize".into())
            }),
        }
    }

    /// 淘汰回收：仅 Lazy 清空已物化字节与留档错误，允许后续重新读入；返回是否清掉了任一缓存。
    /// 命中的 `Arc<[u8]>` 句柄若仍被上层持有，堆内存存活到句柄释放，不影响槽位状态。
    pub fn evict(&self) -> bool {
        match &self.kind {
            StorageKind::Lazy { cached, .. } => {
                let mut guard = cached.write().unwrap_or_else(|e| e.into_inner());
                let had = guard.bytes.is_some() || guard.error.is_some();
                guard.bytes = None;
                guard.error = None;
                had
            }
            _ => false,
        }
    }

    /// 设备缓冲标识；主机归属块（Owned / Slice / Lazy）返回 `None`。
    pub fn buffer_id(&self) -> Option<BufferId> {
        match &self.kind {
            StorageKind::Device { buffer_id, .. } => Some(*buffer_id),
            StorageKind::Owned { .. } | StorageKind::Slice { .. } | StorageKind::Lazy { .. } => {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::identity::{DeviceId, Vendor};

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

    crate::rstest!(lazy_owned_reads_interval_and_rejects_bounds, [] {
        let source = LazyOwned::new(vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(LazySource::len(&source), 6);
        assert!(!source.is_empty());
        let mut out = [0u8; 3];
        LazySource::read_into(&source, 2, 3, &mut out).expect("read");
        assert_eq!(out, [3, 4, 5]);

        let mut bad = [0u8; 3];
        assert!(LazySource::read_into(&source, 5, 3, &mut bad).is_err());
        let mut short = [0u8; 2];
        assert!(LazySource::read_into(&source, 0, 3, &mut short).is_err());
    });

    crate::rstest!(lazy_source_is_send_sync, [] {
        assert_send_sync::<LazyOwned>();
    });

    /// 固定故障后端：`read_into` 恒返回错误，用于验证物化失败结果被缓存。
    struct FailingSource;

    impl LazySource for FailingSource {
        fn len(&self) -> usize {
            8
        }

        fn read_into(&self, _offset: usize, _len: usize, _out: &mut [u8]) -> Result<()> {
            Err(FrameError::InvalidState("mock lazy fail".into()))
        }
    }

    crate::rstest!(lazy_storage_materializes_once_and_caches, [] {
        let source = Arc::new(LazyOwned::new(vec![1u8, 2, 3, 4, 5, 6]));
        let storage =
            Storage::from_lazy(source, 2, 3, DType::U8, DeviceId::cpu(), None).expect("lazy");
        assert_eq!(storage.byte_len(), 3);
        assert!(storage.host_bytes().is_none(), "未物化不可借裸切片");
        assert!(!storage.is_resident(), "未物化不计驻留");
        assert_eq!(storage.resident_len(), None);
        assert_eq!(storage.buffer_id(), None);

        let bytes = storage.materialized().expect("materialize");
        assert_eq!(&*bytes, &[3, 4, 5]);
        assert!(storage.is_resident(), "物化后计入驻留");
        assert_eq!(storage.resident_len(), Some(3));
        assert!(storage.host_bytes().is_none(), "Lazy 字节不外借裸切片");
        let again = storage.materialized().expect("second");
        assert_eq!(&*again, &[3, 4, 5]);
        assert!(Arc::ptr_eq(&bytes, &again), "命中同一共享句柄");
        assert!(format!("{:?}", storage.kind()).contains("Lazy@2+3B"));
    });

    crate::rstest!(lazy_storage_rejects_out_of_source_range, [] {
        let source = Arc::new(LazyOwned::new(vec![1u8, 2, 3]));
        assert!(
            Storage::from_lazy(source, 2, 3, DType::U8, DeviceId::cpu(), None).is_err()
        );
    });

    crate::rstest!(lazy_storage_materialize_error_cached, [] {
        let storage = Storage::from_lazy(
            Arc::new(FailingSource),
            0,
            8,
            DType::U8,
            DeviceId::cpu(),
            None,
        )
        .expect("lazy");
        assert!(storage.materialized().is_err());
        assert!(storage.materialized().is_err(), "失败结果留档，未淘汰前二次仍报错");
        assert!(!storage.is_resident());
        assert!(storage.host_bytes().is_none());
    });

    crate::rstest!(lazy_storage_verifies_checksum_on_materialize, [] {
        use crate::std::wire::fnv1a32;
        let bytes = vec![1u8, 2, 3, 4];
        let good = fnv1a32(&bytes);
        let source = Arc::new(LazyOwned::new(bytes.clone()));
        let ok = Storage::from_lazy(
            source.clone(),
            0,
            4,
            DType::U8,
            DeviceId::cpu(),
            Some(good),
        )
        .expect("lazy");
        assert_eq!(&*ok.materialized().expect("materialize"), &[1, 2, 3, 4]);

        // 登记校验和与物化字节不符：对账失败，错误与读失败同槽留档，未淘汰前二次仍报错。
        let bad = Storage::from_lazy(
            source,
            0,
            4,
            DType::U8,
            DeviceId::cpu(),
            Some(good ^ 0xFFFF_FFFF),
        )
        .expect("lazy");
        let err = bad.materialized().expect_err("checksum mismatch");
        assert!(format!("{err}").contains("checksum mismatch"));
        assert!(bad.materialized().is_err(), "校验失败留档，未淘汰前二次仍报错");
    });

    crate::rstest!(lazy_storage_rejects_non_element_aligned_segment, [] {
        let source = Arc::new(LazyOwned::new(vec![0u8; 8]));
        let err = Storage::from_lazy(source, 0, 3, DType::F32, DeviceId::cpu(), None)
            .expect_err("unaligned segment");
        assert!(format!("{err}").contains("aligned"));
    });

    crate::rstest!(lazy_storage_evict_clears_cache_allows_reload, [] {
        let source = Arc::new(LazyOwned::new(vec![9u8, 8, 7, 6, 5, 4]));
        let storage =
            Storage::from_lazy(source, 1, 3, DType::U8, DeviceId::cpu(), None).expect("lazy");

        let handle = storage.materialized().expect("first");
        assert_eq!(&*handle, &[8, 7, 6]);
        assert!(storage.is_resident());

        assert!(storage.evict(), "淘汰已物化缓存，返回 true");
        assert!(!storage.is_resident(), "淘汰后不再驻留");
        assert_eq!(storage.resident_len(), None);

        // 所有权句柄脱离锁槽独立存活：槽位已清空，上层持有的句柄仍可读旧字节。
        assert_eq!(&*handle, &[8, 7, 6]);

        let reloaded = storage.materialized().expect("reload");
        assert_eq!(&*reloaded, &[8, 7, 6]);
        assert!(storage.is_resident());
        assert!(storage.evict(), "再次淘汰");
        assert!(!storage.evict(), "空槽淘汰返回 false");
    });

    crate::rstest!(alloc_cpu_owned, [] {
        let storage = Storage::alloc(16, DType::F32, DeviceId::cpu(), 1).expect("alloc");
        assert_eq!(storage.byte_len(), 16);
        assert_eq!(storage.dtype(), DType::F32);
        assert!(storage.host_bytes().is_some());
    });

    crate::rstest!(typed_buffer_roundtrip_preserves_elements, [] {
        let f32 = Storage::from_host_f32(vec![1.5, -2.25, 3.0], DeviceId::cpu());
        assert_eq!(f32.host_f32(), Some(&[1.5f32, -2.25, 3.0][..]));
        assert_eq!(f32.host_u16(), None);
        assert_eq!(f32.align(), std::mem::align_of::<f32>());
        assert_eq!(f32.host_bytes().expect("host bytes").len(), 12);

        let u16 = Storage::from_host_u16(vec![1u16, 2, 3], DeviceId::cpu());
        assert_eq!(u16.host_u16(), Some(&[1u16, 2, 3][..]));
        assert_eq!(u16.host_f32(), None);
        assert_eq!(u16.align(), std::mem::align_of::<u16>());
        assert_eq!(u16.host_bytes().expect("host bytes").len(), 6);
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

    crate::rstest!(device_storage_release_fires_on_last_drop, [] {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        let freed = Arc::new(AtomicUsize::new(0));
        let seen = freed.clone();
        let storage = Storage::from_device_released(
            3,
            Box::new(move |id| {
                assert_eq!(id, 3);
                seen.fetch_add(1, Ordering::SeqCst);
            }),
            DType::F32,
            gpu.clone(),
            4,
            16,
        )
        .expect("released storage");
        assert_eq!(storage.buffer_id(), Some(3));
        let twin = storage.clone();
        assert_eq!(freed.load(Ordering::SeqCst), 0, "双持引用不触发释放");
        drop(twin);
        assert_eq!(freed.load(Ordering::SeqCst), 0, "尚有一持引用");
        drop(storage);
        assert_eq!(freed.load(Ordering::SeqCst), 1, "最后一持 drop 恰好释放一次");
    });

    crate::rstest!(device_storage_release_skips_zero_id, [] {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        let freed = Arc::new(AtomicUsize::new(0));
        let seen = freed.clone();
        let storage = Storage::from_device_released(
            0,
            Box::new(move |_id| {
                seen.fetch_add(1, Ordering::SeqCst);
            }),
            DType::F32,
            gpu.clone(),
            4,
            16,
        )
        .expect("released storage");
        drop(storage);
        assert_eq!(freed.load(Ordering::SeqCst), 0, "零值 id 不解引用（簿籍占位）");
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
        let path = std::env::temp_dir().join(format!("llm-storage-mmap-test-{}.bin", std::process::id()));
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
        let path = std::env::temp_dir().join(format!("llm-storage-mmap-absent-{}.bin", std::process::id()));
        assert!(Storage::mmap_block(&path).is_err());
    });

    crate::rstest!(lazy_file_reads_interval_and_rejects_missing, [] {
        let path = std::env::temp_dir().join(format!("llm-storage-lazy-file-{}.bin", std::process::id()));
        std::fs::write(&path, [10u8, 20, 30, 40, 50, 60]).expect("write fixture");
        let source = LazyFile::open(&path).expect("open");
        assert_eq!(LazySource::len(&source), 6);
        let storage =
            Storage::from_lazy(Arc::new(source), 1, 3, DType::U8, DeviceId::cpu(), None).expect("lazy");
        assert!(!storage.is_resident());
        let bytes = storage.materialized().expect("materialize");
        assert_eq!(&*bytes, &[20, 30, 40]);

        let absent = std::env::temp_dir().join(format!("llm-storage-lazy-file-absent-{}.bin", std::process::id()));
        assert!(LazyFile::open(&absent).is_err());
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(lazy_file_reuses_handle_and_reseeks_across_intervals, [] {
        let path = std::env::temp_dir().join(format!("llm-storage-lazy-file-reuse-{}.bin", std::process::id()));
        std::fs::write(&path, [10u8, 20, 30, 40, 50, 60]).expect("write fixture");
        let source = Arc::new(LazyFile::open(&path).expect("open"));
        // 两段共享同一把复用句柄；第一段物化后句柄停在偏移 4，第二段回到偏移 0，验证每次读取重新定位而非沿用停留偏移。
        let first =
            Storage::from_lazy(source.clone(), 1, 3, DType::U8, DeviceId::cpu(), None).expect("lazy");
        let second =
            Storage::from_lazy(source.clone(), 0, 2, DType::U8, DeviceId::cpu(), None).expect("lazy");
        assert_eq!(&*first.materialized().expect("first"), &[20, 30, 40]);
        assert_eq!(&*second.materialized().expect("second"), &[10, 20]);
        let _ = std::fs::remove_file(&path);
    });

    #[cfg(unix)]
    crate::rstest!(lazy_mmap_reads_interval_and_rejects_bounds, [] {
        let path = std::env::temp_dir().join(format!("llm-storage-lazy-mmap-{}.bin", std::process::id()));
        std::fs::write(&path, [10u8, 20, 30, 40, 50, 60]).expect("write fixture");
        let source = LazyMmap::open(&path).expect("open mmap lazy");
        assert_eq!(LazySource::len(&*source), 6);
        let mut out = [0u8; 3];
        LazySource::read_into(&*source, 1, 3, &mut out).expect("read");
        assert_eq!(out, [20, 30, 40]);
        let mut bad = [0u8; 3];
        assert!(LazySource::read_into(&*source, 5, 3, &mut bad).is_err());
        let mut short = [0u8; 2];
        assert!(LazySource::read_into(&*source, 0, 3, &mut short).is_err());
        let _ = std::fs::remove_file(&path);
    });

    #[cfg(unix)]
    crate::rstest!(lazy_mmap_is_send_sync, [] {
        assert_send_sync::<LazyMmap>();
    });

    #[cfg(unix)]
    crate::rstest!(lazy_source_factory_selects_file_and_mmap, [] {
        let path = std::env::temp_dir().join(format!("llm-storage-lazy-factory-{}.bin", std::process::id()));
        std::fs::write(&path, [1u8, 2, 3, 4]).expect("write fixture");
        let mmap = lazy_source(&path, LazyBackend::Mmap).expect("mmap backend");
        let file = lazy_source(&path, LazyBackend::File).expect("file backend");
        let mmap_storage =
            Storage::from_lazy(mmap, 0, 4, DType::U8, DeviceId::cpu(), None).expect("lazy mmap");
        let file_storage =
            Storage::from_lazy(file, 0, 4, DType::U8, DeviceId::cpu(), None).expect("lazy file");
        assert_eq!(&*mmap_storage.materialized().expect("mmap mat"), &[1, 2, 3, 4]);
        assert_eq!(&*file_storage.materialized().expect("file mat"), &[1, 2, 3, 4]);
        let _ = std::fs::remove_file(&path);
    });

    /// 内存远程夹具：持有整包字节，按区间切片；验证 [`LazyRemote`] 端口契约不触网。
    struct MemRemote {
        bytes: Vec<u8>,
    }

    impl RemoteTransport for MemRemote {
        fn content_len(&self) -> Result<usize> {
            Ok(self.bytes.len())
        }

        fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
            let end = offset
                .checked_add(len)
                .ok_or_else(|| FrameError::Format("remote: range overflow".into()))?;
            let chunk = self
                .bytes
                .get(offset..end)
                .ok_or_else(|| FrameError::Format("remote: range out of bounds".into()))?;
            if out.len() != len {
                return Err(FrameError::Format(format!(
                    "remote: capacity {} != {len}",
                    out.len()
                )));
            }
            out.copy_from_slice(chunk);
            Ok(())
        }
    }

    crate::rstest!(lazy_remote_reads_interval_and_rejects_bounds, [] {
        let source = LazyRemote::open(Arc::new(MemRemote {
            bytes: vec![10, 20, 30, 40, 50, 60],
        }))
        .expect("open remote");
        assert_eq!(source.len(), 6);
        let mut out = [0u8; 3];
        source.read_into(1, 3, &mut out).expect("read");
        assert_eq!(out, [20, 30, 40]);
        let mut bad = [0u8; 3];
        assert!(source.read_into(5, 3, &mut bad).is_err());
        let mut short = [0u8; 2];
        assert!(source.read_into(0, 3, &mut short).is_err());
    });

    crate::rstest!(lazy_remote_is_send_sync, [] {
        assert_send_sync::<LazyRemote>();
    });

    crate::rstest!(lazy_remote_materializes_via_storage, [] {
        let source = LazyRemote::open(Arc::new(MemRemote {
            bytes: vec![1, 2, 3, 4],
        }))
        .expect("open remote");
        let storage =
            Storage::from_lazy(source, 0, 4, DType::U8, DeviceId::cpu(), None).expect("lazy");
        assert!(!storage.is_resident());
        assert_eq!(&*storage.materialized().expect("materialize"), &[1, 2, 3, 4]);
    });
}
