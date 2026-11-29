//! 执行上下文：设备绑定、原生资源句柄、Stream / 队列、显存与内存缓存分配、
//! 中间结果存取。一次 forward / 一步调度对应一个 `Context`。

use crate::device::framework::Framework;
use crate::device::DeviceId;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, RwLock};

/// 执行流：命令入队、同步、查询完成状态。具体后端把命令录到原生队列。
pub trait Stream: Send + Sync {
    fn submit(&self, label: &str) -> Result<()>;
    fn sync(&self) -> Result<()>;
    fn is_idle(&self) -> bool;
}

/// 多 Stream 轮转队列；后端可按算子依赖选择同流或跨流。
#[derive(Clone)]
pub struct StreamQueue {
    streams: VecDeque<Arc<dyn Stream>>,
    round: usize,
}

impl StreamQueue {
    pub fn new(streams: Vec<Arc<dyn Stream>>) -> Self {
        Self {
            streams: VecDeque::from(streams),
            round: 0,
        }
    }

    pub fn current(&self) -> Option<&Arc<dyn Stream>> {
        self.streams.get(self.round % self.streams.len().max(1))
    }

    pub fn advance(&mut self) {
        self.round = self.round.wrapping_add(1);
    }
}

/// 尺寸分级的缓存池：释放的块按大小类挂回空闲链表，复用避免反复分配。
/// 真实指针 / VA 由 framework 适配托管，这里只做簿籍。
#[derive(Clone, Debug, Default)]
pub struct MemoryPool {
    free: BTreeMap<usize, Vec<usize>>,
    allocated_bytes: usize,
    next_slot: usize,
}

impl MemoryPool {
    pub fn alloc(&mut self, bytes: usize, align: usize) -> Result<usize> {
        let class = size_class(bytes, align);
        if let Some(slot) = self.free.get_mut(&class).and_then(|v| v.pop()) {
            return Ok(slot);
        }
        if self.allocated_bytes + bytes > Self::cap() {
            return Err(FrameError::OutOfMemory {
                requested: bytes,
                available: Self::cap().saturating_sub(self.allocated_bytes),
            });
        }
        self.allocated_bytes += bytes;
        self.next_slot += 1;
        Ok(self.next_slot)
    }

    pub fn release(&mut self, slot: usize, bytes: usize, align: usize) {
        let class = size_class(bytes, align);
        self.free.entry(class).or_default().push(slot);
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    fn cap() -> usize {
        // 骨架占位：真实上限来自 EngineConfig.gpu_memory_utilization 探测。
        usize::MAX / 4
    }
}

fn size_class(bytes: usize, align: usize) -> usize {
    let aligned = bytes.div_ceil(align) * align;
    aligned.next_power_of_two().max(1)
}

/// 执行上下文集合：设备 / 框架 / Stream 队列 / 内存池 / 结果表。
#[derive(Clone)]
pub struct Context {
    device: DeviceId,
    framework: Framework,
    streams: Arc<RwLock<StreamQueue>>,
    pool: Arc<RwLock<MemoryPool>>,
    results: HashMap<String, TensorView>,
}

impl Context {
    pub fn new(device: DeviceId, framework: Framework) -> Self {
        Self {
            device,
            framework,
            streams: Arc::new(RwLock::new(StreamQueue::new(Vec::new()))),
            pool: Arc::new(RwLock::new(MemoryPool::default())),
            results: HashMap::new(),
        }
    }

    pub fn device(&self) -> DeviceId {
        self.device.clone()
    }

    pub fn framework(&self) -> Framework {
        self.framework
    }

    pub fn stream(&self) -> Option<Arc<dyn Stream>> {
        self.streams.read().ok()?.current().cloned()
    }

    pub fn pool(&self) -> &Arc<RwLock<MemoryPool>> {
        &self.pool
    }

    /// 登记中间结果（VM 寄存器 / 流水线阶段产物）。
    pub fn store_result(&mut self, name: impl Into<String>, tensor: TensorView) {
        self.results.insert(name.into(), tensor);
    }

    pub fn result(&self, name: &str) -> Option<&TensorView> {
        self.results.get(name)
    }

    pub fn take_result(&mut self, name: &str) -> Option<TensorView> {
        self.results.remove(name)
    }
}
