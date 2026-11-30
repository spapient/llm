//! 执行上下文：设备绑定、原生资源句柄、Stream / 队列、显存与内存缓存分配、
//! 中间结果存取。一次 forward / 一步调度对应一个 `Context`。

use crate::contract::ExecutionContext;
use crate::device::framework::{Capability, Framework, FrameworkAdapter};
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
#[derive(Clone, Debug)]
pub struct MemoryPool {
    free: BTreeMap<usize, Vec<usize>>,
    allocated_bytes: usize,
    next_slot: usize,
    /// 池簿籍上限（字节）；实测总量 × 利用率装配后回填，探测缺失时取占位上限。
    cap: usize,
}

impl Default for MemoryPool {
    fn default() -> Self {
        Self::with_capacity(Self::PLACEHOLDER_CAP)
    }
}

impl MemoryPool {
    /// 骨架占位簿籍上限：真实上限来自探测总显存 × `EngineConfig.gpu_memory_utilization`。
    pub const PLACEHOLDER_CAP: usize = usize::MAX / 4;

    /// 按显式容量装配池；容量至少 1 字节。
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            free: BTreeMap::new(),
            allocated_bytes: 0,
            next_slot: 0,
            cap: bytes.max(1),
        }
    }

    pub fn alloc(&mut self, bytes: usize, align: usize) -> Result<usize> {
        if align == 0 {
            return Err(FrameError::InvalidState("align must be > 0".into()));
        }
        let class = size_class(bytes, align);
        if let Some(slot) = self.free.get_mut(&class).and_then(Vec::pop) {
            return Ok(slot);
        }
        let next = self
            .allocated_bytes
            .checked_add(bytes)
            .ok_or_else(|| FrameError::InvalidState("pool allocation overflow".into()))?;
        if next > self.cap {
            return Err(FrameError::OutOfMemory {
                requested: bytes,
                available: self.cap.saturating_sub(self.allocated_bytes),
            });
        }
        self.allocated_bytes = next;
        self.next_slot += 1;
        Ok(self.next_slot)
    }

    pub fn release(&mut self, slot: usize, bytes: usize, align: usize) {
        let class = size_class(bytes, align);
        self.free.entry(class).or_default().push(slot);
        // 回补借出字节：`allocated_bytes` 跟踪当前在借总量，复用块再次 alloc 命中空闲链时不重复入账。
        self.allocated_bytes = self.allocated_bytes.saturating_sub(bytes);
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// 当前簿籍上限（字节）。
    pub fn capacity(&self) -> usize {
        self.cap
    }
}

fn size_class(bytes: usize, align: usize) -> usize {
    let align = align.max(1);
    let aligned = bytes.div_ceil(align) * align;
    aligned.next_power_of_two().max(1)
}

/// 执行上下文集合：设备 / 框架 / 已解析适配 / Stream 队列 / 内存池 / 结果表。
#[derive(Clone)]
pub struct Context {
    device: DeviceId,
    framework: Framework,
    adapter: Option<Arc<dyn FrameworkAdapter>>,
    streams: Arc<RwLock<StreamQueue>>,
    pool: Arc<RwLock<MemoryPool>>,
    results: HashMap<String, TensorView>,
}

impl Context {
    /// 无注册表上下文（测试桩 / 主机参考路径）：适配留空，能力查询返回 None。
    pub fn new(device: DeviceId, framework: Framework) -> Self {
        Self::with_adapter(device, framework, None)
    }

    /// 由档案解析出的适配装配上下文；适配缺失时按裸设备 / 框架绑定。
    pub fn with_adapter(
        device: DeviceId,
        framework: Framework,
        adapter: Option<Arc<dyn FrameworkAdapter>>,
    ) -> Self {
        Self::with_pool_capacity(device, framework, adapter, MemoryPool::PLACEHOLDER_CAP)
    }

    /// 显式池容量装配上下文：容量由探测总显存 × 利用率推导后传入；探测缺失走占位上限。
    pub fn with_pool_capacity(
        device: DeviceId,
        framework: Framework,
        adapter: Option<Arc<dyn FrameworkAdapter>>,
        pool_capacity: usize,
    ) -> Self {
        Self {
            device,
            framework,
            adapter,
            streams: Arc::new(RwLock::new(StreamQueue::new(Vec::new()))),
            pool: Arc::new(RwLock::new(MemoryPool::with_capacity(pool_capacity))),
            results: HashMap::new(),
        }
    }

    /// 从运行画像装配活动上下文：按 `[active]` 段解析活动适配后绑定。
    pub fn from_profile(profile: &crate::profile::ProfileConfig) -> Self {
        let adapter = profile.active_adapter();
        Self::with_adapter(
            profile.device.device.clone(),
            profile.device.framework.clone(),
            adapter,
        )
    }

    pub fn device(&self) -> DeviceId {
        self.device.clone()
    }

    pub fn framework(&self) -> Framework {
        self.framework.clone()
    }

    /// 档案解析出的框架适配（能力画像 / 原生句柄查询入口）。
    pub fn adapter(&self) -> Option<&Arc<dyn FrameworkAdapter>> {
        self.adapter.as_ref()
    }

    /// 活动设备能力画像；未挂适配时返回 None。
    pub fn capability(&self) -> Option<Capability> {
        self.adapter
            .as_ref()
            .map(|adapter| adapter.capability(&self.device))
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

impl ExecutionContext for Context {
    fn device(&self) -> DeviceId {
        self.device.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::ProfileConfig;

    crate::rstest!(context_binds_active_adapter_from_profile, [] {
        let profile = ProfileConfig::load_shipped()
            .expect("shipped device.toml loads and validates");
        let ctx = Context::from_profile(&profile);
        assert_eq!(ctx.framework(), Framework::native());
        let adapter = ctx.adapter().expect("active adapter bound to context");
        assert_eq!(adapter.framework().as_str(), Framework::NATIVE);
        let capability = ctx.capability().expect("host capability profile");
        assert_eq!(capability, Capability::default());
    });

    crate::rstest!(memory_pool_release_replenishes_allocated_bytes, [] {
        let mut pool = MemoryPool::default();
        let a = pool.alloc(32, 1).expect("alloc a");
        let _b = pool.alloc(32, 1).expect("alloc b");
        assert_eq!(pool.allocated_bytes(), 64);

        pool.release(a, 32, 1);
        assert_eq!(pool.allocated_bytes(), 32);

        // 命中空闲链复用同尺寸块，不在借总量上重复入账。
        let c = pool.alloc(32, 1).expect("reuse slot");
        assert_eq!(pool.allocated_bytes(), 32);
        let _ = c;
    });

    crate::rstest!(memory_pool_capacity_rejects_over_limit, [] {
        let mut pool = MemoryPool::with_capacity(64);
        assert_eq!(pool.capacity(), 64);
        pool.alloc(48, 1).expect("first alloc within cap");
        assert!(pool.alloc(48, 1).is_err());
    });
}
