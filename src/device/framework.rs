//! 厂商框架适配层。
//!
//! 每个 `FrameworkAdapter` 封装一类原生栈的设备句柄创建、能力查询与底层调用入口；
//! `FrameworkRegistry` 按设备查询可用适配。骨架阶段只登记能力与选择路径，
//! 真实 FFI / 句柄注册属后续阶段。
//!
//! 覆盖清单（按用户给定）：
//! - CPU：`Odnn`（自研 CPU 算子库）、`Zdnn`、`Qdnn`（量化 CPU 栈）
//! - GPU：`Cuda`、`Metal`、`Rocm`、`Hip`、`OpenCl`、`Sycl`、`Vulkan`、`Cann`、`Musa`
//! - NPU / 专用加速器：`Coreml`（Apple ANE）、`Neuware`（寒武纪）、`OpenExplorer`（地平线）、
//!   `Mtia`（Meta）、`Ethos`（Arm Ethos）

use crate::device::DeviceId;
use crate::std::error::Result;
use std::collections::HashMap;
use std::sync::{Arc, Weak};

/// 原生框架栈枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Framework {
    // CPU 栈
    Odnn,
    Zdnn,
    Qdnn,
    // GPU / 加速器栈
    Cuda,
    Metal,
    Rocm,
    Hip,
    OpenCl,
    Sycl,
    Vulkan,
    Cann,
    Musa,
    // NPU / 专用加速器栈
    Coreml,
    Neuware,
    OpenExplorer,
    Mtia,
    Ethos,
    /// 纯 Rust 回退路径（无第三方库时的参考实现）。
    Native,
}

impl Framework {
    /// 规范小写名。
    pub fn as_str(&self) -> &'static str {
        match self {
            Framework::Odnn => "odnn",
            Framework::Zdnn => "zdnn",
            Framework::Qdnn => "qdnn",
            Framework::Cuda => "cuda",
            Framework::Metal => "metal",
            Framework::Rocm => "rocm",
            Framework::Hip => "hip",
            Framework::OpenCl => "opencl",
            Framework::Sycl => "sycl",
            Framework::Vulkan => "vulkan",
            Framework::Cann => "cann",
            Framework::Musa => "musa",
            Framework::Coreml => "coreml",
            Framework::Neuware => "neuware",
            Framework::OpenExplorer => "openexplorer",
            Framework::Mtia => "mtia",
            Framework::Ethos => "ethos",
            Framework::Native => "native",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "odnn" => Framework::Odnn,
            "zdnn" => Framework::Zdnn,
            "qdnn" => Framework::Qdnn,
            "cuda" => Framework::Cuda,
            "metal" => Framework::Metal,
            "rocm" => Framework::Rocm,
            "hip" => Framework::Hip,
            "opencl" => Framework::OpenCl,
            "sycl" => Framework::Sycl,
            "vulkan" => Framework::Vulkan,
            "cann" => Framework::Cann,
            "musa" => Framework::Musa,
            "coreml" => Framework::Coreml,
            "neuware" => Framework::Neuware,
            "openexplorer" => Framework::OpenExplorer,
            "mtia" => Framework::Mtia,
            "ethos" => Framework::Ethos,
            "native" => Framework::Native,
            _ => return None,
        })
    }
}

/// 设备能力画像：dispatch 选核与量化路径选择依赖此表。
#[derive(Clone, Copy, Debug, Default)]
pub struct Capability {
    pub fp16: bool,
    pub bf16: bool,
    pub fp8: bool,
    pub int8: bool,
    pub tensor_core: bool,
    pub shared_mem_bytes: usize,
    pub max_threads: u32,
}

/// 不透明原生句柄（指针 / 上下文 / 队列封装）。骨架用整数位保存。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativeHandle {
    pub raw: usize,
}

/// 框架适配契约：可被任意厂商实现，运行时以 `dyn FrameworkAdapter` 注册。
pub trait FrameworkAdapter: Send + Sync {
    fn framework(&self) -> Framework;

    /// 该适配是否管理给定设备。
    fn supports(&self, device: &DeviceId) -> bool;

    /// 获取（或懒初始化）原生句柄。
    fn native_handle(&self, device: &DeviceId) -> Result<NativeHandle>;

    fn capability(&self, device: &DeviceId) -> Capability;
}

/// 注册表：启动时把各厂商适配装入，运行时按设备解析。
pub struct FrameworkRegistry {
    adapters: Vec<Arc<dyn FrameworkAdapter>>,
    by_device: HashMap<DeviceId, Weak<dyn FrameworkAdapter>>,
}

impl Default for FrameworkRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameworkRegistry {
    pub fn new() -> Self {
        Self {
            adapters: Vec::new(),
            by_device: HashMap::new(),
        }
    }

    pub fn register(&mut self, adapter: Arc<dyn FrameworkAdapter>) {
        self.adapters.push(adapter);
    }

    /// 为设备选择适配；先精确匹配，再退回 `Framework::Native`。
    pub fn select(&self, device: &DeviceId) -> Option<Arc<dyn FrameworkAdapter>> {
        if let Some(weak) = self.by_device.get(device) {
            if let Some(arc) = weak.upgrade() {
                return Some(arc);
            }
        }
        self.adapters.iter().find(|a| a.supports(device)).cloned()
    }

    /// 同厂商下可用框架栈（用于 autotune 候选枚举）。
    pub fn frameworks_for(&self, device: &DeviceId) -> Vec<Framework> {
        self.adapters
            .iter()
            .filter(|a| a.supports(device))
            .map(|a| a.framework())
            .collect()
    }
}
