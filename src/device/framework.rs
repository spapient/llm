//! 厂商框架适配层。
//!
//! [`FrameworkAdapter`] 封装一类原生栈的设备句柄创建、能力查询与底层调用入口；
//! [`FrameworkRegistry`] 按设备解析适配。归属（哪台设备走哪条栈）与能力画像以设备档案
//! [`DeviceArchive`] 为唯一事实源，本层不重复登记厂商映射；代码只固定 feature 编译门控与
//! 选择路径。真实 FFI / 句柄注册属 P2。
//!
//! 覆盖清单（按用户给定）：
//! - CPU：`Odnn`（自研 CPU 算子库）、`Zdnn`、`Qdnn`（量化 CPU 栈）
//! - GPU：`Cuda`、`Metal`、`Rocm`、`Hip`、`OpenCl`、`Sycl`、`Vulkan`、`Cann`、`Musa`
//! - NPU / 专用加速器：`Coreml`（Apple ANE）、`Neuware`（寒武纪）、`OpenExplorer`（地平线）、
//!   `Mtia`（Meta）、`Ethos`（Arm Ethos）

use crate::device::registry::{DeviceArchive, DeviceEntry};
use crate::device::{DeviceId, DeviceKind};
use crate::dtype::DType;
use crate::std::error::Result;
use std::collections::HashSet;
use std::sync::Arc;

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

/// 内置适配：`archive` 为 `None` 即 CPU 参考路径；`Some` 为档案驱动的原生栈。
struct Adapter {
    framework: Framework,
    archive: Option<Arc<DeviceArchive>>,
}

impl FrameworkAdapter for Adapter {
    fn framework(&self) -> Framework {
        self.framework
    }

    fn supports(&self, device: &DeviceId) -> bool {
        match &self.archive {
            None => device.is_cpu(),
            Some(archive) => archive
                .find(device)
                .map(|entry| {
                    entry
                        .frameworks
                        .iter()
                        .any(|f| f == self.framework.as_str())
                })
                .unwrap_or(false),
        }
    }

    fn native_handle(&self, _device: &DeviceId) -> Result<NativeHandle> {
        // P2：懒初始化原生上下文 / 命令队列；骨架期返回零句柄占位，不解引用。
        Ok(NativeHandle { raw: 0 })
    }

    fn capability(&self, device: &DeviceId) -> Capability {
        match &self.archive {
            None => Capability::default(),
            Some(archive) => archive
                .find(device)
                .map(entry_capability)
                .unwrap_or_default(),
        }
    }
}

/// 从档案条目静态画像导出能力标志；运行时实测能力（线程数 / 共享内存）留 P2 探测校正。
fn entry_capability(entry: &DeviceEntry) -> Capability {
    let mut capability = Capability::default();
    for dtype in &entry.dtypes {
        match dtype {
            DType::F16 => capability.fp16 = true,
            DType::BF16 => capability.bf16 = true,
            DType::F8E4M3 | DType::F8E5M2 => capability.fp8 = true,
            DType::I8 | DType::QInt8 => capability.int8 = true,
            _ => {}
        }
    }
    capability.tensor_core = entry.accelerator.as_deref() == Some("tensor_core");
    capability
}

/// 某条栈是否随本编译启用：feature 只控制编译 / 链接，档案控制设备归属，两层正交。
fn compiled(framework: Framework) -> bool {
    match framework {
        Framework::Metal => cfg!(feature = "metal"),
        Framework::Cuda => cfg!(feature = "cuda"),
        Framework::OpenCl => cfg!(feature = "opencl"),
        Framework::Sycl => cfg!(feature = "sycl"),
        Framework::Vulkan => cfg!(feature = "vulkan"),
        Framework::Rocm => cfg!(feature = "rocm"),
        // 其余栈（cann / musa / coreml / neuware / …）真实接入属 P2，骨架期不编译占位适配。
        _ => false,
    }
}

/// 注册表：启动时把各厂商适配装入，运行时按设备解析。强引用持有全部适配，选核即取匹配项的 `Arc` 克隆。
pub struct FrameworkRegistry {
    adapters: Vec<Arc<dyn FrameworkAdapter>>,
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
        }
    }

    /// 从设备档案装配：常驻 CPU 参考路径；遍历档案中出现的加速器栈，仅注册本机已编译对应 feature 的栈。
    pub fn from_archive(archive: &Arc<DeviceArchive>) -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(Adapter {
            framework: Framework::Native,
            archive: None,
        }));

        let mut seen = HashSet::new();
        for entry in &archive.devices {
            if entry.kind == DeviceKind::Cpu {
                continue;
            }
            for name in &entry.frameworks {
                let Some(framework) = Framework::from_name(name) else {
                    continue;
                };
                if !compiled(framework) || !seen.insert(framework) {
                    continue;
                }
                registry.register(Arc::new(Adapter {
                    framework,
                    archive: Some(archive.clone()),
                }));
            }
        }
        registry
    }

    pub fn register(&mut self, adapter: Arc<dyn FrameworkAdapter>) {
        self.adapters.push(adapter);
    }

    /// 为设备选择首个声明管理该设备的适配；CPU 参考路径兜底由装配顺序保证在列。
    pub fn select(&self, device: &DeviceId) -> Option<Arc<dyn FrameworkAdapter>> {
        self.adapters.iter().find(|a| a.supports(device)).cloned()
    }

    /// 按活动设备 + 配置声明框架解析适配：先命中该声明栈且管理设备的适配，
    /// 未注册对应栈时退回 [`Self::select`] 的首个管理设备适配。
    pub fn resolve(
        &self,
        device: &DeviceId,
        framework: Framework,
    ) -> Option<Arc<dyn FrameworkAdapter>> {
        if let Some(adapter) = self
            .adapters
            .iter()
            .find(|a| a.framework() == framework && a.supports(device))
        {
            return Some(adapter.clone());
        }
        self.select(device)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;
    use crate::std::toml::parse;

    const SAMPLE: &str = r#"
[[devices]]
kind = "cpu"
vendor = "intel"
model = "Xeon"
frameworks = ["odnn"]
dtypes = ["f32"]
isas = ["avx2"]

[[devices]]
kind = "gpu"
vendor = "nvidia"
model = "T600"
frameworks = ["cuda"]
accelerator = "tensor_core"
dtypes = ["f32", "f16", "bf16", "i8"]
isas = ["vendor"]

[[devices]]
kind = "gpu"
vendor = "amd"
model = "RX7900"
frameworks = ["rocm"]
dtypes = ["f32", "f16"]
isas = ["vendor"]

[[devices]]
kind = "accelerator"
vendor = "hygon"
model = "DCU3"
frameworks = ["rocm"]
dtypes = ["f32", "f16"]
isas = ["vendor"]

[[devices]]
kind = "apu"
vendor = "mediatek"
model = "Dimensity"
frameworks = ["vulkan"]
dtypes = ["f32", "f16"]
isas = ["neon", "vendor"]
"#;

    fn archive() -> Result<Arc<DeviceArchive>> {
        let table = parse(SAMPLE)?;
        Ok(Arc::new(DeviceArchive::from_table(&table)?))
    }

    fn adapter(archive: &Arc<DeviceArchive>, framework: Framework) -> Adapter {
        Adapter {
            framework,
            archive: Some(archive.clone()),
        }
    }

    crate::rstest!(host_adapter_matches_cpu_only, [] {
        let archive = archive().expect("sample archive valid");
        let registry = FrameworkRegistry::from_archive(&archive);
        let selected = registry.select(&DeviceId::cpu()).expect("cpu adapter");
        assert_eq!(selected.framework(), Framework::Native);
    });

    crate::rstest!(archive_adapter_supports_listed_vendor, [] {
        let archive = archive().expect("sample archive valid");
        let cuda = adapter(&archive, Framework::Cuda);
        let nvidia = DeviceId::gpu(Vendor::Nvidia, 0);
        assert!(cuda.supports(&nvidia));
        assert!(!cuda.supports(&DeviceId::gpu(Vendor::Amd, 0)));
        assert!(!cuda.supports(&DeviceId::cpu()));
    });

    crate::rstest!(rocm_adapter_covers_multiple_vendors, [] {
        let archive = archive().expect("sample archive valid");
        let rocm = adapter(&archive, Framework::Rocm);
        // 档案里 rocm 同时归属 amd GPU 与 hygon DCU3；归属由条目清单派生，不靠代码写死单厂商。
        assert!(rocm.supports(&DeviceId::gpu(Vendor::Amd, 0)));
        let hygon = DeviceId::new(
            DeviceKind::Accelerator,
            Vendor::from_name("hygon").expect("hygon vendor"),
            0,
        );
        assert!(rocm.supports(&hygon));
        assert!(!rocm.supports(&DeviceId::gpu(Vendor::Nvidia, 0)));
    });

    crate::rstest!(capability_derived_from_entry_profile, [] {
        let archive = archive().expect("sample archive valid");
        let cuda = adapter(&archive, Framework::Cuda);
        let capability = cuda.capability(&DeviceId::gpu(Vendor::Nvidia, 0));
        assert!(capability.fp16);
        assert!(capability.bf16);
        assert!(capability.int8);
        assert!(capability.tensor_core);

        let rocm = adapter(&archive, Framework::Rocm);
        let amd = rocm.capability(&DeviceId::gpu(Vendor::Amd, 0));
        assert!(amd.fp16);
        assert!(!amd.bf16);
        assert!(!amd.int8);
        assert!(!amd.tensor_core);
    });

    crate::rstest!(registry_respects_compile_gate, [] {
        let archive = archive().expect("sample archive valid");
        let registry = FrameworkRegistry::from_archive(&archive);
        // 注册结果与编译门控一致：启用 cuda 才为 nvidia 设备装 cuda 适配，未启用则回退空。
        let nvidia = DeviceId::gpu(Vendor::Nvidia, 0);
        let available = registry.frameworks_for(&nvidia);
        assert_eq!(available.contains(&Framework::Cuda), compiled(Framework::Cuda));
        // CPU 参考路径常驻，不受 feature 影响。
        assert!(registry.select(&DeviceId::cpu()).is_some());
    });

    crate::rstest!(resolve_honours_declared_framework_then_fallback, [] {
        let archive = archive().expect("sample archive valid");
        let registry = FrameworkRegistry::from_archive(&archive);
        // 声明栈与管理适配一致：CPU 命中 Native 参考路径。
        let cpu = registry
            .resolve(&DeviceId::cpu(), Framework::Native)
            .expect("cpu resolves native");
        assert_eq!(cpu.framework(), Framework::Native);
        // 是否命中与编译门控一致：启用 cuda 则解析到 cuda 适配，未启用则退回后仍未命中。
        let nvidia = DeviceId::gpu(Vendor::Nvidia, 0);
        assert_eq!(
            registry.resolve(&nvidia, Framework::Cuda).is_some(),
            compiled(Framework::Cuda)
        );
    });
}
