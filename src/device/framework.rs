//! 厂商框架适配层。
//!
//! [`FrameworkAdapter`] 封装一类原生栈的设备句柄创建、能力查询与底层调用入口；
//! [`FrameworkRegistry`] 按设备解析适配。归属（哪台设备走哪条栈）与能力画像以设备档案
//! [`DeviceArchive`] 为唯一事实源，本层不重复登记厂商映射；代码只固定 feature 编译门控与
//! 选择路径。真实 FFI / 句柄注册属 P2。
//!
//! 栈名为开放字符串：随仓档案已登记 CPU 自研 / 量化栈、CUDA / Metal / ROCm / HIP / OpenCL /
//! SYCL / Vulkan / CANN / MUSA / CoreML / Neuware / OpenExplorer / MTIA / Ethos 等；新增栈在
//! 档案 `frameworks` 段登记即可，代码不保留具名栈枚举。编译期仅对六条栈挂 feature 门控。

use crate::device::registry::{DeviceArchive, DeviceEntry};
use crate::device::{DeviceId, DeviceKind};
use crate::dtype::DType;
use crate::std::error::Result;
use std::collections::HashSet;
use std::sync::Arc;

/// 原生框架栈标识。
///
/// 开放字符串：栈归属（哪台设备走哪条栈）与能力画像由设备档案登记，代码不维护具名栈枚举；
/// 新增栈在 `device.toml` 登记即可。代码只保留编译期 feature 门控（见 [`compiled`]）这一
/// 与构建相关的结构轴。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Framework(Box<str>);

impl Framework {
    /// 纯 Rust 参考回退路径（无第三方库时的参考实现）。
    pub const NATIVE: &'static str = "native";

    /// 主机参考路径栈。
    pub fn native() -> Self {
        Self(Box::from(Self::NATIVE))
    }

    /// 从规范名解析：空串 / 纯空白返回 `None`；其余小写归一为开放栈名。
    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        if name.is_empty() {
            return None;
        }
        Some(Self(Box::from(name)))
    }

    /// 直接构造（内部占位 / 档案装配用）；调用方保证为规范名。
    pub fn new(name: impl Into<Box<str>>) -> Self {
        Self(name.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for Framework {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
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

impl Capability {
    /// 是否具备该能力标志；无画像时调用方按不具备处理（见资格谓词）。
    pub fn supports(&self, flag: CapabilityFlag) -> bool {
        match flag {
            CapabilityFlag::Fp16 => self.fp16,
            CapabilityFlag::Bf16 => self.bf16,
            CapabilityFlag::Fp8 => self.fp8,
            CapabilityFlag::Int8 => self.int8,
            CapabilityFlag::TensorCore => self.tensor_core,
        }
    }
}

/// 候选内核必须具备的硬件能力标志；资格谓词据此过滤不匹配设备。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CapabilityFlag {
    Fp16,
    Bf16,
    Fp8,
    Int8,
    TensorCore,
}

impl CapabilityFlag {
    pub fn as_str(&self) -> &'static str {
        match self {
            CapabilityFlag::Fp16 => "fp16",
            CapabilityFlag::Bf16 => "bf16",
            CapabilityFlag::Fp8 => "fp8",
            CapabilityFlag::Int8 => "int8",
            CapabilityFlag::TensorCore => "tensor_core",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "fp16" => CapabilityFlag::Fp16,
            "bf16" => CapabilityFlag::Bf16,
            "fp8" => CapabilityFlag::Fp8,
            "int8" => CapabilityFlag::Int8,
            "tensor_core" => CapabilityFlag::TensorCore,
            _ => return None,
        })
    }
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
        self.framework.clone()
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
/// 门控映射是唯一留在代码里的栈→构建关系；未列名的栈（cann / musa / coreml / …）
/// 真实接入属 P2，骨架期不编译占位适配。
fn compiled(framework: &Framework) -> bool {
    let name = framework.as_str();
    (name == "metal" && cfg!(feature = "metal"))
        || (name == "cuda" && cfg!(feature = "cuda"))
        || (name == "opencl" && cfg!(feature = "opencl"))
        || (name == "sycl" && cfg!(feature = "sycl"))
        || (name == "vulkan" && cfg!(feature = "vulkan"))
        || (name == "rocm" && cfg!(feature = "rocm"))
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
            framework: Framework::native(),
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
                if !compiled(&framework) || !seen.insert(framework.clone()) {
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

    fn vendor(name: &str) -> Vendor {
        Vendor::from_name(name).expect("vendor name parses")
    }

    fn framework(name: &str) -> Framework {
        Framework::from_name(name).expect("framework name parses")
    }

    crate::rstest!(host_adapter_matches_cpu_only, [] {
        let archive = archive().expect("sample archive valid");
        let registry = FrameworkRegistry::from_archive(&archive);
        let selected = registry.select(&DeviceId::cpu()).expect("cpu adapter");
        assert_eq!(selected.framework(), Framework::native());
    });

    crate::rstest!(archive_adapter_supports_listed_vendor, [] {
        let archive = archive().expect("sample archive valid");
        let cuda = adapter(&archive, framework("cuda"));
        let nvidia = DeviceId::gpu(vendor("nvidia"), 0);
        assert!(cuda.supports(&nvidia));
        assert!(!cuda.supports(&DeviceId::gpu(vendor("amd"), 0)));
        assert!(!cuda.supports(&DeviceId::cpu()));
    });

    crate::rstest!(rocm_adapter_covers_multiple_vendors, [] {
        let archive = archive().expect("sample archive valid");
        let rocm = adapter(&archive, framework("rocm"));
        // 档案里 rocm 同时归属 amd GPU 与 hygon DCU3；归属由条目清单派生，不靠代码写死单厂商。
        assert!(rocm.supports(&DeviceId::gpu(vendor("amd"), 0)));
        let hygon = DeviceId::new(DeviceKind::Accelerator, vendor("hygon"), 0);
        assert!(rocm.supports(&hygon));
        assert!(!rocm.supports(&DeviceId::gpu(vendor("nvidia"), 0)));
    });

    crate::rstest!(capability_derived_from_entry_profile, [] {
        let archive = archive().expect("sample archive valid");
        let cuda = adapter(&archive, framework("cuda"));
        let capability = cuda.capability(&DeviceId::gpu(vendor("nvidia"), 0));
        assert!(capability.fp16);
        assert!(capability.bf16);
        assert!(capability.int8);
        assert!(capability.tensor_core);

        let rocm = adapter(&archive, framework("rocm"));
        let amd = rocm.capability(&DeviceId::gpu(vendor("amd"), 0));
        assert!(amd.fp16);
        assert!(!amd.bf16);
        assert!(!amd.int8);
        assert!(!amd.tensor_core);
    });

    crate::rstest!(registry_respects_compile_gate, [] {
        let archive = archive().expect("sample archive valid");
        let registry = FrameworkRegistry::from_archive(&archive);
        // 注册结果与编译门控一致：启用 cuda 才为 nvidia 设备装 cuda 适配，未启用则回退空。
        let nvidia = DeviceId::gpu(vendor("nvidia"), 0);
        let available = registry.frameworks_for(&nvidia);
        let cuda = framework("cuda");
        assert_eq!(available.contains(&cuda), compiled(&cuda));
        // CPU 参考路径常驻，不受 feature 影响。
        assert!(registry.select(&DeviceId::cpu()).is_some());
    });

    crate::rstest!(resolve_honours_declared_framework_then_fallback, [] {
        let archive = archive().expect("sample archive valid");
        let registry = FrameworkRegistry::from_archive(&archive);
        // 声明栈与管理适配一致：CPU 命中 Native 参考路径。
        let cpu = registry
            .resolve(&DeviceId::cpu(), Framework::native())
            .expect("cpu resolves native");
        assert_eq!(cpu.framework(), Framework::native());
        // 是否命中与编译门控一致：启用 cuda 则解析到 cuda 适配，未启用则退回后仍未命中。
        let nvidia = DeviceId::gpu(vendor("nvidia"), 0);
        let cuda = framework("cuda");
        assert_eq!(
            registry.resolve(&nvidia, cuda).is_some(),
            compiled(&framework("cuda"))
        );
    });
}
