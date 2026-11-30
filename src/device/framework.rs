//! 平台装配层：一条硬件栈 = 一个 [`Platform`] 捆绑（归属适配 + 探测 / 驱动 / 上报），
//! [`FrameworkRegistry`] 按设备解析适配与端口。归属（哪台设备走哪条栈）与能力画像以设备档案
//! [`DeviceArchive`] 为唯一事实源，本层不重复登记厂商映射；代码只固定 feature 编译门控与
//! 装配路径。真实 FFI / 句柄注册属 P2。
//!
//! 栈名为开放字符串：随仓档案已登记 CPU 自研 / 量化栈、CUDA / Metal / ROCm / HIP / OpenCL /
//! SYCL / Vulkan / CANN / MUSA / CoreML / Neuware / OpenExplorer / MTIA / Ethos 等；新增栈在
//! 档案 `frameworks` 段登记即可，代码不保留具名栈枚举。编译期门控回查栈档案登记的 feature
//! 名与平台约束，代码不另写栈名表。

use crate::device::driver::{CpuDriver, NativeDriver};
use crate::device::firmware::{CpuFirmware, FirmwareReport};
use crate::device::hardware::{CpuProbe, DeviceProbe};
use crate::device::registry::{DeviceArchive, DeviceEntry, FrameworkArchive, FrameworkStatus};
use crate::device::{DeviceId, DeviceKind};
use crate::dtype::DType;
use crate::std::error::Result;
use std::collections::HashSet;
use std::sync::Arc;

crate::open_label! {
    /// 原生框架栈标识。
    ///
    /// 开放字符串：栈归属（哪台设备走哪条栈）与能力画像由设备档案登记，代码不维护具名栈枚举；
    /// 新增栈在 `device.toml` 登记即可。代码只保留编译期 feature 门控（见 [`compiled`]）这一
    /// 与构建相关的结构轴。
    Framework
}

impl Framework {
    /// 纯 Rust 参考回退路径（无第三方库时的参考实现）。
    pub const NATIVE: &'static str = "native";

    /// 主机参考路径栈。
    pub fn native() -> Self {
        Self(Box::from(Self::NATIVE))
    }

    /// 从规范名解析：空串 / 纯空白返回 `None`；其余小写归一为开放栈名。
    pub fn from_name(name: &str) -> Option<Self> {
        crate::std::name::parse_open_label(name).map(Self)
    }
}

/// 设备能力画像：dispatch 选核与量化路径选择依赖此表。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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

crate::name_enum!(CapabilityFlag {
    Fp16 => "fp16",
    Bf16 => "bf16",
    Fp8 => "fp8",
    Int8 => "int8",
    TensorCore => "tensor_core",
});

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

/// 一条硬件栈的装配单元：归属适配 + 探测 / 驱动 / 固件上报收进同一注册点。
///
/// 新增栈只实现本 trait 并向 [`FrameworkRegistry`] 登记一次；归属与画像仍以设备档案为事实源。
/// 后三个端口在对应栈未落地时回 [`None`]，不阻塞适配装配。
pub trait Platform: Send + Sync {
    /// 该平台对应的栈标识。
    fn framework(&self) -> Framework;

    /// 归属适配（必填）：回答哪台设备走哪条栈。
    fn adapter(&self) -> Arc<dyn FrameworkAdapter>;

    /// 设备探测端口；未落地返回 `None`。
    fn probe(&self) -> Option<Arc<dyn DeviceProbe>> {
        None
    }

    /// 原生驱动端口；未落地返回 `None`。
    fn driver(&self) -> Option<Arc<dyn NativeDriver>> {
        None
    }

    /// 固件上报端口；未落地返回 `None`。
    fn report(&self) -> Option<Arc<dyn FirmwareReport>> {
        None
    }
}

/// 内置适配：`archive` 为 `None` 即 CPU 参考路径；`Some` 为档案驱动的原生栈。
struct Adapter {
    framework: Framework,
    archive: Option<Arc<DeviceArchive>>,
}

impl Adapter {
    /// 设备归属的档案条目；CPU 参考路径（`archive` 为 `None`）或未命中返回 `None`。
    fn entry(&self, device: &DeviceId) -> Option<&DeviceEntry> {
        self.archive.as_ref()?.find(device)
    }
}

impl FrameworkAdapter for Adapter {
    fn framework(&self) -> Framework {
        self.framework.clone()
    }

    fn supports(&self, device: &DeviceId) -> bool {
        match &self.archive {
            None => device.is_cpu(),
            Some(_) => self
                .entry(device)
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
        self.entry(device).map(entry_capability).unwrap_or_default()
    }
}

/// 平台捆绑实现：归属适配必填；探测 / 驱动 / 上报端口按栈落地情况挂接（未落地留 `None`）。
struct BundlePlatform {
    adapter: Arc<dyn FrameworkAdapter>,
    probe: Option<Arc<dyn DeviceProbe>>,
    driver: Option<Arc<dyn NativeDriver>>,
    report: Option<Arc<dyn FirmwareReport>>,
}

impl Platform for BundlePlatform {
    fn framework(&self) -> Framework {
        self.adapter.framework()
    }

    fn adapter(&self) -> Arc<dyn FrameworkAdapter> {
        self.adapter.clone()
    }

    fn probe(&self) -> Option<Arc<dyn DeviceProbe>> {
        self.probe.clone()
    }

    fn driver(&self) -> Option<Arc<dyn NativeDriver>> {
        self.driver.clone()
    }

    fn report(&self) -> Option<Arc<dyn FirmwareReport>> {
        self.report.clone()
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
            DType::I8 | DType::Q8_0 => capability.int8 = true,
            _ => {}
        }
    }
    capability.tensor_core = entry.accelerator.as_deref() == Some("tensor_core");
    capability
}

/// 某条栈是否随本编译编入：feature 只控制编译 / 链接，档案控制设备归属，两层正交。
/// 门控关系以栈档案 [`FrameworkArchive`] 为唯一事实源：登记了 feature 名的栈判编译期
/// feature 且当前 target 命中平台约束；参考路径常驻；未登记栈骨架期不编入占位适配。
fn compiled(framework: &Framework, frameworks: &FrameworkArchive) -> bool {
    let Some(entry) = frameworks.get(framework.as_str()) else {
        return false;
    };
    match entry.feature.as_deref() {
        None => entry.status == FrameworkStatus::Reference,
        Some(feature) => feature_enabled(feature) && entry.platform_matches_current(),
    }
}

/// 编译期 feature 门控：`cfg!` 只接受字面量，故启用判定收敛在本函数一处；档案登记的
/// feature 名与本表的一致性由对账测试把关，其余装配元数据（平台 / 从属 / 依赖）不进代码表。
fn feature_enabled(feature: &str) -> bool {
    match feature {
        "cuda" => cfg!(feature = "cuda"),
        "metal" => cfg!(feature = "metal"),
        "opencl" => cfg!(feature = "opencl"),
        "sycl" => cfg!(feature = "sycl"),
        "vulkan" => cfg!(feature = "vulkan"),
        "rocm" => cfg!(feature = "rocm"),
        _ => false,
    }
}

/// 注册表：启动时把各平台装入，运行时按设备解析适配 / 端口。强引用持有全部平台，取用时克隆 `Arc`。
pub struct FrameworkRegistry {
    platforms: Vec<Arc<dyn Platform>>,
    frameworks: Arc<FrameworkArchive>,
}

impl Default for FrameworkRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameworkRegistry {
    pub fn new() -> Self {
        Self {
            platforms: Vec::new(),
            frameworks: Arc::new(FrameworkArchive::default()),
        }
    }

    /// 从档案装配：常驻 CPU 参考平台；遍历设备档案中出现的加速器栈，仅注册档案登记、
    /// 本机已编译对应 feature 且平台约束命中的栈。栈门控与归属分别回查两份档案。
    pub fn from_archives(device: &Arc<DeviceArchive>, frameworks: &FrameworkArchive) -> Self {
        let mut registry = Self {
            platforms: Vec::new(),
            frameworks: Arc::new(frameworks.clone()),
        };
        registry.register(Arc::new(BundlePlatform {
            adapter: Arc::new(Adapter {
                framework: Framework::native(),
                archive: None,
            }),
            probe: Some(Arc::new(CpuProbe)),
            driver: Some(Arc::new(CpuDriver)),
            report: Some(Arc::new(CpuFirmware)),
        }));

        let mut seen = HashSet::new();
        for entry in &device.devices {
            if entry.kind == DeviceKind::Cpu {
                continue;
            }
            for name in entry.framework_order() {
                let Some(framework) = Framework::from_name(name) else {
                    continue;
                };
                if !compiled(&framework, &registry.frameworks) || !seen.insert(framework.clone()) {
                    continue;
                }
                registry.register(Arc::new(BundlePlatform {
                    adapter: Arc::new(Adapter {
                        framework,
                        archive: Some(device.clone()),
                    }),
                    probe: None,
                    driver: None,
                    report: None,
                }));
            }
        }
        registry
    }

    /// 登记一个平台捆绑；新栈接入只调本入口一次。
    pub fn register(&mut self, platform: Arc<dyn Platform>) {
        self.platforms.push(platform);
    }

    fn platform_for(&self, device: &DeviceId) -> Option<&Arc<dyn Platform>> {
        self.platforms.iter().find(|p| p.adapter().supports(device))
    }

    /// 为设备选择首个声明管理该设备的适配；CPU 参考路径兜底由装配顺序保证在列。
    pub fn select(&self, device: &DeviceId) -> Option<Arc<dyn FrameworkAdapter>> {
        self.platform_for(device).map(|p| p.adapter())
    }

    /// 按活动设备 + 配置声明框架解析适配：先命中该声明栈且管理设备的适配，
    /// 未注册对应栈时退回 [`Self::select`] 的首个管理设备适配。
    pub fn resolve(
        &self,
        device: &DeviceId,
        framework: Framework,
    ) -> Option<Arc<dyn FrameworkAdapter>> {
        if let Some(platform) = self
            .platforms
            .iter()
            .find(|p| p.framework() == framework && p.adapter().supports(device))
        {
            return Some(platform.adapter());
        }
        self.select(device)
    }

    /// 同厂商下可用框架栈（用于 autotune 候选枚举）。
    pub fn frameworks_for(&self, device: &DeviceId) -> Vec<Framework> {
        self.platforms
            .iter()
            .filter(|p| p.adapter().supports(device))
            .map(|p| p.framework())
            .collect()
    }

    /// 提取归属平台的某一端口；平台未实现或不管理该设备时返回 `None`。
    fn port<T: ?Sized>(
        &self,
        device: &DeviceId,
        pick: impl FnOnce(&Arc<dyn Platform>) -> Option<Arc<T>>,
    ) -> Option<Arc<T>> {
        self.platform_for(device).and_then(pick)
    }

    /// 设备归属平台的探测端口；平台未实现或不管理该设备时返回 `None`。
    pub fn probe(&self, device: &DeviceId) -> Option<Arc<dyn DeviceProbe>> {
        self.port(device, |p| p.probe())
    }

    /// 设备归属平台的驱动端口；未落地返回 `None`。
    pub fn driver(&self, device: &DeviceId) -> Option<Arc<dyn NativeDriver>> {
        self.port(device, |p| p.driver())
    }

    /// 设备归属平台的固件上报端口；未落地返回 `None`。
    pub fn report(&self, device: &DeviceId) -> Option<Arc<dyn FirmwareReport>> {
        self.port(device, |p| p.report())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::registry::TargetPlatform;
    use crate::device::Vendor;
    use crate::dtype::DType;
    use crate::meta::archive_paths;
    use crate::std::toml::load_table;
    use std::collections::HashSet;

    /// 编译期门控识别的 feature 名；与 `feature_enabled` 的 match 分支一一对应，
    /// 对账测试据此核对档案主栈条目未漏挂门控。新增后端栈须同时补本表与档案条目。
    const GATED_FEATURES: &[&str] = &["cuda", "metal", "opencl", "sycl", "vulkan", "rocm"];

    /// 直接装载随仓生产设备档案，不在测试内联第二份 TOML；档案条目即配置事实源，
    /// 断言期望一律回查条目自身字段派生，避免测试画像与档案漂移。路径回查项目配置锚点。
    fn archive() -> Result<Arc<DeviceArchive>> {
        let path = archive_paths()
            .device
            .to_str()
            .ok_or_else(|| crate::std::error::FrameError::Format("device path not utf-8".into()))?;
        let table = load_table(path)?;
        Ok(Arc::new(DeviceArchive::from_table(&table)?))
    }

    /// 装载随仓栈登记档案：门控 feature 名 / 平台约束 / 从属关系 / 绑定元数据的事实源。
    fn shipped_frameworks() -> FrameworkArchive {
        let path = archive_paths()
            .framework
            .to_str()
            .expect("framework archive path is utf-8");
        let table = load_table(path).expect("shipped framework archive parses");
        FrameworkArchive::from_table(&table).expect("shipped framework archive validates")
    }

    /// 读清单 `[features]` 段键名：对账档案登记的 feature 名已在 manifest 声明。
    fn manifest_features() -> HashSet<String> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let table = load_table(path.to_str().expect("manifest path is utf-8"))
            .expect("cargo manifest parses");
        table
            .get("features")
            .and_then(|features| features.as_table())
            .map(|table| table.keys().cloned().collect())
            .unwrap_or_default()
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

    /// 按厂商标签从档案取条目并构造运行时实例标识；设备大类与画像来自档案，不在测试写死。
    fn archive_id(archive: &DeviceArchive, vendor_label: &str) -> DeviceId {
        let entry = archive
            .devices
            .iter()
            .find(|entry| entry.vendor == vendor_label)
            .expect("archive entry present");
        DeviceId::new(entry.kind, vendor(&entry.vendor), 0)
    }

    crate::rstest!(cpu_adapter_matches_native, [] {
        let archive = archive().expect("shipped archive valid");
        let frameworks = shipped_frameworks();
        let registry = FrameworkRegistry::from_archives(&archive, &frameworks);
        let selected = registry.select(&DeviceId::cpu()).expect("cpu adapter");
        assert_eq!(selected.framework(), Framework::native());
    });

    crate::rstest!(archive_adapter_supports_listed_vendor, [] {
        let archive = archive().expect("shipped archive valid");
        // 归属以档案条目 `frameworks` 清单为准：逐条对照，不在代码写死厂商→栈映射。
        for entry in &archive.devices {
            if entry.kind == DeviceKind::Cpu {
                continue;
            }
            let id = DeviceId::new(entry.kind, vendor(&entry.vendor), 0);
            for name in &entry.frameworks {
                let adapter = adapter(&archive, framework(name));
                assert!(
                    adapter.supports(&id),
                    "{} entry should list {}",
                    entry.vendor, name
                );
            }
        }
        // 反例：cuda 不管 amd GPU 与 CPU（档案清单均未登记 cuda）。
        let cuda = adapter(&archive, framework("cuda"));
        assert!(!cuda.supports(&archive_id(&archive, "amd")));
        assert!(!cuda.supports(&DeviceId::cpu()));
    });

    crate::rstest!(rocm_adapter_covers_multiple_vendors, [] {
        let archive = archive().expect("shipped archive valid");
        let rocm = adapter(&archive, framework("rocm"));
        // rocm 归属以档案登记为准：覆盖清单内全部厂商，且至少跨两类设备；未登记 rocm 的
        // 厂商不被管理。归属厂商名从条目派生，不在测试写死映射。
        let rocm_entries: Vec<_> = archive
            .devices
            .iter()
            .filter(|entry| entry.frameworks.iter().any(|f| f == "rocm"))
            .collect();
        assert!(rocm_entries.len() >= 2, "rocm covers multiple vendors in archive");
        for entry in &rocm_entries {
            let id = DeviceId::new(entry.kind, vendor(&entry.vendor), 0);
            assert!(rocm.supports(&id), "{} should be managed by rocm", entry.vendor);
        }
        let nvidia = archive
            .devices
            .iter()
            .find(|entry| entry.vendor == "nvidia")
            .expect("nvidia entry in archive");
        let nvidia_id = DeviceId::new(nvidia.kind, vendor(&nvidia.vendor), 0);
        assert!(!rocm.supports(&nvidia_id));
    });

    crate::rstest!(capability_derived_from_entry_profile, [] {
        let archive = archive().expect("shipped archive valid");
        // 能力标志由条目 dtypes / accelerator 派生；期望值回查条目自身字段，不手写画像。
        for entry in &archive.devices {
            let capability = entry_capability(entry);
            assert_eq!(capability.fp16, entry.dtypes.contains(&DType::F16));
            assert_eq!(capability.bf16, entry.dtypes.contains(&DType::BF16));
            assert_eq!(
                capability.int8,
                entry.dtypes.contains(&DType::I8) || entry.dtypes.contains(&DType::Q8_0)
            );
            assert_eq!(
                capability.tensor_core,
                entry.accelerator.as_deref() == Some("tensor_core")
            );
        }
    });

    crate::rstest!(capability_flag_roundtrip, [] {
        for v in [
            CapabilityFlag::Fp16,
            CapabilityFlag::Bf16,
            CapabilityFlag::Fp8,
            CapabilityFlag::Int8,
            CapabilityFlag::TensorCore,
        ] {
            assert_eq!(CapabilityFlag::from_name(v.as_str()), Some(v));
        }
    });

    crate::rstest!(registry_respects_compile_gate, [] {
        let archive = archive().expect("shipped archive valid");
        let frameworks = shipped_frameworks();
        let registry = FrameworkRegistry::from_archives(&archive, &frameworks);
        // 注册结果与编译门控一致：启用 cuda 才为 nvidia 设备装 cuda 适配，未启用则回退空。
        let nvidia = archive_id(&archive, "nvidia");
        let available = registry.frameworks_for(&nvidia);
        let cuda = framework("cuda");
        assert_eq!(available.contains(&cuda), compiled(&cuda, &frameworks));
        // CPU 参考路径常驻，不受 feature 影响。
        assert!(registry.select(&DeviceId::cpu()).is_some());
    });

    crate::rstest!(resolve_honours_declared_framework_then_fallback, [] {
        let archive = archive().expect("shipped archive valid");
        let frameworks = shipped_frameworks();
        let registry = FrameworkRegistry::from_archives(&archive, &frameworks);
        // 声明栈与管理适配一致：CPU 命中 Native 参考路径。
        let cpu = registry
            .resolve(&DeviceId::cpu(), Framework::native())
            .expect("cpu resolves native");
        assert_eq!(cpu.framework(), Framework::native());
        // 是否命中与编译门控一致：启用 cuda 则解析到 cuda 适配，未启用则退回后仍未命中。
        let nvidia = archive_id(&archive, "nvidia");
        let cuda = framework("cuda");
        assert_eq!(
            registry.resolve(&nvidia, cuda).is_some(),
            compiled(&framework("cuda"), &frameworks)
        );
    });

    crate::rstest!(native_platform_bundles_reference_ports, [] {
        let archive = archive().expect("shipped archive valid");
        let frameworks = shipped_frameworks();
        let registry = FrameworkRegistry::from_archives(&archive, &frameworks);
        let cpu = DeviceId::cpu();
        // CPU 参考平台捆绑探测 / 驱动 / 上报全套参考实现。
        assert!(registry.probe(&cpu).is_some());
        assert!(registry.driver(&cpu).is_some());
        assert!(registry.report(&cpu).is_some());
    });

    crate::rstest!(archive_platform_ports_pending_for_accelerator, [] {
        let archive = archive().expect("shipped archive valid");
        let frameworks = shipped_frameworks();
        let registry = FrameworkRegistry::from_archives(&archive, &frameworks);
        let nvidia = archive_id(&archive, "nvidia");
        // 档案驱动平台只挂归属适配；探测 / 驱动 / 上报待对应栈落地，未实现即返回 None。
        assert!(registry.probe(&nvidia).is_none());
        assert!(registry.driver(&nvidia).is_none());
        assert!(registry.report(&nvidia).is_none());
    });

    crate::rstest!(framework_manifest_features_align_with_archive, [] {
        let frameworks = shipped_frameworks();
        let manifest = manifest_features();
        // 档案登记的每个 feature 名必须在清单 `[features]` 段声明，避免档案与门控双份手写漂移。
        for entry in &frameworks.frameworks {
            if let Some(feature) = &entry.feature {
                assert!(
                    manifest.contains(feature),
                    "archive feature `{feature}` missing from manifest [features]"
                );
            }
        }
    });

    crate::rstest!(gated_features_match_archive_main_stacks, [] {
        let frameworks = shipped_frameworks();
        // 主栈（无从属）feature 必须落在代码门控表；子能力位从属主栈，不进后端注册门控。
        for entry in &frameworks.frameworks {
            let Some(feature) = entry.feature.as_deref() else {
                continue;
            };
            if entry.requires.is_empty() {
                assert!(
                    GATED_FEATURES.contains(&feature),
                    "main stack `{}` feature `{feature}` not in gate table",
                    entry.name
                );
            } else {
                for requirement in &entry.requires {
                    let main = frameworks
                        .get(requirement.as_str())
                        .expect("requirement registered in archive");
                    let main_feature = main.feature.as_deref().expect("main stack gated");
                    assert!(GATED_FEATURES.contains(&main_feature));
                }
            }
        }
    });

    crate::rstest!(platform_gate_follows_archive_constraint, [] {
        let frameworks = shipped_frameworks();
        for entry in &frameworks.frameworks {
            // 平台谓词回查条目字段：跨平台恒通过；约束清单任一命中当前 target 即通过。
            let expected = entry.cross_platform()
                || entry.platform.iter().any(TargetPlatform::matches_current);
            assert_eq!(entry.platform_matches_current(), expected);
        }
    });
}
