//! 平台装配层：一条硬件栈 = 一个 [`Platform`]（适配契约 + 探测 / 驱动 / 上报端口），
//! [`FrameworkRegistry`] 按设备解析适配与端口。归属与能力画像以设备档案 [`DeviceArchive`]
//! 为唯一事实源；栈名开放登记，代码只固定 feature 门控与装配路径，真实 FFI / 句柄属 P2。
//!
//! 两种内置平台：[`ReferencePlatform`] 常驻 CPU 参考路径并捆绑主机三端口；
//! [`BundlePlatform`] 按档案归属快照装加速器栈，端口待对应栈落地。

use crate::device::driver::{CpuDriver, NativeDriver};
use crate::device::firmware::{CpuFirmware, FirmwareInfo, FirmwareReport, Health};
use crate::device::hardware::{CpuProbe, DetectedDevice, DeviceProbe};
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
use crate::device::registry::DriverBinding;
use crate::device::registry::{
    DeviceArchive, DeviceEntry, DriverArchive, DriverEntry, FirmwareArchive, FirmwareEntry,
    FrameworkArchive, FrameworkStatus,
};
use crate::device::{DeviceId, DeviceKind};
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use std::collections::HashMap;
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

/// 设备能力画像：dispatch 选核与量化路径选择依赖此表。精度 / 加速单元标志以位掩码承载，
/// 标志定义只在 [`CapabilityFlag`] 一处；实测数值（线程数 / 共享内存）仍按字段保存。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capability {
    /// 能力位掩码（[`CapabilityFlag::mask`] 合成）；无画像时为 0，资格谓词按不具备处理。
    pub flags: u8,
    pub shared_mem_bytes: usize,
    pub max_threads: u32,
}

impl Capability {
    /// 是否具备该能力标志；无画像（`flags == 0`）时恒为 `false`。
    pub const fn supports(&self, flag: CapabilityFlag) -> bool {
        self.flags & flag.mask() != 0
    }

    /// 置位一个能力标志；档案派生与运行时实测共用同一入口，不各写一套字段赋值。
    pub const fn with(mut self, flag: CapabilityFlag) -> Self {
        self.flags |= flag.mask();
        self
    }
}

impl CapabilityFlag {
    /// 该标志在 [`Capability::flags`] 中的位掩码；变体声明序即位号。
    pub const fn mask(self) -> u8 {
        1 << self as u8
    }
}

impl From<&DeviceEntry> for Capability {
    /// 从档案条目静态画像导出能力标志；运行时实测能力（线程数 / 共享内存）留 P2 探测校正。
    fn from(entry: &DeviceEntry) -> Self {
        let mut capability = Self::default();
        for dtype in &entry.dtypes {
            capability = match dtype {
                DType::F16 => capability.with(CapabilityFlag::Fp16),
                DType::BF16 => capability.with(CapabilityFlag::Bf16),
                DType::F8E4M3 | DType::F8E5M2 => capability.with(CapabilityFlag::Fp8),
                DType::I8 | DType::Q8_0 => capability.with(CapabilityFlag::Int8),
                _ => capability,
            };
        }
        if entry.accelerator.as_deref() == Some("tensor_core") {
            capability = capability.with(CapabilityFlag::TensorCore);
        }
        capability
    }
}

/// 不透明原生句柄（指针 / 上下文 / 队列封装）。骨架用整数位保存。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativeHandle {
    pub raw: usize,
}

impl NativeHandle {
    /// 零值占位：骨架期不解引用；P2 由驱动层填入真实指针 / 上下文。
    pub const NULL: Self = Self { raw: 0 };
}

/// 框架适配契约：厂商实现以 `dyn FrameworkAdapter` 注册；[`Platform`] 追加硬件端口。
pub trait FrameworkAdapter: Send + Sync {
    /// 栈标识借用视图；所有权由适配器持有，查询不克隆字符串。
    fn framework(&self) -> &Framework;

    /// 该适配是否管理给定设备。
    fn supports(&self, device: &DeviceId) -> bool;

    /// 获取（或懒初始化）原生句柄；设备不在归属内时回带 `UnsupportedDevice`。
    fn native_handle(&self, device: &DeviceId) -> Result<NativeHandle>;

    fn capability(&self, device: &DeviceId) -> Capability;
}

/// 一条硬件栈的装配单元：适配契约 + 探测 / 驱动 / 固件端口。
/// 新增栈实现本 trait 并登记一次；端口未落地时回 [`None`]，不阻塞装配。
pub trait Platform: FrameworkAdapter {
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

/// 一条栈的三端口聚合；未落地端口为 `None`，落地程度由装配入口按配置注入。
#[derive(Default)]
pub(crate) struct Ports {
    probe: Option<Arc<dyn DeviceProbe>>,
    driver: Option<Arc<dyn NativeDriver>>,
    report: Option<Arc<dyn FirmwareReport>>,
}

impl Ports {
    /// 三端口聚合构造；真实后端模块（如 metal）经此注入落地端口，未落地轴传 `None`。
    #[allow(dead_code)] // 真实后端端口工厂调用（metal feature 门控；其余族 P2 落地）
    pub(crate) fn new(
        probe: Option<Arc<dyn DeviceProbe>>,
        driver: Option<Arc<dyn NativeDriver>>,
        report: Option<Arc<dyn FirmwareReport>>,
    ) -> Self {
        Self {
            probe,
            driver,
            report,
        }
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

/// 归属判定：档案快照按键直取（与 [`BundlePlatform`] 同一口径）。
pub(crate) fn owned(ownership: &Ownership, device: &DeviceId) -> bool {
    ownership
        .get(&device.kind)
        .and_then(|vendors| vendors.get(device.vendor.as_str()))
        .is_some()
}

/// 配置驱动探测端口（骨架）：不枚举设备；P2 按 binding 填真实枚举。
struct ConfigProbe;

impl DeviceProbe for ConfigProbe {
    fn probe(&self) -> Result<Vec<DetectedDevice>> {
        Ok(Vec::new())
    }
}

/// 配置驱动驱动端口（骨架）：归属判定复用档案快照，句柄占位；P2 填真实上下文。
struct ConfigDriver {
    ownership: Ownership,
}

impl NativeDriver for ConfigDriver {
    fn supports(&self, device: &DeviceId) -> bool {
        owned(&self.ownership, device)
    }

    fn open(&self, device: &DeviceId) -> Result<()> {
        if self.supports(device) {
            Ok(())
        } else {
            Err(FrameError::UnsupportedDevice(device.to_string()))
        }
    }

    fn handle(&self, device: &DeviceId) -> Result<NativeHandle> {
        placeholder_handle(device, self.supports(device))
    }
}

/// 配置驱动固件端口（骨架）：版本留空、健康常驻、能力回退档案；P2 填实测。
struct ConfigFirmware {
    ownership: Ownership,
}

impl FirmwareReport for ConfigFirmware {
    fn info(&self, device: &DeviceId) -> Result<FirmwareInfo> {
        if owned(&self.ownership, device) {
            Ok(FirmwareInfo::default())
        } else {
            Err(FrameError::UnsupportedDevice(device.to_string()))
        }
    }

    fn health(&self, device: &DeviceId) -> Result<Health> {
        if owned(&self.ownership, device) {
            Ok(Health::Healthy)
        } else {
            Err(FrameError::UnsupportedDevice(device.to_string()))
        }
    }

    fn measure_capability(&self, device: &DeviceId, fallback: &Capability) -> Capability {
        if owned(&self.ownership, device) {
            *fallback
        } else {
            Capability::default()
        }
    }
}

/// 已编译后端族的端口匹配规则：绑定族 + 可选档案栈名；命中后交
/// [`crate::device::driver::ports`] 分族装配，未命中回退骨架占位端口。
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
struct PortRule {
    binding: DriverBinding,
    name: Option<&'static str>,
}

/// 配置驱动端口工厂：骨架期占位（probe 空 / driver 占位句柄 / report 回退档案）；
/// P2 按 `driver.binding` 分族填真实 FFI（cudarc / objc2-metal / libloading），
/// 并按 `firmware` 配置填版本 / 健康 / 能力实测。
fn ports_for(
    driver: &DriverEntry,
    firmware: Option<&FirmwareEntry>,
    ownership: &Ownership,
) -> Ports {
    #[cfg(any(
        feature = "metal",
        feature = "cuda",
        feature = "opencl",
        feature = "rocm",
        feature = "vulkan",
        feature = "sycl",
        feature = "musa"
    ))]
    {
        // 真实 FFI 按 binding 分族落地：匹配规则来自设备档案，装配侧不写按栈 if 分支。
        let rules: &[PortRule] = &[
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            PortRule {
                binding: DriverBinding::Objc2Metal,
                name: None,
            },
            #[cfg(feature = "cuda")]
            PortRule {
                binding: DriverBinding::Cudarc,
                name: Some("cuda"),
            },
            #[cfg(feature = "musa")]
            PortRule {
                binding: DriverBinding::Libloading,
                name: Some("musa"),
            },
            #[cfg(feature = "opencl")]
            PortRule {
                binding: DriverBinding::Libloading,
                name: Some("opencl"),
            },
            #[cfg(feature = "rocm")]
            PortRule {
                binding: DriverBinding::Libloading,
                name: Some("rocm"),
            },
            #[cfg(feature = "vulkan")]
            PortRule {
                binding: DriverBinding::Libloading,
                name: Some("vulkan"),
            },
            #[cfg(feature = "sycl")]
            PortRule {
                binding: DriverBinding::Libloading,
                name: Some("sycl"),
            },
        ];
        let matched = rules.iter().any(|rule| {
            rule.binding == driver.binding && rule.name.is_none_or(|name| driver.name == name)
        });
        if matched {
            return crate::device::driver::ports(driver, firmware, ownership);
        }
    }
    let _ = (driver, firmware); // 其余族真实 FFI 待落地，骨架期占位
    Ports {
        probe: Some(Arc::new(ConfigProbe)),
        driver: Some(Arc::new(ConfigDriver {
            ownership: ownership.clone(),
        })),
        report: Some(Arc::new(ConfigFirmware {
            ownership: ownership.clone(),
        })),
    }
}

/// 常驻 CPU 参考平台：不受档案门控影响，对任意 CPU 实例生效，捆绑主机探测 / 驱动 / 固件。
struct ReferencePlatform {
    framework: Framework,
    ports: Ports,
}

impl ReferencePlatform {
    fn new() -> Self {
        Self {
            framework: Framework::native(),
            ports: Ports {
                probe: Some(Arc::new(CpuProbe)),
                driver: Some(Arc::new(CpuDriver)),
                report: Some(Arc::new(CpuFirmware)),
            },
        }
    }
}

impl FrameworkAdapter for ReferencePlatform {
    fn framework(&self) -> &Framework {
        &self.framework
    }

    fn supports(&self, device: &DeviceId) -> bool {
        device.is_cpu()
    }

    fn native_handle(&self, device: &DeviceId) -> Result<NativeHandle> {
        match self.ports.driver() {
            Some(driver) => driver.handle(device),
            None => placeholder_handle(device, device.is_cpu()),
        }
    }

    fn capability(&self, _device: &DeviceId) -> Capability {
        Capability::default()
    }
}

impl Platform for ReferencePlatform {
    fn probe(&self) -> Option<Arc<dyn DeviceProbe>> {
        self.ports.probe()
    }

    fn driver(&self) -> Option<Arc<dyn NativeDriver>> {
        self.ports.driver()
    }

    fn report(&self) -> Option<Arc<dyn FirmwareReport>> {
        self.ports.report()
    }
}

/// 档案归属快照：`kind → vendor → 画像`。运行时身份不带型号，同一 `kind + vendor` 的多个
/// 型号条目取首个画像；装配期一次派生，查询按键直取，不回扫档案。
pub(crate) type Ownership = HashMap<DeviceKind, HashMap<Box<str>, Capability>>;

/// 档案驱动平台：只认声明本栈的设备；三端口待对应栈落地，沿用 [`Platform`] 默认 `None`。
struct BundlePlatform {
    framework: Framework,
    ownership: Ownership,
    ports: Ports,
}

impl BundlePlatform {
    /// 档案 → 各栈归属快照：一趟扫描按栈名分桶，桶序保持条目最优栈优先序；
    /// 注册表装配与测试共用同一构造路径，不存在第二套归属逻辑。
    fn all(archive: &DeviceArchive) -> Vec<Self> {
        let mut bundles: Vec<Self> = Vec::new();
        for entry in archive
            .devices
            .iter()
            .filter(|entry| entry.kind != DeviceKind::Cpu)
        {
            for name in entry.framework_order() {
                let Some(framework) = Framework::from_name(name) else {
                    continue;
                };
                let index = match bundles.iter().position(|b| b.framework == framework) {
                    Some(index) => index,
                    None => {
                        bundles.push(Self {
                            framework,
                            ownership: Ownership::new(),
                            ports: Ports::default(),
                        });
                        bundles.len() - 1
                    }
                };
                bundles[index].attach(entry);
            }
        }
        bundles
    }

    /// 把一条设备条目并入归属快照；同 `kind + vendor` 首条画像生效。
    fn attach(&mut self, entry: &DeviceEntry) {
        self.ownership
            .entry(entry.kind)
            .or_default()
            .entry(entry.vendor.as_str().into())
            .or_insert_with(|| entry.into());
    }

    /// 命中归属则返回能力画像。
    fn capability_for(&self, device: &DeviceId) -> Option<Capability> {
        self.ownership
            .get(&device.kind)?
            .get(device.vendor.as_str())
            .copied()
    }

    /// 注入配置驱动装配出的端口（装配入口按 driver/firmware 档案生成）。
    fn with_ports(mut self, ports: Ports) -> Self {
        self.ports = ports;
        self
    }
}

impl FrameworkAdapter for BundlePlatform {
    fn framework(&self) -> &Framework {
        &self.framework
    }

    fn supports(&self, device: &DeviceId) -> bool {
        self.capability_for(device).is_some()
    }

    fn native_handle(&self, device: &DeviceId) -> Result<NativeHandle> {
        match self.ports.driver() {
            Some(driver) => driver.handle(device),
            None => placeholder_handle(device, self.capability_for(device).is_some()),
        }
    }

    fn capability(&self, device: &DeviceId) -> Capability {
        self.capability_for(device).unwrap_or_default()
    }
}

impl Platform for BundlePlatform {
    fn probe(&self) -> Option<Arc<dyn DeviceProbe>> {
        self.ports.probe()
    }

    fn driver(&self) -> Option<Arc<dyn NativeDriver>> {
        self.ports.driver()
    }

    fn report(&self) -> Option<Arc<dyn FirmwareReport>> {
        self.ports.report()
    }
}

/// 骨架期统一句柄语义：归属内返回零值占位（P2 懒初始化原生上下文，不解引用），
/// 归属外回带 `UnsupportedDevice`，不静默发零句柄。
fn placeholder_handle(device: &DeviceId, owned: bool) -> Result<NativeHandle> {
    if owned {
        Ok(NativeHandle::NULL)
    } else {
        Err(FrameError::UnsupportedDevice(device.to_string()))
    }
}

/// 某条栈是否随本编译编入：feature 只控制编译 / 链接，档案控制设备归属，两层正交。
/// 门控关系以栈档案 [`FrameworkArchive`] 为唯一事实源：登记了 feature 名的栈判编译期
/// feature 且当前 target 命中平台约束；参考路径常驻；未登记栈骨架期不编入占位适配。
pub(crate) fn compiled(name: &str, frameworks: &FrameworkArchive) -> bool {
    let Some(entry) = frameworks.get(name) else {
        return false;
    };
    match entry.feature.as_deref() {
        None => entry.status == FrameworkStatus::Reference,
        Some(feature) => {
            feature_enabled(feature)
                && entry.platform_matches_current()
                // 子能力位从属主栈：主栈未编入时子位不得单独命中。
                && entry
                    .requires
                    .iter()
                    .all(|parent| compiled(parent, frameworks))
        }
    }
}

/// 编译期 feature 是否启用：`cfg!` 只接受字面量，判定收敛在此一处；档案登记的每个
/// feature 名与本匹配臂的一致性由对账测试把关，新增栈在此加一行臂。
fn feature_enabled(feature: &str) -> bool {
    match feature {
        "cuda" => cfg!(feature = "cuda"),
        "cuda-cudnn" => cfg!(feature = "cuda-cudnn"),
        "cuda-nccl" => cfg!(feature = "cuda-nccl"),
        "musa" => cfg!(feature = "musa"),
        "metal" => cfg!(feature = "metal"),
        "metal-mps" => cfg!(feature = "metal-mps"),
        "metal-mpsgraph" => cfg!(feature = "metal-mpsgraph"),
        "opencl" => cfg!(feature = "opencl"),
        "sycl" => cfg!(feature = "sycl"),
        "vulkan" => cfg!(feature = "vulkan"),
        "rocm" => cfg!(feature = "rocm"),
        _ => false,
    }
}

/// 档案登记过的 feature 名全集（与 [`feature_enabled`] 臂同源，仅供对账测试枚举）；
/// 聚合 feature `backends-all` 只组合主栈，不单独作平台门控，不进本表。
#[cfg(test)]
const KNOWN_GATED_FEATURES: &[&str] = &[
    "cuda",
    "cuda-cudnn",
    "cuda-nccl",
    "musa",
    "metal",
    "metal-mps",
    "metal-mpsgraph",
    "opencl",
    "sycl",
    "vulkan",
    "rocm",
];

/// 注册表：启动时把各平台装入，运行时按设备解析适配 / 端口。强引用持有全部平台，取用时克隆 `Arc`。
#[derive(Default)]
pub struct FrameworkRegistry {
    platforms: Vec<Arc<dyn Platform>>,
}

impl FrameworkRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// 从档案装配：常驻 CPU 参考平台；归属快照一趟扫描按栈分桶后，只登记本机已编译、
    /// 平台命中的栈（桶序即最优栈优先序）。每栈的 L3 端口由 `driver.toml` /
    /// `firmware.toml` 配置驱动生成（未登记驱动的栈端口留空）。档案变更后需重建注册表。
    pub fn from_archives(
        device: &DeviceArchive,
        frameworks: &FrameworkArchive,
        drivers: &DriverArchive,
        firmwares: &FirmwareArchive,
    ) -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(ReferencePlatform::new()));
        for bundle in BundlePlatform::all(device) {
            if compiled(bundle.framework.as_str(), frameworks) {
                let ports = drivers
                    .get(bundle.framework.as_str())
                    .map(|driver| {
                        ports_for(
                            driver,
                            firmwares.get(bundle.framework.as_str()),
                            &bundle.ownership,
                        )
                    })
                    .unwrap_or_default();
                registry.register(Arc::new(bundle.with_ports(ports)));
            }
        }
        registry
    }

    /// 登记一个平台；新栈接入只调本入口一次。
    pub fn register(&mut self, platform: Arc<dyn Platform>) {
        self.platforms.push(platform);
    }

    /// 首个管理设备的平台；给定 `framework` 时还须栈名一致。
    fn platform_for(
        &self,
        device: &DeviceId,
        framework: Option<&Framework>,
    ) -> Option<&Arc<dyn Platform>> {
        self.platforms.iter().find(|platform| {
            platform.supports(device)
                && framework.is_none_or(|expected| platform.framework() == expected)
        })
    }

    /// 为设备选择首个管理平台；平台自身即适配器，返回同一 `Arc` 的上转视图。
    pub fn select(&self, device: &DeviceId) -> Option<Arc<dyn FrameworkAdapter>> {
        Some(self.platform_for(device, None)?.clone())
    }

    /// 按活动设备 + 配置声明框架解析适配：先命中该声明栈且管理设备的适配，
    /// 未注册对应栈时退回 [`Self::select`] 的首个管理设备适配。
    pub fn resolve(
        &self,
        device: &DeviceId,
        framework: &Framework,
    ) -> Option<Arc<dyn FrameworkAdapter>> {
        Some(
            self.platform_for(device, Some(framework))
                .or_else(|| self.platform_for(device, None))?
                .clone(),
        )
    }

    /// 同设备可用框架栈（用于 autotune 候选枚举），按登记优先级序。
    pub fn frameworks_for<'a>(
        &'a self,
        device: &'a DeviceId,
    ) -> impl Iterator<Item = &'a Framework> + 'a {
        self.platforms
            .iter()
            .filter(|platform| platform.supports(device))
            .map(|platform| platform.framework())
    }

    /// 提取归属平台的某一端口；平台未实现或不管理该设备时返回 `None`。
    fn port<T: ?Sized>(
        &self,
        device: &DeviceId,
        pick: impl FnOnce(&dyn Platform) -> Option<Arc<T>>,
    ) -> Option<Arc<T>> {
        self.platform_for(device, None)
            .and_then(|platform| pick(platform.as_ref()))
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
    use crate::device::Vendor;
    use crate::std::toml::{load_table, Table, Value};
    use crate::test::fixture_archives;
    use std::collections::{HashMap, HashSet};

    /// 装配随仓档案；测试与装配入口共享同一路径事实源。
    fn shipped() -> (
        DeviceArchive,
        FrameworkArchive,
        DriverArchive,
        FirmwareArchive,
    ) {
        fixture_archives().expect("shipped archives valid")
    }

    fn shipped_registry() -> (FrameworkArchive, FrameworkRegistry) {
        let (archive, frameworks, drivers, firmwares) = shipped();
        let registry =
            FrameworkRegistry::from_archives(&archive, &frameworks, &drivers, &firmwares);
        (frameworks, registry)
    }

    /// 读仓根 `Cargo.toml`：门控与绑定对账只回查清单自身，不内联第二份映射。
    fn cargo_manifest() -> Table {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        load_table(path.to_str().expect("manifest path is utf-8")).expect("cargo manifest parses")
    }

    /// 清单 `[features]` 段键名。
    fn manifest_features() -> HashSet<String> {
        cargo_manifest()
            .get("features")
            .and_then(|features| features.as_table())
            .map(|table| table.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// 清单可选依赖索引：`crate 名 → (版本约束, 是否 optional)`；覆盖 `[dependencies]`
    /// 与 `[target.*.dependencies]` 两段，绑定 crate 落位即在此处收口。
    fn optional_deps(manifest: &Table) -> HashMap<String, (String, bool)> {
        let mut deps = HashMap::new();
        let mut collect = |table: Option<&Table>| {
            if let Some(table) = table {
                for (name, value) in table {
                    let entry = value.as_table().expect("dependency declared as table");
                    let version = entry
                        .get("version")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let optional = entry
                        .get("optional")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    deps.insert(name.clone(), (version, optional));
                }
            }
        };
        collect(manifest.get("dependencies").and_then(Value::as_table));
        if let Some(targets) = manifest.get("target").and_then(Value::as_table) {
            for target in targets.values().filter_map(Value::as_table) {
                collect(target.get("dependencies").and_then(Value::as_table));
            }
        }
        deps
    }

    fn vendor(name: &str) -> Vendor {
        Vendor::from_name(name).expect("vendor name parses")
    }

    fn framework(name: &str) -> Framework {
        Framework::from_name(name).expect("framework name parses")
    }

    crate::rstest!(bundle_supports_listed_devices_with_their_profile, [] {
        let (archive, _, _, _) = shipped();
        let bundles = BundlePlatform::all(&archive);
        let bundle = |name: &str| {
            bundles
                .iter()
                .find(|b| b.framework.as_str() == name)
                .expect("stack in archive")
        };
        // 每个加速器条目声明的栈都认该设备；画像按同 `kind + vendor` 首个条目派生（与 `find` 一致）。
        for entry in archive.devices.iter().filter(|entry| entry.kind != DeviceKind::Cpu) {
            let id = DeviceId::new(entry.kind, vendor(&entry.vendor), 0);
            let profile = Capability::from(archive.find(&id).expect("profile present"));
            for name in &entry.frameworks {
                let bundle = bundle(name);
                assert!(bundle.supports(&id), "{} should list {}", entry.vendor, name);
                assert_eq!(bundle.capability(&id), profile);
            }
        }
        // 反例：cuda 不管 amd GPU 与 CPU；非归属设备取句柄回带错误而非静默零句柄。
        let cuda = bundle("cuda");
        let amd = DeviceId::gpu(vendor("amd"), 0);
        let cpu = DeviceId::cpu();
        assert!(!cuda.supports(&amd) && !cuda.supports(&cpu));
        assert!(cuda.native_handle(&amd).is_err() && cuda.native_handle(&cpu).is_err());
        let nvidia = DeviceId::gpu(vendor("nvidia"), 0);
        assert_eq!(cuda.native_handle(&nvidia).expect("nvidia handle"), NativeHandle::NULL);
        // 一个栈可跨多个厂商；归属清单逐条覆盖，不写死厂商→栈映射。
        assert!(archive.vendors_for_framework("rocm").len() >= 2, "rocm covers multiple vendors");
    });

    crate::rstest!(capability_derived_from_entry_profile, [] {
        use CapabilityFlag::{Bf16, Fp16, Fp8, Int8, TensorCore};
        let (archive, _, _, _) = shipped();
        let cap = |flags: &[CapabilityFlag]| {
            flags
                .iter()
                .copied()
                .fold(Capability::default(), Capability::with)
        };
        let a3000 = archive.device(DeviceKind::Gpu, "nvidia", "RTX A3000M").expect("entry");
        let t600 = archive.device(DeviceKind::Gpu, "nvidia", "T600").expect("entry");
        assert_eq!(Capability::from(a3000), cap(&[Fp16, Bf16, Int8, TensorCore]));
        assert_eq!(Capability::from(t600), cap(&[Fp16, Int8, TensorCore]));
        // 全档案无 fp8 设备；资格谓词按标志逐项判定。
        assert!(archive.devices.iter().all(|entry| !Capability::from(entry).supports(Fp8)));
        assert!(Capability::from(a3000).supports(TensorCore));
        assert!(!Capability::from(t600).supports(Bf16));
    });

    crate::rstest!(capability_flag_roundtrip, [] {
        for flag in [
            CapabilityFlag::Fp16,
            CapabilityFlag::Bf16,
            CapabilityFlag::Fp8,
            CapabilityFlag::Int8,
            CapabilityFlag::TensorCore,
        ] {
            assert_eq!(CapabilityFlag::from_name(flag.as_str()), Some(flag));
        }
    });

    crate::rstest!(registry_gates_stacks_and_resolves_adapter, [] {
        let (frameworks, registry) = shipped_registry();
        let nvidia = DeviceId::gpu(vendor("nvidia"), 0);
        let cuda = framework("cuda");
        // 启用 cuda 才为 nvidia 装适配，未启用则回退空。
        let gated = compiled(cuda.as_str(), &frameworks);
        assert_eq!(registry.frameworks_for(&nvidia).any(|name| name == &cuda), gated);
        assert_eq!(registry.resolve(&nvidia, &cuda).is_some(), gated);
        // CPU 参考路径常驻；声明 native 栈直接命中，未注册栈回退设备兜底适配。
        let cpu = DeviceId::cpu();
        let native = registry.resolve(&cpu, &Framework::native()).expect("cpu resolves native");
        assert_eq!(native.framework().as_str(), Framework::NATIVE);
        let fallback = registry.resolve(&cpu, &framework("unregistered_rt")).expect("fallback");
        assert_eq!(fallback.framework().as_str(), Framework::NATIVE);
        assert!(registry.select(&cpu).is_some());
    });

    crate::rstest!(ports_follow_stack_landing, [] {
        let (frameworks, registry) = shipped_registry();
        // CPU 参考平台三端口齐备。
        let cpu = DeviceId::cpu();
        let nvidia = DeviceId::gpu(vendor("nvidia"), 0);
        assert!(registry.probe(&cpu).is_some() && registry.driver(&cpu).is_some() && registry.report(&cpu).is_some());
        // 加速器端口随栈落地：本机编译 cuda 且档案登记驱动时三端口由配置生成，否则留空。
        let landed = compiled("cuda", &frameworks);
        assert_eq!(registry.probe(&nvidia).is_some(), landed);
        assert_eq!(registry.driver(&nvidia).is_some(), landed);
        assert_eq!(registry.report(&nvidia).is_some(), landed);
    });

    crate::rstest!(config_ports_skeleton_semantics, [] {
        // 骨架占位端口（ConfigProbe / ConfigDriver / ConfigFirmware）语义：探测不枚举、
        // 归属内句柄占位 / 归属外拒绝、固件能力回退档案。六端已由真实后端接管 ports_for，
        // 故本测试直接锚定占位类型，不依赖某端仍处骨架态（避免随接线落地而误报）。
        let mut ownership = Ownership::new();
        ownership
            .entry(DeviceKind::Gpu)
            .or_default()
            .insert("amd".into(), Capability::default());
        assert!(ConfigProbe.probe().expect("probe ok").is_empty());
        let nvidia = DeviceId::gpu(vendor("amd"), 0);
        let amd = DeviceId::gpu(vendor("nvidia"), 0);
        let drv = ConfigDriver { ownership: ownership.clone() };
        assert!(drv.supports(&nvidia) && !drv.supports(&amd));
        assert!(drv.handle(&nvidia).is_ok() && drv.handle(&amd).is_err());
        assert!(drv.open(&nvidia).is_ok() && drv.open(&amd).is_err());
        let rep = ConfigFirmware { ownership };
        let profile = Capability::default().with(CapabilityFlag::Fp16);
        assert_eq!(rep.measure_capability(&nvidia, &profile), profile);
        assert_eq!(rep.measure_capability(&amd, &profile), Capability::default());
        assert!(rep.info(&nvidia).is_ok() && rep.info(&amd).is_err());
        assert!(rep.health(&nvidia).is_ok() && rep.health(&amd).is_err());
    });

    crate::rstest!(archive_features_align_with_manifest_and_gate_table, [] {
        let (_, frameworks, _, _) = shipped();
        let manifest = manifest_features();
        let gates: HashSet<&str> = KNOWN_GATED_FEATURES.iter().copied().collect();
        for entry in &frameworks.frameworks {
            let Some(feature) = entry.feature.as_deref() else { continue };
            // 档案登记的 feature 必须在清单声明，避免双份手写漂移。
            assert!(manifest.contains(feature), "archive feature `{feature}` missing from manifest [features]");
            // 每个登记 feature 都必须落在门控表（含子能力位），否则 `feature_enabled` 静默回落未启用。
            assert!(gates.contains(feature), "stack `{}` feature `{feature}` not in gate table", entry.name);
            for main in &entry.requires {
                let gated = frameworks.get(main).and_then(|entry| entry.feature.as_deref()).expect("main stack gated");
                assert!(gates.contains(gated), "main stack `{main}` feature `{gated}` not in gate table");
            }
        }
        // 门控表不得收录档案未登记的游离 feature（聚合 backends-all 除外）。
        for &gated in &gates {
            assert!(
                frameworks.get(gated).is_some() || gated == "backends-all",
                "gate table lists undeclared feature `{gated}`"
            );
        }
    });

    crate::rstest!(binding_manifest_matches_archive, [] {
        let (_, frameworks, _, _) = shipped();
        let manifest = cargo_manifest();
        let deps = optional_deps(&manifest);
        let features = manifest.get("features").and_then(Value::as_table).expect("features table");
        for entry in &frameworks.frameworks {
            let Some(gate) = entry.feature.as_deref() else { continue };
            let feature_list = features.get(gate).and_then(Value::as_array).expect("feature declared");
            for dep in &entry.deps {
                // 绑定 crate 必须在清单声明为 optional，版本与档案同键对账，防漂移。
                let declared = deps.get(dep.crate_name.as_str()).expect("binding crate declared in Cargo");
                assert!(declared.1, "{} must be optional", dep.crate_name);
                assert_eq!(declared.0, dep.version, "{} version must match archive", dep.crate_name);
                // 栈 feature 必须聚合该 crate：`dep:<crate>` 或 `crate/<子feature>` 两种接线。
                let referenced = feature_list.iter().filter_map(Value::as_str).any(|item| {
                    item == format!("dep:{}", dep.crate_name)
                        || item.strip_prefix(&format!("{}/", dep.crate_name)).is_some()
                });
                assert!(referenced, "feature `{gate}` must aggregate {}", dep.crate_name);
            }
        }
    });
}
