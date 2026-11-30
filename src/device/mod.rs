//! 设备层：身份标识、档案目录、平台装配（适配 / 探测 / 驱动 / 上报）。
//!
//! 本层只回答「在哪、走哪条栈、具备什么画像」；计算内核归属 dispatch 层。归属与画像以设备
//! 档案为唯一事实源，代码只固定编译门控与装配路径。

pub mod framework;
pub mod registry;

#[allow(clippy::module_inception)]
pub mod device;
pub mod driver;
pub mod firmware;
pub mod hardware;

/// 配置驱动的厂商库内核执行器（多后端通用：Metal/MPS、CUDA/cuBLAS …）：按 binding 分族，
/// 各后端模块仅在对应 feature（+target）下编译；无新增后端专属文件。
#[cfg(any(feature = "metal", feature = "cuda", feature = "opencl"))]
pub mod vendor;

pub use device::{DeviceId, DeviceKind, IsaPreference, Vendor};
pub use driver::{CpuDriver, NativeDriver};
pub use firmware::{CpuFirmware, FirmwareInfo, FirmwareReport, Health};
pub use framework::{
    Capability, Framework, FrameworkAdapter, FrameworkRegistry, NativeHandle, Platform,
};
pub use hardware::{CpuProbe, DetectedDevice, DeviceProbe};
pub use registry::{
    ArchFlag, AttributeRef, CapabilityProbe, DeviceArchive, DeviceConfig, DeviceEntry,
    DriverArchive, DriverBinding, DriverEntry, FirmwareArchive, FirmwareEntry, FrameworkArchive,
    FrameworkDep, FrameworkEntry, FrameworkStatus, HandleKind, KernelArchive, KernelEntry,
    LibraryPath, LinkMode, TargetPlatform,
};
