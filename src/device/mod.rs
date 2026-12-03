//! 设备层：档案目录、平台装配（适配 / 探测 / 驱动 / 上报）。设备标识见 [`crate::identity`]。
//!
//! 本层只回答「走哪条栈、具备什么画像」；计算内核归属 dispatch 层。归属与画像以设备
//! 档案为唯一事实源，代码只固定编译门控与装配路径。

pub mod driver;
pub mod firmware;
pub mod framework;
pub mod hardware;
pub mod registry;

pub use driver::{CpuDriver, NativeDriver};
pub use firmware::{CpuFirmware, FirmwareInfo, FirmwareReport, Health};
pub use framework::{
    Capability, Framework, FrameworkAdapter, FrameworkRegistry, NativeHandle, Platform,
};
pub use hardware::{CpuProbe, DetectedDevice, DeviceProbe};
pub use registry::{
    ArchFlag, ArtifactKind, AttributeRef, CapabilityProbe, DeviceArchive, DeviceConfig,
    DeviceEntry, DriverArchive, DriverBinding, DriverEntry, FirmwareArchive, FirmwareEntry,
    FrameworkArchive, FrameworkDep, FrameworkEntry, FrameworkStatus, HandleKind, KernelArchive,
    KernelEntry, KernelLanguage, LibraryPath, LinkMode, TargetPlatform,
};
