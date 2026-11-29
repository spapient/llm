//! 设备标识与厂商框架适配。本模块只描述“在哪”，具体调用由 [`framework`] 适配。

pub mod backend;
pub mod framework;
pub mod registry;

#[allow(clippy::module_inception)]
pub mod device;

pub use backend::build_registry;
pub use device::{DeviceId, DeviceKind, Vendor};
pub use framework::{Capability, Framework, FrameworkAdapter, FrameworkRegistry, NativeHandle};
pub use registry::{DeviceArchive, DeviceEntry};
