//! 驱动 / 资源层：原生库装载、上下文与句柄生命周期。
//!
//! 适配端口 [`crate::device::framework::FrameworkAdapter`] 回答「哪台设备走哪条栈」；本层回答
//! 「栈的原生上下文 / 句柄如何打开与持有」。真实 FFI 上下文、命令队列与设备内存属 P2；
//! 骨架期只提供端口契约与主机 CPU 参考实现，句柄沿用零值占位，不解引用。

use crate::device::framework::NativeHandle;
use crate::device::DeviceId;
use crate::std::error::Result;

/// 原生驱动契约：一条栈实现一份，运行时以 `dyn NativeDriver` 注册。
///
/// 归属判定仍以设备档案为准；驱动只回答自身能力边界与资源生命周期，不维护厂商表。
pub trait NativeDriver: Send + Sync {
    /// 是否管理给定设备。
    fn supports(&self, device: &DeviceId) -> bool;

    /// 装载 / 懒初始化原生上下文；重复打开应幂等。
    fn open(&self, device: &DeviceId) -> Result<()>;

    /// 获取（或懒初始化）原生句柄；未开放或不支持时返回设备错误。
    fn handle(&self, device: &DeviceId) -> Result<NativeHandle>;
}

/// 主机 CPU 参考驱动：不触任何原生库，句柄零值占位。
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuDriver;

impl NativeDriver for CpuDriver {
    fn supports(&self, device: &DeviceId) -> bool {
        device.is_cpu()
    }

    fn open(&self, device: &DeviceId) -> Result<()> {
        device.require_cpu()
    }

    fn handle(&self, device: &DeviceId) -> Result<NativeHandle> {
        device.require_cpu()?;
        Ok(NativeHandle { raw: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;

    crate::rstest!(cpu_driver_bounds_to_reference, [] {
        let driver = CpuDriver;
        assert!(driver.supports(&DeviceId::cpu()));
        assert!(driver.open(&DeviceId::cpu()).is_ok());
        let handle = driver.handle(&DeviceId::cpu()).expect("cpu handle");
        assert_eq!(handle, NativeHandle { raw: 0 });

        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        assert!(!driver.supports(&gpu));
        assert!(driver.open(&gpu).is_err());
        assert!(driver.handle(&gpu).is_err());
    });
}
