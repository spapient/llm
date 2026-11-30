//! 固件 / 实测层：驱动与固件版本、健康状态、运行时能力实测校正目录画像。
//!
//! 档案 [`crate::device::registry::DeviceEntry`] 存目录估算画像；本层负责读取本机真实版本与
//! 实测能力，测不到的条目回退档案值，不新增画像轴。真实版本读取与能力探测属 P2；骨架期
//! 只提供端口契约与主机 CPU 参考实现。

use crate::device::framework::Capability;
use crate::device::DeviceId;
use crate::std::error::Result;

/// 设备健康状态。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Health {
    /// 可用，能力与档案画像一致。
    #[default]
    Healthy,
    /// 在线但降级（频率 / 显存 / 功耗受限）；原因由调用方入日志。
    Degraded,
    /// 离线或不可用；调度侧应剔除该设备。
    Offline,
}

crate::name_enum!(Health {
    Healthy => "healthy",
    Degraded => "degraded",
    Offline => "offline",
});

/// 驱动 / 固件版本快照；读不到的条目留 `None`。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirmwareInfo {
    pub driver_version: Option<String>,
    pub firmware_version: Option<String>,
}

/// 固件上报契约：一条栈实现一份，运行时以 `dyn FirmwareReport` 注册。
pub trait FirmwareReport: Send + Sync {
    /// 驱动 / 固件版本；读不到留空字段，不报整体失败。
    fn info(&self, device: &DeviceId) -> Result<FirmwareInfo>;

    /// 设备健康状态。
    fn health(&self, device: &DeviceId) -> Result<Health>;

    /// 实测能力；测不到的条目回退档案画像 `fallback`，不另造能力轴。
    fn measure_capability(&self, device: &DeviceId, fallback: &Capability) -> Capability;
}

/// 主机 CPU 参考上报：版本留空、健康常驻、能力原样回退档案画像。
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuFirmware;

impl FirmwareReport for CpuFirmware {
    fn info(&self, device: &DeviceId) -> Result<FirmwareInfo> {
        device.require_cpu()?;
        Ok(FirmwareInfo::default())
    }

    fn health(&self, device: &DeviceId) -> Result<Health> {
        device.require_cpu()?;
        Ok(Health::Healthy)
    }

    fn measure_capability(&self, device: &DeviceId, fallback: &Capability) -> Capability {
        if device.is_cpu() {
            *fallback
        } else {
            Capability::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;

    crate::rstest!(cpu_firmware_reports_healthy_and_keeps_profile, [] {
        let report = CpuFirmware;
        let id = DeviceId::cpu();
        assert_eq!(report.health(&id).expect("health"), Health::Healthy);
        let info = report.info(&id).expect("info");
        assert!(info.driver_version.is_none());
        assert!(info.firmware_version.is_none());

        let fallback = Capability {
            fp16: true,
            ..Default::default()
        };
        assert_eq!(report.measure_capability(&id, &fallback), fallback);

        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        assert!(report.info(&gpu).is_err());
        assert!(report.health(&gpu).is_err());
        assert_eq!(
            report.measure_capability(&gpu, &fallback),
            Capability::default()
        );
    });
}
