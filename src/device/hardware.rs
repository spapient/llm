//! 探测层：枚举本机可见设备、型号识别与多卡序号回填。
//!
//! 目录 [`crate::device::registry`] 只存型号画像；物理实例由本层探测得到，型号用于精匹配，
//! 识别不到时回退 `kind + vendor` 宽匹配。真实 OS / 驱动枚举（CUDA 设备序号、Metal 设备、
//! Level-Zero 枚举等）属 P2；骨架期只提供端口契约与主机 CPU 参考实现。

use crate::identity::DeviceId;
use crate::std::error::Result;

/// 探测到的一台物理设备：实例身份 + 目录型号。
///
/// `model` 识别不到时为 `None`，调用方回退 [`crate::device::registry::DeviceArchive::find`]；
/// 序号是运行时实例地址，目录不按卡复制条目。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectedDevice {
    pub id: DeviceId,
    pub model: Option<String>,
}

impl DetectedDevice {
    /// 主机 CPU 参考实例（单卡、型号不区分）。
    pub fn cpu() -> Self {
        Self {
            id: DeviceId::cpu(),
            model: None,
        }
    }
}

/// 设备探测端口：一条原生栈实现一份，运行时以 `dyn DeviceProbe` 注册。
///
/// 不可用栈返回空列表，不中断装配；枚举失败按 [`Result`] 回带原因，不静默跳过。
pub trait DeviceProbe: Send + Sync {
    /// 枚举本机可见设备。
    fn probe(&self) -> Result<Vec<DetectedDevice>>;
}

/// CPU 参考探测：常驻一条 CPU 实例，不触任何 OS 设备枚举。
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuProbe;

impl DeviceProbe for CpuProbe {
    fn probe(&self) -> Result<Vec<DetectedDevice>> {
        Ok(vec![DetectedDevice::cpu()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(cpu_probe_lists_single_cpu, [] {
        let devices = CpuProbe.probe().expect("probe succeeds");
        assert_eq!(devices, vec![DetectedDevice::cpu()]);
        assert_eq!(devices[0].id, DeviceId::cpu());
        assert!(devices[0].model.is_none());
    });
}
