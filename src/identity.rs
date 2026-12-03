//! 设备标识：种类 + 厂商 + 索引。标识是跨层共享键，只描述“在哪”；
//! 具体适配 / 装配留在设备层，不在本模块反向引用装配结构。

use crate::std::error::{FrameError, Result};

/// 加速器大类。
///
/// 大类是有代码行为的结构轴（如 [`DeviceKind::is_cpu`] 判定主机参考路径），保留封闭枚举；
/// 厂商 / 型号 / 栈归属等硬件事实全部由设备档案登记，不在代码里维护厂商表。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// 主机 CPU 处理器。
    #[default]
    Cpu,
    /// 通用图形处理器 GPU。
    Gpu,
    /// 神经网络处理器 NPU / 加速芯片。
    Npu,
    /// 并行处理单元 APU（移动端异构 AI 加速，如天玑 APU / Hexagon）。
    Apu,
    /// 其它专用加速器（如 DSP / FPGA / BPU / DCU 等暂入此类）。
    Accelerator,
}

crate::name_enum!(DeviceKind {
    Cpu => "cpu",
    Gpu => "gpu",
    Npu => "npu",
    Apu => "apu",
    Accelerator => "accelerator",
});

/// 指令集 / 硬件路径偏好；`Auto` 由后端能力画像决定。
///
/// 属于硬件画像轴，随设备目录登记；内核策略配置只引用本枚举，不在配置层重复定义。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum IsaPreference {
    #[default]
    Auto,
    Neon,
    Avx2,
    Avx512,
    Sse,
    Vendor,
}

crate::name_enum!(IsaPreference {
    Auto => "auto",
    Neon => "neon",
    Avx2 => "avx2",
    Avx512 => "avx512",
    Sse => "sse",
    Vendor => "vendor",
});

crate::open_label! {
    /// 芯片 / 厂商归属标签。
    ///
    /// 开放字符串标识：厂商事实只存在于设备档案，代码不保留具名厂商枚举。新增厂商在
    /// `device.toml` 登记即可，无需改代码。值做小写归一；`"cpu"` 是设备大类，不是厂商名。
    Vendor
}

impl Vendor {
    /// 从规范名解析：空串 / 纯空白 / 大类名 `"cpu"` 返回 `None`；其余小写归一为开放标签。
    pub fn from_name(name: &str) -> Option<Self> {
        let label = crate::std::name::parse_open_label(name)?;
        (label.as_ref() != "cpu").then_some(Self(label))
    }

    /// 直接构造（内部占位 / 档案装配用）；调用方保证为规范名。
    pub fn new(name: impl Into<Box<str>>) -> Self {
        Self(name.into())
    }
}

crate::open_label! {
    /// 原生框架栈标识。
    ///
    /// 开放字符串：栈归属（哪台设备走哪条栈）与能力画像由设备档案登记，代码不维护具名栈枚举；
    /// 新增栈在 `device.toml` 登记即可。代码只保留编译期 feature 门控这一与构建相关的结构轴。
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

/// 全局设备句柄标识，可作为 dispatch / 缓存键。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId {
    pub kind: DeviceKind,
    pub vendor: Vendor,
    pub index: u32,
}

impl DeviceId {
    /// 行式档案解析：`cpu`、`cpu:<vendor>:<index>`、`<kind>:<vendor>:<index>`。
    pub fn parse(raw: &str) -> Option<Self> {
        let parts: Vec<&str> = raw.split(':').collect();
        match parts.as_slice() {
            ["cpu"] => Some(Self::cpu()),
            ["cpu", vendor, index] => {
                let index: u32 = index.parse().ok()?;
                let vendor = Vendor::from_name(vendor)?;
                Some(Self::new(DeviceKind::Cpu, vendor, index))
            }
            [kind, vendor, index] => {
                let kind = DeviceKind::from_name(kind)?;
                if kind == DeviceKind::Cpu {
                    return None;
                }
                let index: u32 = index.parse().ok()?;
                let vendor = Vendor::from_name(vendor)?;
                Some(Self::new(kind, vendor, index))
            }
            _ => None,
        }
    }

    pub fn cpu() -> Self {
        Self {
            kind: DeviceKind::Cpu,
            vendor: Vendor::new("generic"),
            index: 0,
        }
    }

    pub const fn new(kind: DeviceKind, vendor: Vendor, index: u32) -> Self {
        Self {
            kind,
            vendor,
            index,
        }
    }

    pub const fn gpu(vendor: Vendor, index: u32) -> Self {
        Self::new(DeviceKind::Gpu, vendor, index)
    }

    pub const fn npu(vendor: Vendor, index: u32) -> Self {
        Self::new(DeviceKind::Npu, vendor, index)
    }

    pub const fn apu(vendor: Vendor, index: u32) -> Self {
        Self::new(DeviceKind::Apu, vendor, index)
    }

    pub const fn accelerator(vendor: Vendor, index: u32) -> Self {
        Self::new(DeviceKind::Accelerator, vendor, index)
    }

    pub fn is_cpu(&self) -> bool {
        self.kind == DeviceKind::Cpu
    }

    /// 仅主机 CPU 走参考路径；其余设备回带不支持错误，不静默落到 CPU。
    pub fn require_cpu(&self) -> Result<()> {
        if self.is_cpu() {
            Ok(())
        } else {
            Err(FrameError::UnsupportedDevice(self.to_string()))
        }
    }
}

impl std::fmt::Display for DeviceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}:{}", self.kind, self.vendor, self.index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(vendor_name_roundtrip, [] {
        let cases = ["amd", "apple", "arm", "bytedance", "cambricon", "horizon", "huawei", "intel", "mediatek", "meta", "moore_threads", "nvidia", "qualcomm", "generic"];
        for name in cases {
            let vendor = Vendor::from_name(name).expect("vendor name parses");
            assert_eq!(vendor.as_str(), name);
            assert_eq!(Vendor::from_name(name), Some(vendor.clone()));
        }
        // `cpu` 是设备大类，不是厂商名；主机占位厂商标签为 `generic`。
        assert!(Vendor::from_name("cpu").is_none());
        assert!(Vendor::from_name("  ").is_none());
        assert!(DeviceId::parse("cpu").is_some());
        let cpu_intel = DeviceId::parse("cpu:intel:0").expect("cpu vendor index parses");
        assert_eq!(cpu_intel.kind, DeviceKind::Cpu);
        assert_eq!(cpu_intel.vendor.as_str(), "intel");
        assert_eq!(cpu_intel.index, 0);
    });

    crate::rstest!(closed_enum_name_roundtrip, [] {
        // 名表宏生成的双向映射必须往返一致；漏登记或错配在此被击穿。
        for v in [
            DeviceKind::Cpu,
            DeviceKind::Gpu,
            DeviceKind::Npu,
            DeviceKind::Apu,
            DeviceKind::Accelerator,
        ] {
            assert_eq!(DeviceKind::from_name(v.as_str()), Some(v));
        }
        for v in [
            IsaPreference::Auto,
            IsaPreference::Neon,
            IsaPreference::Avx2,
            IsaPreference::Avx512,
            IsaPreference::Sse,
            IsaPreference::Vendor,
        ] {
            assert_eq!(IsaPreference::from_name(v.as_str()), Some(v));
        }
    });

    crate::rstest!(vendor_open_registry, [] {
        // 配置登记的其他厂商走开放标签：名字小写归一，无需改代码。
        let vendor = Vendor::from_name("FutureChip").expect("configured vendor accepted");
        assert_eq!(vendor.as_str(), "futurechip");
        assert_eq!(
            Vendor::from_name("futurechip"),
            Some(Vendor::new("futurechip"))
        );

        let device = DeviceId::parse("gpu:future_chip:2").expect("configured device parses");
        assert_eq!(device.kind, DeviceKind::Gpu);
        assert_eq!(device.vendor, Vendor::new("future_chip"));
        assert_eq!(device.index, 2);
        assert_eq!(device.to_string(), "gpu:future_chip:2");
    });

    crate::rstest!(device_parse_rejects_malformed_index, [] {
        // 索引非数字、空串均回 None，不静默落到 0。
        assert!(DeviceId::parse("gpu:nvidia:abc").is_none());
        assert!(DeviceId::parse("cpu:intel:").is_none());
        assert!(DeviceId::parse("gpu:nvidia:").is_none());
    });

    crate::rstest!(device_parse_rejects_wrong_segment_count, [] {
        // 单段非 cpu、四段、空串均不构成合法设备标识。
        assert!(DeviceId::parse("gpu").is_none());
        assert!(DeviceId::parse("gpu:nvidia:0:extra").is_none());
        assert!(DeviceId::parse("").is_none());
    });

    crate::rstest!(require_cpu_accepts_cpu_rejects_accelerator, [] {
        assert!(DeviceId::cpu().require_cpu().is_ok());
        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        assert!(gpu.require_cpu().is_err());
        let npu = DeviceId::npu(Vendor::new("cambricon"), 0);
        assert!(npu.require_cpu().is_err());
    });

    crate::rstest!(device_id_constructors_and_display_roundtrip, [] {
        let vendor = Vendor::new("mthreads");
        let gpu = DeviceId::gpu(vendor.clone(), 2);
        let npu = DeviceId::npu(vendor.clone(), 0);
        let apu = DeviceId::apu(vendor.clone(), 1);
        let acc = DeviceId::accelerator(vendor.clone(), 3);

        assert_eq!(gpu.kind, DeviceKind::Gpu);
        assert_eq!(npu.kind, DeviceKind::Npu);
        assert_eq!(apu.kind, DeviceKind::Apu);
        assert_eq!(acc.kind, DeviceKind::Accelerator);

        assert_eq!(gpu.to_string(), "gpu:mthreads:2");
        assert_eq!(npu.to_string(), "npu:mthreads:0");
        assert_eq!(apu.to_string(), "apu:mthreads:1");
        assert_eq!(acc.to_string(), "accelerator:mthreads:3");
    });
}
