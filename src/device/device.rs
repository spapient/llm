//! 设备标识：种类 + 厂商 + 索引。设备只描述“在哪”，具体调用由 [`super::framework`] 适配。

/// 加速器大类。
///
/// 大类是有代码行为的结构轴（如 [`DeviceKind::is_cpu`] 判定主机参考路径），保留封闭枚举；
/// 厂商 / 型号 / 栈归属等硬件事实全部由设备档案 [`crate::device::registry::DeviceArchive`] 登记，
/// 不在代码里维护厂商表。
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

impl DeviceKind {
    /// 规范小写名。
    pub fn as_str(&self) -> &'static str {
        match self {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Gpu => "gpu",
            DeviceKind::Npu => "npu",
            DeviceKind::Apu => "apu",
            DeviceKind::Accelerator => "accelerator",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "cpu" => DeviceKind::Cpu,
            "gpu" => DeviceKind::Gpu,
            "npu" => DeviceKind::Npu,
            "apu" => DeviceKind::Apu,
            "accelerator" => DeviceKind::Accelerator,
            _ => return None,
        })
    }
}

impl std::fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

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

impl IsaPreference {
    pub fn as_str(&self) -> &'static str {
        match self {
            IsaPreference::Auto => "auto",
            IsaPreference::Neon => "neon",
            IsaPreference::Avx2 => "avx2",
            IsaPreference::Avx512 => "avx512",
            IsaPreference::Sse => "sse",
            IsaPreference::Vendor => "vendor",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "auto" => IsaPreference::Auto,
            "neon" => IsaPreference::Neon,
            "avx2" => IsaPreference::Avx2,
            "avx512" => IsaPreference::Avx512,
            "sse" => IsaPreference::Sse,
            "vendor" => IsaPreference::Vendor,
            _ => return None,
        })
    }
}

/// 芯片 / 厂商归属标签。
///
/// 开放字符串标识：厂商事实只存在于设备档案，代码不保留具名厂商枚举。新增厂商在
/// `device.toml` 登记即可，无需改代码。值做小写归一；`"cpu"` 是设备大类，不是厂商名。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Vendor(Box<str>);

impl Vendor {
    /// 从规范名解析：空串 / 纯空白 / 大类名 `"cpu"` 返回 `None`；其余小写归一为开放标签。
    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        if name.is_empty() || name == "cpu" {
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

impl std::fmt::Display for Vendor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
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
}
