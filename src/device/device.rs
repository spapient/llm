//! 设备标识：种类 + 厂商 + 索引。设备只描述“在哪”，具体调用由 [`super::framework`] 适配。

/// 加速器大类。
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

/// 芯片 / 厂商归属。
///
/// 一线厂商保留为具名变体（可穷尽匹配、走专用优化路径）；其余通过配置档案登记的
/// 厂商统一收进 [`Vendor::Generic`]，值为规范名——新增厂商不必改枚举。CPU 是
/// [`DeviceKind`] 大类，不在此列；目录里 CPU 也登记真实厂商（Intel / AMD / ARM），
/// `"generic"` 仅作为运行时尚未探测主机时的内部占位，不进目录档案。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    /// AMD Radeon GPU（ROCm / HIP 栈）。
    Amd,
    /// Apple Silicon GPU（Metal 栈，含神经引擎 ANE）。
    Apple,
    /// Arm IP：Mali GPU / Ethos NPU。
    Arm,
    /// 字节跳动自研加速设备 / 算子栈。
    Bytedance,
    /// 寒武纪思元 MLU（数据中心 / 边缘 NPU）。
    Cambricon,
    /// 地平线旭日 / 征程 BPU（车载 / 边缘 NPU）。
    Horizon,
    /// 华为昇腾 Ascend NPU（CANN 栈）。
    Huawei,
    /// Intel 核显 / 独显 Arc（oneAPI SYCL、OpenCL 栈）。
    Intel,
    /// 联发科天玑 GPU / APU。
    MediaTek,
    /// Meta 自研 AI 加速卡（MTIA）。
    Meta,
    /// 摩尔线程 MUSA GPU。
    MooreThreads,
    /// NVIDIA GPU（CUDA / cuBLAS 栈）。
    Nvidia,
    /// 高通 Adreno GPU / Hexagon NPU（骁龙）。
    Qualcomm,
    /// 配置档案登记的其他厂商；值为规范名（小写归一）。未探测主机占位为 `"generic"`。
    Generic(Box<str>),
}

impl Vendor {
    /// 从规范名解析：具名厂商命中枚举；其余非空名字归一化为 [`Vendor::Generic`]。
    /// 空串 / 纯空白 / `"cpu"` 返回 `None`（`cpu` 是大类，不是厂商）。
    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        if name.is_empty() || name == "cpu" {
            return None;
        }
        Some(match name.as_str() {
            "amd" => Vendor::Amd,
            "apple" => Vendor::Apple,
            "arm" => Vendor::Arm,
            "bytedance" => Vendor::Bytedance,
            "cambricon" => Vendor::Cambricon,
            "horizon" => Vendor::Horizon,
            "huawei" => Vendor::Huawei,
            "intel" => Vendor::Intel,
            "mediatek" => Vendor::MediaTek,
            "meta" => Vendor::Meta,
            "moore_threads" => Vendor::MooreThreads,
            "nvidia" => Vendor::Nvidia,
            "qualcomm" => Vendor::Qualcomm,
            other => Vendor::Generic(Box::from(other)),
        })
    }

    /// 规范名：具名变体返回固定拼写，兜底返回登记名。
    pub fn as_str(&self) -> &str {
        match self {
            Vendor::Amd => "amd",
            Vendor::Apple => "apple",
            Vendor::Arm => "arm",
            Vendor::Bytedance => "bytedance",
            Vendor::Cambricon => "cambricon",
            Vendor::Horizon => "horizon",
            Vendor::Huawei => "huawei",
            Vendor::Intel => "intel",
            Vendor::MediaTek => "mediatek",
            Vendor::Meta => "meta",
            Vendor::MooreThreads => "moore_threads",
            Vendor::Nvidia => "nvidia",
            Vendor::Qualcomm => "qualcomm",
            Vendor::Generic(name) => name.as_ref(),
        }
    }

    /// 是否为配置登记的其他厂商（含未探测主机 `"generic"` 占位）。
    pub fn is_generic(&self) -> bool {
        matches!(self, Vendor::Generic(_))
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
            vendor: Vendor::Generic(Box::from("generic")),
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
        let cases = [
            ("amd", Vendor::Amd),
            ("apple", Vendor::Apple),
            ("arm", Vendor::Arm),
            ("bytedance", Vendor::Bytedance),
            ("cambricon", Vendor::Cambricon),
            ("horizon", Vendor::Horizon),
            ("huawei", Vendor::Huawei),
            ("intel", Vendor::Intel),
            ("mediatek", Vendor::MediaTek),
            ("meta", Vendor::Meta),
            ("moore_threads", Vendor::MooreThreads),
            ("nvidia", Vendor::Nvidia),
            ("qualcomm", Vendor::Qualcomm),
            ("generic", Vendor::Generic(Box::from("generic"))),
        ];
        for (name, vendor) in cases {
            assert_eq!(Vendor::from_name(name), Some(vendor.clone()));
            assert_eq!(vendor.as_str(), name);
        }
        // `cpu` 是设备大类，不是厂商名；厂商位由 Generic 占位。
        assert!(Vendor::from_name("cpu").is_none());
        assert!(Vendor::from_name("  ").is_none());
        assert!(DeviceId::parse("cpu").is_some());
        let cpu_intel = DeviceId::parse("cpu:intel:0").expect("cpu vendor index parses");
        assert_eq!(cpu_intel.kind, DeviceKind::Cpu);
        assert_eq!(cpu_intel.vendor, Vendor::Intel);
        assert_eq!(cpu_intel.index, 0);
    });

    crate::rstest!(vendor_generic_open_registry, [] {
        // 配置登记的其他厂商走 Generic 兜底：名字小写归一，无需改枚举。
        let vendor = Vendor::from_name("FutureChip").expect("configured vendor accepted");
        assert!(vendor.is_generic());
        assert_eq!(vendor.as_str(), "futurechip");
        assert_eq!(
            Vendor::from_name("futurechip"),
            Some(Vendor::Generic(Box::from("futurechip")))
        );

        let device = DeviceId::parse("gpu:future_chip:2").expect("configured device parses");
        assert_eq!(device.kind, DeviceKind::Gpu);
        assert_eq!(device.vendor, Vendor::Generic(Box::from("future_chip")));
        assert_eq!(device.index, 2);
        assert_eq!(device.to_string(), "gpu:future_chip:2");
    });
}
