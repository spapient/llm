//! 多后端统一装配层。
//!
//! 归属与能力以设备档案 [`DeviceArchive`] 为唯一事实源：哪个厂商 / 大类走哪条栈、
//! 支持哪些精度、有无张量核，全部由档案条目派生，代码里不重复登记厂商映射。本模块只固定：
//!
//! - **编译门控**：每条原生栈对应一个 cargo feature，未启用则整栈不参与装配（[`compiled`]）；
//! - **选择路径**：档案驱动的 [`ArchiveAdapter`] 按条目 `frameworks` 清单判定是否管理设备，
//!   并从条目 `dtypes` / `accelerator` 导出 [`Capability`]；
//! - **CPU 参考路径**：[`HostAdapter`] 常驻，匹配主机设备，不挂 feature。
//!
//! 真实库探测、原生上下文 / 队列 / 缓冲句柄与 FFI 调用属 P2；骨架期句柄返回零值占位，不解引用。

use crate::device::framework::{
    Capability, Framework, FrameworkAdapter, FrameworkRegistry, NativeHandle,
};
use crate::device::registry::{DeviceArchive, DeviceEntry};
use crate::device::{DeviceId, DeviceKind};
use crate::dtype::DType;
use crate::std::error::Result;
use std::collections::HashSet;
use std::sync::Arc;

/// CPU 参考路径适配：只管理主机设备，不依赖档案条目。
struct HostAdapter;

impl FrameworkAdapter for HostAdapter {
    fn framework(&self) -> Framework {
        Framework::Native
    }

    fn supports(&self, device: &DeviceId) -> bool {
        device.is_cpu()
    }

    fn native_handle(&self, _device: &DeviceId) -> Result<NativeHandle> {
        placeholder_handle()
    }

    fn capability(&self, _device: &DeviceId) -> Capability {
        Capability::default()
    }
}

/// 档案驱动的原生栈适配：归属与能力都从档案按设备查表派生。
struct ArchiveAdapter {
    framework: Framework,
    archive: Arc<DeviceArchive>,
}

impl ArchiveAdapter {
    fn entry(&self, device: &DeviceId) -> Option<&DeviceEntry> {
        self.archive.find(device)
    }
}

impl FrameworkAdapter for ArchiveAdapter {
    fn framework(&self) -> Framework {
        self.framework
    }

    fn supports(&self, device: &DeviceId) -> bool {
        self.entry(device)
            .map(|entry| {
                entry
                    .frameworks
                    .iter()
                    .any(|f| f == self.framework.as_str())
            })
            .unwrap_or(false)
    }

    fn native_handle(&self, _device: &DeviceId) -> Result<NativeHandle> {
        placeholder_handle()
    }

    fn capability(&self, device: &DeviceId) -> Capability {
        self.entry(device).map(entry_capability).unwrap_or_default()
    }
}

/// 骨架期占位句柄：P2 落地原生上下文 / 命令队列后由各栈适配器替换，返回前不解引用。
fn placeholder_handle() -> Result<NativeHandle> {
    Ok(NativeHandle { raw: 0 })
}

/// 从档案条目静态画像导出能力标志；运行时实测能力（线程数 / 共享内存）留 P2 探测校正。
fn entry_capability(entry: &DeviceEntry) -> Capability {
    let mut capability = Capability::default();
    for dtype in &entry.dtypes {
        match dtype {
            DType::F16 => capability.fp16 = true,
            DType::BF16 => capability.bf16 = true,
            DType::F8E4M3 | DType::F8E5M2 => capability.fp8 = true,
            DType::I8 | DType::QInt8 => capability.int8 = true,
            _ => {}
        }
    }
    capability.tensor_core = entry.accelerator.as_deref() == Some("tensor_core");
    capability
}

/// 某条栈是否随本编译启用：feature 只控制编译 / 链接，档案控制设备归属，两层正交。
fn compiled(framework: Framework) -> bool {
    match framework {
        Framework::Metal => cfg!(feature = "backend-metal"),
        Framework::Cuda => cfg!(feature = "backend-cuda"),
        Framework::OpenCl => cfg!(feature = "backend-opencl"),
        Framework::Sycl => cfg!(feature = "backend-sycl"),
        Framework::Vulkan => cfg!(feature = "backend-vulkan"),
        Framework::Rocm => cfg!(feature = "backend-rocm"),
        // 其余栈（cann / musa / coreml / neuware / …）真实接入属 P2，骨架期不编译占位适配。
        _ => false,
    }
}

/// 装配注册表：常驻 CPU 参考路径；遍历档案中出现的加速器栈，仅注册本机已编译对应 feature 的栈。
pub fn build_registry(archive: &Arc<DeviceArchive>) -> FrameworkRegistry {
    let mut registry = FrameworkRegistry::new();
    registry.register(Arc::new(HostAdapter));

    let mut seen = HashSet::new();
    for entry in &archive.devices {
        if entry.kind == DeviceKind::Cpu {
            continue;
        }
        for name in &entry.frameworks {
            let Some(framework) = Framework::from_name(name) else {
                continue;
            };
            if !compiled(framework) || !seen.insert(framework) {
                continue;
            }
            registry.register(Arc::new(ArchiveAdapter {
                framework,
                archive: archive.clone(),
            }));
        }
    }
    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;
    use crate::std::toml::parse;

    const SAMPLE: &str = r#"
[[devices]]
kind = "cpu"
vendor = "intel"
model = "Xeon"
frameworks = ["odnn"]
dtypes = ["f32"]
isas = ["avx2"]

[[devices]]
kind = "gpu"
vendor = "nvidia"
model = "T600"
frameworks = ["cuda"]
accelerator = "tensor_core"
dtypes = ["f32", "f16", "bf16", "i8"]
isas = ["vendor"]

[[devices]]
kind = "gpu"
vendor = "amd"
model = "RX7900"
frameworks = ["rocm"]
dtypes = ["f32", "f16"]
isas = ["vendor"]

[[devices]]
kind = "accelerator"
vendor = "hygon"
model = "DCU3"
frameworks = ["rocm"]
dtypes = ["f32", "f16"]
isas = ["vendor"]

[[devices]]
kind = "apu"
vendor = "mediatek"
model = "Dimensity"
frameworks = ["vulkan"]
dtypes = ["f32", "f16"]
isas = ["neon", "vendor"]
"#;

    fn archive() -> Result<Arc<DeviceArchive>> {
        let table = parse(SAMPLE)?;
        Ok(Arc::new(DeviceArchive::from_table(&table)?))
    }

    fn adapter(archive: &Arc<DeviceArchive>, framework: Framework) -> ArchiveAdapter {
        ArchiveAdapter {
            framework,
            archive: archive.clone(),
        }
    }

    crate::rstest!(host_adapter_matches_cpu_only, [] {
        let archive = archive().expect("sample archive valid");
        let registry = build_registry(&archive);
        let selected = registry.select(&DeviceId::cpu()).expect("cpu adapter");
        assert_eq!(selected.framework(), Framework::Native);
    });

    crate::rstest!(archive_adapter_supports_listed_vendor, [] {
        let archive = archive().expect("sample archive valid");
        let cuda = adapter(&archive, Framework::Cuda);
        let nvidia = DeviceId::gpu(Vendor::Nvidia, 0);
        assert!(cuda.supports(&nvidia));
        assert!(!cuda.supports(&DeviceId::gpu(Vendor::Amd, 0)));
        assert!(!cuda.supports(&DeviceId::cpu()));
    });

    crate::rstest!(rocm_adapter_covers_multiple_vendors, [] {
        let archive = archive().expect("sample archive valid");
        let rocm = adapter(&archive, Framework::Rocm);
        // 档案里 rocm 同时归属 amd GPU 与 hygon DCU3；归属由条目清单派生，不靠代码写死单厂商。
        assert!(rocm.supports(&DeviceId::gpu(Vendor::Amd, 0)));
        let hygon = DeviceId::new(
            DeviceKind::Accelerator,
            Vendor::from_name("hygon").expect("hygon vendor"),
            0,
        );
        assert!(rocm.supports(&hygon));
        assert!(!rocm.supports(&DeviceId::gpu(Vendor::Nvidia, 0)));
    });

    crate::rstest!(capability_derived_from_entry_profile, [] {
        let archive = archive().expect("sample archive valid");
        let cuda = adapter(&archive, Framework::Cuda);
        let capability = cuda.capability(&DeviceId::gpu(Vendor::Nvidia, 0));
        assert!(capability.fp16);
        assert!(capability.bf16);
        assert!(capability.int8);
        assert!(capability.tensor_core);

        let rocm = adapter(&archive, Framework::Rocm);
        let amd = rocm.capability(&DeviceId::gpu(Vendor::Amd, 0));
        assert!(amd.fp16);
        assert!(!amd.bf16);
        assert!(!amd.int8);
        assert!(!amd.tensor_core);
    });

    crate::rstest!(registry_respects_compile_gate, [] {
        let archive = archive().expect("sample archive valid");
        let registry = build_registry(&archive);
        // 注册结果与编译门控一致：启用 cuda 才为 nvidia 设备装 cuda 适配，未启用则回退空。
        let nvidia = DeviceId::gpu(Vendor::Nvidia, 0);
        let available = registry.frameworks_for(&nvidia);
        assert_eq!(available.contains(&Framework::Cuda), compiled(Framework::Cuda));
        // CPU 参考路径常驻，不受 feature 影响。
        assert!(registry.select(&DeviceId::cpu()).is_some());
    });
}
