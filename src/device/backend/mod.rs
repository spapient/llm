//! 多后端统一接入骨架。
//!
//! 每类原生栈由一份 [`AdapterDescriptor`] 声明「框架枚举 / 厂商归属 / 是否广谱兜底 /
//! 能力画像」，装配时统一构造成 [`NativeAdapter`] 装入 [`FrameworkRegistry`]。真实库探测、
//! 原生上下文 / 队列 / 缓冲句柄与 FFI 调用属 P2；此处只固定栈的编译位、归属与选择路径。
//!
//! 接入约定：
//! - 厂商原生栈（`backend-cuda` / `backend-metal` / `backend-rocm`）按厂商精确归属；
//! - 可移植栈（`backend-opencl` / `backend-sycl` / `backend-vulkan`）为广谱兜底，命中任意加速器；
//! - CPU 参考路径（`Framework::Native`）始终编译，不挂 feature。

use crate::device::framework::{
    Capability, Framework, FrameworkAdapter, FrameworkRegistry, NativeHandle,
};
use crate::device::{DeviceId, Vendor};
use crate::std::error::Result;
use std::sync::Arc;

/// 一类原生栈的静态装配描述：归属与能力在声明位固定，运行时只做选择。
#[derive(Clone, Debug)]
struct AdapterDescriptor {
    /// 对外框架枚举。
    framework: Framework,
    /// 精确归属厂商；广谱兜底时忽略。
    vendor: Vendor,
    /// CPU 参考路径：只匹配主机设备。
    host: bool,
    /// 可移植兜底：匹配任意非主机设备。
    broad: bool,
    /// 能力画像（精度 / 张量核 / 共享内存 / 线程上限）。
    capability: Capability,
}

/// 通用骨架适配：持有栈描述；原生资源在 P2 落地后替换为本栈具体实现。
struct NativeAdapter {
    desc: AdapterDescriptor,
}

impl NativeAdapter {
    fn new(desc: AdapterDescriptor) -> Self {
        Self { desc }
    }
}

impl FrameworkAdapter for NativeAdapter {
    fn framework(&self) -> Framework {
        self.desc.framework
    }

    fn supports(&self, device: &DeviceId) -> bool {
        let desc = &self.desc;
        if desc.host {
            return device.is_cpu();
        }
        if desc.broad {
            return !device.is_cpu();
        }
        device.vendor == desc.vendor
    }

    fn native_handle(&self, _device: &DeviceId) -> Result<NativeHandle> {
        // P2：懒初始化原生上下文 / 命令队列；骨架期返回零句柄占位，不解引用。
        Ok(NativeHandle { raw: 0 })
    }

    fn capability(&self, _device: &DeviceId) -> Capability {
        self.desc.capability
    }
}

/// 装配注册表：始终挂 CPU 参考路径；按编译启用的 feature 挂对应原生栈适配。
pub fn build_registry() -> FrameworkRegistry {
    let mut registry = FrameworkRegistry::new();
    for desc in providers() {
        registry.register(Arc::new(NativeAdapter::new(desc)));
    }
    registry
}

/// 当前编译集下的全部栈描述；未启用的栈整段不参与编译。
fn providers() -> Vec<AdapterDescriptor> {
    // `mut` 仅在对应 feature 启用、追加栈描述时需要；默认集下无追加。
    #[allow(unused_mut)]
    let mut list = vec![cpu_native()];

    #[cfg(feature = "backend-metal")]
    list.push(metal());
    #[cfg(feature = "backend-cuda")]
    list.push(cuda());
    #[cfg(feature = "backend-opencl")]
    list.push(opencl());
    #[cfg(feature = "backend-sycl")]
    list.push(sycl());
    #[cfg(feature = "backend-vulkan")]
    list.push(vulkan());
    #[cfg(feature = "backend-rocm")]
    list.push(rocm());

    list
}

fn cpu_native() -> AdapterDescriptor {
    AdapterDescriptor {
        framework: Framework::Native,
        vendor: Vendor::Generic(Box::from("generic")),
        host: true,
        broad: false,
        capability: Capability::default(),
    }
}

#[cfg(feature = "backend-metal")]
fn metal() -> AdapterDescriptor {
    AdapterDescriptor {
        framework: Framework::Metal,
        vendor: Vendor::Apple,
        host: false,
        broad: false,
        capability: Capability {
            fp16: true,
            int8: true,
            ..Capability::default()
        },
    }
}

#[cfg(feature = "backend-cuda")]
fn cuda() -> AdapterDescriptor {
    AdapterDescriptor {
        framework: Framework::Cuda,
        vendor: Vendor::Nvidia,
        host: false,
        broad: false,
        capability: Capability {
            fp16: true,
            bf16: true,
            int8: true,
            tensor_core: true,
            ..Capability::default()
        },
    }
}

#[cfg(feature = "backend-opencl")]
fn opencl() -> AdapterDescriptor {
    AdapterDescriptor {
        framework: Framework::OpenCl,
        vendor: Vendor::Generic(Box::from("generic")),
        host: false,
        broad: true,
        capability: Capability {
            int8: true,
            ..Capability::default()
        },
    }
}

#[cfg(feature = "backend-sycl")]
fn sycl() -> AdapterDescriptor {
    AdapterDescriptor {
        framework: Framework::Sycl,
        vendor: Vendor::Intel,
        host: false,
        broad: true,
        capability: Capability {
            fp16: true,
            int8: true,
            ..Capability::default()
        },
    }
}

#[cfg(feature = "backend-vulkan")]
fn vulkan() -> AdapterDescriptor {
    AdapterDescriptor {
        framework: Framework::Vulkan,
        vendor: Vendor::Generic(Box::from("generic")),
        host: false,
        broad: true,
        capability: Capability {
            int8: true,
            ..Capability::default()
        },
    }
}

#[cfg(feature = "backend-rocm")]
fn rocm() -> AdapterDescriptor {
    AdapterDescriptor {
        framework: Framework::Rocm,
        vendor: Vendor::Amd,
        host: false,
        broad: false,
        capability: Capability {
            fp16: true,
            int8: true,
            ..Capability::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(vendor: Vendor) -> DeviceId {
        DeviceId::gpu(vendor, 0)
    }

    fn adapter(framework: Framework, vendor: Vendor, broad: bool) -> NativeAdapter {
        NativeAdapter::new(AdapterDescriptor {
            framework,
            vendor,
            host: false,
            broad,
            capability: Capability::default(),
        })
    }

    crate::rstest!(cpu_native_matches_host_only, [] {
        let registry = build_registry();
        let adapter = registry.select(&DeviceId::cpu()).expect("cpu adapter");
        assert_eq!(adapter.framework(), Framework::Native);
    });

    crate::rstest!(cuda_descriptor_matches_nvidia_only, [] {
        let adapter = adapter(Framework::Cuda, Vendor::Nvidia, false);
        assert!(adapter.supports(&gpu(Vendor::Nvidia)));
        assert!(!adapter.supports(&gpu(Vendor::Apple)));
        assert!(!adapter.supports(&DeviceId::cpu()));
    });

    crate::rstest!(portable_stack_matches_any_accelerator, [] {
        let adapter = adapter(Framework::OpenCl, Vendor::Generic(Box::from("generic")), true);
        assert!(adapter.supports(&gpu(Vendor::Nvidia)));
        assert!(adapter.supports(&gpu(Vendor::Amd)));
        assert!(!adapter.supports(&DeviceId::cpu()));
    });

    crate::rstest!(rocm_matches_amd_only, [] {
        let adapter = adapter(Framework::Rocm, Vendor::Amd, false);
        assert!(adapter.supports(&gpu(Vendor::Amd)));
        assert!(!adapter.supports(&gpu(Vendor::Nvidia)));
    });

    crate::rstest!(metal_capability_flags, [] {
        let desc = AdapterDescriptor {
            framework: Framework::Metal,
            vendor: Vendor::Apple,
            host: false,
            broad: false,
            capability: Capability {
                fp16: true,
                int8: true,
                ..Capability::default()
            },
        };
        let adapter = NativeAdapter::new(desc);
        let device = gpu(Vendor::Apple);
        assert!(adapter.capability(&device).fp16);
        assert!(!adapter.capability(&device).tensor_core);
    });
}
