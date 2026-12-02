//! 驱动 / 资源层：原生库装载、上下文与句柄生命周期。
//!
//! 适配端口 [`crate::device::framework::FrameworkAdapter`] 回答「哪台设备走哪条栈」；本层回答
//! 「栈的原生上下文 / 句柄如何打开与持有」。真实 FFI 上下文、命令队列与设备内存属 P2；
//! 骨架期只提供端口契约与主机 CPU 参考实现，句柄沿用零值占位，不解引用。

use crate::device::framework::NativeHandle;
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
use crate::device::framework::{owned, Capability, Ownership, Ports};
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
use crate::device::hardware::{DetectedDevice, DeviceProbe};
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
use crate::device::registry::{DriverEntry, FirmwareEntry};
use crate::device::DeviceId;
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
use crate::device::{FirmwareInfo, FirmwareReport, Health};
use crate::std::error::{FrameError, Result};
use crate::storage::BufferId;
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
use std::sync::Arc;

/// 缓冲拷贝方向（ADR-S-004）：主机↔设备、设备↔设备。统一 `copy` 端口随 P2-3 激活池化
/// 接通批次落签名（host 指针 / 设备标识双形态）；既有 H2D / D2H 上下行经桥 `upload` /
/// `download` 槽，本枚举先登记方向口径。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyDirection {
    /// host → device。
    HostToDevice,
    /// device → host。
    DeviceToHost,
    /// device → device。
    DeviceToDevice,
}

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

    /// 显式关闭 / 释放设备上下文与队列；重复关闭幂等。未落地栈默认空实现，
    /// 真机后端在 S2 覆写为桥释放回调；关闭后再取句柄须回设备错误，不返回悬垂句柄。
    fn close(&self, _device: &DeviceId) -> Result<()> {
        Ok(())
    }

    /// 分配设备缓冲并回写后端缓冲标识；未落地栈回 `UnsupportedDevice`，不静默出数。
    /// 骨架期无生产调用方；真机栈在接通批次覆写为桥 `alloc` 原语。
    fn alloc_buffer(&self, device: &DeviceId, _bytes: usize, _align: usize) -> Result<BufferId> {
        Err(FrameError::UnsupportedDevice(device.to_string()))
    }

    /// 释放设备缓冲；未落地栈默认幂等空实现，重复释放不报错（对齐 `close` 口径）。
    fn free_buffer(&self, _device: &DeviceId, _buffer: BufferId) -> Result<()> {
        Ok(())
    }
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
        Ok(NativeHandle::NULL)
    }
}

/// 定长 `i8` C 字符串解码：截到首个 NUL，按 UTF-8 lossy 转 `String`；无 NUL 用满缓冲。
/// native 桥 / ROCm / Vulkan 枚举设备名共用同一口径，避免三处重复 NUL 截断 + 字节映射。
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
pub(crate) fn c_str(buf: &[i8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let bytes = buf[..end].iter().map(|&b| b as u8).collect::<Vec<_>>();
    String::from_utf8_lossy(&bytes).into_owned()
}

// ── 厂商绑定族执行器（自 vendor.rs 并入，零新增文件）─────────────────────────

// 配置驱动的厂商库内核执行器（多后端通用：Apple Metal/MPS、NVIDIA CUDA/cuBLAS …）。
//
// 不保留任何后端专属手写内核，亦无任何着色器语言（MSL / CUDA C++ / PTX / OpenCL C）。
// 接通方式完全由配置声明，按 `driver.binding` 分族分派到对应后端模块：
// - `Objc2Metal`（apple）：`driver.toml` 的 `library` 声明厂商框架动态库路径，执行器经
//   `libloading` 运行期 `dlopen` 装载（“从配置读 Lib”）；`registry.toml` 的 `mps` 字段声明
//   厂商预置内核类名，经 Objective-C 运行期 `AnyClass::get` + `msg_send` 调用 Apple 二进制内核。
// - `Cudarc`（cuda）：`registry.toml` 的 `cublas` 字段声明 cuBLAS 预置内核函数名，执行器经
//   `cudarc` 调用 NVIDIA 已编译优化的 GPU 内核（cuBLAS），主机侧只做缓冲上下行（纯 Rust FFI）。
//
// 主机侧只做缓冲上下行 + 命令编码，内核本体是厂商二进制。L3 探测 / 驱动 / 固件取真实设备属性。

// ── 通用 L3 套件：Probe / Driver / Firmware / ports 只写一次，六端复用 ─────────
// 各后端仅注入「上下文 + 枚举 / 句柄 / 能力实测 / 版本串」四个差异点。

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
pub(crate) struct VendorProbe<C> {
    pub(crate) context: fn() -> Option<Arc<C>>,
    pub(crate) enumerate: fn(&C) -> Vec<DetectedDevice>,
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
impl<C: Send + Sync + 'static> DeviceProbe for VendorProbe<C> {
    fn probe(&self) -> Result<Vec<DetectedDevice>> {
        let ctx = (self.context)().ok_or_else(|| FrameError::InvalidState("no device".into()))?;
        Ok((self.enumerate)(&ctx))
    }
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
pub(crate) struct VendorDriver<C> {
    pub(crate) ownership: Ownership,
    pub(crate) ctx: Option<Arc<C>>,
    pub(crate) handle: fn(&C) -> usize,
    destroy: Option<fn(&C) -> i32>,
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
impl<C: Send + Sync + 'static> NativeDriver for VendorDriver<C> {
    fn supports(&self, device: &DeviceId) -> bool {
        owned(&self.ownership, device) && self.ctx.is_some()
    }

    fn open(&self, device: &DeviceId) -> Result<()> {
        if self.supports(device) {
            Ok(())
        } else {
            Err(FrameError::UnsupportedDevice(device.to_string()))
        }
    }

    fn handle(&self, device: &DeviceId) -> Result<NativeHandle> {
        if !self.supports(device) {
            return Err(FrameError::UnsupportedDevice(device.to_string()));
        }
        let ctx = self.ctx.as_ref().expect("supports ensures ctx");
        Ok(NativeHandle {
            raw: (self.handle)(ctx),
        })
    }

    fn close(&self, device: &DeviceId) -> Result<()> {
        let Some(destroy) = self.destroy else {
            return Ok(());
        };
        let Some(ctx) = self.ctx.as_ref() else {
            return Err(FrameError::UnsupportedDevice(device.to_string()));
        };
        let rc = destroy(ctx);
        if rc != 0 {
            return Err(FrameError::InvalidState(format!("native destroy rc={rc}")));
        }
        Ok(())
    }
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
pub(crate) struct VendorFirmware<C> {
    pub(crate) ownership: Ownership,
    pub(crate) ctx: Option<Arc<C>>,
    pub(crate) version: String,
    pub(crate) measure: fn(&C, &Capability) -> Capability,
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
impl<C: Send + Sync + 'static> FirmwareReport for VendorFirmware<C> {
    fn info(&self, device: &DeviceId) -> Result<FirmwareInfo> {
        if !owned(&self.ownership, device) {
            return Err(FrameError::UnsupportedDevice(device.to_string()));
        }
        Ok(FirmwareInfo {
            driver_version: Some(self.version.clone()),
            firmware_version: None,
        })
    }

    fn health(&self, device: &DeviceId) -> Result<Health> {
        if owned(&self.ownership, device) && self.ctx.is_some() {
            Ok(Health::Healthy)
        } else {
            Err(FrameError::UnsupportedDevice(device.to_string()))
        }
    }

    fn measure_capability(&self, device: &DeviceId, fallback: &Capability) -> Capability {
        if !owned(&self.ownership, device) {
            return Capability::default();
        }
        match &self.ctx {
            Some(ctx) => (self.measure)(ctx, fallback),
            None => Capability::default(),
        }
    }
}

/// 端口装配：一处组装 Probe / Driver / Firmware。
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
#[allow(clippy::too_many_arguments)] // 端口工厂差异点注入，同 codec/engine 构造惯例
pub(crate) fn vendor_ports<C: Send + Sync + 'static>(
    ownership: &Ownership,
    ctx: Option<Arc<C>>,
    context: fn() -> Option<Arc<C>>,
    enumerate: fn(&C) -> Vec<DetectedDevice>,
    handle: fn(&C) -> usize,
    destroy: Option<fn(&C) -> i32>,
    version: String,
    measure: fn(&C, &Capability) -> Capability,
) -> Ports {
    Ports::new(
        Some(Arc::new(VendorProbe { context, enumerate })),
        Some(Arc::new(VendorDriver {
            ownership: ownership.clone(),
            ctx: ctx.clone(),
            handle,
            destroy,
        })),
        Some(Arc::new(VendorFirmware {
            ownership: ownership.clone(),
            ctx,
            version,
            measure,
        })),
    )
}

/// native 桥持久页锁定联动入口：host 存储释放前按区间注销（供 `Storage::drop` 调用）。
/// 门控与 `Storage::Drop` 一致覆盖七条栈；`rocm` 未接 native 桥注册表，体内为空操作。
#[cfg(any(
    feature = "metal",
    feature = "sycl",
    feature = "cuda",
    feature = "musa",
    feature = "opencl",
    feature = "vulkan",
    feature = "rocm"
))]
pub(crate) fn host_unregister(ptr: *mut u8, len: usize) {
    #[cfg(any(
        feature = "metal",
        feature = "sycl",
        feature = "cuda",
        feature = "musa",
        feature = "opencl",
        feature = "vulkan"
    ))]
    native::host_unregister(ptr, len);
    // rocm 未接 native 桥注册表：空操作桩，显式占用入参以免单 feature 编译未用变量告警。
    #[cfg(feature = "rocm")]
    let _ = (ptr, len);
}

/// 声明式 native 后端 L3 薄壳：上下文 / 枚举 / 端口全由通用引擎（`native`）驱动，
/// 仅绑定后端名、厂商与版本串，展开为可放进后端模块的一组条目。L4 标签映射与工厂
/// 见各端对 `native::vendor` 的一行委托。新增后端 = 调一次本宏 + 一行 L4 委托 + 一份
/// `<name>.toml` 配置，无需再写 L3 适配代码。调用处需 `use super::native::{self, handle,
/// measure, Ctx}` 与 `use super::*`（与原薄壳一致，故现有导入与测试不受影响）。
#[allow(unused_macros)] // 仅 metal/cuda/musa 展开；sycl/opencl 单独构建时未引用
macro_rules! native_l3 {
    (backend = $backend:literal, vendor = $vendor:literal, version = $version:literal) => {
        fn vendor_name(_name: &str) -> &'static str {
            $vendor
        }

        /// 进程级上下文（native 桥：`<backend>.toml` 内嵌源码）。
        pub(crate) fn context() -> Option<Arc<Ctx>> {
            native::ctx($backend)
        }

        /// 探测枚举：`llm_dev_count` + `llm_dev_name` 列本机该后端全部 GPU。
        fn enumerate(ctx: &Ctx) -> Vec<DetectedDevice> {
            native::enumerate(&ctx.bridge, vendor_name)
        }

        /// 端口工厂入口（`framework::ports_for` 按绑定族分派至此）。
        pub(crate) fn ports(
            driver: &DriverEntry,
            firmware: Option<&FirmwareEntry>,
            ownership: &Ownership,
        ) -> Ports {
            let _ = firmware;
            let ctx = context();
            let version = driver
                .version
                .clone()
                .unwrap_or_else(|| $version.to_string());
            vendor_ports(
                ownership,
                ctx,
                context,
                enumerate,
                handle,
                Some(destroy),
                version,
                measure,
            )
        }
    };
}

/// 声明式 native 后端 L4 薄壳：标签映射（`OnceLock` 缓存）与厂商内核工厂全由
/// `native::vendor` 通用引擎驱动，仅绑定后端名、registry 标签字段与工厂键前缀。
/// 与 `native_l3!` 组合即得完整后端；调用处需提供 `native`、`OnceLock`、`HashMap`、
/// `KernelStrategy`、`KernelEntry`、`DeviceId`、`DType`、`MemoryLayout`、`Arc`、`Kernel` 导入。
#[allow(unused_macros)] // 仅 metal/cuda/musa/sycl/opencl 展开；零后端构建时未引用
macro_rules! native_l4 {
    (backend = $backend:literal, field = $field:ident, prefix = $prefix:literal,
     factory = $factory:ident, map = $map:ident, cache = $CACHE:ident) => {
        /// 标签映射缓存：registry.toml 的 `<field>` 字段 → 算子名 → (厂商标签, 策略)。
        static $CACHE: OnceLock<HashMap<String, (String, KernelStrategy)>> = OnceLock::new();

        fn $map() -> &'static HashMap<String, (String, KernelStrategy)> {
            $CACHE.get_or_init(|| native::vendor::kernel_map(|e: &KernelEntry| e.$field.clone()))
        }

        /// 厂商内核工厂（`KernelFactoryFn` 契约）：`<prefix><算子名>` → native 通用工厂。
        pub fn $factory(
            name: &str,
            device: DeviceId,
            dtype: DType,
            layout: MemoryLayout,
        ) -> Option<Arc<dyn Kernel>> {
            native::vendor::factory($backend, name, device, dtype, layout, $prefix, $map())
        }
    };
}

#[cfg(any(
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
mod libload;

#[cfg(any(
    feature = "metal",
    feature = "sycl",
    feature = "cuda",
    feature = "musa",
    feature = "opencl",
    feature = "vulkan"
))]
mod native;

#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod metal;

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(feature = "musa")]
mod musa;

#[cfg(feature = "opencl")]
mod opencl;

#[cfg(feature = "rocm")]
mod rocm;

#[cfg(feature = "vulkan")]
mod vulkan;

#[cfg(feature = "sycl")]
mod sycl;

// ── 通用端口分派：按 `driver.binding` 分族落到对应后端模块 ─────────────────────────

#[cfg(any(
    all(feature = "metal", target_vendor = "apple"),
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
use crate::device::registry::DriverBinding;

/// 端口工厂总入口（`framework::ports_for` 对真实绑定族分派至此）；未落地族回退空端口。
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl",
    feature = "musa"
))]
pub(crate) fn ports(
    driver: &DriverEntry,
    firmware: Option<&FirmwareEntry>,
    ownership: &Ownership,
) -> Ports {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    if driver.binding == DriverBinding::Objc2Metal {
        return metal::ports(driver, firmware, ownership);
    }
    #[cfg(feature = "cuda")]
    if driver.binding == DriverBinding::Cudarc && driver.name == "cuda" {
        return cuda::ports(driver, firmware, ownership);
    }
    #[cfg(feature = "musa")]
    if driver.binding == DriverBinding::Libloading && driver.name == "musa" {
        return musa::ports(driver, firmware, ownership);
    }
    #[cfg(feature = "opencl")]
    if driver.binding == DriverBinding::Libloading && driver.name == "opencl" {
        return opencl::ports(driver, firmware, ownership);
    }
    // ROCm：仅有探测 / 驱动 / 上报三档骨架，L4 内核工厂未登记（见下方工厂导出清单），
    // 属显式未就绪占位，不是可跑内核的后端；真实 hipBLAS / 句柄绑定留 P2 接线。
    #[cfg(feature = "rocm")]
    if driver.binding == DriverBinding::Libloading && driver.name == "rocm" {
        return rocm::ports(driver, firmware, ownership);
    }
    #[cfg(feature = "vulkan")]
    if driver.binding == DriverBinding::Libloading && driver.name == "vulkan" {
        return vulkan::ports(driver, firmware, ownership);
    }
    #[cfg(feature = "sycl")]
    if driver.binding == DriverBinding::Libloading && driver.name == "sycl" {
        return sycl::ports(driver, firmware, ownership);
    }
    let _ = (driver, firmware, ownership);
    Ports::new(None, None, None)
}

#[cfg(feature = "cuda")]
pub use cuda::cuda_factory;
#[cfg(all(feature = "metal-mps", target_vendor = "apple"))]
pub use metal::metal_factory;
#[cfg(feature = "musa")]
pub use musa::musa_factory;
#[cfg(feature = "opencl")]
pub use opencl::opencl_factory;
#[cfg(feature = "sycl")]
pub use sycl::sycl_factory;
#[cfg(feature = "vulkan")]
pub use vulkan::vulkan_factory;
// ROCm 暂无 L4 内核工厂：骨架期不导出 `rocm_factory`，装配侧因此不为其登记参考以外的内核。

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Vendor;

    crate::rstest!(cpu_driver_bounds_to_reference, [] {
        let driver = CpuDriver;
        assert!(driver.supports(&DeviceId::cpu()));
        assert!(driver.open(&DeviceId::cpu()).is_ok());
        let handle = driver.handle(&DeviceId::cpu()).expect("cpu handle");
        assert_eq!(handle, NativeHandle::NULL);
        // 默认 close 端口幂等空实现：重复关闭不报错，不产生资源释放副作用。
        assert!(driver.close(&DeviceId::cpu()).is_ok());
        assert!(driver.close(&DeviceId::cpu()).is_ok());

        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        assert!(!driver.supports(&gpu));
        assert!(driver.open(&gpu).is_err());
        assert!(driver.handle(&gpu).is_err());
    });

    #[cfg(any(
        feature = "metal",
        feature = "cuda",
        feature = "opencl",
        feature = "rocm",
        feature = "vulkan",
        feature = "sycl",
        feature = "musa"
    ))]
    crate::rstest!(vendor_driver_close_invokes_destroy_or_degrades, [] {
        struct Stub;
        let dev = DeviceId::gpu(Vendor::new("nvidia"), 0);

        // 未注入 destroy：close 走默认幂等降级，返回 Ok。
        let none = VendorDriver {
            ownership: Ownership::default(),
            ctx: Some(Arc::new(Stub)),
            handle: |_| 0,
            destroy: None,
        };
        assert!(none.close(&dev).is_ok());

        // destroy 返回 0：回调成功，Ok。
        let ok = VendorDriver {
            ownership: Ownership::default(),
            ctx: Some(Arc::new(Stub)),
            handle: |_| 0,
            destroy: Some(|_| 0),
        };
        assert!(ok.close(&dev).is_ok());

        // destroy 返回非 0：回 InvalidState，不吞错误码。
        let err = VendorDriver {
            ownership: Ownership::default(),
            ctx: Some(Arc::new(Stub)),
            handle: |_| 0,
            destroy: Some(|_| 7),
        };
        assert!(err.close(&dev).is_err());

        // 注入了 destroy 但上下文缺失：回 UnsupportedDevice，不触达空 ctx。
        let orphan = VendorDriver::<Stub> {
            ownership: Ownership::default(),
            ctx: None,
            handle: |_: &Stub| 0,
            destroy: Some(|_: &Stub| 0),
        };
        assert!(orphan.close(&dev).is_err());
    });

    crate::rstest!(cpu_driver_buffer_port_defaults, [] {
        let driver = CpuDriver;
        let cpu = DeviceId::cpu();
        // 主机参考路径不经设备分配端口：默认 alloc 回 UnsupportedDevice，不静默出数。
        assert!(driver.alloc_buffer(&cpu, 1024, 64).is_err());
        // free 默认幂等空实现：重复释放不报错。
        assert!(driver.free_buffer(&cpu, 0).is_ok());
        assert!(driver.free_buffer(&cpu, 0).is_ok());
    });

    crate::rstest!(buffer_port_stub_overrides_alloc, [] {
        struct StubBuffer {
            next: BufferId,
        }
        impl NativeDriver for StubBuffer {
            fn supports(&self, _: &DeviceId) -> bool {
                true
            }
            fn open(&self, _: &DeviceId) -> Result<()> {
                Ok(())
            }
            fn handle(&self, _: &DeviceId) -> Result<NativeHandle> {
                Ok(NativeHandle::NULL)
            }
            fn alloc_buffer(
                &self,
                _: &DeviceId,
                _: usize,
                _: usize,
            ) -> Result<BufferId> {
                Ok(self.next)
            }
        }

        let dev = DeviceId::gpu(Vendor::new("nvidia"), 0);
        let stub = StubBuffer { next: 7 };
        assert_eq!(stub.alloc_buffer(&dev, 4096, 128).expect("stub alloc"), 7);
        // free 继承默认幂等实现，不覆写也不报错。
        assert!(stub.free_buffer(&dev, 7).is_ok());
    });

    crate::rstest!(copy_direction_registered, [] {
        assert_eq!(CopyDirection::HostToDevice, CopyDirection::HostToDevice);
        assert_ne!(CopyDirection::HostToDevice, CopyDirection::DeviceToHost);
        assert_ne!(CopyDirection::DeviceToHost, CopyDirection::DeviceToDevice);
        let copy = CopyDirection::DeviceToDevice;
        assert_eq!(copy, CopyDirection::DeviceToDevice);
    });
}
