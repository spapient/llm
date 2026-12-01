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
    feature = "sycl"
))]
use crate::device::framework::{owned, Capability};
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
use crate::device::framework::{Ownership, Ports};
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
use crate::device::hardware::{DetectedDevice, DeviceProbe};
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
use crate::device::registry::{DriverEntry, FirmwareEntry};
use crate::device::DeviceId;
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
use crate::device::{FirmwareInfo, FirmwareReport, Health};
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
use crate::std::error::FrameError;
use crate::std::error::Result;
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
use std::sync::Arc;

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
        Ok(NativeHandle::NULL)
    }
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
    feature = "sycl"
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
    feature = "sycl"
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
    feature = "sycl"
))]
pub(crate) struct VendorDriver<C> {
    pub(crate) ownership: Ownership,
    pub(crate) ctx: Option<Arc<C>>,
    pub(crate) handle: fn(&C) -> usize,
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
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
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
pub(crate) struct VendorFirmware<C> {
    pub(crate) ownership: Ownership,
    pub(crate) ctx: Option<Arc<C>>,
    pub(crate) version: &'static str,
    pub(crate) measure: fn(&C, &Capability) -> Capability,
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
impl<C: Send + Sync + 'static> FirmwareReport for VendorFirmware<C> {
    fn info(&self, device: &DeviceId) -> Result<FirmwareInfo> {
        if !owned(&self.ownership, device) {
            return Err(FrameError::UnsupportedDevice(device.to_string()));
        }
        Ok(FirmwareInfo {
            driver_version: Some(self.version.into()),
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
    feature = "sycl"
))]
pub(crate) fn vendor_ports<C: Send + Sync + 'static>(
    ownership: &Ownership,
    ctx: Option<Arc<C>>,
    context: fn() -> Option<Arc<C>>,
    enumerate: fn(&C) -> Vec<DetectedDevice>,
    handle: fn(&C) -> usize,
    version: &'static str,
    measure: fn(&C, &Capability) -> Capability,
) -> Ports {
    Ports::new(
        Some(Arc::new(VendorProbe { context, enumerate })),
        Some(Arc::new(VendorDriver {
            ownership: ownership.clone(),
            ctx: ctx.clone(),
            handle,
        })),
        Some(Arc::new(VendorFirmware {
            ownership: ownership.clone(),
            ctx,
            version,
            measure,
        })),
    )
}

// ── libloading 族通用装载器：opencl / rocm / vulkan / sycl 共用 ──────────────
//
// 四端都是「配置读 driver.toml → 按平台 dlopen → 读符号名」同一套动作；差异只在 ABI 与符号。
// 这里把「读档案 / 平台匹配 / 厂商归名 / 按名 dlopen」只写一次，各端模块只保留枚举 / 句柄 / 实测。

#[cfg(any(
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
mod libload {
    // 共享装载工具：各函数按 feature 组合被不同后端引用，允许部分未引用。
    #![allow(dead_code)]

    use super::*;
    use crate::device::registry::DriverArchive;
    use std::sync::OnceLock;

    pub(crate) fn platform_matches(p: &str) -> bool {
        match p {
            "macos" => cfg!(target_os = "macos"),
            "linux" => cfg!(target_os = "linux"),
            "windows" => cfg!(target_os = "windows"),
            "android" => cfg!(target_os = "android"),
            _ => false,
        }
    }

    /// 厂商字符串 → 规范厂商名（多后端共用的归名规则）。
    #[allow(dead_code)] // opencl 使用；rocm/vulkan/sycl 单独构建时可能未引用
    pub(crate) fn vendor_name(v: &str) -> &'static str {
        let lv = v.to_ascii_lowercase();
        if lv.contains("intel") {
            "intel"
        } else if lv.contains("nvidia") {
            "nvidia"
        } else if lv.contains("amd") || lv.contains("advanced micro") || lv.contains("hygon") {
            "amd"
        } else if lv.contains("apple") {
            "apple"
        } else if lv.contains("arm") || lv.contains("mali") {
            "arm"
        } else {
            "unknown"
        }
    }

    /// 配置事实源：`driver.toml` 全表（一次读取、进程级缓存）。
    static ARCHIVE: OnceLock<Option<DriverArchive>> = OnceLock::new();

    fn archive() -> Option<&'static DriverArchive> {
        ARCHIVE
            .get_or_init(|| {
                let paths = crate::meta::archive_paths();
                let table = crate::std::toml::load_table(
                    paths.driver.to_str().expect("driver archive path utf-8"),
                )
                .ok()?;
                DriverArchive::from_table(&table).ok()
            })
            .as_ref()
    }

    pub(crate) fn entry(name: &str) -> Option<&'static DriverEntry> {
        archive().and_then(|a| a.get(name))
    }

    /// 配置读 Lib：运行期 dlopen `driver.toml` 声明的当前平台库（调用方自行缓存）。
    pub(crate) fn library(name: &str) -> Option<libloading::Library> {
        let e = entry(name)?;
        let branch = e
            .library
            .iter()
            .find(|l| l.platform.as_deref().is_some_and(platform_matches))?;
        // SAFETY: 配置声明的系统运行库路径，dlopen 装载系统库。
        unsafe { libloading::Library::new(&branch.path) }.ok()
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod metal {
    use super::*;
    use crate::device::framework::CapabilityFlag;
    use crate::device::Vendor;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandQueue, MTLCopyAllDevices, MTLDevice, MTLGPUFamily};
    use std::sync::OnceLock;

    // ── 共享上下文（设备 + 命令队列）────────────────────────────────────────────

    /// 进程级 Metal 上下文：首块设备 + 命令队列。无设备时为 `None`。
    pub(crate) struct MetalContext {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        #[cfg_attr(not(feature = "metal-mps"), allow(dead_code))]
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    }

    impl MetalContext {
        fn new() -> Result<Self> {
            let devices = MTLCopyAllDevices();
            let device = devices
                .firstObject()
                .ok_or_else(|| FrameError::InvalidState("metal: no device".into()))?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| FrameError::InvalidState("metal: newCommandQueue failed".into()))?;
            Ok(Self { device, queue })
        }
    }

    static CONTEXT: OnceLock<Option<Arc<MetalContext>>> = OnceLock::new();

    /// 进程级上下文懒初始化；无 Metal 设备返回 `None`（端口 / 工厂据此降级，不伪接通）。
    pub(crate) fn context() -> Option<Arc<MetalContext>> {
        CONTEXT
            .get_or_init(|| MetalContext::new().ok().map(Arc::new))
            .clone()
    }

    // ── L3 端口：探测 / 驱动 / 固件 ─────────────────────────────────────────────

    /// 探测枚举：`MTLCopyAllDevices` 列本机全部 GPU，型号取设备名。
    fn enumerate(_ctx: &MetalContext) -> Vec<DetectedDevice> {
        let devices = MTLCopyAllDevices();
        (0..devices.count())
            .map(|i| {
                let dev = devices.objectAtIndex(i);
                DetectedDevice {
                    id: DeviceId::gpu(Vendor::new("apple"), i as u32),
                    model: Some(dev.name().to_string()),
                }
            })
            .collect()
    }

    /// 句柄取设备 `registryID`（真实非零）。
    fn handle(ctx: &MetalContext) -> usize {
        ctx.device.registryID() as usize
    }

    /// 实测 fp16（Apple GPU 全系支持），Apple9 起 bf16，余量回退档案。
    fn measure(ctx: &MetalContext, fallback: &Capability) -> Capability {
        let mut cap = fallback.with(CapabilityFlag::Fp16);
        if ctx.device.supportsFamily(MTLGPUFamily::Apple9) {
            cap = cap.with(CapabilityFlag::Bf16);
        }
        cap
    }

    /// 端口工厂入口（`framework::ports_for` 按 `Objc2Metal` 绑定族分派至此）。
    pub(crate) fn ports(
        driver: &DriverEntry,
        firmware: Option<&FirmwareEntry>,
        ownership: &Ownership,
    ) -> Ports {
        let _ = (driver, firmware);
        let ctx = context();
        vendor_ports(ownership, ctx, context, enumerate, handle, "Metal", measure)
    }

    // ── L4 厂商预置内核：配置读 Lib（dlopen）+ 配置读类名（AnyClass）─────────────────

    #[cfg(feature = "metal-mps")]
    mod mps {
        use super::{context, MetalContext};
        use crate::contract::{ExecutionContext, Kernel, OpKey, Operator};
        use crate::device::registry::{DriverArchive, KernelArchive};
        use crate::device::DeviceId;
        use crate::dtype::DType;
        use crate::prof::operator::{OpDef, OpKind};
        use crate::reference::host::{read_view, write_view};
        use crate::std::error::{FrameError, Result};
        use crate::std::shape::MemoryLayout;
        use crate::strategy::KernelStrategy;
        use crate::tensor::TensorView;
        use objc2::msg_send;
        use objc2::rc::Retained;
        use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
        use objc2_metal::{
            MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLDevice,
            MTLResourceOptions,
        };
        use std::collections::HashMap;
        use std::ffi::c_void;
        use std::ptr::NonNull;
        use std::sync::{Arc, OnceLock};

        /// `MPSDataTypeFloat32`（FloatBit 0x10000000 | 32）。
        const MPS_FLOAT32: u32 = 0x1000_0020;

        /// 按名查 Objective-C 类（配置声明的厂商内核类名 / MPS 矩阵类）。
        fn lookup_class(name: &str) -> Result<&'static AnyClass> {
            let cname = std::ffi::CString::new(name)
                .map_err(|_| FrameError::InvalidState(format!("invalid class name {name}")))?;
            AnyClass::get(&cname)
                .ok_or_else(|| FrameError::InvalidState(format!("MPS class {name} absent")))
        }

        /// 声明式内核档位：配置类名 → 编码模式（薄分派，非着色器）。
        #[derive(Clone, Copy)]
        enum MpsOp {
            MatMul,
            SoftMax,
        }

        impl MpsOp {
            fn from_class(class: &str) -> Option<Self> {
                match class {
                    "MPSMatrixMultiplication" => Some(Self::MatMul),
                    "MPSMatrixSoftMax" => Some(Self::SoftMax),
                    _ => None,
                }
            }
        }

        /// 配置事实源：算子规范名 → (厂商内核类名, 策略档位)，取自随仓 `registry.toml`。
        static MPS_MAP: OnceLock<HashMap<String, (String, KernelStrategy)>> = OnceLock::new();

        fn mps_map() -> &'static HashMap<String, (String, KernelStrategy)> {
            MPS_MAP.get_or_init(|| {
                let paths = crate::meta::archive_paths();
                let table = crate::std::toml::load_table(
                    paths
                        .registry
                        .to_str()
                        .expect("registry archive path utf-8"),
                )
                .expect("registry archive parses");
                let archive = KernelArchive::from_table(&table).expect("registry archive valid");
                archive
                    .kernels
                    .iter()
                    .filter_map(|entry| {
                        entry.mps.as_ref().map(|class| {
                            (
                                entry.kind.as_str().to_string(),
                                (class.clone(), entry.strategy),
                            )
                        })
                    })
                    .collect()
            })
        }

        /// 配置读 Lib：从 `driver.toml` metal 条目 `library` 的当前平台分支取框架路径，
        /// 运行期 `dlopen` 装载厂商框架（保持 `Library` 存活以维持类注册）。
        static MPS_LIB: OnceLock<Option<libloading::Library>> = OnceLock::new();

        fn mps_library() -> Option<&'static libloading::Library> {
            MPS_LIB
                .get_or_init(|| {
                    let paths = crate::meta::archive_paths();
                    let table = crate::std::toml::load_table(
                        paths.driver.to_str().expect("driver archive path utf-8"),
                    )
                    .ok()?;
                    let archive = DriverArchive::from_table(&table).ok()?;
                    let entry = archive.get("metal")?;
                    let branch = entry
                        .library
                        .iter()
                        .find(|l| l.platform.as_deref().is_some_and(platform_matches))?;
                    // SAFETY: 配置声明的系统框架路径，dlopen 装载系统库。
                    unsafe { libloading::Library::new(&branch.path) }.ok()
                })
                .as_ref()
        }

        fn platform_matches(platform: &str) -> bool {
            match platform {
                "macos" => cfg!(target_os = "macos"),
                "linux" => cfg!(target_os = "linux"),
                "windows" => cfg!(target_os = "windows"),
                "apple" => cfg!(target_vendor = "apple"),
                _ => false,
            }
        }

        /// 厂商预置内核：持上下文 + 配置类名 + 编码档位；前向经主机字节上下行 + 运行期调类。
        struct MpsKernel {
            def: OpDef,
            key: OpKey,
            ctx: Arc<MetalContext>,
            class: String,
            op: MpsOp,
            strategy: KernelStrategy,
        }

        fn f32_bytes(x: &[f32]) -> &[u8] {
            // SAFETY: f32 为 Pod。
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) }
        }

        fn arity_err(op: &str, expected: usize, actual: usize) -> FrameError {
            FrameError::InvalidState(format!(
                "metal {op}: expected {expected} inputs, got {actual}"
            ))
        }

        fn upload(
            ctx: &MetalContext,
            bytes: &[u8],
        ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
            let ptr = NonNull::new(bytes.as_ptr() as *mut c_void)
                .ok_or_else(|| FrameError::InvalidState("metal: null buffer ptr".into()))?;
            // SAFETY: ptr 指向有效内存，长度匹配；Shared 存储主机可读写。
            unsafe {
                ctx.device.newBufferWithBytes_length_options(
                    ptr,
                    bytes.len() as _,
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or_else(|| FrameError::InvalidState("metal: newBufferWithBytes failed".into()))
        }

        fn alloc(
            ctx: &MetalContext,
            len: usize,
        ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
            ctx.device
                .newBufferWithLength_options(len as _, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| FrameError::InvalidState("metal: newBufferWithLength failed".into()))
        }

        /// 按名查 `MPSMatrixDescriptor` / `MPSMatrix` 类，把缓冲包装为行主序 f32 矩阵。
        fn mps_matrix(
            buf: &ProtocolObject<dyn MTLBuffer>,
            rows: usize,
            cols: usize,
        ) -> Result<Retained<AnyObject>> {
            let desc_cls = lookup_class("MPSMatrixDescriptor")?;
            let mat_cls = lookup_class("MPSMatrix")?;
            // SAFETY: 描述符 / 矩阵类已由配置 dlopen 注册；维度 / 行距与缓冲布局一致，dataType=f32。
            unsafe {
                let desc: *mut AnyObject = msg_send![
                    desc_cls,
                    matrixDescriptorWithRows: rows,
                    columns: cols,
                    rowBytes: cols * 4,
                    dataType: MPS_FLOAT32
                ];
                let mat: *mut AnyObject = msg_send![mat_cls, alloc];
                let mat: *mut AnyObject = msg_send![mat, initWithBuffer: buf, descriptor: desc];
                Retained::from_raw(mat)
                    .ok_or_else(|| FrameError::InvalidState("MPSMatrix init failed".into()))
            }
        }

        fn submit(cmdbuf: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
            cmdbuf.commit();
            cmdbuf.waitUntilCompleted();
            if cmdbuf.status() == MTLCommandBufferStatus::Error {
                let msg = cmdbuf
                    .error()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown".into());
                return Err(FrameError::InvalidState(format!(
                    "metal: dispatch error: {msg}"
                )));
            }
            Ok(())
        }

        fn download(buf: &ProtocolObject<dyn MTLBuffer>, out: &mut [f32]) {
            // SAFETY: Shared 存储 contents 主机可读，派发已完成。
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf.contents().as_ptr() as *const f32,
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
        }

        impl MpsKernel {
            fn command_buffer(&self) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
                self.ctx
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| FrameError::InvalidState("metal: commandBuffer failed".into()))
            }

            /// 矩阵乘：配置类名（`MPSMatrixMultiplication`）→ C = A·B。
            fn run_matmul(
                &self,
                a: &[f32],
                b: &[f32],
                m: usize,
                k: usize,
                n: usize,
            ) -> Result<Vec<f32>> {
                if m * n == 0 {
                    return Ok(Vec::new());
                }
                let ab = upload(&self.ctx, f32_bytes(a))?;
                let bb = upload(&self.ctx, f32_bytes(b))?;
                let cb = alloc(&self.ctx, m * n * 4)?;
                let am = mps_matrix(&ab, m, k)?;
                let bm = mps_matrix(&bb, k, n)?;
                let cm = mps_matrix(&cb, m, n)?;
                let cls = lookup_class(&self.class)?;
                let cmdbuf = self.command_buffer()?;
                // SAFETY: 类已注册；设备 / 缓冲 / 矩阵在编码执行期存活，维度 m×k·k×n→m×n 一致。
                unsafe {
                    let kernel: *mut AnyObject = msg_send![cls, alloc];
                    let kernel: *mut AnyObject = msg_send![
                        kernel,
                        initWithDevice: &*self.ctx.device,
                        resultRows: m,
                        resultColumns: n,
                        interiorColumns: k
                    ];
                    let _: () = msg_send![
                        kernel,
                        encodeToCommandBuffer: &*cmdbuf,
                        leftMatrix: &*am,
                        rightMatrix: &*bm,
                        resultMatrix: &*cm
                    ];
                }
                submit(&cmdbuf)?;
                let mut out = vec![0f32; m * n];
                download(&cb, &mut out);
                Ok(out)
            }

            /// 行 softmax：配置类名（`MPSMatrixSoftMax`）→ 每行 cols 维归一。
            fn run_softmax(&self, x: &[f32], rows: usize, d: usize) -> Result<Vec<f32>> {
                if rows == 0 {
                    return Ok(Vec::new());
                }
                let xb = upload(&self.ctx, f32_bytes(x))?;
                let yb = alloc(&self.ctx, x.len() * 4)?;
                let xm = mps_matrix(&xb, rows, d)?;
                let ym = mps_matrix(&yb, rows, d)?;
                let cls = lookup_class(&self.class)?;
                let cmdbuf = self.command_buffer()?;
                // SAFETY: 类已注册；输入 / 输出矩阵缓冲存活，维度 rows×d 一致。
                unsafe {
                    let kernel: *mut AnyObject = msg_send![cls, alloc];
                    let kernel: *mut AnyObject =
                        msg_send![kernel, initWithDevice: &*self.ctx.device];
                    let _: () = msg_send![
                        kernel,
                        encodeToCommandBuffer: &*cmdbuf,
                        inputMatrix: &*xm,
                        resultMatrix: &*ym
                    ];
                }
                submit(&cmdbuf)?;
                let mut out = vec![0f32; x.len()];
                download(&yb, &mut out);
                Ok(out)
            }
        }

        impl Operator for MpsKernel {
            fn def(&self) -> &OpDef {
                &self.def
            }

            fn forward(
                &self,
                ctx: &dyn ExecutionContext,
                inputs: &[TensorView],
            ) -> Result<Vec<TensorView>> {
                let dev = ctx.device();
                let dt = inputs.first().map(TensorView::dtype).unwrap_or(DType::F32);
                if dt != DType::F32 {
                    return Err(FrameError::UnsupportedDtype(dt.as_str()));
                }
                match self.op {
                    MpsOp::MatMul => {
                        let [a, b] = inputs else {
                            return Err(arity_err("matmul", 2, inputs.len()));
                        };
                        let a = read_view::<f32>(a)?;
                        let b = read_view::<f32>(b)?;
                        if a.dims.len() != 2 || b.dims.len() != 2 {
                            return Err(FrameError::shape_mismatch(
                                &[2, 2],
                                &[a.dims.len(), b.dims.len()],
                            ));
                        }
                        let (m, k) = (a.dims[0], a.dims[1]);
                        let (k2, n) = (b.dims[0], b.dims[1]);
                        if k != k2 {
                            return Err(FrameError::shape_mismatch(&[k, n], &[k2, n]));
                        }
                        let out = self.run_matmul(&a.elems, &b.elems, m, k, n)?;
                        Ok(vec![write_view(&[m, n], &out, dev)?])
                    }
                    MpsOp::SoftMax => {
                        let [x] = inputs else {
                            return Err(arity_err("softmax", 1, inputs.len()));
                        };
                        let a = read_view::<f32>(x)?;
                        let d = *a
                            .dims
                            .last()
                            .ok_or_else(|| FrameError::shape_mismatch(&[1], &[]))?;
                        let rows = a.elems.len() / d;
                        let out = self.run_softmax(&a.elems, rows, d)?;
                        Ok(vec![write_view(&a.dims, &out, dev)?])
                    }
                }
            }
        }

        impl Kernel for MpsKernel {
            fn key(&self) -> OpKey {
                self.key.clone()
            }

            fn strategy(&self) -> KernelStrategy {
                self.strategy
            }
        }

        /// 厂商内核工厂（`KernelFactoryFn` 契约）：工厂键 `metal-<算子名>` → 配置声明的预置内核。
        /// 类名 / 策略由 `registry.toml` 的 `mps` 字段驱动；框架库由 `driver.toml` 的 `library`
        /// 驱动 dlopen。无设备 / 非 f32 / 未配置 / 框架装载失败返回 `None`（回退参考，不伪接通）。
        pub fn metal_factory(
            name: &str,
            device: DeviceId,
            dtype: DType,
            layout: MemoryLayout,
        ) -> Option<Arc<dyn Kernel>> {
            if dtype != DType::F32 {
                return None;
            }
            let op_name = name.strip_prefix("metal-")?.replace('-', "_");
            let (class, strategy) = mps_map().get(&op_name)?;
            let op = MpsOp::from_class(class)?;
            let ctx = context()?;
            mps_library()?;
            let kind = OpKind::from_name(&op_name);
            Some(Arc::new(MpsKernel {
                def: OpDef::new(kind.clone(), name),
                key: OpKey {
                    kind,
                    device,
                    dtype,
                    layout,
                },
                ctx,
                class: class.clone(),
                op,
                strategy: *strategy,
            }))
        }

        #[cfg(test)]
        mod tests {
            use super::*;
            use crate::contract::ExecutionContext;
            use crate::device::{FrameworkArchive, KernelEntry, Vendor};
            use crate::reference::host::{self, read_view};
            use crate::registry::Dispatcher;
            use crate::std::shape::MemoryLayout;

            fn ctx_or_skip() -> Arc<MetalContext> {
                context().expect("Apple Silicon 真机应有 Metal 设备")
            }

            fn gpu() -> DeviceId {
                DeviceId::gpu(Vendor::new("apple"), 0)
            }

            struct GpuCtx;
            impl ExecutionContext for GpuCtx {
                fn device(&self) -> DeviceId {
                    gpu()
                }
            }

            fn shipped_frameworks() -> FrameworkArchive {
                let paths = crate::meta::archive_paths();
                let table = crate::std::toml::load_table(paths.framework.to_str().expect("utf-8"))
                    .expect("framework archive parses");
                FrameworkArchive::from_table(&table).expect("framework archive valid")
            }

            fn mps_archive() -> KernelArchive {
                let entries: &[(&str, OpKind, KernelStrategy, &str)] = &[
                    (
                        "metal-matmul",
                        OpKind::Matmul,
                        KernelStrategy::Vendor,
                        "MPSMatrixMultiplication",
                    ),
                    (
                        "metal-softmax",
                        OpKind::Softmax,
                        KernelStrategy::Vectorized,
                        "MPSMatrixSoftMax",
                    ),
                ];
                KernelArchive {
                    kernels: entries
                        .iter()
                        .map(|(name, kind, strategy, mps)| KernelEntry {
                            name: (*name).to_string(),
                            kind: kind.clone(),
                            strategy: *strategy,
                            backend: "metal-mps".to_string(),
                            fallback: false,
                            dtypes: vec![DType::F32],
                            mps: Some((*mps).to_string()),
                            cublas: None,
                        })
                        .collect(),
                }
            }

            fn mps_dispatcher() -> Dispatcher {
                let mut dispatcher =
                    Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
                crate::reference::register_kernels(
                    &mut dispatcher,
                    &mps_archive(),
                    gpu(),
                    &shipped_frameworks(),
                    metal_factory,
                );
                dispatcher
            }

            fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
                write_view(dims, elems, gpu()).expect("view")
            }

            fn run_mps(dispatcher: &Dispatcher, kind: OpKind, inputs: &[TensorView]) -> Vec<f32> {
                let kernel = dispatcher
                    .select(kind, gpu(), DType::F32, MemoryLayout::RowMajor, inputs)
                    .expect("select metal mps kernel");
                let outs = kernel.forward(&GpuCtx, inputs).expect("forward");
                read_view::<f32>(&outs[0]).expect("read output").elems
            }

            fn assert_close(actual: &[f32], expected: &[f32]) {
                assert_eq!(actual.len(), expected.len(), "length mismatch");
                for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - e).abs() <= 1e-4 + 1e-4 * e.abs(),
                        "index {i}: metal {a} vs reference {e}"
                    );
                }
            }

            // 配置读 Lib：driver.toml 声明的框架路径成功 dlopen，MPS 类按名可查。
            crate::rstest!(metal_mps_library_loaded_from_config, [] {
                let _ = ctx_or_skip();
                assert!(mps_library().is_some(), "配置声明的 MPS 框架应装载成功");
                assert!(lookup_class("MPSMatrixMultiplication").is_ok());
                assert!(lookup_class("MPSMatrixSoftMax").is_ok());
            });

            // 矩阵乘：配置驱动厂商内核 vs 主机 oracle。
            crate::rstest!(metal_mps_matmul_matches_reference, [] {
                let _ = ctx_or_skip();
                let d = mps_dispatcher();
                let a = f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
                let b = f32_view(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
                let expected =
                    host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap())
                        .unwrap();
                let actual = run_mps(&d, OpKind::Matmul, &[a, b]);
                assert_close(&actual, &expected);
            });

            // 行 softmax：配置驱动厂商内核 vs 主机 oracle。
            crate::rstest!(metal_mps_softmax_matches_reference, [] {
                let _ = ctx_or_skip();
                let d = mps_dispatcher();
                let x = f32_view(&[2, 4], &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, 1.0]);
                let xv = read_view::<f32>(&x).unwrap();
                let expected = host::softmax(&xv).unwrap();
                let actual = run_mps(&d, OpKind::Softmax, std::slice::from_ref(&x));
                assert_close(&actual, &expected);
            });

            // 生产装配：MPS 精确键挂 gpu:apple:0，cpu 查询走参考兜底。
            crate::rstest!(metal_mps_production_assembly_wires_gpu_and_cpu, [] {
                let _ = ctx_or_skip();
                let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
                let d = crate::pipeline::assemble_dispatcher(&profile);
                let a = f32_view(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
                let b = f32_view(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
                let gpu_kernel = d
                    .select(
                        OpKind::Matmul,
                        gpu(),
                        DType::F32,
                        MemoryLayout::RowMajor,
                        &[a.clone(), b.clone()],
                    )
                    .expect("gpu select");
                assert_eq!(gpu_kernel.strategy(), KernelStrategy::Vendor);
                let cpu_kernel = d
                    .select(
                        OpKind::Matmul,
                        DeviceId::cpu(),
                        DType::F32,
                        MemoryLayout::RowMajor,
                        &[a, b],
                    )
                    .expect("cpu select");
                assert_eq!(cpu_kernel.strategy(), KernelStrategy::Reference);
            });

            // 配置事实源：mps 映射取自 registry.toml。
            crate::rstest!(metal_mps_map_is_config_driven, [] {
                let map = mps_map();
                assert_eq!(
                    map.get("matmul").map(|(c, _)| c.as_str()),
                    Some("MPSMatrixMultiplication")
                );
                assert_eq!(
                    map.get("softmax").map(|(c, _)| c.as_str()),
                    Some("MPSMatrixSoftMax")
                );
                assert!(!map.contains_key("add"));
            });
        }
    }

    #[cfg(feature = "metal-mps")]
    pub use mps::metal_factory;

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::device::framework::Capability;
        use crate::device::{DeviceKind, Health};

        fn ctx_or_skip() -> Arc<MetalContext> {
            context().expect("Apple Silicon 真机应有 Metal 设备")
        }

        fn gpu() -> DeviceId {
            DeviceId::gpu(Vendor::new("apple"), 0)
        }

        fn apple_ownership() -> Ownership {
            let mut ownership = Ownership::default();
            ownership
                .entry(DeviceKind::Gpu)
                .or_default()
                .insert(Box::from("apple"), Capability::default());
            ownership
        }

        crate::rstest!(metal_probe_enumerates_real_device, [] {
            let devices = VendorProbe { context, enumerate }.probe().expect("probe");
            assert!(!devices.is_empty(), "本机应枚举到 Metal 设备");
            assert_eq!(devices[0].id.vendor.as_str(), "apple");
            assert!(devices[0].model.as_deref().is_some_and(|m| !m.is_empty()));
        });

        crate::rstest!(metal_driver_real_handle, [] {
            let driver = VendorDriver {
                ownership: apple_ownership(),
                ctx: Some(ctx_or_skip()),
                handle,
            };
            assert!(driver.supports(&gpu()));
            let handle = driver.handle(&gpu()).expect("handle");
            assert_ne!(handle.raw, 0, "真实 registryID 非零");
            let nvidia = DeviceId::gpu(Vendor::new("nvidia"), 0);
            assert!(!driver.supports(&nvidia));
            assert!(driver.handle(&nvidia).is_err());
        });

        crate::rstest!(metal_firmware_reports_real, [] {
            let fw = VendorFirmware {
                ownership: apple_ownership(),
                ctx: Some(ctx_or_skip()),
                version: "Metal",
                measure,
            };
            let info = fw.info(&gpu()).expect("info");
            assert_eq!(info.driver_version.as_deref(), Some("Metal"));
            assert_eq!(fw.health(&gpu()).expect("health"), Health::Healthy);
            let cap = fw.measure_capability(&gpu(), &Capability::default());
            assert!(cap.supports(CapabilityFlag::Fp16));
        });
    }
}

// ── NVIDIA CUDA / cuBLAS 绑定族（cudarc，配置驱动厂商库内核）─────────────────────

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use crate::contract::{ExecutionContext, Kernel, OpKey, Operator};
    use crate::device::framework::CapabilityFlag;
    use crate::device::registry::KernelArchive;
    use crate::device::Vendor;
    use crate::dtype::DType;
    use crate::prof::operator::{OpDef, OpKind};
    use crate::reference::host::{read_view, write_view};
    use crate::std::shape::MemoryLayout;
    use crate::strategy::KernelStrategy;
    use crate::tensor::TensorView;
    use cudarc::driver::{CudaContext, CudaStream};
    use std::collections::HashMap;
    use std::sync::OnceLock;

    fn cuda_err(e: impl std::fmt::Display) -> FrameError {
        FrameError::InvalidState(format!("cuda: {e}"))
    }

    /// 进程级 CUDA 上下文：首块设备 + 独立流。无 NVIDIA 设备时为 `None`。
    pub(crate) struct CudaCtx {
        device: Arc<CudaContext>,
        stream: Arc<CudaStream>,
    }

    impl CudaCtx {
        fn new() -> Result<Self> {
            let device = CudaContext::new(0).map_err(cuda_err)?;
            let stream = device.new_stream().map_err(cuda_err)?;
            Ok(Self { device, stream })
        }
    }

    static CONTEXT: OnceLock<Option<Arc<CudaCtx>>> = OnceLock::new();

    /// 进程级上下文懒初始化；无 CUDA 设备返回 `None`（端口 / 工厂据此降级，不伪接通）。
    pub(crate) fn context() -> Option<Arc<CudaCtx>> {
        CONTEXT
            .get_or_init(|| CudaCtx::new().ok().map(Arc::new))
            .clone()
    }

    /// 探测枚举：`cuDeviceGetCount` 列本机全部 NVIDIA GPU，型号取设备名。
    fn enumerate(_ctx: &CudaCtx) -> Vec<DetectedDevice> {
        let count = CudaContext::device_count().unwrap_or(0).max(0) as usize;
        (0..count)
            .filter_map(|ordinal| {
                let dev = CudaContext::new(ordinal).ok()?;
                Some(DetectedDevice {
                    id: DeviceId::gpu(Vendor::new("nvidia"), ordinal as u32),
                    model: Some(dev.name().ok()?),
                })
            })
            .collect()
    }

    /// 句柄取设备序号 +1（真实非零）。
    fn handle(ctx: &CudaCtx) -> usize {
        ctx.device.ordinal() + 1
    }

    /// 实测 fp16（NVIDIA GPU 全系支持），余量回退档案。
    fn measure(_ctx: &CudaCtx, fallback: &Capability) -> Capability {
        fallback.with(CapabilityFlag::Fp16)
    }

    /// 端口工厂入口（`framework::ports_for` 按 `Cudarc` 绑定族分派至此）。
    pub(crate) fn ports(
        driver: &DriverEntry,
        firmware: Option<&FirmwareEntry>,
        ownership: &Ownership,
    ) -> Ports {
        let _ = (driver, firmware);
        let ctx = context();
        vendor_ports(ownership, ctx, context, enumerate, handle, "CUDA", measure)
    }

    // ── L4 厂商预置内核：配置读函数名（registry.cublas）→ cudarc 调 cuBLAS ──────────

    static CUBLAS_MAP: OnceLock<HashMap<String, (String, KernelStrategy)>> = OnceLock::new();

    /// 配置事实源：算子名 → (cuBLAS 函数名, 策略)，取自 `registry.toml` 的 `cublas` 字段。
    fn cublas_map() -> &'static HashMap<String, (String, KernelStrategy)> {
        CUBLAS_MAP.get_or_init(|| {
            let paths = crate::meta::archive_paths();
            let table = crate::std::toml::load_table(
                paths
                    .registry
                    .to_str()
                    .expect("registry archive path utf-8"),
            )
            .expect("registry archive parses");
            let archive = KernelArchive::from_table(&table).expect("registry archive valid");
            archive
                .kernels
                .iter()
                .filter_map(|entry| {
                    entry.cublas.as_ref().map(|func| {
                        (
                            entry.kind.as_str().to_string(),
                            (func.clone(), entry.strategy),
                        )
                    })
                })
                .collect()
        })
    }

    /// 厂商预置内核：持上下文 + 配置函数名；前向经主机缓冲上下行 + cudarc 调 cuBLAS。
    struct CudaKernel {
        def: OpDef,
        key: OpKey,
        ctx: Arc<CudaCtx>,
        func: String,
        strategy: KernelStrategy,
    }

    impl CudaKernel {
        /// 矩阵乘：配置函数名（`cublasSgemm`）→ C = A·B。行主序经列主序转置等价式落地。
        fn run_matmul(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Vec<f32>> {
            use cudarc::cublas::{sys::cublasOperation_t, CudaBlas, Gemm, GemmConfig};
            let stream = &self.ctx.stream;
            let blas = CudaBlas::new(stream.clone()).map_err(cuda_err)?;
            let a_dev = stream.clone_htod(a).map_err(cuda_err)?;
            let b_dev = stream.clone_htod(b).map_err(cuda_err)?;
            let mut c_dev = stream.alloc_zeros::<f32>(m * n).map_err(cuda_err)?;
            // cuBLAS 列主序：C_row(m×n)=A_row(m×k)·B_row(k×n) 等价于
            // C_col(n×m)=B_col(n×k)·A_col(k×m)，故 a=B、b=A、m/n 互换、lda=n/ldb=k/ldc=n。
            let cfg = GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_N,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: n as i32,
                n: m as i32,
                k: k as i32,
                alpha: 1.0,
                lda: n as i32,
                ldb: k as i32,
                beta: 0.0,
                ldc: n as i32,
            };
            // SAFETY: 维度 / 行距与缓冲布局一致，设备指针由 cudarc 校验生命周期。
            unsafe { blas.gemm(cfg, &b_dev, &a_dev, &mut c_dev) }.map_err(cuda_err)?;
            stream.synchronize().map_err(cuda_err)?;
            stream.clone_dtoh(&c_dev).map_err(cuda_err)
        }
    }

    impl Operator for CudaKernel {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            ctx: &dyn ExecutionContext,
            inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            let dev = ctx.device();
            let dt = inputs.first().map(TensorView::dtype).unwrap_or(DType::F32);
            if dt != DType::F32 {
                return Err(FrameError::UnsupportedDtype(dt.as_str()));
            }
            let [a, b] = inputs else {
                return Err(FrameError::InvalidState(format!(
                    "cuda {}: expected 2 inputs, got {}",
                    self.func,
                    inputs.len()
                )));
            };
            let a = read_view::<f32>(a)?;
            let b = read_view::<f32>(b)?;
            if a.dims.len() != 2 || b.dims.len() != 2 {
                return Err(FrameError::shape_mismatch(
                    &[2, 2],
                    &[a.dims.len(), b.dims.len()],
                ));
            }
            let (m, k) = (a.dims[0], a.dims[1]);
            let (k2, n) = (b.dims[0], b.dims[1]);
            if k != k2 {
                return Err(FrameError::shape_mismatch(&[k, n], &[k2, n]));
            }
            let out = self.run_matmul(&a.elems, &b.elems, m, k, n)?;
            Ok(vec![write_view(&[m, n], &out, dev)?])
        }
    }

    impl Kernel for CudaKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }

        fn strategy(&self) -> KernelStrategy {
            self.strategy
        }
    }

    /// 厂商内核工厂（`KernelFactoryFn` 契约）：工厂键 `cuda-<算子名>` → 配置声明的预置内核。
    /// 函数名 / 策略由 `registry.toml` 的 `cublas` 字段驱动。无设备 / 非 f32 / 未配置返回
    /// `None`（回退参考，不伪接通）。
    pub fn cuda_factory(
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
    ) -> Option<Arc<dyn Kernel>> {
        if dtype != DType::F32 {
            return None;
        }
        let op_name = name.strip_prefix("cuda-")?.replace('-', "_");
        let (func, strategy) = cublas_map().get(&op_name)?;
        // 当前仅接通 cuBLAS 单精度矩阵乘；其余函数名不伪接通。
        if func != "cublasSgemm" {
            return None;
        }
        let ctx = context()?;
        let kind = OpKind::from_name(&op_name);
        Some(Arc::new(CudaKernel {
            def: OpDef::new(kind.clone(), name),
            key: OpKey {
                kind,
                device,
                dtype,
                layout,
            },
            ctx,
            func: func.clone(),
            strategy: *strategy,
        }))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::contract::ExecutionContext;
        use crate::device::{FrameworkArchive, KernelEntry, Vendor};
        use crate::reference::host::{self, read_view};
        use crate::registry::Dispatcher;
        use crate::std::shape::MemoryLayout;

        fn gpu() -> DeviceId {
            DeviceId::gpu(Vendor::new("nvidia"), 0)
        }

        struct GpuCtx;
        impl ExecutionContext for GpuCtx {
            fn device(&self) -> DeviceId {
                gpu()
            }
        }

        fn shipped_frameworks() -> FrameworkArchive {
            let paths = crate::meta::archive_paths();
            let table = crate::std::toml::load_table(paths.framework.to_str().expect("utf-8"))
                .expect("framework archive parses");
            FrameworkArchive::from_table(&table).expect("framework archive valid")
        }

        fn cuda_archive() -> KernelArchive {
            KernelArchive {
                kernels: vec![KernelEntry {
                    name: "cuda-matmul".to_string(),
                    kind: OpKind::Matmul,
                    strategy: KernelStrategy::Vendor,
                    backend: "cuda".to_string(),
                    fallback: false,
                    dtypes: vec![DType::F32],
                    mps: None,
                    cublas: Some("cublasSgemm".to_string()),
                }],
            }
        }

        fn cuda_dispatcher() -> Dispatcher {
            let mut dispatcher =
                Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
            crate::reference::register_kernels(
                &mut dispatcher,
                &cuda_archive(),
                gpu(),
                &shipped_frameworks(),
                cuda_factory,
            );
            dispatcher
        }

        fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
            write_view(dims, elems, gpu()).expect("view")
        }

        fn run_cuda(dispatcher: &Dispatcher, kind: OpKind, inputs: &[TensorView]) -> Vec<f32> {
            let kernel = dispatcher
                .select(kind, gpu(), DType::F32, MemoryLayout::RowMajor, inputs)
                .expect("select cuda kernel");
            let outs = kernel.forward(&GpuCtx, inputs).expect("forward");
            read_view::<f32>(&outs[0]).expect("read output").elems
        }

        fn assert_close(actual: &[f32], expected: &[f32]) {
            assert_eq!(actual.len(), expected.len(), "length mismatch");
            for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-3 + 1e-3 * e.abs(),
                    "index {i}: cuda {a} vs reference {e}"
                );
            }
        }

        crate::rstest!(cuda_probe_enumerates_real_device, [] {
            if CudaContext::device_count().unwrap_or(0) <= 0 {
                return; // 无 NVIDIA 设备跳过
            }
            let devices = VendorProbe { context, enumerate }.probe().expect("probe");
            assert!(!devices.is_empty(), "本机应枚举到 CUDA 设备");
            assert_eq!(devices[0].id.vendor.as_str(), "nvidia");
            assert!(devices[0].model.as_deref().is_some_and(|m| !m.is_empty()));
        });

        crate::rstest!(cuda_driver_real_handle, [] {
            let Some(ctx) = context() else { return };
            let mut ownership = Ownership::default();
            ownership
                .entry(crate::device::DeviceKind::Gpu)
                .or_default()
                .insert(Box::from("nvidia"), Capability::default());
            let driver = VendorDriver {
                ownership,
                ctx: Some(ctx),
                handle,
            };
            assert!(driver.supports(&gpu()));
            assert_ne!(driver.handle(&gpu()).expect("handle").raw, 0);
            let apple = DeviceId::gpu(Vendor::new("apple"), 0);
            assert!(!driver.supports(&apple));
        });

        crate::rstest!(cuda_firmware_reports_real, [] {
            let Some(ctx) = context() else { return };
            let mut ownership = Ownership::default();
            ownership
                .entry(crate::device::DeviceKind::Gpu)
                .or_default()
                .insert(Box::from("nvidia"), Capability::default());
            let fw = VendorFirmware {
                ownership,
                ctx: Some(ctx),
                version: "CUDA",
                measure,
            };
            assert_eq!(fw.info(&gpu()).expect("info").driver_version.as_deref(), Some("CUDA"));
            assert_eq!(fw.health(&gpu()).expect("health"), Health::Healthy);
            assert!(fw.measure_capability(&gpu(), &Capability::default()).supports(CapabilityFlag::Fp16));
        });

        // 矩阵乘：配置驱动 cuBLAS 厂商内核 vs 主机 oracle。
        crate::rstest!(cuda_matmul_matches_reference, [] {
            if context().is_none() {
                return;
            }
            let d = cuda_dispatcher();
            let a = f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let b = f32_view(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
            let expected =
                host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap())
                    .unwrap();
            let actual = run_cuda(&d, OpKind::Matmul, &[a, b]);
            assert_close(&actual, &expected);
        });

        // 生产装配：cuBLAS 精确键挂 gpu:nvidia:0，cpu 查询走参考兜底。
        crate::rstest!(cuda_production_assembly_wires_gpu_and_cpu, [] {
            if context().is_none() {
                return;
            }
            let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
            let d = crate::pipeline::assemble_dispatcher(&profile);
            let a = f32_view(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
            let b = f32_view(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
            let gpu_kernel = d
                .select(OpKind::Matmul, gpu(), DType::F32, MemoryLayout::RowMajor, &[a.clone(), b.clone()])
                .expect("gpu select");
            assert_eq!(gpu_kernel.strategy(), KernelStrategy::Vendor);
            let cpu_kernel = d
                .select(OpKind::Matmul, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor, &[a, b])
                .expect("cpu select");
            assert_eq!(cpu_kernel.strategy(), KernelStrategy::Reference);
        });

        // 配置事实源：cublas 映射取自 registry.toml。
        crate::rstest!(cuda_map_is_config_driven, [] {
            let map = cublas_map();
            assert_eq!(map.get("matmul").map(|(f, _)| f.as_str()), Some("cublasSgemm"));
            assert!(!map.contains_key("softmax"));
        });
    }
}

// ── Intel / 通用 OpenCL 绑定族（libloading，配置读 Lib + 配置读符号名）─────────────
//
// L3 设备层经 OpenCL 运行库真实接通：dlopen driver.toml 声明的 OpenCL.dll / libOpenCL.so，
// 按配置符号名调 clGetPlatformIDs / clGetDeviceIDs / clGetDeviceInfo 枚举 GPU（含 Intel 核显）。
// L4 说明：Intel GPU 无 cuBLAS/MPS 那样的厂商预置内核 C ABI 库，零着色器前提下算子由 native
// 参考兜底（不伪接通）；如需 Intel GPU 算子加速须 OpenCL C 内核（着色器），不在配置驱动范围。

#[cfg(feature = "opencl")]
mod opencl {
    use super::libload::{entry, vendor_name};
    use super::*;
    use crate::device::Vendor;
    use std::ffi::c_void;
    use std::sync::OnceLock;

    // OpenCL C ABI（开放标准类型 / 常量，非着色器语言）。
    type ClPlatformId = *mut c_void;
    type ClDeviceId = *mut c_void;
    type ClInt = i32;
    type ClUint = u32;
    type ClDeviceType = u64;
    const CL_SUCCESS: ClInt = 0;
    const CL_DEVICE_TYPE_GPU: ClDeviceType = 1 << 2;
    const CL_DEVICE_NAME: u32 = 0x102B;
    const CL_DEVICE_VENDOR: u32 = 0x102C;

    type FnGetPlatformIDs = unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
    type FnGetDeviceIDs = unsafe extern "C" fn(
        ClPlatformId,
        ClDeviceType,
        ClUint,
        *mut ClDeviceId,
        *mut ClUint,
    ) -> ClInt;
    type FnGetDeviceInfo =
        unsafe extern "C" fn(ClDeviceId, u32, usize, *mut c_void, *mut usize) -> ClInt;

    /// 配置读 Lib：运行期 dlopen `driver.toml` 声明的当前平台 OpenCL 运行库。
    static LIB: OnceLock<Option<libloading::Library>> = OnceLock::new();

    fn library() -> Option<&'static libloading::Library> {
        LIB.get_or_init(|| super::libload::library("opencl"))
            .as_ref()
    }

    /// 进程级 OpenCL GPU 设备快照：(设备句柄, 型号, 厂商字符串)。
    pub(crate) struct OpenclCtx {
        devices: Vec<(ClDeviceId, String, String)>,
    }
    // SAFETY: OpenCL 设备句柄为进程内不透明指针，跨线程只读共享安全。
    unsafe impl Send for OpenclCtx {}
    unsafe impl Sync for OpenclCtx {}

    static CONTEXT: OnceLock<Option<Arc<OpenclCtx>>> = OnceLock::new();

    pub(crate) fn context() -> Option<Arc<OpenclCtx>> {
        CONTEXT
            .get_or_init(|| enumerate().map(|devices| Arc::new(OpenclCtx { devices })))
            .clone()
    }

    /// SAFETY: get_info 为合法 OpenCL 符号，dev 为枚举所得设备句柄；按两段式查询取字符串。
    unsafe fn device_string(
        get_info: &libloading::Symbol<FnGetDeviceInfo>,
        dev: ClDeviceId,
        param: u32,
    ) -> String {
        let mut size: usize = 0;
        if get_info(dev, param, 0, std::ptr::null_mut(), &mut size) != CL_SUCCESS || size == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        if get_info(dev, param, size, buf.as_mut_ptr() as *mut c_void, &mut size) != CL_SUCCESS {
            return String::new();
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn enumerate() -> Option<Vec<(ClDeviceId, String, String)>> {
        let lib = library()?;
        let e = entry("opencl")?;
        let platform_sym = e.driver_symbols.get("platform")?;
        let ids_sym = e.probe_symbols.get("ids")?;
        let info_sym = e.probe_symbols.get("info")?;
        // SAFETY: 符号名取自配置且为 OpenCL 标准 C ABI；缓冲长度由返回计数确定。
        unsafe {
            let get_platforms: libloading::Symbol<FnGetPlatformIDs> =
                lib.get(platform_sym.as_bytes()).ok()?;
            let get_devices: libloading::Symbol<FnGetDeviceIDs> =
                lib.get(ids_sym.as_bytes()).ok()?;
            let get_info: libloading::Symbol<FnGetDeviceInfo> =
                lib.get(info_sym.as_bytes()).ok()?;
            let mut np: ClUint = 0;
            if get_platforms(0, std::ptr::null_mut(), &mut np) != CL_SUCCESS || np == 0 {
                return None;
            }
            let mut platforms: Vec<ClPlatformId> = vec![std::ptr::null_mut(); np as usize];
            if get_platforms(np, platforms.as_mut_ptr(), &mut np) != CL_SUCCESS {
                return None;
            }
            let mut out = Vec::new();
            for platform in platforms {
                let mut nd: ClUint = 0;
                if get_devices(
                    platform,
                    CL_DEVICE_TYPE_GPU,
                    0,
                    std::ptr::null_mut(),
                    &mut nd,
                ) != CL_SUCCESS
                    || nd == 0
                {
                    continue;
                }
                let mut devices: Vec<ClDeviceId> = vec![std::ptr::null_mut(); nd as usize];
                if get_devices(
                    platform,
                    CL_DEVICE_TYPE_GPU,
                    nd,
                    devices.as_mut_ptr(),
                    &mut nd,
                ) != CL_SUCCESS
                {
                    continue;
                }
                for dev in devices {
                    let name = device_string(&get_info, dev, CL_DEVICE_NAME);
                    let vendor = device_string(&get_info, dev, CL_DEVICE_VENDOR);
                    out.push((dev, name, vendor));
                }
            }
            if out.is_empty() {
                None
            } else {
                Some(out)
            }
        }
    }

    /// 探测枚举：列出本机全部 GPU（含 Intel 核显），型号 / 厂商取设备信息。
    fn list_devices(ctx: &OpenclCtx) -> Vec<DetectedDevice> {
        ctx.devices
            .iter()
            .enumerate()
            .map(|(i, (_, name, vendor))| DetectedDevice {
                id: DeviceId::gpu(Vendor::new(vendor_name(vendor)), i as u32),
                model: Some(name.clone()),
            })
            .collect()
    }

    /// 句柄取真实设备指针（非零）。
    fn handle(ctx: &OpenclCtx) -> usize {
        ctx.devices
            .first()
            .map(|(d, _, _)| *d as usize)
            .unwrap_or(0)
    }

    /// 能力回退档案（不伪报 fp16）。
    fn measure(_ctx: &OpenclCtx, fallback: &Capability) -> Capability {
        *fallback
    }

    /// 端口工厂入口（`framework::ports_for` 按 `Libloading` 绑定族分派至此）。
    pub(crate) fn ports(
        driver: &DriverEntry,
        firmware: Option<&FirmwareEntry>,
        ownership: &Ownership,
    ) -> Ports {
        let _ = (driver, firmware);
        let ctx = context();
        vendor_ports(
            ownership,
            ctx,
            context,
            list_devices,
            handle,
            "OpenCL",
            measure,
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::device::DeviceKind;

        fn intel_ownership() -> Ownership {
            let mut ownership = Ownership::default();
            ownership
                .entry(DeviceKind::Gpu)
                .or_default()
                .insert(Box::from("intel"), Capability::default());
            ownership
        }

        fn intel_gpu() -> DeviceId {
            DeviceId::gpu(Vendor::new("intel"), 0)
        }

        // 配置读 Lib：driver.toml 声明的 OpenCL 运行库成功 dlopen。
        crate::rstest!(opencl_library_loaded_from_config, [] {
            if library().is_none() {
                return; // 无 OpenCL 运行库跳过
            }
            let e = entry("opencl").expect("opencl driver entry");
            assert_eq!(e.probe_symbols.get("ids").map(String::as_str), Some("clGetDeviceIDs"));
            assert_eq!(e.probe_symbols.get("info").map(String::as_str), Some("clGetDeviceInfo"));
            assert_eq!(e.driver_symbols.get("platform").map(String::as_str), Some("clGetPlatformIDs"));
        });

        crate::rstest!(opencl_probe_enumerates_gpu, [] {
            let Some(ctx) = context() else { return };
            assert!(!ctx.devices.is_empty(), "本机应枚举到 OpenCL GPU");
            let devices = VendorProbe { context, enumerate: list_devices }.probe().expect("probe");
            assert!(!devices.is_empty());
            assert!(devices.iter().any(|d| d.id.vendor.as_str() == "intel"), "应含 Intel 核显");
        });

        crate::rstest!(opencl_driver_real_handle, [] {
            let Some(ctx) = context() else { return };
            if !ctx.devices.iter().any(|(_, _, v)| vendor_name(v) == "intel") {
                return;
            }
            let driver = VendorDriver { ownership: intel_ownership(), ctx: Some(ctx), handle };
            assert!(driver.supports(&intel_gpu()));
            assert_ne!(driver.handle(&intel_gpu()).expect("handle").raw, 0);
            let nvidia = DeviceId::gpu(Vendor::new("nvidia"), 0);
            assert!(!driver.supports(&nvidia));
        });

        crate::rstest!(opencl_firmware_reports_real, [] {
            let Some(ctx) = context() else { return };
            if !ctx.devices.iter().any(|(_, _, v)| vendor_name(v) == "intel") {
                return;
            }
            let fw = VendorFirmware {
                ownership: intel_ownership(),
                ctx: Some(ctx),
                version: "OpenCL",
                measure,
            };
            assert_eq!(fw.info(&intel_gpu()).expect("info").driver_version.as_deref(), Some("OpenCL"));
            assert_eq!(fw.health(&intel_gpu()).expect("health"), Health::Healthy);
        });
    }
}

// ── AMD ROCm 绑定族（HIP C ABI，libloading 共用装载器）──────────────────────────
//
// 与 CUDA 同构：hipGetDeviceCount → 逐 ordinal hipGetDeviceName。win 无 AMD 设备，
// 本端「先配好、后验证」：枚举路径真实走 HIP C ABI，设备缺失时 context() 安全返回 None。
// L4 说明：rocBLAS 为 C ABI 可再接，但当前机器无 ROCm，暂不接算子（不伪接通）。

#[cfg(feature = "rocm")]
mod rocm {
    use super::libload::entry;
    use super::*;
    use crate::device::Vendor;
    use std::ffi::c_char;
    use std::sync::OnceLock;

    type HipError = i32;
    const HIP_SUCCESS: HipError = 0;

    type FnGetDeviceCount = unsafe extern "C" fn(*mut i32) -> HipError;
    type FnGetDeviceName = unsafe extern "C" fn(*mut c_char, i32, i32) -> HipError;

    /// 进程级 ROCm GPU 设备快照：型号列表（ordinal = 下标）。
    pub(crate) struct RocmCtx {
        names: Vec<String>,
    }
    // SAFETY: 纯字符串快照，跨线程只读共享安全。
    unsafe impl Send for RocmCtx {}
    unsafe impl Sync for RocmCtx {}

    static CONTEXT: OnceLock<Option<Arc<RocmCtx>>> = OnceLock::new();

    pub(crate) fn context() -> Option<Arc<RocmCtx>> {
        CONTEXT
            .get_or_init(|| enumerate().map(|names| Arc::new(RocmCtx { names })))
            .clone()
    }

    fn enumerate() -> Option<Vec<String>> {
        let lib = super::libload::library("rocm")?;
        let e = entry("rocm")?;
        let count_sym = e.probe_symbols.get("count")?;
        let name_sym = e.probe_symbols.get("name")?;
        // SAFETY: 符号名取自配置且为 HIP 标准 C ABI；名称缓冲长度固定 256。
        unsafe {
            let count: libloading::Symbol<FnGetDeviceCount> = lib.get(count_sym.as_bytes()).ok()?;
            let name: libloading::Symbol<FnGetDeviceName> = lib.get(name_sym.as_bytes()).ok()?;
            let mut n = 0i32;
            if count(&mut n) != HIP_SUCCESS || n <= 0 {
                return None;
            }
            let mut names = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut buf = [0i8; 256];
                if name(buf.as_mut_ptr(), buf.len() as i32, i) != HIP_SUCCESS {
                    continue;
                }
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let bytes = buf[..end].iter().map(|&b| b as u8).collect::<Vec<_>>();
                names.push(String::from_utf8_lossy(&bytes).into_owned());
            }
            (!names.is_empty()).then_some(names)
        }
    }

    fn list_devices(ctx: &RocmCtx) -> Vec<DetectedDevice> {
        ctx.names
            .iter()
            .enumerate()
            .map(|(i, name)| DetectedDevice {
                id: DeviceId::gpu(Vendor::new("amd"), i as u32),
                model: Some(name.clone()),
            })
            .collect()
    }

    /// 首设备 ordinal+1（与 CUDA 同口径）；无设备时 context 已为 None，不会命中。
    fn handle(ctx: &RocmCtx) -> usize {
        if ctx.names.is_empty() {
            0
        } else {
            1
        }
    }

    fn measure(_ctx: &RocmCtx, fallback: &Capability) -> Capability {
        *fallback
    }

    pub(crate) fn ports(
        driver: &DriverEntry,
        firmware: Option<&FirmwareEntry>,
        ownership: &Ownership,
    ) -> Ports {
        let _ = (driver, firmware);
        let ctx = context();
        vendor_ports(
            ownership,
            ctx,
            context,
            list_devices,
            handle,
            "ROCm",
            measure,
        )
    }
}

// ── Vulkan 绑定族（C ABI 枚举层，libloading 共用装载器）────────────────────────
//
// L3 设备层真实接通：vkCreateInstance → vkEnumeratePhysicalDevices →
// vkGetPhysicalDeviceProperties 取 vendorID + deviceName。L4 明确不接：Vulkan 生态
// 无 BLAS C ABI（必须手写 GLSL/SPIR-V 着色器），违背零手写着色器约束，故只做枚举。

#[cfg(feature = "vulkan")]
mod vulkan {
    use super::libload::entry;
    use super::*;
    use crate::device::Vendor;
    use std::ffi::{c_char, c_void};
    use std::sync::OnceLock;

    type VkResult = i32;
    const VK_SUCCESS: VkResult = 0;
    type VkInstance = *mut c_void;
    type VkPhysicalDevice = *mut c_void;

    const VK_STRUCTURE_TYPE_APPLICATION_INFO: i32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: i32 = 1;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: i32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: i32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    // 只读字段到 deviceName；_tail 吸收 limits/sparse（本层不读），保证不越界。
    #[repr(C)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: i32,
        device_name: [c_char; 256],
        _tail: [u8; 1024],
    }

    type FnCreateInstance = unsafe extern "C" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut VkInstance,
    ) -> VkResult;
    type FnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void) -> ();
    type FnEnumeratePhysicalDevices =
        unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
    type FnGetPhysicalDeviceProperties =
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties) -> ();

    /// 进程级 Vulkan GPU 设备快照：(vendorID, 型号)。句柄不跨 instance 存活，故只存元数据。
    pub(crate) struct VulkanCtx {
        devices: Vec<(u32, String)>,
    }
    // SAFETY: 纯元数据快照，跨线程只读共享安全。
    unsafe impl Send for VulkanCtx {}
    unsafe impl Sync for VulkanCtx {}

    static CONTEXT: OnceLock<Option<Arc<VulkanCtx>>> = OnceLock::new();

    pub(crate) fn context() -> Option<Arc<VulkanCtx>> {
        CONTEXT
            .get_or_init(|| enumerate().map(|devices| Arc::new(VulkanCtx { devices })))
            .clone()
    }

    fn vendor_of(id: u32) -> &'static str {
        match id {
            0x10DE => "nvidia",
            0x8086 => "intel",
            0x1002 => "amd",
            0x13B5 | 0x13B6 => "arm",
            0x106B => "apple",
            _ => "unknown",
        }
    }

    fn enumerate() -> Option<Vec<(u32, String)>> {
        let lib = super::libload::library("vulkan")?;
        let e = entry("vulkan")?;
        let instance_sym = e.driver_symbols.get("instance")?;
        let destroy_sym = e.driver_symbols.get("destroy")?;
        let ids_sym = e.probe_symbols.get("ids")?;
        let props_sym = e.probe_symbols.get("props")?;
        // SAFETY: 符号名取自配置且为 Vulkan 标准 C ABI；结构体按 Vulkan 头布局。
        unsafe {
            let create_instance: libloading::Symbol<FnCreateInstance> =
                lib.get(instance_sym.as_bytes()).ok()?;
            let destroy_instance: libloading::Symbol<FnDestroyInstance> =
                lib.get(destroy_sym.as_bytes()).ok()?;
            let enumerate_devs: libloading::Symbol<FnEnumeratePhysicalDevices> =
                lib.get(ids_sym.as_bytes()).ok()?;
            let get_props: libloading::Symbol<FnGetPhysicalDeviceProperties> =
                lib.get(props_sym.as_bytes()).ok()?;

            let app_info = VkApplicationInfo {
                s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                p_next: std::ptr::null(),
                p_application_name: c"llm2".as_ptr(),
                application_version: 0,
                p_engine_name: std::ptr::null(),
                engine_version: 0,
                api_version: 0,
            };
            let create_info = VkInstanceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                p_application_info: &app_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: std::ptr::null(),
            };

            let mut instance: VkInstance = std::ptr::null_mut();
            if create_instance(&create_info, std::ptr::null(), &mut instance) != VK_SUCCESS {
                return None;
            }
            let mut n = 0u32;
            if enumerate_devs(instance, &mut n, std::ptr::null_mut()) != VK_SUCCESS || n == 0 {
                destroy_instance(instance, std::ptr::null());
                return None;
            }
            let mut devs: Vec<VkPhysicalDevice> = vec![std::ptr::null_mut(); n as usize];
            if enumerate_devs(instance, &mut n, devs.as_mut_ptr()) != VK_SUCCESS {
                destroy_instance(instance, std::ptr::null());
                return None;
            }
            let mut out = Vec::with_capacity(n as usize);
            for dev in devs {
                let mut props =
                    std::mem::MaybeUninit::<VkPhysicalDeviceProperties>::zeroed().assume_init();
                get_props(dev, &mut props);
                let end = props
                    .device_name
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(props.device_name.len());
                let bytes = props.device_name[..end]
                    .iter()
                    .map(|&b| b as u8)
                    .collect::<Vec<_>>();
                out.push((
                    props.vendor_id,
                    String::from_utf8_lossy(&bytes).into_owned(),
                ));
            }
            destroy_instance(instance, std::ptr::null());
            (!out.is_empty()).then_some(out)
        }
    }

    fn list_devices(ctx: &VulkanCtx) -> Vec<DetectedDevice> {
        ctx.devices
            .iter()
            .enumerate()
            .map(|(i, (vid, name))| DetectedDevice {
                id: DeviceId::gpu(Vendor::new(vendor_of(*vid)), i as u32),
                model: Some(name.clone()),
            })
            .collect()
    }

    /// 枚举层无跨 instance 存活的设备句柄，占位非零；L4 未接，不暴露原生句柄。
    fn handle(ctx: &VulkanCtx) -> usize {
        if ctx.devices.is_empty() {
            0
        } else {
            1
        }
    }

    fn measure(_ctx: &VulkanCtx, fallback: &Capability) -> Capability {
        *fallback
    }

    pub(crate) fn ports(
        driver: &DriverEntry,
        firmware: Option<&FirmwareEntry>,
        ownership: &Ownership,
    ) -> Ports {
        let _ = (driver, firmware);
        let ctx = context();
        vendor_ports(
            ownership,
            ctx,
            context,
            list_devices,
            handle,
            "Vulkan",
            measure,
        )
    }
}

// ── SYCL 绑定族：读 SYCL.toml → 编译内嵌桥 → dlopen → L3 套件 ─────────────────
//
// 不写 build.rs / 不写独立 .cpp：本模块只提供「一个方法」`load()`——运行期读
// `.cargo/device/SYCL.toml`，取其内嵌 C++ 桥（原生 oneMKL SYCL，非 ggml），按
// `[build.<platform>]` 用 icpx / icx-cl 编译出 .so/.dll（按 source 哈希磁盘缓存），
// dlopen 后 dlsym `sycl_sgemm / sycl_device_count / sycl_device_name`。
// L3 经桥枚举设备并复用通用套件；L4 的 sgemm 函数指针保留为后续算子工厂接入点。

#[cfg(feature = "sycl")]
mod sycl {
    use super::libload::vendor_name;
    use super::*;
    use crate::device::Vendor;
    use crate::std::toml::{extract, extract_array, parse, Table};
    use std::ffi::c_char;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::OnceLock;

    type FnSgemm = unsafe extern "C" fn(
        i32,
        i32,
        i32,
        f32,
        *const f32,
        i32,
        *const f32,
        i32,
        f32,
        *mut f32,
        i32,
    ) -> i32;
    type FnDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
    type FnDeviceName = unsafe extern "C" fn(i32, *mut c_char, i32) -> i32;

    struct BuildCfg<'a> {
        compiler: &'a str,
        env: &'a str,
        flags: Vec<String>,
        libs: Vec<String>,
        output: String,
    }

    /// 编译产物缓存：source 哈希分目录，跨进程复用（源码变更即换目录重编）。
    struct Bridge {
        _lib: libloading::Library,
        #[allow(dead_code)] // L4 接入点：oneMKL sgemm，后续算子工厂复用
        sgemm: FnSgemm,
        device_count: FnDeviceCount,
        device_name: FnDeviceName,
    }
    // SAFETY: 进程内 dlopen 句柄 + 函数指针，只读共享安全。
    unsafe impl Send for Bridge {}
    unsafe impl Sync for Bridge {}

    static BRIDGE: OnceLock<Option<Arc<Bridge>>> = OnceLock::new();

    fn bridge() -> Option<Arc<Bridge>> {
        BRIDGE.get_or_init(|| load().map(Arc::new)).clone()
    }

    fn config_path() -> PathBuf {
        crate::meta::archive_paths()
            .driver
            .parent()
            .expect("driver archive has parent dir")
            .join("SYCL.toml")
    }

    fn build_cfg<'a>(table: &'a Table, platform: &str) -> Option<BuildCfg<'a>> {
        let builds = extract::<&Table>(table, "build")?;
        let b = extract::<&Table>(builds, platform)?;
        Some(BuildCfg {
            compiler: extract(b, "compiler")?,
            env: extract(b, "env").unwrap_or(""),
            flags: extract_array::<String>(b, "flags"),
            libs: extract_array::<String>(b, "libs"),
            output: extract(b, "output")?,
        })
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    fn compile(source: &str, cfg: &BuildCfg) -> Option<PathBuf> {
        let root = std::env::temp_dir().join("llm2-sycl");
        let cache = root.join(format!("{:016x}", fnv1a(source.as_bytes())));
        let artifact = cache.join(&cfg.output);
        if artifact.is_file() {
            return Some(artifact);
        }
        std::fs::create_dir_all(&cache).ok()?;
        let cpp = cache.join("bridge.cpp");
        std::fs::write(&cpp, source).ok()?;

        let windows = cfg!(target_os = "windows");
        let mut tokens: Vec<String> = vec![cfg.compiler.to_string()];
        tokens.extend(cfg.flags.iter().cloned());
        tokens.push(format!("\"{}\"", cpp.display()));
        if windows {
            tokens.push(format!("/Fe:\"{}\"", artifact.display()));
        } else {
            tokens.push("-o".to_string());
            tokens.push(format!("\"{}\"", artifact.display()));
        }
        for l in &cfg.libs {
            tokens.push(if windows { l.clone() } else { format!("-l{l}") });
        }
        let cmdline = tokens.join(" ");
        let full = if cfg.env.is_empty() {
            cmdline
        } else {
            format!("{} && {}", cfg.env, cmdline)
        };
        let status = if windows {
            Command::new("cmd")
                .arg("/C")
                .arg(&full)
                .current_dir(&cache)
                .status()
                .ok()?
        } else {
            Command::new("bash")
                .arg("-c")
                .arg(&full)
                .current_dir(&cache)
                .status()
                .ok()?
        };
        (status.success() && artifact.is_file()).then_some(artifact)
    }

    /// 「一个方法」：读 SYCL.toml → 编译 → dlopen → dlsym（进程级缓存）。
    fn load() -> Option<Bridge> {
        let text = std::fs::read_to_string(config_path()).ok()?;
        let table: Table = parse(&text).ok()?;
        let source: String = extract(&table, "source")?;
        let meta = extract::<&Table>(&table, "meta")?;
        let symbols: Vec<String> = extract_array(meta, "symbols");
        let sgemm_name = symbols.first()?;
        let count_name = symbols.get(1)?;
        let name_name = symbols.get(2)?;
        let cfg = if cfg!(target_os = "linux") {
            build_cfg(&table, "linux")?
        } else if cfg!(target_os = "windows") {
            build_cfg(&table, "windows")?
        } else {
            return None;
        };
        let artifact = compile(&source, &cfg)?;
        // SAFETY: 自编译的桥 .so/.dll，符号为本文件导出的 C ABI。
        unsafe {
            let lib = libloading::Library::new(&artifact).ok()?;
            let sgemm: FnSgemm = *lib.get(sgemm_name.as_bytes()).ok()?;
            let device_count: FnDeviceCount = *lib.get(count_name.as_bytes()).ok()?;
            let device_name: FnDeviceName = *lib.get(name_name.as_bytes()).ok()?;
            Some(Bridge {
                _lib: lib,
                sgemm,
                device_count,
                device_name,
            })
        }
    }

    /// 进程级 SYCL GPU 设备快照：型号列表（ordinal = 下标）。
    pub(crate) struct SyclCtx {
        names: Vec<String>,
    }
    // SAFETY: 纯字符串快照，跨线程只读共享安全。
    unsafe impl Send for SyclCtx {}
    unsafe impl Sync for SyclCtx {}

    static CONTEXT: OnceLock<Option<Arc<SyclCtx>>> = OnceLock::new();

    pub(crate) fn context() -> Option<Arc<SyclCtx>> {
        CONTEXT
            .get_or_init(|| enumerate().map(|names| Arc::new(SyclCtx { names })))
            .clone()
    }

    fn enumerate() -> Option<Vec<String>> {
        let b = bridge()?;
        let mut n = 0i32;
        // SAFETY: 桥符号为 C ABI，名称缓冲长度固定 256。
        unsafe {
            if (b.device_count)(&mut n) != 0 || n <= 0 {
                return None;
            }
            let mut names = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut buf = [0i8; 256];
                if (b.device_name)(i, buf.as_mut_ptr(), buf.len() as i32) != 0 {
                    continue;
                }
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let bytes = buf[..end].iter().map(|&b| b as u8).collect::<Vec<_>>();
                names.push(String::from_utf8_lossy(&bytes).into_owned());
            }
            (!names.is_empty()).then_some(names)
        }
    }

    fn list_devices(ctx: &SyclCtx) -> Vec<DetectedDevice> {
        ctx.names
            .iter()
            .enumerate()
            .map(|(i, name)| DetectedDevice {
                id: DeviceId::gpu(Vendor::new(vendor_name(name)), i as u32),
                model: Some(name.clone()),
            })
            .collect()
    }

    fn handle(ctx: &SyclCtx) -> usize {
        if ctx.names.is_empty() {
            0
        } else {
            1
        }
    }

    fn measure(_ctx: &SyclCtx, fallback: &Capability) -> Capability {
        *fallback
    }

    pub(crate) fn ports(
        driver: &DriverEntry,
        firmware: Option<&FirmwareEntry>,
        ownership: &Ownership,
    ) -> Ports {
        let _ = (driver, firmware);
        let ctx = context();
        vendor_ports(
            ownership,
            ctx,
            context,
            list_devices,
            handle,
            "SYCL",
            measure,
        )
    }
}

// ── 通用端口分派：按 `driver.binding` 分族落到对应后端模块 ─────────────────────────

#[cfg(any(
    all(feature = "metal", target_vendor = "apple"),
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
use crate::device::registry::DriverBinding;

/// 端口工厂总入口（`framework::ports_for` 对真实绑定族分派至此）；未落地族回退空端口。
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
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
    if driver.binding == DriverBinding::Cudarc {
        return cuda::ports(driver, firmware, ownership);
    }
    #[cfg(feature = "opencl")]
    if driver.binding == DriverBinding::Libloading && driver.name == "opencl" {
        return opencl::ports(driver, firmware, ownership);
    }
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

        let gpu = DeviceId::gpu(Vendor::new("nvidia"), 0);
        assert!(!driver.supports(&gpu));
        assert!(driver.open(&gpu).is_err());
        assert!(driver.handle(&gpu).is_err());
    });
}
