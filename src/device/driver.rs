//! 驱动 / 资源层：原生库装载、上下文与句柄生命周期。
//!
//! 适配端口 [`crate::device::framework::FrameworkAdapter`] 回答「哪台设备走哪条栈」；本层回答
//! 「栈的原生上下文 / 句柄如何打开与持有」。真实 FFI 上下文、命令队列与设备内存属 P2；
//! 骨架期只提供端口契约与主机 CPU 参考实现，句柄沿用零值占位，不解引用。

use crate::device::framework::NativeHandle;
crate::cfg_any_gpu! {

use crate::device::hardware::{DetectedDevice, DeviceProbe};
}
crate::cfg_any_gpu! {

use crate::device::registry::{DriverArchive, DriverEntry, FirmwareEntry};
}
crate::cfg_any_gpu! {

use crate::device::{FirmwareInfo, FirmwareReport, Health};
}
use crate::identity::DeviceId;
use crate::std::error::{FrameError, Result};
use crate::storage::BufferId;
crate::cfg_any_gpu! {

use crate::{
    capability::Capability,
    device::framework::{owned, Ownership, Ports},
};
}
crate::cfg_any_gpu! {

use std::sync::Arc;
}
crate::cfg_any_gpu! {

use std::sync::OnceLock;
}

/// 桥 C ABI 函数指针类型表：`[可见性] 类型名[<泛型>] = fn(参数) -> 返回` 每条展开为
/// `unsafe extern "C" fn` 别名（可见性可省略，默认模块私有），类型层的 `unsafe` 限定只在本宏出现一次；
/// 调用一律经 [`ffi`] 网关。
#[allow(unused_macros)] // 仅各栈 cfg_any_gpu 段与各栈 cfg(test) 电池使用
macro_rules! abi {
    ($($vis:vis $name:ident $(<$g:ident>)? = fn($($arg:ty),* $(,)?) -> $ret:ty;)*) => {
        $($vis type $name $(<$g>)? = unsafe extern "C" fn($($arg),*) -> $ret;)*
    };
}

/// FFI 调用单一网关：本文件所有桥 / 系统库调用只经此宏发生。
///
/// SAFETY 契约（调用方保证）：`$f` 为经 [`symbol`](native::symbol) 解引用的自编译桥或系统库 C ABI
/// 函数指针；实参按该符号的桥契约校验——设备 / 缓冲索引有效、主机缓冲长度与桥期望字节数一致、
/// 几何非负；桥内对索引与长度二次校验并以非 0 rc 报错，调用方经 `checked` 或显式判定 rc。
#[allow(unused_macros)] // 同上
macro_rules! ffi {
    ($f:expr $(, $arg:expr)* $(,)?) => {
        unsafe { ($f)($($arg),*) }
    };
}

crate::cfg_any_gpu! {
/// 驱动档案进程级缓存：装配期与探测期都按栈名回读事实，避免 fn 指针闭包无法捕获 entry。
static DRIVER_ARCHIVE: OnceLock<Option<DriverArchive>> = OnceLock::new();
}

crate::cfg_any_gpu! {

fn driver_archive() -> Option<&'static DriverArchive> {
    DRIVER_ARCHIVE
        .get_or_init(|| DriverArchive::load(crate::meta::archive_paths()).ok())
        .as_ref()
}
}

crate::cfg_any_gpu! {
/// 按栈名取驱动档案条目；档案缺失或未登记返回 `None`。
pub(crate) fn driver_entry(name: &str) -> Option<&'static DriverEntry> {
    driver_archive().and_then(|a| a.get(name))
}
}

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
    /// 默认实现按 [`Self::supports`] 门控：归属内占位成功，归属外回 `UnsupportedDevice`；
    /// 真机后端在接通批次覆写为上下文初始化回调。
    fn open(&self, device: &DeviceId) -> Result<()> {
        if self.supports(device) {
            Ok(())
        } else {
            Err(FrameError::unsupported(device))
        }
    }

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
        Err(FrameError::unsupported(device))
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

crate::cfg_any_gpu! {
/// 定长 `i8` C 字符串解码：截到首个 NUL，按 UTF-8 lossy 转 `String`；无 NUL 用满缓冲。
/// native 桥 / ROCm / Vulkan 枚举设备名共用同一口径，避免三处重复 NUL 截断 + 字节映射。
pub(crate) fn c_str(buf: &[i8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let bytes = buf[..end].iter().map(|&b| b as u8).collect::<Vec<_>>();
    String::from_utf8_lossy(&bytes).into_owned()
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

crate::cfg_any_gpu! {

pub(crate) struct VendorProbe<C> {
    pub(crate) context: fn() -> Option<Arc<C>>,
    pub(crate) enumerate: fn(&C) -> Vec<DetectedDevice>,
}
}

crate::cfg_any_gpu! {

impl<C: Send + Sync + 'static> DeviceProbe for VendorProbe<C> {
    fn probe(&self) -> Result<Vec<DetectedDevice>> {
        let ctx = (self.context)().ok_or_else(|| FrameError::InvalidState("no device".into()))?;
        Ok((self.enumerate)(&ctx))
    }
}
}

crate::cfg_any_gpu! {

pub(crate) struct VendorDriver<C> {
    pub(crate) ownership: Ownership,
    pub(crate) ctx: Option<Arc<C>>,
    pub(crate) handle: fn(&C) -> usize,
    destroy: Option<fn(&C) -> i32>,
}
}

crate::cfg_any_gpu! {

impl<C: Send + Sync + 'static> NativeDriver for VendorDriver<C> {
    fn supports(&self, device: &DeviceId) -> bool {
        owned(&self.ownership, device) && self.ctx.is_some()
    }

    fn handle(&self, device: &DeviceId) -> Result<NativeHandle> {
        if !self.supports(device) {
            return Err(FrameError::unsupported(device));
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
            return Err(FrameError::unsupported(device));
        };
        let rc = destroy(ctx);
        if rc != 0 {
            return Err(FrameError::InvalidState(format!("native destroy rc={rc}")));
        }
        Ok(())
    }
}
}

crate::cfg_any_gpu! {

pub(crate) struct VendorFirmware<C> {
    pub(crate) ownership: Ownership,
    pub(crate) ctx: Option<Arc<C>>,
    pub(crate) version: String,
    pub(crate) measure: fn(&C, &Capability) -> Capability,
}
}

crate::cfg_any_gpu! {

impl<C: Send + Sync + 'static> FirmwareReport for VendorFirmware<C> {
    fn info(&self, device: &DeviceId) -> Result<FirmwareInfo> {
        if !owned(&self.ownership, device) {
            return Err(FrameError::unsupported(device));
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
            Err(FrameError::unsupported(device))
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
}

crate::cfg_any_gpu! {
/// 端口装配：一处组装 Probe / Driver / Firmware。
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
}

/// libloading 族端口装配共用骨架：版本回读档案（缺失回退栈名），`destroy` 缺省 `None`；
/// 上下文 / 枚举 / 句柄 / 能力实测由各壳经 [`dl_ports!`] 注入。opencl/rocm/vulkan/sycl 复用，
/// 对齐 Burn `CubeBackend` 单类型多运行时：装配流程只写一次，差异点经形参注入。
#[cfg(any(
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
fn libloading_ports<C: Send + Sync + 'static>(
    driver: &DriverEntry,
    ownership: &Ownership,
    context: fn() -> Option<Arc<C>>,
    enumerate: fn(&C) -> Vec<DetectedDevice>,
    handle: fn(&C) -> usize,
    measure: fn(&C, &Capability) -> Capability,
) -> Ports {
    let ctx = context();
    let version = driver
        .version
        .clone()
        .unwrap_or_else(|| driver.name.clone());
    vendor_ports(
        ownership, ctx, context, enumerate, handle, None, version, measure,
    )
}

/// 声明式 libloading 端口工厂：一条调用展开 `ports` 包装，壳侧只给上下文 / 枚举 / 句柄 / 实测
/// 四个差异点；版本、`destroy=None`、固件占位由 [`libloading_ports`] 统一处理。
#[cfg(any(
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
#[allow(unused_macros)]
macro_rules! dl_ports {
    ($context:ident, $enumerate:ident, $handle:ident, $measure:expr) => {
        pub(crate) fn ports(
            driver: &DriverEntry,
            firmware: Option<&FirmwareEntry>,
            ownership: &Ownership,
        ) -> Ports {
            let _ = firmware;
            libloading_ports(driver, ownership, $context, $enumerate, $handle, $measure)
        }
    };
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
/// 仅绑定后端名；厂商标签、版本串均回读 `driver.toml` 档案事实，不再烤进代码。
/// L4 标签映射与工厂见各端对 `native::vendor` 的一行委托。新增后端 = 调一次本宏 + 一行
/// L4 委托 + 一份 `<name>.toml` 配置，无需再写 L3 适配代码。调用处需
/// `use super::native::{self, handle, measure, Ctx}` 与 `use super::*`（与原薄壳一致，
/// 故现有导入与测试不受影响）。
#[allow(unused_macros)] // 仅 metal/cuda/musa 展开；sycl/opencl 单独构建时未引用
macro_rules! native_l3 {
    (backend = $backend:literal) => {
        fn vendor_name(_name: &str) -> &'static str {
            super::driver_entry($backend)
                .and_then(|e| e.vendor.as_deref())
                .unwrap_or("unknown")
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
                .unwrap_or_else(|| driver.name.clone());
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
/// `native::vendor` 通用引擎驱动，仅绑定后端名与 registry 标签字段。与 `native_l3!` 组合即得
/// 完整后端；调用处需提供 `native`、`OnceLock`、`HashMap`、`KernelEntry`、`DeviceId`、`DType`、
/// `MemoryLayout`、`Arc`、`Kernel` 导入。
#[allow(unused_macros)] // 仅 metal/cuda/musa/sycl/opencl 展开；零后端构建时未引用
macro_rules! native_l4 {
    (backend = $backend:literal, field = $field:ident,
     factory = $factory:ident, map = $map:ident, cache = $CACHE:ident,
     devices = $devices:ident, list = $list:ident) => {
        /// 本栈全部显卡（桥枚举）：逐卡登记与跨卡分片的事实源；无本栈设备为空。
        pub fn $devices() -> Vec<DeviceId> {
            context()
                .map(|ctx| $list(&ctx))
                .unwrap_or_default()
                .into_iter()
                .map(|device| device.id)
                .collect()
        }
        /// 标签映射缓存：registry.toml 的 `<field>` 字段 → 内核名 → (算子族, 厂商标签, 策略)。
        static $CACHE: OnceLock<native::vendor::LabelMap> = OnceLock::new();

        fn $map() -> &'static native::vendor::LabelMap {
            $CACHE.get_or_init(|| native::vendor::kernel_map(|e: &KernelEntry| e.$field.clone()))
        }

        /// 厂商内核工厂（`KernelFactoryFn` 契约）：内核名直查本栈标签映射，交 native 通用工厂。
        pub fn $factory(
            name: &str,
            device: DeviceId,
            dtype: DType,
            layout: MemoryLayout,
        ) -> Option<Arc<dyn Kernel>> {
            native::vendor::factory($backend, name, device, dtype, layout, $map())
        }
    };
}

/// 驱动阶梯电池：枚举 / 句柄 / 固件三项在 metal / cuda / musa / sycl 四栈同体，差异只有标签、
/// 厂商与外厂商标签、上下文获取、固件版本串与实测能力档；各栈 `mod tests` 只传钩子。
/// `$ctx` 为 `Option<Arc<native::Ctx>>`（`None` 即无本栈设备跳过；传 `Some(ctx_or_skip())`
/// 则断言设备在位），`$caps` 列出固件实测须支持的能力位，`names` 显式保留原测试名。
#[cfg(all(
    test,
    any(
        feature = "cuda",
        feature = "musa",
        feature = "sycl",
        all(feature = "metal", target_vendor = "apple")
    )
))]
macro_rules! native_ladder {
    (
        label = $label:literal,
        vendor = $vendor:literal,
        foreign = $foreign:literal,
        ctx = $ctx:expr,
        device = $device:expr,
        version = $version:literal,
        caps = [$($cap:path),*],
        names = ($n_probe:ident, $n_handle:ident, $n_firmware:ident)
    ) => {
        // 枚举层：壳上下文在位时枚举物理设备，首块设备须为本栈厂商且带型号。
        crate::rstest!($n_probe, [] {
            if $ctx.is_none() {
                return; // 无本栈设备跳过
            }
            let devices = crate::device::driver::VendorProbe { context, enumerate }
                .probe()
                .expect("probe");
            assert!(!devices.is_empty(), concat!("本机应枚举到 ", $label, " 设备"));
            assert_eq!(devices[0].id.vendor.as_str(), $vendor);
            assert!(devices[0].model.as_deref().is_some_and(|m| !m.is_empty()));
        });

        // 句柄层：自有厂商设备取真实非零句柄；外厂商设备既不归属也取不到句柄。
        crate::rstest!($n_handle, [] {
            let Some(ctx) = $ctx else { return };
            let driver = crate::device::driver::VendorDriver {
                ownership: crate::device::driver::vendor_test::gpu_ownership($vendor),
                ctx: Some(ctx),
                handle,
                destroy: None,
            };
            let device = $device;
            assert!(driver.supports(&device));
            let raw = driver.handle(&device).expect("handle").raw;
            assert_ne!(raw, 0, concat!($label, " 真实句柄非零"));
            let foreign = crate::identity::DeviceId::gpu(crate::identity::Vendor::new($foreign), 0);
            assert!(!driver.supports(&foreign));
            assert!(driver.handle(&foreign).is_err());
        });

        // 固件层：版本串回读栈标签，健康度 Healthy，实测能力档逐位断言。
        crate::rstest!($n_firmware, [] {
            let Some(ctx) = $ctx else { return };
            let fw = crate::device::driver::VendorFirmware {
                ownership: crate::device::driver::vendor_test::gpu_ownership($vendor),
                ctx: Some(ctx),
                version: $version.to_string(),
                measure,
            };
            let info = fw.info(&$device).expect("info");
            assert_eq!(info.driver_version.as_deref(), Some($version));
            assert_eq!(fw.health(&$device).expect("health"), crate::device::Health::Healthy);
            $(
                let cap = fw.measure_capability(&$device, &crate::capability::Capability::default());
                assert!(cap.supports($cap));
            )*
        });
    };
}

/// 原生桥真机电池：缓冲回环 / 索引 GEMM / 配置事实源 / f32 矩阵乘 / fp16 矩阵乘 / 生产装配
/// 六项在 cuda / musa / opencl / vulkan / sycl / metal 六栈同体，差异只有栈名、设备获取、容差、
/// 形状档与预置符号；各栈 `mod tests` 只传钩子，不复制测试体。`$ctx` 为
/// `Option<Arc<native::Ctx>>`、`$device` 为 `Option<DeviceId>`（无设备即跳过），`$dispatcher`
/// 为按设备装配的 `Dispatcher` 构造器，`$gate` 为生产精确键的厂商门（`None` 不门控），
/// `names` 显式保留各栈原测试名（真机对拍命令与台账证据按名过滤）。
#[cfg(all(
    test,
    any(
        feature = "cuda",
        feature = "musa",
        feature = "opencl",
        feature = "vulkan",
        feature = "sycl",
        feature = "metal-mps"
    )
))]
macro_rules! native_battery {
    (
        label = $label:literal,
        ctx = $ctx:expr,
        device = $device:expr,
        dispatcher = $dispatcher:path,
        tol = $tol:expr,
        shapes = $shapes:expr,
        gen = ($gen_a:expr, $gen_b:expr),
        hgemm = [$(($m:expr, $k:expr, $n:expr)),+],
        map = $map:path,
        symbol = $symbol:literal,
        absent = $absent:literal,
        extra = [$(($xkey:literal, $xsym:literal)),*],
        gate = $gate:expr,
        names = ($n_map:ident, $n_buffer:ident, $n_idx:ident, $n_matmul:ident, $n_hgemm:ident, $n_assembly:ident)
    ) => {
        // 配置事实源：预置符号映射取自 registry.toml（键为内核名 `<backend>-<算子>`）。
        crate::rstest!($n_map, [] {
            let map = $map();
            let label = |op: &str| map.get(op).map(|(_, f, _)| f.as_str());
            assert_eq!(label(concat!($label, "-matmul")), Some($symbol));
            assert!(!map.contains_key(concat!($label, "-", $absent)));
            $(
                assert_eq!(label(concat!($label, "-", $xkey)), Some($xsym));
            )*
        });

        // 设备缓冲回环：alloc → upload(host) → download(host) 逐元素一致，末了 free。
        crate::rstest!($n_buffer, [] {
            let Some(ctx) = $ctx else { return };
            let b = &ctx.bridge;
            let alloc = b.alloc.expect("llm_alloc");
            let free = b.free.expect("llm_free");
            let upload = b.upload.expect("llm_upload");
            let download = b.download.expect("llm_download");
            let src: Vec<f32> = (0..16).map(|i| i as f32 * 0.25).collect();
            let bytes = src.len() * 4;
            let idx = ffi!(alloc, bytes, 0);
            assert!(idx >= 0, "device alloc failed");
            let mut back = vec![0f32; src.len()];
            let rc1 = ffi!(upload, idx, src.as_ptr() as *const u8, bytes);
            let rc2 = ffi!(download, idx, back.as_mut_ptr() as *mut u8, bytes);
            assert_eq!(rc1, 0);
            assert_eq!(rc2, 0);
            assert_eq!(back, src);
            let _ = ffi!(free, idx);
        });

        // 索引链路直测：输入 upload 到登记表缓冲，桥按索引完成 GEMM，结果 download 回 host 对账。
        crate::rstest!($n_idx, [] {
            use crate::device::driver::vendor_test as vt;
            let Some(ctx) = $ctx else { return };
            let Some(device) = $device else { return };
            let b = &ctx.bridge;
            let alloc = b.alloc.expect("llm_alloc");
            let free = b.free.expect("llm_free");
            let upload = b.upload.expect("llm_upload");
            let download = b.download.expect("llm_download");
            let gemm_idx = b.sgemm_idx.expect("llm_sgemm_idx");
            let (m, k, n) = (3usize, 4, 2);
            let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.3).sin()).collect();
            let bb: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.5).cos()).collect();
            let a_bytes = m * k * 4;
            let b_bytes = k * n * 4;
            let c_bytes = m * n * 4;
            let ai = ffi!(alloc, a_bytes, 0);
            let bi = ffi!(alloc, b_bytes, 0);
            let ci = ffi!(alloc, c_bytes, 0);
            assert!(ai >= 0 && bi >= 0 && ci >= 0);
            assert_eq!(ffi!(upload, ai, a.as_ptr() as *const u8, a_bytes), 0);
            assert_eq!(ffi!(upload, bi, bb.as_ptr() as *const u8, b_bytes), 0);
            let rc = ffi!(gemm_idx, m as i32, n as i32, k as i32, ai, bi, ci);
            assert_eq!(rc, 0, "indexed GEMM failed");
            let mut out = vec![0f32; m * n];
            assert_eq!(ffi!(download, ci, out.as_mut_ptr() as *mut u8, c_bytes), 0);
            for i in [ai, bi, ci] {
                let _ = ffi!(free, i);
            }
            let av = vt::view(device.clone(), &[m, k], &a);
            let bv = vt::view(device, &[k, n], &bb);
            let expected = crate::reference::host::matmul(
                &crate::reference::host::read_view::<f32>(&av).unwrap(),
                &crate::reference::host::read_view::<f32>(&bv).unwrap(),
            )
            .unwrap();
            vt::close(&out, &expected, $tol, $label);
        });

        // 矩阵乘：真机厂商内核 vs 主机 oracle，按形状档逐形对拍。
        crate::rstest!($n_matmul, [] {
            use crate::device::driver::vendor_test as vt;
            use crate::prof::operator::OpKind;
            use crate::shape::MemoryLayout;
            use crate::strategy::KernelStrategy;
            use crate::dtype::DType;
            let Some(device) = $device else { return };
            let d = $dispatcher(device.clone());
            for &(m, k, n) in $shapes {
                let a = vt::view(device.clone(), &[m, k], &(0..m * k).map($gen_a).collect::<Vec<_>>());
                let b = vt::view(device.clone(), &[k, n], &(0..k * n).map($gen_b).collect::<Vec<_>>());
                let expected = crate::reference::host::matmul(
                    &crate::reference::host::read_view::<f32>(&a).unwrap(),
                    &crate::reference::host::read_view::<f32>(&b).unwrap(),
                )
                .unwrap();
                let kernel = d
                    .select(
                        OpKind::Matmul,
                        device.clone(),
                        DType::F32,
                        MemoryLayout::RowMajor,
                        &[a.clone(), b.clone()],
                    )
                    .expect(concat!("select ", $label, " kernel"));
                assert_eq!(kernel.strategy(), KernelStrategy::Vendor);
                let outs = kernel
                    .forward(&crate::test::GpuCtx(device.clone()), &[a, b])
                    .expect("forward");
                let actual = crate::reference::host::read_view::<f32>(&outs[0])
                    .expect("read output")
                    .elems;
                vt::close(&actual, &expected, $tol, $label);
            }
        });

        // fp16 矩阵乘：桥 llm_hgemm vs 主机 f32 oracle（fp16 精度容差），按栈形状档逐形对拍。
        crate::rstest!($n_hgemm, [] {
            use crate::device::driver::vendor_test as vt;
            use crate::dtype::DType;
            use crate::dtype::float::{f16_to_f32, f32_to_f16};
            use crate::prof::operator::OpKind;
            use crate::shape::MemoryLayout;
            use crate::strategy::KernelStrategy;
            let Some(device) = $device else { return };
            let d = $dispatcher(device.clone());
            $(
            {
                let (m, k, n) = ($m, $k, $n);
                let a32: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.371).sin() * 0.8).collect();
                let b32: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.523).cos() * 0.7).collect();
                let ah: Vec<u16> = a32.iter().map(|&x| f32_to_f16(x)).collect();
                let bh: Vec<u16> = b32.iter().map(|&x| f32_to_f16(x)).collect();
                let a = crate::tensor::TensorView::contiguous(
                    crate::storage::Storage::from_host_u16(ah, device.clone()),
                    crate::shape::Shape::new(&[m, k]),
                )
                .expect("a view");
                let b = crate::tensor::TensorView::contiguous(
                    crate::storage::Storage::from_host_u16(bh, device.clone()),
                    crate::shape::Shape::new(&[k, n]),
                )
                .expect("b view");
                let af = vt::view(device.clone(), &[m, k], &a32);
                let bf = vt::view(device.clone(), &[k, n], &b32);
                let expected = crate::reference::host::matmul(
                    &crate::reference::host::read_view::<f32>(&af).unwrap(),
                    &crate::reference::host::read_view::<f32>(&bf).unwrap(),
                )
                .unwrap();
                let kernel = d
                    .select(
                        OpKind::Matmul,
                        device.clone(),
                        DType::F16,
                        MemoryLayout::RowMajor,
                        &[a.clone(), b.clone()],
                    )
                    .expect(concat!("select ", $label, " f16 kernel"));
                assert_eq!(kernel.strategy(), KernelStrategy::Vendor);
                let outs = kernel
                    .forward(&crate::test::GpuCtx(device.clone()), &[a, b])
                    .expect("forward");
                let bytes = outs[0].storage().host_bytes().expect("host output");
                let actual: Vec<f32> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect();
                assert_eq!(actual.len(), expected.len());
                for (i, (x, e)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (x - e).abs() <= 5e-2 * e.abs().max(1.0),
                        concat!("index {}: ", $label, " f16 {} vs reference {}"),
                        i,
                        x,
                        e
                    );
                }
            }
            )+
        });

        // 生产装配：真机 GPU 内核（vendor）与 CPU 回退（reference）同盘双跑，GPU 输出对账 oracle。
        crate::rstest!($n_assembly, [] {
            use crate::device::driver::vendor_test as vt;
            use crate::dtype::DType;
            use crate::identity::DeviceId;
            use crate::prof::operator::OpKind;
            use crate::shape::MemoryLayout;
            use crate::strategy::KernelStrategy;
            let Some(device) = $device else { return };
            let gate: Option<&str> = $gate;
            if gate.is_some_and(|vendor| device.vendor.as_str() != vendor) {
                return; // 生产精确键仅挂目标厂商，其余设备不校验
            }
            let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
            let d = crate::pipeline::assemble_dispatcher(&profile);
            let a = vt::view(device.clone(), &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
            let b = vt::view(device.clone(), &[2, 2], &[5.0, 6.0, 7.0, 8.0]);
            let gpu_kernel = d
                .select(
                    OpKind::Matmul,
                    device.clone(),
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
                    &[a.clone(), b.clone()],
                )
                .expect("cpu select");
            assert_eq!(cpu_kernel.strategy(), KernelStrategy::Reference);
            let expected = crate::reference::host::matmul(
                &crate::reference::host::read_view::<f32>(&a).unwrap(),
                &crate::reference::host::read_view::<f32>(&b).unwrap(),
            )
            .unwrap();
            let actual = crate::reference::host::read_view::<f32>(
                &gpu_kernel
                    .forward(&crate::test::GpuCtx(device), &[a.clone(), b.clone()])
                    .expect("gpu forward")[0],
            )
            .expect("read gpu out")
            .elems;
            vt::close(&actual, &expected, $tol, $label);
        });
    };
}

/// 进程内双卡与常驻权重对拍电池（[`vendor_test`] 共享实现；单卡机跳过双卡项）：
/// `names` 以「共享用例 = 本栈用例名」成对列出，逐对展开为一条回归用例。
#[cfg(any(feature = "cuda", feature = "musa"))]
#[allow(unused_macros)] // 仅各栈 cfg(test) 电池调用
/// `names` 段每项映射到 `vendor_test` 同名入口；`residents` 段直接以 `(f16, tp2, 形状表, 标签)`
/// 驱动常驻对拍骨架 `resident_parity_core`，免写薄包装。
macro_rules! native_parity {
    (
        vendor = $vendor:expr, archive = $archive:expr, tol = $tol:expr,
        names = ($($call:ident = $name:ident),* $(,)?)
        $(, residents = ($($rname:ident = ($f16:expr, $tp2:expr, $shapes:expr, $tag:literal)),* $(,)?))?
    ) => {
        $(
            crate::rstest!($name, [] {
                $crate::device::driver::vendor_test::$call($vendor, $archive, $tol);
            });
        )*
        $($(crate::rstest!($rname, [] {
            $crate::device::driver::vendor_test::resident_parity_core(
                $vendor, $archive, $tol, $f16, $tp2, &$shapes, $tag);
        });)*)?
    };
}

/// 栈级测试电池装配：预置内核档案 + 调度器夹具与三段电池（驱动阶梯 / 六栈同体 / 双卡常驻）
/// 按一份声明展开，各栈 `mod tests` 只传差异。`$field` 为预置内核槽位、`$symbol` 为该栈
/// GEMM 预置符号；`$ctx` 为 `Option<Arc<native::Ctx>>`（`None` 即无本栈设备跳过），
/// `$bdevice` 为电池设备 `Option<DeviceId>`；`battery` 段必备，`ladder` / `parity` 段按栈选配，
/// `caps` / `hgemm` 以 token 树原样透传下层宏。
#[cfg(all(
    test,
    any(
        feature = "cuda",
        feature = "musa",
        feature = "opencl",
        feature = "vulkan",
        feature = "sycl"
    )
))]
macro_rules! native_stack {
    (
        backend = $backend:literal, vendor = $vendor:literal, symbol = $symbol:literal,
        field = $field:ident, factory = $factory:ident, map = $map:ident,
        ctx = $ctx:expr, battery_device = $bdevice:expr,
        tol = $tol:expr, shapes = $shapes:expr, gen = ($gen_a:expr, $gen_b:expr),
        hgemm = $hgemm:tt, gate = $gate:expr,
        battery = ($n_map:ident, $n_buffer:ident, $n_idx:ident, $n_matmul:ident, $n_hgemm:ident, $n_assembly:ident)
        $(, ladder = {
            label = $version:literal, foreign = $foreign:literal, device = $device:expr,
            caps = $caps:tt, names = ($n_probe:ident, $n_handle:ident, $n_firmware:ident)
        })?
        $(, parity = (
            $p_tp:ident, $p_pipe:ident, $p_stress:ident,
            $p_res:ident, $p_hres:ident, $p_shard:ident, $p_shres:ident, $p_lin:ident, $p_mmq:ident,
            $p_fpm:ident, $p_lrg:ident, $p_swp:ident, $p_ndv:ident, $p_fwr:ident, $p_fmx:ident
        ))?
    ) => {
        fn archive() -> crate::device::KernelArchive {
            crate::device::driver::vendor_test::archive(
                $backend,
                concat!($backend, "-matmul"),
                vec![crate::dtype::DType::F32, crate::dtype::DType::F16],
                |e| e.$field = Some($symbol.to_string()),
            )
        }

        fn dispatcher(device: crate::identity::DeviceId) -> crate::registry::Dispatcher {
            crate::device::driver::vendor_test::dispatcher(&archive(), device, $factory)
        }

        native_battery! {
            label = $backend,
            ctx = $ctx, device = $bdevice,
            dispatcher = dispatcher, tol = $tol, shapes = $shapes,
            gen = ($gen_a, $gen_b),
            hgemm = $hgemm,
            map = $map, symbol = $symbol, absent = "softmax",
            extra = [],
            gate = $gate,
            names = ($n_map, $n_buffer, $n_idx, $n_matmul, $n_hgemm, $n_assembly)
        }

        $(
            native_ladder! {
                label = $version, vendor = $vendor, foreign = $foreign,
                ctx = $ctx, device = $device, version = $version,
                caps = $caps,
                names = ($n_probe, $n_handle, $n_firmware)
            }
        )?

        $(
            native_parity! {
                vendor = $vendor, archive = archive(), tol = $tol,
                names = (
                    tensor_parallel_two_cards = $p_tp,
                    pipeline_two_cards = $p_pipe,
                    parallel_stress_two_cards = $p_stress,
                    linear_resident_parity = $p_lin,
                    mmq_resident_parity = $p_mmq,
                    fp_resident_model_parity = $p_fpm,
                    fp_resident_large_parity = $p_lrg,
                    fp_resident_kernel_sweep = $p_swp,
                    fp_resident_device_chain_parity = $p_ndv,
                    fp_resident_forward_resident_parity = $p_fwr,
                    fp_resident_forward_mixed_parity = $p_fmx,
                ),
                // 常驻对拍四组合（W-4 常驻 / W-5 f16 / W-6 列并行）：f32 容差取 tol，f16 固定相对容差 5e-2
                //（hgemm 口径）；列并行项在本栈不足两张卡时跳过。
                residents = (
                    $p_res = (false, false, [(3, 5, 7), (1, 4096, 4096)], "resident"),
                    $p_hres = (true, false, [(3, 5, 7), (1, 4096, 4096)], "hgemm-resident"),
                    $p_shard = (false, true, [(3, 5, 7), (1, 4096, 4096), (16, 4096, 4096)], "sharded-resident"),
                    $p_shres = (true, true, [(3, 5, 7), (1, 4096, 4096)], "sharded-hgemm-resident"),
                )
            }
        )?
    };
}

/// libloading 族进程级上下文 holder：给 Ctx 类型与一次性装载表达式，展开 `OnceLock` 静态 +
/// `context()` 取值；四壳只写差异（如何 `load`），样板只此一份。Ctx 只持元数据（设备句柄以
/// `usize` 存放），`Send + Sync` 由编译器自动推导，不手写 `unsafe impl`。
#[cfg(any(
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
#[allow(unused_macros)]
macro_rules! dl_ctx {
    ($ctx:ident, $load:expr) => {
        static CONTEXT: std::sync::OnceLock<Option<std::sync::Arc<$ctx>>> =
            std::sync::OnceLock::new();

        pub(crate) fn context() -> Option<std::sync::Arc<$ctx>> {
            CONTEXT
                .get_or_init(|| ($load).map(std::sync::Arc::new))
                .clone()
        }
    };
}

/// libloading 枚举层不做运行时能力实测，能力画像原样回退框架兜底（不伪报 fp16 等）；
/// opencl / rocm / vulkan 三壳共用同一回退，sycl 经 bridge 实测不走此函数。
#[cfg(any(feature = "opencl", feature = "rocm", feature = "vulkan"))]
fn passthrough_measure<C>(_ctx: &C, fallback: &Capability) -> Capability {
    *fallback
}

/// 无真实句柄回传的占位：探测到设备返回稳定非零 1，否则 0。rocm / vulkan 共用。
#[cfg(any(feature = "rocm", feature = "vulkan"))]
fn placeholder_handle(count: usize) -> usize {
    if count == 0 {
        0
    } else {
        1
    }
}

#[cfg(any(
    feature = "opencl",
    feature = "rocm",
    feature = "vulkan",
    feature = "sycl"
))]
mod libload {
    // ── libloading 族通用装载器：opencl / rocm / vulkan / sycl 共用 ──────────────
    //
    // 四端都是「配置读 driver.toml → 按平台 dlopen → 读符号名」同一套动作；差异只在 ABI 与符号。
    // 这里把「读档案 / 平台匹配 / 厂商归名 / 按名 dlopen」只写一次，各端模块只保留枚举 / 句柄 / 实测。

    // 共享装载工具：各函数按 feature 组合被不同后端引用，允许部分未引用。
    #![allow(dead_code)]

    use super::*;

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

    pub(crate) fn entry(name: &str) -> Option<&'static DriverEntry> {
        super::driver_entry(name)
    }

    /// 配置读 Lib：运行期 dlopen `driver.toml` 声明的当前平台库（调用方自行缓存）。
    pub(crate) fn library(name: &str) -> Option<libloading::Library> {
        let e = entry(name)?;
        let branch = e
            .library
            .iter()
            .find(|l| l.platform.as_deref().is_some_and(platform_matches))?;
        // SAFETY: 配置声明的系统运行库路径，dlopen 装载系统库。
        ffi!(libloading::Library::new, &branch.path).ok()
    }
}

#[cfg(any(
    feature = "metal",
    feature = "sycl",
    feature = "cuda",
    feature = "musa",
    feature = "opencl",
    feature = "vulkan"
))]
pub(crate) mod native {
    // ── 原生桥通用引擎：配置内嵌源码 → 运行期编译 → dlopen → 统一 C ABI 契约 ──────
    //
    // Metal(MPS) / SYCL(oneMKL) 这类「厂商库没有 C ABI」的后端，把厂商调用写进各自
    // `<name>.toml` 的 `source`（ObjC++ / C++），运行期按 `[build.<platform>]` 用 clang /
    // icpx 编译出桥动态库，dlopen 后走**统一 C ABI 契约**。引擎只写一次，后端零专属加载码。
    //
    // 统一契约（每个桥按需导出，L3 必需 count/name，其余可选）：
    //   int                  llm_dev_count();
    //   int                  llm_dev_name(int idx, char* out, int cap);
    //   unsigned long long   llm_dev_handle(int idx);            // 可选，0=无
    //   int                  llm_dev_select(int idx);             // 可选，线程绑卡（进程内多卡），0=成功
    //   int                  llm_cap_flags(int idx);             // 可选，bit0=fp16 bit1=bf16
    //   int                  llm_sgemm(int m,int n,int k,        // 可选，C=A·B 行主序
    //                                  const float* a,const float* b,float* c);
    //   int                  llm_hgemm(int m,int n,int k,        // 可选，fp16（binary16 位模式）
    //                                  const uint16_t* a,const uint16_t* b,uint16_t* c);
    //   int                  llm_hgemm_idx(int m,int n,int k,    // 可选，fp16 设备索引（W-5）
    //                                  long long a,long long b,long long c);
    //   int                  llm_mmq(int family,int m,int n,int k,int bl,int bb, // 可选，量化矩阵乘
    //                                  const float* a,const unsigned char* w,float* c);
    //   int                  llm_mmq_idx(int family,int m,int n,int k,int bl,int bb, // 可选，量化矩阵乘设备索引
    //                                  long long a,long long w,long long c);   //（权重常驻）
    //   int                  llm_softmax(int rows,int d,         // 可选，行 softmax
    //                                    const float* x,float* y);
    //   int                  llm_host_unregister(void* p,size_t n); // 可选，持久 pin 释放联动
    //   long long           llm_alloc(size_t bytes,int dtype);    // 可选，分配设备缓冲，返回登记表索引，-1 失败
    //   int                  llm_free(long long index);           // 可选，释放登记表索引，未知项幂等返 -1
    //   int                  llm_upload(long long dst,const void* host,size_t bytes); // 可选，host→device
    //   int                  llm_download(long long src,void* host,size_t bytes);     // 可选，device→host
    //   int                  llm_destroy();                       // 可选，复位静态登记表缓存，幂等

    use super::*;
    use crate::alloc::cache::LazyCache;
    use crate::std::toml::{extract, extract_array, parse, Table};
    use std::ffi::{c_char, c_void};
    use std::path::PathBuf;
    use std::process::Command;

    // 桥符号类型（契约注释见模块头的 C ABI 说明）：FnDevSelect 线程绑卡（越界 -1 / 切换失败 -2）；
    // FnSgemmIdx / FnHgemmIdx 的 a/b/c 为登记表索引（i64）；FnMmq 族号为 codec 表序、w 为按块打包的
    // 行主序 [k,n] 权重；FnHostUnregister 注销桥内页锁定注册表；FnAlloc 按字节分配返回登记表索引；
    // FnGemm<T> 为按元素类型单态化的 GEMM 桥签名（f32 → sgemm / f16 → hgemm）。
    abi! {
        pub(crate) FnDevCount = fn() -> i32;
        pub(crate) FnDevName = fn(i32, *mut c_char, i32) -> i32;
        pub(crate) FnDevHandle = fn(i32) -> u64;
        pub(crate) FnDevSelect = fn(i32) -> i32;
        pub(crate) FnCapFlags = fn(i32) -> i32;
        pub(crate) FnSgemm = fn(i32, i32, i32, *const f32, *const f32, *mut f32) -> i32;
        pub(crate) FnSgemmIdx = fn(i32, i32, i32, i64, i64, i64) -> i32;
        pub(crate) FnHgemm = fn(i32, i32, i32, *const u16, *const u16, *mut u16) -> i32;
        pub(crate) FnHgemmIdx = fn(i32, i32, i32, i64, i64, i64) -> i32;
        pub(crate) FnMmq = fn(i32, i32, i32, i32, i32, i32, *const f32, *const u8, *mut f32) -> i32;
        pub(crate) FnMmqIdx = fn(i32, i32, i32, i32, i32, i32, i64, i64, i64) -> i32;
        pub(crate) FnSoftmax = fn(i32, i32, *const f32, *mut f32) -> i32;
        pub(crate) FnHostUnregister = fn(*mut c_void, usize) -> i32;
        pub(crate) FnDestroy = fn() -> i32;
        pub(crate) FnAlloc = fn(usize, i32) -> i64;
        pub(crate) FnFree = fn(i64) -> i32;
        pub(crate) FnUpload = fn(i64, *const u8, usize) -> i32;
        pub(crate) FnDownload = fn(i64, *mut u8, usize) -> i32;
        pub(crate) FnElemwise = fn(i32, i64, i64, i64, i64) -> i32;
        pub(crate) FnFill = fn(i64, f32, i64) -> i32;
        pub(crate) FnGemm<T> = fn(i32, i32, i32, *const T, *const T, *mut T) -> i32;
    }

    /// 能力位（与 `llm_cap_flags` 对应）。
    /// opencl 仅用 L4 契约，L3 能力实测走 libloading 族，故这些项可能未引用。
    #[allow(dead_code)]
    pub(crate) const CAP_FP16: i32 = 1;
    #[allow(dead_code)]
    pub(crate) const CAP_BF16: i32 = 2;

    /// 桥符号声明表：必选（req）缺失即整桥装载失败；可选（opt）缺失按 `None` 降级——仅部分栈导出
    /// 的算子 / 选卡 / 能力符号与 L5 缓冲原语（libloading 族为 None），新增桥符号只加一行。
    macro_rules! bridge_symbols {
        (req: [$($rf:ident : $rt:ident = $rn:literal),* $(,)?], opt: [$($of:ident : $ot:ident = $on:literal),* $(,)?]) => {
            /// 仅持 `Library` 与函数指针，`Send + Sync` 由编译器自动推导。
            pub(crate) struct Bridge {
                _lib: libloading::Library,
                $(pub $rf: $rt,)*
                $(#[allow(dead_code)] pub $of: Option<$ot>,)*
            }

            impl Bridge {
                /// 自编译桥装载：库句柄打开与符号解引用均经 [`ffi`] 网关，可选符号缺失按 `None` 降级。
                fn from_lib(lib: libloading::Library) -> Option<Self> {
                    $(let $rf: $rt = ffi!(symbol, &lib, $rn)?;)*
                    $(let $of: Option<$ot> = ffi!(symbol, &lib, $on);)*
                    Some(Self { $($rf,)* $($of,)* _lib: lib })
                }
            }
        };
    }

    bridge_symbols! {
        req: [
            count: FnDevCount = b"llm_dev_count\0",
            name: FnDevName = b"llm_dev_name\0",
        ],
        opt: [
            handle: FnDevHandle = b"llm_dev_handle\0",
            select: FnDevSelect = b"llm_dev_select\0",
            cap_flags: FnCapFlags = b"llm_cap_flags\0",
            sgemm: FnSgemm = b"llm_sgemm\0",
            sgemm_idx: FnSgemmIdx = b"llm_sgemm_idx\0",
            hgemm: FnHgemm = b"llm_hgemm\0",
            hgemm_idx: FnHgemmIdx = b"llm_hgemm_idx\0",
            softmax: FnSoftmax = b"llm_softmax\0",
            mmq: FnMmq = b"llm_mmq\0",
            mmq_idx: FnMmqIdx = b"llm_mmq_idx\0",
            host_unregister: FnHostUnregister = b"llm_host_unregister\0",
            destroy: FnDestroy = b"llm_destroy\0",
            alloc: FnAlloc = b"llm_alloc\0",
            free: FnFree = b"llm_free\0",
            upload: FnUpload = b"llm_upload\0",
            download: FnDownload = b"llm_download\0",
            elemwise: FnElemwise = b"llm_elemwise_f32\0",
            fill: FnFill = b"llm_fill_f32\0",
        ]
    }

    #[allow(dead_code)] // L3 枚举/句柄/能力实测仅 metal/cuda/sycl 使用，opencl 只用 L4 契约
    impl Bridge {
        /// 设备名（两段式：固定缓冲，失败给空串）。
        pub fn device_name(&self, idx: i32) -> String {
            let mut buf = [0i8; 256];
            if ffi!(self.name, idx, buf.as_mut_ptr(), buf.len() as i32) != 0 {
                return String::new();
            }
            c_str(&buf)
        }

        pub fn handle_of(&self, idx: i32) -> u64 {
            self.handle.map(|h| ffi!(h, idx)).unwrap_or(0)
        }

        /// 线程绑卡：无选卡符号的桥保持设备 0（单卡栈语义不变）。
        pub fn bind(&self, index: u32) {
            if let Some(select) = self.select {
                ffi!(select, index as i32);
            }
        }

        pub fn caps_of(&self, idx: i32) -> i32 {
            self.cap_flags.map(|f| ffi!(f, idx)).unwrap_or(0)
        }

        /// 设备计数（`llm_dev_count`）：枚举与各栈装载判定共用的单一入口。
        pub fn device_count(&self) -> i32 {
            ffi!(self.count)
        }

        /// 能力实测：`cap_flags` → fp16/bf16，余量回退档案；metal/cuda/musa/sycl 共用。
        pub fn measure(&self, fallback: &Capability) -> Capability {
            use crate::capability::CapabilityFlag;
            let mut cap = *fallback;
            let flags = self.caps_of(0);
            if flags & CAP_FP16 != 0 {
                cap = cap.with(CapabilityFlag::Fp16);
            }
            if flags & CAP_BF16 != 0 {
                cap = cap.with(CapabilityFlag::Bf16);
            }
            cap
        }
    }

    struct BuildCfg {
        compiler: String,
        env: String,
        flags: Vec<String>,
        libs: Vec<String>,
        output: String,
        #[allow(dead_code)] // 仅 windows 桥加载路径读取；linux/macos 段不参与
        runtime_dirs: Vec<String>,
    }

    fn spec_path(name: &str) -> PathBuf {
        crate::meta::archive_paths()
            .driver
            // 不变量：`driver` 由 `workspace_root()`（`CARGO_MANIFEST_DIR` 绝对路径）join 相对档案名得到，父目录即根目录分量，非空。
            .parent()
            .expect("driver archive has parent dir")
            .join(format!("{name}.toml"))
    }

    fn build_cfg(table: &Table, platform: &str) -> Option<BuildCfg> {
        let builds = extract::<&Table>(table, "build")?;
        let b = extract::<&Table>(builds, platform)?;
        Some(BuildCfg {
            compiler: extract(b, "compiler")?,
            env: extract::<String>(b, "env").unwrap_or_default(),
            flags: extract_array::<String>(b, "flags"),
            libs: extract_array::<String>(b, "libs"),
            output: extract(b, "output")?,
            runtime_dirs: extract_array::<String>(b, "runtime_dirs"),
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

    fn compile(name: &str, source: &str, cfg: &BuildCfg) -> Option<PathBuf> {
        let cache = std::env::temp_dir()
            .join("llm-native")
            .join(name)
            .join(format!("{:016x}", fnv1a(source.as_bytes())));
        let artifact = cache.join(&cfg.output);
        if artifact.is_file() {
            return Some(artifact);
        }
        std::fs::create_dir_all(&cache).ok()?;
        let ext = if cfg!(target_vendor = "apple") {
            "mm"
        } else {
            "cpp"
        };
        let src_name = format!("bridge.{ext}");
        std::fs::write(cache.join(&src_name), source).ok()?;

        let windows = cfg!(target_os = "windows");
        let mut tokens: Vec<String> = vec![cfg.compiler.clone()];
        tokens.extend(cfg.flags.iter().cloned());
        // 源文件用相对文件名（下方 current_dir 已切到 cache）：Windows 上把带引号的绝对源
        // 路径交给 nvcc/cl 会被二次拼接成「目录+绝对路径」而编译失败；产物仍用绝对路径。
        tokens.push(src_name);
        // 输出参数按编译器驱动风格区分：MSVC 驱动（cl / clang-cl / icx-cl）用 /Fe，
        // GNU/CUDA 驱动（nvcc / mcc / clang++ / g++）用 -o。/Fe 交给 nvcc 会被误当输入文件。
        let msvc_style = {
            let c = cfg.compiler.to_lowercase();
            c == "cl" || c.ends_with("-cl") || c.contains("clang-cl")
        };
        // 输出同样用相对文件名（current_dir=cache）：Windows 上绝对路径经 nvcc 传给 linker
        // 时引号会被转义成反斜杠（LNK1104）。artifact 仍按绝对路径返回与存在性检查。
        if windows && msvc_style {
            tokens.push(format!("/Fe:{}", cfg.output));
        } else {
            tokens.push("-o".to_string());
            tokens.push(cfg.output.clone());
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
        let mut cmd = if windows {
            // env 链（如 `call "D:\...\vcvars64.bat" && call "...setvars.bat"`）含引号时，
            // 直接作为 cmd /C 参数会被 cmd 的引号剥离规则改写（`\Microsoft was unexpected`）。
            // 改为把整条 env+编译命令写入临时脚本再执行，引号原样保留。
            let script = cache.join("run.cmd");
            std::fs::write(&script, format!("@echo off\r\n{full}\r\n")).ok()?;
            let mut c = Command::new("cmd");
            c.arg("/C").arg("run.cmd");
            c
        } else {
            let mut c = Command::new("bash");
            c.arg("-c").arg(&full);
            c
        };
        let status = cmd.current_dir(&cache).status().ok()?;
        (status.success() && artifact.is_file()).then_some(artifact)
    }

    fn load(name: &str) -> Option<Bridge> {
        let text = std::fs::read_to_string(spec_path(name)).ok()?;
        let table: Table = parse(&text).ok()?;
        let source: String = extract(&table, "source")?;
        let platform = if cfg!(target_os = "macos") {
            "macos"
        } else if cfg!(target_os = "linux") {
            "linux"
        } else if cfg!(target_os = "windows") {
            "windows"
        } else {
            return None;
        };
        let cfg = build_cfg(&table, platform)?;
        // Windows：oneAPI 等运行库 bin 不在默认进程 PATH——编译期 env（setvars）只作用
        // 编译子进程，不继承到测试 / 服务进程，桥间接依赖（sycl9.dll、mkl_sycl_blas.6.dll）
        // 解析失败会退 ctx None。档案可选 runtime_dirs 在加载桥前前置进进程 PATH，供
        // LoadLibraryW 末位搜索；字段缺失为空，其他栈不参与。仅桥首次加载经 BRIDGES 缓存跑一次。
        #[cfg(target_os = "windows")]
        if !cfg.runtime_dirs.is_empty() {
            let current = std::env::var("PATH").unwrap_or_default();
            let joined = cfg.runtime_dirs.join(";");
            std::env::set_var(
                "PATH",
                if current.is_empty() {
                    joined
                } else {
                    format!("{joined};{current}")
                },
            );
        }
        let artifact = compile(name, &source, &cfg)?;
        Bridge::from_lib(ffi!(libloading::Library::new, &artifact).ok()?)
    }

    /// 取桥符号并解引用为裸函数指针；符号缺失按 `None` 降级。
    ///
    /// # Safety
    /// `T` 须为该符号的 C ABI 函数指针类型；`lib` 须在返回值使用期间存活（由 [`Bridge`] 持有）。
    pub(super) unsafe fn symbol<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Option<T> {
        Some(ffi!(std::ptr::read, &*lib.get::<T>(name).ok()?))
    }

    /// 桥进程级缓存：首次触发编译，后续进程命中磁盘缓存。
    static BRIDGES: LazyCache<String, Option<Arc<Bridge>>> = LazyCache::new();

    /// 按后端名取桥。
    pub(crate) fn bridge(name: &str) -> Option<Arc<Bridge>> {
        // 锁中毒降级口径统一在 [`LazyCache`]；单线程骨架不可达，共享态落地后在该处改上抛。
        BRIDGES
            .get_or_insert_with(&name.to_string(), |_| load(name).map(Arc::new))
            .flatten()
    }

    /// host 内存释放联动（Storage Drop）：把释放区间通知所有已加载 native 桥，
    /// 桥内持久页锁定注册表按区间包含注销；未加载的桥不可能持有注册，未导出符号为 no-op。
    pub(crate) fn host_unregister(ptr: *mut u8, len: usize) {
        let loaded: Vec<Arc<Bridge>> = BRIDGES.values_cloned().into_iter().flatten().collect();
        for b in loaded {
            if let Some(f) = b.host_unregister {
                ffi!(f, ptr as *mut c_void, len);
            }
        }
    }

    /// 通用设备枚举：`llm_dev_count` + `llm_dev_name`，vendor 由调用方给定。
    #[allow(dead_code)] // opencl 仅 L4 使用桥；L3 枚举属 metal/cuda/sycl
    pub(crate) fn enumerate(b: &Bridge, vendor: fn(&str) -> &'static str) -> Vec<DetectedDevice> {
        let n = b.device_count();
        if n <= 0 {
            return Vec::new();
        }
        (0..n)
            .map(|i| {
                let name = b.device_name(i);
                DetectedDevice {
                    id: DeviceId::gpu(crate::identity::Vendor::new(vendor(&name)), i as u32),
                    model: Some(name),
                }
            })
            .collect()
    }

    // ── 通用 L3 适配：native 桥五端（metal / cuda / musa / sycl / opencl）共享上下文；
    //    句柄 / 能力实测为 metal / cuda / musa 子集 ────────────────────────────────

    /// 通用 native 后端上下文：持桥句柄，五端共享；`Send + Sync` 由 `Arc<Bridge>` 自动推导。
    pub(crate) struct Ctx {
        pub bridge: Arc<Bridge>,
    }

    /// 进程级后端上下文（按名缓存）：桥装载成功且有设备才接通，否则 `None` 降级。
    pub(crate) fn ctx(name: &'static str) -> Option<Arc<Ctx>> {
        static CTXS: LazyCache<&'static str, Option<Arc<Ctx>>> = LazyCache::new();
        // 同 bridge：中毒降级口径统一在 [`LazyCache`]；共享态落地后在该处改上抛。
        CTXS.get_or_insert_with(&name, |_| {
            let bridge = bridge(name)?;
            if bridge.device_count() <= 0 {
                return None;
            }
            Some(Arc::new(Ctx { bridge }))
        })
        .flatten()
    }

    /// 句柄取设备 0 的稳定非零句柄（Metal registryID / CUDA 序号+1）。
    #[cfg(any(feature = "metal", feature = "cuda", feature = "musa"))]
    pub(crate) fn handle(ctx: &Ctx) -> usize {
        ctx.bridge.handle_of(0) as usize
    }

    /// 能力实测：`llm_cap_flags` → fp16/bf16，余量回退档案。
    #[cfg(any(feature = "metal", feature = "cuda", feature = "musa"))]
    pub(crate) fn measure(ctx: &Ctx, fallback: &Capability) -> Capability {
        ctx.bridge.measure(fallback)
    }

    /// 桥静态缓存复位回调；缺符号返回 0（幂等降级，进程退出析构兜底）。
    #[cfg(any(feature = "metal", feature = "cuda", feature = "musa"))]
    pub(crate) fn destroy(ctx: &Ctx) -> i32 {
        // SAFETY: 可选桥符号，缺失回退 0。
        ctx.bridge.destroy.map(|d| ffi!(d)).unwrap_or(0)
    }

    // ── 通用 L4 厂商预置内核：配置标签 → 统一契约（sgemm/hgemm/softmax），五端共享 ──

    #[cfg(any(
        feature = "metal-mps",
        feature = "cuda",
        feature = "musa",
        feature = "sycl",
        feature = "opencl",
        feature = "vulkan"
    ))]
    pub(crate) mod vendor {
        use super::native::{Bridge, FnDownload, FnFree, FnGemm, FnUpload};
        use super::{ctx, Ctx};
        use crate::api::{BoundOperator, ExecutionContext, Kernel, OpKey, Operator};
        use crate::device::registry::KernelEntry;
        use crate::dtype::DType;
        use crate::identity::DeviceId;
        use crate::prof::operator::{OpDef, OpKind};
        use crate::reference::host::{read_view, write_view};
        use crate::shape::MemoryLayout;
        use crate::std::error::{FrameError, Result};
        use crate::storage::{slice_as_bytes, slice_as_bytes_mut};
        use crate::strategy::KernelStrategy;
        use crate::tensor::TensorView;
        use std::borrow::Cow;
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};

        /// 厂商内核档位：配置标签（MPS 类名 / cuBLAS 函数名 / 桥内核名）→ 统一契约操作。
        #[derive(Clone, Copy)]
        pub(crate) enum Op {
            MatMul,
            SoftMax,
            /// 量化权重矩阵乘（mmq；M=1 即 mmvq 同核）：f32 激活 × 按族打包权重，桥内逐元素解码。
            QMatMul,
        }

        impl Op {
            fn from_label(label: &str) -> Option<Self> {
                match label {
                    // muBLAS 兼容 cuBLAS 命名（cublasSgemm），亦接受独立 mublasSgemm 别名；
                    // mklSgemm 为 oneMKL SYCL GEMM 预置内核（Intel GPU）；
                    // sgemmXe 为 opencl.toml 内嵌桥的 OpenCL C GEMM（Intel 核显走
                    // sgemm_xe 实测最优形状，小矩阵 / 其他厂商由桥内降级）。
                    // vkSgemm 为 vulkan.toml 内嵌桥的 compute shader GEMM（离线 SPIR-V）。
                    "MPSMatrixMultiplication"
                    | "cublasSgemm"
                    | "mublasSgemm"
                    | "mklSgemm"
                    | "sgemmXe"
                    | "vkSgemm" => Some(Self::MatMul),
                    "MPSMatrixSoftMax" => Some(Self::SoftMax),
                    // cudaMmq / musaMmq 为 cuda.toml / musa.toml 内嵌桥的按族即时解码量化矩阵乘。
                    "cudaMmq" | "musaMmq" => Some(Self::QMatMul),
                    _ => None,
                }
            }

            /// 本档位可登记的精度键：稠密矩阵乘取 f32 / f16，softmax 仅 f32；量化矩阵乘取全部
            /// 可打包族（以 codec 表为准，新增族自动纳入）。
            fn supports(self, dtype: DType) -> bool {
                match self {
                    Self::MatMul => matches!(dtype, DType::F32 | DType::F16),
                    Self::SoftMax => dtype == DType::F32,
                    Self::QMatMul => crate::dtype::codec::codec(dtype).is_some(),
                }
            }
        }

        /// 内核名 → (算子族, 厂商标签, 策略)：`native_l4!` 各栈标签映射缓存共用。
        pub(crate) type LabelMap = HashMap<String, (OpKind, String, KernelStrategy)>;

        /// 配置事实源：registry.toml → 内核名 → (算子族, 厂商标签, 策略)。`select` 取本端标签字段；
        /// 内核名在同栈内唯一，故同族可并存多条精确键（f32 GEMM 与量化矩阵乘各一条）。
        pub(crate) fn kernel_map(select: fn(&KernelEntry) -> Option<String>) -> LabelMap {
            let archive = crate::device::registry::shipped_kernel_archive();
            archive
                .kernels
                .iter()
                .filter_map(|e| {
                    select(e).map(|label| (e.name.clone(), (e.kind.clone(), label, e.strategy)))
                })
                .collect()
        }

        /// 桥内登记表索引句柄：单次内核调用内分配的设备缓冲。
        ///
        /// 首版不挂 `Drop` 回收（契约 6.3：悬挂 / 重复 free 风险），由内核路径在各出口显式
        /// [`release`](Self::release)；`release` 幂等，置负句柄防重复释放。句柄独占、不派生
        /// `Clone`，避免两处持有同一登记表索引。
        pub(crate) struct DevBuf {
            index: i64,
            bytes: usize,
            free: Option<FnFree>,
            upload: Option<FnUpload>,
            download: Option<FnDownload>,
        }

        impl DevBuf {
            /// 经桥分配 `bytes` 字节的 Shared 缓冲；缺 `alloc`/上下行符号返回 `Ok(None)` 走主机降级
            /// 路径，桥返回负索引记 `Err`，不标设备缓冲已接通。
            pub(crate) fn alloc(bridge: &Bridge, bytes: usize) -> Result<Option<Self>> {
                let (Some(alloc), Some(upload), Some(download)) =
                    (bridge.alloc, bridge.upload, bridge.download)
                else {
                    return Ok(None);
                };
                // SAFETY: C ABI；`bytes` 按元素精度派生，dtype 标签首版保留 0。
                let index = ffi!(alloc, bytes, 0);
                if index < 0 {
                    return Err(FrameError::InvalidState("device alloc failed".into()));
                }
                Ok(Some(Self {
                    index,
                    bytes,
                    free: bridge.free,
                    upload: Some(upload),
                    download: Some(download),
                }))
            }

            /// host → device；`src` 字节数须与分配长度一致，否则记形状错误。
            pub(crate) fn upload(&self, src: &[u8]) -> Result<()> {
                let Some(upload) = self.upload else {
                    return Err(FrameError::InvalidState("native: llm_upload absent".into()));
                };
                if src.len() != self.bytes {
                    return Err(FrameError::shape_mismatch(&[self.bytes], &[src.len()]));
                }
                // SAFETY: 长度经对校等于分配字节数；索引为桥登记表有效句柄；`src` 为有效切片。
                let rc = ffi!(upload, self.index, src.as_ptr(), src.len());
                if rc != 0 {
                    return Err(FrameError::InvalidState(format!("native upload rc={rc}")));
                }
                Ok(())
            }

            /// device → host；`dst` 字节数须与分配长度一致，否则记形状错误。
            pub(crate) fn download(&self, dst: &mut [u8]) -> Result<()> {
                let Some(download) = self.download else {
                    return Err(FrameError::InvalidState(
                        "native: llm_download absent".into(),
                    ));
                };
                if dst.len() != self.bytes {
                    return Err(FrameError::shape_mismatch(&[self.bytes], &[dst.len()]));
                }
                // SAFETY: 长度经对校等于分配字节数；索引为桥登记表有效句柄；`dst` 为有效切片。
                let rc = ffi!(download, self.index, dst.as_mut_ptr(), dst.len());
                if rc != 0 {
                    return Err(FrameError::InvalidState(format!("native download rc={rc}")));
                }
                Ok(())
            }

            /// 登记表索引（供索引内核按句柄取设备缓冲）。
            pub(crate) fn index(&self) -> i64 {
                self.index
            }

            /// 批量幂等回收一组句柄（各出口统一调用，避免遗漏释放）。
            fn release_all(slots: &mut [&mut DevBuf]) {
                for slot in slots {
                    slot.release();
                }
            }

            /// 幂等回收：仅释放非负句柄，随后置 `-1` 防重复 free。
            pub(crate) fn release(&mut self) {
                if self.index >= 0 {
                    if let Some(free) = self.free {
                        // SAFETY: 索引为本句柄 alloc 得到且非负，每个出口至多回收一次。
                        let _ = ffi!(free, self.index);
                    }
                    self.index = -1;
                }
            }
        }

        /// 常驻句柄的激活缓冲复用池：A/C 槽跨前向复用，避免每轮驱动的 alloc/free 往返
        /// （CUDA/MUSA 驱动全局分配器是逐调用路径的主要固定开销）。槽位不足按需增长，
        /// 归还时只保留最近使用的 ≤4 块（解码形状稳定，桶数有界；并发前向各借各的槽）。
        struct BufPool {
            free: Mutex<Vec<DevBuf>>,
        }

        impl BufPool {
            fn new() -> Self {
                Self {
                    free: Mutex::new(Vec::new()),
                }
            }

            /// 取一块字节数精确相等的空闲槽；池空则现场分配（调用方保证已选卡）。
            /// 不按 `≥` 出借：`DevBuf::upload/download` 要求长度与分配严格一致。
            /// 返回 `Ok(None)` 表示桥缺 alloc 符号（与 [`DevBuf::alloc`] 同语义）。
            fn acquire(&self, bridge: &Bridge, bytes: usize) -> Result<Option<DevBuf>> {
                let mut free = self
                    .free
                    .lock()
                    .map_err(|_| FrameError::InvalidState("native buf pool poisoned".into()))?;
                if let Some(pos) = free.iter().position(|buf| buf.bytes == bytes) {
                    return Ok(Some(free.remove(pos)));
                }
                drop(free);
                DevBuf::alloc(bridge, bytes)
            }

            /// 归还空闲槽；池已满（4 块）则直接释放，内存占用有界。
            fn release(&self, mut buf: DevBuf) {
                if let Ok(mut free) = self.free.lock() {
                    if free.len() < 4 {
                        free.push(buf);
                        return;
                    }
                }
                buf.release();
            }
        }

        /// 池借出守卫：离开作用域归还缓冲（错误路径同样归还，缓冲内容无关紧要）。
        struct Pooled<'a> {
            pool: &'a BufPool,
            buf: Option<DevBuf>,
        }

        impl<'a> Pooled<'a> {
            fn take(buf: DevBuf, pool: &'a BufPool) -> Self {
                Self {
                    pool,
                    buf: Some(buf),
                }
            }

            fn get(&self) -> &DevBuf {
                self.buf.as_ref().expect("pooled buffer borrowed")
            }
        }

        impl Drop for Pooled<'_> {
            fn drop(&mut self) {
                if let Some(buf) = self.buf.take() {
                    self.pool.release(buf);
                }
            }
        }

        /// 厂商预置内核：持 native 上下文 + 操作档位；前向经统一 C ABI。
        pub(crate) struct VendorKernel {
            def: OpDef,
            key: OpKey,
            ctx: Arc<Ctx>,
            op: Op,
            strategy: KernelStrategy,
        }

        impl Bridge {
            /// 桥调用网关：设备索引 GEMM，行主序 C=A·B，三句柄取自桥登记表。
            /// 符号缺失记 absent，非 0 返回码经 [`rc_note`] 译注后记 `InvalidState`。
            pub fn sgemm_idx(
                &self,
                m: usize,
                n: usize,
                k: usize,
                a: i64,
                b: i64,
                c: i64,
            ) -> Result<()> {
                let f = self.sgemm_idx.ok_or_else(|| {
                    FrameError::InvalidState("native: llm_sgemm_idx absent".into())
                })?;
                // SAFETY: 桥 C ABI；三句柄为桥登记表有效索引，形状与各缓冲长度一致由调用方保证。
                let rc = ffi!(f, m as i32, n as i32, k as i32, a, b, c);
                Self::checked(rc, "sgemm_idx")
            }

            /// 桥调用网关：fp16 设备索引 GEMM（W-5 常驻），口径同 [`Bridge::sgemm_idx`]。
            pub fn hgemm_idx(
                &self,
                m: usize,
                n: usize,
                k: usize,
                a: i64,
                b: i64,
                c: i64,
            ) -> Result<()> {
                let f = self.hgemm_idx.ok_or_else(|| {
                    FrameError::InvalidState("native: llm_hgemm_idx absent".into())
                })?;
                // SAFETY: 桥 C ABI；三句柄为桥登记表有效索引，长度按半精度 2 字节/元素由调用方保证。
                let rc = ffi!(f, m as i32, n as i32, k as i32, a, b, c);
                Self::checked(rc, "hgemm_idx")
            }

            /// 桥调用网关：逐元素算子（设备索引版）。op 码与桥内核 elem_op 对齐：
            /// 1=silu 2=gelu 3=softplus 4=sigmoid 5=heavy_tail 6=sqrt 7=recip（一元）；
            /// 8=add 9=sub 10=mul 11=maximum 12=clamp_max 13=copy（二元）；一元 op 传 b=-1。
            pub fn elemwise_f32(&self, op: i32, n: usize, a: i64, b: i64, c: i64) -> Result<()> {
                let f = self.elemwise.ok_or_else(|| {
                    FrameError::InvalidState("native: llm_elemwise_f32 absent".into())
                })?;
                let rc = ffi!(f, op, a, b, c, n as i64);
                Self::checked(rc, "elemwise_f32")
            }

            /// 桥调用网关：常数填充（设备索引版），c 缓冲前 n 个 f32 写入 val。
            pub fn fill_f32(&self, c: i64, val: f32, n: usize) -> Result<()> {
                let f = self.fill.ok_or_else(|| {
                    FrameError::InvalidState("native: llm_fill_f32 absent".into())
                })?;
                let rc = ffi!(f, c, val, n as i64);
                Self::checked(rc, "fill_f32")
            }

            /// 桥调用网关：逐行 softmax，`x` / `out` 等长且为 `rows · d`。
            pub fn softmax(&self, x: &[f32], out: &mut [f32], rows: usize, d: usize) -> Result<()> {
                let f = self
                    .softmax
                    .ok_or_else(|| FrameError::InvalidState("native: llm_softmax absent".into()))?;
                // SAFETY: 桥 C ABI；输入 / 输出为有效 f32 切片，长度经对校等于 rows · d。
                let rc = ffi!(f, rows as i32, d as i32, x.as_ptr(), out.as_mut_ptr());
                Self::checked(rc, "softmax")
            }

            /// 桥调用网关：量化权重矩阵乘，行主序 `C = A·W`；`w` 为按族打包的 `[k,n]` 权重字节，
            /// 族号 / 块长 / 块字节由 [`codec`](crate::dtype::codec::codec) 查表给出。
            /// 符号缺失记 absent，非 0 返回码经 [`rc_note`](VendorKernel::rc_note) 译注。
            #[allow(clippy::too_many_arguments)] // 桥 C ABI 逐参透传
            pub fn mmq(
                &self,
                family: i32,
                m: usize,
                n: usize,
                k: usize,
                block: (usize, usize),
                a: &[f32],
                w: &[u8],
                out: &mut [f32],
            ) -> Result<()> {
                let f = self
                    .mmq
                    .ok_or_else(|| FrameError::InvalidState("native: llm_mmq absent".into()))?;
                let rc = ffi!(
                    f,
                    family,
                    m as i32,
                    n as i32,
                    k as i32,
                    block.0 as i32,
                    block.1 as i32,
                    a.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                );
                Self::checked(rc, "mmq")
            }

            /// 桥调用网关：量化矩阵乘设备索引版，权重句柄为常驻打包字节，几何口径同 [`Bridge::mmq`]。
            #[allow(clippy::too_many_arguments)] // 桥 C ABI 逐参透传
            pub fn mmq_idx(
                &self,
                family: i32,
                m: usize,
                n: usize,
                k: usize,
                block: (usize, usize),
                a: i64,
                w: i64,
                c: i64,
            ) -> Result<()> {
                let f = self
                    .mmq_idx
                    .ok_or_else(|| FrameError::InvalidState("native: llm_mmq_idx absent".into()))?;
                let rc = ffi!(
                    f,
                    family,
                    m as i32,
                    n as i32,
                    k as i32,
                    block.0 as i32,
                    block.1 as i32,
                    a,
                    w,
                    c
                );
                Self::checked(rc, "mmq_idx")
            }

            /// 返回码统一口径：0 放行，非 0 记 `InvalidState` 并附 [`rc_note`] 释义。
            fn checked(rc: i32, what: &str) -> Result<()> {
                if rc == 0 {
                    return Ok(());
                }
                Err(FrameError::InvalidState(format!(
                    "native {what} {}",
                    VendorKernel::rc_note(rc)
                )))
            }
        }

        /// 主机类型化元素：给出该类型对应的 dtype 与从存储取连续切片的途径（仅 f32 / u16 两型）。
        trait HostElem: Sized {
            /// 该元素类型对应的 dtype；视图 dtype 与之不符即拒绝取片。
            const DTYPE: DType;

            /// 从类型化归属缓冲取 `[off, end)` 元素切片；缓冲类型不符或越界返回 `None`。
            fn slice(storage: &crate::storage::Storage, off: usize, end: usize) -> Option<&[Self]>;
        }

        impl HostElem for f32 {
            const DTYPE: DType = DType::F32;

            fn slice(storage: &crate::storage::Storage, off: usize, end: usize) -> Option<&[Self]> {
                storage.host_f32()?.get(off..end)
            }
        }

        impl HostElem for u16 {
            const DTYPE: DType = DType::F16;

            fn slice(storage: &crate::storage::Storage, off: usize, end: usize) -> Option<&[Self]> {
                storage.host_u16()?.get(off..end)
            }
        }

        impl VendorKernel {
            /// 行主序连续主机视图 → 零拷贝 `&[T]` + 形状：视图 dtype 须等于 `T::DTYPE`；布局 / 连续性
            /// 不符、非类型化归属缓冲或越界返回 `None`，调用方回退 `read_view` 通用解码（f16 无通用
            /// 解码则报错）。元素类型与 dtype 的对应由 [`HostElem`] 在类型层固定，切片直接取自存储的
            /// `Vec<f32>/Vec<u16>`，不在对齐 1 的字节缓冲上派生引用。
            fn host_slice<T: HostElem>(
                view: &crate::tensor::TensorView,
            ) -> Option<(&[T], Vec<usize>)> {
                if view.dtype() != T::DTYPE
                    || view.layout() != crate::shape::MemoryLayout::RowMajor
                    || !view.is_contiguous()
                {
                    return None;
                }
                let numel = view.numel_checked().ok()?;
                let off = view.elem_offset();
                let end = off.checked_add(numel)?;
                Some((
                    T::slice(view.storage(), off, end)?,
                    view.shape().dims().to_vec(),
                ))
            }

            fn f32_slice(view: &crate::tensor::TensorView) -> Option<(&[f32], Vec<usize>)> {
                Self::host_slice(view)
            }

            /// f16（binary16 位模式，u16 承载，2 字节/元素）连续主机视图零拷贝借用。
            fn f16_slice(view: &crate::tensor::TensorView) -> Option<(&[u16], Vec<usize>)> {
                Self::host_slice(view)
            }

            /// f32 视图物化：连续行主序类型化缓冲零拷贝借用，否则字节解码物化（与无状态前向同口径）。
            fn f32_elems(view: &crate::tensor::TensorView) -> Result<(Cow<'_, [f32]>, Vec<usize>)> {
                match Self::f32_slice(view) {
                    Some((slice, dims)) => Ok((Cow::Borrowed(slice), dims)),
                    None => {
                        let v = read_view::<f32>(view)?;
                        Ok((Cow::Owned(v.elems), v.dims))
                    }
                }
            }

            /// f16 视图物化：连续行主序 u16 缓冲零拷贝借用；无通用字节解码（binary16 位模式
            /// 无 read_view 解码轨），非类型化归属缓冲直接上抛，不伪接通。
            fn f16_elems(view: &crate::tensor::TensorView) -> Result<(Cow<'_, [u16]>, Vec<usize>)> {
                Self::f16_slice(view)
                    .map(|(slice, dims)| (Cow::Borrowed(slice), dims))
                    .ok_or_else(|| {
                        FrameError::InvalidState(
                            "native resident f16: 视图须为连续行主序 u16 类型化缓冲".into(),
                        )
                    })
            }

            /// 量化权重视图 → (k, n, 族号, 块几何, 打包字节)：行主序连续二维主机归属打包缓冲，
            /// 字节长须等于 `k·n / 块长 · 块字节`。非量化精度记 `UnsupportedDtype`，布局 / 长度
            /// 不符记形状错误（量化字节无通用解码轨，不物化）；无状态与常驻两条路径共用。
            fn quant_weight(w: &crate::tensor::TensorView) -> Result<QuantWeight<'_>> {
                let dims = w.shape().dims();
                if dims.len() != 2
                    || w.layout() != crate::shape::MemoryLayout::RowMajor
                    || !w.is_contiguous()
                {
                    return Err(FrameError::InvalidState(
                        "native mmq: 权重须为行主序连续二维打包视图".into(),
                    ));
                }
                let (k, n) = (dims[0], dims[1]);
                let unsupported = || FrameError::UnsupportedDtype(w.dtype().as_str());
                let family = crate::dtype::codec::family_id(w.dtype()).ok_or_else(unsupported)?;
                let codec = crate::dtype::codec::codec(w.dtype()).ok_or_else(unsupported)?;
                let block = (codec.block_len(), codec.block_bytes());
                let packed = w.storage().host_bytes().ok_or_else(|| {
                    FrameError::InvalidState("native mmq: 权重须为主机归属打包缓冲".into())
                })?;
                if packed.len() != k * n / block.0 * block.1 {
                    return Err(FrameError::shape_mismatch(
                        &[k * n / block.0 * block.1],
                        &[packed.len()],
                    ));
                }
                Ok((k, n, family, block, packed))
            }

            /// 桥返回码释义：`-(3000 + s)` 是 cuBLAS 句柄创建失败的原始 status，
            /// 其中 8 表示 cuBLAS 不支持该设备架构（CUDA 13 起的 cuBLAS 不再支持 Volta 及更早架构）。
            fn rc_note(rc: i32) -> String {
                match -(rc + 3000) {
                    8 => format!("rc={rc}（cuBLAS 句柄创建 status 8：cuBLAS 不支持该设备架构）"),
                    _ => format!("rc={rc}"),
                }
            }

            /// 通用 GEMM 桥调用：行主序 C=A·B，零初始化输出并校验返回码；f32/f16 单态化共用一份。
            /// `f` 为桥导出的同元素类型 C ABI GEMM，`a` / `b` 长度须匹配 m·k / k·n。
            fn gemm<T: Clone + Default>(
                f: FnGemm<T>,
                a: &[T],
                b: &[T],
                m: usize,
                k: usize,
                n: usize,
                what: &str,
            ) -> Result<Vec<T>> {
                if m * n == 0 {
                    return Ok(Vec::new());
                }
                let mut out = vec![T::default(); m * n];
                let rc = ffi!(
                    f,
                    m as i32,
                    n as i32,
                    k as i32,
                    a.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr()
                );
                if rc != 0 {
                    return Err(FrameError::InvalidState(format!(
                        "native {what} {}",
                        Self::rc_note(rc)
                    )));
                }
                Ok(out)
            }

            fn sgemm(
                &self,
                a: &[f32],
                b: &[f32],
                m: usize,
                k: usize,
                n: usize,
            ) -> Result<Vec<f32>> {
                let f =
                    self.ctx.bridge.sgemm.ok_or_else(|| {
                        FrameError::InvalidState("native: llm_sgemm absent".into())
                    })?;
                Self::gemm(f, a, b, m, k, n, "sgemm")
            }

            /// 设备索引 GEMM：输入 host 向量 upload 到登记表缓冲，桥按索引计算，结果 download 回 host。
            /// 缺任一缓冲 / 计算符号返回 `Ok(None)`，由调用方回退主机指针 `sgemm`；分配失败 / rc!=0 回 `InvalidState`。
            fn sgemm_idx(
                &self,
                a: &[f32],
                b: &[f32],
                m: usize,
                k: usize,
                n: usize,
            ) -> Result<Option<Vec<f32>>> {
                let bridge = &self.ctx.bridge;
                if bridge.sgemm_idx.is_none() {
                    return Ok(None);
                }
                if m * n == 0 {
                    return Ok(Some(Vec::new()));
                }
                let ab = m * k * 4;
                let bb = k * n * 4;
                let cb = m * n * 4;
                let mut slots = [
                    DevBuf::alloc(bridge, ab)?,
                    DevBuf::alloc(bridge, bb)?,
                    DevBuf::alloc(bridge, cb)?,
                ];
                // 任一缓冲未接通：回收已分配句柄，整体回退主机指针路径。
                if slots.iter().any(Option::is_none) {
                    for slot in slots.iter_mut().flatten() {
                        slot.release();
                    }
                    return Ok(None);
                }
                let [mut a_buf, mut b_buf, mut c_buf] =
                    slots.map(|slot| slot.expect("presence checked"));
                if let Err(e) = a_buf
                    .upload(slice_as_bytes(a))
                    .and_then(|_| b_buf.upload(slice_as_bytes(b)))
                {
                    DevBuf::release_all(&mut [&mut a_buf, &mut b_buf, &mut c_buf]);
                    return Err(e);
                }
                if let Err(e) =
                    bridge.sgemm_idx(m, n, k, a_buf.index(), b_buf.index(), c_buf.index())
                {
                    DevBuf::release_all(&mut [&mut a_buf, &mut b_buf, &mut c_buf]);
                    return Err(e);
                }
                let mut out = vec![0f32; m * n];
                if let Err(e) = c_buf.download(slice_as_bytes_mut(&mut out)) {
                    DevBuf::release_all(&mut [&mut a_buf, &mut b_buf, &mut c_buf]);
                    return Err(e);
                }
                DevBuf::release_all(&mut [&mut a_buf, &mut b_buf, &mut c_buf]);
                Ok(Some(out))
            }

            fn hgemm(
                &self,
                a: &[u16],
                b: &[u16],
                m: usize,
                k: usize,
                n: usize,
            ) -> Result<Vec<u16>> {
                let f =
                    self.ctx.bridge.hgemm.ok_or_else(|| {
                        FrameError::InvalidState("native: llm_hgemm absent".into())
                    })?;
                Self::gemm(f, a, b, m, k, n, "hgemm")
            }

            fn softmax(&self, x: &[f32], rows: usize, d: usize) -> Result<Vec<f32>> {
                if rows == 0 {
                    return Ok(Vec::new());
                }
                let mut out = vec![0f32; x.len()];
                self.ctx.bridge.softmax(x, &mut out, rows, d)?;
                Ok(out)
            }

            /// 设备缓冲上下行回环（首版过渡）：alloc → upload(host) → download(host) → free。
            /// 计算仍走主机指针契约，设备缓冲原语借此贯通；缺 `alloc` 符号降级直通主机向量，
            /// 既有对拍路径不变（契约 6.4）。首版随调用结束显式 free，Drop 不挂回收（6.3/6.4）。
            fn buffer_roundtrip(&self, elems: Vec<f32>) -> Result<Vec<f32>> {
                let bytes = elems.len() * 4;
                let Some(mut buf) = DevBuf::alloc(&self.ctx.bridge, bytes)? else {
                    // 缺缓冲 / 上下行符号：直通主机向量，不标设备缓冲已接通（契约 6.4）。
                    return Ok(elems);
                };
                let mut result = vec![0f32; elems.len()];
                let outcome = buf
                    .upload(slice_as_bytes(&elems))
                    .and_then(|_| buf.download(slice_as_bytes_mut(&mut result)));
                if let Err(e) = outcome {
                    buf.release();
                    return Err(e);
                }
                buf.release();
                Ok(result)
            }
        }

        impl Operator for VendorKernel {
            fn def(&self) -> &OpDef {
                &self.def
            }

            fn forward(
                &self,
                ctx: &dyn ExecutionContext,
                inputs: &[TensorView],
            ) -> Result<Vec<TensorView>> {
                let dev = ctx.device();
                // 进程内多卡：本次调用绑定执行上下文所在显卡（分片 / 阶段线程各落各卡）。
                self.ctx.bridge.bind(dev.index);
                let dt = inputs.first().map(TensorView::dtype).unwrap_or(DType::F32);
                if dt != DType::F32 && dt != DType::F16 {
                    return Err(FrameError::UnsupportedDtype(dt.as_str()));
                }
                match self.op {
                    Op::MatMul => {
                        let [a, b] = inputs else {
                            return Err(FrameError::InvalidState(format!(
                                "native matmul: expected 2 inputs, got {}",
                                inputs.len()
                            )));
                        };
                        // fp16：零拷贝 u16 位模式直通桥 llm_hgemm（厂商 fp16 内核，无中间 cast）。
                        if dt == DType::F16 {
                            let (sa, da) = Self::f16_slice(a).ok_or_else(|| {
                                FrameError::InvalidState(
                                    "native f16 matmul: 输入须为行主序连续主机视图".into(),
                                )
                            })?;
                            let (sb, db) = Self::f16_slice(b).ok_or_else(|| {
                                FrameError::InvalidState(
                                    "native f16 matmul: 输入须为行主序连续主机视图".into(),
                                )
                            })?;
                            if da.len() != 2 || db.len() != 2 {
                                return Err(FrameError::shape_mismatch(
                                    &[2, 2],
                                    &[da.len(), db.len()],
                                ));
                            }
                            let (m, k) = (da[0], da[1]);
                            let (k2, n) = (db[0], db[1]);
                            if k != k2 {
                                return Err(FrameError::shape_mismatch(&[k, n], &[k2, n]));
                            }
                            let out = self.hgemm(sa, sb, m, k, n)?;
                            return Ok(vec![crate::tensor::TensorView::contiguous(
                                crate::storage::Storage::from_host_u16(out, dev),
                                crate::shape::Shape::new(&[m, n]),
                            )?]);
                        }
                        // f32：行主序连续输入零拷贝借用；不可借用时 read_view 物化。
                        let (m, k, n, a_elems, b_elems): (
                            usize,
                            usize,
                            usize,
                            Cow<'_, [f32]>,
                            Cow<'_, [f32]>,
                        ) = if let (Some((sa, da)), Some((sb, db))) =
                            (Self::f32_slice(a), Self::f32_slice(b))
                        {
                            if da.len() != 2 || db.len() != 2 {
                                return Err(FrameError::shape_mismatch(
                                    &[2, 2],
                                    &[da.len(), db.len()],
                                ));
                            }
                            let (ma, ka) = (da[0], da[1]);
                            let (kb, nb) = (db[0], db[1]);
                            if ka != kb {
                                return Err(FrameError::shape_mismatch(&[ka, nb], &[kb, nb]));
                            }
                            // 连续行主序输入零拷贝借用，避免每跳冗余物化。
                            (ma, ka, nb, Cow::Borrowed(sa), Cow::Borrowed(sb))
                        } else {
                            let av = read_view::<f32>(a)?;
                            let bv = read_view::<f32>(b)?;
                            if av.dims.len() != 2 || bv.dims.len() != 2 {
                                return Err(FrameError::shape_mismatch(
                                    &[2, 2],
                                    &[av.dims.len(), bv.dims.len()],
                                ));
                            }
                            let (ma, ka) = (av.dims[0], av.dims[1]);
                            let (kb, nb) = (bv.dims[0], bv.dims[1]);
                            if ka != kb {
                                return Err(FrameError::shape_mismatch(&[ka, nb], &[kb, nb]));
                            }
                            (ma, ka, nb, Cow::Owned(av.elems), Cow::Owned(bv.elems))
                        };
                        // 优先设备索引链路（upload→索引计算→download）；缺符号回退主机指针 sgemm，
                        // 回退路径再过一次缓冲上下行回环贯通原语。
                        let out =
                            match self.sgemm_idx(a_elems.as_ref(), b_elems.as_ref(), m, k, n)? {
                                Some(v) => v,
                                None => self.buffer_roundtrip(self.sgemm(
                                    a_elems.as_ref(),
                                    b_elems.as_ref(),
                                    m,
                                    k,
                                    n,
                                )?)?,
                            };
                        // 输出零拷贝入存储：f32 向量重解释为字节，免 encode_run 全量拷贝。
                        Ok(vec![crate::tensor::TensorView::contiguous(
                            crate::storage::Storage::from_host_f32(out, dev),
                            crate::shape::Shape::new(&[m, n]),
                        )?])
                    }
                    Op::QMatMul => {
                        let [a, w] = inputs else {
                            return Err(FrameError::InvalidState(format!(
                                "native mmq: expected 2 inputs, got {}",
                                inputs.len()
                            )));
                        };
                        // 激活 f32 `[m,k]`：连续缓冲零拷贝借用，否则 read_view 物化；权重经
                        // [`quant_weight`](Self::quant_weight) 校验后以打包字节直传桥。
                        let (a_elems, da) = Self::f32_elems(a)?;
                        if da.len() != 2 {
                            return Err(FrameError::shape_mismatch(&[2], &[da.len()]));
                        }
                        let (m, k) = (da[0], da[1]);
                        let (k2, n, family, block, packed) = Self::quant_weight(w)?;
                        if k != k2 {
                            return Err(FrameError::shape_mismatch(&[k, n], &[k2, n]));
                        }
                        let mut out = vec![0f32; m * n];
                        if m * n != 0 {
                            self.ctx
                                .bridge
                                .mmq(family, m, n, k, block, &a_elems, packed, &mut out)?;
                        }
                        Ok(vec![crate::tensor::TensorView::contiguous(
                            crate::storage::Storage::from_host_f32(out, dev),
                            crate::shape::Shape::new(&[m, n]),
                        )?])
                    }
                    Op::SoftMax => {
                        let [x] = inputs else {
                            return Err(FrameError::InvalidState(format!(
                                "native softmax: expected 1 input, got {}",
                                inputs.len()
                            )));
                        };
                        // 连续行主序输入零拷贝借用；非连续 / 列主序回退 read_view 物化。
                        let (dims, elems): (Vec<usize>, Cow<'_, [f32]>) = match Self::f32_slice(x) {
                            Some((slice, shape)) => (shape, Cow::Borrowed(slice)),
                            None => {
                                let a = read_view::<f32>(x)?;
                                (a.dims, Cow::Owned(a.elems))
                            }
                        };
                        let d = *dims
                            .last()
                            .ok_or_else(|| FrameError::shape_mismatch(&[1], &[]))?;
                        let rows = elems.len() / d;
                        let out = self.softmax(elems.as_ref(), rows, d)?;
                        Ok(vec![write_view(&dims, &out, dev)?])
                    }
                }
            }
        }

        /// 量化权重视图的校验结果：`(k, n, 族号, (块长, 块字节), 打包字节)`。
        type QuantWeight<'a> = (usize, usize, i32, (usize, usize), &'a [u8]);

        /// 常驻前向的计算档：权重已在设备登记表，每轮只搬激活与输出。
        #[derive(Clone, Copy)]
        enum Resident {
            F32,
            F16,
            /// 量化矩阵乘：族号与块几何随权重固定。
            Quant {
                family: i32,
                block: (usize, usize),
            },
        }

        impl Resident {
            /// 按档位与权重视图定常驻计划 `(档, k, n, 权重字节)`；softmax / 非二维权重回 `None`
            /// （走无状态）。
            fn plan(
                op: Op,
                b: &crate::tensor::TensorView,
            ) -> Result<Option<(Self, usize, usize, usize)>> {
                let two = |dims: &[usize]| match dims {
                    [k, n] => Some((*k, *n)),
                    _ => None,
                };
                Ok(match (op, b.dtype()) {
                    (Op::SoftMax, _) => None,
                    (Op::MatMul, DType::F16) => two(&VendorKernel::f16_elems(b)?.1)
                        .map(|(k, n)| (Self::F16, k, n, k * n * 2)),
                    (Op::MatMul, DType::F32) => two(&VendorKernel::f32_elems(b)?.1)
                        .map(|(k, n)| (Self::F32, k, n, k * n * 4)),
                    (Op::QMatMul, _) => {
                        let (k, n, family, block, packed) = VendorKernel::quant_weight(b)?;
                        Some((Self::Quant { family, block }, k, n, packed.len()))
                    }
                    _ => None,
                })
            }
        }

        impl Kernel for VendorKernel {
            fn key(&self) -> OpKey {
                self.key.clone()
            }

            fn strategy(&self) -> KernelStrategy {
                self.strategy
            }

            fn bind(&self, b: &TensorView) -> Result<Option<Arc<dyn BoundOperator>>> {
                // 权重常驻：f32 / f16 / 量化矩阵乘各有设备索引桥符号（sgemm_idx / hgemm_idx / mmq_idx）；
                // softmax 走无状态。f16 视图须为类型化连续缓冲（无通用字节解码），量化权重须为主机
                // 归属打包缓冲。
                let Some((resident, k, n, bytes)) = Resident::plan(self.op, b)? else {
                    return Ok(None);
                };
                if matches!(resident, Resident::Quant { .. }) && self.ctx.bridge.mmq_idx.is_none() {
                    return Ok(None); // 桥缺量化常驻符号：回退无状态
                }
                // 进程内多卡：上传落本内核所在卡，先选卡再分配（分片 1 的常驻权重不得落卡 0）。
                self.ctx.bridge.bind(self.key.device.index);
                let Some(mut b_buf) = DevBuf::alloc(&self.ctx.bridge, bytes)? else {
                    return Ok(None); // 缺缓冲/上下行符号：回退无状态
                };
                let uploaded = match resident {
                    Resident::F16 => VendorKernel::f16_elems(b)
                        .and_then(|(elems, _)| b_buf.upload(slice_as_bytes(&elems))),
                    Resident::F32 => VendorKernel::f32_elems(b)
                        .and_then(|(elems, _)| b_buf.upload(slice_as_bytes(&elems))),
                    Resident::Quant { .. } => {
                        VendorKernel::quant_weight(b).and_then(|(.., packed)| b_buf.upload(packed))
                    }
                };
                if let Err(e) = uploaded {
                    b_buf.release();
                    return Err(e);
                }
                Ok(Some(Arc::new(BoundVendorKernel {
                    ctx: self.ctx.clone(),
                    b: b_buf,
                    k,
                    n,
                    resident,
                    device: self.key.device.clone(),
                    pool: BufPool::new(),
                })))
            }
        }

        /// 权重常驻前向句柄：B 在 `bind` 时上传一次，之后每轮只搬 A/C；
        /// 索引不外泄，`Drop` 幂等释放常驻缓冲（区别于逐调用 `DevBuf` 显式 release）。
        /// A/C 经 [`BufPool`] 跨前向复用，避免每轮驱动的 alloc/free 往返。
        /// 计算档由 [`Resident`] 固定：f32 / f16 走各自设备索引 GEMM（W-5），量化走 `llm_mmq_idx`。
        pub(crate) struct BoundVendorKernel {
            ctx: Arc<Ctx>,
            b: DevBuf,
            k: usize,
            n: usize,
            resident: Resident,
            device: DeviceId,
            pool: BufPool,
        }

        impl BoundOperator for BoundVendorKernel {
            fn forward(
                &self,
                ctx: &dyn ExecutionContext,
                x: &TensorView,
            ) -> Result<Vec<TensorView>> {
                if ctx.device() != self.device {
                    return Err(FrameError::InvalidState(format!(
                        "native resident matmul: 权重绑定于 {:?}，本次执行于 {:?}",
                        self.device,
                        ctx.device()
                    )));
                }
                // 进程内多卡：本轮绑定执行上下文所在显卡，与无状态路径同口径。
                self.ctx.bridge.bind(ctx.device().index);
                self.forward_impl(ctx, x)
            }

            fn forward_device(
                &self,
                ctx: &dyn ExecutionContext,
                x: &TensorView,
            ) -> Result<TensorView> {
                if ctx.device() != self.device {
                    return Err(FrameError::InvalidState(format!(
                        "native resident matmul: 权重绑定于 {:?}，本次执行于 {:?}",
                        self.device,
                        ctx.device()
                    )));
                }
                if matches!(self.resident, Resident::Quant { .. })
                    || self.ctx.bridge.sgemm_idx.is_none()
                {
                    // 量化驻留轨与桥缺符号：回退主机轨。
                    return Err(FrameError::unsupported(ctx.device()));
                }
                self.ctx.bridge.bind(ctx.device().index);
                self.forward_device_impl(ctx, x)
            }

            fn materialize(
                &self,
                ctx: &dyn ExecutionContext,
                v: &TensorView,
            ) -> Result<TensorView> {
                let Some(id) = v.storage().buffer_id() else {
                    return Ok(v.clone());
                };
                if ctx.device() != self.device {
                    return Err(FrameError::InvalidState(
                        "native resident materialize: 设备不符".into(),
                    ));
                }
                let Some(download) = self.ctx.bridge.download else {
                    return Err(FrameError::InvalidState(
                        "native: llm_download absent".into(),
                    ));
                };
                let numel = v.numel_checked()?;
                let mut buf = vec![0f32; numel];
                // SAFETY: id 为本句柄驻留轨分配的有效缓冲索引；buf 长度 = numel×4。
                let rc = ffi!(
                    download,
                    id as i64,
                    buf.as_mut_ptr() as *mut u8,
                    buf.len() * 4
                );
                if rc != 0 {
                    return Err(FrameError::InvalidState(format!("native download rc={rc}")));
                }
                Ok(TensorView::contiguous(
                    crate::storage::Storage::from_host_f32(buf, ctx.device()),
                    v.shape().clone(),
                )?)
            }
        }

        impl BoundVendorKernel {
            /// 常驻前向单轨：f16 激活 / 输出按 u16 位模式零解码，f32 与量化同为 4 字节宽；
            /// 解包、上传、计算符号与下载只在 [`Resident`] 处分派一次。
            fn forward_impl(
                &self,
                ctx: &dyn ExecutionContext,
                x: &TensorView,
            ) -> Result<Vec<TensorView>> {
                let f16 = matches!(self.resident, Resident::F16);
                let width = if f16 { 2 } else { 4 };
                let dims = if f16 {
                    VendorKernel::f16_elems(x)?.1
                } else {
                    VendorKernel::f32_elems(x)?.1
                };
                let Some((m, n, ab, cb)) = self.check_activ(x, &dims, width)? else {
                    return Ok(Vec::new());
                };
                let c = Pooled::take(
                    self.pool
                        .acquire(&self.ctx.bridge, cb)?
                        .ok_or_else(Self::missing_alloc)?,
                    &self.pool,
                );
                let c_idx = c.get().index();
                if f16 {
                    let (elems, _) = VendorKernel::f16_elems(x)?;
                    let a = Pooled::take(
                        self.pool
                            .acquire(&self.ctx.bridge, ab)?
                            .ok_or_else(Self::missing_alloc)?,
                        &self.pool,
                    );
                    a.get().upload(slice_as_bytes(&elems))?;
                    self.ctx.bridge.hgemm_idx(
                        m,
                        n,
                        self.k,
                        a.get().index(),
                        self.b.index(),
                        c_idx,
                    )?;
                    let mut buf = vec![0u16; m * n];
                    c.get().download(slice_as_bytes_mut(&mut buf))?;
                    return Ok(vec![crate::tensor::TensorView::contiguous(
                        crate::storage::Storage::from_host_u16(buf, ctx.device()),
                        crate::shape::Shape::new(&[m, n]),
                    )?]);
                }
                let (elems, _) = VendorKernel::f32_elems(x)?;
                // 输入为同设备驻留视图时层间直连：其缓冲直接作本层 A，跳过 acquire/upload。
                let (a_idx, _a) = match x.storage().buffer_id() {
                    Some(id) if x.device() == self.device => (id as i64, None),
                    _ => {
                        let a = Pooled::take(
                            self.pool
                                .acquire(&self.ctx.bridge, ab)?
                                .ok_or_else(Self::missing_alloc)?,
                            &self.pool,
                        );
                        let idx = a.get().index();
                        a.get().upload(slice_as_bytes(&elems))?;
                        (idx, Some(a))
                    }
                };
                match self.resident {
                    Resident::Quant { family, block } => self.ctx.bridge.mmq_idx(
                        family,
                        m,
                        n,
                        self.k,
                        block,
                        a_idx,
                        self.b.index(),
                        c_idx,
                    )?,
                    _ => self
                        .ctx
                        .bridge
                        .sgemm_idx(m, n, self.k, a_idx, self.b.index(), c_idx)?,
                }
                let mut buf = vec![0f32; m * n];
                c.get().download(slice_as_bytes_mut(&mut buf))?;
                Ok(vec![crate::tensor::TensorView::contiguous(
                    crate::storage::Storage::from_host_f32(buf, ctx.device()),
                    crate::shape::Shape::new(&[m, n]),
                )?])
            }

            /// 驻留轨单入单出（仅 f32）：输出保留在设备缓冲并返回持释放回调的
            /// [`Storage::Device`](crate::storage::StorageKind::Device) 视图；
            /// `x` 为同设备驻留视图时层间直连。f16 / 量化档回 `UnsupportedDevice`。
            fn forward_device_impl(
                &self,
                ctx: &dyn ExecutionContext,
                x: &TensorView,
            ) -> Result<TensorView> {
                if !matches!(self.resident, Resident::F32) {
                    return Err(FrameError::unsupported(ctx.device()));
                }
                // 输入分流先于任何主机物化：Device 驻留输入直接以缓冲编号作左操作数，
                // 主机输入才走 f32 物化 + 上传。直连轨任何主机读取都会撞
                // 「reference kernel cannot read foreign (device) storage」。
                let (dims, a_upload): (Vec<usize>, Option<Cow<'_, [f32]>>) =
                    match x.storage().buffer_id() {
                        Some(_) if x.device() == self.device => (x.shape().dims().to_vec(), None),
                        _ => {
                            let (elems, dims) = VendorKernel::f32_elems(x)?;
                            (dims, Some(elems))
                        }
                    };
                let Some((m, n, ab, cb)) = self.check_activ(x, &dims, 4)? else {
                    return Err(FrameError::InvalidState(
                        "native resident device: 空输出".into(),
                    ));
                };
                let (a_idx, _a) = match a_upload {
                    None => (
                        x.storage().buffer_id().expect("直连分支必有缓冲") as i64,
                        None,
                    ),
                    Some(elems) => {
                        let a = Pooled::take(
                            self.pool
                                .acquire(&self.ctx.bridge, ab)?
                                .ok_or_else(Self::missing_alloc)?,
                            &self.pool,
                        );
                        let idx = a.get().index();
                        a.get().upload(slice_as_bytes(&elems))?;
                        (idx, Some(a))
                    }
                };
                // C 拔出池：驻留输出归视图所有，drop 时经释放回调回收（不进池）。
                let c = self
                    .pool
                    .acquire(&self.ctx.bridge, cb)?
                    .ok_or_else(Self::missing_alloc)?;
                self.ctx
                    .bridge
                    .sgemm_idx(m, n, self.k, a_idx, self.b.index(), c.index())?;
                let free = self.ctx.bridge.free;
                let release = move |id: crate::storage::BufferId| {
                    if let Some(f) = free {
                        // SAFETY: id 为本句柄驻留轨分配的有效缓冲索引；幂等单次。
                        let _ = ffi!(f, id as i64);
                    }
                };
                let storage = crate::storage::Storage::from_device_released(
                    c.index() as usize,
                    Box::new(release),
                    DType::F32,
                    ctx.device(),
                    4,
                    cb,
                )?;
                Ok(TensorView::contiguous(
                    storage,
                    crate::shape::Shape::new(&[m, n]),
                )?)
            }

            /// 激活几何校验：二维、k 对齐；空输出（m·n==0）返回 `Ok(None)` 由调用方回空结果。
            /// 返回 `Some((m, n, a 字节, c 字节))`，`elem_bytes` 为元素字节宽。
            fn check_activ(
                &self,
                x: &TensorView,
                dims: &[usize],
                elem_bytes: usize,
            ) -> Result<Option<(usize, usize, usize, usize)>> {
                if dims.len() != 2 {
                    return Err(FrameError::shape_mismatch(&[self.k, self.n], dims));
                }
                let (m, k_in) = (dims[0], dims[1]);
                if k_in != self.k {
                    return Err(FrameError::shape_mismatch(&[self.k, self.n], dims));
                }
                let _ = x; // 形状已由 dims 校验；视图仅作来源
                if m * self.n == 0 {
                    return Ok(None);
                }
                let n = self.n;
                Ok(Some((m, n, m * self.k * elem_bytes, m * n * elem_bytes)))
            }

            fn missing_alloc() -> FrameError {
                FrameError::InvalidState("native: llm_alloc absent for resident matmul".into())
            }
        }

        impl Drop for BoundVendorKernel {
            fn drop(&mut self) {
                // 常驻 B 由句柄独占、索引不外泄；最后一次 Arc drop 幂等释放（置 -1）。
                self.b.release();
            }
        }

        /// 通用厂商内核工厂：按内核名查 `map` 取 (算子族, 标签, 策略)，`backend` 取上下文。
        /// 无设备 / 精度不在档位支持集（[`Op::supports`]）/ 未配置 / 标签不支持返回 `None`
        /// （回退参考，不伪接通）。
        pub(crate) fn factory(
            backend: &'static str,
            name: &str,
            device: DeviceId,
            dtype: DType,
            layout: MemoryLayout,
            map: &LabelMap,
        ) -> Option<Arc<dyn Kernel>> {
            let (kind, label, strategy) = map.get(name)?;
            let op = Op::from_label(label)?;
            if !op.supports(dtype) {
                return None;
            }
            let ctx = ctx(backend)?;
            Some(Arc::new(VendorKernel {
                def: OpDef::new(kind.clone(), name),
                key: OpKey {
                    kind: kind.clone(),
                    device,
                    dtype,
                    layout,
                },
                ctx,
                op,
                strategy: *strategy,
            }))
        }

        /// 桥返回码释义自检：cuBLAS 句柄创建失败区间解码出原因，其余返回码原样回显。
        #[cfg(test)]
        mod rc_note {
            use super::VendorKernel;

            crate::rstest!(rc_note_decodes_cublas_handle_status, [] {
                let note = VendorKernel::rc_note(-3008);
                assert!(note.contains("status 8"), "{note}");
                assert_eq!(VendorKernel::rc_note(-2), "rc=-2");
                assert_eq!(VendorKernel::rc_note(8), "rc=8");
            });
        }

        /// host_slice 边界守卫负向矩阵：dtype / 布局 / 连续性 / 字节范围不符即回 `None`，
        /// 不触达 `from_raw_parts` 不安全构造；纯主机路径，可在 miri 下复核切片派生健全性。
        #[cfg(test)]
        mod slice_guard {
            use super::VendorKernel;
            use crate::dtype::DType;
            use crate::identity::DeviceId;
            use crate::prof::operator::OpKind;
            use crate::shape::{MemoryLayout, Shape, Strides};
            use crate::storage::Storage;
            use crate::strategy::KernelStrategy;
            use crate::tensor::TensorView;
            use std::collections::HashMap;
            use std::sync::Arc;

            fn f32_storage(elems: Vec<f32>) -> Arc<Storage> {
                Storage::from_host_f32(elems, DeviceId::cpu())
            }

            crate::rstest!(host_slice_f32_contiguous_ok, [] {
                let storage = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
                let view = TensorView::contiguous(storage, Shape::new(&[2, 3])).expect("view");
                let (slice, dims) =
                    VendorKernel::host_slice::<f32>(&view).expect("f32 slice");
                assert_eq!(dims, vec![2, 3]);
                assert_eq!(slice, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            });

            crate::rstest!(host_slice_rejects_dtype_mismatch, [] {
                let f32 = f32_storage(vec![1.0, 2.0, 3.0, 4.0]);
                let f32_view = TensorView::contiguous(f32, Shape::new(&[2, 2])).expect("view");
                // f32 存储按 f16(u16) 取片：dtype 不符回 None。
                assert!(VendorKernel::host_slice::<u16>(&f32_view).is_none());

                let u16 = Storage::from_host_u16(vec![1u16, 2, 3, 4], DeviceId::cpu());
                let u16_view = TensorView::contiguous(u16, Shape::new(&[2, 2])).expect("view");
                // f16 存储按 f32 取片：元素宽度不符回 None。
                assert!(VendorKernel::host_slice::<f32>(&u16_view).is_none());
            });

            crate::rstest!(host_slice_f16_contiguous_ok, [] {
                let u16 = Storage::from_host_u16(vec![1u16, 2, 3, 4], DeviceId::cpu());
                let view = TensorView::contiguous(u16, Shape::new(&[2, 2])).expect("view");
                let (slice, dims) =
                    VendorKernel::host_slice::<u16>(&view).expect("f16 slice");
                assert_eq!(dims, vec![2, 2]);
                assert_eq!(slice, &[1u16, 2, 3, 4]);
            });

            crate::rstest!(host_slice_rejects_col_major, [] {
                let storage = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
                let shape = Shape::new(&[2, 3]);
                let strides = Strides::col_major_checked(&shape).expect("col strides");
                let view =
                    TensorView::new(storage, shape, strides, MemoryLayout::ColMajor).expect("view");
                assert_eq!(view.layout(), MemoryLayout::ColMajor);
                assert!(VendorKernel::host_slice::<f32>(&view).is_none());
            });

            crate::rstest!(host_slice_rejects_non_contiguous, [] {
                let storage = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
                let cont = TensorView::contiguous(storage, Shape::new(&[2, 3])).expect("view");
                let transposed = cont.transpose(0, 1).expect("transpose");
                assert!(!transposed.is_contiguous());
                assert!(VendorKernel::host_slice::<f32>(&transposed).is_none());
            });

            // ── 工厂层纯守卫：均在触达 `ctx` / 真机桥前回 `None`，不打开 FFI。 ──

            fn label_map() -> super::LabelMap {
                // 与 registry.toml 同构的最小映射：f32 GEMM 与量化矩阵乘同族并存，softmax 另族。
                [
                    (
                        "vendor-matmul",
                        (OpKind::Matmul, "cublasSgemm", KernelStrategy::Vendor),
                    ),
                    (
                        "vendor-mmq",
                        (OpKind::Matmul, "cudaMmq", KernelStrategy::Vendor),
                    ),
                ]
                .into_iter()
                .map(|(name, (kind, label, strategy))| {
                    (name.to_string(), (kind, label.to_string(), strategy))
                })
                .collect()
            }

            crate::rstest!(op_supports_dtype_matrix, [] {
                // 档位支持集即工厂精度闸：稠密矩阵乘 f32/f16，softmax 仅 f32，
                // 量化矩阵乘取全部可打包族（codec 表为准），稠密 / FP8 / 整型一律不收。
                assert!(super::Op::MatMul.supports(DType::F32));
                assert!(super::Op::MatMul.supports(DType::F16));
                assert!(!super::Op::MatMul.supports(DType::Q4_0));
                assert!(super::Op::SoftMax.supports(DType::F32));
                assert!(!super::Op::SoftMax.supports(DType::F16));
                for dtype in [
                    DType::Q8_0,
                    DType::Q4_0,
                    DType::Q4_1,
                    DType::Q5_0,
                    DType::Q5_1,
                    DType::Q8_1,
                    DType::Q2_K,
                    DType::Q3_K,
                    DType::Q4_K,
                    DType::Q5_K,
                    DType::Q6_K,
                    DType::Q8_K,
                ] {
                    assert!(super::Op::QMatMul.supports(dtype), "{dtype}");
                }
                for dtype in [DType::F32, DType::F16, DType::F64, DType::BF16, DType::F8E4M3, DType::I8] {
                    assert!(!super::Op::QMatMul.supports(dtype), "{dtype}");
                }
            });

            crate::rstest!(factory_gates_before_bridge, [] {
                // 工厂纯守卫：未知内核名 / 精度不在档位支持集 / 未配置标签 / 无本栈设备均回 `None`，
                // 不触达 `ctx` / 真机桥。量化精度只对量化矩阵乘档位放行到设备检查。
                let map = label_map();
                let dev = DeviceId::cpu();
                // 后端名取无档案栈：`ctx` 查无驱动即 `None`，整条守卫不触达真机桥。
                let factory = |name: &str, dtype| super::factory("no-such-stack", name, dev.clone(), dtype, MemoryLayout::RowMajor, &map);
                assert!(factory("vendor-matmul", DType::F64).is_none());
                assert!(factory("vendor-matmul", DType::Q4_0).is_none());
                assert!(factory("vendor-matmul", DType::F32).is_none(), "无设备 / 桥缺失");
                assert!(factory("vendor-mmq", DType::F8E4M3).is_none());
                assert!(factory("vendor-mmq", DType::Q6_K).is_none(), "同上，量化键亦不伪接通");
                assert!(factory("other-matmul", DType::F32).is_none(), "未配置内核名");
                assert!(super::factory(
                    "no-such-stack",
                    "vendor-matmul",
                    dev,
                    DType::F32,
                    MemoryLayout::RowMajor,
                    &HashMap::new()
                )
                .is_none());
            });

            crate::rstest!(kernel_map_keeps_same_kind_entries_apart, [] {
                // 同族两条精确键（f32 GEMM + 量化矩阵乘）以内核名各占一键，标签与策略逐条保留。
                let map = super::kernel_map(|e| e.cublas.clone());
                let (kind, label, _) = map.get("cuda-matmul").expect("cuda-matmul");
                assert_eq!(*kind, OpKind::Matmul);
                assert_eq!(label, "cublasSgemm");
                assert_eq!(map.get("cuda-matmul").map(|(_, _, s)| *s), Some(KernelStrategy::Vendor));
                let (kind, label, _) = map.get("cuda-mmq").expect("cuda-mmq");
                assert_eq!(*kind, OpKind::Matmul);
                assert_eq!(label, "cudaMmq");
                assert!(!map.contains_key("musa-matmul"), "cublas 字段不含 musa 条目");
            });
        }
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod metal {
    use super::native::{self, destroy, handle, measure, Ctx};
    use super::*;

    native_l3! { backend = "metal" }

    // ── L4 厂商预置内核：MPS 经 native 通用工厂（registry.mps → 统一契约）─────────

    #[cfg(feature = "metal-mps")]
    mod mps {
        use super::super::native;
        use super::{context, enumerate};
        use crate::api::Kernel;
        use crate::device::registry::KernelEntry;
        use crate::dtype::DType;
        use crate::identity::DeviceId;
        use crate::shape::MemoryLayout;
        use crate::strategy::KernelStrategy;
        use std::collections::HashMap;
        use std::sync::{Arc, OnceLock};

        native_l4! { backend = "metal", field = mps, factory = metal_factory, map = mps_map, cache = MPS_MAP, devices = metal_devices, list = enumerate }

        #[cfg(test)]
        mod tests {
            use super::super::super::native::{self, Ctx};
            use super::super::context;
            use super::*;
            use super::{metal_factory, mps_map};
            use crate::device::driver::vendor_test as vt;
            use crate::device::{KernelArchive, KernelEntry};
            use crate::identity::Vendor;
            use crate::prof::operator::OpKind;
            use crate::reference::host::{self, read_view};
            use crate::registry::Dispatcher;
            use crate::tensor::TensorView;
            use std::sync::Arc;

            fn ctx_or_skip() -> Arc<Ctx> {
                context().expect("Apple Silicon 真机应有 Metal 设备")
            }

            fn gpu() -> DeviceId {
                DeviceId::gpu(Vendor::new("apple"), 0)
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
                            // matmul 登记 f32+f16（MPS fp16 内核），softmax 仅 f32。
                            dtypes: if *kind == OpKind::Matmul {
                                vec![DType::F32, DType::F16]
                            } else {
                                vec![DType::F32]
                            },
                            mps: Some((*mps).to_string()),
                            cublas: None,
                            musa: None,
                            sycl: None,
                            opencl: None,
                            vulkan: None,
                        })
                        .collect(),
                }
            }

            fn mps_dispatcher(device: DeviceId) -> Dispatcher {
                vt::dispatcher(&mps_archive(), device, metal_factory)
            }

            fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
                vt::view(gpu(), dims, elems)
            }

            fn run_mps(dispatcher: &Dispatcher, kind: OpKind, inputs: &[TensorView]) -> Vec<f32> {
                vt::run(dispatcher, gpu(), kind, inputs)
            }

            fn assert_close(actual: &[f32], expected: &[f32]) {
                vt::close(actual, expected, 1e-4, "metal")
            }

            // native 桥：metal.toml 内嵌 MPS 桥编译装载成功，契约函数齐备。
            crate::rstest!(metal_mps_bridge_loaded_from_config, [] {
                let _ = ctx_or_skip();
                let b = native::bridge("metal").expect("native bridge");
                assert!(b.sgemm.is_some(), "桥应导出 llm_sgemm");
                assert!(b.hgemm.is_some(), "桥应导出 llm_hgemm");
                assert!(b.softmax.is_some(), "桥应导出 llm_softmax");
                assert!(b.alloc.is_some(), "桥应导出 llm_alloc");
                assert!(b.free.is_some(), "桥应导出 llm_free");
                assert!(b.upload.is_some(), "桥应导出 llm_upload");
                assert!(b.download.is_some(), "桥应导出 llm_download");
                assert!(b.sgemm_idx.is_some(), "桥应导出 llm_sgemm_idx");
            });

            // 护栏：未知 / 越界索引 free、upload、download 返非零，不解引用登记表外项。
            crate::rstest!(metal_mps_buffer_guard_rails, [] {
                let _ = ctx_or_skip();
                let b = native::bridge("metal").expect("native bridge");
                let free = b.free.expect("llm_free");
                let upload = b.upload.expect("llm_upload");
                let download = b.download.expect("llm_download");
                let mut scratch = [0u8; 4];
                assert_ne!(ffi!(free, -1), 0);
                assert_ne!(ffi!(free, 9999), 0);
                assert_ne!(ffi!(upload, 9999, scratch.as_ptr(), 4), 0);
                assert_ne!(ffi!(download, 9999, scratch.as_mut_ptr(), 4), 0);
            });

            // 行 softmax：配置驱动厂商内核 vs 主机 oracle。
            crate::rstest!(metal_mps_softmax_matches_reference, [] {
                let _ = ctx_or_skip();
                let d = mps_dispatcher(gpu());
                let x = f32_view(&[2, 4], &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, 1.0]);
                let xv = read_view::<f32>(&x).unwrap();
                let expected = host::softmax(&xv).unwrap();
                let actual = run_mps(&d, OpKind::Softmax, std::slice::from_ref(&x));
                assert_close(&actual, &expected);
            });

            // 六栈同体电池（缓冲回环 / 索引 GEMM / 配置事实源 / f32 与 fp16 矩阵乘 / 生产装配；
            // 栈名 metal、容差 1e-4、absent=add，softmax 预置符号随 extra 断言）。
            native_battery! {
                label = "metal",
                ctx = Some(ctx_or_skip()), device = Some(gpu()),
                dispatcher = mps_dispatcher, tol = 1e-4, shapes = vt::GEMM_SMALL,
                gen = (|i: usize| i as f32 + 1.0, |i: usize| i as f32 + 1.0),
                hgemm = [(64, 64, 64)],
                map = mps_map, symbol = "MPSMatrixMultiplication", absent = "add",
                extra = [("softmax", "MPSMatrixSoftMax")],
                gate = None::<&str>,
                names = (metal_mps_map_is_config_driven, metal_mps_buffer_roundtrip, metal_mps_sgemm_idx_matches_reference,
                         metal_mps_matmul_matches_reference, metal_mps_hgemm_matches_reference, metal_mps_production_assembly_wires_gpu_and_cpu)
            }
        }
    }

    #[cfg(feature = "metal-mps")]
    pub use mps::{metal_devices, metal_factory};

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::identity::Vendor;

        fn ctx_or_skip() -> Arc<Ctx> {
            context().expect("Apple Silicon 真机应有 Metal 设备")
        }

        fn gpu() -> DeviceId {
            DeviceId::gpu(Vendor::new("apple"), 0)
        }

        // 驱动阶梯电池（枚举 / 句柄 / 固件）：Apple Silicon 真机断言设备在位，Fp16 入实测能力档。
        native_ladder! {
            label = "Metal", vendor = "apple", foreign = "nvidia",
            ctx = Some(ctx_or_skip()), device = gpu(), version = "Metal",
            caps = [crate::capability::CapabilityFlag::Fp16],
            names = (metal_probe_enumerates_real_device, metal_driver_real_handle, metal_firmware_reports_real)
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    // ── NVIDIA CUDA / cuBLAS 绑定族（native 桥：cuda.toml 内嵌 CUDA+cuBLAS 源码）──────

    use super::native::{self, destroy, handle, measure, Ctx};
    use super::*;
    use crate::api::Kernel;
    use crate::device::registry::KernelEntry;
    use crate::dtype::DType;
    use crate::shape::MemoryLayout;
    use std::sync::OnceLock;

    native_l3! { backend = "cuda" }

    // ── L4 厂商预置内核：cuBLAS 经 native 通用工厂（registry.cublas → 统一契约）─────

    native_l4! { backend = "cuda", field = cublas, factory = cuda_factory, map = cublas_map, cache = CUBLAS_MAP, devices = cuda_devices, list = enumerate }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn gpu() -> DeviceId {
            crate::device::driver::vendor_test::gpu("nvidia")
        }

        // 驱动阶梯 + 六栈同体 + 双卡常驻：夹具与三段电池按一份声明展开（无 NVIDIA 设备跳过，
        // Fp16 入实测能力档）。
        native_stack! {
            backend = "cuda", vendor = "nvidia", symbol = "cublasSgemm",
            field = cublas, factory = cuda_factory, map = cublas_map,
            ctx = context(), battery_device = context().map(|_| gpu()),
            tol = 1e-3, shapes = crate::device::driver::vendor_test::GEMM_SMALL,
            gen = (|i: usize| i as f32 + 1.0, |i: usize| i as f32 + 1.0),
            hgemm = [(64, 64, 64)], gate = None::<&str>,
            battery = (cuda_map_is_config_driven, cuda_buffer_roundtrip, cuda_sgemm_idx_matches_reference,
                       cuda_matmul_matches_reference, cuda_hgemm_matches_reference, cuda_production_assembly_wires_gpu_and_cpu),
            ladder = {
                label = "CUDA", foreign = "apple", device = gpu(),
                caps = [crate::capability::CapabilityFlag::Fp16],
                names = (cuda_probe_enumerates_real_device, cuda_driver_real_handle, cuda_firmware_reports_real)
            },
            parity = (
                cuda_tensor_parallel_two_cards, cuda_pipeline_two_cards, cuda_parallel_stress_two_cards,
                cuda_resident_matmul_parity, cuda_hgemm_resident_parity, cuda_sharded_resident_parity,
                cuda_sharded_hgemm_resident_parity, cuda_linear_resident_parity, cuda_mmq_resident_parity,
                cuda_fp_resident_model_parity, cuda_fp_resident_large_parity, cuda_fp_resident_kernel_sweep,
                cuda_fp_resident_device_chain_parity,
                cuda_fp_resident_forward_resident_parity,
                cuda_fp_resident_forward_mixed_parity
            )
        }
    }
}

#[cfg(feature = "musa")]
mod musa {
    // ── 摩尔线程 MUSA / muBLAS 绑定族（native 桥：musa.toml 内嵌 MUSA+muBLAS 源码）──────

    use super::native::{self, destroy, handle, measure, Ctx};
    use super::*;
    use crate::api::Kernel;
    use crate::device::registry::KernelEntry;
    use crate::dtype::DType;
    use crate::shape::MemoryLayout;
    use std::sync::OnceLock;

    native_l3! { backend = "musa" }

    // ── L4 厂商预置内核：muBLAS 经 native 通用工厂（registry.musa → 统一契约）─────

    native_l4! { backend = "musa", field = musa, factory = musa_factory, map = musa_map, cache = MUSA_MAP, devices = musa_devices, list = enumerate }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn gpu() -> DeviceId {
            crate::device::driver::vendor_test::gpu("mthreads")
        }

        // 驱动阶梯 + 六栈同体 + 双卡常驻：夹具与三段电池按一份声明展开（无摩尔线程设备跳过）。
        native_stack! {
            backend = "musa", vendor = "mthreads", symbol = "mublasSgemm",
            field = musa, factory = musa_factory, map = musa_map,
            ctx = context(), battery_device = context().map(|_| gpu()),
            tol = 1e-3, shapes = crate::device::driver::vendor_test::GEMM_SMALL,
            gen = (|i: usize| i as f32 + 1.0, |i: usize| i as f32 + 1.0),
            hgemm = [(3, 4, 2)], gate = None::<&str>,
            battery = (musa_map_is_config_driven, musa_buffer_roundtrip, musa_sgemm_idx_matches_reference,
                       musa_matmul_matches_reference, musa_hgemm_matches_reference, musa_production_assembly_wires_gpu_and_cpu),
            ladder = {
                label = "MUSA", foreign = "nvidia", device = gpu(),
                caps = [],
                names = (musa_probe_enumerates_real_device, musa_driver_real_handle, musa_firmware_reports_real)
            },
            parity = (
                musa_tensor_parallel_two_cards, musa_pipeline_two_cards, musa_parallel_stress_two_cards,
                musa_resident_matmul_parity, musa_hgemm_resident_parity, musa_sharded_resident_parity,
                musa_sharded_hgemm_resident_parity, musa_linear_resident_parity, musa_mmq_resident_parity,
                musa_fp_resident_model_parity, musa_fp_resident_large_parity, musa_fp_resident_kernel_sweep,
                musa_fp_resident_device_chain_parity,
                musa_fp_resident_forward_resident_parity,
                musa_fp_resident_forward_mixed_parity
            )
        }
    }
}

#[cfg(feature = "opencl")]
mod opencl {
    // ── Intel / 通用 OpenCL 绑定族（libloading，配置读 Lib + 配置读符号名）─────────────
    //
    // L3 设备层经 OpenCL 运行库真实接通：dlopen driver.toml 声明的 OpenCL.dll / libOpenCL.so，
    // 按配置符号名调 clGetPlatformIDs / clGetDeviceIDs / clGetDeviceInfo 枚举 GPU（含 Intel 核显）。
    // L4 说明：Intel GPU 无 cuBLAS/MPS 那样的厂商预置内核 C ABI 库，零着色器前提下算子由 native
    // 参考兜底（不伪接通）；如需 Intel GPU 算子加速须 OpenCL C 内核（着色器），不在配置驱动范围。

    use super::libload::{entry, vendor_name};
    use super::*;
    use crate::identity::Vendor;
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

    abi! {
        FnGetPlatformIDs = fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
        FnGetDeviceIDs = fn(ClPlatformId, ClDeviceType, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt;
                FnGetDeviceInfo = fn(ClDeviceId, u32, usize, *mut c_void, *mut usize) -> ClInt;
    }

    /// 配置读 Lib：运行期 dlopen `driver.toml` 声明的当前平台 OpenCL 运行库。
    static LIB: OnceLock<Option<libloading::Library>> = OnceLock::new();

    fn library() -> Option<&'static libloading::Library> {
        LIB.get_or_init(|| super::libload::library("opencl"))
            .as_ref()
    }

    /// 进程级 OpenCL GPU 设备快照：(设备句柄的 `usize` 形式, 型号, 厂商字符串)。
    pub(crate) struct OpenclCtx {
        devices: Vec<(usize, String, String)>,
    }

    /// 一次性装载：dlopen + 枚举 GPU 快照；无运行库 / 无设备返回 None。
    fn load() -> Option<OpenclCtx> {
        Some(OpenclCtx {
            devices: enumerate()?,
        })
    }

    dl_ctx!(OpenclCtx, load());

    /// 两段式查询：首查定长、次查写入按该长度分配的缓冲，返回字符串再剥尾零。
    fn device_string(get_info: FnGetDeviceInfo, dev: ClDeviceId, param: u32) -> String {
        let mut size: usize = 0;
        if ffi!(get_info, dev, param, 0, std::ptr::null_mut(), &mut size) != CL_SUCCESS || size == 0
        {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        if ffi!(
            get_info,
            dev,
            param,
            size,
            buf.as_mut_ptr() as *mut c_void,
            &mut size
        ) != CL_SUCCESS
        {
            return String::new();
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn enumerate() -> Option<Vec<(usize, String, String)>> {
        let lib = library()?;
        let e = entry("opencl")?;
        let platform_sym = e.driver_symbols.get("platform")?;
        let ids_sym = e.probe_symbols.get("ids")?;
        let info_sym = e.probe_symbols.get("info")?;
        let get_platforms: FnGetPlatformIDs =
            ffi!(super::native::symbol, lib, platform_sym.as_bytes())?;
        let get_devices: FnGetDeviceIDs = ffi!(super::native::symbol, lib, ids_sym.as_bytes())?;
        let get_info: FnGetDeviceInfo = ffi!(super::native::symbol, lib, info_sym.as_bytes())?;
        let mut np: ClUint = 0;
        if ffi!(get_platforms, 0, std::ptr::null_mut(), &mut np) != CL_SUCCESS || np == 0 {
            return None;
        }
        let mut platforms: Vec<ClPlatformId> = vec![std::ptr::null_mut(); np as usize];
        if ffi!(get_platforms, np, platforms.as_mut_ptr(), &mut np) != CL_SUCCESS {
            return None;
        }
        let mut out = Vec::new();
        for platform in platforms {
            let query = |n: ClUint, devs: *mut ClDeviceId, ndev: &mut ClUint| {
                ffi!(get_devices, platform, CL_DEVICE_TYPE_GPU, n, devs, ndev)
            };
            let mut ndev: ClUint = 0;
            if query(0, std::ptr::null_mut(), &mut ndev) != CL_SUCCESS || ndev == 0 {
                continue;
            }
            let mut devices: Vec<ClDeviceId> = vec![std::ptr::null_mut(); ndev as usize];
            if query(ndev, devices.as_mut_ptr(), &mut ndev) != CL_SUCCESS {
                continue;
            }
            for dev in devices {
                let name = device_string(get_info, dev, CL_DEVICE_NAME);
                let vendor = device_string(get_info, dev, CL_DEVICE_VENDOR);
                out.push((dev as usize, name, vendor));
            }
        }
        (!out.is_empty()).then_some(out)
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
        ctx.devices.first().map(|(d, _, _)| *d).unwrap_or(0)
    }

    dl_ports!(context, list_devices, handle, passthrough_measure);

    // ── L4 OpenCL C 内核：opencl.toml 内嵌桥 → native 通用工厂 ──────────────
    //
    // L3 仍走上方 libloading 直读系统 ICD（全平台可用）；L4 由 native 引擎编译并
    // 装载 opencl.toml 内嵌桥。Intel 核显大矩阵命中 sgemm_xe（128×64 tile /
    // 8×8 每线程 / BK=16 / SG8 / 1D N-fastest swizzle），小矩阵与其他厂商由桥内
    // 降级到 baseline / sgemm_block；细粒度 SVM 设备上输入输出走 CPU memcpy 零拷贝。

    use super::native;
    use crate::api::Kernel;
    use crate::device::registry::KernelEntry;
    use crate::dtype::DType;
    use crate::shape::MemoryLayout;

    native_l4! { backend = "opencl", field = opencl, factory = opencl_factory, map = opencl_map, cache = OPENCL_MAP, devices = opencl_devices, list = list_devices }

    #[cfg(test)]
    mod tests {
        use super::*;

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
            // 厂商断言按本机实际硬件门控（与 opencl_driver_real_handle 同款守卫）：
            // 仅当 OpenCL 枚举到 Intel 设备时校验其入列；Apple 等其他平台无 Intel，跳过。
            if ctx.devices.iter().any(|(_, _, v)| vendor_name(v) == "intel") {
                assert!(devices.iter().any(|d| d.id.vendor.as_str() == "intel"), "应含 Intel 核显");
            }
        });

        crate::rstest!(opencl_driver_real_handle, [] {
            let Some(ctx) = context() else { return };
            if !ctx.devices.iter().any(|(_, _, v)| vendor_name(v) == "intel") {
                return;
            }
            let driver = VendorDriver { ownership: vt::gpu_ownership("intel"), ctx: Some(ctx), handle, destroy: None };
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
                ownership: vt::gpu_ownership("intel"),
                ctx: Some(ctx),
                version: "OpenCL".to_string(),
                measure: passthrough_measure,
            };
            assert_eq!(fw.info(&intel_gpu()).expect("info").driver_version.as_deref(), Some("OpenCL"));
            assert_eq!(fw.health(&intel_gpu()).expect("health"), Health::Healthy);
        });

        // ── L4：opencl.toml 内嵌桥真机对拍（无设备 / 无编译器时跳过）──────────

        /// 桥内首块 GPU；无 OpenCL 设备或本机无 C++ 编译器时为 None（测试跳过）。
        fn bridge_gpu() -> Option<DeviceId> {
            let ctx = native::ctx("opencl")?;
            native::enumerate(&ctx.bridge, vendor_name)
                .first()
                .map(|d| d.id.clone())
        }

        use super::super::vendor_test as vt;

        // 六栈同体电池（缓冲回环 / 索引 GEMM / 配置事实源 / f32 与 fp16 矩阵乘 / 生产装配）。
        // f32 档覆盖 baseline 小矩阵 / sgemm_xe fast 路径（128×64×64 整块 tile）/ 边界路径（127×129×33 非对齐）；
        // f16 档 (128,16,32) 对齐命中 sgemm_xe_f16、(3,7,5) 走桥内转 fp32 回退；生产精确键仅挂 gpu:intel:0（gate）。
        native_stack! {
            backend = "opencl", vendor = "intel", symbol = "sgemmXe",
            field = opencl, factory = opencl_factory, map = opencl_map,
            ctx = native::ctx("opencl"), battery_device = bridge_gpu(),
            tol = 1e-3, shapes = vt::GEMM_SHAPES,
            gen = (|i: usize| ((i * 7 % 13) as f32 - 6.0) / 8.0, |i: usize| ((i * 5 % 11) as f32 - 5.0) / 6.0),
            hgemm = [(128, 16, 32), (3, 7, 5)], gate = Some("intel"),
            battery = (opencl_map_is_config_driven, opencl_buffer_roundtrip, opencl_sgemm_idx_matches_reference,
                       opencl_matmul_matches_reference, opencl_hgemm_matches_reference, opencl_production_assembly_wires_gpu_and_cpu)
        }
    }
}

#[cfg(feature = "rocm")]
mod rocm {
    // ── AMD ROCm 绑定族（HIP C ABI，libloading 共用装载器）──────────────────────────
    //
    // 与 CUDA 同构：hipGetDeviceCount → 逐 ordinal hipDeviceGetName。win 无 AMD 设备，
    // 本端「先配好、后验证」：枚举路径真实走 HIP C ABI，设备缺失时 context() 安全返回 None。
    // L4 说明：rocBLAS 为 C ABI 可再接，但当前机器无 ROCm，暂不接算子（不伪接通）。

    use super::libload::entry;
    use super::*;
    use crate::identity::Vendor;
    use std::ffi::c_char;

    type HipError = i32;
    const HIP_SUCCESS: HipError = 0;

    abi! {
        FnGetDeviceCount = fn(*mut i32) -> HipError;
        FnGetDeviceName = fn(*mut c_char, i32, i32) -> HipError;
    }

    /// 进程级 ROCm GPU 设备快照：型号列表（ordinal = 下标）。
    pub(crate) struct RocmCtx {
        names: Vec<String>,
    }

    /// 一次性装载：dlopen + HIP 枚举型号；无运行库 / 无设备返回 None。
    fn load() -> Option<RocmCtx> {
        Some(RocmCtx {
            names: enumerate()?,
        })
    }

    dl_ctx!(RocmCtx, load());

    fn enumerate() -> Option<Vec<String>> {
        let lib = super::libload::library("rocm")?;
        let e = entry("rocm")?;
        let count_sym = e.probe_symbols.get("count")?;
        let name_sym = e.probe_symbols.get("name")?;
        let count: FnGetDeviceCount = ffi!(super::native::symbol, &lib, count_sym.as_bytes())?;
        let name: FnGetDeviceName = ffi!(super::native::symbol, &lib, name_sym.as_bytes())?;
        let mut n = 0i32;
        if ffi!(count, &mut n) != HIP_SUCCESS || n <= 0 {
            return None;
        }
        let mut names = Vec::with_capacity(n as usize);
        for i in 0..n {
            let mut buf = [0i8; 256];
            if ffi!(name, buf.as_mut_ptr(), buf.len() as i32, i) != HIP_SUCCESS {
                continue;
            }
            names.push(c_str(&buf));
        }
        (!names.is_empty()).then_some(names)
    }

    fn list_devices(ctx: &RocmCtx) -> Vec<DetectedDevice> {
        let vendor = entry("rocm")
            .and_then(|e| e.vendor.as_deref())
            .unwrap_or("amd");
        ctx.names
            .iter()
            .enumerate()
            .map(|(i, name)| DetectedDevice {
                id: DeviceId::gpu(Vendor::new(vendor), i as u32),
                model: Some(name.clone()),
            })
            .collect()
    }

    /// 首设备 ordinal+1（与 CUDA 同口径）；无设备时 context 已为 None，不会命中。
    fn handle(ctx: &RocmCtx) -> usize {
        placeholder_handle(ctx.names.len())
    }

    dl_ports!(context, list_devices, handle, passthrough_measure);
}

#[cfg(feature = "vulkan")]
mod vulkan {
    // ── Vulkan 绑定族（C ABI 枚举层，libloading 共用装载器）────────────────────────
    //
    // L3 设备层真实接通：vkCreateInstance → vkEnumeratePhysicalDevices →
    // vkGetPhysicalDeviceProperties 取 vendorID + deviceName。L4 明确不接：Vulkan 生态
    // 无 BLAS C ABI（必须手写 GLSL/SPIR-V 着色器），违背零手写着色器约束，故只做枚举。

    use super::libload::entry;
    use super::*;
    use crate::identity::Vendor;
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

    impl VkPhysicalDeviceProperties {
        /// 全字段零值：Vulkan 以出参填充，调用前清零即满足 C ABI 期望的初始状态。
        fn zeroed() -> Self {
            Self {
                api_version: 0,
                driver_version: 0,
                vendor_id: 0,
                device_id: 0,
                device_type: 0,
                device_name: [0; 256],
                _tail: [0; 1024],
            }
        }
    }

    abi! {
        FnCreateInstance = fn(
            *const VkInstanceCreateInfo,
            *const c_void,
            *mut VkInstance,
        ) -> VkResult;
        FnDestroyInstance = fn(VkInstance, *const c_void) -> ();
        FnEnumeratePhysicalDevices = fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
        FnGetPhysicalDeviceProperties = fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties) -> ();
    }

    /// 进程级 Vulkan GPU 设备快照：(vendorID, 型号)。句柄不跨 instance 存活，故只存元数据。
    pub(crate) struct VulkanCtx {
        devices: Vec<(u32, String)>,
    }

    /// 一次性装载：建 instance → 枚举物理设备 → 取 vendorID/型号；失败销毁 instance 返回 None。
    fn load() -> Option<VulkanCtx> {
        Some(VulkanCtx {
            devices: enumerate()?,
        })
    }

    dl_ctx!(VulkanCtx, load());

    fn vendor_of(id: u32) -> &'static str {
        entry("vulkan")
            .and_then(|e| {
                e.vendor_ids
                    .iter()
                    .find(|(v, _)| *v == id)
                    .map(|(_, s)| s.as_str())
            })
            .unwrap_or("unknown")
    }

    fn enumerate() -> Option<Vec<(u32, String)>> {
        let lib = super::libload::library("vulkan")?;
        let e = entry("vulkan")?;
        let instance_sym = e.driver_symbols.get("instance")?;
        let destroy_sym = e.driver_symbols.get("destroy")?;
        let ids_sym = e.probe_symbols.get("ids")?;
        let props_sym = e.probe_symbols.get("props")?;
        let create_instance: FnCreateInstance =
            ffi!(super::native::symbol, &lib, instance_sym.as_bytes())?;
        let destroy_instance: FnDestroyInstance =
            ffi!(super::native::symbol, &lib, destroy_sym.as_bytes())?;
        let enumerate_devs: FnEnumeratePhysicalDevices =
            ffi!(super::native::symbol, &lib, ids_sym.as_bytes())?;
        let get_props: FnGetPhysicalDeviceProperties =
            ffi!(super::native::symbol, &lib, props_sym.as_bytes())?;

        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: c"llm".as_ptr(),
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
        if ffi!(
            create_instance,
            &create_info,
            std::ptr::null(),
            &mut instance
        ) != VK_SUCCESS
        {
            return None;
        }
        let mut n = 0u32;
        if ffi!(enumerate_devs, instance, &mut n, std::ptr::null_mut()) != VK_SUCCESS || n == 0 {
            ffi!(destroy_instance, instance, std::ptr::null());
            return None;
        }
        let mut devs: Vec<VkPhysicalDevice> = vec![std::ptr::null_mut(); n as usize];
        if ffi!(enumerate_devs, instance, &mut n, devs.as_mut_ptr()) != VK_SUCCESS {
            ffi!(destroy_instance, instance, std::ptr::null());
            return None;
        }
        let mut out = Vec::with_capacity(n as usize);
        for dev in devs {
            let mut props = VkPhysicalDeviceProperties::zeroed();
            ffi!(get_props, dev, &mut props);
            out.push((props.vendor_id, c_str(&props.device_name)));
        }
        ffi!(destroy_instance, instance, std::ptr::null());
        (!out.is_empty()).then_some(out)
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
        placeholder_handle(ctx.devices.len())
    }

    dl_ports!(context, list_devices, handle, passthrough_measure);

    // ── L4：vulkan.toml 内嵌桥 → native 通用工厂 ──────────────────────────
    //
    // L3 仍走上方 libloading 直读系统 Vulkan loader（instance→物理设备→属性枚举）；
    // L4 由 native 引擎编译并装载 vulkan.toml 内嵌桥。桥内为 compute shader GEMM
    // （离线编译 SPIR-V 字节内嵌，运行期 vkCreateShaderModule），A/B/C 经 host
    // visible coherent 缓冲直通；f32 走 compute shader，f16 无独立 half 内核，由桥内
    // 主机转 fp32 复用 sgemm 路径再转回 half；无 softmax 符号。

    use super::native;
    use crate::api::Kernel;
    use crate::device::registry::KernelEntry;
    use crate::dtype::DType;
    use crate::shape::MemoryLayout;

    native_l4! { backend = "vulkan", field = vulkan, factory = vulkan_factory, map = vulkan_map, cache = VULKAN_MAP, devices = vulkan_devices, list = list_devices }

    #[cfg(test)]
    mod tests {
        use super::libload::vendor_name;
        use super::*;

        /// 桥内首块 GPU；无 Vulkan 设备或本机无 C++ 编译器时为 None（测试跳过）。
        fn bridge_gpu() -> Option<DeviceId> {
            let ctx = native::ctx("vulkan")?;
            native::enumerate(&ctx.bridge, vendor_name)
                .first()
                .map(|d| d.id.clone())
        }

        // 枚举层：壳上下文在位时枚举物理设备；句柄为进程内占位，不暴露原生句柄。
        crate::rstest!(vulkan_probe_enumerates_device, [] {
            if context().is_none() {
                return; // 无 Vulkan 设备跳过
            }
            let devices = VendorProbe { context, enumerate: list_devices }
                .probe()
                .expect("probe");
            assert!(!devices.is_empty(), "本机应枚举到 Vulkan 设备");
        });

        // 六栈同体电池（缓冲回环 / 索引 GEMM / 配置事实源 / f32 与 fp16 矩阵乘 / 生产装配）。
        // f32 档按 GEMM_SHAPES 对拍枚举首块设备（双厂商 GPU 同口径）；f16 档经桥内 fp32 复用 compute shader 再转回 half。
        native_stack! {
            backend = "vulkan", vendor = "vulkan", symbol = "vkSgemm",
            field = vulkan, factory = vulkan_factory, map = vulkan_map,
            ctx = native::ctx("vulkan"), battery_device = bridge_gpu(),
            tol = 1e-3, shapes = crate::device::driver::vendor_test::GEMM_SHAPES,
            gen = (|i: usize| i as f32 + 1.0, |i: usize| i as f32 + 1.0),
            hgemm = [(64, 64, 64)], gate = None::<&str>,
            battery = (vulkan_map_is_config_driven, vulkan_buffer_roundtrip, vulkan_sgemm_idx_matches_reference,
                       vulkan_matmul_matches_reference, vulkan_hgemm_matches_reference, vulkan_production_assembly_wires_gpu_and_cpu)
        }
    }
}

#[cfg(feature = "sycl")]
mod sycl {
    // ── SYCL 绑定族：native 引擎（sycl.toml 内嵌 oneMKL 桥）→ L3 套件 ─────────────
    //
    // 无后端专属加载码：枚举 / 句柄 / 能力实测全部经 native 引擎的统一 C ABI 契约。
    // 桥源码（原生 oneMKL SYCL，非 ggml）与编译配方都在 `.cargo/device/sycl.toml`。

    use super::libload::vendor_name;
    use super::native::{self, Bridge};
    use super::*;
    use crate::api::Kernel;
    use crate::device::registry::KernelEntry;
    use crate::dtype::DType;
    use crate::identity::DeviceId;
    use crate::shape::MemoryLayout;
    use std::sync::{Arc, OnceLock};

    // ── L4 厂商预置内核：oneMKL SYCL 经 native 通用工厂（registry.sycl → 统一契约）──

    native_l4! { backend = "sycl", field = sycl, factory = sycl_factory, map = sycl_map, cache = SYCL_MAP, devices = sycl_devices, list = enumerate }

    pub(crate) struct SyclCtx {
        bridge: Arc<Bridge>,
    }

    /// 一次性装载：取 native oneMKL 桥并确认至少一台设备；无桥 / 无设备返回 None。
    fn load() -> Option<SyclCtx> {
        let bridge = native::bridge("sycl")?;
        if bridge.device_count() <= 0 {
            return None;
        }
        Some(SyclCtx { bridge })
    }

    dl_ctx!(SyclCtx, load());

    fn enumerate(ctx: &SyclCtx) -> Vec<DetectedDevice> {
        native::enumerate(&ctx.bridge, vendor_name)
    }

    fn handle(ctx: &SyclCtx) -> usize {
        let h = ctx.bridge.handle_of(0);
        if h == 0 {
            1
        } else {
            h as usize
        }
    }

    fn measure(ctx: &SyclCtx, fallback: &Capability) -> Capability {
        ctx.bridge.measure(fallback)
    }

    dl_ports!(context, enumerate, handle, measure);

    #[cfg(test)]
    mod tests {
        use super::super::vendor_test as vt;
        use super::*;

        fn gpu() -> DeviceId {
            vt::gpu("intel")
        }

        // 驱动阶梯 + 六栈同体：夹具与两段电池按一份声明展开（无 SYCL GPU 设备跳过）。
        native_stack! {
            backend = "sycl", vendor = "intel", symbol = "mklSgemm",
            field = sycl, factory = sycl_factory, map = sycl_map,
            ctx = context(), battery_device = context().map(|_| gpu()),
            tol = 1e-3, shapes = vt::GEMM_SMALL,
            gen = (|i: usize| i as f32 + 1.0, |i: usize| i as f32 + 1.0),
            hgemm = [(64, 64, 64)], gate = None::<&str>,
            battery = (sycl_map_is_config_driven, sycl_buffer_roundtrip, sycl_sgemm_idx_matches_reference,
                       sycl_matmul_matches_reference, sycl_hgemm_matches_reference, sycl_production_assembly_wires_gpu_and_cpu),
            ladder = {
                label = "SYCL", foreign = "nvidia", device = gpu(),
                caps = [],
                names = (sycl_probe_enumerates_real_device, sycl_driver_real_handle, sycl_firmware_reports_real)
            }
        }
    }
}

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

crate::cfg_any_gpu! {
    /// 端口工厂分派表：逐行 `(cfg 门, 端口模块, 绑定族[, 驱动名])`，省驱动名即仅按绑定族命中
    /// （metal 仅 `Objc2Metal` 一种绑定）。命中即返回该族端口；新增栈只加一行。
    macro_rules! port_factories {
        ($d:ident, $f:ident, $o:ident; $($(#[$cfg:meta])? $module:ident => $binding:ident $(, $name:literal)?),* $(,)?) => {
            $(
                $(#[$cfg])?
                if $d.binding == DriverBinding::$binding $(&& $d.name == $name)? {
                    return $module::ports($d, $f, $o);
                }
            )*
        };
    }

    /// 端口工厂总入口（`framework::ports_for` 对真实绑定族分派至此）；未落地族回退空端口。
    /// ROCm 仅有探测 / 驱动 / 上报三档骨架，L4 内核工厂未登记，属显式未就绪占位而非可跑内核的后端
    /// （真实 hipBLAS / 句柄绑定留 P2 接线）。
    pub(crate) fn ports(
        driver: &DriverEntry,
        firmware: Option<&FirmwareEntry>,
        ownership: &Ownership,
    ) -> Ports {
        port_factories!(
            driver, firmware, ownership;
            #[cfg(all(feature = "metal", target_vendor = "apple"))] metal => Objc2Metal,
            #[cfg(feature = "cuda")] cuda => Cudarc, "cuda",
            #[cfg(feature = "musa")] musa => Libloading, "musa",
            #[cfg(feature = "opencl")] opencl => Libloading, "opencl",
            #[cfg(feature = "rocm")] rocm => Libloading, "rocm",
            #[cfg(feature = "vulkan")] vulkan => Libloading, "vulkan",
            #[cfg(feature = "sycl")] sycl => Libloading, "sycl",
        );
        let _ = (driver, firmware, ownership);
        Ports::new(None, None, None)
    }
}

#[cfg(feature = "cuda")]
pub use cuda::{cuda_devices, cuda_factory};
#[cfg(all(feature = "metal-mps", target_vendor = "apple"))]
pub use metal::{metal_devices, metal_factory};
#[cfg(feature = "musa")]
pub use musa::{musa_devices, musa_factory};
#[cfg(feature = "opencl")]
pub use opencl::{opencl_devices, opencl_factory};
#[cfg(feature = "sycl")]
pub use sycl::{sycl_devices, sycl_factory};
#[cfg(feature = "vulkan")]
pub use vulkan::{vulkan_devices, vulkan_factory};
// ROCm 暂无 L4 内核工厂：骨架期不导出 `rocm_factory`，装配侧因此不为其登记参考以外的内核。

/// 厂商档测试共享夹具：各壳重复的「造设备 / 单条内核档案 / 装调度器 / f32 视图 / 前向取数 / 容差断言」
/// 只写一次；壳侧仅保留厂商标签、档案槽位勾选与工厂函数的差异。`#[cfg(test)]` 下进测试，release 不占产物。
#[cfg(test)]
mod vendor_test {
    // 夹具仅被各后端 feature 的测试壳引用；零后端默认构建无栈可引用，属跨 feature 条件编译常态，不视为生产死代码。
    #![allow(dead_code)]

    use crate::capability::Capability;
    use crate::device::framework::Ownership;
    use crate::device::registry::{KernelArchive, KernelEntry};
    use crate::dtype::DType;
    use crate::engine::model::Model;
    use crate::identity::{DeviceId, DeviceKind, Vendor};
    use crate::pipeline::register_kernels;
    use crate::prof::operator::OpKind;
    use crate::reference::host::read_view;
    use crate::reference::KernelFactoryFn;
    use crate::registry::Dispatcher;
    use crate::shape::MemoryLayout;
    use crate::strategy::KernelStrategy;
    use crate::tensor::TensorView;

    /// f32 GEMM 形状矩阵 `(m, k, n)`：小方形、奇数非对齐、非对齐大、对齐大。
    /// 已在 opencl / vulkan 远端真机对拍通过；其余栈按自身桥能力选用全表或小形状档。
    pub(crate) const GEMM_SHAPES: &[(usize, usize, usize)] =
        &[(2, 2, 2), (3, 5, 7), (127, 129, 33), (128, 64, 64)];

    /// 基础形状档：仅接通朴素 sgemm、未验证非对齐 / 大形状的栈桥回归用。
    pub(crate) const GEMM_SMALL: &[(usize, usize, usize)] = &[(2, 2, 2), (3, 5, 7)];

    pub(crate) fn gpu(label: &str) -> DeviceId {
        DeviceId::gpu(Vendor::new(label), 0)
    }

    /// 单厂商 GPU 归属表：驱动阶梯电池的句柄 / 固件断言共用（外厂商设备即不归属）。
    pub(crate) fn gpu_ownership(vendor: &str) -> Ownership {
        let mut ownership = Ownership::default();
        ownership
            .entry(DeviceKind::Gpu)
            .or_default()
            .insert(Box::from(vendor), Capability::default());
        ownership
    }

    /// 单条 Matmul 厂商内核档案；`fill` 勾选对应后端预置内核槽位（其余默认 `None`）。
    pub(crate) fn archive(
        backend: &str,
        name: &str,
        dtypes: Vec<DType>,
        fill: impl FnOnce(&mut KernelEntry),
    ) -> KernelArchive {
        let mut entry = KernelEntry {
            name: name.to_string(),
            kind: OpKind::Matmul,
            strategy: KernelStrategy::Vendor,
            backend: backend.to_string(),
            fallback: false,
            dtypes,
            mps: None,
            cublas: None,
            musa: None,
            sycl: None,
            opencl: None,
            vulkan: None,
        };
        fill(&mut entry);
        KernelArchive {
            kernels: vec![entry],
        }
    }

    pub(crate) fn dispatcher(
        archive: &KernelArchive,
        device: DeviceId,
        factory: KernelFactoryFn,
    ) -> Dispatcher {
        let mut dispatcher = Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
        register_kernels(
            &mut dispatcher,
            archive,
            device,
            &crate::test::fixture_frameworks(),
            factory,
        );
        dispatcher
    }

    pub(crate) fn view(device: DeviceId, dims: &[usize], elems: &[f32]) -> TensorView {
        crate::test::gpu_f32_view(device, dims, elems)
    }

    pub(crate) fn run(
        dispatcher: &Dispatcher,
        device: DeviceId,
        kind: OpKind,
        inputs: &[TensorView],
    ) -> Vec<f32> {
        let kernel = dispatcher
            .select(
                kind,
                device.clone(),
                DType::F32,
                MemoryLayout::RowMajor,
                inputs,
            )
            .expect("select vendor kernel");
        let outs = kernel
            .forward(&crate::test::GpuCtx(device), inputs)
            .expect("forward");
        read_view::<f32>(&outs[0]).expect("read output").elems
    }

    pub(crate) fn close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        crate::test::assert_close(actual, expected, tol, label);
    }

    /// 第二张卡：本栈枚举到 ≥2 张卡时返回卡 1，否则 `None`（单卡机跳过并行电池）。
    pub(crate) fn second_card(vendor: &str) -> Option<DeviceId> {
        crate::pipeline::backend_stacks()
            .into_iter()
            .find(|(devices, _)| devices.first().is_some_and(|d| d.vendor.as_str() == vendor))
            .and_then(|(devices, _)| devices.get(1).cloned())
    }

    /// 取证放大轮数：环境变量 `LLM_PARALLEL_ROUNDS`（默认 8），供外部采样两卡同进程并发。
    fn rounds() -> usize {
        std::env::var("LLM_PARALLEL_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
    }

    /// 确定性矩阵元素：`((i·7 + salt) mod 13) / 13 − 0.5`，落在 ±0.5 便于容差对拍。
    fn signal(len: usize, salt: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 7 + salt) % 13) as f32 / 13.0 - 0.5)
            .collect()
    }

    /// 主机参考矩阵乘：`inputs` 经 ref-matmul 算出 `dims` 形状的主机 f32 视图。
    fn reference_matmul(inputs: &[TensorView], dims: &[usize]) -> TensorView {
        let cpu = DeviceId::cpu();
        let kernel = crate::reference::reference_factory(
            "ref-matmul",
            cpu.clone(),
            DType::F32,
            MemoryLayout::RowMajor,
        )
        .expect("reference matmul");
        let outs =
            crate::api::Operator::forward(&*kernel, &crate::test::GpuCtx(cpu.clone()), inputs)
                .expect("reference matmul forward");
        view(
            cpu,
            dims,
            &read_view::<f32>(&outs[0]).expect("read reference").elems,
        )
    }

    /// 双卡测试画像：单卡内核登记同口径的 fixture 框架档案 + 指定并行度 + 指定内核档案。
    fn two_card_profile(
        archive: KernelArchive,
        parallel: crate::profile::ParallelConfig,
    ) -> crate::profile::ProfileConfig {
        crate::profile::ProfileConfig {
            frameworks: crate::test::fixture_frameworks(),
            kernels: archive,
            parallel,
            ..Default::default()
        }
    }

    /// 进程内双卡张量并行：画像 `tensor_world = 2` 装配后，卡 0 上下文的矩阵乘选到跨卡
    /// 分片内核，两卡并发计算；结果对拍参考实现，并以卡 1 单卡内核复核绑卡对非 0 号卡生效。
    pub(crate) fn tensor_parallel_two_cards(vendor: &str, archive: KernelArchive, tol: f32) {
        let Some(card1) = second_card(vendor) else {
            return;
        };
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let profile = two_card_profile(
            archive,
            crate::profile::ParallelConfig {
                tensor_world: 2,
                ..Default::default()
            },
        );
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        let (m, k, n) = (257, 513, 1023);
        let inputs = [
            view(card0.clone(), &[m, k], &signal(m * k, 0)),
            view(card0.clone(), &[k, n], &signal(k * n, 3)),
        ];
        let expected = read_view::<f32>(&reference_matmul(&inputs, &[m, n]))
            .expect("read expected")
            .elems;
        let ctx = crate::test::GpuCtx(card0.clone());
        for round in 0..rounds() {
            let outs = dispatcher
                .run(OpKind::Matmul, &ctx, &inputs, MemoryLayout::RowMajor)
                .unwrap_or_else(|err| panic!("tensor parallel round {round}: {err}"));
            close(
                &read_view::<f32>(&outs[0]).expect("read").elems,
                &expected,
                tol,
                "tensor parallel two cards",
            );
        }
        let outs = dispatcher
            .run(
                OpKind::Matmul,
                &crate::test::GpuCtx(card1),
                &inputs,
                MemoryLayout::RowMajor,
            )
            .expect("card 1 single kernel");
        close(
            &read_view::<f32>(&outs[0]).expect("read").elems,
            &expected,
            tol,
            "single card 1",
        );
        eprintln!(
            "[parallel] vendor={vendor} tensor_world=2 rounds={} shape=257x513x1023",
            rounds()
        );
    }

    /// 进程内双卡流水：两段线性层分别绑卡 0 / 卡 1，微批沿阶段接力（相邻阶段换卡搬运
    /// 激活），结果对拍两段参考矩阵乘，激活落在末阶段所在的卡 1。单卡机跳过。
    pub(crate) fn pipeline_two_cards(vendor: &str, archive: KernelArchive, tol: f32) {
        let Some(card1) = second_card(vendor) else {
            return;
        };
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let parallel = crate::profile::ParallelConfig {
            pipeline_world: 2,
            ..Default::default()
        };
        let profile = two_card_profile(archive, parallel);
        let mut pipe = crate::pipeline::DevicePipeline::new(
            crate::pipeline::assemble_dispatcher(&profile),
            parallel,
        );
        let (m, k, n, o) = (129, 257, 511, 65);
        let w0 = view(card0.clone(), &[k, n], &signal(k * n, 1));
        let w1 = view(card1.clone(), &[n, o], &signal(n * o, 5));
        let batch = [
            view(card0.clone(), &[m, k], &signal(m * k, 0)),
            view(card0.clone(), &[m, k], &signal(m * k, 4)),
        ];
        let native = crate::identity::Framework::native();
        pipe.bind_on(
            crate::pipeline::linear_stage(&batch[0], &w0, "stage0"),
            crate::context::Context::new(card0.clone(), native.clone()),
            DType::F32,
            MemoryLayout::RowMajor,
        )
        .expect("bind stage 0");
        pipe.bind_on(
            crate::pipeline::linear_stage(&batch[0], &w1, "stage1"),
            crate::context::Context::new(card1.clone(), native),
            DType::F32,
            MemoryLayout::RowMajor,
        )
        .expect("bind stage 1");
        let expected: Vec<Vec<f32>> = batch
            .iter()
            .map(|x| {
                let y = reference_matmul(&[x.clone(), w0.clone()], &[m, n]);
                read_view::<f32>(&reference_matmul(&[y, w1.clone()], &[m, o]))
                    .expect("read expected")
                    .elems
            })
            .collect();
        for round in 0..rounds() {
            let outs = pipe
                .forward_batch(batch.iter().map(|x| vec![x.clone()]).collect(), None)
                .unwrap_or_else(|err| panic!("pipeline round {round}: {err}"));
            for (out, expected) in outs.iter().zip(&expected) {
                close(
                    &read_view::<f32>(&out[0]).expect("read").elems,
                    expected,
                    tol,
                    "pipeline two cards",
                );
                assert_eq!(out[0].storage().device(), card1);
            }
        }
        eprintln!(
            "[parallel] vendor={vendor} pipeline_world=2 stages=2 microbatches=2 rounds={}",
            rounds()
        );
    }

    /// 并发压测：多条线程同时在同一对卡上各建一条张量并行分派与一条双卡流水，形状各异、
    /// 逐轮对拍参考实现——复核线程绑卡、按卡隔离的句柄与复用缓冲在并发下互不串扰。单卡机跳过。
    pub(crate) fn parallel_stress_two_cards(vendor: &str, archive: KernelArchive, tol: f32) {
        let Some(card1) = second_card(vendor) else {
            return;
        };
        const WORKERS: usize = 6;
        const ROUNDS: usize = 4;
        let shapes = [(97, 129, 65), (64, 193, 80), (33, 65, 257)];
        let workers: Vec<std::thread::JoinHandle<()>> = (0..WORKERS)
            .map(|worker| {
                let (archive, card0, card1) = (
                    archive.clone(),
                    DeviceId::gpu(Vendor::new(vendor), 0),
                    card1.clone(),
                );
                std::thread::spawn(move || {
                    stress_worker(
                        &card0,
                        &card1,
                        archive,
                        tol,
                        shapes[worker % shapes.len()],
                        ROUNDS,
                    )
                })
            })
            .collect();
        workers
            .into_iter()
            .for_each(|worker| worker.join().expect("stress worker"));
        eprintln!("[parallel] vendor={vendor} stress workers={WORKERS} rounds={ROUNDS} tp+pp");
    }

    /// 单个压测线程：`m×k×n` 张量并行与 `k→n→33` 双卡流水各跑 `rounds` 轮，全部对拍参考实现。
    fn stress_worker(
        card0: &DeviceId,
        card1: &DeviceId,
        archive: KernelArchive,
        tol: f32,
        (m, k, n): (usize, usize, usize),
        rounds: usize,
    ) {
        let (tensor, pipeline) = (
            crate::profile::ParallelConfig {
                tensor_world: 2,
                ..Default::default()
            },
            crate::profile::ParallelConfig {
                pipeline_world: 2,
                ..Default::default()
            },
        );
        let dispatcher =
            crate::pipeline::assemble_dispatcher(&two_card_profile(archive.clone(), tensor));
        let inputs = [
            view(card0.clone(), &[m, k], &signal(m * k, 0)),
            view(card0.clone(), &[k, n], &signal(k * n, 3)),
        ];
        let expected =
            read_view::<f32>(&reference_matmul(&inputs, &[m, n])).expect("read expected");
        let ctx = crate::test::GpuCtx(card0.clone());
        for _ in 0..rounds {
            let outs = dispatcher
                .run(OpKind::Matmul, &ctx, &inputs, MemoryLayout::RowMajor)
                .expect("stress tensor parallel");
            close(
                &read_view::<f32>(&outs[0]).expect("read").elems,
                &expected.elems,
                tol,
                "stress tensor parallel",
            );
        }

        let mut pipe = crate::pipeline::DevicePipeline::new(
            crate::pipeline::assemble_dispatcher(&two_card_profile(archive, pipeline)),
            pipeline,
        );
        let (o, native) = (33, crate::identity::Framework::native());
        let (w0, w1) = (
            view(card0.clone(), &[k, n], &signal(k * n, 1)),
            view(card1.clone(), &[n, o], &signal(n * o, 5)),
        );
        pipe.bind_on(
            crate::pipeline::linear_stage(&inputs[0], &w0, "stage0"),
            crate::context::Context::new(card0.clone(), native.clone()),
            DType::F32,
            MemoryLayout::RowMajor,
        )
        .expect("bind stage 0");
        pipe.bind_on(
            crate::pipeline::linear_stage(&inputs[0], &w1, "stage1"),
            crate::context::Context::new(card1.clone(), native),
            DType::F32,
            MemoryLayout::RowMajor,
        )
        .expect("bind stage 1");
        let stage0 = reference_matmul(&[inputs[0].clone(), w0], &[m, n]);
        let expected = read_view::<f32>(&reference_matmul(&[stage0, w1], &[m, o]))
            .expect("read expected")
            .elems;
        for _ in 0..rounds {
            let outs = pipe
                .forward_batch(vec![vec![inputs[0].clone()]], None)
                .expect("stress pipeline");
            close(
                &read_view::<f32>(&outs[0][0]).expect("read").elems,
                &expected,
                tol,
                "stress pipeline",
            );
        }
    }

    /// 常驻 GEMM 对拍通用骨架（W-4 常驻 / W-5 f16 / W-6 列并行，f32/f16 × 单卡/列并行四组合）：
    /// `bind(b)` 一次后多轮 `forward(x)` 与主机参考矩阵乘逐元素一致，覆盖 M=1 解码形状；物化、选择、
    /// 绑定与逐轮断言仅在 `f16` 处各分派一次，f32 容差取 `tol`，f16 固定相对容差 5e-2（hgemm 口径）；
    /// 桥缺常驻符号时 `Ok(None)` 跳过。入口由 `native_parity!` 的 `residents` 段直接驱动。
    pub(crate) fn resident_parity_core(
        vendor: &str,
        archive: KernelArchive,
        tol: f32,
        f16: bool,
        tp2: bool,
        shapes: &[(usize, usize, usize)],
        tag: &'static str,
    ) {
        if tp2 && second_card(vendor).is_none() {
            return;
        }
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let profile = two_card_profile(
            archive,
            if tp2 {
                crate::profile::ParallelConfig {
                    tensor_world: 2,
                    ..Default::default()
                }
            } else {
                Default::default()
            },
        );
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        for &(m, k, n) in shapes {
            let (a, b, expected) = if f16 {
                f16_pair(&card0, m, k, n)
            } else {
                f32_pair(&card0, m, k, n)
            };
            let kernel = match dispatcher.select(
                OpKind::Matmul,
                card0.clone(),
                if f16 { DType::F16 } else { DType::F32 },
                MemoryLayout::RowMajor,
                &[a.clone(), b.clone()],
            ) {
                Ok(kernel) => kernel,
                Err(_) => {
                    eprintln!("[{tag}] {vendor}: 无可用内核，跳过 shape={m}x{k}x{n}");
                    continue;
                }
            };
            let Some(bound) = kernel.bind(&b).expect("bind") else {
                eprintln!("[{tag}] {vendor}: 桥缺常驻符号，跳过 shape={m}x{k}x{n}");
                continue;
            };
            let ctx = crate::test::GpuCtx(card0.clone());
            for round in 0..rounds() {
                let out = bound
                    .forward(&ctx, &a)
                    .unwrap_or_else(|err| panic!("{tag} round {round}: {err}"));
                if f16 {
                    assert_f16_close(&out[0], &expected, tag);
                } else {
                    close(
                        &read_view::<f32>(&out[0]).expect("read resident").elems,
                        &expected,
                        tol,
                        tag,
                    );
                }
            }
            eprintln!(
                "[{tag}] vendor={vendor} shape={m}x{k}x{n} rounds={}",
                rounds()
            );
        }
    }

    /// f32 对拍视图对 + oracle：与 `f16_pair` 同构，信号填充直走主机 f32 参考。
    fn f32_pair(
        card: &DeviceId,
        m: usize,
        k: usize,
        n: usize,
    ) -> (TensorView, TensorView, Vec<f32>) {
        let inputs = [
            view(card.clone(), &[m, k], &signal(m * k, 0)),
            view(card.clone(), &[k, n], &signal(k * n, 3)),
        ];
        let expected = read_view::<f32>(&reference_matmul(&inputs, &[m, n]))
            .expect("read expected")
            .elems;
        let [a, b] = inputs;
        (a, b, expected)
    }

    /// f16 对拍视图对 + f32 oracle：A/B 信号填充转 u16 位模式，oracle 走主机 f32 参考。
    fn f16_pair(
        card: &DeviceId,
        m: usize,
        k: usize,
        n: usize,
    ) -> (TensorView, TensorView, Vec<f32>) {
        use crate::dtype::float::f32_to_f16;
        let a32 = signal(m * k, 0);
        let b32 = signal(k * n, 3);
        let ah: Vec<u16> = a32.iter().map(|&x| f32_to_f16(x)).collect();
        let bh: Vec<u16> = b32.iter().map(|&x| f32_to_f16(x)).collect();
        let a = crate::tensor::TensorView::contiguous(
            crate::storage::Storage::from_host_u16(ah, card.clone()),
            crate::shape::Shape::new(&[m, k]),
        )
        .expect("a view");
        let b = crate::tensor::TensorView::contiguous(
            crate::storage::Storage::from_host_u16(bh, card.clone()),
            crate::shape::Shape::new(&[k, n]),
        )
        .expect("b view");
        let expected = read_view::<f32>(&reference_matmul(
            &[
                view(card.clone(), &[m, k], &a32),
                view(card.clone(), &[k, n], &b32),
            ],
            &[m, n],
        ))
        .expect("read expected")
        .elems;
        (a, b, expected)
    }

    /// f16 输出对拍断言：主机字节按 u16 小端解码，相对容差 5e-2（hgemm 对拍同口径）。
    fn assert_f16_close(out: &TensorView, expected: &[f32], label: &str) {
        use crate::dtype::float::f16_to_f32;
        let bytes = out.storage().host_bytes().expect("host output");
        let actual: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(actual.len(), expected.len());
        for (i, (x, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (x - e).abs() <= 5e-2 * e.abs().max(1.0),
                "index {}: {label} {} vs reference {}",
                i,
                x,
                e
            );
        }
    }

    /// 量化权重常驻对拍：按随仓注册表 `cuda-mmq` / `musa-mmq` 键以权重量化精度选核，权重打包字节
    /// `bind` 一次常驻，每轮只传 f32 激活走 `llm_mmq_idx`；oracle 为同调度器在 cpu 上选到的
    /// `ref-qmatmul`。无状态（权重每轮重传）与常驻两种前向都对拍，并计时取证常驻收益。
    pub(crate) fn mmq_resident_parity(vendor: &str, _archive: KernelArchive, tol: f32) {
        let shipped = crate::profile::ProfileConfig::load_shipped().expect("shipped profile");
        let profile = crate::profile::ProfileConfig {
            frameworks: crate::test::fixture_frameworks(),
            parallel: Default::default(),
            ..shipped
        };
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let cpu = DeviceId::cpu();
        for (dtype, m, k, n) in [
            (DType::Q4_0, 1, 512, 512),
            (DType::Q4_0, 4, 512, 512),
            (DType::Q6_K, 1, 1024, 512),
            (DType::Q8_0, 16, 256, 256),
            (DType::Q4_0, 64, 512, 512),
            (DType::Q4_0, 128, 1024, 1024),
        ] {
            let a = view(card0.clone(), &[m, k], &signal(m * k, 0));
            let packed = crate::dtype::codec::quantize(dtype, &signal(k * n, 3)).expect("quantize");
            let b = crate::tensor::TensorView::contiguous(
                crate::storage::Storage::from_host(packed, dtype, cpu.clone()),
                crate::shape::Shape::new(&[k, n]),
            )
            .expect("packed weight view");
            let inputs = [a.clone(), b.clone()];
            let oracle = dispatcher
                .select(
                    OpKind::Matmul,
                    cpu.clone(),
                    dtype,
                    MemoryLayout::RowMajor,
                    &inputs,
                )
                .expect("reference quant matmul");
            let expected = read_view::<f32>(
                &oracle
                    .forward(&crate::test::GpuCtx(cpu.clone()), &inputs)
                    .expect("oracle forward")[0],
            )
            .expect("read oracle")
            .elems;
            let kernel = match dispatcher.select(
                OpKind::Matmul,
                card0.clone(),
                dtype,
                MemoryLayout::RowMajor,
                &inputs,
            ) {
                Ok(kernel) => kernel,
                Err(err) => {
                    eprintln!(
                        "[mmq-resident] {vendor}: 无 {dtype} 内核（{err}），跳过 shape={m}x{k}x{n}"
                    );
                    continue;
                }
            };
            let bound = kernel
                .bind(&b)
                .expect("quant bind")
                .expect("llm_mmq_idx resident path");
            let ctx = crate::test::GpuCtx(card0.clone());
            let stateless = || {
                read_view::<f32>(&kernel.forward(&ctx, &inputs).expect("stateless mmq")[0])
                    .expect("read stateless")
                    .elems
            };
            let resident = || {
                read_view::<f32>(&bound.forward(&ctx, &a).expect("resident mmq")[0])
                    .expect("read resident")
                    .elems
            };
            close(&stateless(), &expected, tol, "mmq stateless");
            close(&resident(), &expected, tol, "mmq resident");
            let rounds = rounds();
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(stateless());
            }
            let t_stateless = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(resident());
            }
            let t_resident = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            eprintln!(
                "[mmq-resident] vendor={vendor} dtype={dtype} shape={m}x{k}x{n} stateless={t_stateless:.0}us resident={t_resident:.0}us rounds={rounds}"
            );
        }
    }

    /// 线性层常驻消费对拍：`Linear::bind_resident` 绑定后 `forward_one` 多轮走常驻前向，
    /// 输出与参考矩阵乘 + 偏置逐元素一致；未绑定时同层同输入输出一致（回退无状态）。
    pub(crate) fn linear_resident_parity(vendor: &str, archive: KernelArchive, tol: f32) {
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let mut dispatcher =
            crate::pipeline::assemble_dispatcher(&two_card_profile(archive, Default::default()));
        // 偏置 Add 走参考兜底：本卡登记参考内核（选核链厂商档仍优先于参考档）。
        crate::pipeline::register_reference(&mut dispatcher, card0.clone());
        let (m, k, n) = (4, 4096, 4096);
        let x = view(card0.clone(), &[m, k], &signal(m * k, 0));
        let w = view(card0.clone(), &[k, n], &signal(k * n, 3));
        let bias = view(card0.clone(), &[n], &signal(n, 5));
        let probe = dispatcher.select(
            OpKind::Matmul,
            card0.clone(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[x.clone(), w.clone()],
        );
        let Ok(kernel) = probe else {
            eprintln!("[linear-resident] {vendor}: 无可用内核，跳过");
            return;
        };
        if kernel.strategy() != KernelStrategy::Vendor {
            eprintln!("[linear-resident] {vendor}: 未命中厂商 GPU 内核，跳过");
            return;
        }
        let expected = {
            let mm = read_view::<f32>(&reference_matmul(&[x.clone(), w.clone()], &[m, n])).unwrap();
            let b = read_view::<f32>(&bias).unwrap();
            let mut out = mm.elems;
            for row in out.chunks_exact_mut(n) {
                for (v, &b) in row.iter_mut().zip(&b.elems) {
                    *v += b;
                }
            }
            out
        };
        let layer = crate::nn::basic::Linear::new(
            "resident-linear",
            crate::prof::parameter::Parameter::trainable("w", w),
            Some(crate::prof::parameter::Parameter::frozen("b", bias)),
        )
        .expect("linear builds");
        let ctx = crate::test::GpuCtx(card0.clone());
        use crate::nn::layer::Layer;
        layer.bind_resident(&ctx, &dispatcher, &x).expect("bind");
        for round in 0..rounds() {
            let out = layer
                .forward_one(&ctx, &dispatcher, &x)
                .unwrap_or_else(|err| panic!("linear resident round {round}: {err}"));
            close(
                &read_view::<f32>(&out).expect("read linear").elems,
                &expected,
                tol,
                "linear resident matmul",
            );
        }
        eprintln!("[linear-resident] vendor={vendor} rounds={}", rounds());
    }

    /// fp 权重常驻整树对拍：按随仓出厂模型树（`stack_spec` + 参考袋）装配整条 forward，
    /// 同一棵树先无绑定（无状态，fp 权重每轮重传）后 `bind_resident`（权重驻卡，每轮只搬
    /// 激活）双轨对拍输出一致并计时取证；`resident_ops` 计数断言块内矩阵乘全部驻卡——
    /// 容器递归接线断链时两轨同为无状态、数值仍一致但计数归零，此断言即防假绿。
    pub(crate) fn fp_resident_model_parity(vendor: &str, _archive: KernelArchive, tol: f32) {
        let shipped = crate::profile::ProfileConfig::load_shipped().expect("shipped profile");
        let profile = crate::profile::ProfileConfig {
            frameworks: crate::test::fixture_frameworks(),
            parallel: Default::default(),
            ..shipped
        };
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let ctx = crate::test::GpuCtx(card0.clone());
        let arch = crate::nn::load_shipped_model_arch()
            .expect("shipped arch loads")
            .expect("shipped arch section present");
        let spec = crate::nn::stack_spec(&arch);
        let archive = crate::nn::NnArchive {
            layers: vec![spec.clone()],
            families: vec![],
        };
        let bag = crate::nn::reference_bag(&archive).expect("reference bag");
        let registry = crate::nn::builtin_registry();
        let root = crate::nn::assemble(&registry, &spec, &bag).expect("assemble stack");
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        // CPU 参考 oracle：同档案同袋装箱，出口为末位序列行 logits；两轨都对它、互为参照，
        // 不双倍容差陷阱。
        let oracle_model =
            crate::engine::model::AssembledModel::host_reference_archive(&archive, &bag)
                .expect("cpu oracle model");
        let vocab = arch.vocab;
        // 每层 5 路矩阵乘（in/out/gate/up/down）+ unembed；归一化 / 混频 / 嵌入无矩阵乘。
        let expected_ops = 1 + 5 * arch.layers;
        for seq in [1usize, 16] {
            let ids: Vec<u32> = (0..seq as u32).map(|i| i % 2).collect();
            let ids_view = {
                let mut bytes = Vec::with_capacity(seq * 4);
                for &id in &ids {
                    bytes.extend_from_slice(&(id as i32).to_le_bytes());
                }
                crate::tensor::TensorView::contiguous(
                    crate::storage::Storage::from_host(
                        bytes,
                        crate::dtype::DType::I32,
                        card0.clone(),
                    ),
                    crate::shape::Shape::new(&[seq]),
                )
                .expect("ids view")
            };
            let stateless = || {
                read_view::<f32>(
                    &root
                        .forward(&ctx, &dispatcher, std::slice::from_ref(&ids_view))
                        .expect("stateless tree")[0],
                )
                .expect("read stateless")
                .elems
            };
            let oracle = || {
                read_view::<f32>(
                    &oracle_model
                        .forward(&ids, vocab)
                        .expect("cpu oracle forward"),
                )
                .expect("read oracle")
                .elems
            };
            // 末位序列行对拍：树输出 [seq, vocab] 与 oracle [vocab] 都截最后一行。
            let last_row = |out: &[f32]| out[out.len() - vocab..].to_vec();
            let expected = oracle();
            let before = stateless();
            close(
                &last_row(&before),
                &expected,
                tol,
                "fp stateless tree vs cpu oracle",
            );
            // 无状态计时必须在 bind 之前：绑定后槽位常驻，同一闭包即走常驻轨。
            let rounds = rounds();
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(stateless());
            }
            let t_stateless = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            root.bind_resident(&ctx, &dispatcher, &ids_view)
                .expect("bind resident tree");
            let bound = root.resident_ops(&card0);
            let resident = || {
                read_view::<f32>(
                    &root
                        .forward(&ctx, &dispatcher, std::slice::from_ref(&ids_view))
                        .expect("resident tree")[0],
                )
                .expect("read resident")
                .elems
            };
            close(
                &last_row(&resident()),
                &expected,
                tol,
                "fp resident tree vs cpu oracle",
            );
            assert_eq!(
                bound, expected_ops,
                "{vendor} seq={seq}: 常驻覆盖 {bound}/{expected_ops}，块内 fp 矩阵乘未全部驻卡"
            );
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(resident());
            }
            let t_resident = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            eprintln!(
                "[fp-resident] vendor={vendor} seq={seq} layers={} stateless={t_stateless:.0}us resident={t_resident:.0}us speedup={:.2}x resident_ops={bound}/{expected_ops} rounds={rounds}",
                arch.layers,
                t_stateless / t_resident
            );
        }
    }

    /// 真实尺寸 fp 权重整树常驻对照：合成 4 层 4096×4096 f32 树（出厂微型模型不体现
    /// 权重重传成本），无状态 vs 常驻双轨计时 + 首层输出对 CPU 参考 oracle（链式树
    /// 条件数爆炸，树级只锚首层；余下双轨互对）。`resident_ops == 层数` 断言防假绿。
    pub(crate) fn fp_resident_large_parity(vendor: &str, _archive: KernelArchive, tol: f32) {
        use crate::nn::layer::Layer;
        let shipped = crate::profile::ProfileConfig::load_shipped().expect("shipped profile");
        let profile = crate::profile::ProfileConfig {
            frameworks: crate::test::fixture_frameworks(),
            parallel: Default::default(),
            ..shipped
        };
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let ctx = crate::test::GpuCtx(card0.clone());
        const LAYERS: usize = 4;
        const K: usize = 4096;
        let weights: Vec<TensorView> = (0..LAYERS)
            .map(|i| view(card0.clone(), &[K, K], &signal(K * K, i + 1)))
            .collect();
        let mut root = crate::nn::Sequential::new("large");
        for (i, w) in weights.iter().cloned().enumerate() {
            root.push(Box::new(
                crate::nn::basic::Linear::new(
                    format!("w{i}"),
                    crate::prof::parameter::Parameter::frozen("w", w),
                    None,
                )
                .expect("linear builds"),
            ));
        }
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        for seq in [1usize, 16, 64] {
            let x = view(card0.clone(), &[seq, K], &signal(seq * K, 7));
            // 首层单层 oracle 锚：链式树条件数爆炸会放大 GPU/CPU 求和序差异（4 层 4096
            // 实测相对 3.8e-3 越容差，属浮点序非正确性），故树级只锚首层、余下双轨互对。
            let anchor = read_view::<f32>(&reference_matmul(
                &[x.clone(), weights[0].clone()],
                &[seq, K],
            ))
            .expect("read anchor")
            .elems;
            let probe = crate::nn::basic::Linear::new(
                "w0",
                crate::prof::parameter::Parameter::frozen("w", weights[0].clone()),
                None,
            )
            .expect("probe builds");
            let probe_out = read_view::<f32>(
                &probe
                    .forward(&ctx, &dispatcher, std::slice::from_ref(&x))
                    .expect("probe forward")[0],
            )
            .expect("read probe")
            .elems;
            close(
                &probe_out,
                &anchor,
                tol,
                "fp resident large first-layer anchor",
            );
            let stateless = || {
                read_view::<f32>(
                    &root
                        .forward(&ctx, &dispatcher, std::slice::from_ref(&x))
                        .expect("stateless large tree")[0],
                )
                .expect("read stateless")
                .elems
            };
            let expected = stateless();
            let rounds = rounds();
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(stateless());
            }
            let t_stateless = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            root.bind_resident(&ctx, &dispatcher, &x)
                .expect("bind resident large tree");
            let bound = root.resident_ops(&card0);
            assert_eq!(
                bound, LAYERS,
                "{vendor} seq={seq}: 大权重树常驻覆盖 {bound}/{LAYERS}"
            );
            let resident = || {
                read_view::<f32>(
                    &root
                        .forward(&ctx, &dispatcher, std::slice::from_ref(&x))
                        .expect("resident large tree")[0],
                )
                .expect("read resident")
                .elems
            };
            close(&resident(), &expected, tol, "fp resident large tree");
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(resident());
            }
            let t_resident = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            eprintln!(
                "[fp-resident-large] vendor={vendor} seq={seq} layers={LAYERS} stateless={t_stateless:.0}us resident={t_resident:.0}us speedup={:.2}x resident_ops={bound}/{LAYERS} rounds={rounds}",
                t_stateless / t_resident
            );
        }
    }

    /// fp 矩阵乘内核形状扫描：同形状无状态（厂商 GEMM，权重每轮重传）vs 常驻
    /// （sgemm_idx，权重驻卡）计时 + 数值对 CPU 参考 oracle——定位两轨胜负区间
    /// （R125 发现 MUSA 手写 sgemm_idx 在 M=16 小 K 下慢于 muBLAS）。
    pub(crate) fn fp_resident_kernel_sweep(vendor: &str, _archive: KernelArchive, tol: f32) {
        use crate::strategy::KernelStrategy;
        let shipped = crate::profile::ProfileConfig::load_shipped().expect("shipped profile");
        let profile = crate::profile::ProfileConfig {
            frameworks: crate::test::fixture_frameworks(),
            parallel: Default::default(),
            ..shipped
        };
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let ctx = crate::test::GpuCtx(card0.clone());
        for (m, k, n) in [
            (1, 8, 24),
            (16, 8, 24),
            (1, 64, 256),
            (16, 64, 256),
            (1, 4096, 4096),
            (16, 4096, 4096),
        ] {
            let a = view(card0.clone(), &[m, k], &signal(m * k, 0));
            let b = view(card0.clone(), &[k, n], &signal(k * n, 3));
            let Ok(kernel) = dispatcher.select(
                OpKind::Matmul,
                card0.clone(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[a.clone(), b.clone()],
            ) else {
                eprintln!("[fp-resident-kernel] {vendor}: 无内核，跳过 {m}x{k}x{n}");
                continue;
            };
            if kernel.strategy() != KernelStrategy::Vendor {
                eprintln!("[fp-resident-kernel] {vendor}: 未命中厂商内核，跳过 {m}x{k}x{n}");
                continue;
            }
            let expected = read_view::<f32>(&reference_matmul(&[a.clone(), b.clone()], &[m, n]))
                .expect("read oracle")
                .elems;
            let stateless = || {
                read_view::<f32>(
                    &kernel
                        .forward(&ctx, &[a.clone(), b.clone()])
                        .expect("stateless")[0],
                )
                .expect("read stateless")
                .elems
            };
            close(&stateless(), &expected, tol, "fp kernel stateless");
            let Some(bound) = kernel.bind(&b).expect("bind") else {
                eprintln!("[fp-resident-kernel] {vendor}: 桥缺常驻符号，跳过 {m}x{k}x{n}");
                continue;
            };
            let resident = || {
                read_view::<f32>(&bound.forward(&ctx, &a).expect("resident")[0])
                    .expect("read resident")
                    .elems
            };
            close(&resident(), &expected, tol, "fp kernel resident");
            let rounds = rounds();
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(stateless());
            }
            let t_stateless = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(resident());
            }
            let t_resident = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            eprintln!(
                "[fp-resident-kernel] vendor={vendor} shape={m}x{k}x{n} stateless={t_stateless:.0}us resident={t_resident:.0}us speedup={:.2}x rounds={rounds}",
                t_stateless / t_resident
            );
        }
    }

    /// 层间激活 host 往返取证（R127）：双核链 `z = (x·w1)·w2` 在 4096 级权重下对比
    /// ①直连轨——`sgemm_idx(a,b1,c1)` 后 `c1` 不落 host 直接作第二层 A；②往返轨——
    /// 每层 `c.download` 回 host 再 `upload`（现 `forward_impl` 行为）。首层 `c1` 单层
    /// 对 CPU oracle（链长 1 无传播放大），两轨 `c2` 互对。直接走桥原语，不动生产接口。
    #[cfg(any(
        feature = "metal",
        feature = "sycl",
        feature = "cuda",
        feature = "musa",
        feature = "opencl",
        feature = "vulkan"
    ))]
    pub(crate) fn fp_resident_device_chain_parity(vendor: &str, _archive: KernelArchive, tol: f32) {
        use super::native::vendor::DevBuf;
        use crate::storage::{slice_as_bytes, slice_as_bytes_mut};
        let Some(ctx) = super::native::ctx(match vendor {
            "nvidia" => "cuda",
            "mthreads" => "musa",
            _ => return,
        }) else {
            eprintln!("[fp-nodev] {vendor}: 无桥，跳过");
            return;
        };
        let bridge = ctx.bridge.clone();
        bridge.bind(0);
        const K: usize = 4096;
        const BYTES_K: usize = K * K * 4;
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let w1 = signal(K * K, 1);
        let w2 = signal(K * K, 2);
        let mut b1 = DevBuf::alloc(&bridge, BYTES_K)
            .expect("alloc b1")
            .expect("b1 buffers");
        let mut b2 = DevBuf::alloc(&bridge, BYTES_K)
            .expect("alloc b2")
            .expect("b2 buffers");
        b1.upload(slice_as_bytes(&w1)).expect("upload w1");
        b2.upload(slice_as_bytes(&w2)).expect("upload w2");
        let rounds = rounds();
        for m in [1usize, 16, 64] {
            let x = signal(m * K, 7);
            let mut a = DevBuf::alloc(&bridge, m * K * 4)
                .expect("alloc a")
                .expect("a buffers");
            let mut c1 = DevBuf::alloc(&bridge, m * K * 4)
                .expect("alloc c1")
                .expect("c1 buffers");
            let mut c2 = DevBuf::alloc(&bridge, m * K * 4)
                .expect("alloc c2")
                .expect("c2 buffers");
            a.upload(slice_as_bytes(&x)).expect("upload x");
            let anchor = read_view::<f32>(&reference_matmul(
                &[
                    view(card0.clone(), &[m, K], &x),
                    view(card0.clone(), &[K, K], &w1),
                ],
                &[m, K],
            ))
            .expect("read anchor")
            .elems;
            // 直连轨：c1 不落 host，直接作第二层 A。
            let direct = |c1: &DevBuf, c2: &DevBuf| {
                bridge
                    .sgemm_idx(m, K, K, a.index(), b1.index(), c1.index())
                    .expect("first gemm");
                bridge
                    .sgemm_idx(m, K, K, c1.index(), b2.index(), c2.index())
                    .expect("second gemm");
            };
            // 往返轨：与 forward_impl 同口径——每层 download 回 host 再 upload。
            let roundtrip = |c1: &DevBuf, c2: &DevBuf| {
                let mut mid = vec![0f32; m * K];
                bridge
                    .sgemm_idx(m, K, K, a.index(), b1.index(), c1.index())
                    .expect("first gemm");
                c1.download(slice_as_bytes_mut(&mut mid))
                    .expect("mid download");
                c1.upload(slice_as_bytes(&mid)).expect("mid upload");
                bridge
                    .sgemm_idx(m, K, K, c1.index(), b2.index(), c2.index())
                    .expect("second gemm");
            };
            direct(&c1, &c2);
            let mut out = vec![0f32; m * K];
            c2.download(slice_as_bytes_mut(&mut out))
                .expect("direct download");
            let direct_out = out.clone();
            roundtrip(&c1, &c2);
            c2.download(slice_as_bytes_mut(&mut out))
                .expect("roundtrip download");
            close(&out, &direct_out, tol, "fp nodev chain c2 双轨");
            let mut first = vec![0f32; m * K];
            c1.download(slice_as_bytes_mut(&mut first))
                .expect("first download");
            close(&first, &anchor, tol, "fp nodev chain c1 oracle");
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(direct(&c1, &c2));
            }
            let t_direct = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(roundtrip(&c1, &c2));
            }
            let t_roundtrip = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            eprintln!(
                "[fp-nodev] vendor={vendor} seq={m} chain=2x{K}x{K} direct={t_direct:.0}us roundtrip={t_roundtrip:.0}us speedup={:.2}x rounds={rounds}",
                t_roundtrip / t_direct
            );
            a.release();
            c1.release();
            c2.release();
        }
        b1.release();
        b2.release();
    }

    /// 层间直连生产接线对照（R128）：合成 4×4096 纯 Linear 树，`bind_resident` 后对比
    /// ①常规 forward（常驻往返轨，每层 download+upload）②forward_resident（驻留直连 +
    /// 末层物化）双轨计时；首层单层 oracle 锚 + 双轨互对 + `resident_ops==4` 防假绿 +
    /// 驻留轨输出须已物化回主机（`host_bytes` 非空）断言。
    pub(crate) fn fp_resident_forward_resident_parity(
        vendor: &str,
        _archive: KernelArchive,
        tol: f32,
    ) {
        use crate::nn::layer::Layer;
        let shipped = crate::profile::ProfileConfig::load_shipped().expect("shipped profile");
        let profile = crate::profile::ProfileConfig {
            frameworks: crate::test::fixture_frameworks(),
            parallel: Default::default(),
            ..shipped
        };
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let ctx = crate::test::GpuCtx(card0.clone());
        const LAYERS: usize = 4;
        const K: usize = 4096;
        let weights: Vec<TensorView> = (0..LAYERS)
            .map(|i| view(card0.clone(), &[K, K], &signal(K * K, i + 1)))
            .collect();
        let mut root = crate::nn::Sequential::new("large");
        for (i, w) in weights.iter().cloned().enumerate() {
            root.push(Box::new(
                crate::nn::basic::Linear::new(
                    format!("w{i}"),
                    crate::prof::parameter::Parameter::frozen("w", w),
                    None,
                )
                .expect("linear builds"),
            ));
        }
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        for seq in [1usize, 16, 64] {
            let x = view(card0.clone(), &[seq, K], &signal(seq * K, 7));
            // 首层单层 oracle 锚（链式树条件数爆炸，树级只锚首层）。
            let anchor = read_view::<f32>(&reference_matmul(
                &[x.clone(), weights[0].clone()],
                &[seq, K],
            ))
            .expect("read anchor")
            .elems;
            let probe = crate::nn::basic::Linear::new(
                "w0",
                crate::prof::parameter::Parameter::frozen("w", weights[0].clone()),
                None,
            )
            .expect("probe builds");
            let probe_out = read_view::<f32>(
                &probe
                    .forward(&ctx, &dispatcher, std::slice::from_ref(&x))
                    .expect("probe forward")[0],
            )
            .expect("read probe")
            .elems;
            close(&probe_out, &anchor, tol, "fp fwres first-layer anchor");
            root.bind_resident(&ctx, &dispatcher, &x)
                .expect("bind resident");
            let bound = root.resident_ops(&card0);
            assert_eq!(
                bound, LAYERS,
                "{vendor} seq={seq}: 常驻覆盖 {bound}/{LAYERS}"
            );
            let regular = || {
                read_view::<f32>(
                    &root
                        .forward(&ctx, &dispatcher, std::slice::from_ref(&x))
                        .expect("regular forward")[0],
                )
                .expect("read regular")
                .elems
            };
            let expected = regular();
            let rounds = rounds();
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(regular());
            }
            let t_regular = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            let resident = || {
                let out = root
                    .forward_resident(&ctx, &dispatcher, &x)
                    .expect("resident chain forward");
                // 末层物化断言：驻留轨输出必须已回主机（host_bytes 非空）。
                assert!(
                    out.storage().host_bytes().is_some(),
                    "{vendor} seq={seq}: 驻留轨输出未物化"
                );
                read_view::<f32>(&out).expect("read resident").elems
            };
            close(&resident(), &expected, tol, "fp fwres 双轨互对");
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(resident());
            }
            let t_resident = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            eprintln!(
                "[fp-fwres] vendor={vendor} seq={seq} layers={LAYERS} regular={t_regular:.0}us resident={t_resident:.0}us speedup={:.2}x resident_ops={bound}/{LAYERS} rounds={rounds}",
                t_regular / t_resident
            );
        }
    }

    /// 混合链 + 偏置驻留对拍：树 A = Linear → Gelu → Linear（无状态层前物化切点），
    /// 树 B = Linear(bias) → Linear(bias)（驻留 matmul → 物化 → host Add）。口径与
    /// `fp_resident_forward_resident_parity` 一致：首层单层 oracle 锚 + 双轨互对 +
    /// `resident_ops==2` + 驻留轨输出物化断言，计时行前缀 `[fp-fwres-mixed]`。
    pub(crate) fn fp_resident_forward_mixed_parity(
        vendor: &str,
        _archive: KernelArchive,
        tol: f32,
    ) {
        use crate::nn::layer::Layer;
        use crate::prof::parameter::Parameter;
        let shipped = crate::profile::ProfileConfig::load_shipped().expect("shipped profile");
        let profile = crate::profile::ProfileConfig {
            frameworks: crate::test::fixture_frameworks(),
            parallel: Default::default(),
            ..shipped
        };
        let card0 = DeviceId::gpu(Vendor::new(vendor), 0);
        let ctx = crate::test::GpuCtx(card0.clone());
        const K: usize = 4096;
        let dispatcher = crate::pipeline::assemble_dispatcher(&profile);
        for seq in [1usize, 16] {
            let w1 = view(card0.clone(), &[K, K], &signal(K * K, 3));
            let w2 = view(card0.clone(), &[K, K], &signal(K * K, 5));
            let bias = view(card0.clone(), &[K], &signal(K, 9));
            let x = view(card0.clone(), &[seq, K], &signal(seq * K, 7));
            let anchor = read_view::<f32>(&reference_matmul(&[x.clone(), w1.clone()], &[seq, K]))
                .expect("read anchor")
                .elems;
            let probe =
                crate::nn::basic::Linear::new("p", Parameter::frozen("w", w1.clone()), None)
                    .expect("probe builds");
            let probe_out = read_view::<f32>(
                &probe
                    .forward(&ctx, &dispatcher, std::slice::from_ref(&x))
                    .expect("probe forward")[0],
            )
            .expect("read probe")
            .elems;
            close(
                &probe_out,
                &anchor,
                tol,
                "fp fwres-mixed first-layer anchor",
            );
            let mut mixed = crate::nn::Sequential::new("mixed");
            mixed.push(Box::new(
                crate::nn::basic::Linear::new("l0", Parameter::frozen("w", w1.clone()), None)
                    .expect("l0 builds"),
            ));
            mixed.push(Box::new(crate::nn::basic::Gelu::new("g")));
            mixed.push(Box::new(
                crate::nn::basic::Linear::new("l1", Parameter::frozen("w", w2.clone()), None)
                    .expect("l1 builds"),
            ));
            mixed
                .bind_resident(&ctx, &dispatcher, &x)
                .expect("bind mixed");
            assert_eq!(
                mixed.resident_ops(&card0),
                2,
                "{vendor} seq={seq}: 混合树常驻覆盖"
            );
            let mut biased = crate::nn::Sequential::new("biased");
            biased.push(Box::new(
                crate::nn::basic::Linear::new(
                    "b0",
                    Parameter::frozen("w", w1.clone()),
                    Some(Parameter::frozen("b", bias.clone())),
                )
                .expect("b0 builds"),
            ));
            biased.push(Box::new(
                crate::nn::basic::Linear::new(
                    "b1",
                    Parameter::frozen("w", w2.clone()),
                    Some(Parameter::frozen("b", bias.clone())),
                )
                .expect("b1 builds"),
            ));
            biased
                .bind_resident(&ctx, &dispatcher, &x)
                .expect("bind biased");
            assert_eq!(
                biased.resident_ops(&card0),
                2,
                "{vendor} seq={seq}: 偏置树常驻覆盖"
            );
            for (tag, root) in [("mixed", &mixed), ("bias", &biased)] {
                let regular = || {
                    read_view::<f32>(
                        &root
                            .forward(&ctx, &dispatcher, std::slice::from_ref(&x))
                            .expect("regular forward")[0],
                    )
                    .expect("read regular")
                    .elems
                };
                let expected = regular();
                let rounds = rounds();
                let started = std::time::Instant::now();
                for _ in 0..rounds {
                    std::hint::black_box(regular());
                }
                let t_regular = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
                let resident = || {
                    let out = root
                        .forward_resident(&ctx, &dispatcher, &x)
                        .expect("resident forward");
                    assert!(
                        out.storage().host_bytes().is_some(),
                        "{vendor} {tag} seq={seq}: 驻留轨输出未物化"
                    );
                    read_view::<f32>(&out).expect("read resident").elems
                };
                close(
                    &resident(),
                    &expected,
                    tol,
                    &format!("fp fwres-mixed {tag} 双轨互对"),
                );
                let started = std::time::Instant::now();
                for _ in 0..rounds {
                    std::hint::black_box(resident());
                }
                let t_resident = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
                eprintln!(
                    "[fp-fwres-mixed] vendor={vendor} kind={tag} seq={seq} regular={t_regular:.0}us resident={t_resident:.0}us speedup={:.2}x rounds={rounds}",
                    t_regular / t_resident
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::Vendor;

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

    // 桥档案符号契约回归网：纯文本解析 native 四族 `<stack>.toml` 内嵌 source，
    // 不触发编译 / 真机；设备族 + 缓冲族符号在位即通过，锁住回填不回退。
    crate::rstest!(native_bridge_buffer_symbols_present, [] {
        use crate::meta::archive_paths;
        use crate::std::toml::{extract, parse};

        const DEVICE: [&str; 3] = ["llm_dev_count", "llm_dev_name", "llm_dev_handle"];
        const BUFFER: [&str; 5] = [
            "llm_alloc",
            "llm_free",
            "llm_upload",
            "llm_download",
            "llm_destroy",
        ];
        let dir = archive_paths().driver.parent().expect("driver archive parent");
        for stack in ["metal", "cuda", "musa", "sycl", "vulkan", "opencl"] {
            let text = std::fs::read_to_string(dir.join(format!("{stack}.toml")))
                .expect("bridge archive");
            let table = parse(&text).expect("valid toml");
            let src: String = extract(&table, "source").expect("embedded source");
            for sym in DEVICE {
                assert!(src.contains(sym), "{stack} 缺设备符号 {sym}");
            }
            for sym in BUFFER {
                assert!(src.contains(sym), "{stack} 缺缓冲符号 {sym}");
            }
            // 定义唯一性：桥源码只在该栈真机上由 nvcc / mcc 编译，重复定义本机无编译器可拦，
            // 以文本守卫兜底（导出函数 / 结构体各只许定义一次；宏有平台条件分支的合法重复，不查）。
            let mut defined = std::collections::BTreeSet::new();
            for line in src.lines().map(str::trim) {
                let name = if let Some(rest) = line.strip_prefix("LLM_EXPORT ") {
                    rest.split('(')
                        .next()
                        .and_then(|head| head.split_whitespace().next_back())
                } else {
                    line.strip_prefix("struct ")
                        .and_then(|rest| {
                            rest.split(|c: char| c == '{' || c == ';' || c.is_whitespace())
                                .find(|token| !token.is_empty())
                        })
                };
                if let Some(name) = name {
                    assert!(defined.insert(name), "{stack} 桥重复定义 {name}");
                }
            }
            // 进程内多卡契约：cuda / musa 桥须导出线程绑卡符号，其余栈保持设备 0 语义。
            assert_eq!(
                src.contains("llm_dev_select"),
                matches!(stack, "cuda" | "musa"),
                "{stack} 选卡符号导出状态不符"
            );
        }
    });

    // sycl Windows 运行库目录回归：编译期 setvars 不继承到测试 / 服务进程，档案须显式
    // 声明 runtime_dirs，driver 加载桥前置进进程 PATH；缺失则桥间接依赖解析退 ctx None。
    crate::rstest!(sycl_windows_runtime_dirs_declared, [] {
        use crate::meta::archive_paths;
        use crate::std::toml::{extract, extract_array, parse, Table};

        let dir = archive_paths().driver.parent().expect("driver archive parent");
        let text = std::fs::read_to_string(dir.join("sycl.toml")).expect("sycl archive");
        let table = parse(&text).expect("valid toml");
        let build = extract::<&Table>(&table, "build").expect("build table");
        let windows = extract::<&Table>(build, "windows").expect("windows table");
        let dirs: Vec<String> = extract_array(windows, "runtime_dirs");
        assert!(!dirs.is_empty(), "sycl windows 须声明 runtime_dirs 供运行期 PATH 解析");
        assert!(dirs.iter().any(|d| d.contains("compiler")), "缺 compiler bin 目录");
        assert!(dirs.iter().any(|d| d.contains("mkl")), "缺 mkl bin 目录");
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
