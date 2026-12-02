// ── Intel / 通用 OpenCL 绑定族（libloading，配置读 Lib + 配置读符号名）─────────────
//
// L3 设备层经 OpenCL 运行库真实接通：dlopen driver.toml 声明的 OpenCL.dll / libOpenCL.so，
// 按配置符号名调 clGetPlatformIDs / clGetDeviceIDs / clGetDeviceInfo 枚举 GPU（含 Intel 核显）。
// L4 说明：Intel GPU 无 cuBLAS/MPS 那样的厂商预置内核 C ABI 库，零着色器前提下算子由 native
// 参考兜底（不伪接通）；如需 Intel GPU 算子加速须 OpenCL C 内核（着色器），不在配置驱动范围。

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
type FnGetDeviceIDs =
    unsafe extern "C" fn(ClPlatformId, ClDeviceType, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt;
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

fn device_string(
    get_info: &libloading::Symbol<FnGetDeviceInfo>,
    dev: ClDeviceId,
    param: u32,
) -> String {
    // SAFETY: get_info 为合法 OpenCL 符号，dev 为枚举所得设备句柄；两段式查询首查定长、
    // 次查写入按该长度分配的缓冲，返回字符串再剥尾零。
    unsafe {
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
        let get_devices: libloading::Symbol<FnGetDeviceIDs> = lib.get(ids_sym.as_bytes()).ok()?;
        let get_info: libloading::Symbol<FnGetDeviceInfo> = lib.get(info_sym.as_bytes()).ok()?;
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
            let mut ndev: ClUint = 0;
            if get_devices(
                platform,
                CL_DEVICE_TYPE_GPU,
                0,
                std::ptr::null_mut(),
                &mut ndev,
            ) != CL_SUCCESS
                || ndev == 0
            {
                continue;
            }
            let mut devices: Vec<ClDeviceId> = vec![std::ptr::null_mut(); ndev as usize];
            if get_devices(
                platform,
                CL_DEVICE_TYPE_GPU,
                ndev,
                devices.as_mut_ptr(),
                &mut ndev,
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
    let _ = firmware;
    let ctx = context();
    let version = driver
        .version
        .clone()
        .unwrap_or_else(|| "OpenCL".to_string());
    vendor_ports(
        ownership,
        ctx,
        context,
        list_devices,
        handle,
        None,
        version,
        measure,
    )
}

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
use crate::strategy::KernelStrategy;
use std::collections::HashMap;

native_l4! { backend = "opencl", field = opencl, prefix = "opencl-", factory = opencl_factory, map = opencl_map, cache = OPENCL_MAP }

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
        let driver = VendorDriver { ownership: intel_ownership(), ctx: Some(ctx), handle, destroy: None };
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
            version: "OpenCL".to_string(),
            measure,
        };
        assert_eq!(fw.info(&intel_gpu()).expect("info").driver_version.as_deref(), Some("OpenCL"));
        assert_eq!(fw.health(&intel_gpu()).expect("health"), Health::Healthy);
    });

    // ── L4：opencl.toml 内嵌桥真机对拍（无设备 / 无编译器时跳过）──────────

    use crate::device::KernelArchive;
    use crate::prof::operator::OpKind;
    use crate::reference::host::{self, read_view};
    use crate::registry::Dispatcher;
    use crate::tensor::TensorView;

    /// 桥内首块 GPU；无 OpenCL 设备或本机无 C++ 编译器时为 None（测试跳过）。
    fn bridge_gpu() -> Option<DeviceId> {
        let ctx = native::ctx("opencl")?;
        native::enumerate(&ctx.bridge, vendor_name)
            .first()
            .map(|d| d.id.clone())
    }

    fn opencl_archive() -> KernelArchive {
        KernelArchive {
            kernels: vec![KernelEntry {
                name: "opencl-matmul".to_string(),
                kind: OpKind::Matmul,
                strategy: KernelStrategy::Vendor,
                backend: "opencl".to_string(),
                fallback: false,
                dtypes: vec![DType::F32, DType::F16],
                mps: None,
                cublas: None,
                musa: None,
                sycl: None,
                opencl: Some("sgemmXe".to_string()),
                vulkan: None,
            }],
        }
    }

    fn opencl_dispatcher(device: DeviceId) -> Dispatcher {
        let mut dispatcher = Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
        crate::reference::register_kernels(
            &mut dispatcher,
            &opencl_archive(),
            device,
            &crate::test::fixture_frameworks(),
            opencl_factory,
        );
        dispatcher
    }

    fn f32_view(dims: &[usize], elems: &[f32], device: DeviceId) -> TensorView {
        crate::test::gpu_f32_view(device, dims, elems)
    }

    fn run_opencl(dispatcher: &Dispatcher, device: DeviceId, inputs: &[TensorView]) -> Vec<f32> {
        let kernel = dispatcher
            .select(
                OpKind::Matmul,
                device.clone(),
                DType::F32,
                MemoryLayout::RowMajor,
                inputs,
            )
            .expect("select opencl kernel");
        assert_eq!(kernel.strategy(), KernelStrategy::Vendor);
        let outs = kernel
            .forward(&crate::test::GpuCtx(device), inputs)
            .expect("forward");
        read_view::<f32>(&outs[0]).expect("read output").elems
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        crate::test::assert_close(actual, expected, 1e-3, "opencl");
    }

    // 配置事实源：opencl 标签取自 registry.toml（内嵌桥 sgemm_xe 内核族）。
    crate::rstest!(opencl_map_is_config_driven, [] {
        let map = opencl_map();
        assert_eq!(map.get("matmul").map(|(f, _)| f.as_str()), Some("sgemmXe"));
        assert!(!map.contains_key("softmax"));
    });

    // 矩阵乘：真机 OpenCL 内核 vs 主机 oracle。覆盖 baseline（小矩阵）、
    // sgemm_xe fast 路径（128×64×64 整块 tile）与边界路径（127×129×33 非对齐）。
    crate::rstest!(opencl_matmul_matches_reference, [] {
        let Some(device) = bridge_gpu() else { return };
        let d = opencl_dispatcher(device.clone());
        for (m, n, k) in [(2usize, 2usize, 2usize), (3, 5, 7), (127, 129, 33), (128, 64, 64)]
        {
            let a_elems: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0)
                .collect();
            let b_elems: Vec<f32> = (0..k * n)
                .map(|i| ((i * 5 % 11) as f32 - 5.0) / 6.0)
                .collect();
            let a = f32_view(&[m, k], &a_elems, device.clone());
            let b = f32_view(&[k, n], &b_elems, device.clone());
            let expected =
                host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap())
                    .unwrap();
            let actual = run_opencl(&d, device.clone(), &[a, b]);
            assert_close(&actual, &expected);
        }
    });

    // FP16 GEMM：整块对齐形状走 sgemm_xe_f16，非对齐形状桥内转 fp32 路径回退。
    crate::rstest!(opencl_hgemm_matches_reference, [] {
        use crate::dtype::float::{f16_to_f32, f32_to_f16};
        let Some(device) = bridge_gpu() else { return };
        let d = opencl_dispatcher(device.clone());
        // 对齐：m%128=0、n%32=0、k%16=0 命中 xe_f16；3×5×7 走主机转 fp32 回退。
        for (m, n, k) in [(128usize, 32usize, 16usize), (3, 5, 7)] {
            let a32: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 * 0.371).sin() * 0.8)
                .collect();
            let b32: Vec<f32> = (0..k * n)
                .map(|i| (i as f32 * 0.523).cos() * 0.7)
                .collect();
            let ah: Vec<u16> = a32.iter().map(|&x| f32_to_f16(x)).collect();
            let bh: Vec<u16> = b32.iter().map(|&x| f32_to_f16(x)).collect();
            let a = TensorView::contiguous(
                crate::storage::Storage::from_host_u16(ah, device.clone()),
                crate::shape::Shape::new(&[m, k]),
            )
            .expect("a view");
            let b = TensorView::contiguous(
                crate::storage::Storage::from_host_u16(bh, device.clone()),
                crate::shape::Shape::new(&[k, n]),
            )
            .expect("b view");
            let af = f32_view(&[m, k], &a32, device.clone());
            let bf = f32_view(&[k, n], &b32, device.clone());
            let expected = host::matmul(
                &read_view::<f32>(&af).unwrap(),
                &read_view::<f32>(&bf).unwrap(),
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
                .expect("select opencl f16 kernel");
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
                    "index {i}: opencl f16 {x} vs reference {e}"
                );
            }
        }
    });

    // 生产装配：真机 GPU 内核（vendor）与 CPU 回退（reference）同盘双跑各自命中。
    crate::rstest!(opencl_production_assembly_wires_gpu_and_cpu, [] {
        let Some(device) = bridge_gpu() else { return };
        if device.vendor.as_str() != "intel" {
            return; // 生产精确键挂 gpu:intel:0，仅 Intel 设备校验
        }
        let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
        let d = crate::pipeline::assemble_dispatcher(&profile);
        let a = f32_view(&[2, 2], &[1.0, 2.0, 3.0, 4.0], device.clone());
        let b = f32_view(&[2, 2], &[5.0, 6.0, 7.0, 8.0], device.clone());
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
        let expected =
            host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap())
                .unwrap();
        let actual = read_view::<f32>(
            &gpu_kernel
                .forward(&crate::test::GpuCtx(device), &[a.clone(), b.clone()])
                .expect("gpu forward")[0],
        )
        .expect("read gpu out")
        .elems;
        assert_close(&actual, &expected);
    });
}
