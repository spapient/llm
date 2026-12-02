// ── Vulkan 绑定族（C ABI 枚举层，libloading 共用装载器）────────────────────────
//
// L3 设备层真实接通：vkCreateInstance → vkEnumeratePhysicalDevices →
// vkGetPhysicalDeviceProperties 取 vendorID + deviceName。L4 明确不接：Vulkan 生态
// 无 BLAS C ABI（必须手写 GLSL/SPIR-V 着色器），违背零手写着色器约束，故只做枚举。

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

type FnCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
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
            out.push((props.vendor_id, c_str(&props.device_name)));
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
    let _ = firmware;
    let ctx = context();
    let version = driver
        .version
        .clone()
        .unwrap_or_else(|| "Vulkan".to_string());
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

// ── L4：vulkan.toml 内嵌桥 → native 通用工厂 ──────────────────────────
//
// L3 仍走上方 libloading 直读系统 Vulkan loader（instance→物理设备→属性枚举）；
// L4 由 native 引擎编译并装载 vulkan.toml 内嵌桥。桥内为 compute shader GEMM
// （离线编译 SPIR-V 字节内嵌，运行期 vkCreateShaderModule），A/B/C 经 host
// visible coherent 缓冲直通；无 hgemm / softmax 符号，f16 不接。

use super::native;
use crate::api::Kernel;
use crate::device::registry::KernelEntry;
use crate::dtype::DType;
use crate::shape::MemoryLayout;
use crate::strategy::KernelStrategy;
use std::collections::HashMap;

native_l4! { backend = "vulkan", field = vulkan, prefix = "vulkan-", factory = vulkan_factory, map = vulkan_map, cache = VULKAN_MAP }

#[cfg(test)]
mod tests {
    use super::libload::vendor_name;
    use super::*;
    use crate::device::KernelArchive;
    use crate::prof::operator::OpKind;
    use crate::reference::host::{self, read_view};
    use crate::registry::Dispatcher;
    use crate::tensor::TensorView;

    /// 桥内首块 GPU；无 Vulkan 设备或本机无 C++ 编译器时为 None（测试跳过）。
    fn bridge_gpu() -> Option<DeviceId> {
        let ctx = native::ctx("vulkan")?;
        native::enumerate(&ctx.bridge, vendor_name)
            .first()
            .map(|d| d.id.clone())
    }

    fn vk_archive() -> KernelArchive {
        KernelArchive {
            kernels: vec![KernelEntry {
                name: "vulkan-matmul".to_string(),
                kind: OpKind::Matmul,
                strategy: KernelStrategy::Vendor,
                backend: "vulkan".to_string(),
                fallback: false,
                dtypes: vec![DType::F32],
                mps: None,
                cublas: None,
                musa: None,
                sycl: None,
                opencl: None,
                vulkan: Some("vkSgemm".to_string()),
            }],
        }
    }

    fn vk_dispatcher(device: &DeviceId) -> Dispatcher {
        let mut dispatcher = Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
        crate::reference::register_kernels(
            &mut dispatcher,
            &vk_archive(),
            device.clone(),
            &crate::test::fixture_frameworks(),
            vulkan_factory,
        );
        dispatcher
    }

    fn f32_view(device: &DeviceId, dims: &[usize], elems: &[f32]) -> TensorView {
        crate::test::gpu_f32_view(device.clone(), dims, elems)
    }

    fn run_vk(
        dispatcher: &Dispatcher,
        device: &DeviceId,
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
            .expect("select vulkan kernel");
        let outs = kernel
            .forward(&crate::test::GpuCtx(device.clone()), inputs)
            .expect("forward");
        read_view::<f32>(&outs[0]).expect("read output").elems
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        crate::test::assert_close(actual, expected, 1e-3, "vulkan");
    }

    // 配置事实源：vkSgemm 映射取自 registry.toml（compute shader GEMM 预置内核）。
    crate::rstest!(vulkan_map_is_config_driven, [] {
        let map = vulkan_map();
        assert_eq!(map.get("matmul").map(|(f, _)| f.as_str()), Some("vkSgemm"));
        assert!(!map.contains_key("softmax"));
    });

    // 矩阵乘：真机 Vulkan compute shader GEMM vs 主机 oracle（双厂商 GPU 对拍）。
    crate::rstest!(vulkan_matmul_matches_reference, [] {
        let Some(device) = bridge_gpu() else { return };
        let d = vk_dispatcher(&device);
        for (m, k, n) in [(2usize, 2usize, 2usize), (3, 5, 7), (127, 129, 33), (128, 64, 64)] {
            let a = f32_view(&device, &[m, k], &(0..m * k).map(|i| i as f32 + 1.0).collect::<Vec<_>>());
            let b = f32_view(&device, &[k, n], &(0..k * n).map(|i| i as f32 + 1.0).collect::<Vec<_>>());
            let expected = host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap()).unwrap();
            let actual = run_vk(&d, &device, OpKind::Matmul, &[a, b]);
            assert_close(&actual, &expected);
        }
    });

    // 生产装配：真机 GPU 内核（vendor）与 CPU 回退（reference）同盘双跑各自命中。
    crate::rstest!(vulkan_production_assembly_wires_gpu_and_cpu, [] {
        let Some(device) = bridge_gpu() else { return };
        let profile = crate::profile::ProfileConfig::load_shipped().expect("profile loads");
        let d = crate::pipeline::assemble_dispatcher(&profile);
        let a = f32_view(&device, &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = f32_view(&device, &[2, 2], &[5.0, 6.0, 7.0, 8.0]);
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
                .forward(&crate::test::GpuCtx(device.clone()), &[a.clone(), b.clone()])
                .expect("gpu forward")[0],
        )
        .expect("read gpu out")
        .elems;
        assert_close(&actual, &expected);
    });
}
