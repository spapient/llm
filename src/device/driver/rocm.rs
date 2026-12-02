// ── AMD ROCm 绑定族（HIP C ABI，libloading 共用装载器）──────────────────────────
//
// 与 CUDA 同构：hipGetDeviceCount → 逐 ordinal hipDeviceGetName。win 无 AMD 设备，
// 本端「先配好、后验证」：枚举路径真实走 HIP C ABI，设备缺失时 context() 安全返回 None。
// L4 说明：rocBLAS 为 C ABI 可再接，但当前机器无 ROCm，暂不接算子（不伪接通）。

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
            names.push(c_str(&buf));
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
    let _ = firmware;
    let ctx = context();
    let version = driver.version.clone().unwrap_or_else(|| "ROCm".to_string());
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
