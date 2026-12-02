// ── SYCL 绑定族：native 引擎（sycl.toml 内嵌 oneMKL 桥）→ L3 套件 ─────────────
//
// 无后端专属加载码：枚举 / 句柄 / 能力实测全部经 native 引擎的统一 C ABI 契约。
// 桥源码（原生 oneMKL SYCL，非 ggml）与编译配方都在 `.cargo/device/sycl.toml`。

use super::libload::vendor_name;
use super::native::{self, Bridge};
use super::*;
use crate::api::Kernel;
use crate::device::registry::KernelEntry;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::shape::MemoryLayout;
use crate::strategy::KernelStrategy;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

// ── L4 厂商预置内核：oneMKL SYCL 经 native 通用工厂（registry.sycl → 统一契约）──

native_l4! { backend = "sycl", field = sycl, prefix = "sycl-", factory = sycl_factory, map = sycl_map, cache = SYCL_MAP }

pub(crate) struct SyclCtx {
    bridge: Arc<Bridge>,
}
// SAFETY: Bridge 为只读共享的 dlopen 句柄 + 函数指针。
unsafe impl Send for SyclCtx {}
unsafe impl Sync for SyclCtx {}

static CONTEXT: OnceLock<Option<Arc<SyclCtx>>> = OnceLock::new();

pub(crate) fn context() -> Option<Arc<SyclCtx>> {
    CONTEXT
        .get_or_init(|| {
            let bridge = native::bridge("sycl")?;
            // SAFETY: 桥符号为 C ABI；无设备则不接通。
            if unsafe { (bridge.count)() } <= 0 {
                return None;
            }
            Some(Arc::new(SyclCtx { bridge }))
        })
        .clone()
}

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

pub(crate) fn ports(
    driver: &DriverEntry,
    firmware: Option<&FirmwareEntry>,
    ownership: &Ownership,
) -> Ports {
    let _ = firmware;
    let ctx = context();
    let version = driver.version.clone().unwrap_or_else(|| "SYCL".to_string());
    vendor_ports(
        ownership, ctx, context, enumerate, handle, None, version, measure,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{KernelArchive, Vendor};
    use crate::prof::operator::OpKind;
    use crate::reference::host::{self, read_view};
    use crate::registry::Dispatcher;
    use crate::tensor::TensorView;

    fn gpu() -> DeviceId {
        DeviceId::gpu(Vendor::new("intel"), 0)
    }

    fn sycl_archive() -> KernelArchive {
        KernelArchive {
            kernels: vec![KernelEntry {
                name: "sycl-matmul".to_string(),
                kind: OpKind::Matmul,
                strategy: KernelStrategy::Vendor,
                backend: "sycl".to_string(),
                fallback: false,
                dtypes: vec![DType::F32],
                mps: None,
                cublas: None,
                musa: None,
                sycl: Some("mklSgemm".to_string()),
                opencl: None,
                vulkan: None,
            }],
        }
    }

    fn sycl_dispatcher() -> Dispatcher {
        let mut dispatcher = Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
        crate::reference::register_kernels(
            &mut dispatcher,
            &sycl_archive(),
            gpu(),
            &crate::test::fixture_frameworks(),
            sycl_factory,
        );
        dispatcher
    }

    fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
        crate::test::gpu_f32_view(gpu(), dims, elems)
    }

    fn run_sycl(dispatcher: &Dispatcher, kind: OpKind, inputs: &[TensorView]) -> Vec<f32> {
        let kernel = dispatcher
            .select(kind, gpu(), DType::F32, MemoryLayout::RowMajor, inputs)
            .expect("select sycl kernel");
        let outs = kernel
            .forward(&crate::test::GpuCtx(gpu()), inputs)
            .expect("forward");
        read_view::<f32>(&outs[0]).expect("read output").elems
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        crate::test::assert_close(actual, expected, 1e-3, "sycl");
    }

    // 配置事实源：mkl 映射取自 registry.toml（oneMKL SYCL GEMM 预置内核）。
    crate::rstest!(sycl_map_is_config_driven, [] {
        let map = sycl_map();
        assert_eq!(map.get("matmul").map(|(f, _)| f.as_str()), Some("mklSgemm"));
        assert!(!map.contains_key("softmax"));
    });

    // 矩阵乘：真机 oneMKL GEMM 厂商内核 vs 主机 oracle（Intel GPU 真机对拍）。
    crate::rstest!(sycl_matmul_matches_reference, [] {
        if context().is_none() {
            return; // 无 SYCL GPU 设备跳过
        }
        let d = sycl_dispatcher();
        let a = f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = f32_view(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let expected =
            host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap())
                .unwrap();
        let actual = run_sycl(&d, OpKind::Matmul, &[a, b]);
        assert_close(&actual, &expected);
    });

    // 生产装配：真机 GPU 内核（vendor）与 CPU 回退（reference）同盘双跑各自命中。
    crate::rstest!(sycl_production_assembly_wires_gpu_and_cpu, [] {
        if context().is_none() {
            return;
        }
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
                &[a.clone(), b.clone()],
            )
            .expect("cpu select");
        assert_eq!(cpu_kernel.strategy(), KernelStrategy::Reference);
        let expected =
            host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap())
                .unwrap();
        let actual = read_view::<f32>(
            &gpu_kernel
                .forward(&crate::test::GpuCtx(gpu()), &[a.clone(), b.clone()])
                .expect("gpu forward")[0],
        )
        .expect("read gpu out")
        .elems;
        assert_close(&actual, &expected);
    });
}
