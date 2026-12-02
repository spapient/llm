// ── NVIDIA CUDA / cuBLAS 绑定族（native 桥：cuda.toml 内嵌 CUDA+cuBLAS 源码）──────

use super::native::{self, destroy, handle, measure, Ctx};
use super::*;
use crate::api::Kernel;
use crate::device::registry::KernelEntry;
use crate::dtype::DType;
use crate::shape::MemoryLayout;
use crate::strategy::KernelStrategy;
use std::collections::HashMap;
use std::sync::OnceLock;

native_l3! { backend = "cuda", vendor = "nvidia", version = "CUDA" }

// ── L4 厂商预置内核：cuBLAS 经 native 通用工厂（registry.cublas → 统一契约）─────

native_l4! { backend = "cuda", field = cublas, prefix = "cuda-", factory = cuda_factory, map = cublas_map, cache = CUBLAS_MAP }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::framework::CapabilityFlag;
    use crate::device::{KernelArchive, Vendor};
    use crate::prof::operator::OpKind;
    use crate::reference::host::{self, read_view};
    use crate::registry::Dispatcher;
    use crate::tensor::TensorView;

    fn gpu() -> DeviceId {
        DeviceId::gpu(Vendor::new("nvidia"), 0)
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
                musa: None,
                sycl: None,
                opencl: None,
                vulkan: None,
            }],
        }
    }

    fn cuda_dispatcher() -> Dispatcher {
        let mut dispatcher = Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
        crate::reference::register_kernels(
            &mut dispatcher,
            &cuda_archive(),
            gpu(),
            &crate::test::fixture_frameworks(),
            cuda_factory,
        );
        dispatcher
    }

    fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
        crate::test::gpu_f32_view(gpu(), dims, elems)
    }

    fn run_cuda(dispatcher: &Dispatcher, kind: OpKind, inputs: &[TensorView]) -> Vec<f32> {
        let kernel = dispatcher
            .select(kind, gpu(), DType::F32, MemoryLayout::RowMajor, inputs)
            .expect("select cuda kernel");
        let outs = kernel
            .forward(&crate::test::GpuCtx(gpu()), inputs)
            .expect("forward");
        read_view::<f32>(&outs[0]).expect("read output").elems
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        crate::test::assert_close(actual, expected, 1e-3, "cuda");
    }

    crate::rstest!(cuda_probe_enumerates_real_device, [] {
        if context().is_none() {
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
            destroy: None,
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
            version: "CUDA".to_string(),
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
        let expected = host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap()).unwrap();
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
