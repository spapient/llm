// ── 摩尔线程 MUSA / muBLAS 绑定族（native 桥：musa.toml 内嵌 MUSA+muBLAS 源码）──────

use super::native::{self, destroy, handle, measure, Ctx};
use super::*;
use crate::api::Kernel;
use crate::device::registry::KernelEntry;
use crate::dtype::DType;
use crate::shape::MemoryLayout;
use crate::strategy::KernelStrategy;
use std::collections::HashMap;
use std::sync::OnceLock;

native_l3! { backend = "musa", vendor = "mthreads", version = "MUSA" }

// ── L4 厂商预置内核：muBLAS 经 native 通用工厂（registry.musa → 统一契约）─────

native_l4! { backend = "musa", field = musa, prefix = "musa-", factory = musa_factory, map = musa_map, cache = MUSA_MAP }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{KernelArchive, Vendor};
    use crate::prof::operator::OpKind;
    use crate::reference::host::{self, read_view};
    use crate::registry::Dispatcher;
    use crate::tensor::TensorView;

    fn gpu() -> DeviceId {
        DeviceId::gpu(Vendor::new("mthreads"), 0)
    }

    fn musa_archive() -> KernelArchive {
        KernelArchive {
            kernels: vec![KernelEntry {
                name: "musa-matmul".to_string(),
                kind: OpKind::Matmul,
                strategy: KernelStrategy::Vendor,
                backend: "musa".to_string(),
                fallback: false,
                dtypes: vec![DType::F32],
                mps: None,
                cublas: None,
                musa: Some("mublasSgemm".to_string()),
                sycl: None,
                opencl: None,
                vulkan: None,
            }],
        }
    }

    fn musa_dispatcher() -> Dispatcher {
        let mut dispatcher = Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
        crate::reference::register_kernels(
            &mut dispatcher,
            &musa_archive(),
            gpu(),
            &crate::test::fixture_frameworks(),
            musa_factory,
        );
        dispatcher
    }

    fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
        crate::test::gpu_f32_view(gpu(), dims, elems)
    }

    fn run_musa(dispatcher: &Dispatcher, kind: OpKind, inputs: &[TensorView]) -> Vec<f32> {
        let kernel = dispatcher
            .select(kind, gpu(), DType::F32, MemoryLayout::RowMajor, inputs)
            .expect("select musa kernel");
        let outs = kernel
            .forward(&crate::test::GpuCtx(gpu()), inputs)
            .expect("forward");
        read_view::<f32>(&outs[0]).expect("read output").elems
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        crate::test::assert_close(actual, expected, 1e-3, "musa");
    }

    // 配置事实源：mublas 映射取自 registry.toml（真机 MUSA SDK 5.2 为 mublas 前缀）。
    crate::rstest!(musa_map_is_config_driven, [] {
        let map = musa_map();
        assert_eq!(map.get("matmul").map(|(f, _)| f.as_str()), Some("mublasSgemm"));
        assert!(!map.contains_key("softmax"));
    });

    fn musa_ownership() -> Ownership {
        let mut ownership = Ownership::default();
        ownership
            .entry(crate::device::DeviceKind::Gpu)
            .or_default()
            .insert(Box::from("mthreads"), Capability::default());
        ownership
    }

    crate::rstest!(musa_probe_enumerates_real_device, [] {
        if context().is_none() {
            return; // 无摩尔线程设备跳过
        }
        let devices = VendorProbe { context, enumerate }.probe().expect("probe");
        assert!(!devices.is_empty(), "本机应枚举到 MUSA 设备");
        assert_eq!(devices[0].id.vendor.as_str(), "mthreads");
        assert!(devices[0].model.as_deref().is_some_and(|m| !m.is_empty()));
    });

    crate::rstest!(musa_driver_real_handle, [] {
        let Some(ctx) = context() else { return };
        let driver = VendorDriver {
            ownership: musa_ownership(),
            ctx: Some(ctx),
            handle,
            destroy: None,
        };
        assert!(driver.supports(&gpu()));
        assert_ne!(driver.handle(&gpu()).expect("handle").raw, 0);
        let nvidia = DeviceId::gpu(Vendor::new("nvidia"), 0);
        assert!(!driver.supports(&nvidia));
    });

    crate::rstest!(musa_firmware_reports_real, [] {
        let Some(ctx) = context() else { return };
        let fw = VendorFirmware {
            ownership: musa_ownership(),
            ctx: Some(ctx),
            version: "MUSA".to_string(),
            measure,
        };
        assert_eq!(
            fw.info(&gpu()).expect("info").driver_version.as_deref(),
            Some("MUSA")
        );
        assert_eq!(fw.health(&gpu()).expect("health"), Health::Healthy);
    });

    // 矩阵乘：真机 muBLAS 厂商内核 vs 主机 oracle（摩尔线程 GPU 真机对拍）。
    crate::rstest!(musa_matmul_matches_reference, [] {
        if context().is_none() {
            return; // 无摩尔线程设备跳过
        }
        let d = musa_dispatcher();
        let a = f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = f32_view(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let expected =
            host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap())
                .unwrap();
        let actual = run_musa(&d, OpKind::Matmul, &[a, b]);
        assert_close(&actual, &expected);
    });

    // 生产装配：真机 GPU 内核（vendor）与 CPU 回退（reference）同盘双跑各自命中。
    crate::rstest!(musa_production_assembly_wires_gpu_and_cpu, [] {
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
                &[a, b],
            )
            .expect("cpu select");
        assert_eq!(cpu_kernel.strategy(), KernelStrategy::Reference);
    });
}
