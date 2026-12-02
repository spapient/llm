use super::native::{self, destroy, handle, measure, Ctx};
use super::*;

native_l3! { backend = "metal", vendor = "apple", version = "Metal" }

// ── L4 厂商预置内核：MPS 经 native 通用工厂（registry.mps → 统一契约）─────────

#[cfg(feature = "metal-mps")]
mod mps {
    use super::super::native;
    use crate::api::Kernel;
    use crate::device::registry::KernelEntry;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::shape::MemoryLayout;
    use crate::strategy::KernelStrategy;
    use std::collections::HashMap;
    use std::sync::{Arc, OnceLock};

    native_l4! { backend = "metal", field = mps, prefix = "metal-", factory = metal_factory, map = mps_map, cache = MPS_MAP }

    #[cfg(test)]
    mod tests {
        use super::super::super::native::{self, Ctx};
        use super::super::context;
        use super::*;
        use super::{metal_factory, mps_map};
        use crate::device::{KernelArchive, KernelEntry, Vendor};
        use crate::prof::operator::OpKind;
        use crate::reference::host::{self, read_view};
        use crate::registry::Dispatcher;
        use crate::shape::MemoryLayout;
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

        fn mps_dispatcher() -> Dispatcher {
            let mut dispatcher =
                Dispatcher::from_profile(&crate::profile::ProfileConfig::default());
            crate::reference::register_kernels(
                &mut dispatcher,
                &mps_archive(),
                gpu(),
                &crate::test::fixture_frameworks(),
                metal_factory,
            );
            dispatcher
        }

        fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
            crate::test::gpu_f32_view(gpu(), dims, elems)
        }

        fn run_mps(dispatcher: &Dispatcher, kind: OpKind, inputs: &[TensorView]) -> Vec<f32> {
            let kernel = dispatcher
                .select(kind, gpu(), DType::F32, MemoryLayout::RowMajor, inputs)
                .expect("select metal mps kernel");
            let outs = kernel
                .forward(&crate::test::GpuCtx(gpu()), inputs)
                .expect("forward");
            read_view::<f32>(&outs[0]).expect("read output").elems
        }

        fn assert_close(actual: &[f32], expected: &[f32]) {
            crate::test::assert_close(actual, expected, 1e-4, "metal");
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

        // 设备缓冲回环：alloc → upload(host) → download(host) 逐元素一致，末了 free。
        crate::rstest!(metal_mps_buffer_roundtrip, [] {
            let _ = ctx_or_skip();
            let b = native::bridge("metal").expect("native bridge");
            let alloc = b.alloc.expect("llm_alloc");
            let free = b.free.expect("llm_free");
            let upload = b.upload.expect("llm_upload");
            let download = b.download.expect("llm_download");
            let src: Vec<f32> = (0..16).map(|i| i as f32 * 0.25).collect();
            let bytes = src.len() * 4;
            // SAFETY: C ABI；索引由桥登记表校验，两向量等长、区间各自有效。
            let idx = unsafe { alloc(bytes, 0) };
            assert!(idx >= 0, "device alloc failed");
            let mut back = vec![0f32; src.len()];
            let rc1 = unsafe { upload(idx, src.as_ptr() as *const u8, bytes) };
            let rc2 = unsafe { download(idx, back.as_mut_ptr() as *mut u8, bytes) };
            assert_eq!(rc1, 0);
            assert_eq!(rc2, 0);
            assert_eq!(back, src);
            let _ = unsafe { free(idx) };
        });

        // 索引链路直测：输入 upload 到登记表缓冲，桥按索引完成 GEMM，结果 download 回 host 对账。
        crate::rstest!(metal_mps_sgemm_idx_matches_reference, [] {
            let _ = ctx_or_skip();
            let b = native::bridge("metal").expect("native bridge");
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
            // SAFETY: C ABI；三索引长度各自匹配，登记表校验越界。
            let ai = unsafe { alloc(a_bytes, 0) };
            let bi = unsafe { alloc(b_bytes, 0) };
            let ci = unsafe { alloc(c_bytes, 0) };
            assert!(ai >= 0 && bi >= 0 && ci >= 0);
            assert_eq!(unsafe { upload(ai, a.as_ptr() as *const u8, a_bytes) }, 0);
            assert_eq!(unsafe { upload(bi, bb.as_ptr() as *const u8, b_bytes) }, 0);
            let rc = unsafe { gemm_idx(m as i32, n as i32, k as i32, ai, bi, ci) };
            assert_eq!(rc, 0, "indexed GEMM failed");
            let mut out = vec![0f32; m * n];
            assert_eq!(unsafe { download(ci, out.as_mut_ptr() as *mut u8, c_bytes) }, 0);
            for i in [ai, bi, ci] {
                let _ = unsafe { free(i) };
            }
            let av = f32_view(&[m, k], &a);
            let bv = f32_view(&[k, n], &bb);
            let expected = host::matmul(&read_view::<f32>(&av).unwrap(), &read_view::<f32>(&bv).unwrap()).unwrap();
            assert_close(&out, &expected);
        });

        // 护栏：未知 / 越界索引 free、upload、download 返非零，不解引用登记表外项。
        crate::rstest!(metal_mps_buffer_guard_rails, [] {
            let _ = ctx_or_skip();
            let b = native::bridge("metal").expect("native bridge");
            let free = b.free.expect("llm_free");
            let upload = b.upload.expect("llm_upload");
            let download = b.download.expect("llm_download");
            let mut scratch = [0u8; 4];
            assert_ne!(unsafe { free(-1) }, 0);
            assert_ne!(unsafe { free(9999) }, 0);
            assert_ne!(unsafe { upload(9999, scratch.as_ptr(), 4) }, 0);
            assert_ne!(unsafe { download(9999, scratch.as_mut_ptr(), 4) }, 0);
        });

        // 矩阵乘：配置驱动厂商内核 vs 主机 oracle。
        crate::rstest!(metal_mps_matmul_matches_reference, [] {
            let _ = ctx_or_skip();
            let d = mps_dispatcher();
            let a = f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let b = f32_view(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
            let expected = host::matmul(&read_view::<f32>(&a).unwrap(), &read_view::<f32>(&b).unwrap()).unwrap();
            let actual = run_mps(&d, OpKind::Matmul, &[a, b]);
            assert_close(&actual, &expected);
        });

        // fp16 矩阵乘：桥 llm_hgemm（MPS fp16 内核）vs 主机 f32 oracle（fp16 精度容差）。
        crate::rstest!(metal_mps_hgemm_matches_reference, [] {
            use crate::dtype::float::{f16_to_f32, f32_to_f16};
            let _ = ctx_or_skip();
            let d = mps_dispatcher();
            let (m, k, n) = (64usize, 64, 64);
            // 确定性伪随机输入（幅值 ≤1，避免 fp16 溢出；不依赖 rand crate）。
            let a32: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 * 0.371).sin() * 0.8)
                .collect();
            let b32: Vec<f32> = (0..k * n)
                .map(|i| (i as f32 * 0.523).cos() * 0.7)
                .collect();
            let ah: Vec<u16> = a32.iter().map(|&x| f32_to_f16(x)).collect();
            let bh: Vec<u16> = b32.iter().map(|&x| f32_to_f16(x)).collect();
            let a = crate::tensor::TensorView::contiguous(
                crate::storage::Storage::from_host_u16(ah, gpu()),
                crate::shape::Shape::new(&[m, k]),
            )
            .expect("a view");
            let b = crate::tensor::TensorView::contiguous(
                crate::storage::Storage::from_host_u16(bh, gpu()),
                crate::shape::Shape::new(&[k, n]),
            )
            .expect("b view");
            let af = f32_view(&[m, k], &a32);
            let bf = f32_view(&[k, n], &b32);
            let expected =
                host::matmul(&read_view::<f32>(&af).unwrap(), &read_view::<f32>(&bf).unwrap())
                    .unwrap();
            let kernel = d
                .select(OpKind::Matmul, gpu(), DType::F16, MemoryLayout::RowMajor, &[a.clone(), b.clone()])
                .expect("select metal f16 kernel");
            let outs = kernel
                .forward(&crate::test::GpuCtx(gpu()), &[a, b])
                .expect("forward");
            let bytes = outs[0].storage().host_bytes().expect("host output");
            let actual: Vec<f32> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).abs() <= 5e-2 * e.abs().max(1.0),
                    "index {i}: metal f16 {a} vs reference {e}"
                );
            }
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
                .select(OpKind::Matmul, gpu(), DType::F32, MemoryLayout::RowMajor, &[a.clone(), b.clone()])
                .expect("gpu select");
            assert_eq!(gpu_kernel.strategy(), KernelStrategy::Vendor);
            let cpu_kernel = d
                .select(OpKind::Matmul, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor, &[a, b])
                .expect("cpu select");
            assert_eq!(cpu_kernel.strategy(), KernelStrategy::Reference);
        });

        // 配置事实源：mps 映射取自 registry.toml。
        crate::rstest!(metal_mps_map_is_config_driven, [] {
            let map = mps_map();
            assert_eq!(map.get("matmul").map(|(c, _)| c.as_str()), Some("MPSMatrixMultiplication"));
            assert_eq!(map.get("softmax").map(|(c, _)| c.as_str()), Some("MPSMatrixSoftMax"));
            assert!(!map.contains_key("add"));
        });
    }
}

#[cfg(feature = "metal-mps")]
pub use mps::metal_factory;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::framework::{Capability, CapabilityFlag};
    use crate::device::{DeviceKind, Health, Vendor};

    fn ctx_or_skip() -> Arc<Ctx> {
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
            destroy: None,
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
            version: "Metal".to_string(),
            measure,
        };
        let info = fw.info(&gpu()).expect("info");
        assert_eq!(info.driver_version.as_deref(), Some("Metal"));
        assert_eq!(fw.health(&gpu()).expect("health"), Health::Healthy);
        let cap = fw.measure_capability(&gpu(), &Capability::default());
        assert!(cap.supports(CapabilityFlag::Fp16));
    });
}
