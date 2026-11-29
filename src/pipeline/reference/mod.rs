//! 主机参考后端：朴素 CPU 参考内核，作为跨后端对拍的数值基准（oracle）。
//!
//! 分层口径：
//! - [`host`]：主机标量编解码、物化视图 / 索引与后端无关的纯数学 helper；
//! - [`kernels`]：参考内核私有契约与各族 oracle 实现、同族 adjoint；
//! - [`bridge`]：装配桥把单态参考内核接到擦除态 [`Kernel`] 注册表，并登记回退实现。
//!
//! 上层调度只见擦除 [`Kernel`](crate::pipeline::dispatch::Kernel) 抽象，不接触主机字节 /
//! 标量细节。范围：当前覆盖线性层 / 逐元素 / 激活 / 归一化 / 查表族的 F32、F64 主机路径；
//! 窄化精度、量化打包类型与设备侧存储在此边界显式拒绝，不静默降级。

mod bridge;
mod host;
mod kernels;

pub use bridge::register_reference;

#[cfg(test)]
mod tests {
    use super::bridge::{register_reference, HostKernel};
    use super::host::read_view;
    use super::kernels::ReferenceKernel;
    use super::kernels::{
        AddAdjoint, EmbeddingAdjoint, LayerNormAdjoint, MatmulAdjoint, MulAdjoint, RefAdd,
        RefEmbedding, RefGelu, RefLayerNorm, RefMatmul, RefMul, RefRmsNorm, RefSilu, RefSoftmax,
        RmsNormAdjoint, SoftmaxAdjoint,
    };
    use crate::device::framework::Framework;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::pipeline::context::Context;
    use crate::pipeline::dispatch::Operator;
    use crate::prof::operator::{Adjoint, OpKind};
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::std::error::FrameError;
    use crate::std::shape::{MemoryLayout, Shape};
    use crate::storage::Storage;
    use crate::tensor::TensorView;
    use crate::train::autodiff::{GradEdge, GradGraph};

    fn view_f32(dims: &[usize], elems: &[f32]) -> TensorView {
        crate::test::fixture_f32(dims, elems)
    }

    fn view_i32(dims: &[usize], elems: &[i32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("contiguous view")
    }

    fn read_f32(view: &TensorView) -> Vec<f32> {
        read_view::<f32>(view).expect("host read").elems
    }

    crate::rstest!(reference_matmul_numeric, [] {
        let a = view_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = view_f32(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefMatmul
            .run_typed::<f32>(&[a, b], &ctx)
            .expect("matmul runs");
        assert_eq!(read_f32(&out[0]), &[58.0, 64.0, 139.0, 154.0]);
    });

    crate::rstest!(reference_add_broadcasts_trailing_dim, [] {
        let x = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let bias = view_f32(&[2], &[10.0, 20.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefAdd
            .run_typed::<f32>(&[x, bias], &ctx)
            .expect("add runs");
        assert_eq!(read_f32(&out[0]), &[11.0, 22.0, 13.0, 24.0]);
    });

    crate::rstest!(reference_mul_same_shape, [] {
        let x = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let y = view_f32(&[2, 2], &[2.0, 3.0, 4.0, 5.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefMul
            .run_typed::<f32>(&[x, y], &ctx)
            .expect("mul runs");
        assert_eq!(read_f32(&out[0]), &[2.0, 6.0, 12.0, 20.0]);
    });

    crate::rstest!(reference_silu_matches_sigmoid_gate, [] {
        let x = view_f32(&[2], &[0.0, 1.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefSilu
            .run_typed::<f32>(&[x], &ctx)
            .expect("silu runs");
        let values = read_f32(&out[0]);
        assert!(values[0].abs() < 1e-6);
        assert!((values[1] - 0.731_058_6).abs() < 1e-5);
    });

    crate::rstest!(reference_rms_norm_scales_by_rms, [] {
        let x = view_f32(&[2], &[3.0, 4.0]);
        let w = view_f32(&[2], &[1.0, 1.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefRmsNorm
            .run_typed::<f32>(&[x, w], &ctx)
            .expect("rms_norm runs");
        let values = read_f32(&out[0]);
        // mean(x²) = 12.5；rms ≈ 3.5355；3/3.5355 ≈ 0.8485，4/3.5355 ≈ 1.1314。
        assert!((values[0] - 0.848_528_1).abs() < 1e-5);
        assert!((values[1] - 1.131_370_8).abs() < 1e-5);
    });

    crate::rstest!(reference_layer_norm_centers_and_scales, [] {
        let x = view_f32(&[3], &[3.0, 4.0, 5.0]);
        let w = view_f32(&[3], &[1.0, 1.0, 1.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefLayerNorm
            .run_typed::<f32>(&[x, w], &ctx)
            .expect("layer_norm runs");
        let values = read_f32(&out[0]);
        assert!((values[0] + 1.2247449).abs() < 1e-5);
        assert!(values[1].abs() < 1e-5);
        assert!((values[2] - 1.2247449).abs() < 1e-5);
    });

    crate::rstest!(reference_softmax_normalizes_last_dim, [] {
        let x = view_f32(&[3], &[1.0, 2.0, 3.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefSoftmax
            .run_typed::<f32>(&[x], &ctx)
            .expect("softmax runs");
        let values = read_f32(&out[0]);
        let expected = [0.0900306, 0.2447285, 0.665241];
        for (v, e) in values.iter().zip(expected.iter()) {
            assert!((v - e).abs() < 1e-5);
        }
        assert!(values.iter().sum::<f32>() - 1.0 < 1e-5);
    });

    crate::rstest!(reference_gelu_matches_erf_formula, [] {
        let x = view_f32(&[3], &[0.0, 1.0, -1.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefGelu
            .run_typed::<f32>(&[x], &ctx)
            .expect("gelu runs");
        let values = read_f32(&out[0]);
        assert!(values[0].abs() < 1e-6);
        assert!((values[1] - 0.8413447).abs() < 1e-5);
        assert!((values[2] + 0.1586553).abs() < 1e-5);
    });

    crate::rstest!(reference_embedding_looks_up_rows, [] {
        let weight = view_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let ids = view_i32(&[2], &[0, 2]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefEmbedding
            .run_typed::<f32>(&[ids, weight], &ctx)
            .expect("embedding runs");
        assert_eq!(read_f32(&out[0]), &[1.0, 2.0, 5.0, 6.0]);
    });

    crate::rstest!(reference_rejects_unsupported_dtype, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        // 伪装 F16 视图：存储宽度仍是 f32，但 dtype 标签进入不支持分支。
        let bytes = x
            .storage()
            .host_bytes()
            .expect("host bytes")
            .to_vec();
        let storage = Storage::from_host(bytes, DType::F16, DeviceId::cpu());
        let narrow = TensorView::contiguous(storage, Shape::new(&[2])).expect("view");
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let kernel = HostKernel::new(RefAdd, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor);
        let result = kernel.forward(&ctx, &[narrow.clone(), narrow]);
        assert!(matches!(
            result,
            Err(FrameError::UnsupportedDtype("f16"))
        ));
    });

    crate::rstest!(dispatcher_fallback_runs_reference, [] {
        let mut dispatcher = crate::pipeline::dispatch::Dispatcher::new();
        register_reference(&mut dispatcher, DeviceId::cpu());
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let a = view_f32(&[1, 2], &[2.0, 3.0]);
        let b = view_f32(&[2, 1], &[4.0, 5.0]);
        let outs = dispatcher
            .run(OpKind::Matmul, &ctx, &[a, b], MemoryLayout::RowMajor)
            .expect("reference fallback selected");
        assert_eq!(read_f32(&outs[0]), &[23.0]);
    });

    crate::rstest!(reference_kernel_exposes_adjoint, [] {
        let kernel = HostKernel::new(RefMul, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor);
        let adjoint = kernel.adjoint().expect("adjoint attached to reference kernel");
        assert_eq!(adjoint.name(), "mul");
    });

    crate::rstest!(mul_adjoint_chain_rule, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2], &[3.0, 4.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = MulAdjoint
            .apply(&[gout], &[x, y])
            .expect("adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[3.0, 4.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 2.0]);
    });

    crate::rstest!(silu_adjoint_chain_rule, [] {
        let kernel = RefSilu;
        let adjoint = kernel
            .adjoint()
            .expect("silu exposes an adjoint");
        assert_eq!(adjoint.name(), "silu");

        let x = view_f32(&[2], &[0.0, 1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = adjoint.apply(&[gout], &[x]).expect("adjoint applies");
        let grad_x = read_f32(&grads[0]);
        assert!((grad_x[0] - 0.5).abs() < 1e-5);
        assert!((grad_x[1] - 0.927_670_7).abs() < 1e-5);
    });

    crate::rstest!(gelu_adjoint_chain_rule, [] {
        let kernel = RefGelu;
        let adjoint = kernel
            .adjoint()
            .expect("gelu exposes an adjoint");
        assert_eq!(adjoint.name(), "gelu");

        let x = view_f32(&[3], &[0.0, 1.0, -1.0]);
        let gout = view_f32(&[3], &[1.0, 1.0, 1.0]);
        let grads = adjoint.apply(&[gout], &[x]).expect("adjoint applies");
        let grad_x = read_f32(&grads[0]);
        assert!((grad_x[0] - 0.5).abs() < 1e-4);
        assert!((grad_x[1] - 1.083_315_5).abs() < 1e-4);
        assert!((grad_x[2] + 0.083_315_5).abs() < 1e-4);
    });

    crate::rstest!(graph_backward_mul_accumulates_leaves, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2], &[3.0, 4.0]);
        let mut params = ParameterSet::new(vec![
            Parameter::trainable("x", x.clone()),
            Parameter::trainable("y", y.clone()),
        ]);
        let mut graph = GradGraph::default();
        let nx = graph.record_leaf("x".into());
        let ny = graph.record_leaf("y".into());
        let node = graph.record(
            Box::new(MulAdjoint),
            vec![
                GradEdge { node: nx, slot: 0 },
                GradEdge { node: ny, slot: 0 },
            ],
            vec![x, y],
        );
        graph.set_root(GradEdge { node, slot: 0 });

        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let grad = view_f32(&[2], &[1.0, 1.0]);
        graph
            .backward(&[grad], &mut params, &ctx)
            .expect("backward propagates");

        let gx = read_f32(params.get("x").expect("x").grad().expect("grad"));
        let gy = read_f32(params.get("y").expect("y").grad().expect("grad"));
        assert_eq!(gx, &[3.0, 4.0]);
        assert_eq!(gy, &[1.0, 2.0]);
    });

    crate::rstest!(matmul_adjoint_chain_rule, [] {
        let a = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = view_f32(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let gout = view_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let grads = MatmulAdjoint
            .apply(&[gout], &[a, b])
            .expect("matmul adjoint applies");
        // grad_A = gout·Bᵀ = Bᵀ；grad_B = Aᵀ·gout = Aᵀ。
        assert_eq!(read_f32(&grads[0]), &[5.0, 7.0, 6.0, 8.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 3.0, 2.0, 4.0]);
    });

    crate::rstest!(add_adjoint_reduces_broadcast_dim, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let gout = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let grads = AddAdjoint
            .apply(&[gout], &[x, y])
            .expect("add adjoint applies");
        // x 为广播维：列方向求和归约到 [2]；y 直通。
        assert_eq!(read_f32(&grads[0]), &[2.0, 2.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 1.0, 1.0, 1.0]);
    });

    crate::rstest!(mul_adjoint_reduces_broadcast_dim, [] {
        let x = view_f32(&[2], &[2.0, 3.0]);
        let y = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let gout = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let grads = MulAdjoint
            .apply(&[gout], &[x, y])
            .expect("mul adjoint applies");
        // grad_x = gout·y 后按列归约；grad_y = gout·x 广播直通。
        assert_eq!(read_f32(&grads[0]), &[2.0, 2.0]);
        assert_eq!(read_f32(&grads[1]), &[2.0, 3.0, 2.0, 3.0]);
    });

    crate::rstest!(softmax_adjoint_residual_form, [] {
        let y = view_f32(&[2], &[0.25, 0.75]);
        let gout = view_f32(&[2], &[1.0, 0.0]);
        let grads = SoftmaxAdjoint
            .apply(&[gout], &[y])
            .expect("softmax adjoint applies");
        let grad = read_f32(&grads[0]);
        assert!((grad[0] - 0.1875).abs() < 1e-6);
        assert!((grad[1] + 0.1875).abs() < 1e-6);
    });

    crate::rstest!(rms_norm_adjoint_weight_grad, [] {
        let x = view_f32(&[2], &[3.0, 4.0]);
        let w = view_f32(&[2], &[1.0, 1.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = RmsNormAdjoint
            .apply(&[gout], &[x, w])
            .expect("rms_norm adjoint applies");
        let grad_w = read_f32(&grads[1]);
        // grad_w_j = Σ gout·xhat；xhat = x/√mean(x²)。
        assert!((grad_w[0] - 0.8485281).abs() < 1e-5);
        assert!((grad_w[1] - 1.1313708).abs() < 1e-5);
    });

    crate::rstest!(layer_norm_adjoint_weight_grad, [] {
        let x = view_f32(&[3], &[3.0, 4.0, 5.0]);
        let w = view_f32(&[3], &[1.0, 1.0, 1.0]);
        let gout = view_f32(&[3], &[1.0, 0.0, 0.0]);
        let grads = LayerNormAdjoint
            .apply(&[gout], &[x, w])
            .expect("layer_norm adjoint applies");
        let grad_w = read_f32(&grads[1]);
        assert!((grad_w[0] + 1.2247449).abs() < 1e-5);
        assert!(grad_w[1].abs() < 1e-6);
        assert!(grad_w[2].abs() < 1e-6);
    });

    crate::rstest!(embedding_adjoint_accumulates_rows, [] {
        let weight = view_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let ids = view_i32(&[2], &[0, 2]);
        let gout = view_f32(&[2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let grads = EmbeddingAdjoint
            .apply(&[gout], &[ids, weight])
            .expect("embedding adjoint applies");
        // 被引用行累加梯度，未引用行保持零；索引槽为零占位。
        assert_eq!(read_f32(&grads[0]), &[0.0, 0.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    });
}
