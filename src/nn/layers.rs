//! 内置层测试聚合壳：基础族（[`super::basic`]）与 SSM/MIMO 族（[`super::ssm`]）的
//! 层契约、装配链与权重桥夹具测试集中于此；生产实现不落在本文件。

#[cfg(test)]
mod tests {
    use crate::api::{ExecutionContext, KernelRunner, Recorder};
    use crate::device::DeviceId;
    use crate::leaf_store;
    use crate::nn::basic::*;
    use crate::nn::kind::LayerKind;
    use crate::nn::layer::{Layer, LayerFactory};
    use crate::nn::registry::builtin_registry;
    use crate::nn::spec::{LayerSpec, ParamSpec};
    use crate::nn::ssm::*;
    use crate::nn::store::LeafStore;
    use crate::prof::module::Module;
    use crate::prof::operator::{AttrMap, AttrValue};
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::prof::store::ParamStore;
    use crate::reference::host::{MimoStateHost, Slice};
    use crate::std::error::{FrameError, Result};
    use crate::tensor::TensorView;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};
    use crate::train::{gradient_view, LossConfig, Trace};
    use std::collections::HashMap;
    use std::sync::Arc;

    /// 编译期断言：`Layer` 对象安全，可装箱为 `dyn Layer`；工厂可装箱为 `dyn LayerFactory`。
    fn assert_layer_object_safe<T: Layer + ?Sized>() {}

    /// 恒等桩层：回传输入视图，持有一个可被递归收集的参数。
    struct StubLayer {
        store: ParamStore,
    }

    impl StubLayer {
        fn new(name: &str) -> Self {
            let mut store = ParamStore::new(name);
            let weight = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
            store.add_param(weight);
            Self { store }
        }
    }

    impl Layer for StubLayer {
        fn kind(&self) -> LayerKind {
            LayerKind::Custom("stub".into())
        }

        fn forward_one(
            &self,
            _ctx: &dyn ExecutionContext,
            _registry: &dyn KernelRunner,
            x: &TensorView,
        ) -> Result<TensorView> {
            Ok(x.clone())
        }
    }

    leaf_store!(StubLayer);

    crate::rstest!(layer_object_safe, [] {
        assert_layer_object_safe::<Linear>();
        // 类型级装箱：`Box<dyn Layer>` 合法即证明 trait 无泛型方法 / 非对象安全约束。
        let _: Option<Box<dyn Layer>> = None;
        let _: Option<Arc<dyn LayerFactory>> = None;
    });

    crate::rstest!(layer_kind_roundtrip, [] {
        for kind in [
            LayerKind::Linear,
            LayerKind::Embedding,
            LayerKind::RmsNorm,
            LayerKind::LayerNorm,
            LayerKind::Softmax,
            LayerKind::Gelu,
            LayerKind::GatedMlp,
            LayerKind::Sequential,
            LayerKind::Residual,
            LayerKind::MambaMixer,
            LayerKind::MimoMixer,
            LayerKind::MambaBlock,
            LayerKind::MimoBlock,
            LayerKind::MambaLayer,
        ] {
            assert_eq!(LayerKind::from_name(&kind.as_str()), kind);
        }
        assert_eq!(
            LayerKind::from_name("my_custom"),
            LayerKind::Custom("my_custom".into())
        );
    });

    crate::rstest!(sequential_collects_params_recursively, [] {
        let mut seq = Sequential::new("seq");
        seq.push(Box::new(StubLayer::new("a")));
        seq.push(Box::new(StubLayer::new("b")));

        assert_eq!(seq.len(), 2);
        assert_eq!(seq.children().len(), 2);

        let state = seq.state_dict();
        assert!(state.contains_key("seq.a.w"));
        assert!(state.contains_key("seq.b.w"));
    });

    crate::rstest!(sequential_forward_chains_identity, [] {
        let mut seq = Sequential::new("seq");
        seq.push(Box::new(StubLayer::new("a")));
        seq.push(Box::new(StubLayer::new("b")));

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = seq
            .forward_one(&ctx, &registry, &fixture_f32(&[2], &[1.0, 2.0]))
            .expect("chain forward");
        assert_eq!(read_f32(&out), vec![1.0, 2.0]);
    });

    crate::rstest!(residual_wraps_inner_and_adds, [] {
        let residual = Residual::new("res", Box::new(StubLayer::new("inner")));
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();

        let out = residual
            .forward_one(&ctx, &registry, &fixture_f32(&[2], &[1.0, 2.0]))
            .expect("residual forward");
        // y = x + f(x) = x + x。
        assert_eq!(read_f32(&out), vec![2.0, 4.0]);
        assert_eq!(residual.children().len(), 1);
    });

    crate::rstest!(nn_layernorm_forwards_through_registry, [] {
        let weight = Parameter::trainable("w", fixture_f32(&[3], &[1.0, 1.0, 1.0]));
        let layer = LayerNorm::new("ln", weight, 1e-5);
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = layer
            .forward_one(&ctx, &registry, &fixture_f32(&[3], &[3.0, 4.0, 5.0]))
            .expect("layernorm forward");
        let values = read_f32(&out);
        assert!((values[0] + 1.2247449).abs() < 1e-5);
        assert!(values[1].abs() < 1e-5);
        assert!((values[2] - 1.2247449).abs() < 1e-5);
        assert_eq!(layer.attrs().and_then(|a| a.f32("eps")), Some(1e-5));
    });

    crate::rstest!(nn_softmax_forwards_through_registry, [] {
        let layer = Softmax::new("sm");
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = layer
            .forward_one(&ctx, &registry, &fixture_f32(&[3], &[1.0, 2.0, 3.0]))
            .expect("softmax forward");
        let values = read_f32(&out);
        assert!(values.iter().sum::<f32>() - 1.0 < 1e-5);
        assert!(values[2] > values[1] && values[1] > values[0]);
        assert!(layer.attrs().is_none());
    });

    crate::rstest!(nn_gelu_forwards_through_registry, [] {
        let layer = Gelu::new("gelu");
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = layer
            .forward_one(&ctx, &registry, &fixture_f32(&[3], &[0.0, 1.0, -1.0]))
            .expect("gelu forward");
        let values = read_f32(&out);
        assert!(values[0].abs() < 1e-6);
        assert!((values[1] - 0.8413447).abs() < 1e-5);
        assert!((values[2] + 0.1586553).abs() < 1e-5);
    });

    crate::rstest!(spec_validates_invariants, [] {
        let spec = LayerSpec {
            kind: LayerKind::Linear,
            name: "mlp.down".into(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: vec![ParamSpec {
                name: "weight".into(),
                rank: 2,
                dims: vec![4096, 11008],
                dtype: None,
                trainable: true,
            }],
            children: Vec::new(),
            op_chain: Vec::new(),
        };
        spec.validate().expect("valid spec");

        let mut empty_name = spec.clone();
        empty_name.name = " ".into();
        assert!(empty_name.validate().is_err());

        let mut duplicate = spec.clone();
        duplicate.params.push(ParamSpec {
            name: "weight".into(),
            rank: 2,
            dims: vec![4096, 11008],
            dtype: None,
            trainable: true,
        });
        assert!(duplicate.validate().is_err());

        let mut bad_eps = spec.clone();
        bad_eps.attrs.set("eps", AttrValue::F32(0.0));
        assert!(bad_eps.validate().is_err());
    });

    crate::rstest!(builtin_registry_resolves_and_builds, [] {
        let registry = builtin_registry();
        for kind in [
            LayerKind::Linear,
            LayerKind::Embedding,
            LayerKind::RmsNorm,
            LayerKind::LayerNorm,
            LayerKind::Softmax,
            LayerKind::Gelu,
            LayerKind::GatedMlp,
            LayerKind::Sequential,
            LayerKind::Residual,
            LayerKind::MambaMixer,
            LayerKind::MimoMixer,
            LayerKind::MambaBlock,
            LayerKind::MimoBlock,
            LayerKind::MambaLayer,
        ] {
            assert!(registry.contains(&kind));
        }

        let spec = LayerSpec {
            kind: LayerKind::Linear,
            name: "mlp.down".into(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: Vec::new(),
            children: Vec::new(),
            op_chain: Vec::new(),
        };
        let params = ParameterSet::new(vec![Parameter::trainable(
            "weight",
            fixture_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        )]);
        let factory = registry.resolve(&LayerKind::Linear).expect("linear factory");
        let layer = factory
            .build(&spec, &params, Vec::new())
            .expect("factory builds linear");
        let state = layer.state_dict();
        assert!(state.contains_key("mlp.down.weight"));
        assert_eq!(layer.kind(), LayerKind::Linear);
    });

    fn spec(kind: LayerKind, name: &str) -> LayerSpec {
        LayerSpec {
            kind,
            name: name.into(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: Vec::new(),
            children: Vec::new(),
            op_chain: Vec::new(),
        }
    }

    crate::rstest!(linear_forward_without_bias_and_dimensions, [] {
        let weight = Parameter::trainable("weight", fixture_f32(&[2, 3], &[1.0; 6]));
        let linear = Linear::new("lin", weight, None).expect("linear");
        assert_eq!(linear.in_dim(), 2);
        assert_eq!(linear.out_dim(), 3);
        assert_eq!(linear.attrs().and_then(|a| a.bool("bias")), Some(false));

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = linear
            .forward_one(&ctx, &registry, &fixture_f32(&[1, 2], &[2.0, 3.0]))
            .expect("linear no bias");
        assert_eq!(out.shape().dims(), &[1, 3]);
        assert_eq!(read_f32(&out), vec![5.0, 5.0, 5.0]);
    });

    crate::rstest!(linear_forward_adds_bias, [] {
        let weight = Parameter::trainable("weight", fixture_f32(&[2, 3], &[1.0; 6]));
        let bias = Parameter::trainable("bias", fixture_f32(&[3], &[1.0; 3]));
        let linear = Linear::new("lin", weight, Some(bias)).expect("linear");
        assert_eq!(linear.attrs().and_then(|a| a.bool("bias")), Some(true));

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = linear
            .forward_one(&ctx, &registry, &fixture_f32(&[1, 2], &[2.0, 3.0]))
            .expect("linear with bias");
        assert_eq!(read_f32(&out), vec![6.0, 6.0, 6.0]);
    });

    crate::rstest!(linear_tracked_registers_tape_nodes_and_matches_forward, [] {
        let weight = Parameter::trainable("weight", fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0]));
        let bias = Parameter::trainable("bias", fixture_f32(&[2], &[0.5, -0.5]));
        let linear = Linear::new("lin", weight, Some(bias)).expect("linear");
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[1, 2], &[1.0, 2.0]);

        let mut trace = crate::train::Trace::new();
        let x_edge = trace.constant().node;
        let (tracked, out_edge) = linear
            .forward_one_tracked(&ctx, &registry, &mut trace, &x, x_edge)
            .expect("tracked forward");
        let plain = linear
            .forward_one(&ctx, &registry, &x)
            .expect("plain forward");
        // 训练轨前向结果与推理轨逐元素一致。
        assert_eq!(read_f32(&tracked), read_f32(&plain));
        // 常量输入边 + 权重 / 偏置两叶子 + matmul + bias add 两算子节点。
        assert_eq!(trace.node_count(), 5);
        assert!(out_edge < trace.node_count());
    });

    crate::rstest!(linear_tracked_backward_imports_grads_back_into_layer, [] {
        let weight = Parameter::trainable("weight", fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0]));
        let bias = Parameter::trainable("bias", fixture_f32(&[2], &[0.5, -0.5]));
        let mut linear = Linear::new("lin", weight, Some(bias)).expect("linear");
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[1, 2], &[1.0, 2.0]);
        let target = fixture_f32(&[2], &[1.0, 2.0]);

        // 层参数汇集进独立参数集：反传落梯度不借用层实例可变句柄。
        let mut params = linear.collect_parameters();

        let mut trace = Trace::new();
        let x_edge = trace.constant().node;
        let (out, out_edge) = linear
            .forward_one_tracked(&ctx, &registry, &mut trace, &x, x_edge)
            .expect("tracked forward");
        Recorder::set_root(&mut trace, out_edge);

        let pred = read_f32(&out);
        let target_v = read_f32(&target);
        let loss = LossConfig::default();
        let grad = loss.regression_grad(&pred, &target_v).expect("mse root grad");
        let root = gradient_view(&[1, 2], grad, ctx.device()).expect("root view");

        let graph = trace.into_graph();
        graph
            .backward(&[root], &mut params, &ctx, &registry)
            .expect("backward");

        // 反传落进参数集后，按名回填回层实例自身参数梯度槽。
        linear.import_grads(&params).expect("import grads");

        fn layer_param<'a>(layer: &'a Linear, name: &str) -> &'a Parameter {
            layer
                .parameters()
                .into_iter()
                .find(|p| p.name() == name)
                .expect(name)
        }

        // dY = y − t = [4.5, 8.5]；dW[k,j] = x[k]·dY[j]，db[j] = dY[j]。
        let dw = read_f32(layer_param(&linear, "weight").grad().expect("weight grad"));
        assert_eq!(dw, &[4.5, 8.5, 9.0, 17.0]);
        let db = read_f32(layer_param(&linear, "bias").grad().expect("bias grad"));
        assert_eq!(db, &[4.5, 8.5]);
    });

    crate::rstest!(linear_rejects_non_rank2_weight, [] {
        let weight = Parameter::trainable("weight", fixture_f32(&[2], &[1.0, 2.0]));
        assert!(Linear::new("lin", weight, None).is_err());
    });

    crate::rstest!(embedding_dimensions_and_rank_reject, [] {
        let weight = Parameter::trainable("weight", fixture_f32(&[3, 4], &[0.0; 12]));
        let embedding = Embedding::new("emb", weight).expect("embedding");
        assert_eq!(embedding.vocab_size(), 3);
        assert_eq!(embedding.dim(), 4);

        let bad = Parameter::trainable("weight", fixture_f32(&[4], &[0.0; 4]));
        assert!(Embedding::new("emb", bad).is_err());
    });

    crate::rstest!(rmsnorm_forward_shape_eps_and_attrs, [] {
        let weight = Parameter::trainable("w", fixture_f32(&[3], &[1.0, 1.0, 1.0]));
        let layer = RmsNorm::new("rms", weight, 1e-2);
        assert_eq!(layer.eps(), 1e-2);
        assert_eq!(layer.attrs().and_then(|a| a.f32("eps")), Some(1e-2));

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = layer
            .forward_one(&ctx, &registry, &fixture_f32(&[3], &[3.0, 4.0, 5.0]))
            .expect("rmsnorm forward");
        assert_eq!(out.shape().dims(), &[3]);
        assert!(read_f32(&out).iter().all(|v| v.is_finite()));
    });

    crate::rstest!(sequential_is_empty_and_passthrough, [] {
        let seq = Sequential::new("seq");
        assert!(seq.is_empty());
        assert_eq!(seq.len(), 0);

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let input = fixture_f32(&[2], &[1.0, 2.0]);
        let out = seq
            .forward_one(&ctx, &registry, &input)
            .expect("empty seq passthrough");
        assert_eq!(out.shape(), input.shape());
    });

    crate::rstest!(gated_mlp_forward_and_child_recursion, [] {
        let gated = GatedMlp::new(
            "mlp",
            Box::new(StubLayer::new("gate")),
            Box::new(StubLayer::new("up")),
            Box::new(StubLayer::new("down")),
        );
        assert_eq!(gated.children().len(), 3);

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let out = gated
            .forward_one(&ctx, &registry, &fixture_f32(&[2], &[1.0, 2.0]))
            .expect("gated mlp forward");
        assert_eq!(out.shape().dims(), &[2]);
    });

    crate::rstest!(mamba_mixer_wires_conv_then_ssm_scan, [] {
        // H=1, D=1, L=2, K=2, rank=1。序列张量 `[L,H,D]=[2,1,1]`；卷积在通道维压平为 `[L,C]`，扫描在还原后的序列上递归。
        let conv_w = Parameter::frozen("conv_w", fixture_f32(&[1, 1, 2], &[1.0, 2.0]));
        let a = Parameter::frozen("a", fixture_f32(&[1, 1], &[-1.0]));
        let d = Parameter::frozen("d", fixture_f32(&[1, 1], &[0.0]));
        let dt_bias = Parameter::frozen("dt_bias", fixture_f32(&[1, 1], &[0.0]));
        let mixer = MambaMixer::new("mixer", conv_w, None, a, d, dt_bias, 1, 1, 1, 2, 1)
            .expect("mixer constructs");
        assert_eq!(mixer.channels(), 1);
        assert_eq!(
            mixer.attrs().and_then(|v| v.i64("head")),
            Some(1)
        );

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[2, 1, 1], &[1.0, 2.0]);
        let dt = fixture_f32(&[2, 1, 1], &[0.5, 0.5]);
        let b = fixture_f32(&[2, 1, 1], &[1.0, 1.0]);
        let c = fixture_f32(&[2, 1, 1], &[1.0, 1.0]);
        let out = mixer
            .forward(&ctx, &registry, &[x, dt, b, c])
            .expect("mixer forward");
        let values = read_f32(&out[0]);
        assert_eq!(out[0].shape().dims(), &[2, 1, 1]);
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 3.106_530_7).abs() < 1e-5);
    });

    crate::rstest!(mamba_mixer_rearranges_multi_head_channels, [] {
        // H=2, D=1, L=2, K=1（单位核卷积恒等）；两头状态独立递归，验证 `[L,C]↔[L,H,D]` 压平/还原对账。
        let conv_w = Parameter::frozen("conv_w", fixture_f32(&[2, 2, 1], &[1.0, 0.0, 0.0, 1.0]));
        let a = Parameter::frozen("a", fixture_f32(&[2, 1], &[-1.0, -1.0]));
        let d = Parameter::frozen("d", fixture_f32(&[2, 1], &[0.0, 0.0]));
        let dt_bias = Parameter::frozen("dt_bias", fixture_f32(&[2, 1], &[0.0, 0.0]));
        let mixer = MambaMixer::new("mixer", conv_w, None, a, d, dt_bias, 2, 1, 1, 1, 1)
            .expect("mixer constructs");
        assert_eq!(mixer.channels(), 2);

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[2, 2, 1], &[1.0, 2.0, 1.0, 2.0]);
        let dt = fixture_f32(&[2, 2, 1], &[0.5, 0.5, 0.5, 0.5]);
        let b = fixture_f32(&[2, 2, 1], &[1.0; 4]);
        let c = fixture_f32(&[2, 2, 1], &[1.0; 4]);
        let out = mixer
            .forward(&ctx, &registry, &[x, dt, b, c])
            .expect("mixer multi-head forward");
        let values = read_f32(&out[0]);
        assert_eq!(out[0].shape().dims(), &[2, 2, 1]);
        // 头 0 输入 1：y=[0.5, 0.80327]；头 1 输入 2：y=[1.0, 1.60653]。
        assert!((values[0] - 0.5).abs() < 1e-6);
        assert!((values[1] - 1.0).abs() < 1e-6);
        assert!((values[2] - 0.803_265_4).abs() < 1e-5);
        assert!((values[3] - 1.606_530_7).abs() < 1e-5);
    });

    crate::rstest!(mamba_block_wires_proj_mixer_proj_with_residual, [] {
        // d_model=1, L=2, H=1, D=1；in_proj `[1,5]` 切 x/dt/b/c/z 五段各 1 列，单头 mixer，
        // z 经 SiLU 与 mixer 输出 SwiGLU 门控，out_proj `[1,1]` 还原通道，最后加输入残差。
        let in_w = Parameter::frozen("in_w", fixture_f32(&[1, 5], &[1.0, 0.5, 1.0, 1.0, 1.0]));
        let in_proj = Linear::new("in_proj", in_w, None).expect("in_proj constructs");
        let out_w = Parameter::frozen("out_w", fixture_f32(&[1, 1], &[1.0]));
        let out_proj = Linear::new("out_proj", out_w, None).expect("out_proj constructs");

        let conv_w = Parameter::frozen("conv_w", fixture_f32(&[1, 1, 1], &[1.0]));
        let a = Parameter::frozen("a", fixture_f32(&[1, 1], &[-1.0]));
        let d = Parameter::frozen("d", fixture_f32(&[1, 1], &[0.0]));
        let dt_bias = Parameter::frozen("dt_bias", fixture_f32(&[1, 1], &[0.0]));
        let mixer = MambaMixer::new("mixer", conv_w, None, a, d, dt_bias, 1, 1, 1, 1, 1)
            .expect("mixer constructs");

        let segs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)];
        let config = MambaBlockConfig {
            head: 1,
            dim: 1,
            segs,
            residual: true,
        };

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[2, 1], &[1.0, 1.0]);

        let block = MambaBlock::new(
            "block",
            Box::new(in_proj),
            Box::new(mixer),
            Box::new(out_proj),
            config,
        )
        .expect("block constructs");

        let out = block
            .forward_one(&ctx, &registry, &x)
            .expect("block forward");
        let values = read_f32(&out);
        assert_eq!(out.shape().dims(), &[2, 1]);
        // z=1 → silu(1)≈0.73106；mixer y=[0.5, 0.803265]，门控后 ×silu(z)，残差 +x=[1,1]。
        assert!((values[0] - 1.365_53).abs() < 1e-5);
        assert!((values[1] - 1.587_23).abs() < 1e-5);
    });

    crate::rstest!(mamba_layer_wires_two_pre_norm_residuals, [] {
        // 四个子层均为恒等桩：`x ← x + id(x) = 2x`，第二段 `out ← 2x + id(2x) = 4x`，
        // 用以独立验证 MambaLayer 两段预归一残差的相加接线与子层递归收集。
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let layer = MambaLayer::new(
            "layer",
            Box::new(StubLayer::new("norm1")),
            Box::new(StubLayer::new("block")),
            Box::new(StubLayer::new("norm2")),
            Box::new(StubLayer::new("mlp")),
        );
        assert_eq!(layer.children().len(), 4);

        let x = fixture_f32(&[2, 1], &[1.0, 1.0]);
        let out = layer.forward_one(&ctx, &registry, &x).expect("mamba layer forward");
        assert_eq!(out.shape().dims(), &[2, 1]);
        let values = read_f32(&out);
        assert!((values[0] - 4.0).abs() < 1e-5);
        assert!((values[1] - 4.0).abs() < 1e-5);
    });

    crate::rstest!(top_level_stack_chains_norm_layer_norm_linear, [] {
        // 顶层编排：`RmsNorm → MambaLayer → RmsNorm → Linear(unembedding)`，验证层间形状贯通与
        // 子层递归收集。MambaLayer 内子层用恒等桩，聚焦串联接线而非各子层数值。
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();

        let norm1 = RmsNorm::new("norm1", Parameter::trainable("w", fixture_f32(&[2], &[1.0, 1.0])), 1e-2);
        let block = MambaLayer::new(
            "block",
            Box::new(StubLayer::new("n1")),
            Box::new(StubLayer::new("b")),
            Box::new(StubLayer::new("n2")),
            Box::new(StubLayer::new("m")),
        );
        let norm2 = RmsNorm::new("norm2", Parameter::trainable("w", fixture_f32(&[2], &[1.0, 1.0])), 1e-2);
        let unembed = Linear::new(
            "unembed",
            Parameter::trainable("weight", fixture_f32(&[2, 3], &[1.0; 6])),
            None,
        )
        .expect("linear constructs");

        let mut seq = Sequential::new("stack");
        seq.push(Box::new(norm1));
        seq.push(Box::new(block));
        seq.push(Box::new(norm2));
        seq.push(Box::new(unembed));
        assert_eq!(seq.len(), 4);

        let out = seq
            .forward_one(&ctx, &registry, &fixture_f32(&[1, 2], &[3.0, 4.0]))
            .expect("stack forward");
        assert_eq!(out.shape().dims(), &[1, 3]);
        assert!(read_f32(&out).iter().all(|v| v.is_finite()));
    });

    crate::rstest!(subset_state_prefix_strips_dot_and_misses, [] {
        let state = HashMap::from([
            (
                String::from("blk.weight"),
                fixture_f32(&[2], &[1.0, 2.0]),
            ),
            (
                String::from("blk.bias"),
                fixture_f32(&[2], &[3.0, 4.0]),
            ),
            (
                String::from("other.weight"),
                fixture_f32(&[2], &[5.0, 6.0]),
            ),
        ]);

        let blk = subset_state(&state, "blk.");
        assert!(blk.contains_key("weight"));
        assert!(blk.contains_key("bias"));
        assert!(!blk.contains_key("blk.weight"));

        assert!(subset_state(&state, "zzz.").is_empty());
    });

    crate::rstest!(factory_linear_missing_weight_rejected, [] {
        let registry = builtin_registry();
        let factory = registry.resolve(&LayerKind::Linear).expect("linear");
        assert!(factory
            .build(&spec(LayerKind::Linear, "lin"), &ParameterSet::new(Vec::new()), Vec::new())
            .is_err());
    });

    crate::rstest!(factory_embedding_missing_weight_rejected, [] {
        let registry = builtin_registry();
        let factory = registry.resolve(&LayerKind::Embedding).expect("embedding");
        assert!(factory
            .build(
                &spec(LayerKind::Embedding, "emb"),
                &ParameterSet::new(Vec::new()),
                Vec::new()
            )
            .is_err());
    });

    crate::rstest!(factory_gated_mlp_missing_child_rejected, [] {
        let registry = builtin_registry();
        let factory = registry.resolve(&LayerKind::GatedMlp).expect("gated mlp");
        assert!(factory
            .build(&spec(LayerKind::GatedMlp, "mlp"), &ParameterSet::new(Vec::new()), Vec::new())
            .is_err());
    });

    crate::rstest!(factory_residual_missing_child_rejected, [] {
        let registry = builtin_registry();
        let factory = registry.resolve(&LayerKind::Residual).expect("residual");
        assert!(factory
            .build(
                &spec(LayerKind::Residual, "res"),
                &ParameterSet::new(Vec::new()),
                Vec::new()
            )
            .is_err());
    });

    crate::rstest!(factory_rmsnorm_falls_back_to_default_eps, [] {
        let registry = builtin_registry();
        let factory = registry.resolve(&LayerKind::RmsNorm).expect("rmsnorm");
        let params = ParameterSet::new(vec![Parameter::trainable(
            "weight",
            fixture_f32(&[3], &[1.0, 1.0, 1.0]),
        )]);
        let layer = factory
            .build(&spec(LayerKind::RmsNorm, "rms"), &params, Vec::new())
            .expect("build rmsnorm");
        assert_eq!(layer.attrs().and_then(|a| a.f32("eps")), Some(1e-5));
    });

    crate::rstest!(factory_sequential_preserves_child_order, [] {
        let registry = builtin_registry();
        let factory = registry.resolve(&LayerKind::Sequential).expect("sequential");
        let children = vec![
            Box::new(StubLayer::new("a")) as Box<dyn Layer>,
            Box::new(StubLayer::new("b")) as Box<dyn Layer>,
        ];
        let layer = factory
            .build(&spec(LayerKind::Sequential, "seq"), &ParameterSet::new(Vec::new()), children)
            .expect("build sequential");
        let names: Vec<&str> = layer.children().iter().map(|c| c.name()).collect();
        assert_eq!(names, vec!["a", "b"]);
    });

    crate::rstest!(factory_gated_mlp_assembles_gate_up_down, [] {
        let registry = builtin_registry();
        let factory = registry.resolve(&LayerKind::GatedMlp).expect("gated mlp");
        let children = vec![
            Box::new(StubLayer::new("gate")) as Box<dyn Layer>,
            Box::new(StubLayer::new("up")) as Box<dyn Layer>,
            Box::new(StubLayer::new("down")) as Box<dyn Layer>,
        ];
        let layer = factory
            .build(&spec(LayerKind::GatedMlp, "mlp"), &ParameterSet::new(Vec::new()), children)
            .expect("build gated mlp");
        let names: Vec<&str> = layer.children().iter().map(|c| c.name()).collect();
        assert_eq!(names, vec!["gate", "up", "down"]);
    });

    crate::rstest!(factory_stateless_activations_build, [] {
        let registry = builtin_registry();
        for kind in [LayerKind::Softmax, LayerKind::Gelu] {
            let factory = registry.resolve(&kind).expect("activation factory");
            let layer = factory
                .build(&spec(kind.clone(), "act"), &ParameterSet::new(Vec::new()), Vec::new())
                .expect("build activation");
            assert_eq!(layer.kind(), kind);
        }
    });

    crate::rstest!(mimo_mixer_constructor_reconciles_nine_slots, [] {
        // 小几何 H=2, R=2, S=4, headdim=4；九槽形状对账通过，参数树导出九项，前向未接递归通道。
        let (h, r, s, hd) = (2, 2, 4, 4);
        let p = |name: &str, dims: &[usize], n: usize| {
            Parameter::frozen(name, fixture_f32(dims, &vec![1.0; n]))
        };
        let mixer = MimoMixer::new(
            "mixer",
            p("dt_bias", &[h], h),
            p("D", &[h], h),
            p("B_bias", &[h, r, s], h * r * s),
            p("C_bias", &[h, r, s], h * r * s),
            p("mimo_x", &[h, r, hd], h * r * hd),
            p("mimo_z", &[h, r, hd], h * r * hd),
            p("mimo_o", &[h, r, hd], h * r * hd),
            p("B_norm.weight", &[s], s),
            p("C_norm.weight", &[s], s),
            h,
            r,
            s,
            hd,
            1,
        )
        .expect("mimo mixer constructs");
        assert_eq!(mixer.heads(), h);
        assert_eq!(mixer.parameters().len(), 9);
        let attrs = mixer.attrs().expect("attrs");
        assert_eq!(attrs.i64("rank"), Some(r as i64));
        assert_eq!(attrs.i64("state"), Some(s as i64));
        assert_eq!(attrs.i64("headdim"), Some(hd as i64));
        assert!(mixer.is_recurrent());

        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let err = match mixer.forward_one(
            &ctx,
            &registry,
            &fixture_f32(&[1, 8], &[0.0; 8]),
        ) {
            Err(e) => e,
            Ok(_) => panic!("forward must report unwired recurrent state"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(mimo_mixer_weights_host_maps_seven_weight_slots, [] {
        // 小几何 h=2, r=2, s=4, hd=4；七槽映射到 host MimoWeights，B/C_bias 不入权重包。
        let (h, r, s, hd) = (2, 2, 4, 4);
        let slot = |name: &str, dims: &[usize], elems: Vec<f32>| {
            Parameter::frozen(name, fixture_f32(dims, &elems))
        };
        let mixer = MimoMixer::new(
            "mixer",
            slot("dt_bias", &[h], vec![0.1, 0.2]),
            slot("D", &[h], vec![0.3, 0.4]),
            slot("B_bias", &[h, r, s], vec![1.0; h * r * s]),
            slot("C_bias", &[h, r, s], vec![1.0; h * r * s]),
            slot("mimo_x", &[h, r, hd], vec![0.7; h * r * hd]),
            slot("mimo_z", &[h, r, hd], vec![0.8; h * r * hd]),
            slot("mimo_o", &[h, r, hd], vec![0.9; h * r * hd]),
            slot("B_norm.weight", &[s], vec![0.5; s]),
            slot("C_norm.weight", &[s], vec![0.6; s]),
            h,
            r,
            s,
            hd,
            1,
        )
        .expect("mimo mixer constructs");

        let w = mixer.weights_host::<f32>().expect("weights host");
        assert_eq!(w.dt_bias.dims, &[h]);
        assert_eq!(w.dt_bias.elems, vec![0.1, 0.2]);
        assert_eq!(w.d.elems, vec![0.3, 0.4]);
        assert_eq!(w.b_norm_w.dims, &[s]);
        assert_eq!(w.b_norm_w.elems, vec![0.5; s]);
        assert_eq!(w.c_norm_w.elems, vec![0.6; s]);
        assert_eq!(w.mimo_x.dims, &[h, r, hd]);
        assert!(w.mimo_x.elems.iter().all(|v| *v == 0.7));
        assert!(w.mimo_z.elems.iter().all(|v| *v == 0.8));
        assert!(w.mimo_o.elems.iter().all(|v| *v == 0.9));
        // 九槽参数在位；B/C_bias 未进 host 权重包。
        assert_eq!(mixer.parameters().len(), 9);
    });

    crate::rstest!(mimo_mixer_constructor_rejects_slot_shape_mismatch, [] {
        let (h, r, s, hd) = (2, 2, 4, 4);
        let p = |name: &str, dims: &[usize], n: usize| {
            Parameter::frozen(name, fixture_f32(dims, &vec![1.0; n]))
        };
        // mimo_o 末维 headdim 4 误填 3，构造期形状对账必须拒绝。
        let bad_o = Parameter::frozen(
            "mimo_o",
            fixture_f32(&[h, r, 3], &vec![1.0; h * r * 3]),
        );
        let err = match MimoMixer::new(
            "mixer",
            p("dt_bias", &[h], h),
            p("D", &[h], h),
            p("B_bias", &[h, r, s], h * r * s),
            p("C_bias", &[h, r, s], h * r * s),
            p("mimo_x", &[h, r, hd], h * r * hd),
            p("mimo_z", &[h, r, hd], h * r * hd),
            bad_o,
            p("B_norm.weight", &[s], s),
            p("C_norm.weight", &[s], s),
            h,
            r,
            s,
            hd,
            1,
        ) {
            Err(e) => e,
            Ok(_) => panic!("shape mismatch should reject"),
        };
        assert!(matches!(err, FrameError::ShapeMismatch { .. }));
    });

    crate::rstest!(mimo_block_constructor_holds_eight_segments_and_reports_unwired, [] {
        let segs: Vec<(usize, usize)> = vec![
            (0, 2),
            (2, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 10),
        ];
        let block = MimoBlock::new(
            "block",
            Box::new(StubLayer::new("in_proj")),
            Box::new(StubLayer::new("mixer")),
            Box::new(StubLayer::new("out_proj")),
            segs.clone(),
            true,
            AttrMap::default(),
        )
        .expect("mimo block constructs");
        assert_eq!(block.kind(), LayerKind::MimoBlock);
        assert_eq!(block.segments(), &segs[..]);
        assert!(block.residual());
        assert!(block.is_recurrent());
        let names: Vec<&str> = block.children().iter().map(|c| c.name()).collect();
        assert_eq!(names, vec!["in_proj", "mixer", "out_proj"]);

        // 递归状态通道未接：前向必须返回明确未接状态，不伪装跑通。
        let ctx = fixture_cpu_ctx();
        let kernels = fixture_reference_registry();
        let err = match block.forward_one(
            &ctx,
            &kernels,
            &fixture_f32(&[1, 8], &[0.0; 8]),
        ) {
            Err(e) => e,
            Ok(_) => panic!("mimo block forward must report unwired recurrent state"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(mimo_block_forward_runs_sequence_scan_with_host_oracle, [] {
        // 小几何 N=1, R=1, S=2, H=1, Rd=1；整段序列 `[L, d_model]` 经 in_proj → 八段列切
        // → host `mimo_block_seq` 栈上递归扫描 → out_proj 回模型维，形状贯通、零状态起流转。
        let (head, rank, state, hd, rd) = (1, 1, 2, 1, 1);
        let (d_model, l) = (2, 2);
        let widths = [head * hd, head * hd, rank * state, rank * state, head, head, head, rd];
        let mut segs = Vec::with_capacity(8);
        let mut cursor = 0usize;
        for w in widths {
            segs.push((cursor, cursor + w));
            cursor += w;
        }
        let proj_w = cursor;

        let p = |name: &str, dims: &[usize], elems: Vec<f32>| {
            Parameter::frozen(name, fixture_f32(dims, &elems))
        };
        let mixer = MimoMixer::new(
            "mixer",
            p("dt_bias", &[head], vec![0.0; head]),
            p("D", &[head], vec![1.0; head]),
            p("B_bias", &[head, rank, state], vec![1.0; head * rank * state]),
            p("C_bias", &[head, rank, state], vec![1.0; head * rank * state]),
            p("mimo_x", &[head, rank, hd], vec![1.0; head * rank * hd]),
            p("mimo_z", &[head, rank, hd], vec![1.0; head * rank * hd]),
            p("mimo_o", &[head, rank, hd], vec![1.0; head * rank * hd]),
            p("B_norm.weight", &[state], vec![1.0; state]),
            p("C_norm.weight", &[state], vec![1.0; state]),
            head,
            rank,
            state,
            hd,
            rd,
        )
        .expect("mimo mixer");

        let in_proj = Linear::new(
            "in_proj",
            p("weight", &[d_model, proj_w], vec![1.0; d_model * proj_w]),
            None,
        )
        .expect("in proj");
        let out_proj = Linear::new(
            "out_proj",
            p("weight", &[head * hd, d_model], vec![1.0; head * hd * d_model]),
            None,
        )
        .expect("out proj");

        let mut attrs = AttrMap::default();
        attrs.set("head", AttrValue::I64(head as i64));
        attrs.set("rank", AttrValue::I64(rank as i64));
        attrs.set("state", AttrValue::I64(state as i64));
        attrs.set("headdim", AttrValue::I64(hd as i64));
        attrs.set("rope_angles", AttrValue::I64(rd as i64));

        let block = MimoBlock::new(
            "block",
            Box::new(in_proj),
            Box::new(mixer),
            Box::new(out_proj),
            segs,
            false,
            attrs,
        )
        .expect("mimo block");

        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let input = fixture_f32(&[l, d_model], &vec![1.0; l * d_model]);
        let outs = block
            .forward(&ctx, &registry, &[input])
            .expect("sequence forward runs");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].shape().dims(), &[l, d_model]);
    });

    crate::rstest!(mimo_block_constructor_rejects_bad_segment_table, [] {
        let mk = |segs: Vec<(usize, usize)>| {
            MimoBlock::new(
                "block",
                Box::new(StubLayer::new("in_proj")),
                Box::new(StubLayer::new("mixer")),
                Box::new(StubLayer::new("out_proj")),
                segs,
                true,
                AttrMap::default(),
            )
        };
        // 段数不符（7 段，应为 8）。
        let seven = vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)];
        assert!(mk(seven).is_err());
        // 左右不连续：第二段起点 3 ≠ 前段终点 2。
        let gap = vec![
            (0, 2),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 10),
        ];
        assert!(mk(gap).is_err());
    });

    crate::rstest!(factory_mimo_block_builds_from_eight_attr_segments, [] {
        let registry = builtin_registry();
        let mut spec = spec(LayerKind::MimoBlock, "block");
        let names = ["z", "x", "B", "C", "dd_dt", "dd_A", "trap", "angles"];
        let widths = [2, 2, 1, 1, 1, 1, 1, 1];
        let mut cursor = 0usize;
        for (name, w) in names.iter().zip(widths.iter()) {
            let lo = cursor;
            cursor += w;
            let hi = cursor;
            spec.attrs.set(format!("seg_{name}"), AttrValue::I64(lo as i64));
            spec.attrs
                .set(format!("seg_{name}_hi"), AttrValue::I64(hi as i64));
        }
        let children = vec![
            Box::new(StubLayer::new("in_proj")) as Box<dyn Layer>,
            Box::new(StubLayer::new("mixer")) as Box<dyn Layer>,
            Box::new(StubLayer::new("out_proj")) as Box<dyn Layer>,
        ];
        let layer = registry
            .resolve(&LayerKind::MimoBlock)
            .expect("mimo block factory")
            .build(&spec, &ParameterSet::new(Vec::new()), children)
            .expect("build mimo block");
        assert_eq!(layer.kind(), LayerKind::MimoBlock);
    });

    crate::rstest!(mimo_state_zero_initializes_four_recurrent_slots, [] {
        // N=2, R=2, S=4, H=4, Rd=1；四件状态形状对齐上游 `allocate_inference_cache`，初值全零。
        let state = MimoState::zero(2, 2, 4, 4, 1).expect("mimo state zero");
        assert_eq!(state.angle().shape().dims(), &[2, 1]);
        assert_eq!(state.ssm().shape().dims(), &[2, 4, 4]);
        assert_eq!(state.k().shape().dims(), &[2, 2, 4]);
        assert_eq!(state.v().shape().dims(), &[2, 4]);
        for slot in [state.angle(), state.ssm(), state.k(), state.v()] {
            assert!(read_f32(slot).iter().all(|v| *v == 0.0));
        }
    });

    crate::rstest!(mimo_state_bridge_to_host_carries_slot_shapes_and_zeros, [] {
        // D1 状态桥：zero 四件视图读出 host Slice，维度与零值一致。
        let state = MimoState::zero(2, 2, 4, 4, 1).expect("mimo state zero");
        let host = state.to_host::<f32>().expect("into host state");
        assert_eq!(host.angle.dims, &[2, 1]);
        assert_eq!(host.ssm.dims, &[2, 4, 4]);
        assert_eq!(host.k.dims, &[2, 2, 4]);
        assert_eq!(host.v.dims, &[2, 4]);
        assert!(host.angle.elems.iter().all(|v| *v == 0.0));
        assert!(host.ssm.elems.iter().all(|v| *v == 0.0));
        assert!(host.k.elems.iter().all(|v| *v == 0.0));
        assert!(host.v.elems.iter().all(|v| *v == 0.0));
    });

    crate::rstest!(mimo_state_bridge_round_trips_host_slots, [] {
        // D1 状态桥：host 非零四件 → 层侧视图 → 回 host Slice，维度与元素逐件往返一致。
        let host = MimoStateHost {
            angle: Slice {
                dims: vec![2, 1],
                elems: vec![0.5, -0.25],
            },
            ssm: Slice {
                dims: vec![2, 4, 4],
                elems: vec![0.25; 32],
            },
            k: Slice {
                dims: vec![2, 2, 4],
                elems: vec![0.75; 16],
            },
            v: Slice {
                dims: vec![2, 4],
                elems: vec![1.5; 8],
            },
        };
        let state =
            MimoState::from_host::<f32>(host, DeviceId::cpu()).expect("from host state");
        let back = state.to_host::<f32>().expect("into host round trip");
        assert_eq!(back.angle.dims, vec![2, 1]);
        assert_eq!(back.ssm.dims, vec![2, 4, 4]);
        assert_eq!(back.k.dims, vec![2, 2, 4]);
        assert_eq!(back.v.dims, vec![2, 4]);
        assert_eq!(back.angle.elems, vec![0.5, -0.25]);
        assert_eq!(back.ssm.elems, vec![0.25; 32]);
        assert_eq!(back.k.elems, vec![0.75; 16]);
        assert_eq!(back.v.elems, vec![1.5; 8]);
    });
}
