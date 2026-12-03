//! 蓝图 → 实例装配链：按 [`LayerSpec`] 树递归解析权重袋 [`WeightBag`]，经
//! [`LayerRegistry`] 工厂构造擦除层 [`Layer`]。
//!
//! 分工：
//! - 蓝图（[`LayerSpec`]）只声明族 / 超参 / 参数规格 / 子层引用，不碰内核与设备；
//! - 装配层按点分路径把权重袋条目解析成 [`ParameterSet`]，并递归装配子层；
//! - 工厂只做一致性对账，不重复查找权重（见 [`LayerFactory::build`]）。
//!
//! 路径约定：权重袋键为点分层级路径 `{parent}.{layer}.{param}`；顶层父路径为空，
//! 规范化时去掉前导点。参数规格 [`ParamSpec::dims`] 非空即在装配期对账张量形状，
//! 空表表示该轴任意（由工厂 / 后端档案按族对账）。

use crate::prof::operator::{AttrMap, AttrValue};
use crate::prof::parameter::{Parameter, ParameterSet};
use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;

use super::layer::{Layer, LayerRegistry};
use super::spec::{LayerSpec, ParamSpec};

/// 按蓝图树 + 权重袋递归装配顶层层。路径从根（空前缀）开始。
pub fn assemble(
    registry: &LayerRegistry,
    spec: &LayerSpec,
    bag: &WeightBag,
) -> Result<Box<dyn Layer>> {
    assemble_into(registry, spec, bag, "")
}

fn assemble_into(
    registry: &LayerRegistry,
    spec: &LayerSpec,
    bag: &WeightBag,
    parent: &str,
) -> Result<Box<dyn Layer>> {
    let factory = registry.resolve(&spec.kind).ok_or_else(|| {
        FrameError::InvalidState(format!(
            "assembly: no factory registered for kind `{}`",
            spec.kind.as_str()
        ))
    })?;

    let child_path = join_path(parent, &spec.name);
    let children = spec
        .children
        .iter()
        .map(|child| assemble_into(registry, child, bag, &child_path))
        .collect::<Result<Vec<_>>>()?;

    let params = resolve_params(spec, bag, &child_path)?;
    factory.build(spec, &params, children)
}

/// 按参数规格从权重袋解析参数；形状规格非空时对账条目张量形状。
fn resolve_params(spec: &LayerSpec, bag: &WeightBag, path: &str) -> Result<ParameterSet> {
    let mut params = Vec::with_capacity(spec.params.len());
    for ps in &spec.params {
        let key = join_path(path, &ps.name);
        let entry = bag.get(&key).ok_or_else(|| {
            FrameError::InvalidState(format!("assembly: weight `{key}` missing from bag"))
        })?;
        check_param_shape(ps, &key, entry.tensor.shape().dims())?;
        let parameter = if ps.trainable {
            Parameter::trainable(&ps.name, entry.tensor.clone())
        } else {
            Parameter::frozen(&ps.name, entry.tensor.clone())
        };
        params.push(parameter);
    }
    Ok(ParameterSet::new(params))
}

fn check_param_shape(ps: &ParamSpec, key: &str, actual: &[usize]) -> Result<()> {
    if ps.dims.is_empty() {
        return Ok(());
    }
    if ps.dims.len() != actual.len() {
        return Err(FrameError::shape_mismatch(&ps.dims, actual));
    }
    for (expected, got) in ps.dims.iter().zip(actual) {
        if expected != got {
            return Err(FrameError::shape_mismatch(&ps.dims, actual));
        }
    }
    let _ = key;
    Ok(())
}

/// 拼接点分路径；父路径为空时不产生前导点。
fn join_path(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_string()
    } else {
        format!("{parent}.{name}")
    }
}

/// Mamba 顶层栈架构超参：纯事实数值，不绑权重 dtype / 设备。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MambaArch {
    pub d_model: usize,
    pub d_state: usize,
    pub heads: usize,
    pub rank: usize,
    pub kernel: usize,
    pub vocab: usize,
    pub layers: usize,
    pub intermediate: usize,
}

/// 由架构超参生成顶层串联蓝图：`Embedding → N×MambaLayer → RmsNorm → Linear(unembed)`。
///
/// 叶子参数规格只填可由超参直接确定的维度（嵌入 / 归一化 / 投影）；SSM 子层的段边界与
/// 偏差参数规格留待权重装载口径回填（见蓝图 `params` / `attrs`），此处不臆造未拍板的
/// MIMO 头维排列。生成的蓝图经 [`LayerSpec::validate`] 对账后再装配。
pub fn stack_spec(arch: &MambaArch) -> LayerSpec {
    let mut children = Vec::with_capacity(arch.layers + 3);
    children.push(embedding_spec("embedding", arch.vocab, arch.d_model));
    for index in 0..arch.layers {
        let name = format!("layer.{index}");
        children.push(mamba_layer_spec(&name, arch));
    }
    children.push(rmsnorm_spec("final_norm", arch.d_model));
    children.push(linear_spec(
        "unembed",
        arch.d_model,
        arch.vocab,
        /* bias */ false,
    ));

    LayerSpec {
        kind: super::kind::LayerKind::Sequential,
        name: "model".to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params: vec![],
        children,
        op_chain: vec![],
    }
}

fn rmsnorm_spec(name: &str, dim: usize) -> LayerSpec {
    LayerSpec {
        kind: super::kind::LayerKind::RmsNorm,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: rmsnorm_attrs(),
        params: vec![weight_param("weight", 1, vec![dim], true)],
        children: vec![],
        op_chain: vec![],
    }
}

fn linear_spec(name: &str, r#in: usize, out: usize, bias: bool) -> LayerSpec {
    let mut params = vec![weight_param("weight", 2, vec![r#in, out], true)];
    if bias {
        params.push(weight_param("bias", 1, vec![out], true));
    }
    LayerSpec {
        kind: super::kind::LayerKind::Linear,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params,
        children: vec![],
        op_chain: vec![],
    }
}

fn embedding_spec(name: &str, vocab: usize, dim: usize) -> LayerSpec {
    LayerSpec {
        kind: super::kind::LayerKind::Embedding,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params: vec![weight_param("weight", 2, vec![vocab, dim], false)],
        children: vec![],
        op_chain: vec![],
    }
}

fn mamba_layer_spec(name: &str, arch: &MambaArch) -> LayerSpec {
    let norm1 = rmsnorm_spec("norm1", arch.d_model);
    let block = mamba_block_spec("block", arch);
    let norm2 = rmsnorm_spec("norm2", arch.d_model);
    let mlp = gated_mlp_spec("mlp", arch.d_model, arch.intermediate);

    LayerSpec {
        kind: super::kind::LayerKind::MambaLayer,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params: vec![],
        children: vec![norm1, block, norm2, mlp],
        op_chain: vec![],
    }
}

fn mamba_block_spec(name: &str, arch: &MambaArch) -> LayerSpec {
    let in_proj = linear_spec("in_proj", arch.d_model, arch.d_model * 2, false);
    let mixer = mamba_mixer_spec("mixer", arch);
    let out_proj = linear_spec("out_proj", arch.d_model * 2, arch.d_model, false);

    let mut attrs = AttrMap::default();
    attrs.set("head", AttrValue::I64(arch.heads as i64));
    attrs.set("dim", AttrValue::I64(arch.d_model as i64));
    attrs.set("state", AttrValue::I64(arch.d_state as i64));
    attrs.set("rank", AttrValue::I64(arch.rank as i64));
    attrs.set("kernel", AttrValue::I64(arch.kernel as i64));
    attrs.set("residual", AttrValue::Bool(true));

    LayerSpec {
        kind: super::kind::LayerKind::MambaBlock,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs,
        params: vec![],
        children: vec![in_proj, mixer, out_proj],
        op_chain: vec![],
    }
}

fn mamba_mixer_spec(name: &str, arch: &MambaArch) -> LayerSpec {
    let mut attrs = AttrMap::default();
    attrs.set("head", AttrValue::I64(arch.heads as i64));
    attrs.set("dim", AttrValue::I64(arch.d_model as i64));
    attrs.set("state", AttrValue::I64(arch.d_state as i64));
    attrs.set("rank", AttrValue::I64(arch.rank as i64));
    attrs.set("kernel", AttrValue::I64(arch.kernel as i64));
    LayerSpec {
        kind: super::kind::LayerKind::MambaMixer,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs,
        params: vec![],
        children: vec![],
        op_chain: vec![],
    }
}

fn gated_mlp_spec(name: &str, d_model: usize, intermediate: usize) -> LayerSpec {
    let gate = linear_spec("gate", d_model, intermediate, false);
    let up = linear_spec("up", d_model, intermediate, false);
    let down = linear_spec("down", intermediate, d_model, false);
    LayerSpec {
        kind: super::kind::LayerKind::GatedMlp,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params: vec![],
        children: vec![gate, up, down],
        op_chain: vec![],
    }
}

fn weight_param(name: &str, rank: usize, dims: Vec<usize>, trainable: bool) -> ParamSpec {
    ParamSpec {
        name: name.to_string(),
        rank,
        dims,
        dtype: None,
        trainable,
    }
}

fn rmsnorm_attrs() -> AttrMap {
    let mut attrs = AttrMap::default();
    attrs.set("eps", AttrValue::F32(1e-5));
    attrs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::builtin_registry;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};
    use crate::weight::{FormatKind, WeightEntry};

    fn bag_with(entries: Vec<(&str, Vec<usize>, Vec<f32>)>) -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::Torch);
        for (name, dims, elems) in entries {
            let view = fixture_f32(&dims, &elems);
            bag.insert(name, WeightEntry::new(view))
                .expect("bag insert");
        }
        bag
    }

    crate::rstest!(assemble_resolves_nested_weights_and_forward, [] {
        // 小蓝图：两层 Sequential 串联 RmsNorm → Linear；权重按点分路径装入袋中。
        let spec = LayerSpec {
            kind: super::super::kind::LayerKind::Sequential,
            name: "model".to_string(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: vec![],
            children: vec![
                rmsnorm_spec("norm", 2),
                linear_spec("head", 2, 3, false),
            ],
            op_chain: vec![],
        };
        spec.validate().expect("spec valid");

        let bag = bag_with(vec![
            ("model.norm.weight", vec![2], vec![1.0, 1.0]),
            ("model.head.weight", vec![2, 3], vec![1.0; 6]),
        ]);

        let registry = builtin_registry();
        let layer = assemble(&registry, &spec, &bag).expect("assemble");
        assert_eq!(layer.name(), "model");

        let ctx = fixture_cpu_ctx();
        let kernels = fixture_reference_registry();
        let out = layer
            .forward_one(&ctx, &kernels, &fixture_f32(&[1, 2], &[3.0, 4.0]))
            .expect("forward");
        assert_eq!(out.shape().dims(), &[1, 3]);
        assert!(read_f32(&out).iter().all(|v| v.is_finite()));
    });

    crate::rstest!(assemble_rejects_missing_weight, [] {
        let spec = linear_spec("head", 2, 3, false);
        let bag = WeightBag::new(FormatKind::Torch);
        let registry = builtin_registry();
        let err = match assemble(&registry, &spec, &bag) {
            Err(e) => e,
            Ok(_) => panic!("missing weight should reject"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(assemble_rejects_shape_mismatch, [] {
        let spec = linear_spec("head", 2, 3, false);
        let bag = bag_with(vec![("head.weight", vec![2, 2], vec![1.0; 4])]);
        let registry = builtin_registry();
        let err = match assemble(&registry, &spec, &bag) {
            Err(e) => e,
            Ok(_) => panic!("shape mismatch should reject"),
        };
        assert!(matches!(err, FrameError::ShapeMismatch { .. }));
    });

    crate::rstest!(stack_spec_generates_n_layer_tree_and_validates, [] {
        let arch = MambaArch {
            d_model: 8,
            d_state: 4,
            heads: 2,
            rank: 2,
            kernel: 2,
            vocab: 32,
            layers: 3,
            intermediate: 12,
        };
        let spec = stack_spec(&arch);
        spec.validate().expect("stack spec valid");
        // embedding + 3×mamba_layer + final_norm + unembed
        assert_eq!(spec.children.len(), 1 + arch.layers + 2);

        let embedding = &spec.children[0];
        assert_eq!(embedding.params[0].dims, vec![arch.vocab, arch.d_model]);
        let unembed = spec.children.last().expect("unembed");
        assert_eq!(unembed.params[0].dims, vec![arch.d_model, arch.vocab]);

        let layer = &spec.children[1];
        assert_eq!(layer.children.len(), 4);
    });
}
