//! 内置层族注册表：工厂闭包按蓝图族名派发，核心不写按具体层的 `match` 分支。
//!
//! 新层族 = 层结构体 + 前向实现（见 [`super::basic`] / [`super::ssm`]）+ 一条构造闭包经
//! [`LayerRegistry::register`] 加入本注册表，不改派发代码。

use crate::nn::basic::{
    Embedding, GatedMlp, Gelu, LayerNorm, Linear, Residual, RmsNorm, Sequential, Softmax,
};
use crate::nn::kind::LayerKind;
use crate::nn::layer::{Layer, LayerFactory, LayerRegistry};
use crate::nn::spec::LayerSpec;
use crate::nn::ssm::{
    MambaBlock, MambaBlockConfig, MambaLayer, MambaMixer, MimoBlock, MimoMixer, MIMO_BLOCK_SEGS,
};
use crate::prof::parameter::{Parameter, ParameterSet};
use crate::std::error::{FrameError, Result};
use std::sync::Arc;

fn missing_param(name: &str) -> FrameError {
    FrameError::NotFound(format!("layer factory: param `{name}` missing"))
}

/// 工厂构造闭包：蓝图 + 已解析参数 + 已装配子层 → 装箱层。
type BuildLayer = Box<
    dyn Fn(&LayerSpec, &ParameterSet, Vec<Box<dyn Layer>>) -> Result<Box<dyn Layer>> + Send + Sync,
>;

/// 函数式工厂：族标识与构造闭包成对登记，不再为每一族写一个空结构体 + trait 实现。
struct FnFactory {
    kind: LayerKind,
    build: BuildLayer,
}

impl LayerFactory for FnFactory {
    fn kind(&self) -> LayerKind {
        self.kind.clone()
    }

    fn build(
        &self,
        spec: &LayerSpec,
        params: &ParameterSet,
        children: Vec<Box<dyn Layer>>,
    ) -> Result<Box<dyn Layer>> {
        (self.build)(spec, params, children)
    }
}

fn factory(kind: LayerKind, build: BuildLayer) -> Arc<dyn LayerFactory> {
    Arc::new(FnFactory { kind, build })
}

/// 取必填参数；缺失进工厂错误。
fn require_param(params: &ParameterSet, name: &str) -> Result<Parameter> {
    params.get(name).cloned().ok_or_else(|| missing_param(name))
}

/// 擦除装箱：工厂闭包结尾统一调用，免去逐处 `Box::new(l) as Box<dyn Layer>`。
fn boxed<L: Layer + 'static>(layer: L) -> Box<dyn Layer> {
    Box::new(layer)
}

/// 弹出容器子层；`label` 为族:槽位名，缺失按原文案报错。
fn take_child(children: &mut Vec<Box<dyn Layer>>, label: &str) -> Result<Box<dyn Layer>> {
    children
        .pop()
        .ok_or_else(|| FrameError::InvalidState(format!("{label} child missing")))
}

/// 读几何 attrs 为 `usize`；缺省回退 `default`。
fn attr_usize(spec: &LayerSpec, key: &str, default: usize) -> usize {
    spec.attrs.i64(key).unwrap_or(default as i64) as usize
}

/// 内置层族注册表：九族工厂常驻；新层族写一条构造闭包经 [`LayerRegistry::register`]
/// 加入，不改本函数以外的派发代码。
pub fn builtin_registry() -> LayerRegistry {
    let mut registry = LayerRegistry::new();

    registry.register(factory(
        LayerKind::Linear,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            let bias = params.get("bias").cloned();
            Linear::new(&spec.name, weight, bias).map(boxed)
        }),
    ));
    registry.register(factory(
        LayerKind::Embedding,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            Embedding::new(&spec.name, weight).map(boxed)
        }),
    ));
    registry.register(factory(
        LayerKind::RmsNorm,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            let eps = spec.attrs.f32("eps").unwrap_or(1e-5);
            Ok(boxed(RmsNorm::new(&spec.name, weight, eps)))
        }),
    ));
    registry.register(factory(
        LayerKind::LayerNorm,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            let eps = spec.attrs.f32("eps").unwrap_or(1e-5);
            Ok(boxed(LayerNorm::new(&spec.name, weight, eps)))
        }),
    ));
    registry.register(factory(
        LayerKind::Softmax,
        Box::new(|spec, _params, _| Ok(boxed(Softmax::new(&spec.name)))),
    ));
    registry.register(factory(
        LayerKind::Gelu,
        Box::new(|spec, _params, _| Ok(boxed(Gelu::new(&spec.name)))),
    ));
    registry.register(factory(
        LayerKind::GatedMlp,
        Box::new(|spec, _params, mut children| {
            let down = take_child(&mut children, "gated_mlp: down")?;
            let up = take_child(&mut children, "gated_mlp: up")?;
            let gate = take_child(&mut children, "gated_mlp: gate")?;
            Ok(boxed(GatedMlp::new(&spec.name, gate, up, down)))
        }),
    ));
    registry.register(factory(
        LayerKind::Sequential,
        Box::new(|spec, _params, children| {
            let mut seq = Sequential::new(&spec.name);
            for child in children {
                seq.push(child);
            }
            Ok(boxed(seq))
        }),
    ));
    registry.register(factory(
        LayerKind::Residual,
        Box::new(|spec, _params, mut children| {
            let inner = take_child(&mut children, "residual: inner")?;
            Ok(boxed(Residual::new(&spec.name, inner)))
        }),
    ));
    registry.register(factory(
        LayerKind::MambaMixer,
        Box::new(|spec, params, _| {
            let conv_w = require_param(params, "conv_w")?;
            let conv_b = params.get("conv_b").cloned();
            let a = require_param(params, "a")?;
            let d = require_param(params, "d")?;
            let dt_bias = require_param(params, "dt_bias")?;
            let head = attr_usize(spec, "head", 1);
            let dim = attr_usize(spec, "dim", 1);
            let state = attr_usize(spec, "state", 1);
            let kernel = attr_usize(spec, "kernel", 2);
            let rank = attr_usize(spec, "rank", 1);
            MambaMixer::new(
                &spec.name, conv_w, conv_b, a, d, dt_bias, head, dim, state, kernel, rank,
            )
            .map(boxed)
        }),
    ));
    registry.register(factory(
        LayerKind::MimoMixer,
        Box::new(|spec, params, _| {
            let dt_bias = require_param(params, "dt_bias")?;
            let d = require_param(params, "D")?;
            let b_bias = require_param(params, "B_bias")?;
            let c_bias = require_param(params, "C_bias")?;
            let mimo_x = require_param(params, "mimo_x")?;
            let mimo_z = require_param(params, "mimo_z")?;
            let mimo_o = require_param(params, "mimo_o")?;
            let b_norm = require_param(params, "B_norm.weight")?;
            let c_norm = require_param(params, "C_norm.weight")?;
            let head = attr_usize(spec, "head", 1);
            let rank = attr_usize(spec, "rank", 1);
            let state = attr_usize(spec, "state", 1);
            let headdim = attr_usize(spec, "headdim", 1);
            let rope_angles = attr_usize(spec, "rope_angles", 0);
            MimoMixer::new(
                &spec.name,
                dt_bias,
                d,
                b_bias,
                c_bias,
                mimo_x,
                mimo_z,
                mimo_o,
                b_norm,
                c_norm,
                head,
                rank,
                state,
                headdim,
                rope_angles,
            )
            .map(boxed)
        }),
    ));
    registry.register(factory(
        LayerKind::MambaBlock,
        Box::new(|spec, _params, mut children| {
            let out_proj = take_child(&mut children, "mamba_block: out_proj")?;
            let mixer = take_child(&mut children, "mamba_block: mixer")?;
            let in_proj = take_child(&mut children, "mamba_block: in_proj")?;
            let head = attr_usize(spec, "head", 1);
            let dim = attr_usize(spec, "dim", 1);
            let residual = spec.attrs.bool("residual").unwrap_or(true);
            let seg = |key: &str| -> Result<(usize, usize)> {
                let s = spec.attrs.shape(key).ok_or_else(|| {
                    FrameError::InvalidState(format!("mamba_block: attr `{key}` missing"))
                })?;
                if s.len() != 2 {
                    return Err(FrameError::shape_mismatch(&[2], &[s.len()]));
                }
                Ok((s[0], s[1]))
            };
            let segs = [
                seg("seg_x")?,
                seg("seg_dt")?,
                seg("seg_b")?,
                seg("seg_c")?,
                seg("seg_z")?,
            ];
            let config = MambaBlockConfig {
                head,
                dim,
                segs,
                residual,
            };
            MambaBlock::new(&spec.name, in_proj, mixer, out_proj, config).map(boxed)
        }),
    ));
    registry.register(factory(
        LayerKind::MimoBlock,
        Box::new(|spec, _params, mut children| {
            let out_proj = take_child(&mut children, "mimo_block: out_proj")?;
            let mixer = take_child(&mut children, "mimo_block: mixer")?;
            let in_proj = take_child(&mut children, "mimo_block: in_proj")?;
            let residual = spec.attrs.bool("residual").unwrap_or(true);
            let mut segs = Vec::with_capacity(MIMO_BLOCK_SEGS.len());
            for name in MIMO_BLOCK_SEGS {
                let lo = spec.attrs.i64(&format!("seg_{name}")).ok_or_else(|| {
                    FrameError::InvalidState(format!("mimo_block: attr `seg_{name}` missing"))
                })? as usize;
                let hi = spec.attrs.i64(&format!("seg_{name}_hi")).ok_or_else(|| {
                    FrameError::InvalidState(format!("mimo_block: attr `seg_{name}_hi` missing"))
                })? as usize;
                segs.push((lo, hi));
            }
            MimoBlock::new(
                &spec.name,
                in_proj,
                mixer,
                out_proj,
                segs,
                residual,
                spec.attrs.clone(),
            )
            .map(boxed)
        }),
    ));
    registry.register(factory(
        LayerKind::MambaLayer,
        Box::new(|spec, _params, mut children| {
            let mlp = take_child(&mut children, "mamba_layer: mlp")?;
            let norm2 = take_child(&mut children, "mamba_layer: norm2")?;
            let block = take_child(&mut children, "mamba_layer: block")?;
            let norm1 = take_child(&mut children, "mamba_layer: norm1")?;
            Ok(boxed(MambaLayer::new(&spec.name, norm1, block, norm2, mlp)))
        }),
    ));

    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::kind::LayerKind;
    use crate::nn::spec::LayerSpec;
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::test::fixture_f32;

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
            attrs: crate::prof::operator::AttrMap::default(),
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
}
