//! 内置层实现：线性、嵌入、归一化、激活、门控 MLP 与组合容器。
//!
//! 叶子层参数登记进 [`ParamBag`]，遍历 / state dict 递归复用 [`Module`] 默认实现；
//! 每层只声明族标识、属性表与前向本体。新增层族 = 层结构体 + 前向 + 工厂登记，
//! 核心契约与注册表不写按层分支。

use crate::contract::{ExecutionContext, KernelRegistry};
use crate::nn::contract::{Layer, LayerFactory, LayerRegistry};
use crate::nn::kind::LayerKind;
use crate::nn::spec::LayerSpec;
use crate::pipeline::run_one;
use crate::prof::module::Module;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::prof::param_bag::ParamBag;
use crate::prof::parameter::{Parameter, ParameterSet};
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;
use std::collections::HashMap;
use std::sync::Arc;

/// 袋持叶子层：模块名与参数遍历统一委托 [`ParamBag`]，各叶子层只实现本取出袋的视图，
/// 不再重复四行 [`Module`] 委托样板；组合容器（带子层）不实现本轨，走显式 `children` 遍历。
trait LeafBag {
    fn bag(&self) -> &ParamBag;
    fn bag_mut(&mut self) -> &mut ParamBag;
}

impl<T: LeafBag + Send + Sync> Module for T {
    fn name(&self) -> &str {
        self.bag().name()
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.bag().parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.bag_mut().parameters_mut()
    }
}

// ── 线性层 ──────────────────────────────────────────────────────────────

/// 线性层：`y = xW + b`。权重形状 `[in, out]`（行主序），偏置可选。
pub struct Linear {
    bag: ParamBag,
    weight: usize,
    bias: Option<usize>,
    attrs: AttrMap,
}

impl Linear {
    pub fn new(
        name: impl Into<String>,
        weight: Parameter,
        bias: Option<Parameter>,
    ) -> Result<Self> {
        ensure_rank2(&weight)?;
        let mut bag = ParamBag::new(name);
        let weight = bag.add_param(weight);
        let bias = bias.map(|b| bag.add_param(b));
        let mut attrs = AttrMap::default();
        attrs.set("bias", AttrValue::Bool(bias.is_some()));
        Ok(Self {
            bag,
            weight,
            bias,
            attrs,
        })
    }

    fn weight(&self) -> &Parameter {
        self.bag.param(self.weight)
    }

    fn bias(&self) -> Option<&Parameter> {
        self.bias.map(|i| self.bag.param(i))
    }

    pub fn in_dim(&self) -> usize {
        self.weight().tensor().shape().dim(0)
    }

    pub fn out_dim(&self) -> usize {
        self.weight().tensor().shape().dim(1)
    }
}

impl Layer for Linear {
    fn kind(&self) -> LayerKind {
        LayerKind::Linear
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let y = run_one(
            ctx,
            registry,
            OpKind::Matmul,
            &[x.clone(), self.weight().tensor().clone()],
            "matmul",
        )?;
        if let Some(bias) = self.bias() {
            return run_one(
                ctx,
                registry,
                OpKind::Add,
                &[y, bias.tensor().clone()],
                "bias add",
            );
        }
        Ok(y)
    }
}

impl LeafBag for Linear {
    fn bag(&self) -> &ParamBag {
        &self.bag
    }

    fn bag_mut(&mut self) -> &mut ParamBag {
        &mut self.bag
    }
}

// ── 嵌入层 ──────────────────────────────────────────────────────────────

/// 词表嵌入：查表 `weight[ids]`。
pub struct Embedding {
    bag: ParamBag,
    weight: usize,
}

impl Embedding {
    pub fn new(name: impl Into<String>, weight: Parameter) -> Result<Self> {
        ensure_rank2(&weight)?;
        let mut bag = ParamBag::new(name);
        let weight = bag.add_param(weight);
        Ok(Self { bag, weight })
    }

    fn weight(&self) -> &Parameter {
        self.bag.param(self.weight)
    }

    pub fn vocab_size(&self) -> usize {
        self.weight().tensor().shape().dim(0)
    }

    pub fn dim(&self) -> usize {
        self.weight().tensor().shape().dim(1)
    }
}

impl Layer for Embedding {
    fn kind(&self) -> LayerKind {
        LayerKind::Embedding
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        ids: &TensorView,
    ) -> Result<TensorView> {
        run_one(
            ctx,
            registry,
            OpKind::Embedding,
            &[ids.clone(), self.weight().tensor().clone()],
            "embedding",
        )
    }
}

impl LeafBag for Embedding {
    fn bag(&self) -> &ParamBag {
        &self.bag
    }

    fn bag_mut(&mut self) -> &mut ParamBag {
        &mut self.bag
    }
}

// ── 归一化族 ────────────────────────────────────────────────────────────

/// RMS 归一化（LLM 常用，无均值中心化、无 bias）。`eps` 进属性表，供档案 / 内核对账。
pub struct RmsNorm {
    bag: ParamBag,
    weight: usize,
    eps: f32,
    attrs: AttrMap,
}

impl RmsNorm {
    pub fn new(name: impl Into<String>, weight: Parameter, eps: f32) -> Self {
        let mut bag = ParamBag::new(name);
        let weight = bag.add_param(weight);
        let mut attrs = AttrMap::default();
        attrs.set("eps", AttrValue::F32(eps));
        Self {
            bag,
            weight,
            eps,
            attrs,
        }
    }

    fn weight(&self) -> &Parameter {
        self.bag.param(self.weight)
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }
}

impl Layer for RmsNorm {
    fn kind(&self) -> LayerKind {
        LayerKind::RmsNorm
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        run_one(
            ctx,
            registry,
            OpKind::RmsNorm,
            &[x.clone(), self.weight().tensor().clone()],
            "rmsnorm",
        )
    }
}

impl LeafBag for RmsNorm {
    fn bag(&self) -> &ParamBag {
        &self.bag
    }

    fn bag_mut(&mut self) -> &mut ParamBag {
        &mut self.bag
    }
}

/// 层归一化：均值中心化后按方差归一化，再乘可学习权重；无 bias（bias 留 P2）。
pub struct LayerNorm {
    bag: ParamBag,
    weight: usize,
    eps: f32,
    attrs: AttrMap,
}

impl LayerNorm {
    pub fn new(name: impl Into<String>, weight: Parameter, eps: f32) -> Self {
        let mut bag = ParamBag::new(name);
        let weight = bag.add_param(weight);
        let mut attrs = AttrMap::default();
        attrs.set("eps", AttrValue::F32(eps));
        Self {
            bag,
            weight,
            eps,
            attrs,
        }
    }

    fn weight(&self) -> &Parameter {
        self.bag.param(self.weight)
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }
}

impl Layer for LayerNorm {
    fn kind(&self) -> LayerKind {
        LayerKind::LayerNorm
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        run_one(
            ctx,
            registry,
            OpKind::LayerNorm,
            &[x.clone(), self.weight().tensor().clone()],
            "layernorm",
        )
    }
}

impl LeafBag for LayerNorm {
    fn bag(&self) -> &ParamBag {
        &self.bag
    }

    fn bag_mut(&mut self) -> &mut ParamBag {
        &mut self.bag
    }
}

// ── 无参数激活族 ─────────────────────────────────────────────────────────

/// Softmax：沿最后一维归约为概率分布；无参数。
pub struct Softmax {
    bag: ParamBag,
}

impl Softmax {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            bag: ParamBag::new(name),
        }
    }
}

impl Layer for Softmax {
    fn kind(&self) -> LayerKind {
        LayerKind::Softmax
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        run_one(
            ctx,
            registry,
            OpKind::Softmax,
            std::slice::from_ref(x),
            "softmax",
        )
    }
}

impl LeafBag for Softmax {
    fn bag(&self) -> &ParamBag {
        &self.bag
    }

    fn bag_mut(&mut self) -> &mut ParamBag {
        &mut self.bag
    }
}

/// GELU（erf 精确口径）激活；无参数。
pub struct Gelu {
    bag: ParamBag,
}

impl Gelu {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            bag: ParamBag::new(name),
        }
    }
}

impl Layer for Gelu {
    fn kind(&self) -> LayerKind {
        LayerKind::Gelu
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        run_one(ctx, registry, OpKind::Gelu, std::slice::from_ref(x), "gelu")
    }
}

impl LeafBag for Gelu {
    fn bag(&self) -> &ParamBag {
        &self.bag
    }

    fn bag_mut(&mut self) -> &mut ParamBag {
        &mut self.bag
    }
}

// ── 组合容器 ────────────────────────────────────────────────────────────

/// 门控 MLP：`down(silu(gate(x)) ⊙ up(x))`。
pub struct GatedMlp {
    bag: ParamBag,
    gate: Box<dyn Layer>,
    up: Box<dyn Layer>,
    down: Box<dyn Layer>,
}

impl GatedMlp {
    pub fn new(
        name: impl Into<String>,
        gate: Box<dyn Layer>,
        up: Box<dyn Layer>,
        down: Box<dyn Layer>,
    ) -> Self {
        Self {
            bag: ParamBag::new(name),
            gate,
            up,
            down,
        }
    }
}

impl Layer for GatedMlp {
    fn kind(&self) -> LayerKind {
        LayerKind::GatedMlp
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let g = self.gate.forward_one(ctx, registry, x)?;
        let u = self.up.forward_one(ctx, registry, x)?;
        let gated = run_one(ctx, registry, OpKind::Silu, &[g], "silu")?;
        let mixed = run_one(ctx, registry, OpKind::Mul, &[gated, u], "gate mix")?;
        self.down.forward_one(ctx, registry, &mixed)
    }
}

impl Module for GatedMlp {
    fn name(&self) -> &str {
        self.bag.name()
    }

    /// 组合层无直接参数；子线性层参数经 [`children`](Self::children) 递归收集。
    fn children(&self) -> Vec<&dyn Module> {
        vec![&*self.gate, &*self.up, &*self.down]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![&mut *self.gate, &mut *self.up, &mut *self.down]
    }
}

/// 顺序组合容器：把多个层级联成一条单入单出链，前一层输出喂下一层输入。
///
/// 对应 PyTorch `Sequential`：容器自身是一个 [`Layer`]，可继续嵌套进其他组合；
/// 参数与子模块经 [`Module`] 递归收集。新增块只需实现 [`Layer`] 后 [`push`](Self::push)
/// 进来，容器内不写按具体类型的分支。
pub struct Sequential {
    bag: ParamBag,
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            bag: ParamBag::new(name),
            layers: Vec::new(),
        }
    }

    /// 追加一个子层（按前向顺序）。
    pub fn push(&mut self, layer: Box<dyn Layer>) {
        self.layers.push(layer);
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Layer for Sequential {
    fn kind(&self) -> LayerKind {
        LayerKind::Sequential
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let mut x = x.clone();
        for layer in &self.layers {
            x = layer.forward_one(ctx, registry, &x)?;
        }
        Ok(x)
    }
}

impl Module for Sequential {
    fn name(&self) -> &str {
        self.bag.name()
    }

    /// 纯容器无直接参数；子层参数经 [`children`](Self::children) 递归收集。
    fn children(&self) -> Vec<&dyn Module> {
        self.layers
            .iter()
            .map(|l| l.as_ref() as &dyn Module)
            .collect()
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        self.layers
            .iter_mut()
            .map(|l| l.as_mut() as &mut (dyn Module + '_))
            .collect()
    }
}

/// 残差包装器：`y = x + f(x)`，把子层输出与输入逐元素相加（残差流）。
///
/// 对应 Transformer / Mamba 块的 skip connection；被包装的子层可替换为注意力、
/// SSM 或 MLP，残差相加经注册表选核，包装器内不写算法分支。
pub struct Residual {
    bag: ParamBag,
    inner: Box<dyn Layer>,
}

impl Residual {
    pub fn new(name: impl Into<String>, inner: Box<dyn Layer>) -> Self {
        Self {
            bag: ParamBag::new(name),
            inner,
        }
    }
}

impl Layer for Residual {
    fn kind(&self) -> LayerKind {
        LayerKind::Residual
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let hidden = self.inner.forward_one(ctx, registry, x)?;
        run_one(
            ctx,
            registry,
            OpKind::Add,
            &[x.clone(), hidden],
            "residual add",
        )
    }
}

impl Module for Residual {
    fn name(&self) -> &str {
        self.bag.name()
    }

    /// 包装器无直接参数；内层参数经 [`children`](Self::children) 递归收集。
    fn children(&self) -> Vec<&dyn Module> {
        vec![self.inner.as_ref() as &dyn Module]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![self.inner.as_mut() as &mut (dyn Module + '_)]
    }
}

// ── 内置工厂 ────────────────────────────────────────────────────────────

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

/// 内置层族注册表：九族工厂常驻；新层族写一条构造闭包经 [`LayerRegistry::register`]
/// 加入，不改本函数以外的派发代码。
pub fn builtin_registry() -> LayerRegistry {
    let mut registry = LayerRegistry::new();

    registry.register(factory(
        LayerKind::Linear,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            let bias = params.get("bias").cloned();
            Linear::new(&spec.name, weight, bias).map(|l| Box::new(l) as Box<dyn Layer>)
        }),
    ));
    registry.register(factory(
        LayerKind::Embedding,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            Embedding::new(&spec.name, weight).map(|l| Box::new(l) as Box<dyn Layer>)
        }),
    ));
    registry.register(factory(
        LayerKind::RmsNorm,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            let eps = spec.attrs.f32("eps").unwrap_or(1e-5);
            Ok(Box::new(RmsNorm::new(&spec.name, weight, eps)))
        }),
    ));
    registry.register(factory(
        LayerKind::LayerNorm,
        Box::new(|spec, params, _| {
            let weight = require_param(params, "weight")?;
            let eps = spec.attrs.f32("eps").unwrap_or(1e-5);
            Ok(Box::new(LayerNorm::new(&spec.name, weight, eps)))
        }),
    ));
    registry.register(factory(
        LayerKind::Softmax,
        Box::new(|spec, _params, _| Ok(Box::new(Softmax::new(&spec.name)))),
    ));
    registry.register(factory(
        LayerKind::Gelu,
        Box::new(|spec, _params, _| Ok(Box::new(Gelu::new(&spec.name)))),
    ));
    registry.register(factory(
        LayerKind::GatedMlp,
        Box::new(|spec, _params, mut children| {
            let down = children
                .pop()
                .ok_or_else(|| FrameError::InvalidState("gated_mlp: down child missing".into()))?;
            let up = children
                .pop()
                .ok_or_else(|| FrameError::InvalidState("gated_mlp: up child missing".into()))?;
            let gate = children
                .pop()
                .ok_or_else(|| FrameError::InvalidState("gated_mlp: gate child missing".into()))?;
            Ok(Box::new(GatedMlp::new(&spec.name, gate, up, down)))
        }),
    ));
    registry.register(factory(
        LayerKind::Sequential,
        Box::new(|spec, _params, children| {
            let mut seq = Sequential::new(&spec.name);
            for child in children {
                seq.push(child);
            }
            Ok(Box::new(seq))
        }),
    ));
    registry.register(factory(
        LayerKind::Residual,
        Box::new(|spec, _params, mut children| {
            let inner = children
                .pop()
                .ok_or_else(|| FrameError::InvalidState("residual: inner child missing".into()))?;
            Ok(Box::new(Residual::new(&spec.name, inner)))
        }),
    ));

    registry
}

// ── 内部工具 ────────────────────────────────────────────────────────────

/// 校验权重为二维；秩非 2 返回形状错误。维度由访问器按视图形状现取，不在结构体缓存。
fn ensure_rank2(weight: &Parameter) -> Result<()> {
    let shape = weight.tensor().shape();
    if shape.rank() != 2 {
        return Err(FrameError::shape_mismatch(&[2], shape.dims()));
    }
    Ok(())
}

/// 按 state dict 名前缀批量取权重（供权重加载 / 检查点复用）。
pub fn subset_state(
    state: &HashMap<String, TensorView>,
    prefix: &str,
) -> HashMap<String, TensorView> {
    state
        .iter()
        .filter_map(|(k, v)| {
            k.strip_prefix(prefix)
                .map(|rest| (rest.trim_start_matches('.').to_string(), v.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use crate::device::framework::Framework;
    use crate::device::DeviceId;
    use crate::nn::spec::ParamSpec;
    use crate::test::{fixture_f32, fixture_reference_registry, read_f32};

    /// 编译期断言：`Layer` 对象安全，可装箱为 `dyn Layer`；工厂可装箱为 `dyn LayerFactory`。
    fn assert_layer_object_safe<T: Layer + ?Sized>() {}

    /// 恒等桩层：回传输入视图，持有一个可被递归收集的参数。
    struct StubLayer {
        bag: ParamBag,
    }

    impl StubLayer {
        fn new(name: &str) -> Self {
            let mut bag = ParamBag::new(name);
            let weight = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
            bag.add_param(weight);
            Self { bag }
        }
    }

    impl Layer for StubLayer {
        fn kind(&self) -> LayerKind {
            LayerKind::Custom("stub".into())
        }

        fn forward_one(
            &self,
            _ctx: &dyn ExecutionContext,
            _registry: &dyn KernelRegistry,
            x: &TensorView,
        ) -> Result<TensorView> {
            Ok(x.clone())
        }
    }

    impl Module for StubLayer {
        fn name(&self) -> &str {
            self.bag.name()
        }

        fn parameters(&self) -> Vec<&Parameter> {
            self.bag.parameters()
        }

        fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
            self.bag.parameters_mut()
        }
    }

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
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = seq
            .forward_one(&ctx, &registry, &fixture_f32(&[2], &[1.0, 2.0]))
            .expect("chain forward");
        assert_eq!(read_f32(&out), vec![1.0, 2.0]);
    });

    crate::rstest!(residual_wraps_inner_and_adds, [] {
        let residual = Residual::new("res", Box::new(StubLayer::new("inner")));
        let registry = fixture_reference_registry();
        let ctx = Context::new(DeviceId::cpu(), Framework::native());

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
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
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
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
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
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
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
}
