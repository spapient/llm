//! 基础族内置层：线性、嵌入、归一化、激活、门控 MLP 与组合容器。
//!
//! 叶子层参数登记进 [`ParamStore`]，遍历 / state dict 递归复用 [`Module`] 默认实现；
//! 每层只声明族标识、属性表与前向本体。SSM/MIMO 族见 [`super::layers`]。

use crate::api::{Edge, ExecutionContext, KernelRegistry, KernelRunner, Recorder};
use crate::leaf_store;
use crate::nn::kind::LayerKind;
use crate::nn::layer::Layer;
use crate::nn::store::LeafStore;
use crate::pipeline::run_one;
use crate::prof::module::Module;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::prof::parameter::Parameter;
use crate::prof::store::ParamStore;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;

/// 无参数单输入激活族：仅持存储、前向把单输入喂给同一算子；族 / 算子 / 标签作参数。
macro_rules! stateless_layer {
    ($struct:ident, $doc:expr, $kind:expr, $op:expr, $label:expr) => {
        #[doc = $doc]
        pub struct $struct {
            store: ParamStore,
        }

        impl $struct {
            pub fn new(name: impl Into<String>) -> Self {
                Self {
                    store: ParamStore::new(name),
                }
            }
        }

        impl Layer for $struct {
            fn kind(&self) -> LayerKind {
                $kind
            }

            fn forward_one(
                &self,
                ctx: &dyn ExecutionContext,
                registry: &dyn KernelRunner,
                x: &TensorView,
            ) -> Result<TensorView> {
                run_one(ctx, registry, $op, std::slice::from_ref(x), $label)
            }

            fn forward_one_tracked(
                &self,
                ctx: &dyn ExecutionContext,
                registry: &dyn KernelRegistry,
                recorder: &mut dyn Recorder,
                x: &TensorView,
                x_edge: Edge,
            ) -> Result<(TensorView, Edge)> {
                recorder.apply(
                    ctx,
                    registry,
                    $op,
                    std::slice::from_ref(x),
                    std::slice::from_ref(&x_edge),
                )
            }
        }

        leaf_store!($struct);
    };
}

/// 权重 + `eps` 归一化族：存储持单权重，`eps` 进属性表；前向 `(x, weight)` 喂对应归一化算子。
macro_rules! norm_layer {
    ($struct:ident, $doc:expr, $kind:expr, $op:expr, $label:expr) => {
        #[doc = $doc]
        pub struct $struct {
            store: ParamStore,
            weight: usize,
            eps: f32,
            attrs: AttrMap,
        }

        impl $struct {
            pub fn new(name: impl Into<String>, weight: Parameter, eps: f32) -> Self {
                let mut store = ParamStore::new(name);
                let weight = store.add_param(weight);
                let mut attrs = AttrMap::default();
                attrs.set("eps", AttrValue::F32(eps));
                Self {
                    store,
                    weight,
                    eps,
                    attrs,
                }
            }

            fn weight(&self) -> &Parameter {
                self.store.param(self.weight)
            }

            pub fn eps(&self) -> f32 {
                self.eps
            }
        }

        impl Layer for $struct {
            fn kind(&self) -> LayerKind {
                $kind
            }

            fn attrs(&self) -> Option<&AttrMap> {
                Some(&self.attrs)
            }

            fn forward_one(
                &self,
                ctx: &dyn ExecutionContext,
                registry: &dyn KernelRunner,
                x: &TensorView,
            ) -> Result<TensorView> {
                run_one(
                    ctx,
                    registry,
                    $op,
                    &[x.clone(), self.weight().tensor().clone()],
                    $label,
                )
            }

            fn forward_one_tracked(
                &self,
                ctx: &dyn ExecutionContext,
                registry: &dyn KernelRegistry,
                recorder: &mut dyn Recorder,
                x: &TensorView,
                x_edge: Edge,
            ) -> Result<(TensorView, Edge)> {
                let w_edge = recorder.record_leaf(self.weight());
                recorder.apply(
                    ctx,
                    registry,
                    $op,
                    &[x.clone(), self.weight().tensor().clone()],
                    &[x_edge, w_edge],
                )
            }
        }

        leaf_store!($struct);
    };
}

/// 校验权重为二维；秩非 2 返回形状错误。维度由访问器按视图形状现取，不在结构体缓存。
fn ensure_rank2(weight: &Parameter) -> Result<()> {
    weight.tensor().shape().rank_checked(2)
}

// ── 线性层 ──────────────────────────────────────────────────────────────

/// 线性层：`y = xW + b`。权重形状 `[in, out]`（行主序），偏置可选。
pub struct Linear {
    store: ParamStore,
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
        let mut store = ParamStore::new(name);
        let weight = store.add_param(weight);
        let bias = bias.map(|b| store.add_param(b));
        let mut attrs = AttrMap::default();
        attrs.set("bias", AttrValue::Bool(bias.is_some()));
        Ok(Self {
            store,
            weight,
            bias,
            attrs,
        })
    }

    pub fn weight_param(&self) -> &Parameter {
        self.store.param(self.weight)
    }

    pub fn bias_param(&self) -> Option<&Parameter> {
        self.bias.map(|i| self.store.param(i))
    }

    pub fn in_dim(&self) -> usize {
        self.weight_param().tensor().shape().dim(0)
    }

    pub fn out_dim(&self) -> usize {
        self.weight_param().tensor().shape().dim(1)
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
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let y = run_one(
            ctx,
            registry,
            OpKind::Matmul,
            &[x.clone(), self.weight_param().tensor().clone()],
            "matmul",
        )?;
        if let Some(bias) = self.bias_param() {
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

    fn forward_one_tracked(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        recorder: &mut dyn Recorder,
        x: &TensorView,
        x_edge: Edge,
    ) -> Result<(TensorView, Edge)> {
        let w_edge = recorder.record_leaf(self.weight_param());
        let (z, z_edge) = recorder.apply(
            ctx,
            registry,
            OpKind::Matmul,
            &[x.clone(), self.weight_param().tensor().clone()],
            &[x_edge, w_edge],
        )?;
        if let Some(bias) = self.bias_param() {
            let b_edge = recorder.record_leaf(bias);
            return recorder.apply(
                ctx,
                registry,
                OpKind::Add,
                &[z, bias.tensor().clone()],
                &[z_edge, b_edge],
            );
        }
        Ok((z, z_edge))
    }
}

leaf_store!(Linear);

// ── 嵌入层 ──────────────────────────────────────────────────────────────

/// 词表嵌入：查表 `weight[ids]`。
pub struct Embedding {
    store: ParamStore,
    weight: usize,
}

impl Embedding {
    pub fn new(name: impl Into<String>, weight: Parameter) -> Result<Self> {
        ensure_rank2(&weight)?;
        let mut store = ParamStore::new(name);
        let weight = store.add_param(weight);
        Ok(Self { store, weight })
    }

    fn weight(&self) -> &Parameter {
        self.store.param(self.weight)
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
        registry: &dyn KernelRunner,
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

    fn forward_one_tracked(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        recorder: &mut dyn Recorder,
        ids: &TensorView,
        ids_edge: Edge,
    ) -> Result<(TensorView, Edge)> {
        let w_edge = recorder.record_leaf(self.weight());
        recorder.apply(
            ctx,
            registry,
            OpKind::Embedding,
            &[ids.clone(), self.weight().tensor().clone()],
            &[ids_edge, w_edge],
        )
    }
}

leaf_store!(Embedding);

// ── 归一化族 ────────────────────────────────────────────────────────────

norm_layer!(
    RmsNorm,
    "RMS 归一化（LLM 常用，无均值中心化、无 bias）。`eps` 进属性表，供档案 / 内核对账。",
    LayerKind::RmsNorm,
    OpKind::RmsNorm,
    "rmsnorm"
);

norm_layer!(
    LayerNorm,
    "层归一化：均值中心化后按方差归一化，再乘可学习权重；无 bias（bias 留 P2）。",
    LayerKind::LayerNorm,
    OpKind::LayerNorm,
    "layernorm"
);

// ── 无参数激活族 ─────────────────────────────────────────────────────────

stateless_layer!(
    Softmax,
    "Softmax：沿最后一维归约为概率分布；无参数。",
    LayerKind::Softmax,
    OpKind::Softmax,
    "softmax"
);

stateless_layer!(
    Gelu,
    "GELU（erf 精确口径）激活；无参数。",
    LayerKind::Gelu,
    OpKind::Gelu,
    "gelu"
);

// ── 组合容器 ────────────────────────────────────────────────────────────

/// 门控 MLP：`down(silu(gate(x)) ⊙ up(x))`。
pub struct GatedMlp {
    store: ParamStore,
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
            store: ParamStore::new(name),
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
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let g = self.gate.forward_one(ctx, registry, x)?;
        let u = self.up.forward_one(ctx, registry, x)?;
        let gated = run_one(ctx, registry, OpKind::Silu, &[g], "silu")?;
        let mixed = run_one(ctx, registry, OpKind::Mul, &[gated, u], "gate mix")?;
        self.down.forward_one(ctx, registry, &mixed)
    }

    fn forward_one_tracked(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        recorder: &mut dyn Recorder,
        x: &TensorView,
        x_edge: Edge,
    ) -> Result<(TensorView, Edge)> {
        let (g, g_edge) = self
            .gate
            .forward_one_tracked(ctx, registry, recorder, x, x_edge)?;
        let (u, u_edge) = self
            .up
            .forward_one_tracked(ctx, registry, recorder, x, x_edge)?;
        let (gated, gated_edge) = recorder.apply(
            ctx,
            registry,
            OpKind::Silu,
            std::slice::from_ref(&g),
            std::slice::from_ref(&g_edge),
        )?;
        let (mixed, mixed_edge) = recorder.apply(
            ctx,
            registry,
            OpKind::Mul,
            &[gated, u],
            &[gated_edge, u_edge],
        )?;
        self.down
            .forward_one_tracked(ctx, registry, recorder, &mixed, mixed_edge)
    }
}

impl Module for GatedMlp {
    fn name(&self) -> &str {
        self.store.name()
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
    store: ParamStore,
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            store: ParamStore::new(name),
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

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let mut x = inputs
            .first()
            .cloned()
            .ok_or_else(|| FrameError::InvalidState("sequential: empty inputs".into()))?;
        for layer in &self.layers {
            let outs = layer.forward(ctx, registry, std::slice::from_ref(&x))?;
            x = crate::tensor::first_view(outs, "sequential")?;
        }
        Ok(vec![x])
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let mut x = x.clone();
        for layer in &self.layers {
            x = layer.forward_one(ctx, registry, &x)?;
        }
        Ok(x)
    }

    fn forward_one_tracked(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        recorder: &mut dyn Recorder,
        x: &TensorView,
        mut edge: Edge,
    ) -> Result<(TensorView, Edge)> {
        let mut x = x.clone();
        for layer in &self.layers {
            let (next, next_edge) = layer.forward_one_tracked(ctx, registry, recorder, &x, edge)?;
            x = next;
            edge = next_edge;
        }
        Ok((x, edge))
    }
}

impl Module for Sequential {
    fn name(&self) -> &str {
        self.store.name()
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
    store: ParamStore,
    inner: Box<dyn Layer>,
}

impl Residual {
    pub fn new(name: impl Into<String>, inner: Box<dyn Layer>) -> Self {
        Self {
            store: ParamStore::new(name),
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
        registry: &dyn KernelRunner,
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

    fn forward_one_tracked(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        recorder: &mut dyn Recorder,
        x: &TensorView,
        x_edge: Edge,
    ) -> Result<(TensorView, Edge)> {
        let (hidden, hidden_edge) = self
            .inner
            .forward_one_tracked(ctx, registry, recorder, x, x_edge)?;
        recorder.apply(
            ctx,
            registry,
            OpKind::Add,
            &[x.clone(), hidden],
            &[x_edge, hidden_edge],
        )
    }
}

impl Module for Residual {
    fn name(&self) -> &str {
        self.store.name()
    }

    /// 包装器无直接参数；内层参数经 [`children`](Self::children) 递归收集。
    fn children(&self) -> Vec<&dyn Module> {
        vec![self.inner.as_ref() as &dyn Module]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![self.inner.as_mut() as &mut (dyn Module + '_)]
    }
}
