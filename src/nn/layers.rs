//! 内置层实现：线性、嵌入、归一化、激活、门控 MLP 与组合容器。
//!
//! 叶子层参数登记进 [`ParamStore`]，遍历 / state dict 递归复用 [`Module`] 默认实现；
//! 每层只声明族标识、属性表与前向本体。新增层族 = 层结构体 + 前向 + 工厂登记，
//! 核心契约与注册表不写按层分支。

use crate::api::{ExecutionContext, KernelRunner};
use crate::nn::kind::LayerKind;
use crate::nn::layer::{Layer, LayerFactory, LayerRegistry};
use crate::nn::spec::LayerSpec;
use crate::pipeline::run_one;
use crate::prof::module::Module;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::prof::parameter::{Parameter, ParameterSet};
use crate::prof::store::ParamStore;
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;
use std::collections::HashMap;
use std::sync::Arc;

/// 存储持叶子层：模块名与参数遍历统一委托 [`ParamStore`]，各叶子层只实现本取出存储的视图，
/// 不再重复四行 [`Module`] 委托样板；组合容器（带子层）不实现本轨，走显式 `children` 遍历。
trait LeafStore {
    fn store(&self) -> &ParamStore;
    fn store_mut(&mut self) -> &mut ParamStore;
}

/// 为持 `store: ParamStore` 字段的叶子层生成 [`LeafStore`] 取出器实现；字段名固定 `store`。
macro_rules! leaf_store {
    ($struct:ident) => {
        impl LeafStore for $struct {
            fn store(&self) -> &ParamStore {
                &self.store
            }

            fn store_mut(&mut self) -> &mut ParamStore {
                &mut self.store
            }
        }
    };
}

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
        }

        leaf_store!($struct);
    };
}

impl<T: LeafStore + Send + Sync> Module for T {
    fn name(&self) -> &str {
        self.store().name()
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.store().parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.store_mut().parameters_mut()
    }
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

    fn weight(&self) -> &Parameter {
        self.store.param(self.weight)
    }

    fn bias(&self) -> Option<&Parameter> {
        self.bias.map(|i| self.store.param(i))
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
        registry: &dyn KernelRunner,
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

// ── Mamba 选择状态空间 mixer ──────────────────────────────────────────────

/// Mamba mixer 内部计算段：因果卷积 → 步长加偏 → 选择性状态扫描。
///
/// 边界对齐参考档 P0 单秩子集：输入为已投影展开的多头激活（`x/dt/b/c` 各 `[L, C]`，
/// `C = head · dim`）；权重槽为卷积核 `conv_w [C, C, kernel]`、可选 `conv_b [C]`、
/// 状态系数 `a [head, dim]`、跳连 `d [head, dim]`、步长偏置 `dt_bias [head, dim]`。
/// 外层 `in_proj/out_proj` 线性投影、多头重排与 MIMO rank 展开留装配轨后续接入。
pub struct MambaMixer {
    store: ParamStore,
    conv_w: usize,
    conv_b: Option<usize>,
    a: usize,
    d: usize,
    dt_bias: usize,
    head: usize,
    dim: usize,
    state: usize,
    attrs: AttrMap,
}

impl MambaMixer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        conv_w: Parameter,
        conv_b: Option<Parameter>,
        a: Parameter,
        d: Parameter,
        dt_bias: Parameter,
        head: usize,
        dim: usize,
        state: usize,
        kernel: usize,
        rank: usize,
    ) -> Result<Self> {
        let channels = head
            .checked_mul(dim)
            .ok_or_else(|| FrameError::InvalidState("mamba_mixer: head*dim overflow".into()))?;
        let cw = conv_w.tensor().shape();
        cw.rank_checked(3)?;
        if cw.dim(0) != channels || cw.dim(1) != channels || cw.dim(2) != kernel {
            return Err(FrameError::shape_mismatch(
                &[channels, channels, kernel],
                cw.dims(),
            ));
        }
        let a_shape = a.tensor().shape();
        a_shape.rank_checked(2)?;
        if a_shape.dim(0) != head || a_shape.dim(1) != state {
            return Err(FrameError::shape_mismatch(&[head, state], a_shape.dims()));
        }
        for p in [(&d, "d"), (&dt_bias, "dt_bias")] {
            let s = p.0.tensor().shape();
            s.rank_checked(2)?;
            if s.dim(0) != head || s.dim(1) != dim {
                return Err(FrameError::shape_mismatch(&[head, dim], s.dims()));
            }
        }
        if let Some(cb) = &conv_b {
            let s = cb.tensor().shape();
            s.rank_checked(1)?;
            if s.dim(0) != channels {
                return Err(FrameError::shape_mismatch(&[channels], s.dims()));
            }
        }
        let mut store = ParamStore::new(name);
        let conv_w = store.add_param(conv_w);
        let conv_b = conv_b.map(|b| store.add_param(b));
        let a = store.add_param(a);
        let d = store.add_param(d);
        let dt_bias = store.add_param(dt_bias);
        let mut attrs = AttrMap::default();
        attrs.set("head", AttrValue::I64(head as i64));
        attrs.set("dim", AttrValue::I64(dim as i64));
        attrs.set("state", AttrValue::I64(state as i64));
        attrs.set("kernel", AttrValue::I64(kernel as i64));
        attrs.set("rank", AttrValue::I64(rank as i64));
        Ok(Self {
            store,
            conv_w,
            conv_b,
            a,
            d,
            dt_bias,
            head,
            dim,
            state,
            attrs,
        })
    }

    fn conv_w(&self) -> &Parameter {
        self.store.param(self.conv_w)
    }

    fn conv_b(&self) -> Option<&Parameter> {
        self.conv_b.map(|i| self.store.param(i))
    }

    fn a(&self) -> &Parameter {
        self.store.param(self.a)
    }

    fn d(&self) -> &Parameter {
        self.store.param(self.d)
    }

    fn dt_bias(&self) -> &Parameter {
        self.store.param(self.dt_bias)
    }

    pub fn channels(&self) -> usize {
        self.head * self.dim
    }
}

impl Layer for MambaMixer {
    fn kind(&self) -> LayerKind {
        LayerKind::MambaMixer
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let [x, dt, b, c] = inputs else {
            return Err(FrameError::InvalidState(
                "mamba_mixer: expected [x, dt, b, c] inputs".into(),
            ));
        };
        let x_shape = x.shape();
        if x_shape.rank() != 3 {
            return Err(FrameError::shape_mismatch(&[3], x_shape.dims()));
        }
        let (seq, head, dim) = (x_shape.dim(0), x_shape.dim(1), x_shape.dim(2));
        if head != self.head || dim != self.dim {
            return Err(FrameError::shape_mismatch(
                &[seq, self.head, self.dim],
                x_shape.dims(),
            ));
        }
        let channels = self.head * self.dim;

        // 卷积沿通道维：`[L, H, D]` 压平为 `[L, C]` 卷积，再还原回 `[L, H, D]` 喂状态扫描。
        let x_flat = x.view(Shape::new(&[seq, channels]))?;
        let mut conv_inputs = vec![x_flat, self.conv_w().tensor().clone()];
        if let Some(bias) = self.conv_b() {
            conv_inputs.push(bias.tensor().clone());
        }
        let z_flat = run_one(
            ctx,
            registry,
            OpKind::Conv1dCausal,
            &conv_inputs,
            "mamba conv",
        )?;
        let z = z_flat.view(Shape::new(&[seq, self.head, self.dim]))?;
        let a = self.a().tensor();
        if a.shape().dim(0) != self.head || a.shape().dim(1) != self.state {
            return Err(FrameError::shape_mismatch(
                &[self.head, self.state],
                a.shape().dims(),
            ));
        }
        let dt_b = run_one(
            ctx,
            registry,
            OpKind::Add,
            &[dt.clone(), self.dt_bias().tensor().clone()],
            "mamba dt bias",
        )?;
        let y = run_one(
            ctx,
            registry,
            OpKind::SsmScan,
            &[
                z,
                dt_b,
                a.clone(),
                b.clone(),
                c.clone(),
                self.d().tensor().clone(),
            ],
            "mamba ssm scan",
        )?;
        Ok(vec![y])
    }

    fn forward_one(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        _x: &TensorView,
    ) -> Result<TensorView> {
        Err(FrameError::InvalidState(
            "mamba_mixer: multi-input layer, use forward with [x, dt, b, c]".into(),
        ))
    }
}

leaf_store!(MambaMixer);

// ── Mamba block 容器 ────────────────────────────────────────────────────

/// Mamba 块：输入投影 → 多路列段切分 → mixer → SwiGLU 门控 → 输出投影，可选残差连接。
///
/// 对外单入单出；内部把 `in_proj` 输出 `[L, P]` 按列段切出 `x / dt / b / c / z` 五路，
/// 前四段 view 成 `[L, head, dim]` 喂 mixer，`z` 段作门控经 `Gate(z, mixer_out) = silu(z)·mixer`，
/// 结果还原通道维走 `out_proj`。段边界由构造期给定（对齐真实 checkpoint 的投影拼接布局）；
/// 前置归一化子层留后续接入。
/// MambaBlock 几何与门控配置：多头维度、五段列段边界、残差开关；构造期一次性绑定。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MambaBlockConfig {
    pub head: usize,
    pub dim: usize,
    pub segs: [(usize, usize); 5],
    pub residual: bool,
}

pub struct MambaBlock {
    store: ParamStore,
    in_proj: Box<dyn Layer>,
    mixer: Box<dyn Layer>,
    out_proj: Box<dyn Layer>,
    head: usize,
    dim: usize,
    segs: [(usize, usize); 5],
    residual: bool,
    attrs: AttrMap,
}

impl MambaBlock {
    pub fn new(
        name: impl Into<String>,
        in_proj: Box<dyn Layer>,
        mixer: Box<dyn Layer>,
        out_proj: Box<dyn Layer>,
        config: MambaBlockConfig,
    ) -> Result<Self> {
        let MambaBlockConfig {
            head,
            dim,
            segs,
            residual,
        } = config;
        let channels = head
            .checked_mul(dim)
            .ok_or_else(|| FrameError::InvalidState("mamba_block: head*dim overflow".into()))?;
        for (lo, hi) in segs {
            if hi <= lo || hi - lo != channels {
                return Err(FrameError::shape_mismatch(&[channels], &[hi - lo]));
            }
        }
        let mut attrs = AttrMap::default();
        attrs.set("head", AttrValue::I64(head as i64));
        attrs.set("dim", AttrValue::I64(dim as i64));
        attrs.set("residual", AttrValue::Bool(residual));
        Ok(Self {
            store: ParamStore::new(name),
            in_proj,
            mixer,
            out_proj,
            head,
            dim,
            segs,
            residual,
            attrs,
        })
    }

    /// 投影输出列段切分：列切片是非连续视图，物化出连续二维 `[L, channels]` 副本。
    fn segment(&self, proj: &TensorView, seg: (usize, usize), seq: usize) -> Result<TensorView> {
        let (lo, hi) = seg;
        let sliced = proj.slice(1, lo, hi)?;
        debug_assert_eq!(sliced.shape().dim(0), seq);
        sliced.to_contiguous()
    }
}

impl Layer for MambaBlock {
    fn kind(&self) -> LayerKind {
        LayerKind::MambaBlock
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
        let seq = x.shape().dim(0);
        let channels = self.head * self.dim;
        let proj = self.in_proj.forward_one(ctx, registry, x)?;
        // 列段为二维 `[L, C]` 切片；喂 mixer 前还原多头三维 `[L, H, D]`，mixer 输出再压回二维进 out_proj。
        let to_head = |view: TensorView| -> Result<TensorView> {
            view.view(Shape::new(&[seq, self.head, self.dim]))
        };
        let xs = to_head(self.segment(&proj, self.segs[0], seq)?)?;
        let dt = to_head(self.segment(&proj, self.segs[1], seq)?)?;
        let b = to_head(self.segment(&proj, self.segs[2], seq)?)?;
        let c = to_head(self.segment(&proj, self.segs[3], seq)?)?;
        let z = to_head(self.segment(&proj, self.segs[4], seq)?)?;
        let mixed = self.mixer.forward(ctx, registry, &[xs, dt, b, c])?;
        let gated = run_one(
            ctx,
            registry,
            OpKind::Gate,
            &[z, mixed[0].clone()],
            "mamba swiglu gate",
        )?;
        let gated_flat = gated.view(Shape::new(&[seq, channels]))?;
        let out = self.out_proj.forward_one(ctx, registry, &gated_flat)?;
        if self.residual {
            run_one(
                ctx,
                registry,
                OpKind::Add,
                &[x.clone(), out],
                "mamba block residual",
            )
        } else {
            Ok(out)
        }
    }
}

impl Module for MambaBlock {
    fn name(&self) -> &str {
        self.store.name()
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&*self.in_proj, &*self.mixer, &*self.out_proj]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![&mut *self.in_proj, &mut *self.mixer, &mut *self.out_proj]
    }
}

/// Mamba 顶层块：`x ← x + block(norm1(x))`，再 `x ← x + mlp(norm2(x))`。
///
/// 对应 Mamba/Transformer 残差块的两段预归一结构：SSM 子层与 MLP 子层各带独立归一化与
/// 残差流；四个子层（`norm1 / block / norm2 / mlp`）由构造期注入，容器内不写按类型分支。
pub struct MambaLayer {
    store: ParamStore,
    norm1: Box<dyn Layer>,
    block: Box<dyn Layer>,
    norm2: Box<dyn Layer>,
    mlp: Box<dyn Layer>,
}

impl MambaLayer {
    pub fn new(
        name: impl Into<String>,
        norm1: Box<dyn Layer>,
        block: Box<dyn Layer>,
        norm2: Box<dyn Layer>,
        mlp: Box<dyn Layer>,
    ) -> Self {
        Self {
            store: ParamStore::new(name),
            norm1,
            block,
            norm2,
            mlp,
        }
    }
}

impl Layer for MambaLayer {
    fn kind(&self) -> LayerKind {
        LayerKind::MambaLayer
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let h1 = self.norm1.forward_one(ctx, registry, x)?;
        let y1 = self.block.forward_one(ctx, registry, &h1)?;
        let x = run_one(
            ctx,
            registry,
            OpKind::Add,
            &[x.clone(), y1],
            "mamba layer residual 1",
        )?;
        let h2 = self.norm2.forward_one(ctx, registry, &x)?;
        let y2 = self.mlp.forward_one(ctx, registry, &h2)?;
        run_one(
            ctx,
            registry,
            OpKind::Add,
            &[x, y2],
            "mamba layer residual 2",
        )
    }
}

impl Module for MambaLayer {
    fn name(&self) -> &str {
        self.store.name()
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&*self.norm1, &*self.block, &*self.norm2, &*self.mlp]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![
            &mut *self.norm1,
            &mut *self.block,
            &mut *self.norm2,
            &mut *self.mlp,
        ]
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
    registry.register(factory(
        LayerKind::MambaMixer,
        Box::new(|spec, params, _| {
            let conv_w = require_param(params, "conv_w")?;
            let conv_b = params.get("conv_b").cloned();
            let a = require_param(params, "a")?;
            let d = require_param(params, "d")?;
            let dt_bias = require_param(params, "dt_bias")?;
            let head = spec.attrs.i64("head").unwrap_or(1) as usize;
            let dim = spec.attrs.i64("dim").unwrap_or(1) as usize;
            let state = spec.attrs.i64("state").unwrap_or(1) as usize;
            let kernel = spec.attrs.i64("kernel").unwrap_or(2) as usize;
            let rank = spec.attrs.i64("rank").unwrap_or(1) as usize;
            MambaMixer::new(
                &spec.name, conv_w, conv_b, a, d, dt_bias, head, dim, state, kernel, rank,
            )
            .map(|l| Box::new(l) as Box<dyn Layer>)
        }),
    ));
    registry.register(factory(
        LayerKind::MambaBlock,
        Box::new(|spec, _params, mut children| {
            let out_proj = children.pop().ok_or_else(|| {
                FrameError::InvalidState("mamba_block: out_proj child missing".into())
            })?;
            let mixer = children.pop().ok_or_else(|| {
                FrameError::InvalidState("mamba_block: mixer child missing".into())
            })?;
            let in_proj = children.pop().ok_or_else(|| {
                FrameError::InvalidState("mamba_block: in_proj child missing".into())
            })?;
            let head = spec.attrs.i64("head").unwrap_or(1) as usize;
            let dim = spec.attrs.i64("dim").unwrap_or(1) as usize;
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
            MambaBlock::new(&spec.name, in_proj, mixer, out_proj, config)
                .map(|l| Box::new(l) as Box<dyn Layer>)
        }),
    ));
    registry.register(factory(
        LayerKind::MambaLayer,
        Box::new(|spec, _params, mut children| {
            let mlp = children
                .pop()
                .ok_or_else(|| FrameError::InvalidState("mamba_layer: mlp child missing".into()))?;
            let norm2 = children.pop().ok_or_else(|| {
                FrameError::InvalidState("mamba_layer: norm2 child missing".into())
            })?;
            let block = children.pop().ok_or_else(|| {
                FrameError::InvalidState("mamba_layer: block child missing".into())
            })?;
            let norm1 = children.pop().ok_or_else(|| {
                FrameError::InvalidState("mamba_layer: norm1 child missing".into())
            })?;
            Ok(Box::new(MambaLayer::new(&spec.name, norm1, block, norm2, mlp)) as Box<dyn Layer>)
        }),
    ));

    registry
}

// ── 内部工具 ────────────────────────────────────────────────────────────

/// 校验权重为二维；秩非 2 返回形状错误。维度由访问器按视图形状现取，不在结构体缓存。
fn ensure_rank2(weight: &Parameter) -> Result<()> {
    weight.tensor().shape().rank_checked(2)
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
    use crate::nn::spec::ParamSpec;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};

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
            LayerKind::MambaBlock,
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
            LayerKind::MambaBlock,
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
}
