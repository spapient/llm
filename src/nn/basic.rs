//! 基础族内置层：线性、嵌入、归一化、激活、门控 MLP 与组合容器。
//!
//! 叶子层参数登记进 [`ParamStore`]，遍历 / state dict 递归复用 [`Module`] 默认实现；
//! 每层只声明族标识、属性表与前向本体。SSM/MIMO 族见 [`super::ssm`]。

use crate::api::run_one;
use crate::api::{BoundOperator, Edge, ExecutionContext, KernelRegistry, KernelRunner, Recorder};
use crate::container_store;
use crate::identity::DeviceId;
use crate::leaf_store;
use crate::nn::kind::LayerKind;
use crate::nn::layer::{bind_children, resident_ops_children, Layer};
use crate::nn::store::LeafStore;
use crate::prof::module::Module;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::prof::parameter::Parameter;
use crate::prof::store::ParamStore;
use crate::shape::MemoryLayout;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;
use std::sync::{Arc, Mutex};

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

/// 双输入（`x` + 权重）前向对：无状态 `forward_one` 与追踪版 `forward_one_tracked` 共用模板。
macro_rules! dual_input_forward {
    ($op:expr, $label:expr) => {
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

            dual_input_forward!($op, $label);
        }

        leaf_store!($struct);
    };
}

/// 校验权重为二维；秩非 2 返回形状错误。维度由访问器按视图形状现取，不在结构体缓存。
fn ensure_rank2(weight: &Parameter) -> Result<()> {
    weight.tensor().shape().rank_checked(2)
}

/// 权重常驻槽：绑定设备 + 常驻前向句柄。设备不匹配（换卡执行）时前向自动回退无状态。
struct ResidentMatmul {
    device: DeviceId,
    bound: Arc<dyn BoundOperator>,
}

// ── 线性层 ──────────────────────────────────────────────────────────────

/// 线性层：`y = xW + b`。权重形状 `[in, out]`（行主序），偏置可选。
///
/// 推理轨可经 [`Linear::bind_resident`] 把权重一次性上传常驻显存，此后 `forward_one`
/// 每轮只搬激活；训练轨（`forward_one_tracked`）权重逐轮更新，不使用常驻槽。
pub struct Linear {
    store: ParamStore,
    weight: usize,
    bias: Option<usize>,
    attrs: AttrMap,
    resident: Mutex<Option<ResidentMatmul>>,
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
            resident: Mutex::new(None),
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

    /// 常驻槽读取：句柄存在且绑定设备与执行设备一致时返回句柄克隆；未绑定 / 异卡 /
    /// 锁中毒一律回退无状态。
    fn resident_for(&self, device: &DeviceId) -> Option<Arc<dyn BoundOperator>> {
        let slot = self.resident.lock().ok()?;
        let slot = slot.as_ref()?;
        (slot.device == *device).then(|| slot.bound.clone())
    }
}

impl Layer for Linear {
    fn kind(&self) -> LayerKind {
        LayerKind::Linear
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    /// 装载期把权重一次性上传常驻显存（推理轨专用）：以首个批次视图为选核输入。
    /// 选中内核不支持常驻（参考内核 / 非 f32 / 量化）时保持无状态回退。
    ///
    /// 约束：权重经 [`Parameter::set_tensor`](crate::prof::parameter::Parameter::set_tensor)
    /// 替换后须由装载方再次调用本方法（rebind）；换卡执行按设备不匹配自动回退无状态；
    /// 训练轨不使用常驻槽。
    fn bind_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<()> {
        let w = self.weight_param().tensor().clone();
        let kernel = registry.select(
            OpKind::Matmul,
            ctx.device(),
            w.dtype(),
            MemoryLayout::RowMajor,
            &[x.clone(), w.clone()],
        )?;
        let bound = kernel.bind(&w)?;
        let mut slot = self
            .resident
            .lock()
            .map_err(|_| FrameError::InvalidState("linear resident slot poisoned".into()))?;
        *slot = bound.map(|b| ResidentMatmul {
            device: ctx.device(),
            bound: b,
        });
        Ok(())
    }

    /// 常驻槽占用计数：绑定于 `device` 的常驻句柄为 1，否则 0（装载取证口径）。
    fn resident_ops(&self, device: &DeviceId) -> usize {
        usize::from(self.resident_for(device).is_some())
    }

    /// 常驻直连前向：常驻槽上走驻留轨（输出留设备缓冲，层间直连）；桥缺驻留
    /// 符号或未绑定时回退主机轨。带偏置时驻留矩阵乘后物化回主机做 bias add
    /// （权重仍常驻，仅激活多一次下载）。
    fn forward_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let bound = match self.resident_for(&ctx.device()) {
            Some(b) => b,
            None => return self.forward_one(ctx, registry, x),
        };
        let v = match bound.forward_device(ctx, x) {
            Ok(v) => v,
            Err(_) => return self.forward_one(ctx, registry, x),
        };
        match self.bias_param() {
            None => Ok(v),
            Some(bias) => {
                let host = bound.materialize(ctx, &v)?;
                run_one(
                    ctx,
                    registry,
                    OpKind::Add,
                    &[host, bias.tensor().clone()],
                    "bias add",
                )
            }
        }
    }

    /// 驻留输出物化：设备驻留视图经绑定句柄下载回主机；其余原样返回。
    fn materialize(
        &self,
        ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        v: &TensorView,
    ) -> Result<TensorView> {
        if v.storage().buffer_id().is_none() {
            return Ok(v.clone());
        }
        match self.resident_for(&ctx.device()) {
            Some(bound) => bound.materialize(ctx, v),
            None => Ok(v.clone()),
        }
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let y = match self.resident_for(&ctx.device()) {
            Some(bound) => {
                let outs = bound.forward(ctx, x)?;
                crate::tensor::first_view(outs, "resident matmul")?
            }
            None => run_one(
                ctx,
                registry,
                OpKind::Matmul,
                &[x.clone(), self.weight_param().tensor().clone()],
                "matmul",
            )?,
        };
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

    dual_input_forward!(OpKind::Embedding, "embedding");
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

/// 层归一化：均值中心化后按方差归一化，乘可学习权重，可选加 bias `[d]`。
/// `eps` 进属性表，供档案 / 内核对账；bias 槽喂 [`OpKind::LayerNorm`] 第三输入。
pub struct LayerNorm {
    store: ParamStore,
    weight: usize,
    bias: Option<usize>,
    eps: f32,
    attrs: AttrMap,
}

impl LayerNorm {
    pub fn new(name: impl Into<String>, weight: Parameter, eps: f32) -> Self {
        let mut store = ParamStore::new(name);
        let weight = store.add_param(weight);
        let mut attrs = AttrMap::default();
        attrs.set("eps", AttrValue::F32(eps));
        Self {
            store,
            weight,
            bias: None,
            eps,
            attrs,
        }
    }

    /// 带 bias 构造：bias 须为 `[d]`（与权重 `[d]` 同长），构造期对账。
    pub fn with_bias(
        name: impl Into<String>,
        weight: Parameter,
        bias: Parameter,
        eps: f32,
    ) -> Result<Self> {
        let wd = weight.tensor().shape();
        wd.rank_checked(1)?;
        let bd = bias.tensor().shape();
        bd.rank_checked(1)?;
        if bd.dim(0) != wd.dim(0) {
            return Err(FrameError::shape_mismatch(&[wd.dim(0)], bd.dims()));
        }
        let mut store = ParamStore::new(name);
        let weight = store.add_param(weight);
        let bias = Some(store.add_param(bias));
        let mut attrs = AttrMap::default();
        attrs.set("eps", AttrValue::F32(eps));
        Ok(Self {
            store,
            weight,
            bias,
            eps,
            attrs,
        })
    }

    fn weight(&self) -> &Parameter {
        self.store.param(self.weight)
    }

    fn bias(&self) -> Option<&Parameter> {
        self.bias.map(|i| self.store.param(i))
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
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let mut inputs = vec![x.clone(), self.weight().tensor().clone()];
        if let Some(b) = self.bias() {
            inputs.push(b.tensor().clone());
        }
        run_one(ctx, registry, OpKind::LayerNorm, &inputs, "layernorm")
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
        let mut tensors = vec![x.clone(), self.weight().tensor().clone()];
        let mut edges = vec![x_edge, w_edge];
        if let Some(b) = self.bias() {
            tensors.push(b.tensor().clone());
            edges.push(recorder.record_leaf(b));
        }
        recorder.apply(ctx, registry, OpKind::LayerNorm, &tensors, &edges)
    }
}

leaf_store!(LayerNorm);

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

// ── 序列卷积 / 丢弃 / 旋转 ───────────────────────────────────────────────

/// 因果一维卷积层：`x [L, Cin] × w [Cout, Cin, K] (+ bias [Cout]) → [L, Cout]`，
/// 左零 pad `K-1`；前向喂 [`OpKind::Conv1dCausal`]，构造期形状对账。
pub struct Conv1d {
    store: ParamStore,
    weight: usize,
    bias: Option<usize>,
    kernel: usize,
}

impl Conv1d {
    pub fn new(
        name: impl Into<String>,
        weight: Parameter,
        bias: Option<Parameter>,
    ) -> Result<Self> {
        let w = weight.tensor().shape();
        w.rank_checked(3)?;
        if let Some(b) = &bias {
            let bs = b.tensor().shape();
            bs.rank_checked(1)?;
            if bs.dim(0) != w.dim(0) {
                return Err(FrameError::shape_mismatch(&[w.dim(0)], bs.dims()));
            }
        }
        let kernel = w.dim(2);
        let mut store = ParamStore::new(name);
        let weight = store.add_param(weight);
        let bias = bias.map(|b| store.add_param(b));
        Ok(Self {
            store,
            weight,
            bias,
            kernel,
        })
    }

    pub fn kernel(&self) -> usize {
        self.kernel
    }

    fn weight(&self) -> &Parameter {
        self.store.param(self.weight)
    }

    fn bias(&self) -> Option<&Parameter> {
        self.bias.map(|i| self.store.param(i))
    }
}

impl Layer for Conv1d {
    fn kind(&self) -> LayerKind {
        LayerKind::Conv1d
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let mut inputs = vec![x.clone(), self.weight().tensor().clone()];
        if let Some(b) = self.bias() {
            inputs.push(b.tensor().clone());
        }
        run_one(ctx, registry, OpKind::Conv1dCausal, &inputs, "conv1d")
    }
}

leaf_store!(Conv1d);

/// 丢弃层：推理路径恒等直通；训练 mask 语义（按 `p` 置零并 `1/(1-p)` 缩放）需要 RNG /
/// 训练上下文，接口显式留 P2（不静默返回伪随机结果）。
pub struct Dropout {
    store: ParamStore,
    p: f32,
}

impl Dropout {
    pub fn new(name: impl Into<String>, p: f32) -> Result<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(FrameError::InvalidState(format!(
                "dropout: probability {p} out of [0,1]"
            )));
        }
        Ok(Self {
            store: ParamStore::new(name),
            p,
        })
    }

    /// 丢弃概率。
    pub fn p(&self) -> f32 {
        self.p
    }
}

impl Layer for Dropout {
    fn kind(&self) -> LayerKind {
        LayerKind::Dropout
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

leaf_store!(Dropout);

/// 独立 RoPE 层（成对旋转 pairwise，SISO 口径）：五槽 `[q, k, angle_state, angle_proj,
/// dt]` → `[q_out, k_out, angle_new]`，前向喂 [`OpKind::RoPE`]。
pub struct Rope {
    store: ParamStore,
}

impl Rope {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            store: ParamStore::new(name),
        }
    }
}

impl Layer for Rope {
    fn kind(&self) -> LayerKind {
        LayerKind::Rope
    }

    fn forward_one(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        _x: &TensorView,
    ) -> Result<TensorView> {
        Err(FrameError::InvalidState(
            "rope: multi-input multi-output layer, use forward with [q, k, angle_state, angle_proj, dt]".into(),
        ))
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        if inputs.len() != 5 {
            return Err(FrameError::InvalidState(
                "rope: expected [q, k, angle_state, angle_proj, dt] inputs".into(),
            ));
        }
        registry.run(
            OpKind::RoPE,
            ctx,
            inputs,
            crate::shape::MemoryLayout::RowMajor,
        )
    }
}

leaf_store!(Rope);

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

    /// 三路线性门权全部一次上传常驻显存（推理轨）。
    fn bind_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<()> {
        bind_children([&*self.gate, &*self.up, &*self.down], ctx, registry, x)
    }

    fn resident_ops(&self, device: &DeviceId) -> usize {
        resident_ops_children([&*self.gate, &*self.up, &*self.down], device)
    }
}

container_store!(GatedMlp, [gate, up, down]);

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

    /// 递归把每个子层权重绑定常驻显存。`x` 直通各子层：选核只看设备 / 精度 / 布局，
    /// 形状不参与匹配；各层 `in_dim` 差异不影响绑核输入。
    fn bind_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<()> {
        bind_children(self.layers.iter().map(|l| &**l), ctx, registry, x)
    }

    fn resident_ops(&self, device: &DeviceId) -> usize {
        resident_ops_children(self.layers.iter().map(|l| &**l), device)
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

    /// 常驻直连链：纯 [`Linear`](crate::nn::basic::Linear) 链时逐层驻留直连（层间
    /// 激活不落 host）、末层物化回主机；混合链（无状态层无法消费设备驻留输入）
    /// 回退常规前向。
    fn forward_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        if self.layers.is_empty() {
            return self.forward_one(ctx, registry, x);
        }
        // 分段驻留直连：Linear 走驻留轨（输出留设备缓冲），无状态层前经最近
        // Linear 物化回主机再算（无状态层无设备端口）。纯 Linear 链是零切点特例；
        // 有 bias 的 Linear 在其驻留轨内自物化，不影响分段。
        let mut cur = x.clone();
        let mut resident_sink: Option<usize> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.kind() == crate::nn::kind::LayerKind::Linear {
                cur = layer.forward_resident(ctx, registry, &cur)?;
                resident_sink = Some(i);
            } else {
                if cur.storage().buffer_id().is_some() {
                    let sink = resident_sink.expect("设备驻留输出必有前驱驻留层");
                    cur = self.layers[sink].materialize(ctx, registry, &cur)?;
                }
                cur = layer.forward_resident(ctx, registry, &cur)?;
            }
        }
        match self.layers.last() {
            Some(l) if l.kind() == crate::nn::kind::LayerKind::Linear => {
                l.materialize(ctx, registry, &cur)
            }
            _ => Ok(cur),
        }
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

    /// 内层权重一次上传常驻显存（推理轨）。
    fn bind_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<()> {
        bind_children([&*self.inner], ctx, registry, x)
    }

    fn resident_ops(&self, device: &DeviceId) -> usize {
        resident_ops_children([&*self.inner], device)
    }
}

container_store!(Residual, [inner]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Recorder;
    use crate::nn::kind::LayerKind;
    use crate::nn::layer::{Layer, LayerFactory};
    use crate::nn::registry::builtin_registry;
    use crate::nn::stub::StubLayer;
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::test::fixture_leaf_spec as spec;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};
    use crate::train::{gradient_view, LossConfig, Trace};
    use std::sync::Arc;

    /// 编译期断言：`Layer` 对象安全，可装箱为 `dyn Layer`；工厂可装箱为 `dyn LayerFactory`。
    fn assert_layer_object_safe<T: Layer + ?Sized>() {}

    /// 视图 → 参考 `Slice`（行主序物化，dim 序保持）。
    fn to_slice(v: &TensorView) -> crate::reference::host::Slice<f32> {
        crate::reference::host::Slice {
            dims: v.shape().dims().to_vec(),
            elems: read_f32(v),
        }
    }

    // ── Conv1d / Dropout / Rope 层族对拍 ─────────────────────────────────────

    /// Conv1d 层前向与参考 `conv1d_causal` 逐元素一致（含 bias）。
    #[test]
    fn conv1d_layer_matches_reference_math() {
        let ctx = fixture_cpu_ctx();
        let reg = fixture_reference_registry();
        let w = fixture_f32(
            &[2, 2, 2],
            &[0.5, -0.25, 0.125, 0.375, -0.5, 0.75, 0.625, -0.125],
        );
        let b = fixture_f32(&[2], &[0.1, -0.2]);
        let x = fixture_f32(&[4, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let layer = Conv1d::new(
            "c1",
            Parameter::frozen("w", w),
            Some(Parameter::frozen("b", b)),
        )
        .unwrap();
        let got = layer.forward_one(&ctx, &reg, &x).unwrap();
        let want = crate::reference::host::conv1d_causal(
            &to_slice(&x),
            &to_slice(layer.weight().tensor()),
            layer.bias().map(|b| to_slice(b.tensor())).as_ref(),
        )
        .unwrap();
        let want_view = crate::test::fixture_f32(&want.0, &want.1);
        crate::test::assert_close(&read_f32(&got), &read_f32(&want_view), 1e-4, "conv1d-layer");
    }

    /// Conv1d 构造期形状对账：非 rank-3 权重、bias 首维与 Cout 不符均拒绝。
    #[test]
    fn conv1d_layer_rejects_mismatched_shapes() {
        let bad_w = Parameter::frozen("w", fixture_f32(&[2, 2], &[0.5; 4]));
        assert!(Conv1d::new("c", bad_w, None).is_err());
        let w = Parameter::frozen("w", fixture_f32(&[2, 2, 2], &[0.5; 8]));
        let bad_b = Parameter::frozen("b", fixture_f32(&[3], &[0.1; 3]));
        assert!(Conv1d::new("c", w, Some(bad_b)).is_err());
    }

    /// Dropout：`p ∈ [0,1]` 边界内构造，推理前向恒等直通；越界拒绝。
    #[test]
    fn dropout_layer_identity_and_probability_bounds() {
        assert!(Dropout::new("d", 1.5).is_err());
        let layer = Dropout::new("d", 0.25).unwrap();
        assert_eq!(layer.p(), 0.25);
        let ctx = fixture_cpu_ctx();
        let reg = fixture_reference_registry();
        let x = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let got = layer.forward_one(&ctx, &reg, &x).unwrap();
        assert_eq!(read_f32(&got), read_f32(&x));
    }

    /// RoPE 层五槽前向输出与直接 `OpKind::RoPE` 分派一致；单入单出 stub 拒绝。
    #[test]
    fn rope_layer_matches_direct_dispatch() {
        let ctx = fixture_cpu_ctx();
        let reg = fixture_reference_registry();
        let (q, k) = (
            fixture_f32(&[1, 2, 4], &[0.1; 8]),
            fixture_f32(&[1, 2, 4], &[0.2; 8]),
        );
        let (ang_s, ang_p, dt) = (
            fixture_f32(&[2, 1], &[0.0, 0.5]),
            fixture_f32(&[2, 1], &[1.0, 2.0]),
            fixture_f32(&[2], &[0.5, 1.0]),
        );
        let layer = Rope::new("rope");
        let inputs = [
            q.clone(),
            k.clone(),
            ang_s.clone(),
            ang_p.clone(),
            dt.clone(),
        ];
        let got = layer.forward(&ctx, &reg, &inputs).unwrap();
        let direct = reg
            .run(
                crate::prof::operator::OpKind::RoPE,
                &ctx,
                &inputs,
                crate::shape::MemoryLayout::RowMajor,
            )
            .unwrap();
        assert_eq!(got.len(), 3);
        for (a, b) in got.iter().zip(direct.iter()) {
            assert_eq!(read_f32(a), read_f32(b));
        }
        assert!(layer.forward_one(&ctx, &reg, &q).is_err());
    }

    /// 新层族名在开放枚举里双向可解析。
    #[test]
    fn conv1d_dropout_rope_kind_names_roundtrip() {
        for name in ["conv1d", "dropout", "rope"] {
            assert_eq!(LayerKind::from_name(name).as_str(), name);
        }
    }

    // ── LayerNorm bias 对拍 ─────────────────────────────────────────────────

    /// 带 bias 的 LayerNorm 前向与内核三槽口径一致：`y = (x-μ)/σ ⊙ w + b`。
    #[test]
    fn layernorm_with_bias_matches_reference_kernel() {
        let ctx = fixture_cpu_ctx();
        let reg = fixture_reference_registry();
        let w = Parameter::frozen("w", fixture_f32(&[3], &[1.0, 2.0, 0.5]));
        let b = Parameter::frozen("b", fixture_f32(&[3], &[0.1, -0.2, 0.3]));
        let layer = LayerNorm::with_bias("ln", w, b, 1e-5).expect("constructs");
        let x = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let got = layer.forward_one(&ctx, &reg, &x).unwrap();
        // 直接三槽内核分派对拍。
        let inputs = [
            x.clone(),
            layer.weight().tensor().clone(),
            layer.bias().unwrap().tensor().clone(),
        ];
        let direct = reg
            .run(
                OpKind::LayerNorm,
                &ctx,
                &inputs,
                crate::shape::MemoryLayout::RowMajor,
            )
            .unwrap();
        assert_eq!(read_f32(&got), read_f32(&direct[0]));
        // 数值锚点：行 [1,2,3] → 中心化 [-1,0,1]、σ≈0.8165 → [-1.2247, 0, 1.2247] ⊙ w + b。
        let got_v = read_f32(&got);
        crate::test::assert_close(&got_v[..3], &[-1.1247, -0.2, 0.9124], 1e-3, "ln-bias-row0");
    }

    /// 带 bias 的 LayerNorm 反传：bias 梯度 = 上游梯度逐行求和（广播伴随）。
    #[test]
    fn layernorm_bias_adjoint_sums_rows() {
        let weight = Parameter::trainable("w", fixture_f32(&[3], &[1.0, 2.0, 0.5]));
        let bias = Parameter::trainable("b", fixture_f32(&[3], &[0.1, -0.2, 0.3]));
        let mut layer = LayerNorm::with_bias("ln", weight, bias, 1e-5).expect("constructs");
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let target = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        let mut params = layer.collect_parameters();
        let mut trace = Trace::new();
        let x_edge = trace.constant().node;
        let (out, out_edge) = layer
            .forward_one_tracked(&ctx, &registry, &mut trace, &x, x_edge)
            .expect("tracked forward");
        Recorder::set_root(&mut trace, out_edge);
        let loss = LossConfig::default();
        let grad = loss
            .regression_grad(&read_f32(&out), &read_f32(&target))
            .expect("mse grad");
        let root = gradient_view(&[2, 3], grad, ctx.device()).expect("root view");
        let graph = trace.into_graph();
        graph
            .backward(&[root], &mut params, &ctx, &registry)
            .expect("backward");
        layer.import_grads(&params).expect("import grads");
        let bias_p = layer
            .parameters()
            .into_iter()
            .find(|p| p.name() == "b")
            .expect("bias");
        let gb = bias_p.grad().expect("bias grad");
        // MSE 根梯度 = 2(pred-target)/numel；bias 伴随 = 上游梯度逐行（按列）相加。
        let n = read_f32(&out).len() as f32;
        let up: Vec<f32> = read_f32(&out)
            .chunks(3)
            .map(|row| {
                row.iter()
                    .zip(read_f32(&target).iter())
                    .map(|(p, t)| 2.0 * (p - t) / n)
                    .collect::<Vec<_>>()
            })
            .reduce(|a, b| a.iter().zip(b.iter()).map(|(x, y)| x + y).collect())
            .unwrap();
        crate::test::assert_close(&read_f32(gb), &up, 1e-4, "ln-bias-grad");
    }

    /// 带 bias 构造的形状对账：bias 长度与权重不一致拒绝。
    #[test]
    fn layernorm_with_bias_rejects_shape_mismatch() {
        let w = Parameter::frozen("w", fixture_f32(&[3], &[1.0, 2.0, 0.5]));
        let b = Parameter::frozen("b", fixture_f32(&[4], &[0.1; 4]));
        assert!(LayerNorm::with_bias("ln", w, b, 1e-5).is_err());
    }

    crate::rstest!(layer_object_safe, [] {
        assert_layer_object_safe::<Linear>();
        // 类型级装箱：`Box<dyn Layer>` 合法即证明 trait 无泛型方法 / 非对象安全约束。
        let _: Option<Box<dyn Layer>> = None;
        let _: Option<Arc<dyn LayerFactory>> = None;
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

        let mut trace = Trace::new();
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

    /// 计数 `bind_resident` 调用的探针层：绑定计数上抛，前向与常驻计数委托内部层。
    struct BindProbe {
        inner: Box<dyn Layer>,
        calls: std::sync::Arc<std::sync::Mutex<usize>>,
    }

    impl crate::prof::module::Module for BindProbe {
        fn name(&self) -> &str {
            "probe"
        }
    }

    impl Layer for BindProbe {
        fn kind(&self) -> LayerKind {
            LayerKind::Sequential
        }

        fn forward_one(
            &self,
            ctx: &dyn crate::api::ExecutionContext,
            registry: &dyn crate::api::KernelRunner,
            x: &TensorView,
        ) -> crate::std::error::Result<TensorView> {
            self.inner.forward_one(ctx, registry, x)
        }

        fn bind_resident(
            &self,
            ctx: &dyn crate::api::ExecutionContext,
            registry: &dyn crate::api::KernelRegistry,
            x: &TensorView,
        ) -> crate::std::error::Result<()> {
            *self.calls.lock().expect("probe lock") += 1;
            self.inner.bind_resident(ctx, registry, x)
        }

        fn resident_ops(&self, device: &crate::identity::DeviceId) -> usize {
            self.inner.resident_ops(device)
        }
    }

    fn probe_linear(name: &str, calls: &std::sync::Arc<std::sync::Mutex<usize>>) -> Box<dyn Layer> {
        let linear = Linear::new(
            name,
            Parameter::frozen("w", fixture_f32(&[2, 2], &[1.0; 4])),
            None,
        )
        .expect("linear builds");
        Box::new(BindProbe {
            inner: Box::new(linear),
            calls: calls.clone(),
        })
    }

    crate::rstest!(container_bind_resident_recurses_through_gated_mlp_and_residual, [] {
        // Sequential → GatedMlp[Linear×3] + Residual[Linear]：绑定递归须穿透两层容器到达
        // 全部 4 个线性叶子（此前 GatedMlp / Residual 未覆写 bind_resident，递归在此断链）。
        let calls = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let gated = GatedMlp::new(
            "mlp",
            probe_linear("gate", &calls),
            probe_linear("up", &calls),
            probe_linear("down", &calls),
        );
        let residual = Residual::new("res", probe_linear("inner", &calls));
        let mut root = Sequential::new("root");
        root.push(Box::new(gated));
        root.push(Box::new(residual));
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let x = fixture_f32(&[1, 2], &[0.5; 2]);
        root.bind_resident(&ctx, &registry, &x).expect("bind tree");
        assert_eq!(
            *calls.lock().expect("lock"),
            4,
            "绑定递归穿透 GatedMlp 与 Residual 到达全部线性叶子"
        );
    });

    crate::rstest!(bind_children_and_resident_ops_helpers_are_directly_exercised, [] {
        // 公用体直呼对拍：审计口径要求测试语料按名触达；绑定计数 1、常驻句柄 0（参考内核不回绑）。
        let calls = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let child = probe_linear("leaf", &calls);
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let x = fixture_f32(&[1, 2], &[0.5; 2]);
        crate::nn::layer::bind_children([&*child], &ctx, &registry, &x)
            .expect("bind via helper");
        assert_eq!(*calls.lock().expect("lock"), 1, "公用体绑定透传一次");
        assert_eq!(
            crate::nn::layer::resident_ops_children([&*child], &crate::identity::DeviceId::cpu()),
            0,
            "参考注册表无常驻句柄"
        );
    });

    crate::rstest!(sequential_forward_resident_matches_regular_on_reference, [] {
        // 纯 Linear 链在 CPU 参考轨（无驻留实现）经回退路径输出一致；物化默认原样返回。
        use crate::nn::layer::Layer;
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let w = fixture_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let mut root = Sequential::new("root");
        root.push(Box::new(
            Linear::new("a", Parameter::frozen("w", w.clone()), None).expect("a builds"),
        ));
        root.push(Box::new(
            Linear::new("b", Parameter::frozen("w", w.clone()), None).expect("b builds"),
        ));
        let x = fixture_f32(&[1, 2], &[3.0, 4.0]);
        let regular =
            read_f32(&root.forward(&ctx, &registry, std::slice::from_ref(&x)).expect("regular")[0]);
        let resident = read_f32(&root.forward_resident(&ctx, &registry, &x).expect("resident"));
        assert_eq!(regular, resident, "回退轨输出一致");
        assert!(
            root.materialize(&ctx, &registry, &x)
                .expect("materialize")
                .storage()
                .host_bytes()
                .is_some(),
            "默认物化原样返回主机视图"
        );
    });

    crate::rstest!(sequential_forward_resident_mixed_chain_matches_regular, [] {
        // 混合链（Linear + 无状态层）在参考轨（无驻留绑定）经分段路径输出一致；
        // 无状态层前物化切点仅在设备驻留输出出现时启用，CPU 轨不触发。
        use crate::nn::layer::Layer;
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let w = fixture_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let mut root = Sequential::new("root");
        root.push(Box::new(
            Linear::new("a", Parameter::frozen("w", w.clone()), None).expect("a builds"),
        ));
        root.push(Box::new(StubLayer::new("s")));
        let x = fixture_f32(&[1, 2], &[3.0, 4.0]);
        let regular =
            read_f32(&root.forward(&ctx, &registry, std::slice::from_ref(&x)).expect("regular")[0]);
        let resident = read_f32(&root.forward_resident(&ctx, &registry, &x).expect("resident"));
        assert_eq!(regular, resident, "混合链分段路径输出一致");
    });
}
