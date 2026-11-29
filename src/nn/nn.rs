//! 经典神经网络层组织。每一层只声明参数与前向契约，具体计算走
//! [`KernelRegistry`](crate::pipeline::dispatch::KernelRegistry) 抽象选核，
//! 层定义不绑定具体注册表结构、设备内核或厂商后端。

use crate::pipeline::context::Context;
use crate::pipeline::dispatch::KernelRegistry;
use crate::prof::module::Module;
use crate::prof::operator::OpKind;
use crate::prof::parameter::Parameter;
use crate::std::error::{FrameError, Result};
use crate::std::shape::Shape;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 擦除态层前向契约：输入输出为视图句柄，经注册表选核；与 [`Module`] 参数树正交。
///
/// 注册表形参擦除为 `&dyn KernelRegistry`，trait 对象可分派；装配边界不为每种
/// 后端 / 精度单态化。后端单态前向对应 [`crate::prof::module::Forward`]，待设备侧
/// 落地后对接。
pub trait Layer: Module + Send + Sync {
    /// 单输入单输出前向；`x` 为输入视图，返回输出视图。
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView>;
}

/// 线性层：`y = xW + b`。权重形状 `[in, out]`（行主序），偏置可选。
pub struct Linear {
    name: String,
    weight: Parameter,
    bias: Option<Parameter>,
}

impl Linear {
    pub fn new(
        name: impl Into<String>,
        weight: Parameter,
        bias: Option<Parameter>,
    ) -> Result<Self> {
        ensure_rank2(&weight)?;
        Ok(Self {
            name: name.into(),
            weight,
            bias,
        })
    }

    pub fn in_dim(&self) -> usize {
        self.weight.tensor().shape().dim(0)
    }

    pub fn out_dim(&self) -> usize {
        self.weight.tensor().shape().dim(1)
    }
}

impl Layer for Linear {
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let y = crate::pipeline::run_one(
            ctx,
            registry,
            OpKind::Matmul,
            &[x.clone(), self.weight.tensor().clone()],
            "matmul",
        )?;
        if let Some(bias) = &self.bias {
            return crate::pipeline::run_one(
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

impl Module for Linear {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Vec<&Parameter> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias {
            v.push(b);
        }
        v
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias {
            v.push(b);
        }
        v
    }
}

/// 词表嵌入：查表 `weight[ids]`。
pub struct Embedding {
    name: String,
    weight: Parameter,
}

impl Embedding {
    pub fn new(name: impl Into<String>, weight: Parameter) -> Result<Self> {
        ensure_rank2(&weight)?;
        Ok(Self {
            name: name.into(),
            weight,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.weight.tensor().shape().dim(0)
    }

    pub fn dim(&self) -> usize {
        self.weight.tensor().shape().dim(1)
    }
}

impl Layer for Embedding {
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        ids: &TensorView,
    ) -> Result<TensorView> {
        crate::pipeline::run_one(
            ctx,
            registry,
            OpKind::Embedding,
            &[ids.clone(), self.weight.tensor().clone()],
            "embedding",
        )
    }
}

impl Module for Embedding {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Vec<&Parameter> {
        vec![&self.weight]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        vec![&mut self.weight]
    }
}

/// RMS 归一化（LLM 常用，无均值中心化、无 bias）。
pub struct RmsNorm {
    name: String,
    weight: Parameter,
    eps: f32,
}

impl RmsNorm {
    pub fn new(name: impl Into<String>, weight: Parameter, eps: f32) -> Self {
        Self {
            name: name.into(),
            weight,
            eps,
        }
    }
}

impl Layer for RmsNorm {
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        // eps 通过属性下沉到内核；骨架阶段由内核默认值兜底。
        let _ = self.eps;
        crate::pipeline::run_one(
            ctx,
            registry,
            OpKind::RmsNorm,
            &[x.clone(), self.weight.tensor().clone()],
            "rmsnorm",
        )
    }
}

impl Module for RmsNorm {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Vec<&Parameter> {
        vec![&self.weight]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        vec![&mut self.weight]
    }
}

/// 门控 MLP：`down(silu(gate(x)) ⊙ up(x))`。
pub struct GatedMlp {
    name: String,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl GatedMlp {
    pub fn new(name: impl Into<String>, gate: Linear, up: Linear, down: Linear) -> Self {
        Self {
            name: name.into(),
            gate,
            up,
            down,
        }
    }
}

impl Layer for GatedMlp {
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let g = self.gate.forward(ctx, registry, x)?;
        let u = self.up.forward(ctx, registry, x)?;
        let gated = crate::pipeline::run_one(ctx, registry, OpKind::Silu, &[g], "silu")?;
        let mixed = crate::pipeline::run_one(ctx, registry, OpKind::Mul, &[gated, u], "gate mix")?;
        self.down.forward(ctx, registry, &mixed)
    }
}

impl Module for GatedMlp {
    fn name(&self) -> &str {
        &self.name
    }

    /// 组合层无直接参数；子线性层参数经 [`children`](Self::children) 递归收集，避免双份遍历。
    fn parameters(&self) -> Vec<&Parameter> {
        Vec::new()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        Vec::new()
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&self.gate, &self.up, &self.down]
    }

    fn children_mut(&mut self) -> Vec<&mut dyn Module> {
        vec![&mut self.gate, &mut self.up, &mut self.down]
    }
}

/// 顺序组合容器：把多个层级联成一条单入单出链，前一层输出喂下一层输入。
///
/// 对应 PyTorch `Sequential`：容器自身是一个 [`Layer`]，可继续嵌套进其他组合；
/// 参数与子模块经 [`Module`] 递归收集。新增块只需实现 [`Layer`] 后 [`push`](Self::push)
/// 进来，容器内不写按具体类型的分支。
pub struct Sequential {
    name: String,
    layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            layers: Vec::new(),
        }
    }

    /// 追加一个子层（按前向顺序），自动装箱为 trait 对象。
    pub fn push<L: Layer + 'static>(&mut self, layer: L) {
        self.layers.push(Box::new(layer));
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Layer for Sequential {
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let mut x = x.clone();
        for layer in &self.layers {
            x = layer.forward(ctx, registry, &x)?;
        }
        Ok(x)
    }
}

impl Module for Sequential {
    fn name(&self) -> &str {
        &self.name
    }

    /// 纯容器无直接参数；子层参数经 [`children`](Self::children) 递归收集，避免双份遍历。
    fn parameters(&self) -> Vec<&Parameter> {
        Vec::new()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        Vec::new()
    }

    fn children(&self) -> Vec<&dyn Module> {
        self.layers
            .iter()
            .map(|l| l.as_ref() as &dyn Module)
            .collect()
    }

    fn children_mut(&mut self) -> Vec<&mut dyn Module> {
        self.layers
            .iter_mut()
            .map(|l| l.as_mut() as &mut dyn Module)
            .collect()
    }
}

/// 残差包装器：`y = x + f(x)`，把子层输出与输入逐元素相加（残差流）。
///
/// 对应 Transformer / Mamba 块的 skip connection；被包装的子层可替换为注意力、
/// SSM 或 MLP，残差相加经注册表选核，包装器内不写算法分支。
pub struct Residual {
    name: String,
    inner: Box<dyn Layer>,
}

impl Residual {
    pub fn new<L: Layer + 'static>(name: impl Into<String>, inner: L) -> Self {
        Self {
            name: name.into(),
            inner: Box::new(inner),
        }
    }
}

impl Layer for Residual {
    fn forward(
        &self,
        ctx: &Context,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<TensorView> {
        let hidden = self.inner.forward(ctx, registry, x)?;
        crate::pipeline::run_one(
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
        &self.name
    }

    /// 包装器无直接参数；内层参数经 [`children`](Self::children) 递归收集。
    fn parameters(&self) -> Vec<&Parameter> {
        Vec::new()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        Vec::new()
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![self.inner.as_ref() as &dyn Module]
    }

    fn children_mut(&mut self) -> Vec<&mut dyn Module> {
        vec![self.inner.as_mut() as &mut dyn Module]
    }
}

/// 校验权重为二维；秩非 2 返回形状错误。维度由访问器按视图形状现取，不在结构体缓存。
fn ensure_rank2(weight: &Parameter) -> Result<()> {
    let shape = weight.tensor().shape();
    if shape.rank() != 2 {
        return Err(FrameError::ShapeMismatch {
            expected: Shape::new(&[2]),
            actual: shape.clone(),
        });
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
    use crate::device::framework::Framework;
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::pipeline::dispatch::Dispatcher;
    use crate::pipeline::reference::register_reference;
    use crate::storage::Storage;

    /// 编译期断言：`Layer` 对象安全，可装箱为 `dyn Layer`（组合容器落地时按此持有子层）。
    fn assert_layer_object_safe<T: Layer + ?Sized>() {}

    fn host_f32(dims: &[usize], elems: &[f32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("view")
    }

    fn read_f32(view: &TensorView) -> Vec<f32> {
        let bytes = view.storage().host_bytes().expect("host bytes");
        (0..view.numel_checked().expect("numel"))
            .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect()
    }

    fn reference_registry() -> Dispatcher {
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        registry
    }

    /// 恒等桩层：回传输入视图，持有一个可被递归收集的参数。
    struct StubLayer {
        name: String,
        weight: Parameter,
    }

    impl StubLayer {
        fn new(name: &str) -> Self {
            Self {
                name: name.into(),
                weight: Parameter::trainable("w", host_f32(&[2], &[1.0, 2.0])),
            }
        }
    }

    impl Layer for StubLayer {
        fn forward(
            &self,
            _ctx: &Context,
            _registry: &dyn KernelRegistry,
            x: &TensorView,
        ) -> Result<TensorView> {
            Ok(x.clone())
        }
    }

    impl Module for StubLayer {
        fn name(&self) -> &str {
            &self.name
        }

        fn parameters(&self) -> Vec<&Parameter> {
            vec![&self.weight]
        }

        fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
            vec![&mut self.weight]
        }
    }

    crate::rstest!(layer_object_safe, [] {
        assert_layer_object_safe::<Linear>();
        // 类型级装箱：`Box<dyn Layer>` 合法即证明 trait 无泛型方法 / 非对象安全约束。
        let _: Option<Box<dyn Layer>> = None;
    });

    crate::rstest!(sequential_collects_params_recursively, [] {
        let mut seq = Sequential::new("seq");
        seq.push(StubLayer::new("a"));
        seq.push(StubLayer::new("b"));

        assert_eq!(seq.len(), 2);
        assert_eq!(seq.children().len(), 2);

        let state = seq.state_dict();
        assert!(state.contains_key("seq.a.w"));
        assert!(state.contains_key("seq.b.w"));
    });

    crate::rstest!(sequential_forward_chains_identity, [] {
        let mut seq = Sequential::new("seq");
        seq.push(StubLayer::new("a"));
        seq.push(StubLayer::new("b"));

        let registry = reference_registry();
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = seq
            .forward(&ctx, &registry, &host_f32(&[2], &[1.0, 2.0]))
            .expect("chain forward");
        assert_eq!(read_f32(&out), vec![1.0, 2.0]);
    });

    crate::rstest!(residual_wraps_inner_and_adds, [] {
        let residual = Residual::new("res", StubLayer::new("inner"));
        let registry = reference_registry();
        let ctx = Context::new(DeviceId::cpu(), Framework::native());

        let out = residual
            .forward(&ctx, &registry, &host_f32(&[2], &[1.0, 2.0]))
            .expect("residual forward");
        // y = x + f(x) = x + x。
        assert_eq!(read_f32(&out), vec![2.0, 4.0]);
        assert_eq!(residual.children().len(), 1);
    });
}
