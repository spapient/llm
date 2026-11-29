//! 经典神经网络层组织。每一层只声明参数与前向契约，具体计算走
//! `Dispatcher` 选核，层定义不绑定任何厂商后端。

use crate::pipeline::context::Context;
use crate::pipeline::dispatch::Dispatcher;
use crate::prof::module::Module;
use crate::prof::operator::OpKind;
use crate::prof::parameter::Parameter;
use crate::std::error::Result;
use crate::std::shape::MemoryLayout;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 线性层：`y = xW + b`。权重形状 `[in, out]`（行主序），偏置可选。
pub struct Linear {
    name: String,
    weight: Parameter,
    bias: Option<Parameter>,
    in_dim: usize,
    out_dim: usize,
}

impl Linear {
    pub fn new(name: impl Into<String>, weight: Parameter, bias: Option<Parameter>) -> Self {
        let in_dim = weight.tensor().shape().dim(0);
        let out_dim = weight.tensor().shape().dim(1);
        Self {
            name: name.into(),
            weight,
            bias,
            in_dim,
            out_dim,
        }
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn forward(
        &self,
        ctx: &Context,
        dispatcher: &Dispatcher,
        x: &TensorView,
    ) -> Result<TensorView> {
        let outs = dispatcher.run(
            OpKind::Matmul,
            ctx,
            &[x.clone(), self.weight.tensor().clone()],
            MemoryLayout::RowMajor,
        )?;
        let mut y = outs.into_iter().next().ok_or_else(|| {
            crate::std::error::FrameError::Internal("matmul produced no output".into())
        })?;
        if let Some(bias) = &self.bias {
            let outs = dispatcher.run(
                OpKind::Add,
                ctx,
                &[y, bias.tensor().clone()],
                MemoryLayout::RowMajor,
            )?;
            y = outs.into_iter().next().ok_or_else(|| {
                crate::std::error::FrameError::Internal("bias add produced no output".into())
            })?;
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

    fn children(&self) -> Vec<&dyn Module> {
        Vec::new()
    }

    fn children_mut(&mut self) -> Vec<&mut dyn Module> {
        Vec::new()
    }
}

/// 词表嵌入：查表 `weight[ids]`。
pub struct Embedding {
    name: String,
    weight: Parameter,
    vocab: usize,
    dim: usize,
}

impl Embedding {
    pub fn new(name: impl Into<String>, weight: Parameter) -> Self {
        let vocab = weight.tensor().shape().dim(0);
        let dim = weight.tensor().shape().dim(1);
        Self {
            name: name.into(),
            weight,
            vocab,
            dim,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn forward(
        &self,
        ctx: &Context,
        dispatcher: &Dispatcher,
        ids: &TensorView,
    ) -> Result<TensorView> {
        let outs = dispatcher.run(
            OpKind::Embedding,
            ctx,
            &[ids.clone(), self.weight.tensor().clone()],
            MemoryLayout::RowMajor,
        )?;
        outs.into_iter().next().ok_or_else(|| {
            crate::std::error::FrameError::Internal("embedding produced no output".into())
        })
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

    fn children(&self) -> Vec<&dyn Module> {
        Vec::new()
    }

    fn children_mut(&mut self) -> Vec<&mut dyn Module> {
        Vec::new()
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

    pub fn forward(
        &self,
        ctx: &Context,
        dispatcher: &Dispatcher,
        x: &TensorView,
    ) -> Result<TensorView> {
        let mut outs = dispatcher.run(
            OpKind::RmsNorm,
            ctx,
            &[x.clone(), self.weight.tensor().clone()],
            MemoryLayout::RowMajor,
        )?;
        // eps 通过属性下沉到内核；骨架阶段由内核默认值兜底。
        let _ = self.eps;
        outs.pop().ok_or_else(|| {
            crate::std::error::FrameError::Internal("rmsnorm produced no output".into())
        })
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

    fn children(&self) -> Vec<&dyn Module> {
        Vec::new()
    }

    fn children_mut(&mut self) -> Vec<&mut dyn Module> {
        Vec::new()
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

    pub fn forward(
        &self,
        ctx: &Context,
        dispatcher: &Dispatcher,
        x: &TensorView,
    ) -> Result<TensorView> {
        let g = self.gate.forward(ctx, dispatcher, x)?;
        let u = self.up.forward(ctx, dispatcher, x)?;
        let gated = dispatcher.run(OpKind::Silu, ctx, &[g], MemoryLayout::RowMajor)?;
        let gated = gated.into_iter().next().ok_or_else(|| {
            crate::std::error::FrameError::Internal("silu produced no output".into())
        })?;
        let mixed = dispatcher.run(OpKind::Mul, ctx, &[gated, u], MemoryLayout::RowMajor)?;
        let mixed = mixed.into_iter().next().ok_or_else(|| {
            crate::std::error::FrameError::Internal("gate mix produced no output".into())
        })?;
        self.down.forward(ctx, dispatcher, &mixed)
    }
}

impl Module for GatedMlp {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Vec<&Parameter> {
        let mut v = self.gate.parameters();
        v.extend(self.up.parameters());
        v.extend(self.down.parameters());
        v
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        let mut v = self.gate.parameters_mut();
        v.extend(self.up.parameters_mut());
        v.extend(self.down.parameters_mut());
        v
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&self.gate, &self.up, &self.down]
    }

    fn children_mut(&mut self) -> Vec<&mut dyn Module> {
        vec![&mut self.gate, &mut self.up, &mut self.down]
    }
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
