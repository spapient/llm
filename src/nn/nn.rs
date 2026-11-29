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

    /// 编译期断言：`Layer` 对象安全，可装箱为 `dyn Layer`（组合容器落地时按此持有子层）。
    fn assert_layer_object_safe<T: Layer + ?Sized>() {}

    crate::rstest!(layer_object_safe, [] {
        assert_layer_object_safe::<Linear>();
        // 类型级装箱：`Box<dyn Layer>` 合法即证明 trait 无泛型方法 / 非对象安全约束。
        let _: Option<Box<dyn Layer>> = None;
    });
}
