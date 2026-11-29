//! 算子定义与内核原语。
//!
//! `OpKind` 是算子族枚举；`Operator` 是可执行契约（forward）；
//! 属性以 `AttrMap` 保存，形状约束写在 `OpDef` 里供 dispatch / 图校验使用。

use crate::std::error::Result;
use crate::std::scalar::Scalar;
use crate::std::shape::Shape;
use crate::tensor::{Backend, TensorView};
use std::collections::HashMap;

/// 算子族：内置枚举覆盖线性层、注意力、归一化、激活、路由 / 量化与集合通信；
/// `Custom` 承载配置层声明的扩展算子名，避免为新算子反复改枚举并重新编译内核链。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    // 逐元素 / 代数
    Matmul,
    Gemv,
    Add,
    Sub,
    Mul,
    Scale,
    Sqrt,
    Recip,
    Maximum,
    // 归一化 / 激活
    RmsNorm,
    LayerNorm,
    Softmax,
    Silu,
    Gelu,
    // 注意力 / 位置
    Attention,
    RoPE,
    Embedding,
    // 混合专家
    Gate,
    RouteTopK,
    // 量化
    Quantize,
    Dequantize,
    // 通信
    AllReduce,
    AllGather,
    ReduceScatter,
    Broadcast,
    /// 配置声明的自定义算子（名字唯一标识，进按名注册表）。
    Custom(String),
}

impl OpKind {
    /// 算子唯一名：内置族用蛇形小写，自定义直接用配置名。
    pub fn as_str(&self) -> String {
        match self {
            OpKind::Matmul => "matmul".into(),
            OpKind::Gemv => "gemv".into(),
            OpKind::Add => "add".into(),
            OpKind::Sub => "sub".into(),
            OpKind::Mul => "mul".into(),
            OpKind::Scale => "scale".into(),
            OpKind::Sqrt => "sqrt".into(),
            OpKind::Recip => "recip".into(),
            OpKind::Maximum => "maximum".into(),
            OpKind::RmsNorm => "rms_norm".into(),
            OpKind::LayerNorm => "layer_norm".into(),
            OpKind::Softmax => "softmax".into(),
            OpKind::Silu => "silu".into(),
            OpKind::Gelu => "gelu".into(),
            OpKind::Attention => "attention".into(),
            OpKind::RoPE => "rope".into(),
            OpKind::Embedding => "embedding".into(),
            OpKind::Gate => "gate".into(),
            OpKind::RouteTopK => "route_topk".into(),
            OpKind::Quantize => "quantize".into(),
            OpKind::Dequantize => "dequantize".into(),
            OpKind::AllReduce => "all_reduce".into(),
            OpKind::AllGather => "all_gather".into(),
            OpKind::ReduceScatter => "reduce_scatter".into(),
            OpKind::Broadcast => "broadcast".into(),
            OpKind::Custom(name) => name.clone(),
        }
    }

    /// 从名字解析内置族；未命中返回 `OpKind::Custom(name)`（保留原拼写）。
    pub fn from_name(name: &str) -> Self {
        match name.trim() {
            "matmul" => OpKind::Matmul,
            "gemv" => OpKind::Gemv,
            "add" => OpKind::Add,
            "sub" => OpKind::Sub,
            "mul" => OpKind::Mul,
            "scale" => OpKind::Scale,
            "sqrt" => OpKind::Sqrt,
            "recip" => OpKind::Recip,
            "maximum" => OpKind::Maximum,
            "rms_norm" => OpKind::RmsNorm,
            "layer_norm" => OpKind::LayerNorm,
            "softmax" => OpKind::Softmax,
            "silu" => OpKind::Silu,
            "gelu" => OpKind::Gelu,
            "attention" => OpKind::Attention,
            "rope" => OpKind::RoPE,
            "embedding" => OpKind::Embedding,
            "gate" => OpKind::Gate,
            "route_topk" => OpKind::RouteTopK,
            "quantize" => OpKind::Quantize,
            "dequantize" => OpKind::Dequantize,
            "all_reduce" => OpKind::AllReduce,
            "all_gather" => OpKind::AllGather,
            "reduce_scatter" => OpKind::ReduceScatter,
            "broadcast" => OpKind::Broadcast,
            _ => OpKind::Custom(name.to_string()),
        }
    }
}

/// 标量 / 结构属性值。
#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    I64(i64),
    F32(f32),
    Bool(bool),
    Str(String),
    Shape(Vec<usize>),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttrMap {
    inner: HashMap<String, AttrValue>,
}

impl AttrMap {
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn set(&mut self, key: impl Into<String>, value: AttrValue) {
        self.inner.insert(key.into(), value);
    }

    pub fn get(&self, key: &str) -> Option<&AttrValue> {
        self.inner.get(key)
    }

    /// 按类型闭包抽取匹配属性；类型不符或缺失返回 `None`。
    fn pick<'a, T>(&'a self, key: &str, f: fn(&'a AttrValue) -> Option<T>) -> Option<T> {
        self.get(key).and_then(f)
    }

    pub fn i64(&self, key: &str) -> Option<i64> {
        self.pick(key, |v| match v {
            AttrValue::I64(x) => Some(*x),
            _ => None,
        })
    }

    pub fn f32(&self, key: &str) -> Option<f32> {
        self.pick(key, |v| match v {
            AttrValue::F32(x) => Some(*x),
            _ => None,
        })
    }

    pub fn bool(&self, key: &str) -> Option<bool> {
        self.pick(key, |v| match v {
            AttrValue::Bool(x) => Some(*x),
            _ => None,
        })
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.pick(key, |v| match v {
            AttrValue::Str(x) => Some(x.as_str()),
            _ => None,
        })
    }

    pub fn shape(&self, key: &str) -> Option<&[usize]> {
        self.pick(key, |v| match v {
            AttrValue::Shape(x) => Some(x.as_slice()),
            _ => None,
        })
    }
}

/// 算子签名：输入 / 输出形状引用 + 属性。
#[derive(Clone, Debug)]
pub struct OpDef {
    pub kind: OpKind,
    pub name: String,
    pub inputs: Vec<Shape>,
    pub outputs: Vec<Shape>,
    pub attrs: AttrMap,
}

impl OpDef {
    pub fn new(kind: OpKind, name: impl Into<String>) -> Self {
        Self {
            kind,
            name: name.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            attrs: AttrMap::default(),
        }
    }
}

/// 局部反向函数契约：与前向算子同族。
///
/// 前向内核可经 `Operator::adjoint` 挂出自身的 adjoint；反向图按拓扑逆序调用
/// [`apply`](Self::apply)。前向 / 反向共用同一份算子族标识与精度上下文，避免两套
/// 互不关联的算子抽象。
pub trait Adjoint: Send + Sync {
    /// adjoint 名（日志 / 图对账锚点）。
    fn name(&self) -> &str;

    /// `grad_out`：本节点各输出的上游梯度；`saved`：前向保存的输入 / 中间量。
    /// 返回对各输入的梯度（顺序与节点入边一致）。
    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>>;
}

/// 编译期单态算子：绑定后端 `B` 与元素精度 `E`。
///
/// 泛型核心不进 vtable；注册到 dyn [`Operator`] 注册表前，由擦除适配器把
/// `B::Tensor<E>` 转成 [`TensorView`]，在装配单态边界恢复类型。这样既保住编译期
/// 后端 / 精度检查，又不破坏注册表的对象安全。
pub trait KernelOp<B: Backend, E: Scalar>: Send + Sync {
    /// 算子定义（族、名、形状约束、属性）。
    fn def(&self) -> &OpDef;

    /// 单态前向：输入输出都是后端关联张量。
    fn forward(&self, backend: &B, inputs: &[B::Tensor<E>]) -> Result<Vec<B::Tensor<E>>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(attr_map_typed_accessors, [] {
        let mut attrs = AttrMap::default();
        attrs.set("heads", AttrValue::I64(8));
        attrs.set("eps", AttrValue::F32(1e-5));
        attrs.set("bias", AttrValue::Bool(true));
        attrs.set("activation", AttrValue::Str("silu".into()));
        attrs.set("shape", AttrValue::Shape(vec![2, 3]));

        assert_eq!(attrs.i64("heads"), Some(8));
        assert_eq!(attrs.f32("eps"), Some(1e-5));
        assert_eq!(attrs.bool("bias"), Some(true));
        assert_eq!(attrs.str("activation"), Some("silu"));
        assert_eq!(attrs.shape("shape"), Some(&[2, 3][..]));

        // 类型不符或缺失返回 None。
        assert!(attrs.bool("heads").is_none());
        assert!(attrs.str("missing").is_none());
        assert!(attrs.shape("activation").is_none());
    });
}
