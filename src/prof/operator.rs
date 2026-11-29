//! 算子定义与内核原语。
//!
//! `OpKind` 是算子族枚举；`Operator` 是可执行契约（forward）；
//! 属性以 `AttrMap` 保存，形状约束写在 `OpDef` 里供 dispatch / 图校验使用。

use crate::pipeline::context::Context;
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
    Mul,
    Scale,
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
            OpKind::Mul => "mul".into(),
            OpKind::Scale => "scale".into(),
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

    /// 从名字解析内置族；未命中返回 `OpKind::Custom(name)`。
    pub fn from_name(name: &str) -> Self {
        match name {
            "matmul" => OpKind::Matmul,
            "gemv" => OpKind::Gemv,
            "add" => OpKind::Add,
            "mul" => OpKind::Mul,
            "scale" => OpKind::Scale,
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
            other => OpKind::Custom(other.to_string()),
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

    pub fn i64(&self, key: &str) -> Option<i64> {
        match self.get(key) {
            Some(AttrValue::I64(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn f32(&self, key: &str) -> Option<f32> {
        match self.get(key) {
            Some(AttrValue::F32(v)) => Some(*v),
            _ => None,
        }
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

/// 可执行算子契约。内核实现位于各 framework 适配或 tile DSL lowering 产物。
pub trait Operator: Send + Sync {
    fn def(&self) -> &OpDef;

    fn kind(&self) -> OpKind {
        self.def().kind.clone()
    }

    /// 算子唯一名（默认取定义名；自定义算子与配置名对齐）。
    fn op_name(&self) -> String {
        self.def().name.clone()
    }

    /// 在给定上下文中执行；输入输出均为视图句柄。
    fn forward(&self, ctx: &Context, inputs: &[TensorView]) -> Result<Vec<TensorView>>;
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

/// 声明式算子描述：配置层登记的签名与约束，不绑定具体内核实现。
#[derive(Clone, Debug)]
pub struct OperatorDescriptor {
    pub name: String,
    pub kind: OpKind,
    pub inputs: Vec<Shape>,
    pub outputs: Vec<Shape>,
    pub attrs: AttrMap,
}
