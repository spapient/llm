//! 算子定义与内核原语。
//!
//! [`OpKind`] 是算子族枚举；[`AttrMap`] 保存标量 / 结构属性；[`OpDef`] 写输入输出
//! 形状约束与属性，供 dispatch / 图校验使用。单态编译期核心是 [`KernelOp`]，局部
//! 反向规则是 [`Adjoint`]；擦除态 dyn vtable 契约见 [`crate::api::Operator`]。

use crate::shape::Shape;
use crate::std::error::Result;
use crate::std::scalar::Scalar;
use crate::std::toml::{Table, Value};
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
    /// 上限截断：`out = min(x, cap)`，`cap` 为标量或同形张量（广播）。对应 Mamba-3
    /// `A = clamp_max(-heavy_tail(dd_A), -A_floor)` 的阈值截断。
    ClampMax,
    // 归一化 / 激活
    RmsNorm,
    LayerNorm,
    Softmax,
    Silu,
    Gelu,
    Softplus,
    HeavyTail,
    Sigmoid,
    // 注意力 / 位置
    Attention,
    RoPE,
    Embedding,
    // 序列状态模型（Mamba 族）
    Conv1dCausal,
    SsmScan,
    /// Mamba-3 MIMO 梯形三项状态扫描（单 token 步进）：输入 `[state, x, xproj, b, b_prev,
    /// x_prev, c, a, dt, trap, d]`；`state [N,H,S]`、`x/x_prev [N,H]`、`xproj [R,N,H]`、
    /// `b/b_prev/c [R,N,S]`、`a/dt/trap/d [N]`。输出 `new_state [N,H,S]` 与未压缩门控的
    /// `out_r [R,N,H]`；z 门控（SiLU）与秩压缩（`mimo_o`）交由既有算子编排。
    MimoScan,
    /// 沿指定轴按偏移段切分：输入 `[x, bounds]`，`bounds = [axis, lo, hi]`（i32），
    /// 输出 `[lo, hi)` 段的连续物化副本。
    Split,
    /// MIMO 秩投影：输入 `[x, weight]`。`x` 为 3 维 `[L,H,P]` 时按秩展开（外积乘）到
    /// `[L,R,H,P]`；`x` 为 4 维 `[L,R,H,P]` 时沿秩维 `R` 乘加压缩回 `[L,H,P]`。
    /// 权重 `weight [H,R,P]` 对应 `mimo_x / mimo_z / mimo_o`。
    MimoRankProj,
    /// MIMO 门控压缩组合（单 token 步进，对齐上游非 outproj_norm fused 路径）：输入
    /// `[out_r, z, zproj, oproj]`；`out_r [R,N,H]` 为扫描未门控输出，`z [N,H]`，
    /// `zproj [R,N,H]`（`mimo_z`），`oproj [R,N,H]`（`mimo_o`）。
    /// `z_r = z·zproj` → `gate = silu(z_r)` → `gated = out_r·gate` →
    /// `out[n,h] = Σ_r gated[r,n,h]·oproj[r,n,h]`，输出 `[N,H]`。
    MimoGate,
    /// 两端点线性混合（Mamba-3 trapezoidal 双端点）：输入 `[trap, cur, prev]`，
    /// `out = trap·cur + (1−trap)·prev`；三输入按尾部维度广播对齐。`trap ∈ [0,1]`。
    TrapMix,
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

crate::open_enum!(OpKind, String, Custom;
    Matmul => "matmul",
    Gemv => "gemv",
    Add => "add",
    Sub => "sub",
    Mul => "mul",
    Scale => "scale",
    Sqrt => "sqrt",
    Recip => "recip",
    Maximum => "maximum",
    ClampMax => "clamp_max",
    RmsNorm => "rms_norm",
    LayerNorm => "layer_norm",
    Softmax => "softmax",
    Silu => "silu",
    Gelu => "gelu",
    Softplus => "softplus",
    HeavyTail => "heavy_tail",
    Sigmoid => "sigmoid",
    Attention => "attention",
    RoPE => "rope",
    Embedding => "embedding",
    Conv1dCausal => "conv1d_causal",
    SsmScan => "ssm_scan",
    MimoScan => "mimo_scan",
    Split => "split",
    MimoRankProj => "mimo_rank_proj",
    MimoGate => "mimo_gate",
    TrapMix => "trap_mix",
    Gate => "gate",
    RouteTopK => "route_topk",
    Quantize => "quantize",
    Dequantize => "dequantize",
    AllReduce => "all_reduce",
    AllGather => "all_gather",
    ReduceScatter => "reduce_scatter",
    Broadcast => "broadcast"
);

/// 派发错误算子标签：族规范名 + 可选按名实例；统一标签口径，不再混用变体 Debug 名与裸字符串。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpLabel {
    kind: Option<OpKind>,
    name: Option<Box<str>>,
}

impl OpLabel {
    /// 仅族标签。
    pub fn kind_only(kind: OpKind) -> Self {
        Self {
            kind: Some(kind),
            name: None,
        }
    }

    /// 族 + 按名实例标签。
    pub fn named(kind: OpKind, name: impl Into<Box<str>>) -> Self {
        Self {
            kind: Some(kind),
            name: Some(name.into()),
        }
    }

    /// 仅按名实例标签（配置算子路径无族键时）。
    pub fn name_only(name: impl Into<Box<str>>) -> Self {
        Self {
            kind: None,
            name: Some(name.into()),
        }
    }
}

impl std::fmt::Display for OpLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (&self.kind, &self.name) {
            (Some(kind), Some(name)) => write!(f, "{}:{name}", kind.as_str()),
            (Some(kind), None) => f.write_str(&kind.as_str()),
            (None, Some(name)) => f.write_str(name),
            (None, None) => f.write_str("kernel"),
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

impl AttrValue {
    /// TOML 节点 → 属性值；表 / 日期节点无属性语义，回 `None`。整型数组收束为形状画像。
    pub(crate) fn from_toml(value: &Value) -> Option<Self> {
        match value {
            Value::Integer(v) => Some(AttrValue::I64(*v)),
            Value::Float(v) => Some(AttrValue::F32(*v as f32)),
            Value::Boolean(v) => Some(AttrValue::Bool(*v)),
            Value::String(v) => Some(AttrValue::Str(v.clone())),
            Value::Array(arr) => Some(AttrValue::Shape(
                arr.iter()
                    .filter_map(Value::as_integer)
                    .filter_map(|v| usize::try_from(v).ok())
                    .collect(),
            )),
            Value::Table(_) | Value::Datetime(_) => None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttrMap {
    inner: HashMap<String, AttrValue>,
}

impl AttrMap {
    /// 从档案属性表装配；不可解析节点（表 / 日期）跳过。缺省返回空表。
    pub(crate) fn from_toml(table: Option<&Table>) -> Self {
        let mut attrs = Self::default();
        let Some(table) = table else {
            return attrs;
        };
        for (key, value) in table {
            if let Some(attr) = AttrValue::from_toml(value) {
                attrs.set(key.clone(), attr);
            }
        }
        attrs
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// 按 key 升序无关的只读遍历；展示层自行排序以稳定输出。
    pub fn entries(&self) -> impl Iterator<Item = (&String, &AttrValue)> {
        self.inner.iter()
    }

    pub fn set(&mut self, key: impl Into<String>, value: AttrValue) {
        self.inner.insert(key.into(), value);
    }

    /// 用族默认表回填缺失键：条目同键优先，默认表仅补条目未登记的属性（对标档案 overlay
    /// 同键覆盖、新条目并入口径）。
    pub fn merge_defaults(&mut self, defaults: &AttrMap) {
        for (key, value) in defaults.entries() {
            self.inner.entry(key.clone()).or_insert(value.clone());
        }
    }

    fn get(&self, key: &str) -> Option<&AttrValue> {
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
/// 前向内核可经 [`crate::api::Operator::adjoint`] 挂出自身的 adjoint；反向图按
/// 拓扑逆序调用 [`apply`](Self::apply)。前向 / 反向共用同一份算子族标识与精度上下文，
/// 避免两套互不关联的算子抽象。
pub trait Adjoint: Send + Sync {
    /// adjoint 名（日志 / 图对账锚点）。
    fn name(&self) -> &str;

    /// `grad_out`：本节点各输出的上游梯度；`saved`：前向保存的输入 / 中间量。
    /// 返回对各输入的梯度（顺序与节点入边一致）。
    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>>;
}

/// 编译期单态算子：绑定后端 `B` 与元素精度 `E`。
///
/// 泛型核心不进 vtable；注册到擦除态 [`crate::api::Operator`] 注册表前，由擦除
/// 适配器把 `B::Tensor<E>` 转成 [`TensorView`]，在装配单态边界恢复类型。这样既保住
/// 编译期后端 / 精度检查，又不破坏注册表的对象安全。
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

    crate::rstest!(op_kind_name_roundtrip, [] {
        for kind in [
            OpKind::Matmul,
            OpKind::Gemv,
            OpKind::Add,
            OpKind::Sub,
            OpKind::Mul,
            OpKind::Scale,
            OpKind::Sqrt,
            OpKind::Recip,
            OpKind::Maximum,
            OpKind::RmsNorm,
            OpKind::LayerNorm,
            OpKind::Softmax,
            OpKind::Silu,
            OpKind::Gelu,
            OpKind::Attention,
            OpKind::RoPE,
            OpKind::Embedding,
            OpKind::Conv1dCausal,
            OpKind::SsmScan,
            OpKind::MimoScan,
            OpKind::MimoRankProj,
            OpKind::MimoGate,
            OpKind::Gate,
            OpKind::RouteTopK,
            OpKind::Quantize,
            OpKind::Dequantize,
            OpKind::AllReduce,
            OpKind::AllGather,
            OpKind::ReduceScatter,
            OpKind::Broadcast,
        ] {
            assert_eq!(OpKind::from_name(&kind.as_str()), kind);
        }
        // 未命中内置族回退 Custom，不拒绝拼写漂移。
        assert_eq!(
            OpKind::from_name("my_custom"),
            OpKind::Custom("my_custom".into())
        );
    });

    crate::rstest!(op_label_display_variants, [] {
        assert_eq!(OpLabel::kind_only(OpKind::Matmul).to_string(), "matmul");
        assert_eq!(
            OpLabel::named(OpKind::Add, "bias").to_string(),
            "add:bias"
        );
        assert_eq!(OpLabel::name_only("custom").to_string(), "custom");
    });

    crate::rstest!(attr_map_overwrite_and_empty, [] {
        let mut attrs = AttrMap::default();
        assert!(attrs.is_empty());
        attrs.set("heads", AttrValue::I64(8));
        attrs.set("heads", AttrValue::I64(16));
        assert_eq!(attrs.i64("heads"), Some(16));
        assert!(!attrs.is_empty());
    });
}
