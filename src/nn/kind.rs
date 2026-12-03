//! 层族标识：稳定层进封闭单元变体，实验层 / 第三方层走 [`LayerKind::Custom`] 开放名。
//!
//! 对标 [`OpKind`](crate::prof::operator::OpKind)：名表双向同源，档案 / 日志 / 注册表键
//! 统一用规范蛇形名；新增稳定层族只在枚举与两张名表同步一行。

/// 层族：内置九族 + 开放自定义名。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LayerKind {
    Linear,
    Embedding,
    RmsNorm,
    LayerNorm,
    Softmax,
    Gelu,
    GatedMlp,
    Sequential,
    Residual,
    MambaMixer,
    MambaBlock,
    MambaLayer,
    /// 配置声明的自定义层（名字唯一标识，进按名注册表）。
    Custom(Box<str>),
}

crate::open_enum!(LayerKind, Box<str>, Custom;
    Linear => "linear",
    Embedding => "embedding",
    RmsNorm => "rms_norm",
    LayerNorm => "layer_norm",
    Softmax => "softmax",
    Gelu => "gelu",
    GatedMlp => "gated_mlp",
    Sequential => "sequential",
    Residual => "residual",
    MambaMixer => "mamba_mixer",
    MambaBlock => "mamba_block",
    MambaLayer => "mamba_layer"
);
