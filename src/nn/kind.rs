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
    /// 配置声明的自定义层（名字唯一标识，进按名注册表）。
    Custom(Box<str>),
}

impl LayerKind {
    /// 规范蛇形名；自定义层直接用配置名。
    pub fn as_str(&self) -> String {
        match self {
            Self::Linear => "linear".into(),
            Self::Embedding => "embedding".into(),
            Self::RmsNorm => "rms_norm".into(),
            Self::LayerNorm => "layer_norm".into(),
            Self::Softmax => "softmax".into(),
            Self::Gelu => "gelu".into(),
            Self::GatedMlp => "gated_mlp".into(),
            Self::Sequential => "sequential".into(),
            Self::Residual => "residual".into(),
            Self::Custom(name) => name.to_string(),
        }
    }

    /// 从规范名解析；未命中内置族即保留原拼写为 [`Self::Custom`]，不在此拒绝拼写漂移
    /// （档案校验在装配层按白名单拦截）。
    pub fn from_name(name: &str) -> Self {
        match name.trim() {
            "linear" => Self::Linear,
            "embedding" => Self::Embedding,
            "rms_norm" => Self::RmsNorm,
            "layer_norm" => Self::LayerNorm,
            "softmax" => Self::Softmax,
            "gelu" => Self::Gelu,
            "gated_mlp" => Self::GatedMlp,
            "sequential" => Self::Sequential,
            "residual" => Self::Residual,
            other => Self::Custom(Box::from(other)),
        }
    }
}
