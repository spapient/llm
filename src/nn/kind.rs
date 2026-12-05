//! 层族标识：稳定层进封闭单元变体，实验层 / 第三方层走 [`LayerKind::Custom`] 开放名。
//!
//! 对标 [`OpKind`](crate::prof::operator::OpKind)：名表双向同源，档案 / 日志 / 注册表键
//! 统一用规范蛇形名；新增稳定层族只在枚举与两张名表同步一行。

/// 层族：内置十四族（基础九族 + SSM/MIMO 五族）+ 开放自定义名。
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
    /// Mamba-3 MIMO mixer 装配实例：持 `dt_bias/D/B_bias/C_bias/mimo_x/mimo_z/mimo_o/
    /// B_norm.weight/C_norm.weight` 九槽与几何 attrs；构造期形状对账。序列递归状态通道
    /// 未接，前向返回未接状态（见台账 §28.6）。
    MimoMixer,
    MambaBlock,
    /// Mamba-3 MIMO block 容器：持 `in_proj / mixer(MimoMixer) / out_proj` 与八段列切区间
    /// `[z, x, B, C, dd_dt, dd_A, trap, angles]`；构造期连续 / 非负对账。序列递归状态通道
    /// 未接，前向返回未接状态（见台账 §28.6）。旧 SISO 五段 `MambaBlock` 族保持独立。
    MimoBlock,
    MambaLayer,
    /// 因果一维卷积层：`x [L, Cin] × w [Cout, Cin, K] (+ bias) → [L, Cout]`，左零 pad。
    Conv1d,
    /// 丢弃层：推理恒等；训练 mask 语义（按 `p` 置零并 1/(1-p) 缩放）待 RNG 上下文接线。
    Dropout,
    /// 独立 RoPE 层：五槽 `[q, k, angle_state, angle_proj, dt]` → `[q', k', angle_new]`。
    Rope,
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
    Conv1d => "conv1d",
    Dropout => "dropout",
    Rope => "rope",
    Sequential => "sequential",
    Residual => "residual",
    MambaMixer => "mamba_mixer",
    MimoMixer => "mimo_mixer",
    MambaBlock => "mamba_block",
    MimoBlock => "mimo_block",
    MambaLayer => "mamba_layer"
);

#[cfg(test)]
mod tests {
    use super::*;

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
            LayerKind::MimoMixer,
            LayerKind::MambaBlock,
            LayerKind::MimoBlock,
            LayerKind::MambaLayer,
        ] {
            assert_eq!(LayerKind::from_name(&kind.as_str()), kind);
        }
        assert_eq!(
            LayerKind::from_name("my_custom"),
            LayerKind::Custom("my_custom".into())
        );
    });
}
