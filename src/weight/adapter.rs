//! 导入期张量适配链：按条目名命中闭集算子，对视图施加几何 / 精度变换。
//!
//! 规则为编译期闭集：[`AdapterOp::Transpose`] 纯视图交换两轴（形状 / 步长，不复制
//! 字节），[`AdapterOp::Cast`] 逐元素解码后按目标精度重编码产出连续新视图。配置只在导入期
//! 内存生效，不进容器线序；与 [`crate::weight::naming`] 的路径过滤 / 改名正交，可前后套用。

use crate::dtype::DType;
use crate::std::error::Result;
use crate::tensor::TensorView;
use crate::weight::{validate_name, WeightBag, WeightEntry};

/// 适配算子闭集：每个变体自带视图出口，新增算子只扩枚举，不改应用回路。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterOp {
    /// 交换两轴的视图元数据（形状 / 步长），字节仍共享同一份存储。
    Transpose { axis_a: usize, axis_b: usize },
    /// 主机侧精度重排：逐元素解码后按目标精度重新编码，产出连续新视图。
    Cast { dtype: DType },
}

impl AdapterOp {
    /// 对视图施加算子；几何 / 轴越界 / 精度不支持错误由视图端口给出类别。
    pub(crate) fn apply(&self, view: &TensorView) -> Result<TensorView> {
        match self {
            Self::Transpose { axis_a, axis_b } => view.transpose(*axis_a, *axis_b),
            Self::Cast { dtype } => view.cast(*dtype),
        }
    }
}

/// 适配规则：精确命中一条条目名，施加一个算子。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterRule {
    target: String,
    op: AdapterOp,
}

impl AdapterRule {
    /// 精确条目名 + 算子；目标名非法透传 [`validate_name`] 校验错误。
    pub fn exact(target: &str, op: AdapterOp) -> Result<Self> {
        validate_name(target)?;
        Ok(Self {
            target: target.to_string(),
            op,
        })
    }

    /// 规则命中的条目名。
    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }

    /// 规则携带的算子。
    #[must_use]
    pub fn op(&self) -> AdapterOp {
        self.op
    }
}

/// 适配配置：规则表按顺序首中生效。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdapterConfig {
    rules: Vec<AdapterRule>,
}

impl AdapterConfig {
    /// 装配适配配置。
    #[must_use]
    pub fn new(rules: Vec<AdapterRule>) -> Self {
        Self { rules }
    }

    /// 规则切片。
    #[must_use]
    pub fn rules(&self) -> &[AdapterRule] {
        &self.rules
    }

    /// 对权重包套用适配链：命中规则的条目替换为算子输出视图，未命中条目原样保留；
    /// 量化 / 分片元信息不随视图变换改写。
    ///
    /// # Errors
    /// 算子轴越界或目标名拼接击穿校验时返回 [`FrameError`]。
    pub fn apply(&self, bag: &WeightBag) -> Result<WeightBag> {
        let mut out = WeightBag::empty_like(bag);
        for (name, entry) in bag.entries() {
            let mut applied: WeightEntry = entry.clone();
            if let Some(rule) = self
                .rules
                .iter()
                .find(|rule| rule.target.as_str() == name.as_str())
            {
                let op = rule.op;
                let defer_cast =
                    matches!(op, AdapterOp::Cast { .. }) && applied.tensor.storage().is_lazy();
                if defer_cast {
                    // Lazy 条目未物化，cast 需主机字节解码重编码：登记待决，命中物化后再重放。
                    applied.pending = Some(op);
                } else {
                    applied.tensor = op.apply(&applied.tensor)?;
                }
            }
            out.insert(name.clone(), applied)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;
    use crate::weight::{FormatKind, WeightBag, WeightEntry};

    fn bag() -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w.q",
            WeightEntry::new(fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        )
        .expect("q");
        bag.insert(
            "w.k",
            WeightEntry::new(fixture_f32(&[2, 3], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0])),
        )
        .expect("k");
        bag
    }

    crate::rstest!(adapter_transposes_matched_entry_only, [] {
        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Transpose {
                axis_a: 0,
                axis_b: 1,
            },
        )
        .expect("rule")];
        let config = AdapterConfig::new(rules);
        let out = config.apply(&bag()).expect("apply");

        let q = out.get("w.q").expect("q");
        assert_eq!(q.tensor.shape().dims(), &[3, 2]);
        assert_eq!(q.tensor.strides().as_slice(), &[1, 3]);
        assert!(!q.tensor.is_contiguous());

        let k = out.get("w.k").expect("k");
        assert_eq!(k.tensor.shape().dims(), &[2, 3]);
        assert!(k.tensor.is_contiguous());
    });

    crate::rstest!(adapter_invalid_target_name_rejected, [] {
        assert!(AdapterRule::exact("bad-dash", AdapterOp::Transpose { axis_a: 0, axis_b: 1 }).is_err());
    });

    crate::rstest!(adapter_axis_overflow_propagates, [] {
        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Transpose {
                axis_a: 2,
                axis_b: 0,
            },
        )
        .expect("rule")];
        let config = AdapterConfig::new(rules);
        assert!(config.apply(&bag()).is_err());
    });

    crate::rstest!(adapter_cast_recasts_matched_entry, [] {
        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Cast {
                dtype: DType::I32,
            },
        )
        .expect("rule")];
        let config = AdapterConfig::new(rules);
        let out = config.apply(&bag()).expect("apply");
        assert_eq!(out.get("w.q").expect("q").tensor.dtype(), DType::I32);
        assert_eq!(out.get("w.k").expect("k").tensor.dtype(), DType::F32);
    });

    fn lazy_f32_entry(shape: &[usize], bytes: Vec<u8>) -> WeightEntry {
        use std::sync::Arc;
        let len = bytes.len();
        let source = Arc::new(crate::storage::LazyOwned::new(bytes));
        let storage = crate::storage::Storage::from_lazy(
            source,
            0,
            len,
            DType::F32,
            crate::device::DeviceId::cpu(),
            None,
        )
        .expect("lazy");
        let view = TensorView::contiguous(storage, crate::shape::Shape::new(shape)).expect("view");
        WeightEntry::new(view)
    }

    crate::rstest!(adapter_cast_defers_on_lazy_then_replays_on_materialize, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("w.q", lazy_f32_entry(&[2], vec![0u8; 8]))
            .expect("q");
        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Cast {
                dtype: DType::I32,
            },
        )
        .expect("rule")];
        let mut out = AdapterConfig::new(rules).apply(&bag).expect("apply");

        let q = out.get("w.q").expect("q");
        assert!(q.tensor.storage().is_lazy(), "装配期不物化");
        assert_eq!(q.tensor.dtype(), DType::F32, "装配期不转精度");
        assert!(q.pending.is_some(), "cast 登记待决");

        out.materialized("w.q").expect("materialize");
        let q = out.get("w.q").expect("q");
        assert_eq!(q.tensor.dtype(), DType::I32, "物化后重放 cast");
        assert!(q.pending.is_none());
    });

    crate::rstest!(adapter_transpose_applies_to_lazy_immediately, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("w.q", lazy_f32_entry(&[2, 3], vec![0u8; 24]))
            .expect("q");
        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Transpose {
                axis_a: 0,
                axis_b: 1,
            },
        )
        .expect("rule")];
        let out = AdapterConfig::new(rules).apply(&bag).expect("apply");
        let q = out.get("w.q").expect("q");
        assert!(q.tensor.storage().is_lazy(), "transpose 不触发物化");
        assert_eq!(q.tensor.shape().dims(), &[3, 2]);
    });
}
