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
    /// 沿单轴取 `[start, end)` 连续区间的子视图；纯视图元数据（形状 / 步长 / 偏移），
    /// 字节仍共享同一份存储，不触发物化。用于宽矩阵按列切分（如 fused gate+up 权重）。
    Slice {
        axis: usize,
        start: usize,
        end: usize,
    },
}

impl AdapterOp {
    /// 对视图施加算子；几何 / 轴越界 / 精度不支持错误由视图端口给出类别。
    pub(crate) fn apply(&self, view: &TensorView) -> Result<TensorView> {
        match self {
            Self::Transpose { axis_a, axis_b } => view.transpose(*axis_a, *axis_b),
            Self::Cast { dtype } => view.cast(*dtype),
            Self::Slice { axis, start, end } => view.slice(*axis, *start, *end),
        }
    }
}

/// 适配规则命中口径：精确名相等、后代前缀匹配或中段段名匹配。
///
/// 段级 / 前缀命中用于一条规则覆盖整模型的同族权重（如所有层的 `in_proj`），
/// 避免逐层号手写规则；精确相等保持既有一进一出回路。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterMatch {
    /// 条目名与锚点完全相等。
    Exact(String),
    /// 条目名为锚点后代（含锚点自身）。
    Prefix(String),
    /// 条目名中存在与锚点相等的段（段边界匹配，不误伤子串）。
    Segment(String),
}

impl AdapterMatch {
    /// 规则是否命中给定条目名。
    #[must_use]
    fn matches(&self, name: &str) -> bool {
        match self {
            Self::Exact(anchor) => name == anchor.as_str(),
            Self::Prefix(prefix) => {
                name == prefix.as_str() || name.starts_with(&format!("{prefix}."))
            }
            Self::Segment(segment) => name.split('.').any(|part| part == segment.as_str()),
        }
    }

    /// 展示用锚点名（规则表 / 错误信息回写）。
    #[must_use]
    fn anchor(&self) -> &str {
        match self {
            Self::Exact(name) | Self::Prefix(name) | Self::Segment(name) => name,
        }
    }
}

/// 规则输出名口径：静态绝对条目名，或保留源路径前缀、把末段替换为指定段。
///
/// 跨层族一对多拆分（如 `fc1` 切成 `up / gate`）用 [`OutputName::ReplaceLast`]，
/// 源条目所在层号 / 父路径原样保留，只替换末段，避免逐层号手写静态输出名。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputName {
    /// 输出落到给定绝对条目名。
    Static(String),
    /// 保留源条目名（原地一进一出）。
    Source,
    /// 保留源路径其余段，把命中锚点段替换为给定段名。
    ReplaceAnchor(String),
}

impl OutputName {
    /// 展示用段名 / 静态名（规则表 / 错误信息回写）。
    #[must_use]
    fn display(&self) -> &str {
        match self {
            Self::Static(name) | Self::ReplaceAnchor(name) => name,
            Self::Source => "<source>",
        }
    }
}

/// 适配规则：命中 [`Self::r#match`] 的条目按 [`Self::ops`] 顺序折叠，写出到
/// [`Self::output`] 条目名。`output == source` 为原地一进一出；多条规则命中同一源条目
/// 即一对多拆分（如 fused `fc1` 宽矩阵切成 `gate` / `up` 两条）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterRule {
    r#match: AdapterMatch,
    output: OutputName,
    ops: Vec<AdapterOp>,
}

impl AdapterRule {
    /// 原地单算子规则：精确命中源名，输出名 = 源名；兼容既有一进一出回路。
    pub fn exact(source: &str, op: AdapterOp) -> Result<Self> {
        Self::with_ops(source, source, vec![op])
    }

    /// 通用规则：精确命中源名 → 静态输出名 → 按序算子链；源名 / 输出名均经 [`validate_name`] 校验。
    pub fn with_ops(source: &str, output: &str, ops: Vec<AdapterOp>) -> Result<Self> {
        Self::with_output(
            AdapterMatch::Exact(source.to_string()),
            OutputName::Static(output.to_string()),
            ops,
        )
    }

    /// 段级命中规则：命中段名的同族条目 → 静态输出名 → 算子链；输出名经 [`validate_name`] 校验。
    pub fn segment(segment: &str, output: &str, ops: Vec<AdapterOp>) -> Result<Self> {
        validate_name(segment)?;
        Self::with_output(
            AdapterMatch::Segment(segment.to_string()),
            OutputName::Static(output.to_string()),
            ops,
        )
    }

    /// 段级原地规则：命中段名同族条目，保留源路径前缀原地套算子链。
    pub fn segment_inplace(segment: &str, ops: Vec<AdapterOp>) -> Result<Self> {
        validate_name(segment)?;
        Self::with_output(
            AdapterMatch::Segment(segment.to_string()),
            OutputName::Source,
            ops,
        )
    }

    /// 前缀命中规则：命中前缀后代的同族条目 → 静态输出名 → 算子链；输出名经 [`validate_name`] 校验。
    pub fn prefix(prefix: &str, output: &str, ops: Vec<AdapterOp>) -> Result<Self> {
        validate_name(prefix)?;
        Self::with_output(
            AdapterMatch::Prefix(prefix.to_string()),
            OutputName::Static(output.to_string()),
            ops,
        )
    }

    /// 段级命中 + 锚点段替换输出：命中段名同族条目，把命中锚点段替换为 `anchor`，
    /// 保留其余路径段；用于跨层族一对多拆分（`fc1` 段 → `up` / `gate`，保留 `weight` 末段）。
    pub fn segment_replace_anchor(
        segment: &str,
        anchor: &str,
        ops: Vec<AdapterOp>,
    ) -> Result<Self> {
        validate_name(segment)?;
        validate_name(anchor)?;
        Self::with_output(
            AdapterMatch::Segment(segment.to_string()),
            OutputName::ReplaceAnchor(anchor.to_string()),
            ops,
        )
    }

    /// 通用构造：命中口径 / 输出名口径 / 算子链；输出段名校验透传 [`validate_name`]。
    fn with_output(r#match: AdapterMatch, output: OutputName, ops: Vec<AdapterOp>) -> Result<Self> {
        match &output {
            OutputName::Static(name) | OutputName::ReplaceAnchor(name) => validate_name(name)?,
            OutputName::Source => {}
        }
        Ok(Self {
            r#match,
            output,
            ops,
        })
    }

    /// 按源条目名派生目标条目名：静态名 / 原地 / 锚点段替换。
    fn target_name(&self, source: &str) -> String {
        match &self.output {
            OutputName::Static(name) => name.clone(),
            OutputName::Source => source.to_string(),
            OutputName::ReplaceAnchor(anchor) => {
                let match_anchor = self.r#match.anchor();
                source
                    .split('.')
                    .map(|part| {
                        if part == match_anchor {
                            anchor.as_str()
                        } else {
                            part
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(".")
            }
        }
    }

    /// 命中的源条目锚点名（展示用）。
    #[must_use]
    pub fn source(&self) -> &str {
        self.r#match.anchor()
    }

    /// 写出条目名口径（展示用）。
    #[must_use]
    pub fn output(&self) -> &str {
        self.output.display()
    }

    /// 按序折叠的算子链。
    #[must_use]
    pub fn ops(&self) -> &[AdapterOp] {
        &self.ops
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

    /// 对权重包套用适配链：命中规则的条目按算子链折叠后写到规则输出名，未命中条目原样保留；
    /// 多条规则命中同一源条目即一对多拆分，源原名不再回写。量化 / 分片元信息不随视图变换改写。
    ///
    /// # Errors
    /// 算子轴越界、目标名拼接击穿校验或链中算子失败时返回 [`FrameError`]。
    pub fn apply(&self, bag: &WeightBag) -> Result<WeightBag> {
        let mut out = WeightBag::empty_like(bag);
        for (name, entry) in bag.entries() {
            let matched: Vec<&AdapterRule> = self
                .rules
                .iter()
                .filter(|rule| rule.r#match.matches(name))
                .collect();
            if matched.is_empty() {
                out.insert(name.clone(), entry.clone())?;
                continue;
            }
            for rule in matched {
                let mut applied = entry.clone();
                fold_ops(&mut applied, rule.ops())?;
                let target = rule.target_name(name);
                out.insert(target, applied)?;
            }
        }
        Ok(out)
    }
}

/// 按序折叠算子链：立即算子（转置 / 切片）直接套视图；惰性条目上的 `Cast` 登记待决，
/// 物化后再重放。链中至多一个尾部惰性 `Cast`，多个惰性 `Cast` 后者覆盖前者（边界见台账）。
fn fold_ops(applied: &mut WeightEntry, ops: &[AdapterOp]) -> Result<()> {
    for &op in ops {
        let defer_cast = matches!(op, AdapterOp::Cast { .. }) && applied.tensor.storage().is_lazy();
        if defer_cast {
            // Lazy 条目未物化，cast 需主机字节解码重编码：登记待决，命中物化后再重放。
            applied.pending = Some(op);
        } else {
            applied.tensor = op.apply(&applied.tensor)?;
        }
    }
    Ok(())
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

    crate::rstest!(adapter_slice_takes_axis_interval, [] {
        // q [2,3] 步长 [3,1]；沿 axis=1 取 [1,3) 列区间 → [2,2]，偏移推进 start×stride=1。
        // 元素寻址由 `TensorView::slice` 既有物化夹具覆盖，此处只对账视图元数据。
        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Slice {
                axis: 1,
                start: 1,
                end: 3,
            },
        )
        .expect("rule")];
        let config = AdapterConfig::new(rules);
        let out = config.apply(&bag()).expect("apply");
        let q = out.get("w.q").expect("q");
        assert_eq!(q.tensor.shape().dims(), &[2, 2]);
        assert_eq!(q.tensor.strides().as_slice(), &[3, 1]);
        assert_eq!(q.tensor.elem_offset(), 1);

        let k = out.get("w.k").expect("k");
        assert_eq!(k.tensor.shape().dims(), &[2, 3]);
    });

    crate::rstest!(adapter_slice_out_of_range_propagates, [] {
        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Slice {
                axis: 1,
                start: 0,
                end: 5,
            },
        )
        .expect("rule")];
        let config = AdapterConfig::new(rules);
        assert!(config.apply(&bag()).is_err());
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
            crate::identity::DeviceId::cpu(),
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

    crate::rstest!(adapter_split_one_source_into_two_outputs, [] {
        // fc1 宽矩阵 [2,4] 沿 out 轴切成 up（前半）/ gate（后半）两条目标条目；源原名不再回写。
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w.fc1",
            WeightEntry::new(fixture_f32(&[2, 4], &[0.0; 8])),
        )
        .expect("fc1");
        let rules = vec![
            AdapterRule::with_ops(
                "w.fc1",
                "w.up",
                vec![AdapterOp::Slice {
                    axis: 1,
                    start: 0,
                    end: 2,
                }],
            )
            .expect("up rule"),
            AdapterRule::with_ops(
                "w.fc1",
                "w.gate",
                vec![AdapterOp::Slice {
                    axis: 1,
                    start: 2,
                    end: 4,
                }],
            )
            .expect("gate rule"),
        ];
        let out = AdapterConfig::new(rules).apply(&bag).expect("apply");

        assert!(out.get("w.fc1").is_none(), "源宽矩阵不回写原名");
        assert_eq!(out.get("w.up").expect("up").tensor.shape().dims(), &[2, 2]);
        assert_eq!(out.get("w.gate").expect("gate").tensor.shape().dims(), &[2, 2]);
    });

    crate::rstest!(adapter_chain_folds_transpose_then_slice, [] {
        // 算子链：先转置 [2,3]→[3,2]，再沿轴 0 取 [0,2) → [2,2]。
        let rules = vec![AdapterRule::with_ops(
            "w.q",
            "w.q",
            vec![
                AdapterOp::Transpose {
                    axis_a: 0,
                    axis_b: 1,
                },
                AdapterOp::Slice {
                    axis: 0,
                    start: 0,
                    end: 2,
                },
            ],
        )
        .expect("rule")];
        let out = AdapterConfig::new(rules).apply(&bag()).expect("apply");
        let q = out.get("w.q").expect("q");
        assert_eq!(q.tensor.shape().dims(), &[2, 2]);
    });

    crate::rstest!(adapter_rename_writes_to_distinct_output, [] {
        // 单规则改名：源名不回写，算子输出落到 `rename` 指定的新条目名。
        let rules = vec![AdapterRule::with_ops(
            "w.k",
            "w.renamed",
            vec![AdapterOp::Transpose {
                axis_a: 0,
                axis_b: 1,
            }],
        )
        .expect("rule")];
        let out = AdapterConfig::new(rules).apply(&bag()).expect("apply");
        assert!(out.get("w.k").is_none(), "源名不回写");
        assert_eq!(
            out.get("w.renamed").expect("renamed").tensor.shape().dims(),
            &[3, 2]
        );
    });
}
