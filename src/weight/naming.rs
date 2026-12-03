//! 导入期路径过滤与跨命名改名：格式适配产出权重包后、落盘 / 装配前套用。
//!
//! 规则为编译期闭集：过滤只支持后代前缀匹配（前缀含自身），改名支持精确表映射与段级
//! 前缀替换；不引入正则引擎，也不设外部插件回调链。配置只在导入期内存生效，不进容器线序。

use crate::std::error::{FrameError, Result};
use crate::weight::{validate_name, WeightBag};
use std::collections::HashSet;

/// 过滤规则闭集：当前仅后代前缀匹配。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FilterRule {
    /// 路径为给定前缀的后代（含前缀自身）时命中。
    Prefix(String),
}

impl FilterRule {
    /// 以后缀路径段构造前缀规则；路径非法透传 [`validate_name`] 校验错误。
    pub fn prefix(path: &str) -> Result<Self> {
        validate_name(path)?;
        Ok(Self::Prefix(path.to_string()))
    }

    /// 规则是否命中给定路径。
    #[must_use]
    fn matches(&self, name: &str) -> bool {
        match self {
            Self::Prefix(prefix) => name == prefix || name.starts_with(&format!("{prefix}.")),
        }
    }
}

/// 路径过滤配置：白名单 OR + 黑名单 OR，黑名单优先于白名单。
///
/// 白名单为空时不做入选限制，仅受黑名单剔除；白名单非空时，仅命中任一白名单规则的路径
/// 可进入后续改名阶段。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FilterConfig {
    allow: Vec<FilterRule>,
    deny: Vec<FilterRule>,
}

impl FilterConfig {
    /// 装配过滤配置；规则顺序不影响 OR 判定。
    #[must_use]
    pub fn new(allow: Vec<FilterRule>, deny: Vec<FilterRule>) -> Self {
        Self { allow, deny }
    }

    /// 路径是否通过过滤：白名单空缺或命中，且未命中任一黑名单规则。
    #[must_use]
    pub fn passes(&self, name: &str) -> bool {
        let allowed = self.allow.is_empty() || self.allow.iter().any(|rule| rule.matches(name));
        allowed && !self.deny.iter().any(|rule| rule.matches(name))
    }
}

/// 段结构重写模式：在锚点段前插入新段，或把锚点段本身替换为新段。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveMode {
    /// 在锚点段之前插入 [`MoveMode`] 所属规则的 `extra` 段（段插入）。
    InsertBefore,
    /// 用 `extra` 段替换锚点段（段上移 / 删除锚点段）。
    Replace,
}

/// 改名规则闭集：精确映射、段级前缀替换、中段段名精确替换与段结构重写。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemapRule {
    /// 源路径完全相等时替换为目标路径。
    Exact { from: String, to: String },
    /// 后代路径的前缀段整体替换为目标前缀，剩余段原样保留。
    Prefix { from: String, to: String },
    /// 路径中段所有与 `from` 段名精确相等的段替换为 `to`；按段边界匹配，
    /// 不误伤同名子串（`norm` 不命中 `norm2`）。无匹配段时不命中。
    Segment { from: String, to: String },
    /// 段结构重写：名为 `anchor` 的段，其后一段命中 `leaves`（空表 = 任意后段）时，
    /// 按 `mode` 插入或替换为 `extra` 段；`leaves` 后缀锚点区分同名段的不同支路。
    SegmentMove {
        anchor: String,
        extra: String,
        mode: MoveMode,
        leaves: Vec<String>,
    },
}

impl RemapRule {
    /// 校验两侧路径并转 owned；构造器共用同一校验口径。
    fn validated(from: &str, to: &str) -> Result<(String, String)> {
        validate_name(from)?;
        validate_name(to)?;
        Ok((from.to_string(), to.to_string()))
    }

    /// 精确改名规则；两侧路径非法透传 [`validate_name`] 校验错误。
    pub fn exact(from: &str, to: &str) -> Result<Self> {
        let (from, to) = Self::validated(from, to)?;
        Ok(Self::Exact { from, to })
    }

    /// 前缀替换规则；两侧路径非法透传 [`validate_name`] 校验错误。
    pub fn prefix(from: &str, to: &str) -> Result<Self> {
        let (from, to) = Self::validated(from, to)?;
        Ok(Self::Prefix { from, to })
    }

    /// 中段段名替换规则；两侧段名非法透传 [`validate_name`] 校验错误。
    pub fn segment(from: &str, to: &str) -> Result<Self> {
        let (from, to) = Self::validated(from, to)?;
        Ok(Self::Segment { from, to })
    }

    /// 段结构重写规则；`anchor` / `extra` 段名与 `leaves` 锚点段名均经 [`validate_name`] 校验。
    pub fn segment_move(
        anchor: &str,
        extra: &str,
        mode: MoveMode,
        leaves: &[&str],
    ) -> Result<Self> {
        validate_name(anchor)?;
        validate_name(extra)?;
        let mut validated_leaves = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            validate_name(leaf)?;
            validated_leaves.push((*leaf).to_string());
        }
        Ok(Self::SegmentMove {
            anchor: anchor.to_string(),
            extra: extra.to_string(),
            mode,
            leaves: validated_leaves,
        })
    }

    /// 规则命中时给出目标路径；未命中返回 `None`。
    fn apply(&self, name: &str) -> Option<String> {
        match self {
            Self::Exact { from, to } => (name == from).then(|| to.clone()),
            Self::Prefix { from, to } => {
                let remainder = name.strip_prefix(from)?;
                let remainder = remainder.strip_prefix('.')?;
                Some(if remainder.is_empty() {
                    to.clone()
                } else {
                    format!("{to}.{remainder}")
                })
            }
            Self::Segment { from, to } => {
                let parts: Vec<&str> = name.split('.').collect();
                parts.iter().any(|part| *part == from).then(|| {
                    parts
                        .iter()
                        .map(|part| if *part == from { to.as_str() } else { *part })
                        .collect::<Vec<_>>()
                        .join(".")
                })
            }
            Self::SegmentMove {
                anchor,
                extra,
                mode,
                leaves,
            } => {
                let mut parts: Vec<&str> = name.split('.').collect();
                let index = parts.iter().position(|part| *part == anchor)?;
                let next = parts.get(index + 1).copied().unwrap_or("");
                if !leaves.is_empty() && !leaves.iter().any(|leaf| leaf.as_str() == next) {
                    return None;
                }
                match mode {
                    MoveMode::InsertBefore => {
                        let prev = parts.get(index - 1).copied().unwrap_or("");
                        if prev == extra.as_str() {
                            return None;
                        }
                        parts.insert(index, extra.as_str())
                    }
                    MoveMode::Replace => parts[index] = extra.as_str(),
                }
                Some(parts.join("."))
            }
        }
    }
}

/// 命名配置：过滤与改名规则的聚合入口，导入期一次性套用。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NamingConfig {
    filter: FilterConfig,
    remap: Vec<RemapRule>,
}

impl NamingConfig {
    /// 装配命名配置；改名规则按表顺序首中生效。
    #[must_use]
    pub fn new(filter: FilterConfig, remap: Vec<RemapRule>) -> Self {
        Self { filter, remap }
    }

    /// 过滤配置引用。
    #[must_use]
    pub fn filter(&self) -> &FilterConfig {
        &self.filter
    }

    /// 改名规则切片。
    #[must_use]
    pub fn remap(&self) -> &[RemapRule] {
        &self.remap
    }

    /// 对权重包套用过滤与改名：先剔除未通过过滤的条目，再按规则表首中改名，
    /// 最后检测改名后的目标路径碰撞；视图、量化与分片元信息原样保留。
    ///
    /// # Errors
    /// 两条记录改名后落到同一目标路径，或拼接路径击穿段校验时返回错误。
    pub fn apply(&self, bag: &WeightBag) -> Result<WeightBag> {
        let mut out = WeightBag::empty_like(bag);

        let mut seen: HashSet<String> = HashSet::new();
        for (source, entry) in bag.entries() {
            if !self.filter.passes(source) {
                continue;
            }
            let target = self.renamed(source)?;
            if !seen.insert(target.clone()) {
                return Err(FrameError::Format(format!(
                    "weight: naming collision on '{target}'"
                )));
            }
            out.insert(target, entry.clone())?;
        }
        Ok(out)
    }

    /// 按规则表顺序取首个命中的目标路径；多轮收敛：一轮改写后再次过表，直至无命中或
    /// 达到轮次上限，使前缀剥离、段改名、段重排可链式累积；无命中时保留源路径。
    fn renamed(&self, source: &str) -> Result<String> {
        let mut current = source.to_string();
        let max_rounds = self.remap.len().max(1) * 2;
        for _ in 0..max_rounds {
            let Some(matched) = self.remap.iter().find_map(|rule| rule.apply(&current)) else {
                break;
            };
            validate_name(&matched)?;
            if matched == current {
                break;
            }
            current = matched;
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;
    use crate::weight::{FormatKind, WeightBag, WeightEntry};

    fn bag(names: &[&str]) -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::L2m);
        for &name in names {
            bag.insert(name, WeightEntry::new(fixture_f32(&[1], &[1.0])))
                .expect("valid name");
        }
        bag
    }

    fn kept(config: &NamingConfig, names: &[&str]) -> Vec<String> {
        let mut out: Vec<String> = config
            .apply(&bag(names))
            .expect("apply")
            .names()
            .cloned()
            .collect();
        out.sort();
        out
    }

    crate::rstest!(naming_whitelist_keeps_descendant_only, [] {
        let allow = vec![FilterRule::prefix("model.layers").expect("prefix")];
        let config = NamingConfig::new(FilterConfig::new(allow, Vec::new()), Vec::new());
        assert_eq!(
            kept(&config, &["model.layers.0.weight", "model.embedding", "other.head"]),
            vec!["model.layers.0.weight"]
        );
    });

    crate::rstest!(naming_blacklist_overrides_allow, [] {
        let allow = vec![FilterRule::prefix("model").expect("prefix")];
        let deny = vec![FilterRule::prefix("model.ignore").expect("prefix")];
        let config = NamingConfig::new(FilterConfig::new(allow, deny), Vec::new());
        assert_eq!(
            kept(&config, &["model.layers.0.weight", "model.ignore.bias"]),
            vec!["model.layers.0.weight"]
        );
    });

    crate::rstest!(naming_empty_filter_keeps_all, [] {
        let config = NamingConfig::default();
        assert_eq!(kept(&config, &["a.b", "c.d"]), vec!["a.b", "c.d"]);
    });

    crate::rstest!(naming_exact_rule_renames_match, [] {
        let remap = vec![RemapRule::exact("old.head", "new.head").expect("rule")];
        let config = NamingConfig::new(FilterConfig::default(), remap);
        assert_eq!(
            kept(&config, &["old.head", "other.tail"]),
            vec!["new.head", "other.tail"]
        );
    });

    crate::rstest!(naming_prefix_rule_replaces_leading_segments, [] {
        let remap = vec![RemapRule::prefix("encoder.layers", "model.layers").expect("rule")];
        let config = NamingConfig::new(FilterConfig::default(), remap);
        assert_eq!(
            kept(&config, &["encoder.layers.0.attn.q_proj", "decoder.layers.0.ffn"]),
            vec!["decoder.layers.0.ffn", "model.layers.0.attn.q_proj"]
        );
    });

    crate::rstest!(naming_segment_rule_renames_middle_segment, [] {
        let remap = vec![RemapRule::segment("fc2", "down").expect("rule")];
        let config = NamingConfig::new(FilterConfig::default(), remap);
        assert_eq!(
            kept(
                &config,
                &["layer.0.mlp.fc2.weight", "layer.0.mlp.fc1.weight"]
            ),
            vec!["layer.0.mlp.down.weight", "layer.0.mlp.fc1.weight"]
        );
    });

    crate::rstest!(naming_segment_matches_boundary_not_substring, [] {
        let remap = vec![RemapRule::segment("norm", "norm1").expect("rule")];
        let config = NamingConfig::new(FilterConfig::default(), remap);
        assert_eq!(
            kept(
                &config,
                &["layer.0.norm.weight", "layer.0.norm2.weight"]
            ),
            vec!["layer.0.norm1.weight", "layer.0.norm2.weight"]
        );
    });

    crate::rstest!(naming_segment_moves_inserts_block_before_mixer_slots, [] {
        let slots = ["dt_bias", "D", "B_bias", "C_bias", "mimo_x", "mimo_z", "mimo_o", "B_norm", "C_norm"];
        let remap = vec![RemapRule::segment_move(
            "mixer",
            "block",
            MoveMode::InsertBefore,
            &slots,
        )
        .expect("rule")];
        let config = NamingConfig::new(FilterConfig::default(), remap);
        assert_eq!(
            kept(
                &config,
                &[
                    "layer.0.mixer.dt_bias",
                    "layer.0.mixer.B_norm.weight",
                    "layer.0.mixer.in_proj.weight"
                ]
            ),
            vec![
                "layer.0.block.mixer.B_norm.weight",
                "layer.0.block.mixer.dt_bias",
                "layer.0.mixer.in_proj.weight"
            ]
        );
    });

    crate::rstest!(naming_segment_move_replaces_mixer_for_projection_branches, [] {
        let remap = vec![RemapRule::segment_move(
            "mixer",
            "block",
            MoveMode::Replace,
            &["in_proj", "out_proj"],
        )
        .expect("rule")];
        let config = NamingConfig::new(FilterConfig::default(), remap);
        assert_eq!(
            kept(
                &config,
                &[
                    "layer.0.mixer.in_proj.weight",
                    "layer.0.mixer.out_proj.weight",
                    "layer.0.mixer.mimo_x"
                ]
            ),
            vec![
                "layer.0.block.in_proj.weight",
                "layer.0.block.out_proj.weight",
                "layer.0.mixer.mimo_x"
            ]
        );
    });

    crate::rstest!(naming_collision_rejected, [] {
        let remap = vec![
            RemapRule::exact("a.head", "shared.head").expect("rule"),
            RemapRule::exact("b.head", "shared.head").expect("rule"),
        ];
        let config = NamingConfig::new(FilterConfig::default(), remap);
        assert!(config.apply(&bag(&["a.head", "b.head"])).is_err());
    });

    crate::rstest!(naming_invalid_rule_paths_rejected, [] {
        assert!(RemapRule::exact("ok.path", "bad-dash").is_err());
        assert!(FilterRule::prefix("").is_err());
    });
}
