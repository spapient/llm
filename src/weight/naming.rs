//! 导入期路径过滤与跨命名改名：格式适配产出权重包后、落盘 / 装配前套用。
//!
//! 规则为编译期闭集：过滤只支持后代前缀匹配（前缀含自身），改名支持精确表映射与段级
//! 前缀替换；不引入正则引擎，也不设外部插件回调链。配置只在导入期内存生效，不进容器线序。

use crate::std::error::{FrameError, Result};
use crate::weight::{validate_name, WeightBag, WeightEntry};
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

/// 改名规则闭集：精确映射与段级前缀替换。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemapRule {
    /// 源路径完全相等时替换为目标路径。
    Exact { from: String, to: String },
    /// 后代路径的前缀段整体替换为目标前缀，剩余段原样保留。
    Prefix { from: String, to: String },
}

impl RemapRule {
    /// 精确改名规则；两侧路径非法透传 [`validate_name`] 校验错误。
    pub fn exact(from: &str, to: &str) -> Result<Self> {
        validate_name(from)?;
        validate_name(to)?;
        Ok(Self::Exact {
            from: from.to_string(),
            to: to.to_string(),
        })
    }

    /// 前缀替换规则；两侧路径非法透传 [`validate_name`] 校验错误。
    pub fn prefix(from: &str, to: &str) -> Result<Self> {
        validate_name(from)?;
        validate_name(to)?;
        Ok(Self::Prefix {
            from: from.to_string(),
            to: to.to_string(),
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
        let mut out = WeightBag::new(bag.format());
        for (key, value) in bag.metadata_map() {
            out.set_metadata(key, value);
        }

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
            let restored = WeightEntry {
                tensor: entry.tensor.clone(),
                quant: entry.quant.clone(),
                shard: entry.shard,
            };
            out.insert(target, restored)?;
        }
        Ok(out)
    }

    /// 按规则表顺序取首个命中的目标路径；无命中时保留源路径。
    fn renamed(&self, source: &str) -> Result<String> {
        for rule in &self.remap {
            if let Some(target) = rule.apply(source) {
                validate_name(&target)?;
                return Ok(target);
            }
        }
        Ok(source.to_string())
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
