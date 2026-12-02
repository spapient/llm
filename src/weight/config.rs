//! 权重装载策略档案：`.cargo/weight.toml` 是数据，本模块是装配器。
//!
//! 随仓档案编译期嵌入为内置层，运行期档案按键合并覆盖；未知键、非法数值在装载期拒绝，
//! 适配器 / 门面只取装配后的中性策略值，不各自手抄默认常量。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, extract, reject_unknown, required_str, table_array, Table};
use crate::weight::adapter::{AdapterConfig, AdapterOp, AdapterRule};
use std::sync::OnceLock;

/// 随仓档案编译期嵌入：运行期档案缺失时的内置层。
const SHIPPED: &str = include_str!("../../.cargo/weight.toml");

const ROOT_KEYS: &[&str] = &["meta", "shard", "adapter", "runtime", "lazy"];
const SHARD_KEYS: &[&str] = &["max_shard_bytes"];
const ADAPTER_KEYS: &[&str] = &["rules"];
const RULE_KEYS: &[&str] = &["target", "op", "axis_a", "axis_b", "dtype"];
const RUNTIME_KEYS: &[&str] = &["max_resident_bytes"];
const LAZY_KEYS: &[&str] = &["backend", "mmap_min_bytes", "mmap_max_bytes"];

/// 分片策略：单片驻留字节上限；`0` 表示不按字节切分。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShardConfig {
    pub max_shard_bytes: usize,
}

/// 装载运行期水位：主机驻留字节软上限；`0` 表示不启用水位回退淘汰。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeConfig {
    pub max_resident_bytes: usize,
}

/// 惰性后端偏好：显式指定文件 / mmap，或按大小与平台自动解析。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LazyBackendPreference {
    /// 固定 `seek+read` 文件后端（跨平台，默认）。
    #[default]
    File,
    /// 固定整包只读 mmap 后端；非 unix 回退文件后端。
    Mmap,
    /// 自动：unix 且文件大小落在 mmap 区间内选 mmap，否则文件后端。
    Auto,
}

/// 惰性本地后端策略：偏好 + mmap 适用大小区间；阈值 `0` 对应该侧不限。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LazyConfig {
    pub backend: LazyBackendPreference,
    pub mmap_min_bytes: usize,
    pub mmap_max_bytes: usize,
}

impl LazyConfig {
    /// 按档案偏好、文件大小与平台门控解析实际后端。`unix` 由调用方按编译目标传入，便于纯函数测试。
    pub fn select(&self, file_len: usize, unix: bool) -> crate::storage::LazyBackend {
        use crate::storage::LazyBackend;
        match self.backend {
            LazyBackendPreference::File => LazyBackend::File,
            LazyBackendPreference::Mmap => {
                if unix {
                    LazyBackend::Mmap
                } else {
                    LazyBackend::File
                }
            }
            LazyBackendPreference::Auto => {
                if unix && self.in_mmap_range(file_len) {
                    LazyBackend::Mmap
                } else {
                    LazyBackend::File
                }
            }
        }
    }

    /// 文件大小是否落在 mmap 适用区间；`0` 阈值表示该侧不限。
    fn in_mmap_range(&self, len: usize) -> bool {
        (self.mmap_min_bytes == 0 || len >= self.mmap_min_bytes)
            && (self.mmap_max_bytes == 0 || len <= self.mmap_max_bytes)
    }
}

/// 装配好的权重策略档案。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WeightConfig {
    pub shard: ShardConfig,
    pub runtime: RuntimeConfig,
    /// 惰性本地后端策略：文件 / mmap / 自动选型。
    pub lazy: LazyConfig,
    /// 档案登记的适配器规则表，按顺序首中生效；随仓默认为空。
    pub adapter: Vec<AdapterRule>,
}

/// 解析单条适配器规则表：算子闭集 + 轴 / 精度字段随算子绑定；未知键 / 算子 / 精度装载期拒绝。
fn parse_rule(table: &Table) -> Result<AdapterRule> {
    reject_unknown(table, RULE_KEYS, "adapter rule")?;
    let target = required_str(table, "target", "adapter rule")?;
    let op = required_str(table, "op", "adapter rule")?;
    let adapter_op = match op.as_str() {
        "transpose" => {
            let axis_a = extract(table, "axis_a").ok_or_else(|| {
                FrameError::Format("adapter rule: transpose missing axis_a".into())
            })?;
            let axis_b = extract(table, "axis_b").ok_or_else(|| {
                FrameError::Format("adapter rule: transpose missing axis_b".into())
            })?;
            AdapterOp::Transpose { axis_a, axis_b }
        }
        "cast" => {
            let dtype_name = required_str(table, "dtype", "adapter rule")?;
            let dtype = DType::from_name(&dtype_name).ok_or_else(|| {
                FrameError::Format(format!("adapter rule: unknown dtype {dtype_name}"))
            })?;
            AdapterOp::Cast { dtype }
        }
        other => {
            return Err(FrameError::Format(format!(
                "adapter rule: unknown op '{other}'"
            )))
        }
    };
    AdapterRule::exact(&target, adapter_op)
}

/// 解析惰性后端偏好字符串：闭集 `file` / `mmap` / `auto`；未知值装载期拒绝。
fn parse_backend(s: &str) -> Result<LazyBackendPreference> {
    match s {
        "file" => Ok(LazyBackendPreference::File),
        "mmap" => Ok(LazyBackendPreference::Mmap),
        "auto" => Ok(LazyBackendPreference::Auto),
        other => Err(FrameError::Format(format!(
            "lazy: unknown backend '{other}'"
        ))),
    }
}

/// 装配内置层 + 覆盖层；覆盖层为空即随仓行为。
fn assemble(overrides: &str) -> Result<WeightConfig> {
    let shipped = toml::parse(SHIPPED)?;
    let over = toml::parse(overrides)?;
    reject_unknown(&over, ROOT_KEYS, "weight archive")?;
    crate::meta::validate_meta(extract::<&Table>(&over, "meta"), "weight archive")?;

    let empty = Table::new();
    let shard_base = extract::<&Table>(&shipped, "shard").unwrap_or(&empty);
    let shard_over = extract::<&Table>(&over, "shard").unwrap_or(&empty);
    reject_unknown(shard_over, SHARD_KEYS, "weight shard")?;
    let max_shard_bytes = extract(shard_over, "max_shard_bytes")
        .or_else(|| extract(shard_base, "max_shard_bytes"))
        .unwrap_or(0);

    let runtime_base = extract::<&Table>(&shipped, "runtime").unwrap_or(&empty);
    let runtime_over = extract::<&Table>(&over, "runtime").unwrap_or(&empty);
    reject_unknown(runtime_over, RUNTIME_KEYS, "weight runtime")?;
    let max_resident_bytes = extract(runtime_over, "max_resident_bytes")
        .or_else(|| extract(runtime_base, "max_resident_bytes"))
        .unwrap_or(0);

    let lazy_base = extract::<&Table>(&shipped, "lazy").unwrap_or(&empty);
    let lazy_over = extract::<&Table>(&over, "lazy").unwrap_or(&empty);
    reject_unknown(lazy_over, LAZY_KEYS, "weight lazy")?;
    let backend_text = extract::<String>(lazy_over, "backend")
        .or_else(|| extract::<String>(lazy_base, "backend"))
        .unwrap_or_else(|| "file".to_string());
    let backend = parse_backend(&backend_text)?;
    let mmap_min_bytes = extract(lazy_over, "mmap_min_bytes")
        .or_else(|| extract(lazy_base, "mmap_min_bytes"))
        .unwrap_or(0);
    let mmap_max_bytes = extract(lazy_over, "mmap_max_bytes")
        .or_else(|| extract(lazy_base, "mmap_max_bytes"))
        .unwrap_or(0);
    let lazy = LazyConfig {
        backend,
        mmap_min_bytes,
        mmap_max_bytes,
    };

    let adapter_over = extract::<&Table>(&over, "adapter").unwrap_or(&empty);
    reject_unknown(adapter_over, ADAPTER_KEYS, "weight adapter")?;
    let mut adapter = Vec::new();
    for rule in table_array(adapter_over, "rules") {
        adapter.push(parse_rule(rule)?);
    }

    Ok(WeightConfig {
        shard: ShardConfig { max_shard_bytes },
        runtime: RuntimeConfig { max_resident_bytes },
        lazy,
        adapter,
    })
}

fn archive() -> &'static WeightConfig {
    static CFG: OnceLock<WeightConfig> = OnceLock::new();
    CFG.get_or_init(|| {
        let overrides =
            std::fs::read_to_string(&crate::meta::archive_paths().weight).unwrap_or_default();
        assemble(&overrides).expect("weight 档案装配")
    })
}

/// 分片字节上限默认值（档案装配结果）；`0` 为不切分。
#[must_use]
pub fn shard_max_shard_bytes() -> usize {
    archive().shard.max_shard_bytes
}

/// 主机驻留水位软上限（档案装配结果）；`0` 为不启用水位回退淘汰。
#[must_use]
pub fn runtime_max_resident_bytes() -> usize {
    archive().runtime.max_resident_bytes
}

/// 惰性本地后端策略（档案装配结果）；门面据此选文件 / mmap 后端。
#[must_use]
pub fn lazy_config() -> &'static LazyConfig {
    &archive().lazy
}

/// 档案登记的适配器规则表（按顺序首中生效）；随仓默认为空。
#[must_use]
pub fn adapter_rules() -> &'static [AdapterRule] {
    &archive().adapter
}

/// 档案规则装配的适配配置；套用回路经此门面取规则，不手抄规则表。
#[must_use]
pub fn adapter_config() -> AdapterConfig {
    AdapterConfig::new(archive().adapter.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(weight_archive_shipped_defaults_unsplit, [] {
        let cfg = assemble("").expect("随仓档案装配");
        assert_eq!(cfg.shard.max_shard_bytes, 0);
    });

    crate::rstest!(weight_archive_overrides_shard_threshold, [] {
        let cfg = assemble("[shard]\nmax_shard_bytes = 4096\n").expect("覆盖装配");
        assert_eq!(cfg.shard.max_shard_bytes, 4096);
    });

    crate::rstest!(weight_archive_overrides_runtime_watermark, [] {
        let cfg = assemble("[runtime]\nmax_resident_bytes = 4096\n").expect("覆盖装配");
        assert_eq!(cfg.runtime.max_resident_bytes, 4096);
    });

    crate::rstest!(weight_archive_rejects_unknown_runtime_key, [] {
        assert!(assemble("[runtime]\nbogus = 1\n").is_err());
    });

    crate::rstest!(weight_archive_rejects_unknown_keys, [] {
        for text in ["[bogus]\nx = 1\n", "[shard]\nbogus = 1\n"] {
            assert!(assemble(text).is_err(), "应拒绝：{text}");
        }
    });

    crate::rstest!(adapter_rules_parse_transpose_and_cast, [] {
        let text = r#"
[[adapter.rules]]
target = "w.q"
op = "transpose"
axis_a = 0
axis_b = 1

[[adapter.rules]]
target = "w.k"
op = "cast"
dtype = "i32"
"#;
        let cfg = assemble(text).expect("adapter rules");
        assert_eq!(cfg.adapter.len(), 2);
        assert_eq!(cfg.adapter[0].target(), "w.q");
        assert_eq!(
            cfg.adapter[1].op(),
            AdapterOp::Cast {
                dtype: DType::I32
            }
        );
    });

    crate::rstest!(adapter_rules_reject_unknown_op_dtype_key, [] {
        assert!(assemble(
            "[[adapter.rules]]\ntarget = \"w\"\nop = \"flip\"\n"
        )
        .is_err());
        assert!(assemble(
            "[[adapter.rules]]\ntarget = \"w\"\nop = \"cast\"\ndtype = \"q999\"\n"
        )
        .is_err());
        assert!(assemble(
            "[[adapter.rules]]\ntarget = \"w\"\nop = \"cast\"\nbogus = 1\n"
        )
        .is_err());
    });

    crate::rstest!(adapter_config_matches_archive_rules, [] {
        assert_eq!(adapter_config().rules().len(), adapter_rules().len());
    });

    crate::rstest!(runtime_archive_default_watermark_zero, [] {
        assert_eq!(
            runtime_max_resident_bytes(),
            archive().runtime.max_resident_bytes
        );
    });

    crate::rstest!(lazy_archive_parses_backend_and_thresholds, [] {
        let cfg = assemble(
            "[lazy]\nbackend = \"auto\"\nmmap_min_bytes = 1024\nmmap_max_bytes = 4096\n",
        )
        .expect("lazy archive");
        assert_eq!(cfg.lazy.backend, LazyBackendPreference::Auto);
        assert_eq!(cfg.lazy.mmap_min_bytes, 1024);
        assert_eq!(cfg.lazy.mmap_max_bytes, 4096);
    });

    crate::rstest!(lazy_archive_rejects_unknown_backend_and_key, [] {
        assert!(assemble("[lazy]\nbackend = \"cuda\"\n").is_err());
        assert!(assemble("[lazy]\nbogus = 1\n").is_err());
    });

    crate::rstest!(lazy_config_selects_backend_by_policy_and_platform, [] {
        use crate::storage::LazyBackend;

        let fixed_file = LazyConfig {
            backend: LazyBackendPreference::File,
            ..Default::default()
        };
        assert_eq!(fixed_file.select(0, true), LazyBackend::File);
        assert_eq!(fixed_file.select(0, false), LazyBackend::File);

        let fixed_mmap = LazyConfig {
            backend: LazyBackendPreference::Mmap,
            ..Default::default()
        };
        assert_eq!(fixed_mmap.select(0, true), LazyBackend::Mmap);
        assert_eq!(fixed_mmap.select(0, false), LazyBackend::File);

        let auto = LazyConfig {
            backend: LazyBackendPreference::Auto,
            mmap_min_bytes: 100,
            mmap_max_bytes: 200,
        };
        assert_eq!(auto.select(150, true), LazyBackend::Mmap);
        assert_eq!(auto.select(50, true), LazyBackend::File);
        assert_eq!(auto.select(250, true), LazyBackend::File);
        assert_eq!(auto.select(150, false), LazyBackend::File);
    });

    crate::rstest!(archive_rules_assemble_into_applied_config, [] {
        // 档案文本 → 规则表 → AdapterConfig → 套用回路的端到端串链：非空规则在装载侧真实命中。
        use crate::test::fixture_f32;
        use crate::weight::{WeightBag, WeightEntry};
        let text = r#"
[[adapter.rules]]
target = "w.q"
op = "cast"
dtype = "i32"
"#;
        let cfg = assemble(text).expect("档案装配非空规则");
        let config = AdapterConfig::new(cfg.adapter);
        let mut bag = WeightBag::new(crate::weight::FormatKind::L2m);
        bag.insert(
            "w.q",
            WeightEntry::new(fixture_f32(&[1], &[1.0])),
        )
        .expect("q");
        let applied = config.apply(&bag).expect("套用档案规则");
        assert_eq!(
            applied.get("w.q").expect("q").tensor.dtype(),
            DType::I32
        );
    });
}
