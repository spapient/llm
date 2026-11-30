//! 门禁与基准配置：测试轮次、基线归档、回归容差与覆盖下限的单一事实源。
//!
//! 根清单 `[package.metadata.gate]` 段装配为 [`GateConfig`] typed 结构：缺失字段回退内置默认，
//! 启动期 [`validate`](GateConfig::validate) 校验不变量（容差 `0..1`、覆盖下限
//! `0..=100`、轮次 ≥ 1）。配置装载一次后只读并缓存；基准轮次仍允许环境变量临时覆写，
//! env 优先于清单段（轮次覆写原语见 [`crate::measure`]）。
//!
//! 职责边界：本层只承载配置口径，不 spawn 工具、不读覆盖率产物；命令骨架归 xtask 阶段表，
//! 基线裁决归 [`crate::baseline`]，采样与统计原语归 [`crate::measure`]。

use std::path::Path;
use std::sync::OnceLock;

use toml::Table;

/// 仓根目录：testkit 清单目录的上一级。
fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
}

/// 根清单路径；门禁口径登记在其 `package.metadata.gate` 段。
fn manifest_path() -> std::path::PathBuf {
    workspace_root().join("Cargo.toml")
}

/// 从根清单抽取 `package.metadata.gate` 表；缺段返回 `None`（按空表全默认装配）。
fn gate_table(root: &Table) -> Option<&Table> {
    root.get("package")
        .and_then(|v| v.as_table())
        .and_then(|pkg| pkg.get("metadata").and_then(|v| v.as_table()))
        .and_then(|meta| meta.get("gate").and_then(|v| v.as_table()))
}

/// wall-clock 基准（`bench` 阶段）口径。
#[derive(Clone, Debug)]
pub struct BenchGate {
    /// 基线归档目录（相对工作区根）。
    pub archive_dir: String,
    /// 回归容差比例：延迟 `>1+limit`、吞吐 `<1-limit` 记回归。
    pub regression_limit: f64,
    /// 暖身轮次（不计入样本）。
    pub warmup: u64,
    /// 采集样本轮次。
    pub iterations: u64,
}

/// 确定性基准（`iai` 阶段）口径。
#[derive(Clone, Debug)]
pub struct IaiGate {
    /// 固定轮次，无暖身。
    pub iterations: u64,
}

/// 覆盖率（`cov` 阶段）口径。
#[derive(Clone, Debug)]
pub struct CovGate {
    /// 行覆盖下限（百分比，`0..=100`）。
    pub line_floor_pct: f64,
}

/// 门禁配置全集；各子段独立装配、独立校验。
#[derive(Clone, Debug, Default)]
pub struct GateConfig {
    pub bench: BenchGate,
    pub iai: IaiGate,
    pub cov: CovGate,
}

impl Default for BenchGate {
    fn default() -> Self {
        Self {
            archive_dir: "target/bench".to_owned(),
            regression_limit: 0.20,
            warmup: 100,
            iterations: 1000,
        }
    }
}

impl Default for IaiGate {
    fn default() -> Self {
        Self { iterations: 100 }
    }
}

impl Default for CovGate {
    fn default() -> Self {
        Self {
            line_floor_pct: 55.0,
        }
    }
}

impl GateConfig {
    /// 从根清单 `package.metadata.gate` 段装载并校验；段缺失回退空表（即全默认），
    /// 非法 TOML / 非法值报错。
    pub fn load() -> Result<Self, String> {
        let text = std::fs::read_to_string(manifest_path())
            .map_err(|cause| format!("Cargo.toml: {cause}"))?;
        let root: Table = toml::from_str(&text).map_err(|cause| format!("Cargo.toml: {cause}"))?;
        let table = gate_table(&root).cloned().unwrap_or_default();
        let config = Self::from_table(&table)?;
        config.validate()?;
        Ok(config)
    }

    /// 解析失败时回退内置默认，保证门禁不被档案缺陷卡死；结果经 [`OnceLock`] 只读缓存。
    pub fn resolved() -> Self {
        static CACHE: OnceLock<GateConfig> = OnceLock::new();
        CACHE
            .get_or_init(|| Self::load().unwrap_or_default())
            .clone()
    }

    /// 从 TOML 表装配；未知键在段内直接报错，拼写漂移在解析期暴露。
    fn from_table(table: &Table) -> Result<Self, String> {
        let bench = match table.get("bench").and_then(|v| v.as_table()) {
            Some(section) => {
                reject_unknown(
                    section,
                    &["archive_dir", "regression_limit", "warmup", "iterations"],
                    "bench",
                )?;
                let base = BenchGate::default();
                BenchGate {
                    archive_dir: str_at(section, "archive_dir").unwrap_or(base.archive_dir),
                    regression_limit: f64_at(section, "regression_limit")
                        .unwrap_or(base.regression_limit),
                    warmup: u64_at(section, "warmup").unwrap_or(base.warmup),
                    iterations: u64_at(section, "iterations").unwrap_or(base.iterations),
                }
            }
            None => BenchGate::default(),
        };

        let iai = match table.get("iai").and_then(|v| v.as_table()) {
            Some(section) => {
                reject_unknown(section, &["iterations"], "iai")?;
                IaiGate {
                    iterations: u64_at(section, "iterations").unwrap_or_default().max(1),
                }
            }
            None => IaiGate::default(),
        };

        let cov = match table.get("cov").and_then(|v| v.as_table()) {
            Some(section) => {
                reject_unknown(section, &["line_floor_pct"], "cov")?;
                CovGate {
                    line_floor_pct: f64_at(section, "line_floor_pct").unwrap_or_default(),
                }
            }
            None => CovGate::default(),
        };

        Ok(Self { bench, iai, cov })
    }

    /// 校验不变量：容差开区间 `(0,1)`、覆盖下限闭区间 `[0,100]`、基准轮次与暖身 ≥ 1。
    fn validate(&self) -> Result<(), String> {
        let limit = self.bench.regression_limit;
        if !(limit > 0.0 && limit < 1.0) {
            return Err(format!("bench.regression_limit {limit} out of (0, 1)"));
        }
        let floor = self.cov.line_floor_pct;
        if !(0.0..=100.0).contains(&floor) {
            return Err(format!("cov.line_floor_pct {floor} out of [0, 100]"));
        }
        if self.bench.warmup == 0 || self.bench.iterations == 0 || self.iai.iterations == 0 {
            return Err("bench/iai iterations and warmup must be >= 1".to_owned());
        }
        Ok(())
    }
}

/// 段内键白名单校验；未知键按段名报错。
fn reject_unknown(table: &Table, known: &[&str], label: &str) -> Result<(), String> {
    for key in table.keys() {
        if !known.contains(&key.as_str()) {
            return Err(format!("{label}: unknown key '{key}'"));
        }
    }
    Ok(())
}

/// 字符串取值；非字符串返回 `None`。
fn str_at(table: &Table, key: &str) -> Option<String> {
    table.get(key).and_then(|v| v.as_str()).map(str::to_owned)
}

/// 浮点取值；整数兼容降级为浮点。
fn f64_at(table: &Table, key: &str) -> Option<f64> {
    table
        .get(key)
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
}

/// 无符号整数取值；负值或越界返回 `None`。
fn u64_at(table: &Table, key: &str) -> Option<u64> {
    table
        .get(key)
        .and_then(|v| v.as_integer())
        .and_then(|i| i.try_into().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    fn parse_table(text: &str) -> Table {
        toml::from_str(text).expect("valid toml")
    }

    rstest!(default_config_valid, [] {
        let config = GateConfig::default();
        config.validate().expect("built-in defaults validate");
        assert_eq!(config.bench.archive_dir, "target/bench");
        assert_eq!(config.bench.regression_limit, 0.20);
        assert_eq!(config.bench.warmup, 100);
        assert_eq!(config.bench.iterations, 1000);
        assert_eq!(config.iai.iterations, 100);
        assert_eq!(config.cov.line_floor_pct, 55.0);
    });

    rstest!(table_overrides_sections, [] {
        let table = parse_table(
            r#"
            [bench]
            archive_dir = "target/bench-custom"
            regression_limit = 0.10
            warmup = 50
            iterations = 500
            [iai]
            iterations = 200
            [cov]
            line_floor_pct = 60.5
            "#,
        );
        let config = GateConfig::from_table(&table).expect("sections assemble");
        assert_eq!(config.bench.archive_dir, "target/bench-custom");
        assert_eq!(config.bench.regression_limit, 0.10);
        assert_eq!(config.bench.warmup, 50);
        assert_eq!(config.bench.iterations, 500);
        assert_eq!(config.iai.iterations, 200);
        assert_eq!(config.cov.line_floor_pct, 60.5);
        config.validate().expect("overrides validate");
    });

    rstest!(unknown_key_rejected, [] {
        let table = parse_table(
            r#"
            [bench]
            nosuch = 1
            "#,
        );
        assert!(GateConfig::from_table(&table).is_err());
    });

    rstest!(limit_out_of_range_rejected, [] {
        let table = parse_table(
            r#"
            [bench]
            regression_limit = 1.5
            "#,
        );
        let config = GateConfig::from_table(&table).expect("assembles");
        assert!(config.validate().is_err());
    });

    rstest!(floor_out_of_range_rejected, [] {
        let table = parse_table(
            r#"
            [cov]
            line_floor_pct = 120
            "#,
        );
        let config = GateConfig::from_table(&table).expect("assembles");
        assert!(config.validate().is_err());
    });

    rstest!(shipped_config_loads_and_validates, [] {
        let config = GateConfig::load().expect("manifest package.metadata.gate loads");
        config.validate().expect("shipped config valid");
    });
}
