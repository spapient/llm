//! 算子画像档案（标准 TOML）：清单 / 内核策略 / 容差 / 基准档的表装配。
//!
//! 与设备档案同一套装载边界（[`crate::std::toml`]）：根表 `[[operator]]` 条目、
//! 嵌套 `[[operator.bench]]` 基准档、`[operator.attrs]` 属性子表、`[tolerance.<dtype>]`
//! 容差表。表 → typed struct 装配，未知精度 / 策略 / 布局 / 设备名在解析期报错，不把拼写
//! 漂移带进运行时；装配结果再过 [`crate::config::Config::validate`]（回退存在性、环路、
//! 策略不变量）。
//!
//! 档案子集刻意保持窄：算子签名、策略、容差、基准档；参考张量用例属测试层，由测试档案
//! 单独承载，不在此解析。

use crate::config::operator::{BenchSpec, OperatorConfig, OperatorSetConfig, ToleranceSpec};
use crate::config::policy::{KernelPolicy, KernelStrategy};
use crate::device::{DeviceId, IsaPreference};
use crate::dtype::DType;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use crate::std::toml::{self, extract, extract_array, table_array, Table, Value};
use std::collections::HashMap;

/// 根表允许的顶层键；其余键拒绝，避免拼写漂移被静默吞掉。
const ROOT_KEYS: &[&str] = &["operator", "tolerance", "meta"];
/// 算子条目允许的键。
const OPERATOR_KEYS: &[&str] = &[
    "name", "kind", "dtypes", "enabled", "fallback", "device", "dtype", "layout", "strategy",
    "tile_m", "tile_n", "tile_k", "threads", "isa", "attrs", "bench",
];
/// 基准档允许的键。
const BENCH_KEYS: &[&str] = &[
    "name",
    "m",
    "k",
    "n",
    "fill",
    "sample_size",
    "measure_secs",
    "ops",
    "bytes",
];
/// 容差子表允许的键。
const TOLERANCE_KEYS: &[&str] = &["atol", "rtol"];

/// 拒绝表内白名单之外的键（大小写敏感，与 TOML 原样键一致）。
fn reject_unknown(table: &Table, known: &[&str], what: &str) -> Result<()> {
    for key in table.keys() {
        if !known.contains(&key.as_str()) {
            return Err(FrameError::Format(format!("{what}: unknown key '{key}'")));
        }
    }
    Ok(())
}

/// 解析算子清单档案文本（标准 TOML）。
///
/// # Errors
///
/// TOML 语法非法、必填 `name` 缺失、精度 / 策略 / 布局 / 设备名无法解析，或数值字段类型
/// 不符时返回 [`FrameError::Format`]。
pub fn parse_operators(text: &str) -> Result<OperatorSetConfig> {
    let root = toml::parse(text)?;
    reject_unknown(&root, ROOT_KEYS, "operator archive")?;
    crate::config::meta::validate_meta(extract::<&Table>(&root, "meta"), "operator archive")?;
    let tolerances = parse_tolerances(extract::<&Table>(&root, "tolerance"))?;

    let mut ops: Vec<OperatorConfig> = table_array(&root, "operator")
        .iter()
        .map(|table| parse_operator(table))
        .collect::<Result<Vec<_>>>()?;

    // 容差按精度匹配到算子（算子精度集合为空时视为全精度接受）。
    for op in &mut ops {
        for (dtype, tol) in &tolerances {
            if op.dtypes.is_empty() || op.dtypes.contains(dtype) {
                op.tolerance = Some(*tol);
            }
        }
    }

    Ok(OperatorSetConfig { ops })
}

/// 读入算子档案文件；文件缺失返回空清单（档案可选），解析错误带路径上报。
pub fn load_operators_file(path: &str) -> Result<OperatorSetConfig> {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return Ok(OperatorSetConfig::default());
    };
    parse_operators(&contents)
        .map_err(|cause| FrameError::Format(format!("operators {path}: {cause}")))
}

// ── 表装配 ──────────────────────────────────────────────────────────────

fn parse_operator(table: &Table) -> Result<OperatorConfig> {
    let name = extract::<String>(table, "name")
        .ok_or_else(|| FrameError::Format("operator entry missing 'name'".into()))?;
    reject_unknown(table, OPERATOR_KEYS, &format!("operator '{name}'"))?;
    let kind = extract::<String>(table, "kind").map(|raw| OpKind::from_name(&raw));
    let dtypes = typed_list(table, "dtypes", "dtype", &name, DType::from_name)?;
    let strategy = typed_list(
        table,
        "strategy",
        "strategy",
        &name,
        KernelStrategy::from_name,
    )?;
    let layout = optional_enum(table, "layout", &name, MemoryLayout::from_name)?;
    let dtype = optional_enum(table, "dtype", &name, DType::from_name)?;
    let isa = optional_enum(table, "isa", &name, IsaPreference::from_name)?.unwrap_or_default();
    let device =
        match extract::<String>(table, "device") {
            Some(raw) => Some(DeviceId::parse(&raw).ok_or_else(|| {
                FrameError::Format(format!("operator {name}: unknown device {raw}"))
            })?),
            None => None,
        };
    let bench = table_array(table, "bench")
        .into_iter()
        .map(parse_bench)
        .collect::<Result<Vec<_>>>()?;

    Ok(OperatorConfig {
        name,
        kind,
        dtypes,
        inputs: Vec::new(),
        outputs: Vec::new(),
        attrs: parse_attrs(extract::<&Table>(table, "attrs")),
        policy: KernelPolicy {
            strategy,
            tile_m: extract(table, "tile_m").unwrap_or(0),
            tile_n: extract(table, "tile_n").unwrap_or(0),
            tile_k: extract(table, "tile_k").unwrap_or(0),
            threads: extract(table, "threads").unwrap_or(0),
            isa,
        },
        device,
        dtype,
        layout,
        fallback: extract_array::<String>(table, "fallback"),
        enabled: extract::<bool>(table, "enabled").unwrap_or(true),
        tolerance: None,
        bench,
    })
}

fn parse_bench(table: &Table) -> Result<BenchSpec> {
    reject_unknown(table, BENCH_KEYS, "bench spec")?;
    Ok(BenchSpec {
        name: extract::<String>(table, "name").unwrap_or_default(),
        m: extract(table, "m").unwrap_or(0),
        k: extract(table, "k").unwrap_or(0),
        n: extract(table, "n").unwrap_or(0),
        fill: extract(table, "fill").unwrap_or(0.0),
        sample_size: extract(table, "sample_size").unwrap_or(100),
        measure_secs: extract(table, "measure_secs").unwrap_or(5.0),
        ops: extract(table, "ops").unwrap_or(0),
        bytes: extract(table, "bytes").unwrap_or(0),
    })
}

fn parse_attrs(table: Option<&Table>) -> AttrMap {
    let mut attrs = AttrMap::default();
    let Some(table) = table else {
        return attrs;
    };
    for (key, value) in table {
        if let Some(attr) = attr_value(value) {
            attrs.set(key.clone(), attr);
        }
    }
    attrs
}

fn attr_value(value: &Value) -> Option<AttrValue> {
    match value {
        Value::Integer(v) => Some(AttrValue::I64(*v)),
        Value::Float(v) => Some(AttrValue::F32(*v as f32)),
        Value::Boolean(v) => Some(AttrValue::Bool(*v)),
        Value::String(v) => Some(AttrValue::Str(v.clone())),
        Value::Array(arr) => {
            let dims = arr
                .iter()
                .filter_map(Value::as_integer)
                .filter_map(|v| usize::try_from(v).ok())
                .collect();
            Some(AttrValue::Shape(dims))
        }
        Value::Table(_) | Value::Datetime(_) => None,
    }
}

fn parse_tolerances(table: Option<&Table>) -> Result<HashMap<DType, ToleranceSpec>> {
    let mut map = HashMap::new();
    let Some(table) = table else {
        return Ok(map);
    };
    for (name, value) in table {
        let Some(tol_table) = value.as_table() else {
            continue;
        };
        let dtype = DType::from_name(name)
            .ok_or_else(|| FrameError::Format(format!("tolerance: unknown dtype {name}")))?;
        reject_unknown(tol_table, TOLERANCE_KEYS, &format!("tolerance '{name}'"))?;
        let atol = extract(tol_table, "atol").unwrap_or(ToleranceSpec::default().atol);
        let rtol = extract(tol_table, "rtol").unwrap_or(ToleranceSpec::default().rtol);
        map.insert(dtype, ToleranceSpec { atol, rtol });
    }
    Ok(map)
}

/// 字符串数组 → 枚举清单；未知名报错。
fn typed_list<T>(
    table: &Table,
    key: &str,
    marker: &str,
    owner: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Vec<T>> {
    extract_array::<String>(table, key)
        .iter()
        .map(|name| {
            parse(name).ok_or_else(|| {
                FrameError::Format(format!("operator {owner}: unknown {marker} {name}"))
            })
        })
        .collect()
}

/// 单值可选枚举字段；缺失返回 `None`，未知名报错。
fn optional_enum<T>(
    table: &Table,
    key: &str,
    owner: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Option<T>> {
    match extract::<String>(table, key) {
        Some(name) => Ok(Some(parse(&name).ok_or_else(|| {
            FrameError::Format(format!("operator {owner}: unknown {key} {name}"))
        })?)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
[tolerance.f32]
atol = 1e-5
rtol = 1e-5

[[operator]]
name = "matmul"
kind = "matmul"
dtypes = ["f32", "i32"]
enabled = true
strategy = ["reference", "blas"]
tile_m = 32
tile_n = 32
tile_k = 32
threads = 4
isa = "avx2"

[operator.attrs]
eps = 1e-5
heads = 8

[[operator.bench]]
name = "square_256"
m = 256
k = 256
n = 256
fill = 0.0
sample_size = 100
measure_secs = 5.0
ops = 16777216
bytes = 786432

[[operator]]
name = "moe_route_v2"
fallback = ["matmul"]
dtype = "f32"
layout = "row_major"
"#;

    crate::rstest!(archive_parse_operators, [] {
        let set = parse_operators(SAMPLE).expect("sample archive parses");
        assert_eq!(set.ops.len(), 2);
        let matmul = set.get("matmul").expect("matmul present");
        assert_eq!(matmul.dtypes, vec![DType::F32, DType::I32]);
        assert_eq!(
            matmul.policy.strategy,
            vec![KernelStrategy::Reference, KernelStrategy::Blas]
        );
        assert_eq!(matmul.policy.tile_m, 32);
        assert_eq!(matmul.policy.isa, IsaPreference::Avx2);
        assert_eq!(matmul.attrs.f32("eps"), Some(1e-5));
        assert_eq!(matmul.attrs.i64("heads"), Some(8));
        assert!(matmul.tolerance.is_some());
        assert_eq!(matmul.bench.len(), 1);

        let route = set.get("moe_route_v2").expect("route present");
        assert_eq!(route.fallback, vec!["matmul"]);
        assert_eq!(route.layout, Some(MemoryLayout::RowMajor));
    });

    crate::rstest!(archive_rejects_unknown_dtype, [] {
        let bad = r#"[[operator]]
name = "x"
dtypes = ["f99"]
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_operator_key, [] {
        let bad = r#"[[operator]]
name = "x"
typo_field = 1
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_bench_key, [] {
        let bad = r#"[[operator]]
name = "x"
[[operator.bench]]
name = "b"
duration = 5.0
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_tolerance_key, [] {
        let bad = r#"
[tolerance.f32]
abstol = 1e-5
"#;
        assert!(parse_operators(bad).is_err());
    });

    crate::rstest!(archive_rejects_unknown_root_key, [] {
        let bad = r#"
unknown_section = 1
[[operator]]
name = "x"
"#;
        assert!(parse_operators(bad).is_err());
    });
}
