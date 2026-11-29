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

use crate::config::operator::{
    BenchSpec, KernelPolicy, KernelStrategy, OperatorConfig, OperatorSetConfig, TensorSpec,
    ToleranceSpec,
};
use crate::device::framework::CapabilityFlag;
use crate::device::{DeviceId, IsaPreference};
use crate::dtype::DType;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::std::convert::FromSource;
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use crate::std::toml::{self, extract, extract_array, table_array, Table, Value};
use std::collections::HashMap;

/// 根表允许的顶层键；其余键拒绝，避免拼写漂移被静默吞掉。
const ROOT_KEYS: &[&str] = &["operator", "tolerance", "meta"];
/// 算子条目允许的键。
const OPERATOR_KEYS: &[&str] = &[
    "name", "kind", "dtypes", "requires", "enabled", "fallback", "device", "dtype", "layout",
    "strategy", "tile_m", "tile_n", "tile_k", "threads", "isa", "attrs", "bench", "inputs",
    "outputs",
];
/// 张量签名槽位允许的键。
const SPEC_KEYS: &[&str] = &["dims", "dtype", "layout"];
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

/// 解析算子清单档案文本（标准 TOML）。
///
/// # Errors
///
/// TOML 语法非法、必填 `name` 缺失、精度 / 策略 / 布局 / 设备名无法解析，或数值字段类型
/// 不符时返回 [`FrameError::Format`]。
pub fn parse_operators(text: &str) -> Result<OperatorSetConfig> {
    let root = toml::parse(text)?;
    toml::reject_unknown(&root, ROOT_KEYS, "operator archive")?;
    crate::config::meta::validate_meta(extract::<&Table>(&root, "meta"), "operator archive")?;
    let tolerances = parse_tolerances(extract::<&Table>(&root, "tolerance"))?;

    let mut ops: Vec<OperatorConfig> = table_array(&root, "operator")
        .iter()
        .map(|table| parse_operator(table))
        .collect::<Result<Vec<_>>>()?;

    // 容差按精度关联到算子：精度集合非空时仅收交集，空集合视为全精度接受；
    // 按键筛选，不依赖 HashMap 迭代序覆盖单值。
    for op in &mut ops {
        op.tolerances = if op.dtypes.is_empty() {
            tolerances.clone()
        } else {
            tolerances
                .iter()
                .filter(|(dtype, _)| op.dtypes.contains(dtype))
                .map(|(dtype, tol)| (*dtype, *tol))
                .collect()
        };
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

/// 按键取标量；缺失或类型不符回退默认值。类型由目标字段回推。
fn extract_or<'a, T: FromSource<'a, Value>>(table: &'a Table, key: &str, default: T) -> T {
    extract(table, key).unwrap_or(default)
}

fn parse_operator(table: &Table) -> Result<OperatorConfig> {
    let name = toml::required_str(table, "name", "operator")?;
    toml::reject_unknown(table, OPERATOR_KEYS, &format!("operator '{name}'"))?;
    let kind = extract::<String>(table, "kind").map(|raw| OpKind::from_name(&raw));
    let dtypes = toml::enum_list(table, "dtypes", &name, "dtype", DType::from_name)?;
    let requires = toml::enum_list(
        table,
        "requires",
        &name,
        "capability",
        CapabilityFlag::from_name,
    )?;
    let strategy = toml::enum_list(
        table,
        "strategy",
        &name,
        "strategy",
        KernelStrategy::from_name,
    )?;
    let layout = toml::enum_opt(table, "layout", &name, MemoryLayout::from_name)?;
    let dtype = toml::enum_opt(table, "dtype", &name, DType::from_name)?;
    let isa = toml::enum_opt(table, "isa", &name, IsaPreference::from_name)?.unwrap_or_default();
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
    let inputs = parse_specs(table, "inputs", &name)?;
    let outputs = parse_specs(table, "outputs", &name)?;

    Ok(OperatorConfig {
        name,
        kind,
        dtypes,
        requires,
        inputs,
        outputs,
        attrs: parse_attrs(extract::<&Table>(table, "attrs")),
        policy: KernelPolicy {
            strategy,
            tile_m: extract_or(table, "tile_m", 0),
            tile_n: extract_or(table, "tile_n", 0),
            tile_k: extract_or(table, "tile_k", 0),
            threads: extract_or(table, "threads", 0),
            isa,
        },
        device,
        dtype,
        layout,
        fallback: extract_array::<String>(table, "fallback"),
        enabled: extract::<bool>(table, "enabled").unwrap_or(true),
        tolerances: HashMap::new(),
        bench,
    })
}

/// 解析张量签名槽位清单（`inputs` / `outputs` 行内表数组或嵌套表数组）；秩由 `dims` 长度派生，
/// `dims` 留空表示各轴长度不限，仅对账秩/精度/布局。
fn parse_specs(table: &Table, key: &str, owner: &str) -> Result<Vec<TensorSpec>> {
    table_array(table, key)
        .iter()
        .map(|spec| {
            toml::reject_unknown(spec, SPEC_KEYS, &format!("{owner} {key}"))?;
            let dims = extract_array::<usize>(spec, "dims");
            let dtype = toml::enum_opt(spec, "dtype", owner, DType::from_name)?;
            let layout = toml::enum_opt(spec, "layout", owner, MemoryLayout::from_name)?;
            Ok(TensorSpec {
                rank: dims.len(),
                dims,
                dtype,
                layout,
            })
        })
        .collect()
}

fn parse_bench(table: &Table) -> Result<BenchSpec> {
    toml::reject_unknown(table, BENCH_KEYS, "bench spec")?;
    Ok(BenchSpec {
        name: extract_or(table, "name", String::new()),
        m: extract_or(table, "m", 0),
        k: extract_or(table, "k", 0),
        n: extract_or(table, "n", 0),
        fill: extract_or(table, "fill", 0.0),
        sample_size: extract_or(table, "sample_size", 100),
        measure_secs: extract_or(table, "measure_secs", 5.0),
        ops: extract_or(table, "ops", 0),
        bytes: extract_or(table, "bytes", 0),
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
        toml::reject_unknown(tol_table, TOLERANCE_KEYS, &format!("tolerance '{name}'"))?;
        let atol = extract_or(tol_table, "atol", ToleranceSpec::default().atol);
        let rtol = extract_or(tol_table, "rtol", ToleranceSpec::default().rtol);
        map.insert(dtype, ToleranceSpec { atol, rtol });
    }
    Ok(map)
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
requires = ["tensor_core"]
enabled = true
strategy = ["reference", "blas"]
tile_m = 32
tile_n = 32
tile_k = 32
threads = 4
isa = "avx2"
inputs = [
    { dims = [2, 2], dtype = "f32" },
    { dims = [2, 2], dtype = "f32" },
]
outputs = [{ dims = [2, 2], dtype = "f32" }]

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
        assert_eq!(matmul.requires, vec![CapabilityFlag::TensorCore]);
        assert_eq!(matmul.policy.isa, IsaPreference::Avx2);
        assert_eq!(matmul.attrs.f32("eps"), Some(1e-5));
        assert_eq!(matmul.attrs.i64("heads"), Some(8));
        assert_eq!(matmul.inputs.len(), 2);
        assert_eq!(matmul.inputs[0].rank, 2);
        assert_eq!(matmul.inputs[0].dims, vec![2, 2]);
        assert_eq!(matmul.inputs[0].dtype, Some(DType::F32));
        assert_eq!(matmul.outputs.len(), 1);
        assert_eq!(matmul.outputs[0].dims, vec![2, 2]);
        assert!(matmul.tolerances.contains_key(&DType::F32));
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

    crate::rstest!(archive_rejects_unknown_capability, [] {
        let bad = r#"[[operator]]
name = "x"
requires = ["tensor_turbo"]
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

    crate::rstest!(archive_rejects_unknown_spec_key, [] {
        let bad = r#"[[operator]]
name = "x"
inputs = [{ dims = [2, 2], shape = "row" }]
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
