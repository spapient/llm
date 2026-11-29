//! 算子行式档案：清单 / 内核策略 / 容差 / 基准档的零依赖解析与渲染。
//!
//! 参考内核层的 TOML 档案把 `[kernel]` 策略段留作未读预留；本模块把同样的信息落成
//! **typed struct ↔ 档案文本双向 round-trip**：
//!
//! - [`parse_operators`]：行式文本 → [`OperatorSetConfig`]，未知精度 / 策略 / 布局名
//!   在解析期报错，不把拼写漂移带进运行时；
//! - [`render_operators`]：配置清单 → 规范文本，便于版本比对、代码审查与跨仓同步；
//! - 解析结果在装配前再过 [`crate::config::Config::validate`]（回退存在性、环路、策略不变量）。
//!
//! 档案子集刻意保持窄：算子签名、策略、容差、基准档；参考张量用例属测试层，由测试
//! 档案单独承载，不在此解析。

use crate::config::operator::{BenchSpec, OperatorConfig, OperatorSetConfig, ToleranceSpec};
use crate::config::policy::{KernelPolicy, KernelStrategy};
use crate::device::{DeviceId, IsaPreference};
use crate::dtype::DType;
use crate::prof::operator::{AttrMap, AttrValue};
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use std::collections::HashMap;

/// 解析期区段。
enum Section {
    None,
    Operator(usize),
    Bench(String, BenchSpec),
    Tolerance(DType),
}

/// 解析算子清单档案。
///
/// # Errors
///
/// 区段头未知、必填 `name` 缺失、精度 / 策略 / 布局 / 设备名无法解析，或数值字段格式
/// 非法时返回 [`FrameError::Format`]。
pub fn parse_operators(text: &str) -> Result<OperatorSetConfig> {
    let mut ops: Vec<OperatorConfig> = Vec::new();
    let mut benches: Vec<(String, BenchSpec)> = Vec::new();
    let mut tolerances: HashMap<DType, ToleranceSpec> = HashMap::new();
    let mut section = Section::None;

    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if let Some(header) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            // 区段切换前先把上一条基准档落盘。
            flush_bench(&mut section, &mut benches);
            section = match header.trim() {
                "operator" => {
                    ops.push(default_op());
                    Section::Operator(ops.len() - 1)
                }
                bench if bench.starts_with("bench ") => Section::Bench(
                    bench["bench ".len()..].trim().to_string(),
                    BenchSpec {
                        name: String::new(),
                        m: 0,
                        k: 0,
                        n: 0,
                        fill: 0.0,
                        sample_size: 100,
                        measure_secs: 5.0,
                        ops: 0,
                        bytes: 0,
                    },
                ),
                tol if tol.starts_with("tolerance ") => {
                    let dtype = DType::from_name(tol["tolerance ".len()..].trim())
                        .ok_or_else(|| format_err(line_no, "unknown dtype in tolerance"))?;
                    Section::Tolerance(dtype)
                }
                other => return Err(format_err(line_no, &format!("unknown section [{other}]"))),
            };
            continue;
        }

        let (key, value) = split_key_value(line, line_no)?;
        match section {
            Section::Operator(index) => apply_operator(&mut ops[index], key, value, line_no)?,
            Section::Bench(_, ref mut bench) => parse_bench(bench, key, value, line_no)?,
            Section::Tolerance(dtype) => {
                let entry = tolerances.entry(dtype).or_default();
                match key {
                    "atol" => entry.atol = parse_f32(value, line_no)?,
                    "rtol" => entry.rtol = parse_f32(value, line_no)?,
                    other => {
                        return Err(format_err(
                            line_no,
                            &format!("unknown tolerance key {other}"),
                        ))
                    }
                }
            }
            Section::None => return Err(format_err(line_no, "key-value before any section")),
        }
    }
    flush_bench(&mut section, &mut benches);

    // 基准档按归属算子名并入；容差按精度匹配到算子（算子精度集合为空时视为全精度接受）。
    for (owner, bench) in benches {
        if let Some(op) = ops.iter_mut().find(|o| o.name == owner) {
            op.bench.push(bench);
        }
    }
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

/// 把算子清单渲染为规范行式文本。
pub fn render_operators(set: &OperatorSetConfig) -> String {
    let mut out = String::new();
    for op in &set.ops {
        out.push_str("[operator]\n");
        out.push_str(&format!("name = {}\n", op.name));
        if let Some(kind) = &op.kind {
            out.push_str(&format!("kind = {}\n", kind.as_str()));
        }
        if !op.dtypes.is_empty() {
            let list = op.dtypes.iter().map(DType::as_str).collect::<Vec<_>>();
            out.push_str(&format!("dtypes = {}\n", list.join(", ")));
        }
        out.push_str(&format!("enabled = {}\n", op.enabled));
        if !op.fallback.is_empty() {
            out.push_str(&format!("fallback = {}\n", op.fallback.join(", ")));
        }
        if let Some(device) = &op.device {
            out.push_str(&format!("device = {device}\n"));
        }
        if let Some(dtype) = op.dtype {
            out.push_str(&format!("dtype = {}\n", dtype.as_str()));
        }
        if let Some(layout) = op.layout {
            out.push_str(&format!("layout = {}\n", layout.as_str()));
        }
        if !op.policy.strategy.is_empty() {
            let list = op
                .policy
                .strategy
                .iter()
                .map(KernelStrategy::as_str)
                .collect::<Vec<_>>();
            out.push_str(&format!("strategy = {}\n", list.join(", ")));
        }
        out.push_str(&format!("tile_m = {}\n", op.policy.tile_m));
        out.push_str(&format!("tile_n = {}\n", op.policy.tile_n));
        out.push_str(&format!("tile_k = {}\n", op.policy.tile_k));
        out.push_str(&format!("threads = {}\n", op.policy.threads));
        out.push_str(&format!("isa = {}\n", op.policy.isa.as_str()));
        for (key, value) in op.attrs.entries() {
            if let Some(line) = render_attr(key, value) {
                out.push_str(&line);
                out.push('\n');
            }
        }
        if let Some(tol) = op.tolerance {
            out.push_str(&format!("atol = {}\n", tol.atol));
            out.push_str(&format!("rtol = {}\n", tol.rtol));
        }
        for bench in &op.bench {
            out.push_str(&format!("[bench {}]\n", op.name));
            out.push_str(&format!("name = {}\n", bench.name));
            out.push_str(&format!("m = {}\n", bench.m));
            out.push_str(&format!("k = {}\n", bench.k));
            out.push_str(&format!("n = {}\n", bench.n));
            out.push_str(&format!("fill = {}\n", bench.fill));
            out.push_str(&format!("sample_size = {}\n", bench.sample_size));
            out.push_str(&format!("measure_secs = {}\n", bench.measure_secs));
            out.push_str(&format!("ops = {}\n", bench.ops));
            out.push_str(&format!("bytes = {}\n", bench.bytes));
        }
        out.push('\n');
    }
    out
}

// ── 解析内部 ──────────────────────────────────────────────────────────

fn default_op() -> OperatorConfig {
    OperatorConfig {
        name: String::new(),
        kind: None,
        dtypes: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        attrs: AttrMap::default(),
        policy: KernelPolicy::default(),
        device: None,
        dtype: None,
        layout: None,
        fallback: Vec::new(),
        enabled: true,
        tolerance: None,
        bench: Vec::new(),
    }
}

fn apply_operator(op: &mut OperatorConfig, key: &str, value: &str, line_no: usize) -> Result<()> {
    match key {
        "name" => op.name = value.to_string(),
        "kind" => op.kind = Some(crate::prof::operator::OpKind::from_name(value)),
        "dtypes" => {
            op.dtypes = parse_list(value, DType::from_name)
                .ok_or_else(|| format_err(line_no, "unknown dtype in dtypes"))?;
        }
        "enabled" => op.enabled = parse_bool(value, line_no)?,
        "fallback" => {
            op.fallback = split_csv(value).into_iter().map(str::to_string).collect();
        }
        "device" => {
            op.device =
                Some(DeviceId::parse(value).ok_or_else(|| format_err(line_no, "unknown device"))?);
        }
        "dtype" => {
            op.dtype =
                Some(DType::from_name(value).ok_or_else(|| format_err(line_no, "unknown dtype"))?);
        }
        "layout" => {
            op.layout = Some(
                MemoryLayout::from_name(value)
                    .ok_or_else(|| format_err(line_no, "unknown layout"))?,
            );
        }
        "strategy" => {
            op.policy.strategy = parse_list(value, KernelStrategy::from_name)
                .ok_or_else(|| format_err(line_no, "unknown strategy"))?;
        }
        "tile_m" => op.policy.tile_m = parse_usize(value, line_no)?,
        "tile_n" => op.policy.tile_n = parse_usize(value, line_no)?,
        "tile_k" => op.policy.tile_k = parse_usize(value, line_no)?,
        "threads" => op.policy.threads = parse_usize(value, line_no)?,
        "isa" => {
            op.policy.isa = IsaPreference::from_name(value)
                .ok_or_else(|| format_err(line_no, "unknown isa"))?;
        }
        "atol" | "rtol" => {
            let tol = op.tolerance.get_or_insert(ToleranceSpec::default());
            if key == "atol" {
                tol.atol = parse_f32(value, line_no)?;
            } else {
                tol.rtol = parse_f32(value, line_no)?;
            }
        }
        other if other.starts_with("attr.") => {
            let attr_key = other["attr.".len()..].to_string();
            op.attrs.set(attr_key, parse_attr(value));
        }
        other => {
            return Err(format_err(
                line_no,
                &format!("unknown operator key {other}"),
            ))
        }
    }
    Ok(())
}

/// 把一条基准档从当前区段落盘到待并入清单。
fn flush_bench(section: &mut Section, benches: &mut Vec<(String, BenchSpec)>) {
    if let Section::Bench(owner, bench) = std::mem::replace(section, Section::None) {
        benches.push((owner, bench));
    }
}

/// 解析基准档字段并累积到当前档；字段缺失由默认值兜底。
fn parse_bench(bench: &mut BenchSpec, key: &str, value: &str, line_no: usize) -> Result<()> {
    match key {
        "name" => bench.name = value.to_string(),
        "m" => bench.m = parse_usize(value, line_no)?,
        "k" => bench.k = parse_usize(value, line_no)?,
        "n" => bench.n = parse_usize(value, line_no)?,
        "fill" => bench.fill = parse_f32(value, line_no)?,
        "sample_size" => bench.sample_size = parse_usize(value, line_no)?,
        "measure_secs" => bench.measure_secs = parse_f32(value, line_no)?,
        "ops" => {
            bench.ops = value
                .parse()
                .map_err(|_| format_err(line_no, "ops overflow"))?
        }
        "bytes" => {
            bench.bytes = value
                .parse()
                .map_err(|_| format_err(line_no, "bytes overflow"))?
        }
        _ => return Err(format_err(line_no, &format!("unknown bench key {key}"))),
    }
    Ok(())
}

/// 属性条目回写文本；结构形状值档案行式语法不可重建，回环时跳过。
fn render_attr(key: &str, value: &AttrValue) -> Option<String> {
    let text = match value {
        AttrValue::I64(v) => format!("{v}"),
        AttrValue::F32(v) => {
            let mut text = format!("{v}");
            if !text.contains('.') && !text.contains('e') && !text.contains('E') {
                text.push_str(".0");
            }
            text
        }
        AttrValue::Bool(v) => format!("{v}"),
        AttrValue::Str(v) => v.clone(),
        AttrValue::Shape(_) => return None,
    };
    Some(format!("attr.{key} = {text}"))
}

fn parse_attr(value: &str) -> AttrValue {
    if let Ok(v) = value.parse::<i64>() {
        return AttrValue::I64(v);
    }
    if let Ok(v) = value.parse::<f32>() {
        return AttrValue::F32(v);
    }
    if let Ok(v) = value.parse::<bool>() {
        return AttrValue::Bool(v);
    }
    AttrValue::Str(value.to_string())
}

fn split_key_value(line: &str, line_no: usize) -> Result<(&str, &str)> {
    let Some((key, value)) = line.split_once('=') else {
        return Err(format_err(line_no, "expected key = value"));
    };
    Ok((key.trim(), value.trim()))
}

fn split_csv(value: &str) -> Vec<&str> {
    value
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_list<T>(value: &str, parse: fn(&str) -> Option<T>) -> Option<Vec<T>> {
    split_csv(value).iter().map(|s| parse(s)).collect()
}

fn parse_bool(value: &str, line_no: usize) -> Result<bool> {
    value
        .parse::<bool>()
        .map_err(|_| format_err(line_no, "expected bool"))
}

fn parse_usize(value: &str, line_no: usize) -> Result<usize> {
    value
        .parse::<usize>()
        .map_err(|_| format_err(line_no, "expected usize"))
}

fn parse_f32(value: &str, line_no: usize) -> Result<f32> {
    value
        .parse::<f32>()
        .map_err(|_| format_err(line_no, "expected f32"))
}

fn format_err(line_no: usize, message: &str) -> FrameError {
    FrameError::Format(format!("archive line {line_no}: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r"# 算子档案样例
[operator]
name = matmul
kind = matmul
dtypes = f32, i32
enabled = true
strategy = reference, blas
tile_m = 32
tile_n = 32
tile_k = 32
threads = 4
isa = avx2
attr.eps = 1e-5
attr.heads = 8

[tolerance f32]
atol = 1e-5
rtol = 1e-5

[bench matmul]
name = square_256
m = 256
k = 256
n = 256
fill = 0.0
sample_size = 100
measure_secs = 5.0
ops = 16777216
bytes = 786432

[operator]
name = moe_route_v2
fallback = matmul
dtype = f32
layout = row_major
";

    crate::rstest!(archive_parse_operators, [] {
        let set = parse_operators(SAMPLE).expect("sample archive parses");
        assert_eq!(set.ops.len(), 2);
        let matmul = set.get("matmul").expect("matmul present");
        assert_eq!(matmul.dtypes, vec![DType::F32, DType::I32]);
        assert_eq!(matmul.policy.strategy, vec![KernelStrategy::Reference, KernelStrategy::Blas]);
        assert_eq!(matmul.policy.tile_m, 32);
        assert_eq!(matmul.policy.isa, IsaPreference::Avx2);
        assert!(matmul.tolerance.is_some());
        assert_eq!(matmul.bench.len(), 1);

        let route = set.get("moe_route_v2").expect("route present");
        assert_eq!(route.fallback, vec!["matmul"]);
        assert_eq!(route.layout, Some(MemoryLayout::RowMajor));
    });

    crate::rstest!(archive_round_trip, [] {
        let set = parse_operators(SAMPLE).expect("parse");
        let rendered = render_operators(&set);
        let back = parse_operators(&rendered).expect("rendered archive parses back");
        assert_eq!(back.ops.len(), set.ops.len());
        for original in &set.ops {
            let restored = back.get(&original.name).expect("name survives");
            assert_eq!(restored.fallback, original.fallback);
            assert_eq!(restored.dtypes, original.dtypes);
            assert_eq!(restored.policy.strategy, original.policy.strategy);
            assert_eq!(restored.policy.tile_m, original.policy.tile_m);
            assert_eq!(restored.attrs.f32("eps"), original.attrs.f32("eps"));
            assert_eq!(restored.attrs.i64("heads"), original.attrs.i64("heads"));
        }
    });

    crate::rstest!(archive_rejects_unknown_dtype, [] {
        let bad = "[operator]\nname = x\ndtypes = f99\n";
        assert!(parse_operators(bad).is_err());
    });
}
