//! 基准报告归档与跨次对比：自研 measure（lat/thr）报告行，外加 criterion 迭代均值（cmean）。
//!
//! 分层：[`parse_line`] / [`compare`] / [`scan_criterion`] 为无 IO 纯函数，规则可在测试树
//! 直接复核；归档读写是薄持久化层。criterion 基线由 criterion 自管 `target/criterion` 目录，
//! 本模块只读其 `estimates.json` 回灌均值，不介入 criterion 自身基线比对。归档落在 gitignore
//! 的 target 下，不入库；每次运行全量覆写，不追加重复行。
//!
//! 指标口径：延迟与迭代均值统一取纳秒（越小越好），吞吐统一取 ops/s（越大越好）；基线缺失
//! 视为首跑，只建档不报回归。跨机器数值不可直接比较，基线须绑定同一画像解读。criterion
//! 迭代均值与自研 p999 尾延迟是不同统计量，分属 `cmean` 与 `lat` 类别，不混用同一口径解读。

use std::collections::HashMap;
use std::path::Path;

/// 基准类别：延迟/迭代均值（越小越好）或吞吐（越大越好）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BenchKind {
    /// 延迟档：主指标为 p999 纳秒。
    Latency,
    /// 吞吐档：主指标为单流 ops/s。
    Throughput,
    /// criterion 迭代均值档：主指标为 `mean.point_estimate` 纳秒。
    ///
    /// 与 [`BenchKind::Latency`] 同属越小越好方向，但统计量不同（迭代均值 vs 尾延迟
    /// p999），故独立成类，不共用同一容差口径解读。
    Cmean,
}

impl BenchKind {
    /// TSV 与报告用的短标签：`lat` / `thr` / `cmean`。
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Latency => "lat",
            Self::Throughput => "thr",
            Self::Cmean => "cmean",
        }
    }

    /// 指标方向是否越小越好；吞吐越大越好，其余两类越小越好。
    fn lower_is_better(self) -> bool {
        !matches!(self, Self::Throughput)
    }

    /// 由 TSV 短标签还原类别；未知标签返回 `None`。
    fn from_label(label: &str) -> Option<Self> {
        match label {
            "lat" => Some(Self::Latency),
            "thr" => Some(Self::Throughput),
            "cmean" => Some(Self::Cmean),
            _ => None,
        }
    }
}

/// 单条基准主指标记录；`primary` 口径随 [`BenchKind`] 确定。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BenchRecord {
    /// 基准用例标识，对齐报告行首的 `[id]`。
    pub(crate) id: String,
    /// 指标类别。
    pub(crate) kind: BenchKind,
    /// 主指标数值：延迟/迭代均值纳秒或吞吐 ops/s。
    pub(crate) primary: f64,
}

/// 一条回归告警：当前值相对基线越出容差比例。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Regression {
    /// 回归用例标识。
    pub(crate) id: String,
    /// 指标类别。
    pub(crate) kind: BenchKind,
    /// 基线主指标。
    pub(crate) baseline: f64,
    /// 当前主指标。
    pub(crate) current: f64,
    /// 当前/基线比值；延迟/均值 >1 变慢，吞吐 <1 变慢。
    pub(crate) ratio: f64,
}

/// 解析一条报告行；非自研 lat/thr 行（criterion 区间行、测试框架噪声行）返回 `None`。
///
/// 延迟行形如 `[id] min=.. mean=.. p50=.. p95=.. p99=.. p999=..`，主指标取 `p999`，
/// 缺档时回退 `mean`；吞吐行形如 `[id] <ops> ops/s <gib> GiB/s`，主指标取 ops/s。
pub(crate) fn parse_line(line: &str) -> Option<BenchRecord> {
    let line = line.trim();
    let id = line.strip_prefix('[')?.split(']').next()?;
    let body = line.split(']').nth(1)?;

    if body.contains("ops/s") {
        let ops = body.split_whitespace().next()?.parse::<f64>().ok()?;
        return Some(BenchRecord {
            id: id.to_owned(),
            kind: BenchKind::Throughput,
            primary: ops,
        });
    }

    let duration = pick_duration(body, "p999").or_else(|| pick_duration(body, "mean"))?;
    Some(BenchRecord {
        id: id.to_owned(),
        kind: BenchKind::Latency,
        primary: duration,
    })
}

/// 从行内取 `{key}={duration}` 片段并换算纳秒；缺片段或单位非法返回 `None`。
fn pick_duration(body: &str, key: &str) -> Option<f64> {
    let token = body.split_whitespace().find_map(|slot| {
        let (name, value) = slot.split_once('=')?;
        (name == key).then_some(value)
    })?;
    duration_nanos(token)
}

/// 时长 token（`125ns` / `1.4µs` / `2.4ms` / `1.0s`）换算纳秒；单位未知返回 `None`。
fn duration_nanos(token: &str) -> Option<f64> {
    let unit_start = token.find(|ch: char| {
        !ch.is_ascii_digit() && ch != '.' && ch != 'e' && ch != 'E' && ch != '-' && ch != '+'
    })?;
    let (number, unit) = token.split_at(unit_start);
    let value: f64 = number.parse().ok()?;
    let scale = match unit {
        "ns" => 1.0,
        "µs" => 1_000.0,
        "ms" => 1_000_000.0,
        "s" => 1_000_000_000.0,
        _ => return None,
    };
    Some(value * scale)
}

/// 从 criterion `estimates.json` 文本提取 `mean.point_estimate`（纳秒）。
///
/// 归档侧只取这一条标量路径，不跑完整 JSON 文法：定位 `"mean"` 块区间（到下一并列键
/// `"median"` 为止），在区间内取首个 `"point_estimate"` 数值。缺档、字段缺失、非有限或
/// 非正值一律返回 `None`——解析脆弱性隔离在归档侧，schema 漂移时跳过建档而非报错阻断。
pub(crate) fn extract_mean_nanos(text: &str) -> Option<f64> {
    let mean_start = text.find("\"mean\"")?;
    let block_end = text[mean_start..]
        .find("\"median\"")
        .map(|offset| mean_start + offset)
        .unwrap_or(text.len());
    let block = &text[mean_start..block_end];

    let value_start = block.find("\"point_estimate\"")?;
    let after = &block[value_start + "\"point_estimate\"".len()..];
    let colon = after.find(':')?;
    let digits = after[colon + 1..]
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit() || matches!(ch, '.' | 'e' | 'E' | '-' | '+'))
        .collect::<String>();
    let value: f64 = digits.parse().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
}

/// 扫描 criterion 产物目录，把每个基准的迭代均值纳秒收为 [`BenchKind::Cmean`] 记录。
///
/// 目录布局 `<dir>/<id>/new/estimates.json`；缺 `new` 回退 `base`。目录缺失、条目不可读或
/// 估计提取失败均跳过，不返回错误、不阻断基准阶段。`id` 取产物目录名。
pub(crate) fn scan_criterion(dir: &Path) -> Vec<BenchRecord> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| {
            let id = entry.file_name().to_string_lossy().into_owned();
            let estimates = entry.path().join("new/estimates.json");
            let estimates = if estimates.exists() {
                estimates
            } else {
                entry.path().join("base/estimates.json")
            };
            let text = std::fs::read_to_string(estimates).ok()?;
            let primary = extract_mean_nanos(&text)?;
            Some(BenchRecord {
                id,
                kind: BenchKind::Cmean,
                primary,
            })
        })
        .collect()
}

/// 按容差比例比对当前与基线：延迟 `current/baseline > 1 + limit`、吞吐 `current/baseline < 1 - limit`
/// 记为回归。基线缺失、非有限值或基线非正跳过，不产生误报。
pub(crate) fn compare(
    current: &[BenchRecord],
    baseline: &[BenchRecord],
    limit: f64,
) -> Vec<Regression> {
    let indexed: HashMap<&str, &BenchRecord> = baseline
        .iter()
        .map(|record| (record.id.as_str(), record))
        .collect();

    current
        .iter()
        .filter_map(|record| {
            let old = indexed.get(record.id.as_str())?;
            if !record.primary.is_finite() || !old.primary.is_finite() || old.primary <= 0.0 {
                return None;
            }
            let ratio = record.primary / old.primary;
            let degraded = if record.kind.lower_is_better() {
                ratio > 1.0 + limit
            } else {
                ratio < 1.0 - limit
            };
            degraded.then_some(Regression {
                id: record.id.clone(),
                kind: record.kind,
                baseline: old.primary,
                current: record.primary,
                ratio,
            })
        })
        .collect()
}

/// 读取归档 TSV；文件缺失或不可读返回空列表（首跑口径）。
pub(crate) fn read_archive(path: &Path) -> Vec<BenchRecord> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines().skip(1).filter_map(parse_row).collect()
}

/// 全量覆写归档 TSV；建父目录，表头固定为 `id`、`kind`、`primary` 三列。
pub(crate) fn write_archive(path: &Path, records: &[BenchRecord]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut body = String::from("id\tkind\tprimary\n");
    for record in records {
        body.push_str(&record.id);
        body.push('\t');
        body.push_str(record.kind.label());
        body.push('\t');
        body.push_str(&format!("{:.6}", record.primary));
        body.push('\n');
    }
    std::fs::write(path, body)
}

/// 解析一行 TSV 记录；表头与非法行返回 `None`。
fn parse_row(line: &str) -> Option<BenchRecord> {
    let mut columns = line.split('\t');
    let id = columns.next()?.to_owned();
    let kind = BenchKind::from_label(columns.next()?)?;
    let primary = columns.next()?.parse::<f64>().ok()?;
    Some(BenchRecord { id, kind, primary })
}

/// 归档编排：自研报告行与 criterion 迭代均值记录合并后统一比对、覆写归档。
///
/// 两类记录统计量不同（p999 尾延迟 / 迭代均值），按类别独立建档、独立判回归；同 `id` 且
/// 同类别时自研记录优先，criterion 记录仅补充缺失项。
pub(crate) fn archive_with_criterion(
    text: &str,
    criterion_dir: &str,
    archive_dir: &str,
    limit: f64,
) -> Vec<Regression> {
    let mut current: Vec<BenchRecord> = text.lines().filter_map(parse_line).collect();
    for record in scan_criterion(Path::new(criterion_dir)) {
        let duplicated = current
            .iter()
            .any(|existing| existing.id == record.id && existing.kind == record.kind);
        if !duplicated {
            current.push(record);
        }
    }
    persist(&current, archive_dir, limit)
}

/// 读旧基线比对当前记录，覆写新归档；归档写入失败不阻断。
fn persist(current: &[BenchRecord], archive_dir: &str, limit: f64) -> Vec<Regression> {
    let path = Path::new(archive_dir).join("measure.tsv");
    let baseline = read_archive(&path);
    let regressions = compare(current, &baseline, limit);
    let _ = write_archive(&path, current);
    regressions
}
