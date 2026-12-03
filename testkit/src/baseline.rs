//! 基准基线归档：报告行解析、TSV 建档与按容差比例的回归裁决。
//!
//! 本模块为 testkit 工具层，供 xtask 门禁编排与基准 harness 复用；不依赖 llm 运行时，
//! 也不持有设备句柄。harness 透出的报告行在此收敛为可比对的标量记录：延迟主指标取
//! p999 尾延迟（缺档回退 mean），吞吐主指标取 ops/s；基线落 `target/bench`（`target/`
//! 已 gitignore，不入库）。
//! 解析与裁决均为纯函数，IO 仅为薄封装，便于在测试树固定耗时 / 固定样本核对口径。
//!
//! 跨机器数值不可直接比较：基线绑定同一机器画像解读；容差比例按预登记档位校准。

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// 基准指标类别。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BenchKind {
    /// 延迟 / 迭代均值：越小越好。
    Latency,
    /// 吞吐速率：越大越好。
    Throughput,
}

impl BenchKind {
    /// 是否为越低越好的指标。
    pub fn lower_is_better(self) -> bool {
        matches!(self, Self::Latency)
    }

    /// TSV 短标签。
    pub fn label(self) -> &'static str {
        match self {
            Self::Latency => "lat",
            Self::Throughput => "thr",
        }
    }

    /// 由 TSV 短标签还原类别；未知标签返回 `None`。
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "lat" => Some(Self::Latency),
            "thr" => Some(Self::Throughput),
            _ => None,
        }
    }
}

/// 单条基准主指标记录；`primary` 口径随 [`BenchKind`] 确定。
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// 基准用例标识，对齐报告行首的 `[id]`。
    pub id: String,
    /// 指标类别。
    pub kind: BenchKind,
    /// 主指标数值：延迟纳秒或吞吐 ops/s。
    pub primary: f64,
}

/// 一条回归告警：当前值相对基线越出容差比例。
#[derive(Clone, Debug, PartialEq)]
pub struct Regression {
    /// 回归用例标识。
    pub id: String,
    /// 指标类别。
    pub kind: BenchKind,
    /// 基线主指标。
    pub baseline: f64,
    /// 当前主指标。
    pub current: f64,
    /// 当前 / 基线比值；延迟 / 均值 >1 变慢，吞吐 <1 变慢。
    pub ratio: f64,
}

/// 解析一条报告行；非自研 lat/thr 行（框架噪声行）返回 `None`。
///
/// 延迟行形如 `[id] min=.. mean=.. p50=.. p95=.. p99=.. p999=..`，主指标取 p999，
/// 缺档时回退 mean；吞吐行形如 `[id] <ops> ops/s <gib> GiB/s`，主指标取 ops/s。
pub fn parse_line(line: &str) -> Option<Record> {
    let line = line.trim();
    let id = line.strip_prefix('[')?.split(']').next()?;
    let body = line.split(']').nth(1)?;

    if body.contains("ops/s") {
        let ops = body.split_whitespace().next()?.parse::<f64>().ok()?;
        return Some(Record {
            id: id.to_owned(),
            kind: BenchKind::Throughput,
            primary: ops,
        });
    }

    let duration = pick_duration(body, "p999").or_else(|| pick_duration(body, "mean"))?;
    Some(Record {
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

/// 按容差比例比对当前与基线：延迟 `current/baseline > 1 + limit`、吞吐 `current/baseline < 1 - limit`
/// 记为回归。基线缺失、非有限值或基线非正跳过，不产生误报。
pub fn compare(current: &[Record], baseline: &[Record], limit: f64) -> Vec<Regression> {
    let indexed: HashMap<&str, &Record> = baseline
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

/// 把记录编码为 TSV 文本；表头固定 `id`、`kind`、`primary` 三列。
pub fn encode(records: &[Record]) -> String {
    let mut body = String::from("id\tkind\tprimary\n");
    for record in records {
        body.push_str(&record.id);
        body.push('\t');
        body.push_str(record.kind.label());
        body.push('\t');
        body.push_str(&format!("{:.6}", record.primary));
        body.push('\n');
    }
    body
}

/// 解析 TSV 文本；表头与非法行跳过。
pub fn decode(text: &str) -> Vec<Record> {
    text.lines().skip(1).filter_map(parse_row).collect()
}

/// 解析一行 TSV 记录；表头与非法行返回 `None`。
fn parse_row(line: &str) -> Option<Record> {
    let mut columns = line.split('\t');
    let id = columns.next()?.to_owned();
    let kind = BenchKind::from_label(columns.next()?)?;
    let primary = columns.next()?.parse::<f64>().ok()?;
    Some(Record { id, kind, primary })
}

/// 读取归档 TSV；文件缺失或不可读返回空列表（首跑口径）。
pub fn read_archive(path: &Path) -> Vec<Record> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    decode(&text)
}

/// 全量覆写归档 TSV；建父目录。
pub fn write_archive(path: &Path, records: &[Record]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, encode(records))
}

/// 归档文件名下划线分隔；同目录下按类别独立建档。测试与 xtask 编排复用同一文件名事实源。
pub fn archive_path(archive_dir: &str) -> PathBuf {
    Path::new(archive_dir).join("measure.tsv")
}

/// 读旧基线比对当前记录，按 `id` upsert 合并后写回；归档写入失败不阻断，返回本轮回归告警。
///
/// 合并而非全量覆写：同一机器上不同后端 / 特性（如 cuda 与 opencl）分轮采集时，互不清理
/// 对方既有基线；本轮未出现的 id 原样保留。记录按 id 排序，保证 TSV 稳定可 diff。
pub fn persist(current: &[Record], archive_dir: &str, limit: f64) -> Vec<Regression> {
    let path = archive_path(archive_dir);
    let baseline = read_archive(&path);
    let regressions = compare(current, &baseline, limit);
    let mut merged: HashMap<String, Record> = baseline
        .into_iter()
        .map(|record| (record.id.clone(), record))
        .collect();
    for record in current {
        merged.insert(record.id.clone(), record.clone());
    }
    let mut records: Vec<Record> = merged.into_values().collect();
    records.sort_by(|a, b| a.id.cmp(&b.id));
    let _ = write_archive(&path, &records);
    regressions
}

/// 从 harness 捕获的合并文本解析当前记录，归档并比对基线；返回本轮回归告警。
pub fn report_from_text(text: &str, archive_dir: &str, limit: f64) -> Vec<Regression> {
    let current: Vec<Record> = text.lines().filter_map(parse_line).collect();
    persist(&current, archive_dir, limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(parse_latency_line_takes_p999, [] {
        let record = parse_line("[shape] min=10.0µs mean=12.0µs p50=11.0µs p999=18.0µs")
            .expect("latency row");
        assert_eq!(record.id, "shape");
        assert_eq!(record.kind, BenchKind::Latency);
        assert_eq!(record.primary, 18_000.0);
    });

    rstest!(parse_latency_line_falls_back_to_mean, [] {
        let record = parse_line("[shape] mean=12.0ms").expect("latency row");
        assert_eq!(record.primary, 12_000_000.0);
    });

    rstest!(parse_throughput_line_takes_ops, [] {
        let record = parse_line("[archive] 1.250e6 ops/s 0.010 GiB/s").expect("thr row");
        assert_eq!(record.id, "archive");
        assert_eq!(record.kind, BenchKind::Throughput);
        assert_eq!(record.primary, 1.250e6);
    });

    rstest!(parse_rejects_noise_rows, [] {
        assert!(parse_line("test result: ok. 123 passed").is_none());
        assert!(parse_line("[broken]").is_none());
        assert!(parse_line("[x] mean=abc").is_none());
    });

    rstest!(parse_tolerates_outlier_and_noisy_tail, [] {
        // bench/iai 报告行末尾新增 Tukey 片段 `out=-0/0 +0/2` 与 `NOISY` 标记，
        // 解析只按名取 `p999`/`mean`，不得被新片段干扰或误读。
        let row = "[matmul] n=20 warmup=3 min=1.0ms mean=1.2ms p50=1.1ms p95=1.4ms p99=1.9ms p999=2.5ms out=-0/0 +1/2 NOISY";
        let record = parse_line(row).expect("latency row with outlier tail");
        assert_eq!(record.id, "matmul");
        assert_eq!(record.primary, 2_500_000.0);
        // 只有 out= 片段、无分位：不能把 `out=-0/0` 误当时长。
        assert!(parse_line("[x] n=3 out=0").is_none());
    });

    rstest!(compare_slower_latency_is_regressed, [] {
        let baseline = vec![Record {
            id: "a".into(),
            kind: BenchKind::Latency,
            primary: 100.0,
        }];
        let current = vec![Record {
            id: "a".into(),
            kind: BenchKind::Latency,
            primary: 130.0,
        }];
        let regressed = compare(&current, &baseline, 0.20);
        assert_eq!(regressed.len(), 1);
        assert_eq!(regressed[0].ratio, 1.3);
    });

    rstest!(compare_slower_throughput_is_regressed, [] {
        let baseline = vec![Record {
            id: "b".into(),
            kind: BenchKind::Throughput,
            primary: 1000.0,
        }];
        let current = vec![Record {
            id: "b".into(),
            kind: BenchKind::Throughput,
            primary: 700.0,
        }];
        let regressed = compare(&current, &baseline, 0.20);
        assert_eq!(regressed.len(), 1);
    });

    rstest!(compare_within_tolerance_is_clean, [] {
        let baseline = vec![Record {
            id: "c".into(),
            kind: BenchKind::Latency,
            primary: 100.0,
        }];
        let current = vec![Record {
            id: "c".into(),
            kind: BenchKind::Latency,
            primary: 110.0,
        }];
        assert!(compare(&current, &baseline, 0.20).is_empty());
    });

    rstest!(compare_missing_baseline_is_skipped, [] {
        let current = vec![Record {
            id: "d".into(),
            kind: BenchKind::Latency,
            primary: 100.0,
        }];
        assert!(compare(&current, &[], 0.20).is_empty());
    });

    rstest!(tsv_round_trips_records, [] {
        let records = vec![
            Record {
                id: "a".into(),
                kind: BenchKind::Latency,
                primary: 123.456,
            },
            Record {
                id: "b".into(),
                kind: BenchKind::Throughput,
                primary: 1.25e6,
            },
        ];
        let decoded = decode(&encode(&records));
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].id, "a");
        assert_eq!(decoded[0].kind, BenchKind::Latency);
        assert!((decoded[1].primary - 1.25e6).abs() < 1e-3);
    });

    rstest!(persist_upsert_keeps_other_backend_rows, [] {
        let dir = std::env::temp_dir().join(format!("llm-baseline-upsert-{}", std::process::id()));
        let first = vec![Record {
            id: "gpu_nvidia_matmul_64_f32".into(),
            kind: BenchKind::Latency,
            primary: 100.0,
        }];
        persist(&first, dir.to_str().expect("temp dir"), 0.20);
        let second = vec![Record {
            id: "gpu_intel_matmul_64_f32".into(),
            kind: BenchKind::Latency,
            primary: 200.0,
        }];
        persist(&second, dir.to_str().expect("temp dir"), 0.20);
        let archived = read_archive(&archive_path(dir.to_str().expect("temp dir")));
        assert_eq!(archived.len(), 2);
        assert!(archived.iter().any(|record| record.id == "gpu_nvidia_matmul_64_f32"));
        assert!(archived.iter().any(|record| record.id == "gpu_intel_matmul_64_f32"));
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(report_from_text_first_run_archives_without_regression, [] {
        let dir = std::env::temp_dir().join(format!("llm-baseline-{}", std::process::id()));
        let text = "[shape] n=1000 min=41ns mean=95ns p999=10.1µs\n[archive] 21429 ops/s 0.108 GiB/s";
        let regressions = report_from_text(text, dir.to_str().expect("temp dir"), 0.20);
        assert!(regressions.is_empty());
        let archived = read_archive(&archive_path(dir.to_str().expect("temp dir")));
        assert_eq!(archived.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(bench_kind_label_round_trip_and_unknown_rejected, [] {
        for kind in [BenchKind::Latency, BenchKind::Throughput] {
            assert_eq!(BenchKind::from_label(kind.label()), Some(kind));
        }
        assert_eq!(BenchKind::from_label("bogus"), None);
        assert!(BenchKind::Latency.lower_is_better());
        assert!(!BenchKind::Throughput.lower_is_better());
    });

    rstest!(compare_skips_non_finite_and_non_positive_baseline, [] {
        let baseline = vec![Record {
            id: "a".into(),
            kind: BenchKind::Latency,
            primary: 100.0,
        }];
        let nan = vec![Record {
            id: "a".into(),
            kind: BenchKind::Latency,
            primary: f64::NAN,
        }];
        assert!(compare(&nan, &baseline, 0.20).is_empty());
        let zero_baseline = vec![Record {
            id: "b".into(),
            kind: BenchKind::Latency,
            primary: 0.0,
        }];
        let current = vec![Record {
            id: "b".into(),
            kind: BenchKind::Latency,
            primary: 50.0,
        }];
        assert!(compare(&current, &zero_baseline, 0.20).is_empty());
    });

    rstest!(parse_rejects_unknown_duration_unit, [] {
        assert!(parse_line("[x] mean=1.5xy").is_none());
    });

    rstest!(decode_skips_malformed_rows, [] {
        let decoded = decode("id\tkind\tprimary\nnot-a-row\n\ta\t100\na\tlat\t100\n");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].id, "a");
    });
}
