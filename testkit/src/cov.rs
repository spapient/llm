//! 覆盖率层：覆盖阈值裁决、llvm-cov 产物解析与趋势基线。
//!
//! 行覆盖统计本体由 xtask `cov` 阶段接外部 `cargo llvm-cov` 产出；本层固化仓内可离线复核的
//! 纯逻辑：[`CoverageCounts`] / [`evaluate`] 计数与下限裁决；[`parse_llvm_cov_json`] 解析
//! llvm-cov JSON 产物（逐文件计数 + 汇总）；[`TrendPoint`] / [`trend_delta`] / TSV 渲染
//! 比对当前覆盖相对历史基线的退化趋势。下限阈值口径由 [`crate::gate::CovGate`] 配置提供，
//! 与 xtask `cov` 阶段 `--fail-under-lines` 对齐。
//!
//! 边界：本层不调外部工具、不触文件系统；产物文本与基线 TSV 由调用方读写后回灌本层纯函数。

use llm::std::error::{FrameError, Result};

/// 覆盖计数：已覆盖行 / 未覆盖行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoverageCounts {
    /// 已覆盖行数。
    pub covered: u64,
    /// 未覆盖行数。
    pub missed: u64,
}

impl CoverageCounts {
    /// 总行数 = 已覆盖 + 未覆盖；空档案为 0。
    pub fn total(self) -> u64 {
        self.covered + self.missed
    }

    /// 行覆盖比例（0..=100）；无行时返回 0，避免 0/0 误判达标。
    pub fn percent(self) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            100.0 * self.covered as f64 / total as f64
        }
    }

    /// 是否达到 `floor_pct` 下限；空档案不通过。
    pub fn passes(self, floor_pct: f64) -> bool {
        self.total() > 0 && self.percent() >= floor_pct
    }
}

/// 阈值裁决结果：实际比例、下限与是否通过。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    /// 实际行覆盖比例（0..=100）。
    pub percent: f64,
    /// 下限阈值（百分比）。
    pub floor: f64,
    /// 是否达到下限。
    pub passed: bool,
}

/// 按下限裁决覆盖计数；空档案判不通过。
pub fn evaluate(counts: CoverageCounts, floor_pct: f64) -> Verdict {
    let percent = counts.percent();
    Verdict {
        percent,
        floor: floor_pct,
        passed: counts.passes(floor_pct),
    }
}

/// 从一行汇总文本提取 `covered/total` 计数。
///
/// 容忍 `Lines 1234/2204 (55.98%)`、`1234/2204` 等片段；只取首个分数对，覆盖数大于总数、
/// 非整数或总数为 0 返回 `None`。括号内百分比不直接采信，统一由 [`CoverageCounts::percent`]
/// 重算，避免文本口径漂移。
pub fn parse_counts(line: &str) -> Option<CoverageCounts> {
    let (covered_text, total_text) = line
        .split_whitespace()
        .find_map(|token| token.split_once('/'))?;
    let covered: u64 = covered_text.trim().parse().ok()?;
    let total: u64 = total_text.trim().parse().ok()?;
    let missed = total.checked_sub(covered)?;
    (total > 0).then_some(CoverageCounts { covered, missed })
}

// ── llvm-cov JSON 产物解析 ────────────────────────────────────────────────

/// 单文件行覆盖回挂：源文件路径 + 计数。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileCoverage {
    /// 源码路径（llvm-cov `files[].name`）。
    pub file: String,
    /// 该文件的已覆盖 / 未覆盖行数。
    pub counts: CoverageCounts,
}

/// llvm-cov JSON 解析结果：逐文件计数 + 全仓汇总计数。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverageReport {
    pub files: Vec<FileCoverage>,
    pub totals: CoverageCounts,
}

/// 从 `files[]` 条目提取文件名与行计数；缺字段 / 覆盖数超过总数返回 `None`。
fn file_counts(entry: &llm::std::json::Json) -> Option<FileCoverage> {
    let file = entry.get("name")?.as_str()?.to_string();
    let lines = entry.get("summary")?.get("lines")?;
    let covered = lines.get("covered")?.as_usize()? as u64;
    let total = lines.get("count")?.as_usize()? as u64;
    let missed = total.checked_sub(covered)?;
    Some(FileCoverage {
        file,
        counts: CoverageCounts { covered, missed },
    })
}

/// 解析 `cargo llvm-cov --json` 产物：汇总 `data[].files[].summary.lines` 计数。
///
/// 只采信 `covered` / `count` 原始计数，百分比由 [`CoverageCounts::percent`] 重算，避免产物
/// 文本口径漂移；单文件字段缺失时跳过该文件，不污染全仓汇总。
pub fn parse_llvm_cov_json(text: &str) -> Result<CoverageReport> {
    let root = llm::std::json::parse(text)?;
    let data = root
        .get("data")
        .and_then(|d| d.as_arr())
        .ok_or_else(|| FrameError::Format("cov json: missing `data` array".into()))?;

    let mut files = Vec::new();
    let mut covered = 0u64;
    let mut missed = 0u64;
    for report in data {
        let Some(entries) = report.get("files").and_then(|f| f.as_arr()) else {
            continue;
        };
        for entry in entries {
            if let Some(fc) = file_counts(entry) {
                covered += fc.counts.covered;
                missed += fc.counts.missed;
                files.push(fc);
            }
        }
    }
    Ok(CoverageReport {
        files,
        totals: CoverageCounts { covered, missed },
    })
}

// ── 趋势基线（TSV）────────────────────────────────────────────────────────

/// 趋势序列中的一个覆盖快照：修订标识 + 计数 + 比例 + 可选时间戳。
#[derive(Clone, Debug, PartialEq)]
pub struct TrendPoint {
    pub revision: String,
    pub percent: f64,
    pub covered: u64,
    pub total: u64,
    pub recorded_at: Option<String>,
}

/// 当前相对历史基线的趋势裁决：比例变化（百分点）与是否判退化。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrendDelta {
    /// `current.percent() - baseline.percent`，单位百分点；无基线时为 `f64::NAN`。
    pub percent_change: f64,
    /// 跌幅超过 `slack_pct` 百分点判退化；无基线不判退化（退化只在同口径下比较）。
    pub regression: bool,
}

/// 取序列中最新一点（末行）作为对比基线。
pub fn latest_baseline(points: &[TrendPoint]) -> Option<&TrendPoint> {
    points.last()
}

/// 比对当前计数与基线：`slack_pct` 为允许的百分点跌幅缓冲。
pub fn trend_delta(
    current: CoverageCounts,
    baseline: Option<&TrendPoint>,
    slack_pct: f64,
) -> TrendDelta {
    match baseline {
        None => TrendDelta {
            percent_change: f64::NAN,
            regression: false,
        },
        Some(b) => {
            let percent_change = current.percent() - b.percent;
            TrendDelta {
                percent_change,
                regression: percent_change < -slack_pct,
            }
        }
    }
}

/// 解析趋势基线 TSV：表头 `revision\tcovered\ttotal\tpercent\ttimestamp`；逐行解析，
/// 坏行静默跳过（基线档案允许人工追加备注 / 空行）。
pub fn parse_trend_tsv(text: &str) -> Vec<TrendPoint> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim_end();
            if line.is_empty() {
                return None;
            }
            let mut cols = line.split('\t');
            let revision = cols.next()?.trim();
            if revision == "revision" {
                return None;
            }
            let covered: u64 = cols.next()?.trim().parse().ok()?;
            let total: u64 = cols.next()?.trim().parse().ok()?;
            let percent: f64 = cols.next()?.trim().parse().ok()?;
            let recorded_at = cols
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            Some(TrendPoint {
                revision: revision.to_string(),
                percent,
                covered,
                total,
                recorded_at,
            })
        })
        .collect()
}

/// 将趋势序列渲染为确定性 TSV（表头固定，浮点保留两位）。
pub fn render_trend_tsv(points: &[TrendPoint]) -> String {
    let mut out = String::from("revision\tcovered\ttotal\tpercent\ttimestamp\n");
    for p in points {
        out.push_str(&format!(
            "{}\t{}\t{}\t{:.2}\t{}\n",
            p.revision,
            p.covered,
            p.total,
            p.percent,
            p.recorded_at.as_deref().unwrap_or("")
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(cov_percent_weighted, [] {
        let counts = CoverageCounts {
            covered: 5598,
            missed: 4402,
        };
        assert_eq!(counts.total(), 10_000);
        assert!((counts.percent() - 55.98).abs() < 1e-9);
    });

    rstest!(cov_empty_archive_scores_zero, [] {
        let counts = CoverageCounts {
            covered: 0,
            missed: 0,
        };
        assert_eq!(counts.percent(), 0.0);
        assert!(!counts.passes(55.0));
    });

    rstest!(cov_evaluate_hits_floor, [] {
        let above = CoverageCounts {
            covered: 60,
            missed: 40,
        };
        let below = CoverageCounts {
            covered: 50,
            missed: 50,
        };
        assert!(evaluate(above, 55.0).passed);
        assert!(!evaluate(below, 55.0).passed);
    });

    rstest!(cov_parses_summary_row, [] {
        let counts = parse_counts("Lines 5598/10000 (55.98%)").expect("summary row");
        assert_eq!(counts.covered, 5598);
        assert_eq!(counts.missed, 4402);
        assert!((counts.percent() - 55.98).abs() < 1e-9);
    });

    rstest!(cov_rejects_malformed_rows, [] {
        assert!(parse_counts("no fraction here").is_none());
        assert!(parse_counts("12/0").is_none());
        assert!(parse_counts("20/12").is_none());
        assert!(parse_counts("abc/12").is_none());
    });

    const COV_JSON: &str = r#"{
        "data": [
            {
                "files": [
                    {"name": "src/a.rs", "summary": {"lines": {"count": 100, "covered": 80, "percent": 80.0}}},
                    {"name": "src/b.rs", "summary": {"lines": {"count": 50, "covered": 30, "percent": 60.0}}}
                ]
            }
        ]
    }"#;

    rstest!(cov_parses_llvm_cov_json_report, [] {
        let report = parse_llvm_cov_json(COV_JSON).expect("llvm-cov json parses");
        assert_eq!(report.files.len(), 2);
        assert_eq!(report.files[0].file, "src/a.rs");
        assert_eq!(report.files[0].counts.covered, 80);
        assert_eq!(report.files[0].counts.missed, 20);
        // 汇总计数跨文件累加；百分比由计数重算，不采信产物内 percent 字段。
        assert_eq!(report.totals.covered, 110);
        assert_eq!(report.totals.missed, 40);
        assert!((report.totals.percent() - 73.333_3).abs() < 1e-3);
    });

    rstest!(cov_json_rejects_malformed_and_missing_data, [] {
        assert!(parse_llvm_cov_json("{not json").is_err());
        assert!(parse_llvm_cov_json(r#"{"summary": {}}"#).is_err());
    });

    fn baseline(percent: f64) -> TrendPoint {
        TrendPoint {
            revision: "main".into(),
            percent,
            covered: 60,
            total: 100,
            recorded_at: Some("2026-12-03".into()),
        }
    }

    rstest!(trend_detects_regression_beyond_slack, [] {
        let current = CoverageCounts {
            covered: 50,
            missed: 50,
        };
        let delta = trend_delta(current, Some(&baseline(60.0)), 5.0);
        assert!((delta.percent_change - (-10.0)).abs() < 1e-9);
        assert!(delta.regression);
    });

    rstest!(trend_within_slack_is_not_regression, [] {
        let current = CoverageCounts {
            covered: 58,
            missed: 42,
        };
        let delta = trend_delta(current, Some(&baseline(60.0)), 5.0);
        assert!(!delta.regression);
    });

    rstest!(trend_without_baseline_never_regresses, [] {
        let current = CoverageCounts {
            covered: 10,
            missed: 90,
        };
        let delta = trend_delta(current, None, 5.0);
        assert!(delta.percent_change.is_nan());
        assert!(!delta.regression);
    });

    rstest!(trend_tsv_roundtrips_and_skips_header, [] {
        let points = vec![
            baseline(60.0),
            TrendPoint {
                revision: "HEAD".into(),
                percent: 58.0,
                covered: 58,
                total: 100,
                recorded_at: None,
            },
        ];
        let text = render_trend_tsv(&points);
        let parsed = parse_trend_tsv(&text);
        assert_eq!(parsed, points);
        assert!(text.starts_with("revision\tcovered\ttotal\tpercent"));
    });
}
