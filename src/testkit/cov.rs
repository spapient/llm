//! 覆盖率层：边界场景登记 + 覆盖阈值裁决纯函数。
//!
//! 行覆盖统计本体由 xtask `cov` 阶段接外部 `cargo llvm-cov` 产出；本层只固化两件仓内可离线
//! 复核的事：
//! - [`Scenario`] 登记表：把测试基座已触达的纯逻辑边界按子系统归类，作为后续场景 ↔ 行覆盖
//!   映射的锚点；
//! - [`CoverageCounts`] / [`evaluate`]：覆盖计数、比例与下限裁决的纯函数，阈值口径与 xtask
//!   `cov` 阶段 `--fail-under-lines` 对齐。
//!
//! 边界：llvm-cov JSON / HTML 产物解析、场景到源文件行的回挂、覆盖率趋势基线属 P2；本层不
//! 调外部工具、不读覆盖率产物。

/// 行覆盖下限（百分比）：与 xtask `cov` 阶段 `--fail-under-lines 55` 同一事实口径。
pub const LINE_FLOOR_PCT: f64 = 55.0;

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

/// 覆盖率边界场景：测试基座已触达的纯逻辑入口 + 归属子系统。
#[derive(Clone, Copy, Debug)]
pub struct Scenario {
    /// 场景名（对齐 testkit 用例 / 基准名）。
    pub name: &'static str,
    /// 归属子系统区域（`shape` / `archive` / `dispatch` / `weight` / `kv` / `format`）。
    pub area: &'static str,
}

/// 已登记场景清单；顺序即报告展示顺序。
pub const SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "shape_numel_strides",
        area: "shape",
    },
    Scenario {
        name: "operators_archive_parse",
        area: "archive",
    },
    Scenario {
        name: "dispatch_select_by_name",
        area: "dispatch",
    },
    Scenario {
        name: "weight_shard_split",
        area: "weight",
    },
    Scenario {
        name: "paged_kv_alloc_free",
        area: "kv",
    },
    Scenario {
        name: "format_detect",
        area: "format",
    },
];

/// 按子系统区域筛场景；保持清单原序。
pub fn scenarios_in(area: &str) -> Vec<&'static Scenario> {
    SCENARIOS
        .iter()
        .filter(|scenario| scenario.area == area)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(cov_percent_weighted, [] {
        let counts = CoverageCounts {
            covered: 5598,
            missed: 4402,
        };
        assert_eq!(counts.total(), 10_000);
        assert!((counts.percent() - 55.98).abs() < 1e-9);
    });

    crate::rstest!(cov_empty_archive_scores_zero, [] {
        let counts = CoverageCounts {
            covered: 0,
            missed: 0,
        };
        assert_eq!(counts.percent(), 0.0);
        assert!(!counts.passes(LINE_FLOOR_PCT));
    });

    crate::rstest!(cov_evaluate_hits_floor, [] {
        let above = CoverageCounts {
            covered: 60,
            missed: 40,
        };
        let below = CoverageCounts {
            covered: 50,
            missed: 50,
        };
        assert!(evaluate(above, LINE_FLOOR_PCT).passed);
        assert!(!evaluate(below, LINE_FLOOR_PCT).passed);
    });

    crate::rstest!(cov_parses_summary_row, [] {
        let counts = parse_counts("Lines 5598/10000 (55.98%)").expect("summary row");
        assert_eq!(counts.covered, 5598);
        assert_eq!(counts.missed, 4402);
        assert!((counts.percent() - 55.98).abs() < 1e-9);
    });

    crate::rstest!(cov_rejects_malformed_rows, [] {
        assert!(parse_counts("no fraction here").is_none());
        assert!(parse_counts("12/0").is_none());
        assert!(parse_counts("20/12").is_none());
        assert!(parse_counts("abc/12").is_none());
    });

    crate::rstest!(cov_scenarios_registered_consistently, [] {
        let mut seen = std::collections::HashSet::new();
        for scenario in SCENARIOS {
            assert!(!scenario.name.is_empty(), "scenario name empty");
            assert!(!scenario.area.is_empty(), "scenario area empty");
            assert!(seen.insert(scenario.name), "duplicate scenario {}", scenario.name);
        }
        assert!(!scenarios_in("format").is_empty());
        assert!(scenarios_in("nonexistent").is_empty());
    });
}
