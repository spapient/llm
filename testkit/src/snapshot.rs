//! 最小文本快照：黄金样本建档 / 逐行比对，锁定档案渲染、报告行与线格式文本布局。
//!
//! 手写局部 `assert_eq!` 常只锁个别字段，输出布局被无意改动时容易漏；快照把整段文本
//! 整体锁死，变更必须显式评审更新。本层零外部依赖（不引 insta / expect-test），黄金样本
//! 集中于 `.cargo/testkit/snapshot.toml`，键为样本名，进版本控制。
//!
//! 建档：首跑黄金样本缺失时，置 `LLM_SNAPSHOT_ACCEPT=1` 写回；常规运行缺失即报错，
//! 避免新用例静默空过。比对为字符串全等，首处不一致回带行号定位。
#![cfg(test)]

use std::path::{Path, PathBuf};
use toml::{Table, Value};

/// 快照档案路径（相对工作区根）：所有黄金样本集中在同一份 TOML，键为样本名。
pub const SNAPSHOT_PATH: &str = ".cargo/testkit/snapshot.toml";

/// 建档开关环境变量：置 `1` 时缺失样本写回而非报错。
pub const ACCEPT_ENV: &str = "LLM_SNAPSHOT_ACCEPT";

/// 单样本句柄；惰性读写 TOML 档案，缺条目的样本视为待建档。
#[derive(Clone, Debug)]
pub struct Snapshot {
    name: String,
    path: PathBuf,
}

impl Snapshot {
    /// 按样本名打开；文件名清洗路径分隔符与空白为 `_`。
    pub fn for_name(name: &str) -> Self {
        let name = name.replace(['/', '\\', ' '], "_");
        Self {
            path: crate::gate::workspace_root().join(SNAPSHOT_PATH),
            name,
        }
    }

    /// 显式档案路径打开（测试 / 外部工具用，不依赖工作区根）。
    pub fn at(path: impl Into<PathBuf>, name: &str) -> Self {
        Self {
            path: path.into(),
            name: name.to_owned(),
        }
    }

    /// 档案路径（报告回显用）。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 样本名（报告回显用）。
    pub fn name(&self) -> &str {
        &self.name
    }

    /// 装载档案；文件缺失视为空库，解析错误回带路径。
    fn load_table(&self) -> Result<Table, String> {
        match std::fs::read_to_string(&self.path) {
            Ok(text) => toml::from_str::<Table>(&text)
                .map_err(|e| format!("parse snapshot {}: {e}", self.path.display())),
            Err(_) => Ok(Table::new()),
        }
    }

    /// 整表回写（含目录创建）；建档 / `--accept` 更新共用。
    fn save_table(&self, table: &Table) -> Result<(), String> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("create snapshot dir {}: {e}", dir.display()))?;
        }
        let text = toml::to_string(table)
            .map_err(|e| format!("serialize snapshot {}: {e}", self.path.display()))?;
        std::fs::write(&self.path, text)
            .map_err(|e| format!("write snapshot {}: {e}", self.path.display()))
    }

    /// 比对实际文本与黄金样本；缺失按建档开关处理（开关读环境变量）。
    pub fn check(&self, actual: &str) -> Result<(), String> {
        self.check_with(actual, accept_enabled())
    }

    /// 核心比对：`accept = true` 时缺失样本写回、既有失配样本更新，否则报错；测试显式传参以隔离环境变量。
    pub fn check_with(&self, actual: &str, accept: bool) -> Result<(), String> {
        let normalized = normalize(actual);
        let mut table = self.load_table()?;
        let golden = table.get(&self.name).and_then(|v| v.as_str());
        match golden {
            Some(golden) => {
                let golden_norm = normalize(golden);
                if normalized == golden_norm {
                    Ok(())
                } else if accept {
                    table.insert(self.name.clone(), Value::String(normalized));
                    self.save_table(&table)?;
                    Ok(())
                } else {
                    Err(format_diff(self, &normalized, &golden_norm))
                }
            }
            None => {
                if accept {
                    table.insert(self.name.clone(), Value::String(normalized));
                    self.save_table(&table)?;
                    Ok(())
                } else {
                    Err(format!(
                        "snapshot missing: {} [{}] (set {ACCEPT_ENV}=1 to record)",
                        self.path.display(),
                        self.name
                    ))
                }
            }
        }
    }
}

/// 规范化：去尾部多余空行，保证建档与比对口径一致。
fn normalize(text: &str) -> String {
    text.trim_end_matches('\n').to_owned()
}

/// 建档开关是否开启。
fn accept_enabled() -> bool {
    std::env::var(ACCEPT_ENV)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// 首处逐行不一致定位：行号、实际行、黄金行。
fn first_diff(actual: &str, golden: &str) -> Option<(usize, String, String)> {
    let a: Vec<&str> = actual.lines().collect();
    let g: Vec<&str> = golden.lines().collect();
    for (index, (a_line, g_line)) in a.iter().zip(g.iter()).enumerate() {
        if a_line != g_line {
            return Some((index, a_line.to_string(), g_line.to_string()));
        }
    }
    if a.len() != g.len() {
        let index = a.len().min(g.len());
        return Some((
            index,
            a.get(index).unwrap_or(&"").to_string(),
            g.get(index).unwrap_or(&"").to_string(),
        ));
    }
    None
}

/// 拼装失配报告：档案路径 + 样本名 + 首处差异。
fn format_diff(snap: &Snapshot, actual: &str, golden: &str) -> String {
    let loc = format!("{} [{}]", snap.path().display(), snap.name());
    match first_diff(actual, golden) {
        Some((line, a, g)) => {
            format!("snapshot mismatch: {loc} at line {line}:\n  actual: {a}\n  golden: {g}")
        }
        None => format!("snapshot mismatch: {loc} (length differs)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    fn temp_snapshot(tag: &str) -> Snapshot {
        let dir = std::env::temp_dir().join(format!("llm-snap-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Snapshot::at(dir.join("snapshot.toml"), "case")
    }

    fn cleanup(snap: &Snapshot) {
        if let Some(dir) = snap.path().parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    rstest!(first_diff_locates_first_mismatched_line, [] {
        let diff = first_diff("a\nb\nc", "a\nx\nc").expect("应定位到第二行");
        assert_eq!(diff.0, 1);
        assert_eq!(diff.1, "b");
        assert_eq!(diff.2, "x");
        assert!(first_diff("same", "same").is_none());
    });

    rstest!(check_records_when_accept_enabled, [] {
        let snap = temp_snapshot("accept");
        snap.check_with("line one\nline two", true).expect("建档应通过");
        snap.check_with("line one\nline two", false).expect("再比对应一致");
        cleanup(&snap);
    });

    rstest!(check_rejects_changed_output, [] {
        let snap = temp_snapshot("reject");
        snap.check_with("stable output", true).expect("建档");
        let err = snap.check_with("changed output", false).expect_err("改动应失配");
        assert!(err.contains("mismatch"));
        cleanup(&snap);
    });

    rstest!(check_accept_updates_changed_output, [] {
        let snap = temp_snapshot("update");
        snap.check_with("old output", true).expect("建档");
        snap.check_with("new output", true).expect("accept 应更新样本");
        snap.check_with("new output", false).expect("更新后比对应一致");
        cleanup(&snap);
    });

    rstest!(check_missing_without_accept_is_error, [] {
        let snap = temp_snapshot("missing");
        let err = snap.check_with("never recorded", false).expect_err("未建档应报错");
        assert!(err.contains("missing"));
    });

    // ── 黄金样本锁定：档案渲染 / 帧字节 / 报告行 / i18n 文案 ──────────────

    use crate::bench::{render_lines, BenchReport};
    use crate::gate::CaseArchive;
    use crate::measure::{Outliers, Summary, ThrReport};
    use llm::compress::compress;
    use llm::std::i18n::render;
    use std::time::Duration;

    /// i18n 目录键全集（与 `.cargo/i18n/*.toml` `[messages]` 对齐）。
    const I18N_KEYS: [&str; 23] = [
        "error.shape_mismatch",
        "error.dispatch",
        "error.unsupported_dtype",
        "error.unsupported_device",
        "error.format",
        "error.out_of_memory",
        "error.not_found",
        "error.invalid_state",
        "error.not_implemented",
        "error.internal",
        "xtask.unknown",
        "xtask.launch",
        "xtask.reserved",
        "xtask.dry_run",
        "xtask.ok",
        "xtask.exit_failed",
        "xtask.spawn_failed",
        "xtask.bench_regression",
        "xtask.summary_ok",
        "xtask.summary_failed",
        "xtask.list_row",
        "xtask.no_members",
        "xtask.help",
    ];

    /// 占位符样例值表：一次覆盖全部文案槽位，渲染按名取用。
    fn sample_args() -> Vec<(&'static str, &'static str)> {
        vec![
            ("expected", "[2,2]"),
            ("actual", "[3,4]"),
            ("device", "cpu"),
            ("op", "Matmul"),
            ("reason", "kernel miss"),
            ("dtype", "f32"),
            ("message", "boom"),
            ("requested", "1024"),
            ("available", "512"),
            ("key", "weights.bin"),
            ("feature", "fp8"),
            ("id", "bench"),
            ("list", "bench fuzz"),
            ("category", "gate"),
            ("kind", "reserved"),
            ("note", "draft"),
            ("program", "cargo"),
            ("args", "test"),
            ("elapsed", "1.20s"),
            ("code", "1"),
            ("error", "exit"),
            ("ratio", "0.20"),
            ("n", "3"),
            ("ids", "fuzz"),
            ("default", "cpu"),
        ]
    }

    rstest!(golden_bench_report_line, [] {
        let report = BenchReport {
            name: "golden_matmul".to_string(),
            iterations: 100,
            warmup: 10,
            summary: Summary {
                min: Duration::from_nanos(12_345),
                max: Duration::from_nanos(98_765),
                mean: Duration::from_nanos(34_567),
                quantiles: Vec::new(),
                outliers: Outliers::default(),
                robust_median: Duration::from_nanos(33_000),
            },
            thr: Some(ThrReport {
                ops_per_sec: 12_345.678,
                bytes_per_sec: 9_876_543.0,
                gibibytes_per_sec: 9.2,
            }),
        };
        let text = render_lines(&report).join("\n");
        Snapshot::for_name("bench_report_line")
            .check(&text)
            .expect("报告行快照对账");
    });

    rstest!(golden_compressed_frame_bytes, [] {
        let payload = b"llm2 snapshot golden payload 0123456789";
        let stored = compress(payload);
        let hex: String = stored
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        Snapshot::for_name("wire_frame_bytes")
            .check(&hex)
            .expect("帧字节快照对账");
    });

    rstest!(golden_case_archive_render, [] {
        let text = r#"
[[cases]]
name = "golden_matmul"
area = "weight"
layer = "bench"
executor = "dispatch_select"
op = "Matmul"
shape = [2, 2]
rounds = 100
seed = 42

[[cases]]
name = "golden_shape"
area = "shape"
layer = "prop"
executor = "row_major_contiguous"
samples = 24
"#;
        let archive = CaseArchive::parse(text).expect("档案解析");
        let lines: Vec<String> = archive
            .cases
            .iter()
            .map(|c| {
                let shape = c
                    .shape
                    .as_ref()
                    .map(|s| s.iter().map(ToString::to_string).collect::<Vec<_>>().join(","))
                    .unwrap_or_default();
                let op = c.op.as_deref().unwrap_or("-");
                let opt = |v: Option<u64>| v.map(|x| x.to_string()).unwrap_or_else(|| "-".to_string());
                format!(
                    "{} [{}] area={} executor={} op={} shape=[{}] rounds={} seed={} samples={}",
                    c.name,
                    c.layer.name(),
                    c.area,
                    c.executor,
                    op,
                    shape,
                    opt(c.rounds),
                    opt(c.seed),
                    opt(c.samples)
                )
            })
            .collect();
        Snapshot::for_name("case_archive_render")
            .check(&lines.join("\n"))
            .expect("档案渲染快照对账");
    });

    rstest!(golden_i18n_catalog, [] {
        let args = sample_args();
        let mut out = String::new();
        for lang in ["zh", "en"] {
            out.push_str(&format!("## {lang}\n"));
            for key in I18N_KEYS {
                out.push_str(&format!("{key} = {}\n", render(lang, key, &args)));
            }
        }
        Snapshot::for_name("i18n_catalog")
            .check(&out)
            .expect("i18n 文案快照对账");
    });
}
