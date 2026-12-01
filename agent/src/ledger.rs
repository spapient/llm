//! 完成账本：append-only 的 `id<TAB>unix_secs<TAB>evidence`。
//!
//! 只追加、不改写、不删除：任何「已完成」都能回溯到当时的证据串；同一 id 多条取末条，
//! 重做时追加即可，历史保留。`#measure` 行记录代码量实测，供减量任务对账。
//! 门禁执行委托 `xtask` 阶段表，本模块不复制命令。

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::Path;
use std::process::Command;

/// 代码量实测记录：NCLOC 与文件数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measure {
    /// 记录时间戳（秒）。
    pub stamp: u64,
    /// 非空非注释行数。
    pub ncloc: usize,
    /// `.rs` 文件数。
    pub files: usize,
}

/// 账本内存视图：完成记录 + 代码量测量序列。
#[derive(Debug, Default)]
pub struct Ledger {
    entries: BTreeMap<String, (u64, String)>,
    measures: Vec<Measure>,
}

impl Ledger {
    /// 文本 → 内存视图；坏行跳过，不因单行损坏丢弃整本账。
    pub fn from_text(text: &str) -> Self {
        let mut entries = BTreeMap::new();
        let mut measures = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with("//") {
                continue;
            }
            let mut fields = line.splitn(3, '\t');
            let (Some(id), Some(stamp), Some(evidence)) =
                (fields.next(), fields.next(), fields.next())
            else {
                continue;
            };
            let Ok(stamp) = stamp.parse::<u64>() else {
                continue;
            };
            if id == "#measure" {
                if let Some(measure) = parse_measure(stamp, evidence) {
                    measures.push(measure);
                }
                continue;
            }
            entries.insert(id.to_owned(), (stamp, evidence.to_owned()));
        }
        Self { entries, measures }
    }

    /// 从文件装入；文件缺失视为空账本。
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .map(|text| Self::from_text(&text))
            .unwrap_or_default()
    }

    /// 该任务是否已记账。
    pub fn has(&self, id: &str) -> bool {
        self.entries.contains_key(id)
    }

    /// 已记账的证据串。
    pub fn evidence(&self, id: &str) -> Option<&str> {
        self.entries.get(id).map(|(_, evidence)| evidence.as_str())
    }

    /// 已记账条数。
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    /// 代码量测量序列，按记录顺序。
    pub fn measures(&self) -> &[Measure] {
        &self.measures
    }

    /// 追加一条完成记录；父目录缺失时创建。
    pub fn record(&mut self, path: &Path, id: &str, evidence: &str) -> Result<(), String> {
        let stamp = now();
        append(path, &format!("{id}\t{stamp}\t{evidence}"))?;
        self.entries
            .insert(id.to_owned(), (stamp, evidence.to_owned()));
        Ok(())
    }

    /// 追加一条代码量测量；与上一条同值时不重复入列，避免同值收工记录把开工基线挤出对账窗口。
    pub fn record_measure(
        &mut self,
        path: &Path,
        ncloc: usize,
        files: usize,
    ) -> Result<(), String> {
        if self
            .measures
            .last()
            .is_some_and(|m| m.ncloc == ncloc && m.files == files)
        {
            return Ok(());
        }
        let stamp = now();
        append(
            path,
            &format!("#measure\t{stamp}\tncloc={ncloc} files={files}"),
        )?;
        self.measures.push(Measure {
            stamp,
            ncloc,
            files,
        });
        Ok(())
    }
}

/// 追加一行并落盘。
fn append(path: &Path, line: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|cause| format!("{}: {cause}", path.display()))?;
    writeln!(file, "{line}").map_err(|cause| format!("{}: {cause}", path.display()))
}

/// 当前 Unix 秒；系统时钟异常时退化为 0，不让记账失败。
fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// 解析 `ncloc=N files=M`；缺任一字段即视为坏行。
fn parse_measure(stamp: u64, evidence: &str) -> Option<Measure> {
    let mut ncloc = None;
    let mut files = None;
    for field in evidence.split_whitespace() {
        if let Some(raw) = field.strip_prefix("ncloc=") {
            ncloc = raw.parse::<usize>().ok();
        }
        if let Some(raw) = field.strip_prefix("files=") {
            files = raw.parse::<usize>().ok();
        }
    }
    Some(Measure {
        stamp,
        ncloc: ncloc?,
        files: files?,
    })
}

/// 跑门禁：委托 `xtask` 阶段 id，任一阶段失败即整体失败。
pub fn run_gates(root: &Path, gates: &[String]) -> Result<(), String> {
    let status = Command::new("cargo")
        .arg("run")
        .arg("-q")
        .arg("-p")
        .arg("xtask")
        .arg("--")
        .args(gates)
        .current_dir(root)
        .status()
        .map_err(|cause| format!("spawn xtask: {cause}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("gate failed: {}", gates.join(" ")))
    }
}
