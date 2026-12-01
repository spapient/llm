//! 任务档案：`.cargo/agent/agent.toml` → [`Spec`]。
//!
//! 加一条任务只改档案，不改代码：排序、校验、任务书渲染都是纯函数，可在测试树直接复核。
//! 门禁 id 的合法性由 `xtask` 阶段表裁决——本模块不复制阶段表，避免两处事实源漂移。
//!
//! 减量口径：只有 [`Kind::Sink`] / [`Kind::Clean`] 承诺净删代码，且必须申报负的
//! `net_lines`；拆文件不计入减量（NCLOC 不变），因此不设「拆分」任务类型。

use std::fmt::Write as _;

use llm::std::toml::{load_table, Table, Value};

/// 任务类型：决定减量口径与完成条件。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 能力下沉：重复实现收敛为配置条目 + 一份解释器。
    Sink,
    /// 接线闭环：补齐占位、打通链路，行数可持平。
    Wire,
    /// 性能兑现：改造热路径，行数可持平。
    Perf,
    /// 重复收敛：同构分支表驱动化，净删代码。
    Clean,
}

impl Kind {
    /// 档案字面量 → 类型；未知字面量返回 `None`（由 `health` 报错）。
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sink" => Some(Self::Sink),
            "wire" => Some(Self::Wire),
            "perf" => Some(Self::Perf),
            "clean" => Some(Self::Clean),
            _ => None,
        }
    }

    /// 类型名，用于任务书与错误提示。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sink => "sink",
            Self::Wire => "wire",
            Self::Perf => "perf",
            Self::Clean => "clean",
        }
    }

    /// 是否承诺净删代码：只有这类任务要过 `agent measure` 对账。
    pub fn removes_code(self) -> bool {
        matches!(self, Self::Sink | Self::Clean)
    }
}

/// 单条重构任务：档案里的一条 `[[task]]`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Task {
    /// 任务主键，账本与任务书共用。
    pub id: String,
    /// 所属阶段：1 架构收敛 / 2 闭环打通 / 3 性能兑现。
    pub phase: u32,
    /// 任务类型。
    pub kind: Kind,
    /// 是否阻断项：同阶段内阻断项先做。
    pub blocking: bool,
    /// 收益 1..=5。
    pub impact: u32,
    /// 风险 1..=5（改动面 x 回滚难度）。
    pub risk: u32,
    /// 承诺净删行数：下沉 / 收敛任务必须为负，接线 / 性能任务为 0。
    pub net_lines: i64,
    /// 新增配置条目数：能力下沉的代价侧，与净删行数一起申报。
    pub entries: u32,
    /// 一句话标题。
    pub title: String,
    /// 验收条件：全部满足才算完成。
    pub accept: Vec<String>,
    /// 允许触及的文件：越界即视为违约。
    pub touches: Vec<String>,
    /// 门禁阶段 id，交由 `xtask` 执行。
    pub gate: Vec<String>,
}

impl Task {
    /// 阶段内排序分：收益为主项、风险为减项；跨阶段先后由 `phase` 强制。
    pub fn roi(&self) -> i64 {
        i64::from(self.impact) * 10 - i64::from(self.risk) * 5
    }

    /// 减量承诺的一句话表述；接线 / 性能任务没有承诺，返回 `None`。
    ///
    /// 队列、任务书、收工拒绝共用这一处措辞，避免三处口径漂移。
    pub fn pledge(&self) -> Option<String> {
        self.kind.removes_code().then(|| {
            format!(
                "净删 ≥ {} 行 · 新增配置条目 {} 条",
                -self.net_lines, self.entries
            )
        })
    }
}

/// 重构任务档案。
#[derive(Clone, Debug)]
pub struct Spec {
    /// 档案 schema 版本，当前只接受 1。
    pub version: u32,
    /// 单次改动允许的 diff 行数上限。
    pub max_diff_lines: u32,
    /// 单次改动允许触及的文件数上限。
    pub max_files: u32,
    /// 全部任务的净删行数目标之和（负值）。
    pub target_net_lines: i64,
    /// 全部任务。
    pub tasks: Vec<Task>,
}

impl Spec {
    /// 从路径装入档案。
    pub fn load(path: &str) -> Result<Self, String> {
        let table = load_table(path).map_err(|cause| format!("{path}: {cause}"))?;
        Self::from_table(&table)
    }

    /// 从已解析的表装配；缺字段即报错，不做静默回退。
    pub fn from_table(table: &Table) -> Result<Self, String> {
        let version = uint(table, "version")?;
        let budget = table
            .get("budget")
            .and_then(Value::as_table)
            .ok_or_else(|| "missing [budget]".to_owned())?;
        let max_diff_lines = uint(budget, "max_diff_lines")?;
        let max_files = uint(budget, "max_files")?;
        let entries = table
            .get("task")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing [[task]]".to_owned())?;
        let mut tasks = Vec::with_capacity(entries.len());
        for entry in entries {
            let entry = entry
                .as_table()
                .ok_or_else(|| "task entry is not a table".to_owned())?;
            let kind_name = text(entry, "kind")?;
            let kind =
                Kind::from_name(&kind_name).ok_or_else(|| format!("unknown kind: {kind_name}"))?;
            tasks.push(Task {
                id: text(entry, "id")?,
                phase: uint(entry, "phase")?,
                kind,
                blocking: flag(entry, "blocking"),
                impact: uint(entry, "impact")?,
                risk: uint(entry, "risk")?,
                net_lines: int(entry, "net_lines").unwrap_or(0),
                entries: uint_opt(entry, "entries").unwrap_or(0),
                title: text(entry, "title")?,
                accept: strings(entry, "accept")?,
                touches: strings(entry, "touches")?,
                gate: strings(entry, "gate")?,
            });
        }
        let target_net_lines = tasks.iter().map(|task| task.net_lines).sum();
        Ok(Self {
            version,
            max_diff_lines,
            max_files,
            target_net_lines,
            tasks,
        })
    }

    /// 档案自洽校验：主键唯一、取值域合法、减量承诺可对账。
    pub fn health(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("unsupported version {}", self.version));
        }
        if self.max_diff_lines == 0 || self.max_files == 0 {
            return Err("budget: max_diff_lines / max_files must be > 0".to_owned());
        }
        if self.tasks.is_empty() {
            return Err("empty [[task]] list".to_owned());
        }
        let mut seen = std::collections::BTreeSet::new();
        for task in &self.tasks {
            if task.id.is_empty() {
                return Err("task id must not be empty".to_owned());
            }
            if !seen.insert(task.id.as_str()) {
                return Err(format!("duplicate task id: {}", task.id));
            }
            if !(1..=3).contains(&task.phase) {
                return Err(format!("{}: phase must be 1..=3", task.id));
            }
            if !(1..=5).contains(&task.impact) {
                return Err(format!("{}: impact must be 1..=5", task.id));
            }
            if !(1..=5).contains(&task.risk) {
                return Err(format!("{}: risk must be 1..=5", task.id));
            }
            if task.accept.is_empty() || task.touches.is_empty() || task.gate.is_empty() {
                return Err(format!(
                    "{}: accept / touches / gate must not be empty",
                    task.id
                ));
            }
            if task.kind.removes_code() && task.net_lines >= 0 {
                return Err(format!(
                    "{}: {} must declare negative net_lines",
                    task.id,
                    task.kind.as_str()
                ));
            }
            if task.kind == Kind::Sink && task.entries == 0 {
                return Err(format!("{}: sink must declare config entries", task.id));
            }
        }
        Ok(())
    }

    /// 排序：阶段硬序 → 阻断优先 → 收益/风险 → 主键稳定。
    pub fn rank(&self) -> Vec<&Task> {
        let mut ranked: Vec<&Task> = self.tasks.iter().collect();
        ranked.sort_by(|left, right| {
            left.phase
                .cmp(&right.phase)
                .then(right.blocking.cmp(&left.blocking))
                .then(right.roi().cmp(&left.roi()))
                .then(left.id.cmp(&right.id))
        });
        ranked
    }

    /// 按主键查任务。
    pub fn find(&self, id: &str) -> Option<&Task> {
        self.tasks.iter().find(|task| task.id == id)
    }

    /// 渲染任务书：任何模型拿到即可开工，口径不依赖对话历史。
    pub fn brief(&self, task: &Task) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# 任务 {}｜{}", task.id, task.title);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "阶段 {} · {} · {} · 收益 {} / 风险 {} · 阶段内分 {}",
            task.phase,
            task.kind.as_str(),
            if task.blocking { "阻断" } else { "常规" },
            task.impact,
            task.risk,
            task.roi()
        );
        if let Some(pledge) = task.pledge() {
            let _ = writeln!(out, "减量承诺：{pledge}（拆文件不计入减量）。");
        }
        let _ = writeln!(
            out,
            "预算：单次 diff ≤ {} 行、触及 ≤ {} 个文件。\n",
            self.max_diff_lines, self.max_files
        );

        let _ = writeln!(out, "## 允许触及的文件");
        for path in &task.touches {
            let _ = writeln!(out, "- {path}");
        }
        let _ = writeln!(out);

        let _ = writeln!(out, "## 验收（缺一不可）");
        for (index, item) in task.accept.iter().enumerate() {
            let _ = writeln!(out, "{}. {item}", index + 1);
        }
        let _ = writeln!(out);

        let _ = writeln!(out, "## 门禁");
        let _ = writeln!(out, "cargo run -p xtask -- {}\n", task.gate.join(" "));

        let _ = writeln!(out, "## 硬约束");
        let _ = writeln!(
            out,
            "- 只算净删行，不算拆文件：文件拆小但总行数不变，视为未减量。"
        );
        let _ = writeln!(out, "- 越界改文件即违约：先改档案再动手。");
        let _ = writeln!(out, "- 不得删测试、不得改错误码字符串、不得新增依赖。");
        let _ = writeln!(
            out,
            "- 每条结论带 `文件:行号`；拿不到数据的性能结论写「未取证」。"
        );
        let _ = writeln!(out, "- 一次只做这一条；门禁全绿再记账，失败就地回滚。\n");

        let _ = writeln!(out, "## 记账");
        if task.kind.removes_code() {
            let _ = writeln!(out, "agent measure   # 先记一次实测行数");
        }
        let _ = writeln!(
            out,
            "agent done {} --evidence \"命令 + 关键输出摘要\"",
            task.id
        );
        out
    }
}

/// 取字符串字段；缺失或类型不符报错。
fn text(table: &Table, key: &str) -> Result<String, String> {
    table
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("missing string field: {key}"))
}

/// 取无符号整数字段；越界或类型不符报错。
fn uint(table: &Table, key: &str) -> Result<u32, String> {
    let raw = table
        .get(key)
        .and_then(Value::as_integer)
        .ok_or_else(|| format!("missing integer field: {key}"))?;
    u32::try_from(raw).map_err(|_| format!("{key} out of range: {raw}"))
}

/// 取可选无符号整数字段；缺失或类型不符返回 `None`。
fn uint_opt(table: &Table, key: &str) -> Option<u32> {
    table
        .get(key)
        .and_then(Value::as_integer)
        .and_then(|raw| u32::try_from(raw).ok())
}

/// 取有符号整数字段（净删行数为负）；缺失返回 `None`。
fn int(table: &Table, key: &str) -> Option<i64> {
    table.get(key).and_then(Value::as_integer)
}

/// 取布尔字段；缺省为假。
fn flag(table: &Table, key: &str) -> bool {
    table.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// 取字符串数组；缺失或类型不符报错。
fn strings(table: &Table, key: &str) -> Result<Vec<String>, String> {
    let entries = table
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array field: {key}"))?;
    entries
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("{key}: non-string entry"))
        })
        .collect()
}
