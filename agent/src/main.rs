//! 重构任务入口：档案排序、任务书渲染、门禁记账。
//!
//! 三条不变量：不调模型（任务书交给任意模型）、不实现门禁（委托 `xtask` 阶段表）、
//! 不改写账本（只追加）。加一条任务只改 `.cargo/agent/agent.toml`，本文件不动。
//!
//! 退出码：0 正常 / 1 门禁失败 / 2 用法或档案错误。

mod ledger;
mod spec;

#[cfg(test)]
mod test;

use std::path::{Path, PathBuf};

use ledger::Ledger;
use spec::Spec;

/// 默认任务档案（相对仓根）。
const ARCHIVE: &str = ".cargo/agent/agent.toml";
/// 默认账本（相对仓根）。
const LEDGER: &str = ".cargo/agent/ledger.tsv";

fn main() {
    std::process::exit(run(std::env::args().skip(1).collect()));
}

/// 分发子命令；未知命令与参数缺失统一走用法提示。
fn run(args: Vec<String>) -> i32 {
    match args.first().map(String::as_str) {
        Some("audit") => audit(),
        Some("plan") => plan(),
        Some("status") => status(),
        Some("measure") => measure(),
        Some("scope") => scope(),
        Some("ship") => ship(&args),
        Some("brief") => match args.get(1) {
            Some(id) => brief(id),
            None => usage(2),
        },
        Some("done") => done(&args),
        Some("--help") | Some("-h") | None => usage(0),
        Some(other) => {
            eprintln!("unknown command: {other}");
            2
        }
    }
}

/// 仓根：`agent` crate 位于仓根下一层，据此定位档案与账本。
fn root() -> PathBuf {
    std::env::var_os("LLM_AGENT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        })
}

/// 档案 / 账本路径：`env` 覆写优先，否则仓根下的 `default`。
fn data_path(env: &str, default: &str) -> PathBuf {
    std::env::var_os(env)
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join(default))
}

/// 档案路径。
fn archive_path() -> PathBuf {
    data_path("LLM_AGENT_ARCHIVE", ARCHIVE)
}

/// 账本路径。
fn ledger_path() -> PathBuf {
    data_path("LLM_AGENT_LEDGER", LEDGER)
}

/// 装入档案与账本；档案不自洽即拒绝执行（先修档案，再谈重构）。
fn load() -> Result<(Spec, Ledger), String> {
    let archive = archive_path();
    let path = archive
        .to_str()
        .ok_or_else(|| "archive path is not utf-8".to_owned())?;
    let spec = Spec::load(path)?;
    spec.health()?;
    Ok((spec, Ledger::load(&ledger_path())))
}

/// 校验档案并打印摘要。
fn audit() -> i32 {
    match load() {
        Ok((spec, _)) => {
            let phases = spec
                .tasks
                .iter()
                .map(|task| task.phase)
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            println!(
                "ok: {} tasks / {} phases / ≤{} lines / ≤{} files / target net {} lines",
                spec.tasks.len(),
                phases,
                spec.max_diff_lines,
                spec.max_files,
                spec.target_net_lines
            );
            0
        }
        Err(reason) => {
            eprintln!("archive invalid: {reason}");
            2
        }
    }
}

/// 打印排序后的队列；`[x]` 为已记账。
fn plan() -> i32 {
    let (spec, ledger) = match load() {
        Ok(loaded) => loaded,
        Err(reason) => {
            eprintln!("archive invalid: {reason}");
            return 2;
        }
    };
    for task in spec.rank() {
        let pledge = task
            .pledge()
            .map(|pledge| format!("  [{pledge}]"))
            .unwrap_or_default();
        println!(
            "[{}] p{} {:<6} {:>4}  {}{}{}",
            if ledger.has(&task.id) { 'x' } else { ' ' },
            task.phase,
            task.id,
            task.roi(),
            task.title,
            if task.blocking { "  [阻断]" } else { "" },
            pledge
        );
    }
    0
}

/// 进度与下一条任务。
fn status() -> i32 {
    let (spec, ledger) = match load() {
        Ok(loaded) => loaded,
        Err(reason) => {
            eprintln!("archive invalid: {reason}");
            return 2;
        }
    };
    let total = spec.tasks.len();
    let done: usize = spec
        .tasks
        .iter()
        .filter(|task| ledger.has(&task.id))
        .count();
    let percent = done * 100 / total.max(1);
    println!("done {done}/{total} ({percent}%)");
    if ledger.count() != done {
        println!(
            "  ledger: {} records（{} 条已不在档案内，保留供追溯）",
            ledger.count(),
            ledger.count() - done
        );
    }
    for phase in 1..=3 {
        let items: Vec<_> = spec
            .tasks
            .iter()
            .filter(|task| task.phase == phase)
            .collect();
        if items.is_empty() {
            continue;
        }
        let finished = items.iter().filter(|task| ledger.has(&task.id)).count();
        println!("  phase {phase}: {finished}/{}", items.len());
    }
    match (ledger.measures().first(), ledger.measures().last()) {
        (Some(first), Some(last)) => {
            let delta = last.ncloc as i64 - first.ncloc as i64;
            let percent = if first.ncloc == 0 {
                0
            } else {
                delta * 100 / first.ncloc as i64
            };
            println!(
                "code: {} → {} ({percent}%) · target {:+} · files {} → {}",
                first.ncloc, last.ncloc, spec.target_net_lines, first.files, last.files
            );
        }
        _ => println!("code: 未测量（先跑 agent measure）"),
    }
    let remaining: i64 = spec
        .tasks
        .iter()
        .filter(|task| !ledger.has(&task.id))
        .map(|task| task.net_lines)
        .sum();
    if remaining != 0 {
        println!("pledge: 未完成部分仍欠净删 {} 行", -remaining);
    }
    match spec.rank().into_iter().find(|task| !ledger.has(&task.id)) {
        Some(next) => println!("next: {} {}", next.id, next.title),
        None => println!("next: 全部完成"),
    }
    0
}

/// 打印任务书；已记账的任务追加提示（重做需追加新证据）。
fn brief(id: &str) -> i32 {
    let (spec, ledger) = match load() {
        Ok(loaded) => loaded,
        Err(reason) => {
            eprintln!("archive invalid: {reason}");
            return 2;
        }
    };
    let Some(task) = spec.find(id) else {
        eprintln!("unknown task: {id}");
        return 2;
    };
    print!("{}", spec.brief(task));
    if let Some(evidence) = ledger.evidence(id) {
        println!("\n（已记账：{evidence}；重做请追加新证据）");
    }
    0
}

/// 跑门禁，全绿才记账；无证据串直接拒绝。
fn done(args: &[String]) -> i32 {
    let Some(id) = args.get(1) else {
        eprintln!("usage: agent done <id> --evidence \"...\"");
        return 2;
    };
    let Some(evidence) = option(args, "--evidence").filter(|text| !text.trim().is_empty()) else {
        eprintln!("refuse: evidence required（命令 + 关键输出摘要）");
        return 2;
    };

    let (spec, mut ledger) = match load() {
        Ok(loaded) => loaded,
        Err(reason) => {
            eprintln!("archive invalid: {reason}");
            return 2;
        }
    };
    let Some(task) = spec.find(id) else {
        eprintln!("unknown task: {id}");
        return 2;
    };
    if ledger.has(id) {
        println!("{id} already recorded");
        return 0;
    }

    if let Err(reason) = reduction_checked(&ledger, task) {
        eprintln!("{reason}");
        return 2;
    }

    println!("gates: {}", task.gate.join(" "));
    if let Err(reason) = ledger::run_gates(&root(), &task.gate) {
        eprintln!("{reason}");
        return 1;
    }
    if let Err(reason) = ledger.record(&ledger_path(), id, &evidence) {
        eprintln!("{reason}");
        return 1;
    }
    println!("recorded {id}");
    0
}

/// 把改动文件按任务归属分组：`(文件, 命中任务 id)` 与无主文件。
fn attribute<'s, 'f>(
    spec: &'s Spec,
    files: &'f [String],
) -> (Vec<(&'f str, Vec<&'s str>)>, Vec<&'f str>) {
    let mut owned = Vec::new();
    let mut orphans = Vec::new();
    for file in files {
        let owners: Vec<&str> = spec
            .tasks
            .iter()
            .filter(|task| task.touches.iter().any(|path| path == file))
            .map(|task| task.id.as_str())
            .collect();
        if owners.is_empty() {
            orphans.push(file.as_str());
        } else {
            owned.push((file.as_str(), owners));
        }
    }
    (owned, orphans)
}

/// 工作树改动（含未跟踪）；失败即报错，不静默当空。
fn changed_files() -> Result<Vec<String>, String> {
    let status = git(&["status", "--porcelain"])?;
    Ok(status
        .lines()
        .filter_map(status_path)
        .filter(|path| !path.is_empty())
        .collect())
}

/// 解析一行 porcelain 状态为归属路径；重命名 `old -> new` 取目标新路径，
/// 旧路径仅作回滚参考，不参与归属判定。
fn status_path(line: &str) -> Option<String> {
    let rest = line.get(3..)?.trim();
    if rest.is_empty() {
        return None;
    }
    let path = match rest.split_once(" -> ") {
        Some((_, new)) => new.trim(),
        None => rest,
    };
    Some(path.to_owned())
}

/// 跑一条 git 命令；非零退出即带回 stderr。
fn git(args: &[&str]) -> Result<String, String> {
    let output = std::process::Command::new("git")
        .args(args)
        .current_dir(root())
        .output()
        .map_err(|cause| format!("git {}: {cause}", args.join(" ")))?;
    if output.status.success() {
        // 原样返回：`status --porcelain` 的路径从第 4 个字符起，trim 会吃掉首行状态位。
        return Ok(String::from_utf8_lossy(&output.stdout).into_owned());
    }
    Err(format!(
        "git {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    ))
}

/// 对照工作树改动与档案 `touches`：谁在按任务走，谁在越界。
fn scope() -> i32 {
    let (spec, _) = match load() {
        Ok(loaded) => loaded,
        Err(reason) => {
            eprintln!("archive invalid: {reason}");
            return 2;
        }
    };
    let changed = match changed_files() {
        Ok(files) => files,
        Err(reason) => {
            eprintln!("{reason}");
            return 2;
        }
    };
    let rust: Vec<String> = changed
        .into_iter()
        .filter(|path| path.ends_with(".rs"))
        .collect();
    if rust.is_empty() {
        println!("scope: 工作树没有 .rs 改动");
        return 0;
    }
    let (owned, orphans) = attribute(&spec, &rust);
    for (file, owners) in &owned {
        println!("{file}  <- {}", owners.join(" / "));
    }
    for file in &orphans {
        println!("{file}  <- 无主（任何任务都没申报）");
    }
    println!(
        "scope: {} 个 .rs 改动，{} 有主 / {} 无主",
        rust.len(),
        owned.len(),
        orphans.len()
    );
    if orphans.is_empty() {
        0
    } else {
        1
    }
}

/// 收工一条任务：越界检查 → 门禁 → 实测对账 → 按任务提交 → 记账。
///
/// 一条命令顶掉「先 done 再手工 commit」：门禁不过、减量不够、文件越界都不提交，
/// 提交信息固定为 `id: 标题`，便于三轮之后按任务回溯。
fn ship(args: &[String]) -> i32 {
    let Some(id) = args.get(1) else {
        eprintln!("usage: agent ship <id> --evidence \"...\" [--dry-run]");
        return 2;
    };
    let Some(evidence) = option(args, "--evidence").filter(|text| !text.trim().is_empty()) else {
        eprintln!("refuse: evidence required（命令 + 关键输出摘要）");
        return 2;
    };
    let dry_run = args.iter().any(|arg| arg == "--dry-run");
    let (spec, mut ledger) = match load() {
        Ok(loaded) => loaded,
        Err(reason) => {
            eprintln!("archive invalid: {reason}");
            return 2;
        }
    };
    let Some(task) = spec.find(id) else {
        eprintln!("unknown task: {id}");
        return 2;
    };
    if ledger.has(id) {
        println!("{id} already recorded");
        return 0;
    }

    let changed = match changed_files() {
        Ok(files) => files,
        Err(reason) => {
            eprintln!("{reason}");
            return 2;
        }
    };
    let rust: Vec<String> = changed
        .into_iter()
        .filter(|path| path.ends_with(".rs"))
        .collect();
    if rust.is_empty() {
        eprintln!("refuse: 工作树没有 .rs 改动，没有可提交的成果");
        return 2;
    }
    let (owned, orphans) = attribute(&spec, &rust);
    for file in &orphans {
        println!("越界: {file}");
    }
    if !orphans.is_empty() {
        eprintln!("refuse: {} 个文件无主，先归位或改档案", orphans.len());
        return 2;
    }
    let foreign: Vec<&str> = owned
        .iter()
        .filter(|(_, owners)| !owners.contains(&id.as_str()))
        .map(|(file, _)| *file)
        .collect();
    if !foreign.is_empty() {
        eprintln!("refuse: 文件属于其它任务: {}", foreign.join(" "));
        return 2;
    }

    if dry_run {
        println!(
            "dry-run: {} 个文件全部属于 {id} · 门禁 {} · 承诺 {}",
            rust.len(),
            task.gate.join(" "),
            task.pledge().unwrap_or_else(|| "持平".to_owned())
        );
        return 0;
    }

    println!("gates: {}", task.gate.join(" "));
    if let Err(reason) = ledger::run_gates(&root(), &task.gate) {
        eprintln!("{reason}");
        return 1;
    }

    let (ncloc, files) = measure_code(&root());
    if let Err(reason) = ledger.record_measure(&ledger_path(), ncloc, files) {
        eprintln!("{reason}");
        return 1;
    }
    if let Err(reason) = reduction_checked(&ledger, task) {
        eprintln!("{reason}");
        return 2;
    }

    let mut add = vec!["add", "--"];
    add.extend(rust.iter().map(String::as_str));
    if let Err(reason) = git(&add) {
        eprintln!("{reason}");
        return 1;
    }
    let message = format!("{id}: {}", task.title);
    if let Err(reason) = git(&["commit", "-m", &message]) {
        eprintln!("{reason}");
        return 1;
    }
    let hash = match git(&["rev-parse", "--short", "HEAD"]) {
        Ok(hash) => hash.trim().to_owned(),
        Err(reason) => {
            eprintln!("{reason}");
            return 1;
        }
    };
    if let Err(reason) = ledger.record(&ledger_path(), id, &format!("{evidence} · {hash}")) {
        eprintln!("{reason}");
        return 1;
    }
    println!("committed {hash} {message}（ncloc={ncloc} files={files}）");
    0
}

/// 减量对账：最近两次实测之差必须达到承诺，否则给出拒绝理由。
///
/// 拆文件在 NCLOC 上等于零变化，因此这一条同时挡住了「拆了就算减量」的糊弄。
fn reduction_checked(ledger: &Ledger, task: &spec::Task) -> Result<(), String> {
    if !task.kind.removes_code() {
        return Ok(());
    }
    let [.., previous, last] = ledger.measures() else {
        return Err("refuse: need two `agent measure` runs（开工前、收工后各一次）".to_owned());
    };
    let delta = last.ncloc as i64 - previous.ncloc as i64;
    if delta > task.net_lines {
        return Err(format!(
            "refuse: measured net {delta} lines, pledged {}（拆文件不算减量）",
            task.pledge().unwrap_or_default()
        ));
    }
    Ok(())
}

/// 取 `--flag value` 的值；缺值返回 `None`。
fn option(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

/// 量一次代码量并记账：`src/**/*.rs` 的非空非注释行与文件数。
fn measure() -> i32 {
    let (ncloc, files) = measure_code(&root());
    let mut ledger = Ledger::load(&ledger_path());
    if let Err(reason) = ledger.record_measure(&ledger_path(), ncloc, files) {
        eprintln!("{reason}");
        return 1;
    }
    println!("measured: ncloc={ncloc} files={files}");
    0
}

/// 统计 `src` 下 `.rs` 的 NCLOC 与文件数。
fn measure_code(root: &Path) -> (usize, usize) {
    /// 递归累加：目录继续下钻，`.rs` 文件按行计数。
    fn walk(dir: &Path, ncloc: &mut usize, files: &mut usize) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, ncloc, files);
                continue;
            }
            if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            *files += 1;
            *ncloc += text.lines().filter(|line| is_code(line)).count();
        }
    }
    let mut ncloc = 0;
    let mut files = 0;
    walk(&root.join("src"), &mut ncloc, &mut files);
    (ncloc, files)
}

/// 单行是否计为代码：空行、`//` 注释与块注释续行（`*`）不计。
fn is_code(line: &str) -> bool {
    let text = line.trim();
    !text.is_empty() && !text.starts_with("//") && !text.starts_with('*')
}

/// 用法提示。
fn usage(code: i32) -> i32 {
    println!(
        "agent <command>\n\n  audit                       校验任务档案\n  plan                        按阶段与阻断度排队列\n  brief <id>                  渲染可投喂任意模型的任务书\n  measure                     实测 NCLOC 与文件数并记账\n  done <id> --evidence \"...\"  只验证记账，不提交
  ship <id> --evidence \"...\"  验证 + 按任务提交：越界/门禁/减量任一不过都不提交
  scope                       把工作树改动归到任务；无主即越界\n  status                      进度、代码量趋势与下一条任务"
    );
    code
}
