//! 阶段执行：dry-run、耗时计量、入口缺失归类与失败聚合。
//!
//! 所选阶段全部跑完再汇总，不因首条失败短路；退出码 `0` 全过、`1` 有失败、
//! `2` 为参数或注册表自洽缺陷。面向人的提示一律经 i18n 消息键渲染。

use std::io::Write;
use std::process::Command;
use std::time::Instant;

use diagnostic::config::{self, RegistryStatus};
use diagnostic::i18n::{Language, render_message};

use crate::bench;
use crate::stage::{Selection, Stage};

/// 工作区库成员：目录名即包名；`both_targets` 表示同包并存 lib 与 bin 入口。
pub(crate) struct Member {
    pub(crate) name: String,
    pub(crate) both_targets: bool,
}

/// 枚举 `crates/` 下含 `Cargo.toml` 的库成员；纯 bin 的 xtask 不纳入模块树扫描。
fn library_packages() -> Vec<Member> {
    let Ok(entries) = std::fs::read_dir("crates") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter(|entry| entry.path().join("Cargo.toml").exists())
        .map(|entry| {
            let src = entry.path().join("src");
            let both_targets = src.join("lib.rs").exists() && src.join("main.rs").exists();
            Member {
                name: entry.file_name().to_string_lossy().into_owned(),
                both_targets,
            }
        })
        .collect()
}

/// 单阶段执行结果；`passed` 为是否通过。
pub struct Outcome {
    pub(crate) stage: &'static Stage,
    pub(crate) passed: bool,
}

/// 门禁执行器；持有 dry-run 开关，阶段命令本身不持状态。
pub struct Runner {
    dry_run: bool,
}

impl Runner {
    /// 由选择结果构造执行器。
    pub fn new(dry_run: bool) -> Self {
        Self { dry_run }
    }

    /// 注册表自洽校验：阶段归属的分类与工具必须命中注册表闭集，默认集只挂 active。
    pub fn registry_health() -> Result<(), &'static str> {
        for stage in crate::stage::STAGES {
            if !config::category_exists(stage.category) {
                return Err("unknown-category");
            }
            if !config::tool_exists(stage.tool) {
                return Err("unknown-tool");
            }
            if stage.default
                && config::category_status(stage.category) == Some(RegistryStatus::Reserved)
            {
                return Err("default-reserved");
            }
        }
        Ok(())
    }

    /// 执行所选阶段；`list` 打印全表阶段后退出。返回进程退出码。
    pub fn run(&self, selection: &Selection) -> i32 {
        if selection.list {
            let all: Vec<&'static Stage> = crate::stage::STAGES.iter().collect();
            print_table(&all);
            return 0;
        }
        let outcomes: Vec<Outcome> = selection
            .stages
            .iter()
            .map(|stage| self.execute(stage))
            .collect();
        summarize(&outcomes)
    }

    /// 执行单个阶段：启动行 → 预留分类提示 → dry-run 或真实 spawn。
    fn execute(&self, stage: &'static Stage) -> Outcome {
        announce(stage);
        if config::category_status(stage.category) == Some(RegistryStatus::Reserved)
            && let Some(note) = config::category_note(stage.category)
        {
            println!(
                "{}",
                render(
                    "xtask_reserved",
                    &[("kind", stage.category), ("note", note)]
                )
            );
        }
        let passed = if self.dry_run {
            dry_run(stage)
        } else {
            launch(stage)
        };
        Outcome { stage, passed }
    }
}

/// 打印阶段启动行。
fn announce(stage: &Stage) {
    println!(
        "{}",
        render(
            "xtask_launch",
            &[("category", stage.category), ("id", stage.id)]
        )
    );
}

/// dry-run：回显命令，不 spawn，记为通过。
fn dry_run(stage: &Stage) -> bool {
    let args = stage.args.join(" ");
    println!(
        "    {}",
        render(
            "xtask_dry_run",
            &[("program", stage.program), ("args", &args)]
        )
    );
    true
}

/// 真实 spawn：crate 级工具逐包展开，其余单命令执行。
fn launch(stage: &Stage) -> bool {
    if stage.per_package {
        launch_per_package(stage)
    } else {
        launch_one(stage, &[])
    }
}

/// crate 级工具的追加参数：`-p <pkg>`；双 target 包补 `--lib`。纯拼装，不含 spawn，便于单测复核。
pub(crate) fn package_extra(member: &Member) -> Vec<String> {
    let mut extra = vec!["-p".to_owned(), member.name.clone()];
    if member.both_targets {
        extra.push("--lib".to_owned());
    }
    extra
}

/// 构造单阶段命令：入口程序与参数序列（阶段原参在前，追加包参数在后）；spawn 交由 [`launch_one`]。
/// 命令拼装与执行分离，展开规则可在测试树直接复核。
pub(crate) fn command_line(stage: &Stage, extra: &[String]) -> (String, Vec<String>) {
    let mut args = stage
        .args
        .iter()
        .map(|&arg| arg.to_owned())
        .collect::<Vec<_>>();
    args.extend(extra.iter().cloned());
    (stage.program.to_owned(), args)
}

/// crate 级工具：对每个库成员追加 `-p <pkg>`（双 target 包补 `--lib`），任一成员失败即阶段失败。
fn launch_per_package(stage: &Stage) -> bool {
    let members = library_packages();
    if members.is_empty() {
        eprintln!("    {}: no workspace library members found", stage.id);
        return false;
    }
    members.into_iter().all(|member| {
        let extra = package_extra(&member);
        println!("    └ {}", member.name);
        launch_one(stage, &extra)
    })
}

/// 单条命令执行：计时并按退出状态归类成败；入口缺失与非零退出分别记录。
/// 基准阶段捕获输出以归档对比，其余阶段输出继承终端流式回显。
fn launch_one(stage: &Stage, extra: &[String]) -> bool {
    let started = Instant::now();
    let (program, args) = command_line(stage, extra);
    let status = if stage.id == "bench" {
        run_bench(program, args)
    } else {
        Command::new(program).args(args).status()
    };
    let elapsed = format_elapsed(started);
    match status {
        Ok(status) if status.success() => {
            println!("    {}", render("xtask_ok", &[("elapsed", &elapsed)]));
            true
        }
        Ok(status) => {
            let code = status
                .code()
                .map_or_else(|| "?".to_owned(), |c| c.to_string());
            eprintln!("    {}", render("xtask_exit_failed", &[("code", &code)]));
            false
        }
        Err(error) => {
            eprintln!(
                "    {}",
                render(
                    "xtask_spawn_failed",
                    &[("program", stage.program), ("error", &error.to_string())]
                )
            );
            false
        }
    }
}

/// 基准阶段：捕获 stdout/stderr 并原样透传，成功后归档自研报告行并比对基线；不阻断阶段成败。
fn run_bench(program: String, args: Vec<String>) -> std::io::Result<std::process::ExitStatus> {
    let output = Command::new(program).args(args).output()?;
    let _ = std::io::stdout().write_all(&output.stdout);
    let _ = std::io::stderr().write_all(&output.stderr);
    if output.status.success() {
        let text = capture_text(&output.stdout, &output.stderr);
        report_regressions(&text);
    }
    Ok(output.status)
}

/// 合并捕获的标准输出与错误输出为解析文本；非 UTF-8 字节按替换字符无损降级。
fn capture_text(stdout: &[u8], stderr: &[u8]) -> String {
    let mut text = String::from_utf8_lossy(stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(stderr));
    text
}

/// 读取 measure 归档配置，比对当前报告与上一基线，逐条打印回归告警；归档写入失败不阻断。
fn report_regressions(text: &str) {
    let archive = config::tool_config_string("measure", "archive").unwrap_or("target/bench");
    let criterion_dir =
        config::tool_config_string("criterion", "output_dir").unwrap_or("target/criterion");
    let limit = config::tool_config_float("measure", "regression_limit").unwrap_or(0.20);
    for regression in bench::archive_with_criterion(text, criterion_dir, archive, limit) {
        eprintln!(
            "    {}",
            render(
                "xtask_bench_regression",
                &[
                    ("id", &regression.id),
                    ("kind", regression.kind.label()),
                    ("ratio", &format!("{:.2}", regression.ratio)),
                ]
            )
        );
    }
}

/// 汇总全部结果：全过退出 0，有失败列出失败阶段退出 1；不短路前面的执行。
pub(crate) fn summarize(outcomes: &[Outcome]) -> i32 {
    let failed: Vec<&str> = outcomes
        .iter()
        .filter(|outcome| !outcome.passed)
        .map(|outcome| outcome.stage.id)
        .collect();
    if failed.is_empty() {
        let total = outcomes.len().to_string();
        println!("{}", render("xtask_summary_ok", &[("n", &total)]));
        0
    } else {
        let total = failed.len().to_string();
        let ids = failed.join(", ");
        eprintln!(
            "{}",
            render("xtask_summary_failed", &[("n", &total), ("ids", &ids)])
        );
        1
    }
}

/// 打印阶段表：id、分类、状态、默认标记与命令。
fn print_table(stages: &[&Stage]) {
    for stage in stages {
        let status = config::category_status(stage.category).map_or("?", RegistryStatus::as_str);
        let default = if stage.default { "default" } else { "ondemand" };
        let args = stage.args.join(" ");
        println!(
            "{}",
            render(
                "xtask_list_row",
                &[
                    ("id", stage.id),
                    ("category", stage.category),
                    ("status", status),
                    ("default", default),
                    ("program", stage.program),
                    ("args", &args),
                ],
            )
        );
    }
}

/// 按配置语言渲染一条消息；缺键回退链由 i18n 层兜底。
fn render(key: &str, args: &[(&str, &str)]) -> String {
    render_message(Language::from_bundled(), key, args)
}

/// 耗时格式化为秒，保留两位小数。
fn format_elapsed(started: Instant) -> String {
    format!("{:.2}s", started.elapsed().as_secs_f64())
}
