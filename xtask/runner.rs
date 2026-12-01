//! 阶段执行：dry-run、耗时计量、入口缺失归类与失败聚合。
//!
//! 所选阶段全部跑完再汇总，不因首条失败短路；退出码 `0` 全过、`1` 有失败、
//! `2` 为参数或阶段表自洽缺陷。提示文案统一经 `llm2::std::i18n::render` 取字典。

use std::io::Write;
use std::process::Command;
use std::time::Instant;

use llm2::std::i18n::render;
use testkit::baseline::report_from_text;
use testkit::gate::GateConfig;
use testkit::mutate;

use crate::stage::{Selection, Stage};

/// 工作区库成员：目录名即包名；`both_targets` 表示同包并存 lib 与 bin 入口。
#[derive(Clone, Debug)]
pub(crate) struct Member {
    pub(crate) name: String,
    pub(crate) both_targets: bool,
}

/// 枚举库成员；纯 bin 的 xtask 不纳入模块树扫描。
///
/// 根包（`src/lib.rs` 在位）加上根 `Cargo.toml` `[workspace] members` 中含 lib 入口的同级
/// crate；成员通配展开留 P2。
fn library_packages() -> Vec<Member> {
    let mut members: Vec<Member> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    let mut add = |dir: Option<&std::path::Path>, manifest: &std::path::Path| {
        let Some(name) = manifest_package_name(manifest) else {
            return;
        };
        let src = dir
            .map(|d| d.join("src"))
            .unwrap_or_else(|| std::path::PathBuf::from("src"));
        let has_bin = src.join("main.rs").exists() || has_bin_target(manifest);
        let both_targets = src.join("lib.rs").exists() && has_bin;
        if !seen.contains(&name) {
            seen.push(name.clone());
            members.push(Member { name, both_targets });
        }
    };

    if std::path::Path::new("src/lib.rs").exists() {
        add(None, std::path::Path::new("Cargo.toml"));
    }
    for dir in workspace_member_dirs() {
        let manifest = dir.join("Cargo.toml");
        if manifest.exists() && dir.join("src/lib.rs").exists() {
            add(Some(&dir), &manifest);
        }
    }
    members
}

/// 读某 manifest 的 `[package]` 段 `name`；缺失返回 `None`。
fn manifest_package_name(manifest: &std::path::Path) -> Option<String> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let mut in_package = false;
    for line in text.lines() {
        let trimmed = line.trim();
        match trimmed {
            "[package]" => in_package = true,
            head if head.starts_with('[') => in_package = false,
            _ if in_package => {
                if let Some(value) = trimmed.strip_prefix("name").and_then(|rest| {
                    rest.trim_start()
                        .strip_prefix('=')
                        .map(|v| v.trim().trim_matches('"'))
                }) {
                    return Some(value.to_owned());
                }
            }
            _ => {}
        }
    }
    None
}

/// manifest 是否声明 `[[bin]]` 目标（路径可自定义，未必落在 `src/main.rs`）。
fn has_bin_target(manifest: &std::path::Path) -> bool {
    let Ok(text) = std::fs::read_to_string(manifest) else {
        return false;
    };
    text.lines().any(|line| line.trim() == "[[bin]]")
}

/// 解析根 manifest `[workspace] members` 内联目录条目；含通配符的条目跳过留 P2。
fn workspace_member_dirs() -> Vec<std::path::PathBuf> {
    let Ok(text) = std::fs::read_to_string("Cargo.toml") else {
        return Vec::new();
    };
    let mut in_workspace = false;
    let mut dirs = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_workspace = trimmed == "[workspace]";
            continue;
        }
        if !in_workspace {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("members") else {
            continue;
        };
        let inner = rest
            .trim_start()
            .trim_start_matches('=')
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(rest.trim());
        dirs.extend(
            inner
                .split(',')
                .map(|part| part.trim().trim_matches('"').to_owned())
                .filter(|entry| !entry.is_empty() && !entry.contains('*'))
                .map(std::path::PathBuf::from),
        );
    }
    dirs
}

/// 单阶段执行结果；`passed` 为是否通过。
pub(crate) struct Outcome {
    pub(crate) stage: &'static Stage,
    pub(crate) passed: bool,
}

/// 门禁执行器；持有 dry-run 开关与装载一次的门禁配置，阶段命令本身不持状态。
pub struct Runner {
    dry_run: bool,
    gate: GateConfig,
}

impl Runner {
    /// 由选择结果构造执行器；门禁配置经清单锚点 `gate_archive` 从 `.cargo/testkit/gate.toml` 装载一次，失败回退内置默认。
    pub fn new(dry_run: bool) -> Self {
        Self {
            dry_run,
            gate: GateConfig::resolved(),
        }
    }

    /// 阶段表自洽校验：id 唯一，且分类 / 工具 / 入口字段非空。外部注册表接入留 P2。
    pub fn registry_health() -> Result<(), &'static str> {
        let mut seen = std::collections::HashSet::new();
        for stage in crate::stage::STAGES {
            if stage.program.is_empty() || stage.category.is_empty() || stage.tool.is_empty() {
                return Err("empty-stage-field");
            }
            if !seen.insert(stage.id) {
                return Err("duplicate-stage-id");
            }
        }
        Ok(())
    }

    /// 执行所选阶段；`list` / `help` 打印阶段表后退出。返回进程退出码。
    pub fn run(&self, selection: &Selection) -> i32 {
        if selection.list || selection.help {
            if selection.help {
                println!("{}", render("en", "xtask.help", &[]));
            }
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

    /// 执行单个阶段：启动行 → dry-run 回显或真实 spawn。
    fn execute(&self, stage: &'static Stage) -> Outcome {
        announce(stage);
        let passed = if self.dry_run {
            dry_run(stage, &self.gate)
        } else {
            launch(stage, &self.gate)
        };
        Outcome { stage, passed }
    }
}

/// 打印阶段启动行。
fn announce(stage: &Stage) {
    println!(
        "{}",
        render(
            "en",
            "xtask.launch",
            &[("category", stage.category), ("id", stage.id)]
        )
    );
}

/// dry-run：回显最终命令（含注入阈值），不 spawn，记为通过。
fn dry_run(stage: &Stage, gate: &GateConfig) -> bool {
    let (_, mut args) = command_line(stage, &[]);
    args = apply_gate_threshold(args, stage, gate);
    let args = args.join(" ");
    println!(
        "    {}",
        render(
            "en",
            "xtask.dry_run",
            &[("program", stage.program), ("args", &args)]
        )
    );
    true
}

/// 真实 spawn：crate 级工具逐包展开，其余单命令执行；门禁配置随链下传以注入阶段阈值。
fn launch(stage: &Stage, gate: &GateConfig) -> bool {
    if stage.per_package {
        launch_per_package(stage, gate)
    } else {
        launch_one(stage, &[], gate)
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
fn launch_per_package(stage: &Stage, gate: &GateConfig) -> bool {
    let members = library_packages();
    if members.is_empty() {
        eprintln!(
            "    {}",
            render("en", "xtask.no_members", &[("id", stage.id)])
        );
        return false;
    }
    members.into_iter().all(|member| {
        let extra = package_extra(&member);
        println!("    └ {}", member.name);
        launch_one(stage, &extra, gate)
    })
}

/// 单条命令执行：计时并按退出状态归类成败；入口缺失与非零退出分别记录。
/// 基准阶段捕获输出以归档对比，变异测试阶段加 kill rate 裁决，其余阶段输出继承终端流式回显。
fn launch_one(stage: &Stage, extra: &[String], gate: &GateConfig) -> bool {
    let started = Instant::now();
    let (program, mut args) = command_line(stage, extra);
    args = apply_gate_threshold(args, stage, gate);
    if stage.id == "mutants" {
        return launch_mutants(program, args, gate, started);
    }
    let status = if stage.id == "bench" {
        run_bench(program, args, gate)
    } else {
        Command::new(program).args(args).status()
    };
    let elapsed = format_elapsed(started);
    match status {
        Ok(status) if status.success() => {
            println!("    {}", render("en", "xtask.ok", &[("elapsed", &elapsed)]));
            true
        }
        Ok(status) => {
            let code = status
                .code()
                .map_or_else(|| "?".to_owned(), |c| c.to_string());
            eprintln!(
                "    {}",
                render("en", "xtask.exit_failed", &[("code", &code)])
            );
            false
        }
        Err(error) => {
            eprintln!(
                "    {}",
                render(
                    "en",
                    "xtask.spawn_failed",
                    &[("program", stage.program), ("error", &error.to_string())]
                )
            );
            false
        }
    }
}

/// 按门禁配置向命令行追加阶段专属阈值；其余阶段命令骨架保持不变。
fn apply_gate_threshold(mut args: Vec<String>, stage: &Stage, gate: &GateConfig) -> Vec<String> {
    if stage.id == "cov" {
        args.push("--fail-under-lines".to_owned());
        args.push(gate.cov.line_floor_pct.to_string());
    }
    args
}

/// 变异测试阶段：工具退出码 + kill rate 门槛双裁决。
///
/// `cargo mutants` 退出码 2 表示存在漏网变异体；随后由 [`mutate::Summary`] 读 `mutants.out`
/// 四清单复核 `[mutants].kill_floor_pct`。任一不过即阶段失败，便于把「0 漏网」设为长期门槛
/// 的同时用当前实测基线渐进逼近。
fn launch_mutants(program: String, args: Vec<String>, gate: &GateConfig, started: Instant) -> bool {
    let tool_ok = matches!(Command::new(program).args(args).status(), Ok(s) if s.success());
    let summary = mutate::Summary::from_dir("mutants.out");
    let rate = summary.kill_rate().unwrap_or(0.0);
    eprintln!(
        "    mutants caught={} missed={} timeout={} unviable={} kill={:.1}% floor={:.1}%",
        summary.caught,
        summary.missed,
        summary.timed_out,
        summary.unviable,
        rate * 100.0,
        gate.mutants.kill_floor_pct
    );
    let passed = tool_ok && summary.pass(gate.mutants.kill_floor_pct);
    let elapsed = format_elapsed(started);
    if passed {
        println!("    {}", render("en", "xtask.ok", &[("elapsed", &elapsed)]));
    } else {
        eprintln!(
            "    {}",
            render("en", "xtask.exit_failed", &[("code", "kill-rate")])
        );
    }
    passed
}

/// 基准阶段：捕获 stdout/stderr 并原样透传，成功后归档自研报告行并比对基线；回归只告警不阻断。
fn run_bench(
    program: String,
    args: Vec<String>,
    gate: &GateConfig,
) -> std::io::Result<std::process::ExitStatus> {
    let output = Command::new(program).args(args).output()?;
    let _ = std::io::stdout().write_all(&output.stdout);
    let _ = std::io::stderr().write_all(&output.stderr);
    if output.status.success() {
        let text = capture_text(&output.stdout, &output.stderr);
        report_regressions(&text, gate);
    }
    Ok(output.status)
}

/// 合并捕获的标准输出与错误输出为解析文本；非 UTF-8 字节按替换字符无损降级。
fn capture_text(stdout: &[u8], stderr: &[u8]) -> String {
    let mut text = String::from_utf8_lossy(stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(stderr));
    text
}

/// 解析当前报告行，读基线比对并覆写归档；逐条打印回归告警。归档写入失败不阻断阶段成败。
fn report_regressions(text: &str, gate: &GateConfig) {
    let regressions = report_from_text(text, &gate.bench.archive_dir, gate.bench.regression_limit);
    for regression in regressions {
        eprintln!(
            "    {}",
            render(
                "en",
                "xtask.bench_regression",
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
        println!("{}", render("en", "xtask.summary_ok", &[("n", &total)]));
        0
    } else {
        let total = failed.len().to_string();
        let ids = failed.join(", ");
        eprintln!(
            "{}",
            render(
                "en",
                "xtask.summary_failed",
                &[("n", &total), ("ids", &ids)]
            )
        );
        1
    }
}

/// 打印阶段表：id、分类、默认标记与命令。
fn print_table(stages: &[&Stage]) {
    for stage in stages {
        let default = if stage.default { "default" } else { "ondemand" };
        let args = stage.args.join(" ");
        println!(
            "{}",
            render(
                "en",
                "xtask.list_row",
                &[
                    ("id", stage.id),
                    ("category", stage.category),
                    ("default", default),
                    ("program", stage.program),
                    ("args", &args)
                ]
            )
        );
    }
}

/// 耗时格式化为秒，保留两位小数。
fn format_elapsed(started: Instant) -> String {
    format!("{:.2}s", started.elapsed().as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    /// 构造局部测试阶段（命令拼装类纯函数不要求 `'static` 生命周期）。
    fn stage(id: &'static str, program: &'static str, args: &'static [&'static str]) -> Stage {
        Stage {
            id,
            category: "lint",
            tool: "test",
            program,
            args,
            default: false,
            per_package: false,
        }
    }

    /// 从阶段表取一条 `'static` 条目，供需要 `&'static Stage` 的汇总结果复用。
    fn static_stage(id: &str) -> &'static Stage {
        crate::stage::STAGES
            .iter()
            .find(|candidate| candidate.id == id)
            .expect("stage present in table")
    }

    rstest!(command_line_appends_extra_after_base_args, [] {
        let stage = stage("check", "cargo", &["check", "--workspace"]);
        let (program, args) = command_line(&stage, &["-p".into(), "llm2".into()]);
        assert_eq!(program, "cargo");
        assert_eq!(args, vec!["check", "--workspace", "-p", "llm2"]);
    });

    rstest!(package_extra_single_target_lib_only, [] {
        let member = Member {
            name: "llm2".into(),
            both_targets: false,
        };
        assert_eq!(package_extra(&member), vec!["-p", "llm2"]);
    });

    rstest!(package_extra_dual_target_adds_lib, [] {
        let member = Member {
            name: "dual".into(),
            both_targets: true,
        };
        assert_eq!(package_extra(&member), vec!["-p", "dual", "--lib"]);
    });

    rstest!(cov_stage_injects_floor_threshold, [] {
        let gate = GateConfig::default();
        let cov = stage("cov", "cargo", &["llvm-cov", "nextest"]);
        let args = apply_gate_threshold(Vec::new(), &cov, &gate);
        let at = args
            .iter()
            .position(|arg| arg == "--fail-under-lines")
            .expect("floor flag injected");
        assert_eq!(args[at + 1], gate.cov.line_floor_pct.to_string());
    });

    rstest!(other_stage_leaves_args_untouched, [] {
        let gate = GateConfig::default();
        let check = stage("check", "cargo", &["check"]);
        assert_eq!(
            apply_gate_threshold(Vec::new(), &check, &gate),
            Vec::<String>::new()
        );
    });

    rstest!(summarize_all_passed_is_zero, [] {
        let outcomes = [Outcome {
            stage: static_stage("check"),
            passed: true,
        }];
        assert_eq!(summarize(&outcomes), 0);
    });

    rstest!(summarize_any_failure_is_one, [] {
        let outcomes = [Outcome {
            stage: static_stage("check"),
            passed: false,
        }];
        assert_eq!(summarize(&outcomes), 1);
    });

    rstest!(capture_text_merges_streams_and_degrades_invalid_utf8, [] {
        assert_eq!(capture_text(b"out", b"err"), "outerr");
        let broken = capture_text(&[0xFF, 0xFE], b"");
        assert!(broken.contains('\u{FFFD}'));
    });
}
