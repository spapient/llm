//! 阶段执行：dry-run、耗时计量、入口缺失归类与失败聚合。
//!
//! 所选阶段全部跑完再汇总，不因首条失败短路；退出码 `0` 全过、`1` 有失败、
//! `2` 为参数或阶段表自洽缺陷。提示文案统一经 `llm::std::i18n::render` 取字典。

use std::io::Write;
use std::process::Command;
use std::time::Instant;

use llm::std::i18n::render;
use testkit::baseline::report_from_text;
use testkit::gate::{FuzzGate, GateConfig};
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
        let Some(meta) = read_manifest(manifest) else {
            return;
        };
        let src = dir
            .map(|d| d.join("src"))
            .unwrap_or_else(|| std::path::PathBuf::from("src"));
        let has_bin = src.join("main.rs").exists() || meta.has_bin;
        let both_targets = src.join("lib.rs").exists() && has_bin;
        if !seen.contains(&meta.name) {
            seen.push(meta.name.clone());
            members.push(Member {
                name: meta.name,
                both_targets,
            });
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

/// manifest 读出的包元数据：`[package]` 的 `name` 与是否声明 `[[bin]]`。
struct ManifestMeta {
    name: String,
    has_bin: bool,
}

/// 一次扫描读出包名与 bin 目标标记；manifest 缺失或无包名返回 `None`。
fn read_manifest(manifest: &std::path::Path) -> Option<ManifestMeta> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let mut in_package = false;
    let mut name: Option<String> = None;
    let mut has_bin = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "[[bin]]" {
            has_bin = true;
        }
        match trimmed {
            "[package]" => in_package = true,
            head if head.starts_with('[') => in_package = false,
            _ if in_package && name.is_none() => {
                name = key_value(trimmed, "name").map(str::to_owned);
            }
            _ => {}
        }
    }
    Some(ManifestMeta {
        name: name?,
        has_bin,
    })
}

/// `key = value` 行取裸值；键名精确匹配（避免前缀误命中），值剥去引号；非等值行返回 `None`。
fn key_value<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let (k, v) = line.split_once('=')?;
    (k.trim() == key).then_some(v.trim().trim_matches('"'))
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
        let Some(entries) = key_value(trimmed, "members") else {
            continue;
        };
        let inner = entries
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(entries.trim());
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

/// 阶段启动策略：标准流式 spawn、基准输出捕获归档、变异测试 kill-rate 裁决、逐 feature 编译矩阵、libFuzzer 逐靶有界运行。
enum Launch {
    Standard,
    Benchmark,
    Mutants,
    FeatureMatrix,
    Fuzz,
    Machines,
}

/// 阶段专属执行路径单点分派；新增专属阶段只在此映射，不改启动主流程。
fn launch_strategy(stage: &Stage) -> Launch {
    match stage.id {
        "bench" | "gpu-bench" => Launch::Benchmark,
        "mutants" => Launch::Mutants,
        "check-features" => Launch::FeatureMatrix,
        "fuzz" => Launch::Fuzz,
        "machines" => Launch::Machines,
        _ => Launch::Standard,
    }
}

/// 门禁执行器；持有 dry-run 开关与装载一次的门禁 / fuzz 配置，阶段命令本身不持状态。
pub struct Runner {
    dry_run: bool,
    gate: GateConfig,
    fuzz: FuzzGate,
}

impl Runner {
    /// 由选择结果构造执行器；门禁配置经清单锚点 `gate_archive` 从 `.cargo/testkit/gate.toml`、
    /// fuzz 口径经 `fuzz_archive` 从 `.cargo/testkit/fuzz.toml` 各装载一次，失败回退内置默认。
    pub fn new(dry_run: bool) -> Self {
        Self {
            dry_run,
            gate: GateConfig::resolved(),
            fuzz: FuzzGate::resolved(),
        }
    }

    /// 阶段表自洽校验：委托 [`stage::health`]（id 唯一、分类白名单、工具 / 入口非空）。
    pub fn registry_health() -> Result<(), &'static str> {
        crate::stage::health()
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
            dry_run(stage, &self.gate, &self.fuzz)
        } else {
            launch(stage, &self.gate, &self.fuzz)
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
fn dry_run(stage: &Stage, gate: &GateConfig, fuzz: &FuzzGate) -> bool {
    match launch_strategy(stage) {
        Launch::FeatureMatrix => {
            for check in crate::matrix::feature_check_matrix() {
                println!(
                    "    {} {} [{}]",
                    stage.program,
                    check.check_args().join(" "),
                    check.label
                );
            }
            return true;
        }
        Launch::Fuzz => {
            for target in testkit::fuzz::EXECUTORS {
                println!("    {}", fuzz_command(target, fuzz).join(" "));
            }
            return true;
        }
        Launch::Machines => {
            return match crate::machines::planned() {
                Ok(lines) => lines.iter().all(|line| {
                    println!("    {line}");
                    true
                }),
                Err(reason) => {
                    eprintln!("    {reason}");
                    false
                }
            };
        }
        _ => {}
    }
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
fn launch(stage: &Stage, gate: &GateConfig, fuzz: &FuzzGate) -> bool {
    if stage.per_package {
        launch_per_package(stage, gate, fuzz)
    } else if matches!(launch_strategy(stage), Launch::FeatureMatrix) {
        launch_feature_matrix(stage, gate)
    } else if matches!(launch_strategy(stage), Launch::Fuzz) {
        launch_fuzz(stage, fuzz)
    } else if matches!(launch_strategy(stage), Launch::Machines) {
        crate::machines::run()
    } else {
        launch_one(stage, &[], gate, fuzz)
    }
}

/// 逐 feature 编译矩阵：逐条目 spawn `cargo check`；任一条目失败即矩阵失败。
fn launch_feature_matrix(stage: &Stage, _gate: &GateConfig) -> bool {
    crate::matrix::feature_check_matrix()
        .into_iter()
        .all(|check| {
            println!("    [{}]", check.label);
            spawn_standard(stage.program, &check.check_args(), stage)
        })
}

/// libFuzzer 单靶命令：nightly 工具链选择 + `cargo fuzz run <target>`，靶名后接语料目录
/// 位置参数，`--` 之后收有界轮次 / 墙钟上限 / 崩溃产物前缀。项目 / 语料 / 产物目录取 fuzz 档案（见 [`FuzzGate`]）。
fn fuzz_command(target: &str, fuzz: &FuzzGate) -> Vec<String> {
    let f = fuzz;
    let corpus_dir = format!("{}/{}", f.corpus_dir.trim_end_matches('/'), target);
    let artifact_prefix = format!("{}/", f.artifact_dir.trim_end_matches('/'));
    vec![
        "+nightly".to_owned(),
        "fuzz".to_owned(),
        "run".to_owned(),
        target.to_owned(),
        corpus_dir,
        "--fuzz-dir".to_owned(),
        f.fuzz_dir.clone(),
        "--".to_owned(),
        format!("-runs={}", f.runs),
        format!("-max_total_time={}", f.max_total_time),
        format!("-artifact_prefix={artifact_prefix}"),
    ]
}

/// libFuzzer 阶段：逐注册表靶有界运行；任一靶崩溃 / sanitizer 报错 / 非零退出即阶段失败。
fn launch_fuzz(stage: &Stage, fuzz: &FuzzGate) -> bool {
    testkit::fuzz::EXECUTORS.iter().all(|target| {
        println!("    └ {target}");
        let args = fuzz_command(target, fuzz);
        spawn_standard(stage.program, &args, stage)
    })
}

/// crate 级工具的追加参数：`-p <pkg>`；双 target 包补 `--lib`。纯拼装，不含 spawn，便于单测复核。
pub(crate) fn package_extra(member: &Member) -> Vec<String> {
    let mut extra = vec!["-p".to_owned(), member.name.clone()];
    if member.both_targets {
        extra.push("--lib".to_owned());
    }
    extra
}

/// 构造单阶段命令：cargo 选项（含追加的 `-p <pkg>` / `--lib`）收在 `--` 之前，测试过滤器收在其后；
/// 无 `--` 的阶段追加参数直接落末尾。spawn 交由 [`launch_one`]。
pub(crate) fn command_line(stage: &Stage, extra: &[String]) -> (String, Vec<String>) {
    let mut before: Vec<String> = Vec::new();
    let mut after: Vec<String> = Vec::new();
    let mut split = false;
    for &arg in stage.args.iter() {
        if arg == "--" {
            split = true;
            continue;
        }
        if split {
            after.push(arg.to_owned());
        } else {
            before.push(arg.to_owned());
        }
    }
    before.extend(extra.iter().cloned());
    let mut args = before;
    if split {
        args.push("--".to_owned());
        args.extend(after);
    }
    (stage.program.to_owned(), args)
}

/// crate 级工具：对每个库成员追加 `-p <pkg>`（双 target 包补 `--lib`），任一成员失败即阶段失败。
fn launch_per_package(stage: &Stage, gate: &GateConfig, fuzz: &FuzzGate) -> bool {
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
        launch_one(stage, &extra, gate, fuzz)
    })
}

/// 单条命令执行：计时并按启动策略归类成败；标准路径区分退出码与入口缺失，基准捕获归档，变异走 kill-rate 裁决。
fn launch_one(stage: &Stage, extra: &[String], gate: &GateConfig, fuzz: &FuzzGate) -> bool {
    let started = Instant::now();
    let mut extra = extra.to_vec();
    extra.extend(feature_args(stage));
    let (program, mut args) = command_line(stage, &extra);
    args = apply_gate_threshold(args, stage, gate);
    let strategy = launch_strategy(stage);
    let passed = match strategy {
        Launch::Standard => spawn_standard(&program, &args, stage),
        Launch::Benchmark => run_bench(&program, &args, stage, gate),
        Launch::Mutants => launch_mutants(&program, &args, gate),
        // 矩阵阶段在 [`launch`] 前置分派到 [`launch_feature_matrix`]；此处只作穷尽兜底。
        Launch::FeatureMatrix => spawn_standard(&program, &args, stage),
        // fuzz 阶段在 [`launch`] 前置分派到 [`launch_fuzz`]；此处只作穷尽兜底。
        Launch::Fuzz => launch_fuzz(stage, fuzz),
        // machines 阶段在 [`launch`] 前置分派到 [`crate::machines::run`]；此处只作穷尽兜底。
        Launch::Machines => crate::machines::run(),
    };
    let elapsed = format_elapsed(started);
    if passed {
        println!("    {}", render("en", "xtask.ok", &[("elapsed", &elapsed)]));
    } else if !matches!(strategy, Launch::Standard) {
        eprintln!(
            "    {}",
            render("en", "xtask.exit_failed", &[("code", "?")])
        );
    }
    passed
}

/// 标准流式 spawn：非零退出报退出码，入口缺失报 spawn 失败；终端输出继承回显。
fn spawn_standard(program: &str, args: &[String], stage: &Stage) -> bool {
    match Command::new(program).args(args).status() {
        Ok(status) if status.success() => true,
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

/// gpu-bench 阶段：后端 feature 由 `LLM_BENCH_FEATURES` 注入。cargo 选项须落在 `--` 之前，
/// 故经 `extra` 通道进入 before-dash；未设或空串不注入，设备用例按 cfg 编译跳过。
pub(crate) fn feature_args(stage: &Stage) -> Vec<String> {
    if stage.id != "gpu-bench" {
        return Vec::new();
    }
    match std::env::var("LLM_BENCH_FEATURES") {
        Ok(features) if !features.trim().is_empty() => {
            vec!["--features".to_owned(), features.trim().to_owned()]
        }
        _ => Vec::new(),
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
fn launch_mutants(program: &str, args: &[String], gate: &GateConfig) -> bool {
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
    tool_ok && summary.pass(gate.mutants.kill_floor_pct)
}

/// 基准阶段：捕获 stdout/stderr 并原样透传，成功后归档自研报告行并比对基线；回归只告警不阻断。
fn run_bench(program: &str, args: &[String], stage: &Stage, gate: &GateConfig) -> bool {
    let Ok(output) = Command::new(program).args(args).output() else {
        return false;
    };
    let _ = std::io::stdout().write_all(&output.stdout);
    let _ = std::io::stderr().write_all(&output.stderr);
    if output.status.success() {
        report_regressions(&capture_text(&output.stdout, &output.stderr), stage, gate);
    }
    output.status.success()
}

/// 基准归档目录：CPU boundary 基线入 `bench.archive_dir`；GPU 真机基线入其子目录 `gpu/`，
/// 两档 `persist()` 各自全量覆写、互不清理；基线绑定同一机器画像，跨机器不可直接比较。
pub(crate) fn bench_archive_dir(stage: &Stage, gate: &GateConfig) -> String {
    if stage.id == "gpu-bench" {
        std::path::Path::new(&gate.bench.archive_dir)
            .join("gpu")
            .to_str()
            .map(str::to_owned)
            .unwrap_or_else(|| gate.bench.archive_dir.clone())
    } else {
        gate.bench.archive_dir.clone()
    }
}

/// 合并捕获的标准输出与错误输出为解析文本；非 UTF-8 字节按替换字符无损降级。
fn capture_text(stdout: &[u8], stderr: &[u8]) -> String {
    let mut text = String::from_utf8_lossy(stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(stderr));
    text
}

/// 解析当前报告行，读基线比对并覆写归档；逐条打印回归告警。归档写入失败不阻断阶段成败。
fn report_regressions(text: &str, stage: &Stage, gate: &GateConfig) {
    let archive_dir = bench_archive_dir(stage, gate);
    let regressions = report_from_text(text, &archive_dir, gate.bench.regression_limit);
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
        let default = if stage.is_default {
            "default"
        } else {
            "ondemand"
        };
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
    use llm::rstest;

    /// 构造局部测试阶段（命令拼装类纯函数不要求 `'static` 生命周期）。
    fn stage(id: &'static str, program: &'static str, args: &'static [&'static str]) -> Stage {
        Stage {
            id,
            category: "lint",
            tool: "test",
            program,
            args,
            is_default: false,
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
        let (program, args) = command_line(&stage, &["-p".into(), "llm".into()]);
        assert_eq!(program, "cargo");
        assert_eq!(args, vec!["check", "--workspace", "-p", "llm"]);
    });

    rstest!(package_extra_single_target_lib_only, [] {
        let member = Member {
            name: "llm".into(),
            both_targets: false,
        };
        assert_eq!(package_extra(&member), vec!["-p", "llm"]);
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

    rstest!(fuzz_command_injects_project_corpus_and_artifact_dirs, [] {
        let fuzz = FuzzGate::default();
        let args = fuzz_command("toml_parse", &fuzz);
        let sep = args.iter().position(|a| a == "--").expect("separator");
        // 语料目录是 cargo-fuzz 位置参数，位于靶名之后、`--` 之前：`<corpus_dir>/<target>`。
        let run_at = args.iter().position(|a| a == "run").expect("run");
        let target_at = run_at + 1;
        let expected_corpus = format!(
            "{}/{}",
            fuzz.corpus_dir.trim_end_matches('/'),
            "toml_parse"
        );
        assert_eq!(&args[target_at], "toml_parse");
        assert_eq!(&args[target_at + 1], &expected_corpus);
        assert!(target_at + 1 < sep);
        // --fuzz-dir <dir> 是 cargo-fuzz 自身选项（分离两参数），位于 `--` 之前。
        let dir_at = args
            .iter()
            .position(|a| a == "--fuzz-dir")
            .expect("fuzz-dir flag");
        assert!(dir_at < sep);
        assert_eq!(&args[dir_at + 1], &fuzz.fuzz_dir);
        // 产物前缀是 libFuzzer flag，位于 `--` 之后，单参数 `-artifact_prefix=<dir>/`。
        let prefix_arg = args[sep + 1..]
            .iter()
            .find(|a| a.starts_with("-artifact_prefix="))
            .expect("artifact prefix");
        let prefix = prefix_arg
            .strip_prefix("-artifact_prefix=")
            .expect("prefix value");
        assert!(prefix.ends_with('/'));
        assert_eq!(
            prefix,
            format!("{}/", fuzz.artifact_dir.trim_end_matches('/'))
        );
        assert!(sep < args.iter().position(|a| a.starts_with("-runs=")).expect("runs flag"));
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

    rstest!(launch_strategy_maps_specialized_stages, [] {
        assert!(matches!(
            launch_strategy(static_stage("bench")),
            Launch::Benchmark
        ));
        assert!(matches!(
            launch_strategy(static_stage("mutants")),
            Launch::Mutants
        ));
        assert!(matches!(
            launch_strategy(static_stage("check")),
            Launch::Standard
        ));
    });

    rstest!(key_value_matches_exact_key_only, [] {
        assert_eq!(key_value("name = \"llm\"", "name"), Some("llm"));
        assert_eq!(key_value("named = \"x\"", "name"), None);
        assert_eq!(key_value("version = \"1.0\"", "name"), None);
    });

    rstest!(registry_health_table_is_consistent, [] {
        Runner::registry_health().expect("stage table healthy");
    });

    rstest!(manifest_name_read_from_package_section, [] {
        let dir = std::env::temp_dir().join(format!("llm-xtask-manifest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let manifest = dir.join("Cargo.toml");
        std::fs::write(
            &manifest,
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        )
        .expect("write manifest");
        assert_eq!(
            read_manifest(&manifest).map(|meta| meta.name),
            Some("demo".to_owned())
        );
        let _ = std::fs::remove_dir_all(&dir);
    });
}
