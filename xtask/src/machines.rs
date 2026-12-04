//! 真机矩阵：`.cargo/machines.toml` 声明机器，`HEAD` 快照经 `git archive` 分发，远端只按固定
//! 分段标记回传输出；计数与裁决一律回到本机解析，出统一表格与 JSON 报告。
//!
//! 分段口径：`LLM_MATRIX section <build|lib|testkit>` 切换当前段，`LLM_MATRIX rc=<n>` 回传该段
//! cargo 退出码。裁决看四件事：各段退出码为 0、失败用例为 0、错误行为 0（含桥编译器报错——桥
//! 编译失败时驱动按无设备跳过，用例会显示 ok），且声明了特性栈的机器必须有该栈用例真实通过。

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use llm::std::json::{encode, Json};
use llm::std::toml::{self, Value};

const MANIFEST: &str = ".cargo/machines.toml";
const MARK: &str = "LLM_MATRIX ";
/// 各段 cargo 命令：构建只验可编译，lib 与 testkit 各自累计用例计数。
const SECTION_COMMANDS: [(&str, &str); 3] = [
    ("build", "test --lib --no-run"),
    ("lib", "test --lib"),
    ("testkit", "test -p testkit"),
];
/// bash 端只回传裁决所需的行，压低传输量；cmd 无等价工具，原样回传。
const FILTER: &str = r"^test result|^test .*FAILED|panicked|^error|error:|\[parallel\]|Finished";
/// 远端脚本自身所需工具的缺省路径；清单 `[matrix] path` 可覆盖。
const BASE_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
/// ssh 保活：握手限时 20 秒，链路失联约 1 分钟即判失败，不空等整机时限。
const SSH_OPTIONS: [&str; 6] = [
    "-o",
    "ConnectTimeout=20",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=4",
];
/// 单机时限：覆盖慢盘上的全量构建加回归。
const MACHINE_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const EMPTY: Section = Section {
    passed: 0,
    failed: 0,
    ignored: 0,
    rc: None,
    errors: 0,
};

/// 一台真机：连接别名、系统、快照根目录、特性栈、工具链环境与就绪命令。
#[derive(Clone, Debug, PartialEq)]
struct Machine {
    id: String,
    os: String,
    ssh: String,
    local: bool,
    windows: bool,
    root: String,
    features: Vec<String>,
    env: Vec<String>,
    setup: Vec<String>,
}

impl Machine {
    /// 快照目录名：`<prefix>-<短哈希>`。
    fn name(&self, prefix: &str, hash: &str) -> String {
        format!("{prefix}-{hash}")
    }

    /// 快照落点；本机即工作区本身。
    fn dir(&self, prefix: &str, hash: &str) -> String {
        if self.local {
            return ".".to_owned();
        }
        let sep = if self.windows { '\\' } else { '/' };
        format!(
            "{}{sep}{}",
            self.root.trim_end_matches(['\\', '/']),
            self.name(prefix, hash)
        )
    }

    /// Windows 快照根目录：scp 目标用正斜杠，cmd 命令用反斜杠，均以分隔符结尾。
    fn home(&self, scp: bool) -> String {
        let trimmed = self.root.trim_end_matches(['\\', '/']);
        match scp {
            true => format!("{}/", trimmed.replace('\\', "/")),
            false => format!("{}\\", trimmed),
        }
    }

    /// 段内 cargo 命令；testkit 的特性名加 `llm/` 前缀。
    fn command(&self, section: &str) -> String {
        let scope = SECTION_COMMANDS
            .iter()
            .find(|(id, _)| *id == section)
            .map_or("", |(_, scope)| *scope);
        let prefix = usize::from(section == "testkit");
        let features: Vec<String> = self
            .features
            .iter()
            .map(|feature| match prefix {
                0 => feature.clone(),
                _ => format!("llm/{feature}"),
            })
            .collect();
        let tail = match features.is_empty() {
            true => String::new(),
            false => format!(" --features {}", features.join(",")),
        };
        format!("cargo {scope}{tail}")
    }

    /// 输出筛选：通用规则之外，保留已声明特性栈的逐条通过行，供设备用例计数。
    fn filter(&self) -> String {
        match self.features.is_empty() {
            true => FILTER.to_owned(),
            false => format!(
                r"{FILTER}|^test [^ ]*({})[^ ]* \.\.\. ok",
                self.features.join("|")
            ),
        }
    }

    /// bash 脚本：进入快照目录、装载工具链环境，逐段「打标记 → 执行 → 回传退出码」，
    /// 末尾回传桥缓存中已链接的桥产物数。
    fn sh_script(&self, path: &str, prefix: &str, hash: &str) -> String {
        let mut lines: Vec<String> = vec!["set -u".to_owned()];
        if !self.local {
            lines.push(format!(
                "cd {} || {{ echo \"{MARK}rc=97\"; exit 97; }}",
                self.dir(prefix, hash)
            ));
            lines.push(format!("export PATH=\"{path}:$PATH\""));
            lines.push("source ~/.cargo/env 2>/dev/null || true".to_owned());
        }
        // 双引号保留 `$PATH` 等远端展开；单引号会把 `$PATH` 变成字面量并抹掉原有 PATH。
        lines.extend(self.env.iter().map(|kv| format!("export \"{kv}\"")));
        lines.extend(self.setup.iter().cloned());
        for (section, _) in SECTION_COMMANDS {
            lines.push(format!("echo \"{MARK}section {section}\""));
            lines.push(format!(
                "{} 2>&1 | grep -E '{}' | tail -n 200",
                self.command(section),
                self.filter()
            ));
            lines.push(format!("echo \"{MARK}rc=${{PIPESTATUS[0]}}\""));
        }
        if !self.local && !self.windows && !self.features.is_empty() {
            let dirs = self
                .features
                .iter()
                .map(|feature| format!("\"${{TMPDIR:-/tmp}}/llm-native/{feature}\""))
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(format!(
                "echo \"{MARK}bridge=$(find {dirs} -name '*.so*' -type f 2>/dev/null | wc -l)\""
            ));
        }
        lines.push(format!("echo \"{MARK}section end\""));
        lines.join("\n")
    }

    /// cmd 脚本：同一分段口径，输出原样回传。
    fn cmd_script(&self, prefix: &str, hash: &str) -> String {
        let mut lines: Vec<String> = vec![format!(
            "@echo off\r\ncd /d {} || (echo {MARK}rc=97 & exit /b 97)",
            self.dir(prefix, hash)
        )];
        for (section, _) in SECTION_COMMANDS {
            lines.push(format!("echo {MARK}section {section}"));
            lines.push(format!("{} 2>&1", self.command(section)));
            lines.push(format!("echo {MARK}rc=%ERRORLEVEL%"));
        }
        lines.push(format!("echo {MARK}section end"));
        lines.join("\r\n")
    }

    fn script(&self, path: &str, prefix: &str, hash: &str) -> String {
        match self.windows {
            true => self.cmd_script(prefix, hash),
            false => self.sh_script(path, prefix, hash),
        }
    }
}

/// 一次矩阵执行的全部输入：快照身份、远端基础工具路径、报告目录与机器清单。
struct Plan {
    prefix: String,
    path: String,
    hash: String,
    tarball: PathBuf,
    out: PathBuf,
    machines: Vec<Machine>,
}

/// 单段累计：用例计数、cargo 退出码与错误行数。
#[derive(Clone, Debug, Default, PartialEq)]
struct Section {
    passed: u32,
    failed: u32,
    ignored: u32,
    rc: Option<i32>,
    errors: u32,
}

impl Section {
    fn ok(&self) -> bool {
        self.rc == Some(0) && self.failed == 0 && self.errors == 0
    }

    fn json(&self) -> Json {
        obj([
            ("passed", num(self.passed)),
            ("failed", num(self.failed)),
            ("ignored", num(self.ignored)),
            ("rc", self.rc.map_or(Json::Null, |rc| Json::Num(rc as f64))),
            ("error_lines", num(self.errors)),
        ])
    }
}

/// 一台机器的解析结果：各段累计、特性栈用例通过数与并行证据行。
#[derive(Clone, Debug, Default, PartialEq)]
struct Report {
    sections: BTreeMap<&'static str, Section>,
    stack_cases: u32,
    /// 桥缓存中已链接的桥产物数；`None` 表示该机脚本未回传（本机与 Windows）。
    bridge: Option<u32>,
    parallel: Vec<String>,
}

impl Report {
    fn section(&self, id: &str) -> &Section {
        self.sections.get(id).unwrap_or(&EMPTY)
    }

    /// 未通过的分段及其退出码（裁决通过时为空），供表格行直接显示。
    fn failed_sections(&self) -> Vec<String> {
        SECTION_COMMANDS
            .iter()
            .filter(|(id, _)| !self.section(id).ok())
            .map(|(id, _)| {
                let section = self.section(id);
                format!(
                    "{id}: rc={:?} failed={} error_lines={}",
                    section.rc, section.failed, section.errors
                )
            })
            .collect()
    }

    fn error_lines(&self) -> u32 {
        SECTION_COMMANDS
            .iter()
            .map(|(id, _)| self.section(id).errors)
            .sum()
    }

    /// 裁决：各段通过，且声明了特性栈的机器必须同时满足两条——该栈用例真实通过、
    /// 桥缓存里有已链接的桥产物（防桥编译失败后用例按无设备跳过却显示 ok 的无效通过）。
    fn passed(&self, features: &[String]) -> bool {
        SECTION_COMMANDS.iter().all(|(id, _)| self.section(id).ok())
            && (features.is_empty() || (self.stack_cases > 0 && self.bridge != Some(0)))
    }

    fn json(&self) -> Json {
        let rows: Vec<Json> = SECTION_COMMANDS
            .iter()
            .map(|(id, _)| {
                obj([
                    ("name", Json::Str((*id).to_owned())),
                    ("counts", self.section(id).json()),
                ])
            })
            .collect();
        obj([
            ("sections", Json::Arr(rows)),
            ("device_cases", num(self.stack_cases)),
            (
                "bridge_artifacts",
                self.bridge
                    .map_or(Json::Null, |count| Json::Num(f64::from(count))),
            ),
            (
                "parallel",
                Json::Arr(
                    self.parallel
                        .iter()
                        .map(|line| Json::Str(line.clone()))
                        .collect(),
                ),
            ),
        ])
    }
}

/// 单机结果：机器、解析报告、耗时（秒）与分发失败原因。
struct Run {
    machine: Machine,
    report: Report,
    elapsed: u64,
    note: Option<String>,
}

impl Run {
    fn passed(&self) -> bool {
        self.note.is_none() && self.report.passed(&self.machine.features)
    }

    fn json(&self) -> Json {
        obj([
            ("id", Json::Str(self.machine.id.clone())),
            ("os", Json::Str(self.machine.os.clone())),
            ("features", list(&self.machine.features)),
            ("elapsed_s", Json::Num(self.elapsed as f64)),
            ("passed", Json::Bool(self.passed())),
            ("note", self.note.clone().map_or(Json::Null, Json::Str)),
            ("result", self.report.json()),
        ])
    }
}

/// 矩阵入口：装载清单 → 快照 → 逐机分发执行 → 解析裁决 → 报告。返回是否全部通过。
pub fn run() -> bool {
    let plan = load().and_then(|(prefix, path, machines)| {
        let out = report_dir();
        std::fs::create_dir_all(&out).map_err(|cause| format!("{}: {cause}", out.display()))?;
        snapshot(&prefix, &out).map(|(hash, tarball)| Plan {
            prefix,
            path,
            hash,
            tarball,
            out,
            machines,
        })
    });
    let plan = match plan {
        Ok(plan) => plan,
        Err(reason) => {
            eprintln!("machines: {reason}");
            return false;
        }
    };
    println!("machines: 快照 {}，报告 {}", plan.hash, plan.out.display());
    let runs: Vec<Run> = plan
        .machines
        .iter()
        .map(|machine| execute(&plan, machine))
        .collect();
    report(&plan, &runs)
}

/// dry-run 预览：列出将要执行的机器；清单不可解析时如实报错。
pub fn planned() -> Result<Vec<String>, String> {
    Ok(load()?
        .2
        .iter()
        .map(|machine| {
            format!(
                "{} {} [{}]",
                machine.id,
                machine.os,
                machine.features.join(",")
            )
        })
        .collect())
}

/// 装载清单并按 `LLM_MACHINES` 取子集（缺省全量）。
fn load() -> Result<(String, String, Vec<Machine>), String> {
    let text = std::fs::read_to_string(MANIFEST).map_err(|cause| format!("{MANIFEST}: {cause}"))?;
    let (prefix, path, machines) = parse_manifest(&text)?;
    let picked: Vec<String> = std::env::var("LLM_MACHINES")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect();
    select(prefix, machines, &picked).map(|(prefix, machines)| (prefix, path, machines))
}

/// 清单 → 机器清单：`machines` 决定执行顺序；环境与就绪命令以双引号包裹下发，值内不得含会破坏引用的字符。
fn parse_manifest(text: &str) -> Result<(String, String, Vec<Machine>), String> {
    let table = toml::parse(text).map_err(|cause| format!("{MANIFEST}: {cause}"))?;
    let matrix = table
        .get("matrix")
        .and_then(Value::as_table)
        .ok_or_else(|| format!("{MANIFEST}: 缺少 [matrix] 表"))?;
    let group = table
        .get("machine")
        .and_then(Value::as_table)
        .ok_or_else(|| format!("{MANIFEST}: 缺少 [machine.<id>] 表"))?;
    let (prefix, path) = (
        field(matrix, "prefix", "llm"),
        field(matrix, "path", BASE_PATH),
    );
    let machines: Vec<Machine> = strings(matrix.get("machines"))?
        .iter()
        .map(|id| {
            let entry = group
                .get(id)
                .and_then(Value::as_table)
                .ok_or_else(|| format!("{MANIFEST}: machines 列出了未定义的机器 {id}"))?;
            let os = entry.get("os").and_then(Value::as_str).unwrap_or("linux");
            let machine = Machine {
                id: id.clone(),
                os: os.to_owned(),
                ssh: entry
                    .get("ssh")
                    .and_then(Value::as_str)
                    .unwrap_or(id)
                    .to_owned(),
                local: entry.get("local").and_then(Value::as_bool).unwrap_or(false),
                windows: os == "windows",
                root: entry
                    .get("root")
                    .and_then(Value::as_str)
                    .unwrap_or("/root")
                    .to_owned(),
                features: strings(entry.get("features"))?,
                env: strings(entry.get("env"))?,
                setup: strings(entry.get("setup"))?,
            };
            match machine
                .env
                .iter()
                .chain(&machine.setup)
                .any(|item| shell_active(item))
            {
                true => Err(format!(
                    "{MANIFEST}: {id} 的 env / setup 不得含双引号、反引号或反斜杠"
                )),
                false => Ok(machine),
            }
        })
        .collect::<Result<_, String>>()?;
    Ok((prefix, path, machines))
}

/// 按点选清单过滤；点选了未定义的机器即报错，空点选取全量。
fn select(
    prefix: String,
    machines: Vec<Machine>,
    picked: &[String],
) -> Result<(String, Vec<Machine>), String> {
    let unknown = picked
        .iter()
        .find(|id| !machines.iter().any(|machine| &machine.id == *id));
    match unknown {
        Some(id) => Err(format!("{MANIFEST}: LLM_MACHINES 含未知机器 {id}")),
        None => Ok((
            prefix,
            machines
                .into_iter()
                .filter(|machine| picked.is_empty() || picked.contains(&machine.id))
                .collect(),
        )),
    }
}

/// 是否含会破坏双引号引用的字符（`$` 保留给 `$PATH` 等远端展开）。
fn shell_active(item: &str) -> bool {
    item.contains(['"', '`', '\\'])
}

/// 取字符串字段；缺省回退 `fallback`。
fn field(table: &toml::Table, key: &str, fallback: &str) -> String {
    table
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or(fallback)
        .to_owned()
}

/// 取字符串数组；缺省为空，类型不符报错。
fn strings(value: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    value
        .as_array()
        .ok_or_else(|| "应为字符串数组".to_owned())?
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "应为字符串数组".to_owned())
        })
        .collect()
}

/// 导出 `HEAD` 快照（只含已提交内容，矩阵结果可按哈希复现）；同哈希快照复用。
fn snapshot(prefix: &str, out: &Path) -> Result<(String, PathBuf), String> {
    let hash = invoke(&["git", "rev-parse", "--short", "HEAD"], None)?
        .trim()
        .to_owned();
    let tarball = out.join(format!("{prefix}-{hash}.tar.gz"));
    if !tarball.exists() {
        invoke(
            &[
                "git",
                "archive",
                "--format=tar.gz",
                "-o",
                &tarball.to_string_lossy(),
                "HEAD",
            ],
            None,
        )?;
    }
    Ok((hash, tarball))
}

/// 单机执行：分发 → 回传 → 解析；原文与分发失败原因一并留档到 `<机器>.log`。
fn execute(plan: &Plan, machine: &Machine) -> Run {
    let started = Instant::now();
    let script = machine.script(&plan.path, &plan.prefix, &plan.hash);
    let outcome = match (machine.local, machine.windows) {
        (true, _) => invoke(&["bash", "-s"], Some(&script)),
        (false, false) => deploy_sh(plan, machine)
            .and_then(|()| invoke(&ssh(&machine.ssh, "bash -s"), Some(&script))),
        (false, true) => deploy_cmd(plan, machine, &script).and_then(|()| {
            invoke(
                &ssh(
                    &machine.ssh,
                    &format!("cmd /c {}win-matrix.cmd", machine.home(false)),
                ),
                None,
            )
        }),
    };
    let (text, note) = match outcome {
        Ok(text) => (text, None),
        Err(reason) => {
            eprintln!("machines: {} 分发或回传失败：{reason}", machine.id);
            (format!("{MARK}note {reason}"), Some(reason))
        }
    };
    let _ = std::fs::write(plan.out.join(format!("{}.log", machine.id)), &text);
    Run {
        machine: machine.clone(),
        report: parse(&text, &machine.features),
        elapsed: started.elapsed().as_secs(),
        note,
    }
}

/// bash 端分发：传快照到根目录并解压到快照目录（脚本经 stdin 下发，不落远端文件）。
fn deploy_sh(plan: &Plan, machine: &Machine) -> Result<(), String> {
    let (host, home) = (machine.ssh.as_str(), machine.home(true));
    let name = machine.name(&plan.prefix, &plan.hash);
    invoke(
        &[
            "scp",
            "-q",
            &plan.tarball.to_string_lossy(),
            &format!("{host}:{home}{name}.tar.gz"),
        ],
        None,
    )?;
    invoke(
        &ssh(
            host,
            &format!(
                "mkdir -p {0} && tar -xzf {1}{2}.tar.gz -C {0}",
                machine.dir(&plan.prefix, &plan.hash),
                home,
                name
            ),
        ),
        None,
    )
    .map(|_| ())
}

/// cmd 端分发：传快照与脚本，解压到快照目录。
fn deploy_cmd(plan: &Plan, machine: &Machine, script: &str) -> Result<(), String> {
    let (host, home) = (machine.ssh.as_str(), machine.home(true));
    let name = machine.name(&plan.prefix, &plan.hash);
    let local = plan.out.join("win-matrix.cmd");
    std::fs::write(&local, script).map_err(|cause| cause.to_string())?;
    invoke(
        &[
            "scp",
            "-q",
            &plan.tarball.to_string_lossy(),
            &format!("{host}:{home}{name}.tar.gz"),
        ],
        None,
    )?;
    invoke(
        &ssh(
            host,
            &format!(
                "cmd /c mkdir {0} 2>nul & tar -xzf {1}{2}.tar.gz -C {0}",
                machine.dir(&plan.prefix, &plan.hash),
                home,
                name
            ),
        ),
        None,
    )?;
    invoke(
        &[
            "scp",
            "-q",
            &local.to_string_lossy(),
            &format!("{host}:{home}win-matrix.cmd"),
        ],
        None,
    )
    .map(|_| ())
}

/// 组 ssh 命令行（含保活选项）。
fn ssh(host: &str, remote: &str) -> Vec<String> {
    ["ssh"]
        .into_iter()
        .chain(SSH_OPTIONS)
        .chain([host, remote])
        .map(str::to_owned)
        .collect()
}

/// 执行命令并回传合并输出：两条管道由读线程并发抽干（输出超过管道缓冲时避免对端阻塞），
/// 主线程轮询退出状态直至整机时限。
fn invoke<S: AsRef<str>>(args: &[S], input: Option<&str>) -> Result<String, String> {
    let program = args.first().ok_or_else(|| "空命令".to_owned())?.as_ref();
    let mut child = Command::new(program)
        .args(args[1..].iter().map(AsRef::as_ref))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|cause| format!("{program}: {cause}"))?;
    child.stdin.take().map_or(Ok(()), |mut pipe| {
        pipe.write_all(input.unwrap_or_default().as_bytes())
            .map_err(|cause| format!("{program}: stdin {cause}"))
    })?;
    let drain = |stream: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut text = String::new();
            if let Some(mut stream) = stream {
                let _ = stream.read_to_string(&mut text);
            }
            text
        })
    };
    let out = drain(
        child
            .stdout
            .take()
            .map(|stream| Box::new(stream) as Box<dyn Read + Send>),
    );
    let err = drain(
        child
            .stderr
            .take()
            .map(|stream| Box::new(stream) as Box<dyn Read + Send>),
    );
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < MACHINE_TIMEOUT => {
                std::thread::sleep(Duration::from_secs(2));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{program}: 超过整机时限 {:?}", MACHINE_TIMEOUT));
            }
            Err(cause) => return Err(format!("{program}: {cause}")),
        }
    };
    if !status.success() {
        return Err(format!(
            "{program}: 退出码 {}",
            status
                .code()
                .map_or("信号终止".to_owned(), |code| code.to_string())
        ));
    }
    let (out, err) = (
        out.join().unwrap_or_default(),
        err.join().unwrap_or_default(),
    );
    Ok(format!("{out}{err}"))
}

/// 解析回传文本：分段标记切换当前段，`test result:` 行累计计数，错误行与特性栈用例行另行计数。
fn parse(text: &str, features: &[String]) -> Report {
    let mut report = Report::default();
    let mut current: Option<&'static str> = None;
    for raw in text.lines() {
        let line = raw.trim_end();
        if let Some(rest) = line.strip_prefix(MARK) {
            current = marker(rest, current, &mut report);
            continue;
        }
        let Some(section) = current.map(|id| report.sections.entry(id).or_default()) else {
            continue;
        };
        tally(line, section);
        section.errors += u32::from(is_error(line));
        report.stack_cases += u32::from(is_stack_case(line, features));
        if line.contains("[parallel]") {
            report.parallel.push(line.to_owned());
        }
    }
    report
}

/// 处理标记行：切换当前段、为当前段记录 cargo 退出码，或记录桥产物数；其余标记不打断当前段。
fn marker(rest: &str, current: Option<&'static str>, report: &mut Report) -> Option<&'static str> {
    if let Some(name) = rest.strip_prefix("section ") {
        return SECTION_COMMANDS
            .iter()
            .find(|(id, _)| *id == name)
            .map(|(id, _)| *id);
    }
    if let Some(code) = rest.strip_prefix("rc=") {
        if let Some(section) = current.map(|id| report.sections.entry(id).or_default()) {
            section.rc = code.trim().parse().ok();
        }
    }
    if let Some(count) = rest.strip_prefix("bridge=") {
        report.bridge = count.trim().parse().ok();
    }
    current
}

/// 累计一行 `test result: … P passed; F failed; I ignored; …`。
fn tally(line: &str, section: &mut Section) {
    let Some(rest) = line.strip_prefix("test result:") else {
        return;
    };
    let slots: [(&str, &mut u32); 3] = [
        ("passed", &mut section.passed),
        ("failed", &mut section.failed),
        ("ignored", &mut section.ignored),
    ];
    for (word, slot) in slots {
        *slot += rest
            .split(';')
            .filter_map(|field| {
                field
                    .trim()
                    .strip_suffix(word)?
                    .split_whitespace()
                    .last()?
                    .parse::<u32>()
                    .ok()
            })
            .sum::<u32>();
    }
}

/// 错误行：Rust / C++ 编译器与运行时报错均含 `error:` 或 `error[E..]`。
fn is_error(line: &str) -> bool {
    line.contains("error:") || line.contains("error[E")
}

/// 特性栈用例：通过且名字含任一已声明的特性栈。
fn is_stack_case(line: &str, features: &[String]) -> bool {
    line.starts_with("test ")
        && line.ends_with("... ok")
        && features
            .iter()
            .any(|feature| line.contains(feature.as_str()))
}

/// 汇总表与 JSON 报告；返回是否全机通过。
fn report(plan: &Plan, runs: &[Run]) -> bool {
    println!(
        "\n{:<8} {:<8} {:<24} {:>10} {:>11} {:>7} {:>6} {:>5}  verdict",
        "machine", "os", "stacks", "lib p/f/i", "testkit p/f/i", "device", "bridge", "err"
    );
    for run in runs {
        let (lib, kit) = (run.report.section("lib"), run.report.section("testkit"));
        println!(
            "{:<8} {:<8} {:<24} {:>10} {:>11} {:>7} {:>6} {:>5}  {}",
            run.machine.id,
            run.machine.os,
            run.machine.features.join(","),
            counts(lib),
            counts(kit),
            run.report.stack_cases,
            run.report
                .bridge
                .map_or("-".to_owned(), |count| count.to_string()),
            run.report.error_lines(),
            verdict(run.passed())
        );
        run.report
            .failed_sections()
            .iter()
            .for_each(|line| println!("        {line}"));
        run.note
            .iter()
            .chain(&run.report.parallel)
            .take(4)
            .for_each(|line| println!("        {line}"));
    }
    let all = runs.iter().all(Run::passed);
    let json = obj([
        ("snapshot", Json::Str(plan.hash.clone())),
        ("passed", Json::Bool(all)),
        ("machines", Json::Arr(runs.iter().map(Run::json).collect())),
    ]);
    let path = plan.out.join("summary.json");
    match std::fs::write(&path, encode(&json)) {
        Err(cause) => {
            eprintln!("machines: {}: {cause}", path.display());
            return false;
        }
        Ok(()) => println!("\nmachines: 报告 {}", path.display()),
    }
    all
}

/// 报告目录：`target/machines/<Unix 秒>`。
fn report_dir() -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    PathBuf::from(format!("target/machines/{stamp}"))
}

fn counts(section: &Section) -> String {
    format!("{}/{}/{}", section.passed, section.failed, section.ignored)
}

fn verdict(passed: bool) -> &'static str {
    ["FAIL", "PASS"][usize::from(passed)]
}

fn num(value: u32) -> Json {
    Json::Num(f64::from(value))
}

fn list(values: &[String]) -> Json {
    Json::Arr(
        values
            .iter()
            .map(|value| Json::Str(value.clone()))
            .collect(),
    )
}

fn obj<const N: usize>(pairs: [(&str, Json); N]) -> Json {
    Json::Obj(
        pairs
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use llm::rstest;

    use super::*;

    const MANIFEST_TEXT: &str = r#"
[matrix]
prefix = "llm"
machines = ["mbp", "nmb2", "win"]

[machine.mbp]
os = "macos"
local = true

[machine.nmb2]
os = "linux"
features = ["cuda", "musa"]
env = ["PATH=/usr/local/cuda/bin:$PATH"]
setup = ["rm -rf /tmp/llm-native"]

[machine.win]
os = "windows"
root = "C:\\Users\\fei"
features = ["cuda"]
"#;

    fn manifest() -> (String, String, Vec<Machine>) {
        parse_manifest(MANIFEST_TEXT).expect("清单可解析")
    }

    rstest!(manifest_keeps_declared_order_and_platform_flags, [] {
        let (prefix, _, machines) = manifest();
        assert_eq!(prefix, "llm");
        let (_, path, _) = parse_manifest(MANIFEST_TEXT).expect("清单可解析");
        assert_eq!(path, BASE_PATH);
        let ids: Vec<&str> = machines.iter().map(|machine| machine.id.as_str()).collect();
        assert_eq!(ids, ["mbp", "nmb2", "win"]);
        assert!(machines[0].local && !machines[1].local && !machines[1].windows);
        assert!(machines[2].windows);
        assert_eq!(machines[2].root, "C:\\Users\\fei");
        assert_eq!(machines[1].env, ["PATH=/usr/local/cuda/bin:$PATH"]);
        assert_eq!(machines[2].ssh, "win");
    });

    rstest!(select_filters_by_pick_and_rejects_unknown, [] {
        let (prefix, _, machines) = manifest();
        let picked = select(prefix.clone(), machines.clone(), &["win".to_owned()]).expect("已知机器");
        assert_eq!(picked.1.len(), 1);
        assert_eq!(picked.1[0].id, "win");
        let all = select(prefix, machines, &[]).expect("空点选取全量");
        assert_eq!(all.1.len(), 3);
        let unknown = parse_manifest(MANIFEST_TEXT).and_then(|(prefix, _, machines)| {
            select(prefix, machines, &["no-such-host".to_owned()])
        });
        assert!(unknown.is_err());
    });

    rstest!(rejects_shell_active_env_and_unknown_order_entry, [] {
        let bad = MANIFEST_TEXT.replace("/tmp/llm-native", "/tmp/\"x\"");
        assert!(!shell_active("PATH=/usr/local/cuda/bin:$PATH"));
        assert!(shell_active("NVCC_PREPEND_FLAGS=-cudart \"shared\""));
        assert!(shell_active("a`b"));
        assert!(shell_active("a\\b"));
        assert!(parse_manifest(&bad).is_err());
        let bad = MANIFEST_TEXT.replace(r#"machines = ["mbp", "nmb2", "win"]"#, r#"machines = ["ghost"]"#);
        assert!(parse_manifest(&bad).is_err());
    });

    rstest!(bash_script_marks_sections_and_preserves_remote_expansion, [] {
        let (_, _, machines) = manifest();
        let script = machines[1].sh_script(BASE_PATH, "llm", "abc1234");
        assert!(script.contains("export PATH=\"/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH\""));
        assert!(script.contains("cd /root/llm-abc1234 ||"));
        assert!(script.contains("export \"PATH=/usr/local/cuda/bin:$PATH\""));
        assert!(!script.contains("export '"));
        assert!(script.contains("rm -rf /tmp/llm-native"));
        assert!(script.contains("echo \"LLM_MATRIX section lib\""));
        assert!(script.contains("cargo test --lib --features cuda,musa 2>&1 | grep -E"));
        assert!(script.contains("cargo test -p testkit --features llm/cuda,llm/musa 2>&1"));
        assert!(script.contains("echo \"LLM_MATRIX rc=${PIPESTATUS[0]}\""));
        assert!(script.contains("|^test [^ ]*(cuda|musa)[^ ]* \\.\\.\\. ok' | tail -n 200"));
        assert!(script.contains(
            "echo \"LLM_MATRIX bridge=$(find \"${TMPDIR:-/tmp}/llm-native/cuda\" \"${TMPDIR:-/tmp}/llm-native/musa\" -name '*.so*' -type f 2>/dev/null | wc -l)\""
        ));
        assert!(script.ends_with("echo \"LLM_MATRIX section end\""));
    });

    rstest!(cmd_script_uses_crlf_and_errorlevel, [] {
        let (_, _, machines) = manifest();
        let script = machines[2].cmd_script("llm", "abc1234");
        assert!(script.starts_with("@echo off\r\ncd /d C:\\Users\\fei\\llm-abc1234 ||"));
        assert!(script.contains("echo LLM_MATRIX rc=%ERRORLEVEL%"));
        assert!(script.contains("cargo test --lib --no-run --features cuda 2>&1"));
        assert!(!script.contains("LLM_MATRIX rc=${"));
        assert!(script.ends_with("echo LLM_MATRIX section end"));
    });

    fn transcript(lib_extra: &str) -> String {
        format!(
            "{MARK}section build\n   Compiling llm\n    Finished\n{MARK}rc=0\n\
             {MARK}section lib\ntest result: ok. 1170 passed; 0 failed; 7 ignored; 0 measured; 0 filtered out\n\
             test device::driver::cuda::tests::cuda_matmul ... ok\n{lib_extra}{MARK}rc=0\n\
             {MARK}section testkit\ntest result: ok. 170 passed; 0 failed; 22 ignored; 0 measured; 0 filtered out\n\
             test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n{MARK}rc=0\n\
             {MARK}section end\nbanner from ssh\n"
        )
    }

    rstest!(transcript_tallies_sections_and_accepts_a_clean_machine, [] {
        let report = parse(&transcript(""), &["cuda".to_owned()]);
        assert_eq!(report.section("lib").passed, 1170);
        assert_eq!(report.section("testkit").passed, 173);
        assert_eq!(report.section("build").rc, Some(0));
        assert_eq!(report.stack_cases, 1);
        assert!(report.passed(&["cuda".to_owned()]));
    });

    rstest!(transcript_rejects_invalid_passes, [] {
        // 桥编译失败：用例全 ok，但出现编译器错误行且没有特性栈用例真实通过。
        let bridge = parse(&transcript("nvcc fatal: unsupported gpu\nerror: bridge build failed\n"), &["cuda".to_owned()]);
        assert_eq!(bridge.section("lib").errors, 1);
        let idle = parse(&transcript(""), &[]);
        assert_eq!(idle.stack_cases, 0);
        assert!(!idle.passed(&["cuda".to_owned()]));
        assert!(!bridge.passed(&["cuda".to_owned()]));
        // 段内失败用例或非零退出码同样判失败。
        let failed = parse(&transcript("test x ... FAILED\ntest result: FAILED. 1 passed; 1 failed; 0 ignored\n"), &["cuda".to_owned()]);
        assert_eq!(failed.section("lib").failed, 1);
        assert!(!failed.passed(&["cuda".to_owned()]));
        let crashed = parse(&transcript("").replace("LLM_MATRIX rc=0", "LLM_MATRIX rc=101"), &["cuda".to_owned()]);
        assert_eq!(crashed.section("testkit").rc, Some(101));
        assert!(!crashed.passed(&["cuda".to_owned()]));
    });

    rstest!(transcript_requires_compiled_bridge_artifacts, [] {
        let tail = format!("{MARK}section end");
        let bridge = |count: &str| {
            parse(
                &transcript("").replace(&tail, &format!("{MARK}bridge={count}\n{tail}")),
                &["cuda".to_owned()],
            )
        };
        assert_eq!(bridge("2").bridge, Some(2));
        assert!(bridge("2").passed(&["cuda".to_owned()]));
        // 用例逐条通过但桥缓存里没有已链接产物：按无效通过处理。
        assert!(!bridge("0").passed(&["cuda".to_owned()]));
        // 未回传桥产物数的机器（本机与 Windows）只看用例。
        let absent = parse(&transcript(""), &["cuda".to_owned()]);
        assert_eq!(absent.bridge, None);
        assert!(absent.passed(&["cuda".to_owned()]));
    });

    rstest!(tally_reads_every_result_field, [] {
        let mut section = Section::default();
        tally("test result: ok. 5 passed; 2 failed; 3 ignored; 0 measured; 0 filtered out", &mut section);
        tally("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out", &mut section);
        assert_eq!((section.passed, section.failed, section.ignored), (6, 2, 3));
    });

    rstest!(machine_command_and_home_follow_platform, [] {
        let (_, _, machines) = manifest();
        assert_eq!(machines[0].command("lib"), "cargo test --lib");
        assert_eq!(machines[0].command("build"), "cargo test --lib --no-run");
        assert_eq!(machines[0].dir("llm", "abc1234"), ".");
        assert_eq!(machines[2].home(true), "C:/Users/fei/");
        assert_eq!(machines[2].home(false), "C:\\Users\\fei\\");
        assert_eq!(machines[2].dir("llm", "abc1234"), "C:\\Users\\fei\\llm-abc1234");
    });
}
