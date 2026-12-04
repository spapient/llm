//! 子命令目录与参数解析：选择层纯函数，不触档案、不启进程、不依赖处理器。
//!
//! 命令事实源只在 [`COMMANDS`] 表登记一行；[`Handler`] 是封闭分派轴，`needs_profile` 声明
//! 执行类别（是否装载随仓画像），新增子命令补一条表项与一个动作绑定即可，解析层不写厂商 /
//! 后端分支。位置参数（`trailing`）预留作未来档案覆写通道。

/// 子命令目录条目：`id` 为命令行键，`summary` 供 list/help 展示，`handler` 对齐动作绑定。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Command {
    /// 命令行选择键（小写蛇形）。
    pub id: &'static str,
    /// 一行用途说明，随 help/list 输出。
    pub summary: &'static str,
    /// 封闭动作轴；编排层按此绑定处理器。
    pub handler: Handler,
    /// 处理器是否需要随仓画像；入口按此装载，不在派发臂里硬编码分支。
    pub needs_profile: bool,
}

/// 已支持子命令的封闭分派轴；新增命令在此枚举补一员并在 [`COMMANDS`] 登记。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handler {
    /// 打印框架版本与档案 schema 版本。
    Version,
    /// 列出随仓档案登记的设备画像。
    Devices,
    /// 打印活动设备与精度 / 并行 / 量化画像。
    Profile,
    /// 列出算子档案登记的算子名与族。
    Operators,
    /// 列出栈登记档案的编译门控 / 平台 / 绑定条目。
    Frameworks,
    /// 列出驱动档案的绑定 / 库路径 / 探测原语条目。
    Drivers,
    /// 列出固件档案的版本 / 健康 / 能力实测条目。
    Firmwares,
    /// 列出内核档案的族 / 策略 / 后端 / 精度绑定条目。
    Kernels,
    /// 打印帧校验与块级并行编解码预算。
    Compress,
    /// 装配部署档并启动推理服务（HTTP / 前缀帧）。
    Serve,
}

/// 子命令目录；顺序即 help/list 输出顺序。
pub const COMMANDS: &[Command] = &[
    Command {
        id: "version",
        summary: "print framework version and archive schema version",
        handler: Handler::Version,
        needs_profile: false,
    },
    Command {
        id: "devices",
        summary: "list devices registered in the shipped archive",
        handler: Handler::Devices,
        needs_profile: true,
    },
    Command {
        id: "profile",
        summary: "print active device and precision / parallel / quant profile",
        handler: Handler::Profile,
        needs_profile: true,
    },
    Command {
        id: "operators",
        summary: "list operators registered in the operator archive",
        handler: Handler::Operators,
        needs_profile: true,
    },
    Command {
        id: "frameworks",
        summary: "list frameworks with feature gate, platform and link mode",
        handler: Handler::Frameworks,
        needs_profile: true,
    },
    Command {
        id: "drivers",
        summary: "list drivers with binding, library paths and probe primitives",
        handler: Handler::Drivers,
        needs_profile: true,
    },
    Command {
        id: "firmwares",
        summary: "list firmware versions, health probes and capability probes",
        handler: Handler::Firmwares,
        needs_profile: true,
    },
    Command {
        id: "kernels",
        summary: "list kernels with operator kind, strategy, backend and dtypes",
        handler: Handler::Kernels,
        needs_profile: true,
    },
    Command {
        id: "compress",
        summary: "print frame checksum and block-level parallel codec budget",
        handler: Handler::Compress,
        needs_profile: true,
    },
    Command {
        id: "serve",
        summary: "start inference service over HTTP and framed channels",
        handler: Handler::Serve,
        needs_profile: false,
    },
];

/// 解析结果：命中的命令 + 全局开关 + 预留位置参数。
#[derive(Clone, Debug, Default)]
pub struct Selection {
    /// 命中的子命令；空参时由入口层回退到帮助视图。
    pub command: Option<&'static Command>,
    /// 只列命令目录后退出。
    pub list: bool,
    /// 打印用法与命令目录后退出。
    pub help: bool,
    /// 全局版本开关：等同 `version` 子命令，不装载画像。
    pub version: bool,
    /// 首条命令之后的位置参数（档案覆写通道预留，当前不消费，留 P2）。
    #[allow(dead_code)]
    pub trailing: Vec<String>,
}

/// 解析失败：未知命令与未知开关分流，供入口层渲染受控提示。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseFailure {
    /// 无法命中命令目录的位置参数。
    UnknownCommand(String),
    /// 无法识别的开关（`-` / `--` 前缀）。
    UnknownFlag(String),
}

/// 解析命令行参数：`--help/-h`、`--list/-l`、`--version/-V` 为全局开关；`-` 前缀其余词判为
/// 未知开关；首个非开关词命中命令目录，其余非开关词归入 [`Selection::trailing`]。
pub fn parse(args: Vec<String>) -> Result<Selection, ParseFailure> {
    let mut list = false;
    let mut help = false;
    let mut version = false;
    let mut command: Option<&'static Command> = None;
    let mut trailing = Vec::new();

    for token in &args {
        match token.as_str() {
            "--help" | "-h" => help = true,
            "--list" | "-l" => list = true,
            "--version" | "-V" => version = true,
            flag if flag.starts_with('-') => {
                return Err(ParseFailure::UnknownFlag(flag.to_owned()));
            }
            other => {
                if command.is_none() {
                    let Some(hit) = by_id(other) else {
                        return Err(ParseFailure::UnknownCommand(other.to_owned()));
                    };
                    command = Some(hit);
                } else {
                    trailing.push(other.to_owned());
                }
            }
        }
    }

    Ok(Selection {
        command,
        list,
        help,
        version,
        trailing,
    })
}

/// 目录自洽校验：id 唯一、关键字段非空；编排入口启动期调用，目录漂移早失败。
pub fn health() -> Result<(), &'static str> {
    let mut seen = std::collections::HashSet::new();
    for command in COMMANDS {
        if command.id.is_empty() || command.summary.is_empty() {
            return Err("empty-command-field");
        }
        if !seen.insert(command.id) {
            return Err("duplicate-command-id");
        }
    }
    Ok(())
}

/// 按命令 id 精确命中目录表。
fn by_id(id: &str) -> Option<&'static Command> {
    COMMANDS.iter().find(|command| command.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(parse_empty_returns_no_command, [] {
        let selection = parse(Vec::new()).expect("no command requested");
        assert!(selection.command.is_none());
        assert!(selection.trailing.is_empty());
        assert!(!selection.help && !selection.list && !selection.version);
    });

    rstest!(parse_version_flag_sets_shortcut, [] {
        let selection = parse(vec!["--version".to_owned()]).expect("version flag");
        assert!(selection.version);
        assert_eq!(selection.command, None);

        let short = parse(vec!["-V".to_owned()]).expect("version alias");
        assert!(short.version);
    });

    rstest!(parse_named_command_hits_table, [] {
        let selection = parse(vec!["devices".to_owned()]).expect("command known");
        assert_eq!(selection.command.expect("hit").handler, Handler::Devices);
    });

    rstest!(parse_serve_command_hits_table, [] {
        let selection = parse(vec!["serve".to_owned()]).expect("command known");
        assert_eq!(selection.command.expect("hit").handler, Handler::Serve);
        assert!(!selection.command.expect("hit").needs_profile);
    });

    rstest!(parse_global_flags_alongside_command, [] {
        let selection =
            parse(vec!["--list".to_owned(), "profile".to_owned()]).expect("flags + command");
        assert!(selection.list);
        assert_eq!(selection.command.expect("hit").handler, Handler::Profile);
    });

    rstest!(parse_extra_words_go_to_trailing, [] {
        let selection =
            parse(vec!["operators".to_owned(), "extra".to_owned()]).expect("trailing kept");
        assert_eq!(selection.command.expect("hit").handler, Handler::Operators);
        assert_eq!(selection.trailing, vec!["extra".to_owned()]);
    });

    rstest!(parse_unknown_command_rejected, [] {
        let Err(ParseFailure::UnknownCommand(id)) = parse(vec!["ghost".to_owned()]) else {
            panic!("unknown command rejected");
        };
        assert_eq!(id, "ghost");
    });

    rstest!(parse_unknown_flag_rejected, [] {
        let Err(ParseFailure::UnknownFlag(flag)) = parse(vec!["--nope".to_owned()]) else {
            panic!("unknown flag rejected");
        };
        assert_eq!(flag, "--nope");
    });

    rstest!(health_accepts_shipped_directory, [] {
        health().expect("shipped catalog is self-consistent");
    });

    rstest!(version_does_not_require_profile, [] {
        let version = COMMANDS
            .iter()
            .find(|command| command.handler == Handler::Version)
            .expect("version present");
        assert!(!version.needs_profile);
    });
}
