//! 命令编排：目录自检 → 解析 → 按表装载画像 → 绑定动作执行。
//!
//! 退出码分类见 [`ExitCode`]；参数事实源在 [`super::cmd`] 目录表，本层不写厂商 / 后端分支。
//! 解析层 [`super::cmd`] 不依赖处理器，处理器层 [`super::app`] 不做解析与退出码编排。

use super::app::{self, Action, Ctx};
use super::cmd::{self, Command, Handler, ParseFailure, COMMANDS};
use llm::profile::ProfileConfig;
use llm::FrameError;

/// 进程退出码分类；数值语义：`0` 成功、`1` 执行 / 档案失败、`2` 用法 / 目录缺陷。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitCode {
    /// 帮助视图，或处理器 `Ok(())`。
    Ok = 0,
    /// 画像装载或处理器返回 `Err(FrameError)`，错误透传 stderr。
    Fail = 1,
    /// 目录自检失败、未知命令、未知开关。
    Usage = 2,
}

impl ExitCode {
    /// 落进程退出码整数。
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// 进程入口：解析参数并执行，返回进程退出码。
pub fn run(args: Vec<String>) -> i32 {
    execute(args).as_i32()
}

/// 编排主流程：目录自检 → 解析分流 → 版本快捷 / 帮助视图 / 动作执行。
fn execute(args: Vec<String>) -> ExitCode {
    if let Err(reason) = cmd::health() {
        eprintln!("internal command registry inconsistency: {reason}");
        return ExitCode::Usage;
    }

    let selection = match cmd::parse(args) {
        Ok(selection) => selection,
        Err(failure) => {
            match failure {
                ParseFailure::UnknownCommand(id) => {
                    eprintln!("unknown command '{id}': available: {}", command_list());
                }
                ParseFailure::UnknownFlag(flag) => {
                    eprintln!("unknown flag '{flag}': use --help to list commands");
                }
            }
            return ExitCode::Usage;
        }
    };

    // 全局版本开关等同 `version` 子命令，不装载画像。
    if selection.version {
        return run_action(Handler::Version, None);
    }

    if selection.list {
        print_help(true, None);
        return ExitCode::Ok;
    }

    let Some(command) = selection.command else {
        print_help(false, None);
        return ExitCode::Ok;
    };

    if selection.help {
        print_command_help(command);
        return ExitCode::Ok;
    }

    let profile = match command.needs_profile {
        false => None,
        true => match ProfileConfig::load_shipped() {
            Ok(loaded) => Some(loaded),
            Err(reason) => return fail(reason),
        },
    };
    run_action(command.handler, profile.as_ref())
}

/// 装配上下文并执行绑定动作；画像按命令声明装载，动作签名统一为 [`Action`]。
fn run_action(handler: Handler, profile: Option<&ProfileConfig>) -> ExitCode {
    let ctx = Ctx { profile };
    match handler_for(handler)(&ctx) {
        Ok(()) => ExitCode::Ok,
        Err(reason) => fail(reason),
    }
}

/// 封闭动作轴 → 处理器绑定；新增命令在此补一条映射。
fn handler_for(handler: Handler) -> Action {
    match handler {
        Handler::Version => app::version,
        Handler::Devices => app::list_devices,
        Handler::Profile => app::list_profile,
        Handler::Operators => app::list_operators,
        Handler::Frameworks => app::list_frameworks,
        Handler::Drivers => app::list_drivers,
        Handler::Firmwares => app::list_firmwares,
        Handler::Kernels => app::list_kernels,
        Handler::Compress => app::list_compress,
        Handler::Serve => app::serve,
    }
}

/// 单一失败映射：错误透传 stderr，退出码 [`ExitCode::Fail`]。
fn fail(reason: FrameError) -> ExitCode {
    eprintln!("{reason}");
    ExitCode::Fail
}

/// 命令目录键清单，供未知命令提示复用。
fn command_list() -> String {
    COMMANDS
        .iter()
        .map(|command| command.id)
        .collect::<Vec<_>>()
        .join(", ")
}

/// 打印用法与命令目录；`list_only` 时不输出用法行。命中具体命令时改打印单命令帮助。
fn print_help(list_only: bool, command: Option<&Command>) {
    let Some(command) = command else {
        if !list_only {
            println!("usage: llm [--help] [--list] [--version] <command>");
        }
        for command in COMMANDS {
            println!("  {:<12} {}", command.id, command.summary);
        }
        return;
    };
    print_command_help(command);
}

/// 单命令帮助：用法行 + 一行用途 + 是否需要画像。
fn print_command_help(command: &Command) {
    println!("usage: llm {} [--help]", command.id);
    println!("  {} — {}", command.id, command.summary);
    println!(
        "  requires profile: {}",
        if command.needs_profile { "yes" } else { "no" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(run_version_command_succeeds, [] {
        assert_eq!(run(vec!["version".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_profile_command_succeeds, [] {
        assert_eq!(run(vec!["profile".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_operators_command_succeeds, [] {
        assert_eq!(run(vec!["operators".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_frameworks_command_succeeds, [] {
        assert_eq!(run(vec!["frameworks".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_drivers_command_succeeds, [] {
        assert_eq!(run(vec!["drivers".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_firmwares_command_succeeds, [] {
        assert_eq!(run(vec!["firmwares".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_kernels_command_succeeds, [] {
        assert_eq!(run(vec!["kernels".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_compress_command_succeeds, [] {
        assert_eq!(run(vec!["compress".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_version_flag_succeeds, [] {
        assert_eq!(run(vec!["--version".to_owned()]), ExitCode::Ok.as_i32());
        assert_eq!(run(vec!["-V".to_owned()]), ExitCode::Ok.as_i32());
    });

    rstest!(run_help_and_empty_print_directory_and_succeed, [] {
        assert_eq!(run(vec!["--help".to_owned()]), ExitCode::Ok.as_i32());
        assert_eq!(run(Vec::new()), ExitCode::Ok.as_i32());
    });

    rstest!(run_command_help_succeeds, [] {
        assert_eq!(
            run(vec!["devices".to_owned(), "--help".to_owned()]),
            ExitCode::Ok.as_i32()
        );
    });

    rstest!(run_unknown_command_exits_two, [] {
        assert_eq!(run(vec!["ghost".to_owned()]), ExitCode::Usage.as_i32());
    });

    rstest!(run_unknown_flag_exits_two, [] {
        assert_eq!(run(vec!["--nope".to_owned()]), ExitCode::Usage.as_i32());
    });

    rstest!(exit_code_numeric_mapping, [] {
        assert_eq!(ExitCode::Ok.as_i32(), 0);
        assert_eq!(ExitCode::Fail.as_i32(), 1);
        assert_eq!(ExitCode::Usage.as_i32(), 2);
    });
}
