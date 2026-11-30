//! 命令编排：目录自检 → 解析 → 按表装载画像 → 绑定动作执行。
//!
//! 退出码 `0` 成功、`1` 执行 / 档案失败、`2` 目录缺陷 / 未知命令 / 未知开关。参数事实源在
//! [`cmd`](super::cmd) 目录表，本层不写厂商 / 后端分支。

use crate::app::{self, Action, Ctx};
use crate::cmd::{self, Handler, ParseFailure, COMMANDS};
use llm2::profile::ProfileConfig;
use llm2::FrameError;

/// 进程入口：解析参数并执行，返回退出码。
pub fn run(args: Vec<String>) -> i32 {
    if let Err(reason) = cmd::health() {
        eprintln!("internal command registry inconsistency: {reason}");
        return 2;
    }
    match cmd::parse(args) {
        Ok(selection) => dispatch(&selection),
        Err(ParseFailure::UnknownCommand(id)) => {
            eprintln!("unknown command '{id}': available: {}", command_list());
            2
        }
        Err(ParseFailure::UnknownFlag(flag)) => {
            eprintln!("unknown flag '{flag}'");
            2
        }
    }
}

fn dispatch(selection: &cmd::Selection) -> i32 {
    if selection.help || selection.list {
        print_help(selection.list);
        return 0;
    }
    let Some(command) = selection.command else {
        print_help(false);
        return 0;
    };

    let profile = match command.needs_profile {
        false => None,
        true => match ProfileConfig::load_shipped() {
            Ok(profile) => Some(profile),
            Err(reason) => return fail(reason),
        },
    };
    let ctx = Ctx {
        profile: profile.as_ref(),
    };
    match action(command.handler)(&ctx) {
        Ok(()) => 0,
        Err(reason) => fail(reason),
    }
}

/// 封闭动作轴 → 处理器绑定；新增命令在此补一条映射。
fn action(handler: Handler) -> Action {
    match handler {
        Handler::Version => app::version,
        Handler::Devices => app::list_devices,
        Handler::Profile => app::list_profile,
        Handler::Operators => app::list_operators,
    }
}

/// 单一失败映射：错误透传 stderr，退出码 `1`。
fn fail(reason: FrameError) -> i32 {
    eprintln!("{reason}");
    1
}

/// 命令目录键清单，供未知命令提示复用。
fn command_list() -> String {
    COMMANDS
        .iter()
        .map(|command| command.id)
        .collect::<Vec<_>>()
        .join(", ")
}

/// 打印用法与命令目录；`list_only` 时不输出用法行。
fn print_help(list_only: bool) {
    if !list_only {
        println!("usage: llm2 [--help] [--list] <command>");
    }
    for command in COMMANDS {
        println!("  {:<12} {}", command.id, command.summary);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    rstest!(run_version_command_succeeds, [] {
        assert_eq!(run(vec!["version".to_owned()]), 0);
    });

    rstest!(run_help_and_empty_print_directory_and_succeed, [] {
        assert_eq!(run(vec!["--help".to_owned()]), 0);
        assert_eq!(run(Vec::new()), 0);
    });

    rstest!(run_unknown_command_exits_two, [] {
        assert_eq!(run(vec!["ghost".to_owned()]), 2);
    });

    rstest!(run_unknown_flag_exits_two, [] {
        assert_eq!(run(vec!["--nope".to_owned()]), 2);
    });
}
