//! 本地与 CI 统一门禁编排入口。
//!
//! 阶段命令事实源对齐 `.config/rstest.toml` 注册表与 `agent.md` 验证矩阵；
//! 本地开发与 CI 工作流都经此入口选择阶段，不另造平行的弱命令序列。本入口只做编排，
//! 不在此重新实现各项检查逻辑。

mod bench;
mod runner;
mod stage;

#[cfg(test)]
mod test;

use diagnostic::i18n::{Language, render_message};

use runner::Runner;
use stage::{Unknown, parse};

fn main() {
    std::process::exit(run(std::env::args().skip(1).collect()));
}

/// 解析参数并执行；注册表自洽缺陷、未知阶段与门禁失败分别映射到退出码。
fn run(args: Vec<String>) -> i32 {
    if let Err(reason) = Runner::registry_health() {
        eprintln!("internal registry inconsistency: {reason}");
        return 2;
    }
    match parse(args) {
        Ok(selection) => Runner::new(selection.dry_run).run(&selection),
        Err(Unknown(id)) => {
            let list = stage::STAGES
                .iter()
                .map(|stage| stage.id)
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!(
                "{}",
                render_message(
                    Language::from_bundled(),
                    "xtask_unknown",
                    &[("id", &id), ("list", &list)]
                )
            );
            2
        }
    }
}
