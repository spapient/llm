//! 本地与 CI 统一门禁编排入口。
//!
//! 阶段命令事实源对齐 [`stage`] 表；本地开发与 CI 都经此入口选择阶段，不另造平行的弱
//! 命令序列。本入口只做编排，不在此重新实现各项检查逻辑。提示文案经
//! `llm::std::i18n::render` 取自随仓 `.cargo/i18n` 字典。

mod audit;
mod machines;
mod matrix;
mod runner;
mod stage;

#[cfg(test)]
mod test;

use llm::std::i18n::render;
use runner::Runner;
use stage::{parse, Unknown};

fn main() {
    std::process::exit(run(std::env::args().skip(1).collect()));
}

/// 解析参数并执行；阶段表自洽缺陷、未知阶段与门禁失败分别映射到退出码 `2` / `2` / `1`。
fn run(args: Vec<String>) -> i32 {
    // 静态度量子命令独立于阶段编排：`audit --json` 出 M1–M5 基线；`--write` 落 docs/audit/<date>.json。
    // 与阶段表内 `audit`（`cargo audit` 安全审计）区分：仅带 `--json` 时进入度量采集器。
    if args.first().map(String::as_str) == Some("audit") && args.iter().any(|a| a == "--json") {
        let write = args.iter().any(|a| a == "--write");
        let cov = args.iter().any(|a| a == "--cov");
        return audit::run(write, cov);
    }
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
                render("en", "xtask.unknown", &[("id", &id), ("list", &list)])
            );
            2
        }
    }
}
