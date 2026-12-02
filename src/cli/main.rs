//! llm 命令行薄入口：参数收集后转交 [`cli::run`]，本文件不含解析 / 派发逻辑。

#[path = "lib.rs"]
mod cli;

fn main() {
    std::process::exit(cli::run(std::env::args().skip(1).collect()));
}
