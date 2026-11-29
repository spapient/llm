//! 门禁工具国际化接缝（P2）。
//!
//! 提示文案只引用稳定键，键对齐随仓目录 `.cargo/i18n/<locale>.toml`（由
//! `llm2::std::i18n::Bundle` 装载）。xtask 成为依赖 lib 的 bin crate 后，本模块改为
//! 装载 `Bundle` 并调用 `Bundle::render`；骨架期不引入外部 i18n 库，也不在代码内复制
//! 译文模板。当前回退为“键名 + 参数直出”，仅保留排查线索。

/// 渲染一条消息；`args` 为 `(参数名, 值)` 序列。
pub(crate) fn render(key: &str, args: &[(&str, &str)]) -> String {
    if args.is_empty() {
        return key.to_owned();
    }
    let parts: Vec<String> = args
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect();
    format!("{key}({})", parts.join(", "))
}
