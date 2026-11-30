//! 国际化文案目录：按语言读 `.cargo/i18n/<lang>.toml` 的 `[messages]`，支持占位符插值。
//!
//! 与 [`crate::std::toml`] 装载原语解耦：本模块只负责字典取值与模板替换，不承担档案
//! 表 → typed 结构的装配导航。环境语言解析、目录配置覆盖与字典解析缓存留 P2。

use crate::std::toml::{extract, load_table, Table, Value};

/// 文案目录约定锚点；编译期烘焙，避免每次取值重复拼目录段。
const CATALOG_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/.cargo/i18n");

/// 按约定目录取文案：`lang` 取 `en` / `zh`；先读对应目录，缺键回退 `en`；都缺返回 `None`。
pub fn lang(lang: &str, key: &str) -> Option<String> {
    catalog(CATALOG_DIR, lang, key)
}

/// 在给定文案目录下取文案；目录由上层解析后传入，`lang` 使用仓内约定目录。
fn catalog(dir: &str, lang: &str, key: &str) -> Option<String> {
    read(dir, lang, key).or_else(|| {
        (!lang.eq_ignore_ascii_case("en"))
            .then(|| read(dir, "en", key))
            .flatten()
    })
}

/// 单语言目录按键取值；文件缺失、非消息表或键缺失返回 `None`。
fn read(dir: &str, lang: &str, key: &str) -> Option<String> {
    let path = format!("{dir}/{lang}.toml");
    let table = load_table(&path).ok()?;
    extract::<&Table>(&table, "messages")?
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// 取文案并把模板里的 `{name}` 占位符按参数表替换；缺键回退键名本身。
pub fn render(locale: &str, key: &str, args: &[(&str, &str)]) -> String {
    let template = lang(locale, key).unwrap_or_else(|| key.to_owned());
    substitute(&template, args)
}

/// 替换模板占位符；未提供参数的占位符原样保留，便于暴露缺参。
fn substitute(template: &str, args: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open + 1..].find('}') else {
            out.push_str(rest);
            break;
        };
        let name = &rest[open + 1..open + 1 + close];
        match args.iter().find(|(candidate, _)| *candidate == name) {
            Some((_, value)) => {
                out.push_str(&rest[..open]);
                out.push_str(value);
            }
            None => out.push_str(&rest[..open + 1 + close + 1]),
        }
        rest = &rest[open + 1 + close + 1..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(lang_zh_reads_chinese, [] {
        assert_eq!(
            lang("zh", "error.not_found").as_deref(),
            Some("未找到：{key}")
        );
    });

    crate::rstest!(lang_en_reads_english, [] {
        assert_eq!(
            lang("en", "error.not_found").as_deref(),
            Some("not found: {key}")
        );
    });

    crate::rstest!(lang_unknown_locale_falls_back_en, [] {
        assert_eq!(
            lang("xx", "error.not_found").as_deref(),
            Some("not found: {key}")
        );
    });

    crate::rstest!(lang_unknown_key_returns_none, [] {
        assert!(lang("en", "no.such.key").is_none());
    });

    crate::rstest!(render_substitutes_placeholders, [] {
        assert_eq!(
            render("en", "error.not_found", &[("key", "weights.bin")]),
            "not found: weights.bin"
        );
    });

    crate::rstest!(render_missing_key_falls_back_to_name, [] {
        assert_eq!(render("en", "no.such.key", &[]), "no.such.key");
    });
}
