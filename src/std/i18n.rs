//! 国际化文案目录：按语言读 `.cargo/i18n/<lang>.toml` 的 `[messages]`，支持占位符插值。
//!
//! 与 [`crate::std::toml`] 装载原语解耦：本模块只负责字典取值与模板替换，不承担档案
//! 表 → typed 结构的装配导航。目录是编译期静态资产，首次取值读盘解析后整条驻留进程内
//! 缓存，后续命中只走读锁；语言取环境变量 `LLM_LOCALE`（仅认 `zh`，缺省 `en`），进程内解析一次。

use crate::std::toml::{extract, load_table, Table, Value};
use std::collections::HashMap;
use std::sync::{LazyLock, OnceLock, RwLock};

/// 文案目录约定锚点；编译期烘焙，避免每次取值重复拼目录段。
const CATALOG_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/.cargo/i18n");

/// 进程内文案字典缓存：语言 → 键 → 文案。写锁仅在首次接入某语言时取一次。
static CATALOGS: LazyLock<RwLock<HashMap<String, HashMap<String, String>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// 进程界面语言：取 `LLM_LOCALE`，仅 `zh` 命中简体中文，其余一律回退 `en`；解析一次缓存。
pub(crate) fn locale() -> &'static str {
    static LANG: OnceLock<&'static str> = OnceLock::new();
    *LANG.get_or_init(|| match std::env::var("LLM_LOCALE") {
        Ok(v) if v.eq_ignore_ascii_case("zh") => "zh",
        _ => "en",
    })
}

/// 按约定目录取文案：`lang` 取 `en` / `zh`；先读对应目录，缺键回退 `en`；都缺返回 `None`。
fn lang(lang: &str, key: &str) -> Option<String> {
    catalog(CATALOG_DIR, lang, key)
}

/// 在给定文案目录下取文案；目录由上层解析后传入，`lang` 使用仓内约定目录。
fn catalog(dir: &str, lang: &str, key: &str) -> Option<String> {
    lookup(dir, lang, key).or_else(|| {
        (!lang.eq_ignore_ascii_case("en"))
            .then(|| lookup(dir, "en", key))
            .flatten()
    })
}

/// 取某语言字典中的键；未缓存时读盘解析整条目录并入缓存。读锁中毒按未命中回退，不 panic。
fn lookup(dir: &str, lang: &str, key: &str) -> Option<String> {
    if let Ok(guard) = CATALOGS.read() {
        if let Some(dict) = guard.get(lang) {
            return dict.get(key).cloned();
        }
    }
    let dict = read_dict(dir, lang);
    let value = dict.get(key).cloned();
    if let Ok(mut guard) = CATALOGS.write() {
        guard.entry(lang.to_owned()).or_insert(dict);
    }
    value
}

/// 读取单语言 messages 字典；文件缺失、非消息表返回空字典（同样入缓存，避免重复读盘）。
fn read_dict(dir: &str, lang: &str) -> HashMap<String, String> {
    let path = format!("{dir}/{lang}.toml");
    let Ok(table) = load_table(&path) else {
        return HashMap::new();
    };
    extract::<&Table>(&table, "messages")
        .map(|messages| {
            messages
                .iter()
                .filter_map(|(k, v)| Value::as_str(v).map(|s| (k.clone(), s.to_owned())))
                .collect()
        })
        .unwrap_or_default()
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

    crate::rstest!(catalog_cache_repeats_stable, [] {
        // 缓存命中与首次读盘产出同一份文案。
        let first = lang("zh", "error.format");
        let second = lang("zh", "error.format");
        assert_eq!(first, second);
        assert_eq!(first.as_deref(), Some("格式错误：{message}"));
    });
}
