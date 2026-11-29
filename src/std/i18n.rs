//! 国际化消息字典：按语言读 TOML 键值表，缺键回退默认英文锚点，`{name}` 占位符插值。
//!
//! 装载复用 [`crate::std::toml`] 公共原语，不在此重复造文件读取与取值判断；代码只持有
//! 点状稳定键（`error.*` / `xtask.*`），人类可读文案外置在随仓目录，机器身份不翻译。

use crate::std::error::{FrameError, Result};
use crate::std::toml::{load_table, section};
use std::collections::HashMap;
use toml::Table;

/// 默认语言标签；缺键时的回退锚点目录。
pub const DEFAULT_LOCALE: &str = "en-US";

/// 消息字典：稳定键 → 模板。
#[derive(Clone, Debug, Default)]
pub struct Dict {
    messages: HashMap<String, String>,
}

impl Dict {
    /// 从 TOML 表装配 `[messages]` 键值表；非字符串文案归 [`FrameError::Format`]。
    pub fn from_table(table: &Table) -> Result<Self> {
        let mut messages = HashMap::new();
        if let Some(entries) = section(table, "messages") {
            for (key, value) in entries {
                let template = value.as_str().ok_or_else(|| {
                    FrameError::Format(format!("i18n[{key}]: message must be a string"))
                })?;
                messages.insert(key.clone(), template.to_owned());
            }
        }
        Ok(Self { messages })
    }

    /// 从文件装载；文件缺失返回空字典（目录可选，同设备档案口径）。
    pub fn load_file(path: &str) -> Result<Self> {
        let table = load_table(path)?;
        Self::from_table(&table)
    }

    /// 按键取模板；缺失返回 `None`。
    pub fn get(&self, key: &str) -> Option<&str> {
        self.messages.get(key).map(String::as_str)
    }

    /// 渲染：缺键回退键名；`{name}` 占位符用参数替换，缺参保留原文。
    pub fn render(&self, key: &str, args: &[(&str, &str)]) -> String {
        let template = self.get(key).unwrap_or(key);
        interpolate(template, args)
    }
}

/// 按语言装载字典：先叠默认 `en-US` 锚点，再用 `<locale>.toml` 覆盖同键；
/// 首选文件缺失时字典只剩锚点，不阻断启动。
pub fn load(dir: &str, locale: &str) -> Result<Dict> {
    let mut dict = Dict::load_file(&format!("{dir}/{DEFAULT_LOCALE}.toml"))?;
    if !locale.eq_ignore_ascii_case(DEFAULT_LOCALE) {
        let overlay = Dict::load_file(&format!("{dir}/{locale}.toml"))?;
        dict.messages.extend(overlay.messages);
    }
    Ok(dict)
}

/// 环境语言：`LLM2_LOCALE` 优先，其次 `LANG`（去编码后缀、`_` → `-`），缺省回退默认标签。
pub fn locale_from_env() -> String {
    if let Some(tag) = std::env::var("LLM2_LOCALE")
        .ok()
        .filter(|value| !value.trim().is_empty())
    {
        return tag.trim().replace('_', "-");
    }
    if let Ok(lang) = std::env::var("LANG") {
        let tag = lang.split('.').next().unwrap_or_default();
        if !tag.is_empty() {
            return tag.trim().replace('_', "-");
        }
    }
    DEFAULT_LOCALE.to_owned()
}

/// 模板插值：`{name}` 命中参数表替换，未命中保留原文；无闭合 `}` 整段保留。
fn interpolate(template: &str, args: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        match after.find('}') {
            Some(close) => {
                let name = &after[..close];
                match args.iter().find(|(key, _)| *key == name) {
                    Some((_, value)) => out.push_str(value),
                    None => {
                        out.push('{');
                        out.push_str(name);
                        out.push('}');
                    }
                }
                rest = &after[close + 1..];
            }
            None => {
                out.push_str(after);
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(dict_reads_flat_key, [] {
        let table: Table = toml::from_str(
            r#"
            [messages]
            "error.hello" = "hello {name}"
            "#,
        )
        .expect("valid toml");
        let dict = Dict::from_table(&table).expect("dict");
        assert_eq!(dict.get("error.hello"), Some("hello {name}"));
    });

    crate::rstest!(dict_rejects_non_string, [] {
        let table: Table = toml::from_str(
            r#"
            [messages]
            count = 3
            "#,
        )
        .expect("valid toml");
        assert!(Dict::from_table(&table).is_err());
    });

    crate::rstest!(load_overlay_keeps_anchor, [] {
        let dir = format!("{}/.cargo/i18n", env!("CARGO_MANIFEST_DIR"));
        let dict = load(&dir, "zh-CN").expect("dict loads");
        // 中文键取译文；锚点独有的键回退英文模板。
        assert_eq!(dict.get("error.not_found"), Some("未找到：{key}"));
        assert!(dict.get("xtask.unknown").is_some());
    });

    crate::rstest!(render_replaces_and_keeps_missing, [] {
        let dict = Dict::from_table(
            &toml::from_str("[messages]\nm = \"{a}-{b}-{c}\"\n").expect("toml"),
        )
        .expect("dict");
        assert_eq!(dict.render("m", &[("a", "1"), ("b", "x")]), "1-x-{c}");
        assert_eq!(dict.render("no.such.key", &[]), "no.such.key");
    });

    crate::rstest!(missing_locale_keeps_anchor, [] {
        let dir = format!("{}/.cargo/i18n", env!("CARGO_MANIFEST_DIR"));
        let dict = load(&dir, "xx-XX").expect("dict loads");
        assert_eq!(
            dict.get("error.not_found"),
            Some("not found: {key}")
        );
    });

    crate::rstest!(zh_keys_subset_of_en, [] {
        let dir = format!("{}/.cargo/i18n", env!("CARGO_MANIFEST_DIR"));
        let zh = Dict::load_file(&format!("{dir}/zh-CN.toml")).expect("zh dict");
        let en = Dict::load_file(&format!("{dir}/en-US.toml")).expect("en dict");
        for key in zh.messages.keys() {
            assert!(en.messages.contains_key(key), "missing en template for {key}");
        }
    });
}
