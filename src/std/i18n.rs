//! 国际化（i18n）基座：消息键 → 模板目录，TOML 装载，回退链解析与占位符插值。
//!
//! 立场（与设备 / 算子档案同一套装配口径）：
//! - **键稳定，文案外置**：代码只持有点状稳定键（如 `error.unsupported_device`），人类可读
//!   文案全部落在随仓 TOML 目录；机器身份（错误类别、算子名、设备键）不翻译。
//! - **回退有向链**：首选目录 → 默认目录 → 键名本身；缺键不 panic、不丢上下文。
//! - **模板纯插值**：`{name}` 占位符由参数表替换；缺参保留占位符原文，便于排查缺参。
//! - **目录可选**：文件缺失回退空目录，启动不阻断；非法 TOML / 非字符串文案归
//!   [`FrameError::Format`]。
//!
//! 目录布局：`<dir>/<locale>.toml`，`[meta]` 登记语言标签，`[messages]` 为键值模板表。

use crate::std::error::{FrameError, Result};
use crate::std::toml::{section, str_field};
use std::collections::HashMap;
use toml::{Table, Value};

/// 默认语言标签；也是缺键时的最终回退目录。
pub const DEFAULT_LOCALE: &str = "en-US";

/// 语言标签（BCP-47 风格，如 `en-US` / `zh-CN`）；内部归一为小写、连字符分隔。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Locale(Box<str>);

impl Locale {
    /// 由原始标签构造并归一：去空白、`_` → `-`，保留原大小写；空标签回退默认语言。
    /// BCP-47 标签大小写不敏感，相等判断走 [`Self::is_default`] 的忽略大小写比较。
    pub fn new(raw: &str) -> Self {
        let tag = raw.trim().replace('_', "-");
        if tag.is_empty() {
            Self::default_locale()
        } else {
            Self(tag.into_boxed_str())
        }
    }

    /// 默认语言。
    pub fn default_locale() -> Self {
        Self(DEFAULT_LOCALE.into())
    }

    /// 环境解析：`LLM2_LOCALE` 优先；其次 `LANG`（去编码后缀、`_` → `-`）；都缺省回退默认。
    pub fn from_env() -> Self {
        if let Some(tag) = std::env::var("LLM2_LOCALE")
            .ok()
            .filter(|value| !value.trim().is_empty())
        {
            return Self::new(&tag);
        }
        if let Ok(lang) = std::env::var("LANG") {
            let tag = lang.split('.').next().unwrap_or_default();
            if !tag.is_empty() {
                return Self::new(tag);
            }
        }
        Self::default_locale()
    }

    /// 标签原文（归一后）。
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// 是否为默认语言（回退目录锚点）；标签大小写不敏感。
    pub fn is_default(&self) -> bool {
        self.as_str().eq_ignore_ascii_case(DEFAULT_LOCALE)
    }
}

impl Default for Locale {
    fn default() -> Self {
        Self::default_locale()
    }
}

impl std::fmt::Display for Locale {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// 单语言消息目录：稳定键 → 模板。
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    locale: Locale,
    messages: HashMap<String, String>,
}

impl Catalog {
    /// 由语言标签构造空目录。
    pub fn new(locale: Locale) -> Self {
        Self {
            locale,
            messages: HashMap::new(),
        }
    }

    /// 本目录语言标签。
    pub fn locale(&self) -> &Locale {
        &self.locale
    }

    /// 按键取模板；缺失返回 `None`。
    pub fn get(&self, key: &str) -> Option<&str> {
        self.messages.get(key).map(String::as_str)
    }

    /// 目录条目数。
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// 目录是否为空。
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// 从 TOML 表装配：`[meta].locale` 可覆盖入参标签；`[messages]` 表逐条收入。
    /// 嵌套子表按点号拍平为 `namespace.key` 键；非字符串文案归 [`FrameError::Format`]。
    pub fn from_table(locale: Locale, table: &Table) -> Result<Self> {
        let locale = section(table, "meta")
            .and_then(|meta| str_field(meta, "locale"))
            .map_or(locale, Locale::new);
        let mut messages = HashMap::new();
        if let Some(entries) = section(table, "messages") {
            collect_messages(&mut messages, "", entries)?;
        }
        Ok(Self { locale, messages })
    }

    /// 从文件装载；文件缺失返回空目录（目录可选，同设备档案口径）。
    pub fn load_file(path: &str, locale: Locale) -> Result<Self> {
        let table = crate::std::toml::load_table(path)?;
        Self::from_table(locale, &table)
    }
}

/// 目录集合：首选目录 + 默认回退目录；按链解析消息键与模板。
#[derive(Clone, Debug, Default)]
pub struct Bundle {
    primary: Catalog,
    fallback: Catalog,
}

impl Bundle {
    /// 由首选目录与回退目录构造；两者可为同一目录。
    pub fn new(primary: Catalog, fallback: Catalog) -> Self {
        Self { primary, fallback }
    }

    /// 首选目录。
    pub fn primary(&self) -> &Catalog {
        &self.primary
    }

    /// 回退目录。
    pub fn fallback(&self) -> &Catalog {
        &self.fallback
    }

    /// 解析模板：先首选后回退；两目录都缺键时返回 `None`，由渲染层回退到键名本身。
    pub fn template(&self, key: &str) -> Option<&str> {
        self.primary.get(key).or_else(|| self.fallback.get(key))
    }

    /// 渲染消息：模板占位符 `{name}` 用参数表 `(名, 值)` 替换；缺参保留占位符原文。
    pub fn render(&self, key: &str, args: &[(&str, &str)]) -> String {
        let template = self.template(key).unwrap_or(key);
        interpolate(template, args)
    }

    /// 渲染框架错误：错误自带稳定键与参数表，经本目录插值。
    pub fn render_error(&self, error: &FrameError) -> String {
        let owned = error.message_args();
        let args: Vec<(&str, &str)> = owned
            .iter()
            .map(|(name, value)| (*name, value.as_str()))
            .collect();
        self.render(error.message_key(), &args)
    }

    /// 从目录加载：`<dir>/<locale>.toml` 首选，`<dir>/<default>.toml` 回退；
    /// 首选语言即默认语言时不重复装载。文件缺失侧目录为空，不阻断启动。
    pub fn load(dir: &str, locale: &Locale) -> Result<Self> {
        let fallback = Catalog::load_file(
            &catalog_path(dir, &Locale::default_locale()),
            Locale::default_locale(),
        )?;
        let primary = if locale.is_default() {
            fallback.clone()
        } else {
            Catalog::load_file(&catalog_path(dir, locale), locale.clone())?
        };
        Ok(Self { primary, fallback })
    }
}

/// 递归收集消息表：嵌套子表按点号拍平为 `parent.child`；非字符串叶子值报错。
fn collect_messages(
    messages: &mut HashMap<String, String>,
    prefix: &str,
    table: &Table,
) -> Result<()> {
    for (key, value) in table {
        if key.trim().is_empty() {
            return Err(FrameError::Format("i18n: empty message key".into()));
        }
        let name = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match value {
            Value::String(template) => {
                messages.insert(name, template.clone());
            }
            Value::Table(nested) => collect_messages(messages, &name, nested)?,
            _ => {
                return Err(FrameError::Format(format!(
                    "i18n[{name}]: message must be a string"
                )))
            }
        }
    }
    Ok(())
}

/// 目录文件路径：`<dir>/<locale>.toml`。
fn catalog_path(dir: &str, locale: &Locale) -> String {
    format!("{dir}/{}.toml", locale.as_str())
}

/// 模板插值：扫描 `{name}`；命中参数表替换，未命中保留原占位符；无闭合 `}` 时整段原样保留。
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
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::error::FrameError;

    crate::rstest!(locale_normalized, [] {
        assert_eq!(Locale::new("ZH_CN").as_str(), "ZH-CN");
        assert_eq!(Locale::new("  zh-CN ").as_str(), "zh-CN");
        assert!(Locale::new("").is_default());
        assert!(Locale::new("en-us").is_default());
        assert!(Locale::default_locale().is_default());
    });

    crate::rstest!(catalog_loads_messages, [] {
        let table: Table = toml::from_str(
            r#"
            [messages]
            hello = "hello {name}"
            "#,
        )
        .expect("valid toml");
        let catalog = Catalog::from_table(Locale::default_locale(), &table).expect("catalog");
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog.get("hello"), Some("hello {name}"));
    });

    crate::rstest!(catalog_rejects_non_string_message, [] {
        let table: Table = toml::from_str(
            r#"
            [messages]
            count = 3
            "#,
        )
        .expect("valid toml");
        assert!(Catalog::from_table(Locale::default_locale(), &table).is_err());
    });

    crate::rstest!(bundle_primary_wins_then_fallback, [] {
        let primary = Catalog::from_table(
            Locale::new("zh-CN"),
            &toml::from_str("[messages]\na.greeting = \"你好\"\n").expect("toml"),
        )
        .expect("primary");
        let fallback = Catalog::from_table(
            Locale::default_locale(),
            &toml::from_str("[messages]\na.greeting = \"hello\"\na.other = \"other\"\n")
                .expect("toml"),
        )
        .expect("fallback");
        let bundle = Bundle::new(primary, fallback);
        assert_eq!(bundle.template("a.greeting"), Some("你好"));
        assert_eq!(bundle.template("a.other"), Some("other"));
        assert_eq!(bundle.template("a.missing"), None);
    });

    crate::rstest!(interpolation_replaces_and_keeps_missing, [] {
        let bundle = Bundle::new(
            Catalog::from_table(
                Locale::default_locale(),
                &toml::from_str("[messages]\nm = \"{a}-{b}-{c}\"\n").expect("toml"),
            )
            .expect("catalog"),
            Catalog::default(),
        );
        let rendered = bundle.render("m", &[("a", "1"), ("b", "x")]);
        assert_eq!(rendered, "1-x-{c}");
    });

    crate::rstest!(shipped_catalogs_parity, [] {
        let dir = format!("{}/.cargo/i18n", env!("CARGO_MANIFEST_DIR"));
        let zh = Catalog::load_file(&format!("{dir}/zh-CN.toml"), Locale::new("zh-CN"))
            .expect("zh-CN catalog loads");
        let en = Catalog::load_file(&format!("{dir}/en-US.toml"), Locale::default_locale())
            .expect("en-US catalog loads");
        assert!(!en.is_empty());
        // 中文目录键必须是英文目录的子集：缺键时回退链仍能落到默认模板。
        for key in zh.messages.keys() {
            assert!(en.messages.contains_key(key), "missing en template for {key}");
        }
        let bundle = Bundle::new(zh, en);
        assert!(bundle.render("error.internal", &[("message", "x")]).contains("x"));
    });

    crate::rstest!(error_seam_renders_through_bundle, [] {
        let dir = format!("{}/.cargo/i18n", env!("CARGO_MANIFEST_DIR"));
        let bundle = Bundle::load(&dir, &Locale::default_locale()).expect("bundle loads");
        let error = FrameError::NotFound("device".to_string());
        assert_eq!(error.message_key(), "error.not_found");
        let rendered = bundle.render_error(&error);
        assert!(rendered.contains("device"));
    });

    crate::rstest!(bundle_load_zh_locale_uses_primary, [] {
        let dir = format!("{}/.cargo/i18n", env!("CARGO_MANIFEST_DIR"));
        let bundle = Bundle::load(&dir, &Locale::new("zh-CN")).expect("bundle loads");
        assert_eq!(
            bundle.template("error.not_found"),
            Some("未找到：{key}")
        );
    });

    crate::rstest!(bundle_load_missing_locale_falls_back, [] {
        let dir = format!("{}/.cargo/i18n", env!("CARGO_MANIFEST_DIR"));
        let bundle = Bundle::load(&dir, &Locale::new("xx-XX")).expect("bundle loads");
        // 首选目录缺失：主目录为空，模板全部从默认目录解析。
        assert!(bundle.primary().is_empty());
        assert_eq!(
            bundle.template("error.not_found"),
            bundle.fallback().get("error.not_found")
        );
    });
}
