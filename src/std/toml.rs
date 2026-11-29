//! 内部 TOML 装载原语：文件读入 + 取值导航 + `toml::Value` 适配 + 组合入口；外加 [`lang`]。
//!
//! 装配层只写“表 → typed 结构”的装配闭包，不重复造文件读取与类型判断；档案缺失回退
//! 空表，非法 TOML 统一归到 [`FrameError::Format`]。
//!
//! 取值导航（[`value`]）与转换契约（[`crate::std::convert::FromSource`]）解耦；本模块只承担
//! `toml::Value → T` 的上层适配，不把中性转换契约绑死在 TOML 上。
//!
//! 路径边界：档案目录约定是编译期锚点（`CARGO_MANIFEST_DIR` 下的 `.cargo/…`），底层原语
//! 不反向依赖上层配置；目录覆盖与运行时路径解析属配置层职责，留 P2。

use crate::std::convert::{from_many, from_source, FromSource};
use crate::std::error::{FrameError, Result};

/// 档案表 / 值节点类型：由本边界模块对外再导出，上层只依赖 `std::toml`，不直连外部解析 crate。
pub(crate) use toml::{Table, Value};

/// 解析档案文本；非法 TOML 报 [`FrameError::Format`]。
pub(crate) fn parse(text: &str) -> Result<Table> {
    toml::from_str::<Table>(text).map_err(|cause| FrameError::Format(format!("toml: {cause}")))
}

/// 读入并解析 TOML 文件；文件缺失返回空表（档案可选），非法 TOML 报 [`FrameError::Format`]。
pub(crate) fn load_table(path: &str) -> Result<Table> {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return Ok(Table::new());
    };
    parse(&contents).map_err(|cause| match cause {
        FrameError::Format(msg) => FrameError::Format(format!("toml {path}: {msg}")),
        other => other,
    })
}

// ── 取值导航：Table → Value，不做类型判断 ──────────────────────────────

/// 按键取原始值；缺失返回 `None`。
pub(crate) fn value<'a>(table: &'a Table, key: &str) -> Option<&'a Value> {
    table.get(key)
}

/// 按键取值数组；缺失或非数组返回 `None`。
fn entries<'a>(table: &'a Table, key: &str) -> Option<&'a [Value]> {
    value(table, key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
}

// ── `toml::Value` 适配：实现中性转换契约 ──────────────────────────────

/// 字符串访问主体：取出节点文本；非字符串回 `None`。
fn text(source: &Value) -> Option<&str> {
    Value::as_str(source)
}

impl<'a> FromSource<'a, Value> for &'a str {
    fn from_source(source: &'a Value) -> Option<Self> {
        text(source)
    }
}

impl<'a> FromSource<'a, Value> for &'a Table {
    fn from_source(source: &'a Value) -> Option<Self> {
        Value::as_table(source)
    }
}

/// 整数窄化主体：`i64` → 目标整数类型；越界或类型不符回 `None`。泛型复用一份，
/// 各整数类型的 impl 只做编译期类型锚定；目标类型单态化，无运行时类型匹配。
fn integer<T: TryFrom<i64>>(source: &Value) -> Option<T> {
    Value::as_integer(source).and_then(|v| T::try_from(v).ok())
}

impl FromSource<'_, Value> for u32 {
    fn from_source(source: &Value) -> Option<Self> {
        integer(source)
    }
}

impl FromSource<'_, Value> for u64 {
    fn from_source(source: &Value) -> Option<Self> {
        integer(source)
    }
}

impl FromSource<'_, Value> for i64 {
    fn from_source(source: &Value) -> Option<Self> {
        Value::as_integer(source)
    }
}

impl FromSource<'_, Value> for usize {
    fn from_source(source: &Value) -> Option<Self> {
        integer(source)
    }
}

impl FromSource<'_, Value> for bool {
    fn from_source(source: &Value) -> Option<Self> {
        Value::as_bool(source)
    }
}

impl FromSource<'_, Value> for f32 {
    fn from_source(source: &Value) -> Option<Self> {
        Value::as_float(source)
            .map(|value| value as f32)
            .or_else(|| Value::as_integer(source).map(|i| i as f32))
    }
}

impl FromSource<'_, Value> for f64 {
    fn from_source(source: &Value) -> Option<Self> {
        Value::as_float(source).or_else(|| Value::as_integer(source).map(|i| i as f64))
    }
}

impl FromSource<'_, Value> for String {
    fn from_source(source: &Value) -> Option<Self> {
        text(source).map(str::to_owned)
    }
}

// ── 组合入口：导航 + 转换，供装配层直接调用 ────────────────────────────

/// 取单值：按键导航后按目标类型抽取；缺失、类型不符或越界返回 `None`。
///
/// 类型由目标位置回推：结构体字段类型、`.and_then(parse)` 的自由函数签名，或 match
/// 绑定值传入具体签名形参，均可锚定；无锚点处才需显式标注。
pub(crate) fn extract<'a, T: FromSource<'a, Value>>(table: &'a Table, key: &str) -> Option<T> {
    value(table, key).and_then(from_source)
}

/// 取自有元素数组（`String` / `u32` / `u64` 等）；不符条目跳过，缺省为空。
pub(crate) fn extract_array<'a, T: FromSource<'a, Value>>(table: &'a Table, key: &str) -> Vec<T> {
    entries(table, key).map(from_many).unwrap_or_default()
}

/// 取子表数组（TOML `[[key]]` 条目）；非表条目跳过，缺省为空。
///
/// 子表是借用视图；批量转换复用 [`from_many`]，装配侧逐条装配成目标结构。
pub(crate) fn table_array<'a>(table: &'a Table, key: &str) -> Vec<&'a Table> {
    entries(table, key).map(from_many).unwrap_or_default()
}

// ── 档案装配辅助：键白名单 / 必填字符串 / 枚举清单与单值 ──────────────────

/// 拒绝表内白名单之外的键（大小写敏感，按 TOML 原样键）；拼写漂移在解析期暴露。
pub(crate) fn reject_unknown(table: &Table, known: &[&str], label: &str) -> Result<()> {
    for key in table.keys() {
        if !known.contains(&key.as_str()) {
            return Err(FrameError::Format(format!("{label}: unknown key '{key}'")));
        }
    }
    Ok(())
}

/// 必填字符串字段；缺失报 [`FrameError::Format`]，`marker` 进错误信息。
pub(crate) fn required_str(table: &Table, key: &str, marker: &str) -> Result<String> {
    extract(table, key).ok_or_else(|| FrameError::Format(format!("{marker} entry missing '{key}'")))
}

/// 字符串数组 → 枚举清单；未知名报 [`FrameError::Format`]，`owner`/`label` 进错误信息。
pub(crate) fn enum_list<T>(
    table: &Table,
    key: &str,
    owner: &str,
    label: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Vec<T>> {
    extract_array::<String>(table, key)
        .iter()
        .map(|name| {
            parse(name)
                .ok_or_else(|| FrameError::Format(format!("{owner}: unknown {label} {name}")))
        })
        .collect()
}

/// 单值可选枚举字段；缺失返回 `None`，未知名报 [`FrameError::Format`]。
pub(crate) fn enum_opt<T>(
    table: &Table,
    key: &str,
    owner: &str,
    parse: fn(&str) -> Option<T>,
) -> Result<Option<T>> {
    match extract::<String>(table, key) {
        Some(name) => Ok(Some(parse(&name).ok_or_else(|| {
            FrameError::Format(format!("{owner}: unknown {key} {name}"))
        })?)),
        None => Ok(None),
    }
}

// ── 国际化文案：按语言读 `.cargo/i18n/<lang>.toml` 的 `[messages]` ──

/// 文案目录约定锚点；编译期烘焙，避免每次取值重复拼目录段。
const CATALOG_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/.cargo/i18n");

/// 按约定目录取文案：`lang` 取 `en` / `zh`；先读对应目录，缺键回退 `en`；都缺返回 `None`。
/// 占位符插值、环境语言解析与字典解析缓存留 P2。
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
///
/// 环境语言自动解析、目录配置覆盖与字典解析缓存留 P2；骨架期语言由入参固定。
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

    crate::rstest!(integer_fields_parse_and_reject_bounds, [] {
        let table: Table = parse(
            r"
            mem = 128000
            units = 40
            negative = -1
            ",
        )
        .expect("valid toml");
        assert_eq!(extract::<u64>(&table, "mem"), Some(128_000));
        assert_eq!(extract::<u32>(&table, "units"), Some(40));
        assert!(extract::<u32>(&table, "negative").is_none());
        assert!(extract::<u64>(&table, "missing").is_none());
    });

    crate::rstest!(from_source_converts_bare_value, [] {
        let table: Table = parse(r#"name = "probe""#).expect("valid toml");
        let raw = value(&table, "name").expect("present");
        let out: Option<&str> = from_source(raw);
        assert_eq!(out, Some("probe"));
        let tags: Vec<String> = from_many(&[]);
        assert!(tags.is_empty());
    });

    crate::rstest!(from_source_rejects_negative_integer, [] {
        let table: Table = parse("negative = -1").expect("valid toml");
        let raw = table.get("negative").expect("present");
        let u: Option<u32> = from_source(raw);
        let v: Option<u64> = from_source(raw);
        assert!(u.is_none() && v.is_none());
    });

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
