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

use crate::std::convert::FromSource;
use crate::std::error::{FrameError, Result};
use toml::{Table, Value};

/// 读入并解析 TOML 文件；文件缺失返回空表（档案可选），非法 TOML 报 [`FrameError::Format`]。
pub(crate) fn load_table(path: &str) -> Result<Table> {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return Ok(Table::new());
    };
    toml::from_str::<Table>(&contents)
        .map_err(|cause| FrameError::Format(format!("toml {path}: {cause}")))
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

impl<'a> FromSource<'a, Value> for &'a str {
    fn from_source(source: &'a Value) -> Option<Self> {
        Value::as_str(source)
    }
}

impl<'a> FromSource<'a, Value> for &'a Table {
    fn from_source(source: &'a Value) -> Option<Self> {
        Value::as_table(source)
    }
}

impl<'a> FromSource<'a, Value> for u32 {
    fn from_source(source: &Value) -> Option<Self> {
        Value::as_integer(source).and_then(|v| u32::try_from(v).ok())
    }
}

impl<'a> FromSource<'a, Value> for u64 {
    fn from_source(source: &Value) -> Option<Self> {
        Value::as_integer(source).and_then(|v| u64::try_from(v).ok())
    }
}

impl<'a> FromSource<'a, Value> for String {
    fn from_source(source: &Value) -> Option<Self> {
        Value::as_str(source).map(str::to_owned)
    }
}

/// 适配转换：任意 `&Value` → 目标类型；类型不符或越界返回 `None`。单态化、静态分派。
pub(crate) fn from_value<'a, T: FromSource<'a, Value>>(value: &'a Value) -> Option<T> {
    T::from_source(value)
}

/// 适配批量转换：值切片 → 目标类型清单；不符条目跳过，缺省为空。
pub(crate) fn from_values<'a, T: FromSource<'a, Value>>(entries: &'a [Value]) -> Vec<T> {
    entries.iter().filter_map(from_value).collect()
}

// ── 组合入口：导航 + 转换，供装配层直接调用 ────────────────────────────

/// 取单值：按键导航后按目标类型抽取；缺失、类型不符或越界返回 `None`。
///
/// 类型由目标位置回推：结构体字段类型、`.map(str::to_string)` / `.and_then(parse)` 的
/// 自由函数签名，或 match 绑定值传入具体签名形参，均可锚定；无锚点处才需显式标注。
pub(crate) fn extract<'a, T: FromSource<'a, Value>>(table: &'a Table, key: &str) -> Option<T> {
    value(table, key).and_then(from_value)
}

/// 取自有元素数组（`String` / `u32` / `u64` 等）；不符条目跳过，缺省为空。
pub(crate) fn extract_array<'a, T: FromSource<'a, Value>>(table: &'a Table, key: &str) -> Vec<T> {
    entries(table, key)
        .map(|entries| from_values(entries))
        .unwrap_or_default()
}

/// 取子表数组（TOML `[[key]]` 条目）；非表条目跳过，缺省为空。
///
/// 子表是借用视图，经 `.iter()` 再泛型推断会坍塌一层引用，故保留具体入口；装配侧在此
/// 闭包里逐条装配成目标结构。
pub(crate) fn table_array<'a>(table: &'a Table, key: &str) -> Vec<&'a Table> {
    entries(table, key)
        .map(|entries| entries.iter().filter_map(Value::as_table).collect())
        .unwrap_or_default()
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

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(integer_fields_parse_and_reject_bounds, [] {
        let table: Table = toml::from_str(
            r#"
            mem = 128000
            units = 40
            negative = -1
            "#,
        )
        .expect("valid toml");
        assert_eq!(extract::<u64>(&table, "mem"), Some(128_000));
        assert_eq!(extract::<u32>(&table, "units"), Some(40));
        assert!(extract::<u32>(&table, "negative").is_none());
        assert!(extract::<u64>(&table, "missing").is_none());
    });

    crate::rstest!(from_value_converts_bare_value, [] {
        let table: Table = toml::from_str(r#"name = "probe""#).expect("valid toml");
        let raw = value(&table, "name").expect("present");
        assert_eq!(from_value::<&str>(raw), Some("probe"));
        let tags: Vec<String> = from_values(&[]);
        assert!(tags.is_empty());
    });

    crate::rstest!(from_value_rejects_negative_integer, [] {
        let table: Table = toml::from_str("negative = -1").expect("valid toml");
        let raw = table.get("negative").expect("present");
        assert!(from_value::<u32>(raw).is_none());
        assert!(from_value::<u64>(raw).is_none());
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
}
