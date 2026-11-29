//! 公共 TOML 装载原语：文件读入 + 表 / 标量 / 数组取值；外加按语言取文案的 [`lang`]。
//!
//! 装配层只写“表 → typed 结构”的装配闭包，不重复造文件读取与类型判断；档案缺失回退
//! 空表，非法 TOML 统一归到 [`FrameError::Format`]。
//!
//! 路径边界：档案目录约定是编译期锚点（`CARGO_MANIFEST_DIR` 下的 `.cargo/…`），底层原语
//! 不反向依赖上层配置；目录覆盖与运行时路径解析属配置层职责，留 P2。

use crate::std::error::{FrameError, Result};
use toml::value::Array;
use toml::{Table, Value};

/// 读入并解析 TOML 文件；文件缺失返回空表（档案可选），非法 TOML 报 [`FrameError::Format`]。
pub fn load_table(path: &str) -> Result<Table> {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return Ok(Table::new());
    };
    toml::from_str::<Table>(&contents)
        .map_err(|cause| FrameError::Format(format!("toml {path}: {cause}")))
}

/// 取顶层子表；缺失或非表返回 `None`。
pub fn section<'a>(table: &'a Table, key: &str) -> Option<&'a Table> {
    table.get(key).and_then(Value::as_table)
}

/// 取表内字符串字段；缺失或非字符串返回 `None`。
pub fn str_field<'a>(table: &'a Table, key: &str) -> Option<&'a str> {
    table.get(key).and_then(Value::as_str)
}

/// 取无符号 32 位整数字段。
pub fn u32_field(table: &Table, key: &str) -> Option<u32> {
    integer_field(table, key)
}

/// 取无符号 64 位整数字段。
pub fn u64_field(table: &Table, key: &str) -> Option<u64> {
    integer_field(table, key)
}

/// 整数字段通用取值：缺失、非整数或越界返回 `None`。
fn integer_field<T: TryFrom<i64>>(table: &Table, key: &str) -> Option<T> {
    table
        .get(key)
        .and_then(Value::as_integer)
        .and_then(|value| T::try_from(value).ok())
}

/// 取字符串数组；非数组或元素非字符串的条目跳过，缺省为空。
pub fn str_array(table: &Table, key: &str) -> Vec<String> {
    array(table, key)
        .map(|entries| {
            entries
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// 取表数组（TOML `[[key]]` 条目）；非表条目跳过，缺省为空。
pub fn table_array<'a>(table: &'a Table, key: &str) -> Vec<&'a Table> {
    array(table, key)
        .map(|entries| entries.iter().filter_map(Value::as_table).collect())
        .unwrap_or_default()
}

/// 取数组字段；缺失或非数组返回 `None`。
fn array<'a>(table: &'a Table, key: &str) -> Option<&'a Array> {
    table.get(key).and_then(Value::as_array)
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
    section(&table, "messages")?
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
        assert_eq!(u64_field(&table, "mem"), Some(128_000));
        assert_eq!(u32_field(&table, "units"), Some(40));
        assert!(u32_field(&table, "negative").is_none());
        assert!(u64_field(&table, "missing").is_none());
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
