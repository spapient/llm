//! 公共 TOML 装载原语：文件读入 + 表 / 字段 / 数组取值。
//!
//! 装配层只写“表 → typed 结构”的装配闭包，不重复造文件读取与类型判断；档案缺失回退
//! 空表，非法 TOML 统一归到 [`FrameError::Format`]。

use crate::std::error::{FrameError, Result};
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

/// 取字符串数组；非数组或元素非字符串的条目跳过，缺省为空表。
pub fn str_array(table: &Table, key: &str) -> Vec<String> {
    table
        .get(key)
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// 取表数组（TOML `[[key]]` 条目）；非表条目跳过。
pub fn table_array<'a>(table: &'a Table, key: &str) -> Vec<&'a Table> {
    table
        .get(key)
        .and_then(Value::as_array)
        .map(|entries| entries.iter().filter_map(Value::as_table).collect())
        .unwrap_or_default()
}

/// 国际化文案目录（相对 crate 根）。
const I18N_DIR: &str = ".cargo/i18n";

/// 取国际化文案：`lang` 取 `en` / `zh`；先读 `<I18N_DIR>/<lang>.toml` 的 `[messages]`，
/// 缺键回退 `en`；目录或键都缺失返回 `None`。占位符插值与环境语言解析留 P2。
pub fn lang(lang: &str, key: &str) -> Option<String> {
    let dir = format!("{}/{}", env!("CARGO_MANIFEST_DIR"), I18N_DIR);
    lookup(&dir, lang, key).or_else(|| {
        if lang.eq_ignore_ascii_case("en") {
            None
        } else {
            lookup(&dir, "en", key)
        }
    })
}

/// 单语言目录按键取值；文件缺失、非消息表或键缺失返回 `None`。
fn lookup(dir: &str, lang: &str, key: &str) -> Option<String> {
    let table = load_table(&format!("{dir}/{lang}.toml")).ok()?;
    section(&table, "messages")?
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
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
}
