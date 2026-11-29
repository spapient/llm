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
