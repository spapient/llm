//! 公共值转换：`toml::Value → T`，与表取值导航解耦，任意持有 Value 的位置都可复用。
//!
//! 转换规则集中在密封 [`Extract`]，按目标类型单态化、静态分派，无 trait object；不对外
//! 开放 impl，避免装配层绕过原语层自造类型判断。

use toml::{Table, Value};

/// 从 TOML 值按目标类型抽取；密封实现，转换规则集中在本模块。
pub(crate) trait Extract<'a>: Sized {
    fn coerce(value: &'a Value) -> Option<Self>;
}

impl<'a> Extract<'a> for &'a str {
    fn coerce(value: &'a Value) -> Option<Self> {
        Value::as_str(value)
    }
}

impl<'a> Extract<'a> for &'a Table {
    fn coerce(value: &'a Value) -> Option<Self> {
        Value::as_table(value)
    }
}

impl<'a> Extract<'a> for u32 {
    fn coerce(value: &'a Value) -> Option<Self> {
        Value::as_integer(value).and_then(|v| u32::try_from(v).ok())
    }
}

impl<'a> Extract<'a> for u64 {
    fn coerce(value: &'a Value) -> Option<Self> {
        Value::as_integer(value).and_then(|v| u64::try_from(v).ok())
    }
}

impl<'a> Extract<'a> for String {
    fn coerce(value: &'a Value) -> Option<Self> {
        Value::as_str(value).map(str::to_owned)
    }
}

/// 公用转换：任意 `&Value` → 目标类型；类型不符或越界返回 `None`。
pub(crate) fn from_value<'a, T: Extract<'a>>(value: &'a Value) -> Option<T> {
    T::coerce(value)
}

/// 公用批量转换：值切片 → 目标类型清单；不符条目跳过，缺省为空。
pub(crate) fn from_values<'a, T: Extract<'a>>(entries: &'a [Value]) -> Vec<T> {
    entries.iter().filter_map(from_value).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(from_value_converts_bare_value, [] {
        let table: Table = toml::from_str(r#"name = "probe""#).expect("valid toml");
        let raw = table.get("name").expect("present");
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
}
