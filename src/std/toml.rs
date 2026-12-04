//! 内部 TOML 装载原语：文件读入 + 取值导航 + `toml::Value` 适配 + 组合入口。
//! 取值导航与转换契约同处本模块：`toml::Value → T` 的抽取经 [`FromSource`] 绑定；
//! 装配层只写“表 → typed 结构”的装配闭包，不重复造文件读取与类型判断。
//! 文案目录与占位符插值归 [`crate::std::i18n`]，不混进装载原语。
//!
//! 档案缺失回退空表，非法 TOML 统一归到 [`FrameError::Format`]。底层原语只接收路径
//! （`AsRef<Path>`，不要求 UTF-8，不反向依赖上层配置）；档案布局锚点（相对路径声明、
//! 仓根解析、只读缓存）归 `meta` 层职责。

use crate::std::error::{FrameError, Result};
use std::path::Path;

/// 档案表 / 值节点类型：由本边界模块对外再导出，上层只依赖 `std::toml`，不直连外部解析 crate。
/// 工作区工具（`xtask` / `agent`）与库内上层共用同一份类型与解析入口，不各带一套 TOML 依赖。
pub use toml::{Table, Value};

// ── 中性转换契约：源值 S → 目标 T；源类型由实现侧绑定 ────────────────────

/// 从源值 `S` 抽取目标类型；类型不符或越界返回 `None`。
///
/// `'a` 绑定源值生命周期：借用视图随源值借用，自有类型忽略该参数。
pub(crate) trait FromSource<'a, S>: Sized {
    fn from_source(source: &'a S) -> Option<Self>;
}

/// 通用抽取入口：源值 `S` → 目标 `T`；类型由目标位置回推。单态化、静态分派，无对象开销。
pub(crate) fn from_source<'a, T: FromSource<'a, S>, S>(source: &'a S) -> Option<T> {
    T::from_source(source)
}

/// 批量抽取：源值切片 → 目标清单；不符条目跳过，缺省为空。
pub(crate) fn from_many<'a, T: FromSource<'a, S>, S>(entries: &'a [S]) -> Vec<T> {
    entries.iter().filter_map(from_source).collect()
}

/// 解析档案文本；非法 TOML 报 [`FrameError::Format`]。
pub fn parse(text: &str) -> Result<Table> {
    toml::from_str::<Table>(text).map_err(|cause| FrameError::Format(format!("toml: {cause}")))
}

/// 读入并解析 TOML 文件；路径接受任意 `AsRef<Path>`（`&str` / `Path` / `PathBuf`），不要求 UTF-8。
/// 文件缺失返回空表（档案可选），非法 TOML 报 [`FrameError::Format`]（文案带路径）。
pub fn load_table(path: impl AsRef<Path>) -> Result<Table> {
    let Ok(contents) = std::fs::read_to_string(&path) else {
        return Ok(Table::new());
    };
    parse(&contents).map_err(|cause| match cause {
        FrameError::Format(msg) => {
            FrameError::Format(format!("toml {}: {msg}", path.as_ref().display()))
        }
        other => other,
    })
}

// ── 取值导航：Table → Value，不做类型判断 ──────────────────────────────

/// 按键取原始值；缺失返回 `None`。
fn value<'a>(table: &'a Table, key: &str) -> Option<&'a Value> {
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

macro_rules! int_source {
    ($($ty:ty),*) => {$(
        impl FromSource<'_, Value> for $ty {
            fn from_source(source: &Value) -> Option<Self> {
                integer(source)
            }
        }
    )*};
}

int_source!(u32, u64, usize, i64);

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

/// 取单值并回退默认：缺失、类型不符或越界返回 `default`；类型由目标字段回推。
pub(crate) fn extract_or<'a, T: FromSource<'a, Value>>(
    table: &'a Table,
    key: &str,
    default: T,
) -> T {
    extract(table, key).unwrap_or(default)
}

/// 取自有元素数组（`String` / `u32` / `u64` 等）；不符条目跳过，缺省为空。
pub(crate) fn extract_array<'a, T: FromSource<'a, Value>>(table: &'a Table, key: &str) -> Vec<T> {
    entries(table, key).map(from_many).unwrap_or_default()
}

/// 取子表数组（TOML `[[key]]` 条目）；非表条目跳过，缺省为空。
///
/// 子表是借用视图；批量转换复用 [`from_many`]，装配侧逐条装配成目标结构。
pub(crate) fn table_array<'a>(table: &'a Table, key: &str) -> Vec<&'a Table> {
    extract_array(table, key)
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

/// 单值枚举解析：未知名归 [`FrameError::Format`]；`what` 进错误信息（清单传 `label`，单值传 `key`）。
fn parse_enum<T>(name: &str, parse: fn(&str) -> Option<T>, owner: &str, what: &str) -> Result<T> {
    parse(name).ok_or_else(|| FrameError::Format(format!("{owner}: unknown {what} {name}")))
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
        .map(|name| parse_enum(name, parse, owner, label))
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
        Some(name) => Ok(Some(parse_enum(&name, parse, owner, key)?)),
        None => Ok(None),
    }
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

    crate::rstest!(toml_unknown_key_and_required_str, [] {
        let table: Table = parse(r#"name = "probe""#).expect("valid toml");
        assert!(reject_unknown(&table, &["name"], "probe").is_ok());
        assert!(reject_unknown(&table, &["other"], "probe").is_err());
        assert_eq!(
            required_str(&table, "name", "probe").expect("required"),
            "probe"
        );
        assert!(required_str(&table, "missing", "probe").is_err());
    });

    crate::rstest!(toml_enum_opt_and_list_reject_unknown, [] {
        let table: Table = parse(
            r#"mode = "a"
    tags = ["a", "b"]"#,
        )
        .expect("valid toml");
        let parse = |s: &str| match s {
            "a" | "b" => Some(s.to_owned()),
            _ => None,
        };
        assert_eq!(
            enum_opt(&table, "mode", "probe", parse).expect("enum opt"),
            Some("a".to_owned())
        );
        assert!(enum_opt(&table, "absent", "probe", parse)
            .expect("absent")
            .is_none());
        assert_eq!(
            enum_list(&table, "tags", "probe", "tag", parse).expect("enum list"),
            vec!["a".to_owned(), "b".to_owned()]
        );
    });
}
