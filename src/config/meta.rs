//! 档案 schema 版本锚点：装配期核对档案版本，拒绝未来 / 过期档案；meta 段同样走键白名单。
//!
//! 对标 GGUF 头部 schema version：档案格式不兼容演进时递增 [`SCHEMA_VERSION`]，旧档不被
//! 静默加载；与“拒绝未知键”一致，meta 段未登记的拼写漂移也在解析期暴露。

use crate::std::error::{FrameError, Result};
use crate::std::toml::{extract, Table};

/// 当前档案 schema 版本；格式不兼容演进时递增。
pub const SCHEMA_VERSION: u32 = 1;

const META_KEYS: &[&str] = &["schema_version"];

/// 校验可选 `[meta]` 段：键白名单 + 版本必须命中当前支持版本。段缺失视为按当前版本。
/// `owner` 为档案标识，仅用于错误消息前缀。
pub fn validate_meta(meta: Option<&Table>, owner: &str) -> Result<()> {
    let Some(meta) = meta else {
        return Ok(());
    };
    for key in meta.keys() {
        if !META_KEYS.contains(&key.as_str()) {
            return Err(FrameError::Format(format!(
                "{owner}: meta unknown key '{key}'"
            )));
        }
    }
    match extract::<u32>(meta, "schema_version") {
        Some(version) if version != SCHEMA_VERSION => Err(FrameError::Format(format!(
            "{owner}: schema_version {version} unsupported (current {SCHEMA_VERSION})"
        ))),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::toml::parse;

    crate::rstest!(meta_absent_valid, [] {
        validate_meta(None, "x").expect("absent meta valid");
    });

    crate::rstest!(meta_matching_version_valid, [] {
        let table: Table = parse("[meta]\nschema_version = 1\n").expect("toml parses");
        let meta = extract::<&Table>(&table, "meta");
        validate_meta(meta, "x").expect("matching version valid");
    });

    crate::rstest!(meta_rejects_unsupported_version, [] {
        let table: Table = parse("[meta]\nschema_version = 99\n").expect("toml parses");
        let meta = extract::<&Table>(&table, "meta");
        assert!(validate_meta(meta, "x").is_err());
    });

    crate::rstest!(meta_rejects_unknown_key, [] {
        let table: Table = parse("[meta]\nschema_version = 1\nbogus = 0\n").expect("toml parses");
        let meta = extract::<&Table>(&table, "meta");
        assert!(validate_meta(meta, "x").is_err());
    });
}
