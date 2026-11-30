//! 线格式规格档案：`.cargo/format.toml` 是数据，本模块是装配器，适配器只留算法。
//!
//! 两层装配：随仓档案编译期嵌入为内置层，运行期档案（路径经 `meta::ArchivePaths::format`）
//! 按字段覆盖内置层；档案缺失即只用内置层。未知键 / 未知格式名 / 拓扑分类与代码不符 /
//! 非法数值在装载期报错，不静默降级。精度 ↔ 线码位表同样来自档案（见 [`DTypeTable`]）。

use super::wire::{DTypeTable, Layout};
use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, extract, table_array, Table};
use crate::weight::{CodecCategory, FormatKind};
use std::collections::HashMap;
use std::sync::OnceLock;

/// 随仓档案编译期嵌入：运行期档案缺失时的内置层。
const SHIPPED: &str = include_str!("../../.cargo/format.toml");

/// 档案字段覆盖：键存在且类型相符才覆盖，缺键保留上一层取值。
macro_rules! overlay {
    ($target:expr, $table:expr, $($key:literal => $field:ident : $t:ty),* $(,)?) => {
        $(if let Some(value) = extract::<$t>($table, $key) { $target.$field = value; })*
    };
}

/// 跨格式共用限额。
#[derive(Default)]
pub(crate) struct Limits {
    /// 按声明数量预分配的上限：谎报超规模时先拒绝 / 分批增长。
    pub(crate) max_prealloc: usize,
    /// 形状秩上限。
    pub(crate) max_rank: usize,
}

/// 一种线格式的规格；全部字段来自档案。
#[derive(Default)]
pub(crate) struct Spec {
    /// 文件头魔数；空表示靠头结构识别。
    pub(crate) magic: Vec<u8>,
    /// 写出线版本。
    pub(crate) version: u32,
    /// 索引段字节上限（防 DoS）。
    pub(crate) header_cap: u64,
    /// 数据段起点默认对齐；文件级参数可覆盖。
    pub(crate) alignment: usize,
    /// 条目间是否同样对齐。
    pub(crate) entries_aligned: bool,
    /// 条目校验和算法；`None` 表示不带校验和。
    pub(crate) checksum: Option<String>,
    /// 文件内声明对齐的元数据键。
    pub(crate) alignment_key: Option<String>,
    /// 索引成员名 / 存储成员前缀 / 成员后缀（多成员容器）。
    pub(crate) index_member: String,
    pub(crate) member_prefix: String,
    pub(crate) member_suffix: String,
    /// 精度 ↔ 线码位单源表。
    pub(crate) dtypes: DTypeTable,
}

impl Spec {
    /// 数据段布局：段起点按 `alignment`，条目间按 `entries_aligned` 取同值或紧凑。
    pub(crate) fn layout(&self) -> Layout {
        Layout::of(self.alignment, self.entries_aligned)
    }

    /// 档案条目覆盖当前取值；键白名单、拓扑分类与数值不变量在此校验。
    fn overlay(&mut self, kind: FormatKind, entry: &Table) -> Result<()> {
        toml::reject_unknown(entry, SPEC_KEYS, "format spec")?;
        let label = kind.short_name();
        if let Some(category) = extract::<String>(entry, "category") {
            let declared = match category.as_str() {
                "flat" => CodecCategory::Flat,
                "archive" => CodecCategory::Archive,
                other => {
                    return Err(FrameError::Format(format!(
                        "format archive: {label} unknown category '{other}'"
                    )));
                }
            };
            if declared != kind.category() {
                return Err(FrameError::Format(format!(
                    "format archive: {label} category '{category}' mismatches codec"
                )));
            }
        }
        overlay!(self, entry,
            "version" => version: u32,
            "header_cap" => header_cap: u64,
            "entries_aligned" => entries_aligned: bool,
            "index_member" => index_member: String,
            "member_prefix" => member_prefix: String,
            "member_suffix" => member_suffix: String,
        );
        for (key, slot) in [
            ("checksum", &mut self.checksum),
            ("alignment_key", &mut self.alignment_key),
        ] {
            if let Some(value) = extract::<String>(entry, key) {
                *slot = Some(value);
            }
        }
        if let Some(magic) = extract::<String>(entry, "magic") {
            self.magic = magic_bytes(&magic, label)?;
        }
        if let Some(table) = extract::<&Table>(entry, "dtypes") {
            self.dtypes = DTypeTable::load(label, table)?;
        }
        if let Some(alignment) = extract::<usize>(entry, "alignment") {
            if alignment == 0 {
                return Err(FrameError::Format(format!(
                    "format archive: {label} alignment must be positive"
                )));
            }
            self.alignment = alignment;
        }
        if let Some(algo) = self.checksum.as_deref().filter(|algo| *algo != "fnv1a32") {
            return Err(FrameError::Format(format!(
                "unsupported: format archive checksum algo '{algo}'"
            )));
        }
        Ok(())
    }
}

/// 魔数字面量 → 字节：按码位书写（`\u0093` 即字节 `0x93`），不做 UTF-8 编码。
fn magic_bytes(text: &str, label: &str) -> Result<Vec<u8>> {
    text.chars()
        .map(|ch| {
            u8::try_from(ch as u32).map_err(|_| {
                FrameError::Format(format!(
                    "format archive: {label} magic char '{ch}' exceeds one byte"
                ))
            })
        })
        .collect()
}

const ARCHIVE_KEYS: &[&str] = &["meta", "limits", "formats"];
const LIMIT_KEYS: &[&str] = &["max_prealloc", "max_rank"];
const SPEC_KEYS: &[&str] = &[
    "name",
    "category",
    "magic",
    "version",
    "header_cap",
    "alignment",
    "entries_aligned",
    "checksum",
    "alignment_key",
    "index_member",
    "member_prefix",
    "member_suffix",
    "dtypes",
];

/// 本层登记的全部格式族。
pub(super) const FORMAT_KINDS: &[FormatKind] = &[
    FormatKind::L2m,
    FormatKind::SafeTensors,
    FormatKind::Gguf,
    FormatKind::Torch,
    FormatKind::Numpy,
];

/// 装配好的档案：限额 + 每种格式一份规格。
#[derive(Default)]
pub(super) struct Archive {
    pub(super) limits: Limits,
    pub(super) specs: HashMap<FormatKind, Spec>,
}

impl Archive {
    /// 叠加一层档案文本：内置层与运行期覆盖层共用同一装配口径。
    fn apply(&mut self, text: &str) -> Result<()> {
        let table = toml::parse(text)?;
        toml::reject_unknown(&table, ARCHIVE_KEYS, "format archive")?;
        crate::meta::validate_meta(extract::<&Table>(&table, "meta"), "format archive")?;
        if let Some(section) = extract::<&Table>(&table, "limits") {
            toml::reject_unknown(section, LIMIT_KEYS, "format limits")?;
            overlay!(self.limits, section,
                "max_prealloc" => max_prealloc: usize,
                "max_rank" => max_rank: usize,
            );
        }
        for entry in table_array(&table, "formats") {
            let name = toml::required_str(entry, "name", "format spec")?;
            let kind = FORMAT_KINDS
                .iter()
                .copied()
                .find(|kind| kind.short_name() == name)
                .ok_or_else(|| {
                    FrameError::Format(format!("format archive: unknown format '{name}'"))
                })?;
            self.specs.entry(kind).or_default().overlay(kind, entry)?;
        }
        Ok(())
    }
}

/// 内置层 + 覆盖层装配；覆盖层为空即随仓行为。
pub(super) fn assemble(overrides: &str) -> Result<Archive> {
    let mut loaded = Archive::default();
    loaded.apply(SHIPPED)?;
    loaded.apply(overrides)?;
    Ok(loaded)
}

fn archive() -> &'static Archive {
    static ARCHIVE: OnceLock<Archive> = OnceLock::new();
    ARCHIVE.get_or_init(|| {
        let overrides =
            std::fs::read_to_string(&crate::meta::archive_paths().format).unwrap_or_default();
        assemble(&overrides).expect("格式档案装配")
    })
}

/// 取格式的线规格（魔数 / 版本 / 上限 / 对齐 / 成员命名 / 精度码位表）。
pub(crate) fn spec(kind: FormatKind) -> &'static Spec {
    archive().specs.get(&kind).expect("随仓档案登记全部格式")
}

/// 取跨格式限额。
pub(crate) fn limits() -> &'static Limits {
    &archive().limits
}
