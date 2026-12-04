//! 线格式规格档案：`.cargo/format.toml` 是数据，本模块是装配器，适配器只留算法。
//!
//! 随仓档案编译期嵌入为内置层，运行期档案（路径经 `meta::ArchivePaths::format`）按键合并覆盖，
//! 合并后只走一条解析 / 校验路径。未知键、未知格式名、拓扑分类与代码不符、非法数值均在装载期报错。

use super::wire::{bad, DTypeTable, Layout};
use crate::std::error::Result;
use crate::std::toml::{self, extract, extract_array, extract_or, table_array, Table, Value};
use crate::weight::{CodecCategory, FormatKind, REGISTRY};
use std::collections::HashMap;
use std::sync::OnceLock;

/// 随仓档案编译期嵌入：运行期档案缺失时的内置层。
const SHIPPED: &str = include_str!("../../.cargo/format.toml");

const ARCHIVE_KEYS: &[&str] = &["meta", "limits", "formats"];
const LIMIT_KEYS: &[&str] = &["max_prealloc", "max_rank"];
const SPEC_KEYS: &[&str] = &[
    "name",
    "category",
    "magic",
    "version",
    "legacy_versions",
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

/// 跨格式共用限额。
#[derive(Default)]
pub(crate) struct Limits {
    /// 按声明数量预分配的上限：谎报超规模时先拒绝 / 分批增长。
    pub(crate) max_prealloc: usize,
    /// 形状秩上限。
    pub(crate) max_rank: usize,
}

/// 一种线格式的规格；全部字段来自档案，缺键取零值。
#[derive(Default)]
pub(crate) struct Spec {
    /// 文件头魔数；空表示靠头结构识别。
    pub(crate) magic: Vec<u8>,
    /// 写出线版本。
    pub(crate) version: u32,
    /// 读取侧仍兼容的旧线版本清单；未列出的未来 / 过期版本 fail-closed。
    pub(crate) legacy_versions: Vec<u32>,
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
}

/// 装配好的档案：限额 + 每种格式一份规格。
#[derive(Default)]
pub(super) struct Archive {
    pub(super) limits: Limits,
    pub(super) specs: HashMap<FormatKind, Spec>,
}

/// 浅合并：覆盖层按键替换内置层取值（`dtypes` 等子表整表替换）。
fn merge(base: &Table, over: &Table) -> Table {
    let mut out = base.clone();
    for (key, value) in over {
        out.insert(key.clone(), value.clone());
    }
    out
}

/// 魔数字面量 → 字节：按码位书写（`\u0093` 即字节 `0x93`），不做 UTF-8 编码。
fn magic_bytes(text: &str, label: &str) -> Result<Vec<u8>> {
    text.chars()
        .map(|ch| {
            u8::try_from(ch as u32)
                .map_err(|_| bad!("format archive: {label} magic char '{ch}' exceeds one byte"))
        })
        .collect()
}

/// 格式名 → 族；未登记的名字在装载期拒绝。
fn kind_of(name: &str) -> Result<FormatKind> {
    REGISTRY
        .iter()
        .map(|descriptor| descriptor.kind)
        .find(|kind| kind.short_name() == name)
        .ok_or_else(|| bad!("format archive: unknown format '{name}'"))
}

/// 单条 `[[formats]]` → 规格：键白名单、拓扑分类与数值不变量在此校验。
fn spec_of(kind: FormatKind, entry: &Table) -> Result<Spec> {
    toml::reject_unknown(entry, SPEC_KEYS, "format spec")?;
    let label = kind.short_name();
    let category = extract_or(entry, "category", String::new());
    let declared = match category.as_str() {
        "" => kind.category(),
        "flat" => CodecCategory::Flat,
        "archive" => CodecCategory::Archive,
        other => return Err(bad!("format archive: {label} unknown category '{other}'")),
    };
    if declared != kind.category() {
        return Err(bad!(
            "format archive: {label} category '{category}' mismatches codec"
        ));
    }
    let alignment = extract_or(entry, "alignment", 0);
    if entry.contains_key("alignment") && alignment == 0 {
        return Err(bad!("format archive: {label} alignment must be positive"));
    }
    let checksum = extract::<String>(entry, "checksum");
    if let Some(algo) = checksum.as_deref().filter(|algo| *algo != "fnv1a32") {
        return Err(bad!("unsupported: format archive checksum algo '{algo}'"));
    }
    let dtypes = match extract::<&Table>(entry, "dtypes") {
        Some(table) => DTypeTable::load(label, table)?,
        None => DTypeTable::default(),
    };
    Ok(Spec {
        magic: magic_bytes(&extract_or(entry, "magic", String::new()), label)?,
        version: extract_or(entry, "version", 0),
        legacy_versions: extract_array::<u32>(entry, "legacy_versions"),
        header_cap: extract_or(entry, "header_cap", 0),
        alignment,
        entries_aligned: extract_or(entry, "entries_aligned", false),
        checksum,
        alignment_key: extract(entry, "alignment_key"),
        index_member: extract_or(entry, "index_member", String::new()),
        member_prefix: extract_or(entry, "member_prefix", String::new()),
        member_suffix: extract_or(entry, "member_suffix", String::new()),
        dtypes,
    })
}

/// 内置层 + 覆盖层装配；覆盖层为空即随仓行为。
pub(super) fn assemble(overrides: &str) -> Result<Archive> {
    let shipped = toml::parse(SHIPPED)?;
    let over = toml::parse(overrides)?;
    toml::reject_unknown(&over, ARCHIVE_KEYS, "format archive")?;
    crate::meta::validate_meta(extract::<&Table>(&over, "meta"), "format archive")?;

    let empty = Table::new();
    let limits = merge(
        extract_or(&shipped, "limits", &empty),
        extract_or(&over, "limits", &empty),
    );
    toml::reject_unknown(&limits, LIMIT_KEYS, "format limits")?;
    let limits = Limits {
        max_prealloc: extract_or(&limits, "max_prealloc", 0),
        max_rank: extract_or(&limits, "max_rank", 0),
    };

    let patches = table_array(&over, "formats");
    let mut specs = HashMap::new();
    for entry in table_array(&shipped, "formats") {
        let name = toml::required_str(entry, "name", "format spec")?;
        let kind = kind_of(&name)?;
        let patch = patches
            .iter()
            .find(|item| item.get("name").and_then(Value::as_str) == Some(name.as_str()));
        let merged = patch.map_or_else(|| entry.clone(), |item| merge(entry, item));
        specs.insert(kind, spec_of(kind, &merged)?);
    }
    for item in patches {
        kind_of(&toml::required_str(item, "name", "format spec")?)?;
    }
    Ok(Archive { limits, specs })
}

/// 静态档案缓存。
///
/// 不变量边界（Q1 expect 例外，与 `device::registry::shipped_kernel_archive` 同口径）：
/// 内置层 [`SHIPPED`] 经 `include_str!` 编译期嵌入，五变体 ↔ 五条登记一一对应（见
/// [`spec`] 注释与 `format_archive_shipped_declares_every_format` 对拍），其装配是构建期
/// 不变量；运行期覆写档当前无生产写入消费点（`Cargo.toml` 默认随仓路径，CLI/engine/api
/// 不写外部 format 覆写档），文件缺失时 `read_to_string` 落空档，装配回到内置不变量。
/// 可恢复的解析 / 校验错误已在 [`assemble`] 的 `Result` 层上报，非法覆写档对拍直连
/// `assemble`（不经本静态缓存）。此处置信仅在部署期内置档案损坏时触发；一旦生产出现
/// 外部覆写消费点，须把本缓存改 `OnceLock<Result<Archive, FrameError>>` 并沿格式主干上推。
fn archive() -> &'static Archive {
    static ARCHIVE: OnceLock<Archive> = OnceLock::new();
    ARCHIVE.get_or_init(|| {
        let overrides =
            std::fs::read_to_string(&crate::meta::archive_paths().format).unwrap_or_default();
        // 不变量闸门：内置档装配破裂属部署期档案损坏，非运行期可恢复输入。
        assemble(&overrides).expect("格式档案装配")
    })
}

/// 取格式的线规格（魔数 / 版本 / 上限 / 对齐 / 成员命名 / 精度码位表）。
pub(crate) fn spec(kind: FormatKind) -> &'static Spec {
    // 不变量：`SHIPPED` 五条格式与 `FormatKind` 五变体一一对应，`assemble` 遍历内置档按 `kind_of` 登记，键集合 ⊇ 入参 kind。
    archive().specs.get(&kind).expect("随仓档案登记全部格式")
}

/// 取跨格式限额。
pub(crate) fn limits() -> &'static Limits {
    &archive().limits
}
