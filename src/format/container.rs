//! 多成员容器格式族：ZIP STORED 核心 + 两个成员适配器。
//!
//! | 段落 | 职责 | 线格式 | |---|---|---| | ZIP 核心 | [`Archive`]（中央目录 / ZIP64 / STORED
//! 校验、成员定位）、[`build_stored`]（装配） | zip | | [`PickleContainer`] | 索引成员（经内联栈机重建张量描述）引用存储成员：每个张量独占一个
//! `data/<key>` | torch 检查点 | | [`ArrayContainer`] | 自描述数组成员：每个 `.npy` 成员即一条权重；单条目退化为裸 `.npy`，多条目落
//! `.npz` | numpy |
//!
//! 核心只懂容器几何（条目名 / 区间 / 装配），成员如何描述张量由两个适配器各自承担。

use super::wire::bad;
use crate::dtype::DType;
use crate::format::wire::{
    byte_extent, check_rank, le_u16, le_u32, le_u64, materialize, payload, plan, Body, DTypeTable,
    Record,
};
use crate::format::{limits, spec, WeightCodec};
use crate::std::compress::Crc32;
use crate::std::error::{FrameError, Result};
use crate::std::json::{parse, Json};
use crate::weight::{FormatKind, WeightBag};

// ── ZIP STORED 核心 ─────────────────────────────────────────────────────────────

const EOCD_SIG: u32 = 0x0605_4B50;
const CD_SIG: u32 = 0x0201_4B50;
const LOCAL_SIG: u32 = 0x0403_4B50;
const ZIP64_SIG: u32 = 0x0606_4B50;
const LOCATOR_SIG: u32 = 0x0706_4B50;
/// extra 字段里 ZIP64 的 header id。
const ZIP64_EXTRA_ID: u16 = 0x0001;
const STORED: u16 = 0;
const WIDE_SENTINEL: u32 = u32::MAX;
const DISK_SENTINEL: u16 = u16::MAX;

/// 一条中央目录条目：条目名、压缩方法、数据区间。
#[derive(Debug, Clone)]
pub(crate) struct ArchiveEntry {
    name: String,
    method: u16,
    start: usize,
    len: usize,
}

impl ArchiveEntry {
    #[must_use]
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// 成员数据在整份字节流中的绝对起点（零拷贝切片用）。
    #[must_use]
    pub(crate) fn start(&self) -> usize {
        self.start
    }
}

/// 已解析的 ZIP 目录，持有来源字节借用。
#[derive(Debug)]
pub(crate) struct Archive<'a> {
    bytes: &'a [u8],
    entries: Vec<ArchiveEntry>,
}

impl<'a> Archive<'a> {
    /// 解析中央目录；条目数谎报超规模先拒绝，不换一次巨额分配。
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self> {
        let (cd_offset, total) = directory(bytes)?;
        if total > bytes.len() / 47 {
            return Err(bad!("zip: entry count exceeds body"));
        }
        let mut entries = Vec::with_capacity(total.min(limits().max_prealloc));
        let mut at = cd_offset;
        for _ in 0..total {
            let (entry, next) = entry(bytes, at)?;
            entries.push(entry);
            at = next;
        }
        Ok(Self { bytes, entries })
    }

    /// 条目目录，按中央目录书写顺序。
    #[must_use]
    pub(crate) fn entries(&self) -> &[ArchiveEntry] {
        &self.entries
    }

    /// 按谓词取首个命中成员的原样字节；压缩条目归 `unsupported`，区间越界归 `Format`。
    pub(crate) fn data_where(
        &self,
        what: &str,
        matches: impl Fn(&ArchiveEntry) -> bool,
    ) -> Result<&'a [u8]> {
        self.data(self.entry_where(what, matches)?)
    }

    /// 按谓词取首个命中条目；需要成员绝对起点做零拷贝切片时用。
    pub(crate) fn entry_where(
        &self,
        what: &str,
        matches: impl Fn(&ArchiveEntry) -> bool,
    ) -> Result<&ArchiveEntry> {
        self.entries
            .iter()
            .find(|e| matches(e))
            .ok_or_else(|| FrameError::NotFound(format!("zip: entry {what}")))
    }

    /// 按目录条目取数据区间；压缩条目归 `unsupported`，区间越界归 `Format`。
    pub(crate) fn data(&self, entry: &ArchiveEntry) -> Result<&'a [u8]> {
        if entry.method != STORED {
            return Err(bad!(
                "unsupported: zip: compressed entry '{}' (method {})",
                entry.name,
                entry.method
            ));
        }
        self.bytes
            .get(entry.start..entry.start + entry.len)
            .ok_or_else(|| bad!("zip: range '{}' truncated", entry.name))
    }
}

/// 中央目录起点与条目总数：EOCD 偏移或条目数被哨兵截断时走 ZIP64 回退。
fn directory(bytes: &[u8]) -> Result<(usize, usize)> {
    let eocd = locate_eocd(bytes)?;
    reject_multi_disk(
        le_u16(bytes, eocd + 4, "zip u16")?,
        le_u16(bytes, eocd + 6, "zip u16")?,
    )?;
    let total = le_u16(bytes, eocd + 10, "zip u16")?;
    let cd_offset = le_u32(bytes, eocd + 16, "zip u32")?;
    if cd_offset == WIDE_SENTINEL || total == u16::MAX {
        return zip64_directory(bytes, eocd);
    }
    Ok((narrow(u64::from(cd_offset))?, usize::from(total)))
}

/// 单卷读端：盘号非 0 的多卷归档显式拒绝，不跨盘拼中央目录。
fn reject_multi_disk(disk: u16, cd_disk: u16) -> Result<()> {
    if disk == 0 && cd_disk == 0 {
        Ok(())
    } else {
        Err(FrameError::Format(
            "unsupported: zip multi-disk archive".into(),
        ))
    }
}

/// ZIP64 回退：定位器在 EOCD 前 20 字节，定位器 +8 指向 64 位 EOCD 记录； 条目数在记录 +32，中央目录偏移在 +48。
fn zip64_directory(bytes: &[u8], eocd: usize) -> Result<(usize, usize)> {
    let locator = eocd
        .checked_sub(20)
        .ok_or_else(|| bad!("zip: zip64 locator short"))?;
    if le_u32(bytes, locator, "zip u32")? != LOCATOR_SIG {
        return Err(FrameError::Format(
            "zip: zip64 locator signature mismatch".into(),
        ));
    }
    let z64 = narrow(le_u64(bytes, locator + 8, "zip u64")?)?;
    if le_u32(bytes, z64, "zip u32")? != ZIP64_SIG {
        return Err(FrameError::Format(
            "zip: zip64 eocd signature mismatch".into(),
        ));
    }
    reject_multi_disk(
        le_u32(bytes, z64 + 16, "zip u32")? as u16,
        le_u32(bytes, z64 + 20, "zip u32")? as u16,
    )?;
    Ok((
        narrow(le_u64(bytes, z64 + 48, "zip u64")?)?,
        narrow(le_u64(bytes, z64 + 32, "zip u64")?)?,
    ))
}

fn narrow(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| bad!("zip: wide value overflow"))
}

/// 一条中央目录记录：名字、方法、数据区间与下一条记录起点。
fn entry(bytes: &[u8], at: usize) -> Result<(ArchiveEntry, usize)> {
    let fixed = bytes
        .get(at..at + 46)
        .ok_or_else(|| bad!("zip: central record truncated"))?;
    if le_u32(fixed, 0, "zip u32")? != CD_SIG {
        return Err(bad!("zip: central signature mismatch"));
    }
    let method = le_u16(fixed, 10, "zip u16")?;
    let name_len = usize::from(le_u16(fixed, 28, "zip u16")?);
    let extra_len = usize::from(le_u16(fixed, 30, "zip u16")?);
    let comment_len = usize::from(le_u16(fixed, 32, "zip u16")?);

    let name_start = at + 46;
    let name = String::from_utf8(
        bytes
            .get(name_start..name_start + name_len)
            .ok_or_else(|| bad!("zip: name truncated"))?
            .to_vec(),
    )
    .map_err(|_| bad!("zip: name not utf-8"))?;

    let extra_start = name_start + name_len;
    let extra = (extra_start, extra_len);
    let (csize, local, disk) = wide_fields(bytes, at, extra)?;
    reject_multi_disk(disk, disk)?;
    let local = narrow(local)?;
    let start = local_start(bytes, local)?;
    let len = narrow(csize)?;
    if start.checked_add(len).is_none_or(|stop| stop > bytes.len()) {
        return Err(bad!("zip: range '{}' out of bounds", name));
    }
    let next = at
        .checked_add(46 + name_len + extra_len + comment_len)
        .ok_or_else(|| bad!("zip: cd offset overflow"))?;
    Ok((
        ArchiveEntry {
            name,
            method,
            start,
            len,
        },
        next,
    ))
}

/// 数据区间（压缩长、本地头偏移）：32 位真值；哨兵字段按 APPNOTE 固定顺序（原长槽 0、 压缩长槽 1、本地偏移槽 2）回退到 ZIP64 extra 槽位。
/// 目录槽位 → `(未压缩, 压缩, 起始盘)`：0xFFFFFFFF / 0xFFFF 哨兵转 ZIP64 槽位。
fn wide_fields(bytes: &[u8], at: usize, extra: (usize, usize)) -> Result<(u64, u64, u16)> {
    let mut wide = [0u64; 4];
    for (idx, offset) in [(0usize, 24usize), (1, 20), (2, 42)] {
        let narrow = le_u32(bytes, at + offset, "zip u32")?;
        wide[idx] = if narrow != WIDE_SENTINEL {
            u64::from(narrow)
        } else {
            zip64_extra(bytes, extra, idx)?
        };
    }
    let disk = le_u16(bytes, at + 34, "zip u16")?;
    wide[3] = if disk != DISK_SENTINEL {
        u64::from(disk)
    } else {
        zip64_extra(bytes, extra, 3)?
    };
    let disk = u16::try_from(wide[3]).map_err(|_| bad!("zip: disk number overflow"))?;
    Ok((wide[1], wide[2], disk))
}

fn zip64_extra(bytes: &[u8], extra: (usize, usize), field: usize) -> Result<u64> {
    let (extra_start, extra_len) = extra;
    let stop = extra_start.saturating_add(extra_len);
    let mut at = extra_start;
    while at.checked_add(4).is_some_and(|end| end <= stop) {
        let id = le_u16(bytes, at, "zip u16")?;
        let size = usize::from(le_u16(bytes, at + 2, "zip u16")?);
        let body = at + 4;
        if id == ZIP64_EXTRA_ID {
            return slot_value(bytes, body, size, field);
        }
        at = body.saturating_add(size);
    }
    Err(bad!("zip: zip64 extra missing"))
}

/// 第 `field` 个 8 字节真值：声明长度装不下该槽位显式失败，截断不许读成 0。
fn slot_value(bytes: &[u8], body: usize, size: usize, field: usize) -> Result<u64> {
    let end = field
        .checked_add(1)
        .and_then(|slots| slots.checked_mul(8))
        .ok_or_else(|| bad!("zip: zip64 slot overflow"))?;
    if end > size {
        return Err(bad!("zip: zip64 slot {field} truncated"));
    }
    le_u64(bytes, body + end - 8, "zip u64")
}

/// 本地头起点：签名对得上，30 字节固定段 + 名字 + extra 之后就是数据。
fn local_start(bytes: &[u8], local: usize) -> Result<usize> {
    if le_u32(bytes, local, "zip u32")? != LOCAL_SIG {
        return Err(bad!("zip: local signature mismatch"));
    }
    let name_len = usize::from(le_u16(bytes, local + 26, "zip u16")?);
    let extra_len = usize::from(le_u16(bytes, local + 28, "zip u16")?);
    local
        .checked_add(30 + name_len + extra_len)
        .ok_or_else(|| bad!("zip: local offset overflow"))
}

/// EOCD 在文件尾部 22 + 65535 字节窗口内反向查找；窗口外一律拒。
fn locate_eocd(bytes: &[u8]) -> Result<usize> {
    let from = bytes.len().saturating_sub(22 + 65535);
    let mut at = bytes.len().saturating_sub(4);
    loop {
        if le_u32(bytes, at, "zip u32")? == EOCD_SIG {
            return Ok(at);
        }
        if at == from {
            break;
        }
        at -= 1;
    }
    Err(bad!("zip: EOCD missing"))
}

/// 装配窄 ZIP STORED 归档（写出路径；读取侧解析见 [`Archive`]），直接追加进 `out`。
/// 条目计数与尺寸走 32 位窄字段；CRC-32 复用仓内 `std::compress::crc32`，与标准解压工具互通。
pub(crate) fn build_stored(out: &mut Vec<u8>, entries: &[(&str, &[&[u8]])]) {
    let base = out.len();
    let mut central = Vec::new();
    for (name, parts) in entries {
        let name_bytes = name.as_bytes();
        let len: usize = parts.iter().map(|part| part.len()).sum();
        let mut hasher = Crc32::new();
        for part in *parts {
            hasher.update(part);
        }
        let crc = hasher.finish();
        let local_offset = (out.len() - base) as u32;
        let mut local = [0u8; 30];
        local[0..4].copy_from_slice(&LOCAL_SIG.to_le_bytes());
        local[4..6].copy_from_slice(&20u16.to_le_bytes());
        local[8..10].copy_from_slice(&STORED.to_le_bytes());
        local[14..18].copy_from_slice(&crc.to_le_bytes());
        local[18..22].copy_from_slice(&(len as u32).to_le_bytes());
        local[22..26].copy_from_slice(&(len as u32).to_le_bytes());
        local[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&local);
        out.extend_from_slice(name_bytes);
        for part in *parts {
            out.extend_from_slice(part);
        }

        let mut cd = [0u8; 46];
        cd[0..4].copy_from_slice(&CD_SIG.to_le_bytes());
        cd[4..6].copy_from_slice(&20u16.to_le_bytes());
        cd[6..8].copy_from_slice(&20u16.to_le_bytes());
        cd[16..20].copy_from_slice(&crc.to_le_bytes());
        cd[20..24].copy_from_slice(&(len as u32).to_le_bytes());
        cd[24..28].copy_from_slice(&(len as u32).to_le_bytes());
        cd[28..30].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd[42..46].copy_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(&cd);
        central.extend_from_slice(name_bytes);
    }
    let cd_start = (out.len() - base) as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);
    let mut eocd = [0u8; 22];
    eocd[0..4].copy_from_slice(&EOCD_SIG.to_le_bytes());
    eocd[10..12].copy_from_slice(&(entries.len() as u16).to_le_bytes());
    eocd[12..16].copy_from_slice(&cd_size.to_le_bytes());
    eocd[16..20].copy_from_slice(&cd_start.to_le_bytes());
    out.extend_from_slice(&eocd);
}

// ── 索引成员 + 存储成员（torch 检查点）────────────────────────────────────────

/// pickle 索引容器：每个张量独占一个存储成员，索引集中在档案声明的索引成员。
pub(crate) struct PickleContainer;

impl WeightCodec for PickleContainer {
    fn kind(&self) -> FormatKind {
        FormatKind::Torch
    }

    fn read_body(&self, body: &Body<'_>) -> Result<WeightBag> {
        let archive = Archive::parse(body.bytes())?;
        let declared = spec(FormatKind::Torch);
        let index_name = declared.index_member.as_str();
        let tensors =
            stackvm::rebuild(archive.data_where(index_name, |e| e.name.ends_with(index_name))?)?;
        if tensors.is_empty() {
            return Err(bad!("torch: no rebuilt tensor"));
        }
        let mut bag = WeightBag::new(FormatKind::Torch);
        for tensor in tensors {
            // 不同写出方对存储成员是否带归档根前缀不一致，两种都接受。
            let member = format!("{}{}", declared.member_prefix, tensor.storage_key);
            let rooted = format!("/{member}");
            let entry = archive.entry_where(&member, |e| e.name == member || e.name == rooted)?;
            let record = Record::at(tensor.name, tensor.dtype, tensor.shape, tensor.offset)?;
            // 区间先按成员长度校验（不能越进相邻成员），再按绝对起点装配。
            payload(archive.data(entry)?, &record)?;
            materialize(&mut bag, record, body, entry.start())?;
        }
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let planned = plan(bag)?;
        if planned.is_empty() {
            return Err(bad!("torch: empty checkpoint"));
        }
        let keys: Vec<String> = (0..planned.len()).map(|idx| idx.to_string()).collect();
        let entries: Vec<stackvm::PickleEntry<'_>> = planned
            .iter()
            .zip(&keys)
            .map(|(item, key)| stackvm::PickleEntry {
                name: item.name,
                dtype: item.dtype,
                shape: &item.shape,
                storage_key: key,
            })
            .collect();
        let index = stackvm::write(&entries)?;
        let declared = spec(FormatKind::Torch);
        let prefix = &declared.member_prefix;
        let names: Vec<String> = keys.iter().map(|key| format!("{prefix}{key}")).collect();
        let index_parts: [&[u8]; 1] = [&index];
        let bodies: Vec<[&[u8]; 1]> = planned.iter().map(|item| [item.bytes]).collect();
        let mut members: Vec<(&str, &[&[u8]])> = Vec::with_capacity(planned.len() + 1);
        members.push((declared.index_member.as_str(), &index_parts));
        members.extend(
            names
                .iter()
                .map(String::as_str)
                .zip(bodies.iter().map(|body| body.as_slice())),
        );
        build_stored(out, &members);
        Ok(())
    }
}

// ── 自描述数组成员（numpy）────────────────────────────────────────────────────

/// 档案声明的数组成员头魔数。
fn array_magic() -> &'static [u8] {
    &spec(FormatKind::Numpy).magic
}

/// 档案声明的精度 ↔ npy typestring 后缀表；端序前缀由 [`descr_of`] / [`dtype_of`] 处理。
fn typestrings() -> &'static DTypeTable {
    &spec(FormatKind::Numpy).dtypes
}

/// 数组成员容器：`.npy` 单数组或 `.npz` 多成员。
pub(crate) struct ArrayContainer;

impl WeightCodec for ArrayContainer {
    fn kind(&self) -> FormatKind {
        FormatKind::Numpy
    }

    fn read_body(&self, body: &Body<'_>) -> Result<WeightBag> {
        let bytes = body.bytes();
        let mut bag = WeightBag::new(FormatKind::Numpy);
        if bytes.starts_with(array_magic()) {
            let record = parse_member(bytes)?;
            materialize(&mut bag, record.with_name("array"), body, 0)?;
            return Ok(bag);
        }
        let archive = Archive::parse(bytes)?;
        let suffix = &spec(FormatKind::Numpy).member_suffix;
        let mut members = 0usize;
        for entry in archive.entries() {
            let Some(stem) = entry.name().strip_suffix(suffix) else {
                continue;
            };
            members += 1;
            if members > limits().max_prealloc {
                return Err(bad!("numpy: npz member count"));
            }
            let record = parse_member(archive.data(entry)?)?;
            // 成员名去后缀、`/` 转 `.`。
            materialize(
                &mut bag,
                record.with_name(stem.replace('/', ".")),
                body,
                entry.start(),
            )?;
        }
        if members == 0 {
            return Err(bad!("numpy: npz has no .npy member"));
        }
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let planned = plan(bag)?;
        if planned.is_empty() {
            return Err(bad!("numpy: empty archive"));
        }
        let headers: Vec<Vec<u8>> = planned
            .iter()
            .map(|item| member_header(item.dtype, &item.shape, item.bytes.len()))
            .collect::<Result<_>>()?;
        if let [single] = headers.as_slice() {
            out.extend_from_slice(single);
            out.extend_from_slice(planned[0].bytes);
            return Ok(());
        }
        let suffix = &spec(FormatKind::Numpy).member_suffix;
        let names: Vec<String> = planned
            .iter()
            .map(|item| format!("{}{suffix}", item.name))
            .collect();
        let bodies: Vec<[&[u8]; 2]> = headers
            .iter()
            .zip(&planned)
            .map(|(header, item)| [header.as_slice(), item.bytes])
            .collect();
        let entries: Vec<(&str, &[&[u8]])> = names
            .iter()
            .map(String::as_str)
            .zip(bodies.iter().map(|body| body.as_slice()))
            .collect();
        build_stored(out, &entries);
        Ok(())
    }
}

/// 元素类型 → npy typestring；布尔无端序族直接 `?1`，数值 / 浮点补小端前缀 `<`。
fn descr_of(dtype: DType) -> Result<String> {
    let suffix = typestrings().encode(dtype)?;
    Ok(if suffix.starts_with('?') {
        suffix.to_string()
    } else {
        format!("<{suffix}")
    })
}

/// npy typestring → 元素类型；`<` / `|` 接受，`>` 大端与清单外类型拒绝。
fn dtype_of(typestring: &str) -> Result<DType> {
    let rest = match typestring.bytes().next() {
        Some(b'>') => {
            return Err(bad!("unsupported: npy big-endian '{typestring}'"));
        }
        Some(b'<' | b'|') => &typestring[1..],
        Some(_) => typestring,
        None => return Err(bad!("npy: empty descr")),
    };
    typestrings().decode(rest)
}

/// 装配单个 `.npy` 成员：v1.0 头字典按 64 字节边界空格补齐并以换行收尾。
fn member_header(dtype: DType, shape: &[usize], data_len: usize) -> Result<Vec<u8>> {
    check_rank(shape.len())?;
    let expected = byte_extent(dtype, shape)?;
    if data_len != expected {
        return Err(bad!("npy: data length {data_len} != {expected}"));
    }
    let dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': ({dims}), }}",
        descr_of(dtype)?
    );
    // 头字典补空格到 64B 对齐（含尾换行），一次算出补白量。
    header.push_str(&" ".repeat((64 - (11 + header.len()) % 64) % 64));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(array_magic());
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    Ok(out)
}

/// 解析单个 `.npy` 成员：`[magic][major u8][minor u8][头长 u16|u32][头字典][原始数据]`。
/// 版本、字段、元素类型与数据段长度全部校验；返回未命名记录与成员字节借用。
fn parse_member(bytes: &[u8]) -> Result<Record> {
    let head = bytes
        .get(0..8)
        .ok_or_else(|| bad!("npy: magic truncated"))?;
    if !head.starts_with(array_magic()) {
        return Err(bad!("npy: magic mismatch"));
    }
    let (header_start, header_len) = match head[6] {
        1 => (10usize, usize::from(le_u16(bytes, 8, "npy u16")?)),
        2 | 3 => (
            12usize,
            usize::try_from(le_u32(bytes, 8, "npy u32")?)
                .map_err(|_| bad!("npy: header length"))?,
        ),
        major => {
            return Err(bad!("unsupported: npy version {major}"));
        }
    };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| bad!("npy: header overflow"))?;
    let header = std::str::from_utf8(
        bytes
            .get(header_start..header_end)
            .ok_or_else(|| bad!("npy: header truncated"))?,
    )
    .map_err(|_| bad!("npy: header not utf-8"))?;

    let (dtype, shape) = header_fields(header)?;
    let record = Record::at("", dtype, shape, header_end)?;
    if bytes.get(record.range[0]..record.range[1]).is_none() {
        return Err(bad!(
            "npy: data length {} != {}",
            bytes.len() - header_end,
            record.range[1] - header_end
        ));
    }
    Ok(record)
}

/// npy 头字典 → JSON：Python 字面量（单引号 / 元组 / 尾逗号 / True / False）规范化后 复用仓内 JSON 解析器，不再自写字段扫描与引号配对。
fn header_json(header: &str) -> Result<Json> {
    let mut text = String::with_capacity(header.len());
    let mut pending_comma = false;
    for ch in header.trim().chars() {
        if pending_comma && !ch.is_whitespace() {
            if !matches!(ch, '}' | ']') {
                text.push(',');
            }
            pending_comma = false;
        }
        match ch {
            '\'' => text.push('"'),
            '(' => text.push('['),
            ')' => text.push(']'),
            ',' => pending_comma = true,
            _ => text.push(ch),
        }
    }
    let text = text.replace("True", "true").replace("False", "false");
    parse(&text).map_err(|_| bad!("npy: header dict malformed"))
}

/// 头字典 → `(精度, 形状)`：字段缺失 / 类型不符 / 秩超限均归格式错误。
fn header_fields(header: &str) -> Result<(DType, Vec<usize>)> {
    let dict = header_json(header)?;
    let missing = |key: &str| bad!("npy: field '{key}' missing");
    match dict.get("fortran_order") {
        Some(Json::Bool(false)) => {}
        Some(Json::Bool(true)) => {
            return Err(bad!("unsupported: npy Fortran order"));
        }
        _ => return Err(missing("fortran_order")),
    }
    let shape: Vec<usize> = dict
        .get("shape")
        .and_then(Json::as_arr)
        .ok_or_else(|| missing("shape"))?
        .iter()
        .map(Json::as_usize)
        .collect::<Option<_>>()
        .ok_or_else(|| missing("shape"))?;
    check_rank(shape.len())?;
    let dtype = dtype_of(
        dict.get("descr")
            .and_then(Json::as_str)
            .ok_or_else(|| missing("descr"))?,
    )?;
    Ok((dtype, shape))
}

// ── 受限 pickle 栈机（索引成员解释 / 装配）────────────────────────────────────

mod stackvm {
    //! 受限 pickle 栈机：解释 torch 检查点的 `data.pkl` 索引成员，只重建 `_rebuild_tensor_v2` 张量与 `OrderedDict`
    //! 容器；opcode 表即能力清单，未知 opcode / 可调用对象 / 存储类显式拒绝， 不执行任意代码、不猜结果。写出按同一受限线序装配索引成员。
    //!
    //! 结构损坏 / 越界 / 栈下溢归 [`FrameError::Format`]；能力清单外的 opcode 与全局归 `unsupported:` 前缀的
    //! [`FrameError::Format`]，存储类经精度对照表归格式标签错误。 本模块只懂 pickle 流，不懂容器几何：成员定位由
    //! [`crate::format::container`] 承担。

    use super::bad;
    use crate::dtype::DType;
    use crate::format::wire::{check_rank, shape_product, Cursor, DTypeTable};
    use crate::std::error::{FrameError, Result};

    /// 栈上中间值：容器、全局句柄、持久化存储与重建占位。
    #[derive(Clone)]
    enum Value {
        Str(String),
        Int(i64),
        Scalar,
        Tuple(Vec<Value>),
        List(Vec<Value>),
        Dict(Vec<(Value, Value)>),
        Global { module: String, name: String },
        Storage { key: String, dtype: DType },
        Tensor,
        Marker,
    }

    /// 一条重建出的张量描述：名字、元素类型、形状、存储键与存储内字节区间。
    #[derive(Clone, Debug)]
    pub(crate) struct Rebuilt {
        pub(crate) name: String,
        pub(crate) dtype: DType,
        pub(crate) shape: Vec<usize>,
        pub(crate) storage_key: String,
        /// 存储成员内的元素偏移；字节长度由精度与形状推出。
        pub(crate) offset: usize,
    }

    /// 写出侧一条张量描述（借用计划项）：名字、元素类型、形状与存储键。
    pub(crate) struct PickleEntry<'a> {
        pub(crate) name: &'a str,
        pub(crate) dtype: DType,
        pub(crate) shape: &'a [usize],
        pub(crate) storage_key: &'a str,
    }

    /// 档案声明的 storage 类名 ↔ 精度表；清单外精度两侧均显式拒绝。
    fn storage_classes() -> &'static DTypeTable {
        &crate::format::spec(crate::weight::FormatKind::Torch).dtypes
    }

    /// 跑完一条 pickle 流，返回重建出的张量描述。
    pub(crate) fn rebuild(pkl: &[u8]) -> Result<Vec<Rebuilt>> {
        Vm::run(pkl)
    }

    struct Vm<'a> {
        stack: Vec<Value>,
        memo: Vec<Value>,
        cursor: Cursor<'a>,
        rebuilt: Vec<Rebuilt>,
    }

    type Handler = fn(&mut Vm<'_>, u8) -> Result<()>;

    /// opcode → 处理器；未列出的码位即能力清单外，分派时归 `unsupported`。 `N`（None）与容器空壳只入栈占位；`POP` / `POP_MARK`
    /// 按语义丢弃栈顶。
    fn handler(op: u8) -> Option<Handler> {
        Some(match op {
            b'\x80' | b'\x95' | b'G' => opaque,
            b'(' | b'}' | b']' | b')' | b'N' => placeholder,
            b'\x88' => discard,
            b'\x89' => discard_to_marker,
            b'\x81' => newobj,
            b'X' | b'\x8c' => string,
            b'c' | b'\x93' => global,
            b'K' | b'M' | b'J' | b'\x8a' | b'\x8b' => integer,
            b't' | b'\x85' | b'\x86' | b'\x87' => tuple,
            b'q' | b'r' | b'\x94' | b'h' | b'j' => memo_op,
            b'Q' => persistent_load,
            b'R' => reduce,
            b'u' | b's' => set_item,
            b'a' | b'e' => append,
            b'b' => discard,
            _ => return None,
        })
    }

    impl<'a> Vm<'a> {
        fn run(pkl: &'a [u8]) -> Result<Vec<Rebuilt>> {
            let mut vm = Vm {
                stack: Vec::new(),
                memo: Vec::new(),
                cursor: Cursor::le(pkl, "pickle"),
                rebuilt: Vec::new(),
            };
            vm.execute()?;
            Ok(vm.rebuilt)
        }

        fn execute(&mut self) -> Result<()> {
            loop {
                let op = self.cursor.u8()?;
                if op == b'.' {
                    return Ok(());
                }
                self.dispatch(op)?;
            }
        }

        fn dispatch(&mut self, op: u8) -> Result<()> {
            let handler =
                handler(op).ok_or_else(|| bad!("unsupported: pickle opcode 0x{op:02X}"))?;
            handler(self, op)
        }

        fn pops(&mut self, n: usize) -> Result<Vec<Value>> {
            let at = self
                .stack
                .len()
                .checked_sub(n)
                .ok_or_else(|| bad!("pickle: stack underflow"))?;
            Ok(self.stack.split_off(at))
        }

        fn pop(&mut self) -> Result<Value> {
            self.stack
                .pop()
                .ok_or_else(|| bad!("pickle: stack underflow"))
        }

        fn pop_until_marker(&mut self) -> Result<Vec<Value>> {
            let mut items = Vec::new();
            loop {
                match self.pop()? {
                    Value::Marker => {
                        items.reverse();
                        return Ok(items);
                    }
                    other => items.push(other),
                }
            }
        }

        /// OrderedDict 键值对回写最近一条重建张量的名字（值侧为重建占位）。
        fn rename_last(&mut self, name: &str) {
            if let Some(last) = self.rebuilt.last_mut() {
                last.name = name.to_string();
            }
        }

        fn store_memo(&mut self, idx: usize) -> Result<()> {
            let value = self
                .stack
                .last()
                .ok_or_else(|| bad!("pickle: memo empty"))?
                .clone();
            if idx > self.cursor.len() {
                return Err(bad!("pickle: memo index {idx}"));
            }
            if idx >= self.memo.len() {
                self.memo.resize(idx + 1, Value::Scalar);
            }
            self.memo[idx] = value;
            Ok(())
        }

        fn recall_memo(&mut self, idx: usize) -> Result<()> {
            let value = self
                .memo
                .get(idx)
                .ok_or_else(|| bad!("pickle: memo missing"))?
                .clone();
            self.stack.push(value);
            Ok(())
        }

        fn rebuild_tensor(&mut self, args: Value) -> Result<()> {
            let items = as_tuple(args)?;
            let mut tensor = rebuilt_of(&items)?;
            tensor.name = self.tensor_name();
            self.rebuilt.push(tensor);
            self.stack.push(Value::Tensor);
            Ok(())
        }

        fn tensor_name(&self) -> String {
            match self.stack.last() {
                Some(Value::Str(name)) => name.clone(),
                _ => self.rebuilt.len().to_string(),
            }
        }
    }

    fn opaque(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let width = match op {
            b'\x80' => 1,
            b'\x95' | b'G' => 8,
            _ => 0,
        };
        vm.cursor.take(width)?;
        if op == b'G' {
            vm.stack.push(Value::Scalar);
        }
        Ok(())
    }

    fn newobj(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        vm.pop()?;
        vm.pop()?;
        Err(FrameError::Format(
            "unsupported: pickle newobj class".into(),
        ))
    }

    fn placeholder(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let value = match op {
            b'}' => Value::Dict(Vec::new()),
            b']' => Value::List(Vec::new()),
            b'(' => Value::Marker,
            _ => Value::Scalar,
        };
        vm.stack.push(value);
        Ok(())
    }

    fn string(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let len = usize::try_from(vm.cursor.int(if op == b'X' { 4 } else { 1 }, false)?)
            .map_err(|_| bad!("pickle: string length overflow"))?;
        let text = vm.cursor.text(len)?;
        vm.stack.push(Value::Str(text));
        Ok(())
    }

    fn global(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let (module, name) = match op {
            b'c' => {
                let module = vm.cursor.line()?;
                let name = vm.cursor.line()?;
                (module, name)
            }
            _ => {
                let name = into_str(&vm.pop()?)?;
                let module = into_str(&vm.pop()?)?;
                (module, name)
            }
        };
        vm.stack.push(Value::Global { module, name });
        Ok(())
    }

    /// 定宽整数：`K` / `M` / `J` 为 1 / 2 / 4 字节（仅 `J` 有符号），`\x8a` / `\x8b` 带长度前缀。
    fn integer(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let (width, signed) = match op {
            b'K' => (1, false),
            b'M' => (2, false),
            b'J' => (4, true),
            b'\x8a' | b'\x8b' => {
                let size = if op == b'\x8b' { 4 } else { 1 };
                let width = usize::try_from(vm.cursor.int(size, false)?)
                    .map_err(|_| bad!("pickle: integer length"))?;
                (width, true)
            }
            _ => (1, false),
        };
        vm.stack.push(Value::Int(vm.cursor.int(width, signed)?));
        Ok(())
    }

    fn tuple(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let items = match op {
            b't' => vm.pop_until_marker()?,
            _ => vm.pops(usize::from(op - 0x84))?,
        };
        vm.stack.push(Value::Tuple(items));
        Ok(())
    }

    fn discard(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        vm.pop().map(drop)
    }

    fn discard_to_marker(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        vm.pop_until_marker().map(drop)
    }

    fn memo_op(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let idx =
            match op {
                b'q' | b'h' => usize::try_from(vm.cursor.int(1, false)?)
                    .map_err(|_| bad!("pickle: memo index"))?,
                b'r' | b'j' => usize::try_from(vm.cursor.int(4, false)?)
                    .map_err(|_| bad!("pickle: memo index"))?,
                _ => vm.memo.len(),
            };
        if matches!(op, b'h' | b'j') {
            vm.recall_memo(idx)
        } else {
            vm.store_memo(idx)
        }
    }

    fn persistent_load(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        let items = as_tuple(vm.pop()?)?;
        let (key, dtype) = storage_handle(&items)?;
        vm.stack.push(Value::Storage { key, dtype });
        Ok(())
    }

    fn reduce(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        let args = vm.pop()?;
        let Value::Global { module, name } = vm.pop()? else {
            return Err(bad!("pickle: reduce not a global"));
        };
        match (module.as_str(), name.as_str()) {
            ("torch._utils", "_rebuild_tensor_v2") => vm.rebuild_tensor(args),
            ("collections", "OrderedDict") => {
                vm.stack.push(Value::Dict(Vec::new()));
                Ok(())
            }
            (module, name) => Err(bad!("unsupported: pickle global {module}.{name}")),
        }
    }

    fn set_item(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let pairs = if op == b's' {
            let value = vm.pop()?;
            vec![(vm.pop()?, value)]
        } else {
            let items = vm.pop_until_marker()?;
            if !items.len().is_multiple_of(2) {
                return Err(bad!("pickle: setitems odd count"));
            }
            items
                .chunks(2)
                .map(|pair| (pair[0].clone(), pair[1].clone()))
                .collect()
        };
        for (key, value) in &pairs {
            if let (Value::Str(name), Value::Tensor) = (key, value) {
                vm.rename_last(name);
            }
        }
        match vm.stack.last_mut() {
            Some(Value::Dict(entries)) => {
                entries.extend(pairs);
                Ok(())
            }
            _ => Err(bad!("pickle: setitem on non-dict")),
        }
    }

    fn append(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let items = if op == b'a' {
            vec![vm.pop()?]
        } else {
            vm.pop_until_marker()?
        };
        match vm.stack.last_mut() {
            Some(Value::List(list)) => {
                list.extend(items);
                Ok(())
            }
            _ => Err(bad!("pickle: append on non-list")),
        }
    }

    fn as_tuple(value: Value) -> Result<Vec<Value>> {
        match value {
            Value::Tuple(items) => Ok(items),
            _ => Err(bad!("pickle: tuple expected")),
        }
    }

    fn into_str(value: &Value) -> Result<String> {
        match value {
            Value::Str(text) => Ok(text.clone()),
            _ => Err(bad!("pickle: string expected")),
        }
    }

    fn storage_handle(items: &[Value]) -> Result<(String, DType)> {
        let Some(Value::Str(tag)) = items.first() else {
            return Err(bad!("pickle: persistent id empty"));
        };
        if tag != "storage" {
            return Err(bad!("unsupported: pickle persistent tag {tag}"));
        }
        let Some(Value::Global { name: class, .. }) = items.get(1) else {
            return Err(bad!("pickle: storage class missing"));
        };
        let dtype = storage_classes()
            .dtype(class.as_str())
            .ok_or_else(|| bad!("unsupported: pickle storage dtype {class}"))?;
        let key = into_str(field(items, 2, "persistent key")?)?;
        Ok((key, dtype))
    }

    fn rebuilt_of(items: &[Value]) -> Result<Rebuilt> {
        let (key, dtype, wide) = head(items)?;
        let offset = usize::try_from(wide)
            .ok()
            .and_then(|n| n.checked_mul(dtype.scalar_bytes().max(1)))
            .ok_or_else(|| bad!("pickle: offset overflow"))?;
        let shape = layout(items)?;
        check_rank(shape.len())?;
        Ok(Rebuilt {
            name: String::new(),
            dtype,
            shape,
            storage_key: key.clone(),
            offset,
        })
    }

    fn head(items: &[Value]) -> Result<(&String, DType, i64)> {
        let Some(Value::Storage { key, dtype }) = items.first() else {
            return Err(bad!("pickle: rebuild storage missing"));
        };
        let Some(Value::Int(wide)) = items.get(1) else {
            return Err(bad!("pickle: rebuild offset missing"));
        };
        Ok((key, *dtype, *wide))
    }

    fn layout(items: &[Value]) -> Result<Vec<usize>> {
        let dims = |idx: usize, what: &str| {
            tuple_at(items, idx, what)?
                .iter()
                .map(dim)
                .collect::<Result<Vec<_>>>()
        };
        let shape = dims(2, "shape")?;
        if dims(3, "stride")? != strides(&shape)? {
            return Err(FrameError::Format(
                "unsupported: pickle non-contiguous stride".into(),
            ));
        }
        shape_product(&shape)?;
        Ok(shape)
    }

    fn field<'v>(items: &'v [Value], idx: usize, missing: &str) -> Result<&'v Value> {
        items
            .get(idx)
            .ok_or_else(|| bad!("pickle: {missing} missing"))
    }

    fn tuple_at<'v>(items: &'v [Value], idx: usize, what: &str) -> Result<&'v [Value]> {
        match field(items, idx, what)? {
            Value::Tuple(fields) => Ok(fields),
            _ => Err(bad!("pickle: {what} not tuple")),
        }
    }

    fn dim(value: &Value) -> Result<usize> {
        match value {
            Value::Int(wide) => usize::try_from(*wide).map_err(|_| bad!("pickle: dim negative")),
            _ => Err(bad!("pickle: dim not integer")),
        }
    }

    // ── 写出 ──────────────────────────────────────────────────────────────────

    /// 序列化协议 2 pickle：`OrderedDict` 条目经 `_rebuild_tensor_v2` 重建；线序与读取栈机 能力清单对齐，不发出清单外 opcode / 全局。
    pub(crate) fn write(entries: &[PickleEntry<'_>]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.push(0x80);
        out.push(2);
        // OrderedDict()：全局 + 空参数元组 + REDUCE。
        emit_global(&mut out, "collections", "OrderedDict");
        out.push(b'(');
        out.push(b't');
        out.push(b'R');

        for entry in entries {
            let class = storage_classes().encode(entry.dtype)?;
            emit_str(&mut out, entry.name);
            emit_global(&mut out, "torch._utils", "_rebuild_tensor_v2");
            out.push(b'('); // 参数元组起点
                            // persistent id 元组：("storage", <StorageClass>, <key>)，由 BINPERSID 消费。
            out.push(b'(');
            emit_str(&mut out, "storage");
            emit_global(&mut out, "torch", class);
            emit_str(&mut out, entry.storage_key);
            out.push(b't');
            out.push(b'Q');
            // 存储内偏移 0。
            out.push(b'K');
            out.push(0);
            emit_tuple_usize(&mut out, entry.shape);
            emit_tuple_usize(&mut out, &strides(entry.shape)?);
            out.push(b'N'); // requires_grad = None
            out.push(b'N'); // backward_hooks = None
            out.push(b't'); // 参数元组闭合
            out.push(b'R');
            out.push(b's'); // SETITEM
        }
        out.push(b'.');
        Ok(out)
    }

    /// C 序连续步长：末维 1，向前累乘形状（读侧连续性判定与写侧步长共用）。
    fn strides(shape: &[usize]) -> Result<Vec<usize>> {
        let mut strides = vec![1usize; shape.len()];
        let mut acc = 1usize;
        for (slot, dim) in shape.iter().enumerate().rev() {
            strides[slot] = acc;
            acc = acc
                .checked_mul(*dim)
                .ok_or_else(|| bad!("pickle: shape product overflow"))?;
        }
        Ok(strides)
    }

    fn emit_global(out: &mut Vec<u8>, module: &str, name: &str) {
        out.push(b'c');
        out.extend_from_slice(module.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(name.as_bytes());
        out.push(b'\n');
    }

    fn emit_str(out: &mut Vec<u8>, text: &str) {
        out.push(b'\x8c');
        out.push(text.len() as u8);
        out.extend_from_slice(text.as_bytes());
    }

    fn emit_tuple_usize(out: &mut Vec<u8>, values: &[usize]) {
        out.push(b'(');
        for &value in values {
            out.push(b'J');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }
        out.push(b't');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 独立档案构造（用例夹具）：生产写出直接追加进调用方缓冲。
    fn stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let bodies: Vec<[&[u8]; 1]> = entries.iter().map(|(_, data)| [*data]).collect();
        let parts: Vec<(&str, &[&[u8]])> = entries
            .iter()
            .map(|(name, _)| *name)
            .zip(bodies.iter().map(|body| body.as_slice()))
            .collect();
        let mut out = Vec::new();
        build_stored(&mut out, &parts);
        out
    }
    use crate::test::{fixture_f32, read_f32};
    use crate::weight::WeightEntry;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn value(bag: &WeightBag, name: &str) -> Vec<f32> {
        read_f32(&bag.get(name).expect("entry").tensor)
    }

    fn host_bytes(bag: &WeightBag, name: &str) -> Vec<u8> {
        bag.get(name)
            .expect("entry")
            .tensor
            .storage()
            .host_bytes()
            .expect("host bytes")
            .to_vec()
    }

    fn roundtrip(codec: &dyn WeightCodec, bag: &WeightBag) -> WeightBag {
        let mut out = Vec::new();
        codec.write(bag, &mut out).expect("write");
        codec.read(&out).expect("read")
    }

    // ── ZIP 核心 ──

    crate::rstest!(zip_stored_roundtrip_and_member_lookup, [] {
        let archive = stored(&[("data/a.bin", &[9, 8, 7]), ("data/b.bin", &[1])]);
        let arch = Archive::parse(&archive).expect("parse");
        assert_eq!(arch.data_where("a.bin", |e| e.name.ends_with("a.bin")).expect("entry"), &[9, 8, 7]);
        let entry = arch.entries().last().expect("entry");
        assert_eq!(arch.data(entry).expect("data"), &[1]);
    });

    crate::rstest!(zip_rejects_compressed_missing_and_multi_disk, [] {
        let mut archive = stored(&[("data/a.bin", &[9, 8, 7])]);
        // 中央目录起点 = 本地头 30 + 名长 10 + 载荷 3；方法码在中央目录 +10。
        archive[30 + 10 + 3 + 10] = 8;
        let arch = Archive::parse(&archive).expect("parse");
        assert!(matches!(
            arch.data_where("a.bin", |e| e.name.ends_with("a.bin")),
            Err(FrameError::Format(_))
        ));
        assert!(matches!(
            arch.data_where("missing.bin", |e| e.name.ends_with("missing.bin")),
            Err(FrameError::NotFound(_))
        ));

        let mut archive = stored(&[("data/a.bin", &[9, 8, 7])]);
        let eocd = archive.len() - 22;
        archive[eocd + 4] = 1; // EOCD 起始盘号非 0。
        assert!(Archive::parse(&archive).is_err());

        let name = "data/a.bin";
        let mut archive = stored(&[(name, &[9])]);
        archive[30 + name.len() + 1 + 34] = 1; // 条目起始盘号非 0。
        assert!(Archive::parse(&archive).is_err());
    });

    crate::rstest!(zip64_wide_fields_resolved, [] {
        let archive = zip64_archive();
        let arch = Archive::parse(&archive).expect("parse");
        let data = arch
            .data_where("data/0", |e| e.name == "data/0" || e.name == "/data/0")
            .expect("wide entry");
        assert_eq!(data, &[1, 2, 3, 4]);
        assert!(arch.data_where("data/9", |e| e.name == "data/9").is_err());
    });

    /// 单条目 ZIP64：中央目录尺寸 / 偏移与 EOCD 计数 / 目录偏移全部走哨兵 + 宽字段。
    fn zip64_archive() -> Vec<u8> {
        let name = "data/0";
        let payload = [1u8, 2, 3, 4];
        let mut out = Vec::new();
        out.extend(0x0403_4B50u32.to_le_bytes());
        out.extend(20u16.to_le_bytes());
        out.extend(&[0u8; 8]);
        out.extend(0u32.to_le_bytes());
        out.extend((payload.len() as u32).to_le_bytes());
        out.extend((payload.len() as u32).to_le_bytes());
        out.extend((name.len() as u16).to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(name.as_bytes());
        out.extend_from_slice(&payload);
        let local_offset = out.len() as u64 - payload.len() as u64 - name.len() as u64 - 30;

        let cd_start = out.len() as u32;
        let extra: [u8; 28] = {
            let mut body = Vec::new();
            body.extend(0x0001u16.to_le_bytes());
            body.extend(24u16.to_le_bytes());
            body.extend((payload.len() as u64).to_le_bytes());
            body.extend((payload.len() as u64).to_le_bytes());
            body.extend(local_offset.to_le_bytes());
            body.try_into().unwrap()
        };
        out.extend(0x0201_4B50u32.to_le_bytes());
        out.extend(20u16.to_le_bytes());
        out.extend(20u16.to_le_bytes());
        out.extend(&[0u8; 8]);
        out.extend(0u32.to_le_bytes());
        out.extend(WIDE_SENTINEL.to_le_bytes());
        out.extend(WIDE_SENTINEL.to_le_bytes());
        out.extend((name.len() as u16).to_le_bytes());
        out.extend((extra.len() as u16).to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(WIDE_SENTINEL.to_le_bytes());
        out.extend(name.as_bytes());
        out.extend(extra);
        let cd_size = (out.len() as u32).wrapping_sub(cd_start);

        let z64 = out.len() as u32;
        out.extend(0x0606_4B50u32.to_le_bytes());
        out.extend(40u64.to_le_bytes());
        out.extend(20u16.to_le_bytes());
        out.extend(20u16.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        out.extend((cd_size as u64).to_le_bytes());
        out.extend((cd_start as u64).to_le_bytes());

        out.extend(0x0706_4B50u32.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend((z64 as u64).to_le_bytes());
        out.extend(1u32.to_le_bytes());

        out.extend(0x0605_4B50u32.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(u16::MAX.to_le_bytes());
        out.extend(u16::MAX.to_le_bytes());
        out.extend(WIDE_SENTINEL.to_le_bytes());
        out.extend(WIDE_SENTINEL.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out
    }

    // ── 索引成员 + 存储成员 ──

    fn bag_of(kind: FormatKind, entries: &[(&str, &[f32])]) -> WeightBag {
        let mut bag = WeightBag::new(kind);
        for (name, values) in entries {
            bag.insert(
                *name,
                WeightEntry::new(fixture_f32(&[values.len()], values)),
            )
            .expect("valid name");
        }
        bag
    }

    crate::rstest!(torch_roundtrip_single_and_multi, [] {
        let back = roundtrip(&PickleContainer, &bag_of(FormatKind::Torch, &[("w", &[1.0, 2.0])]));
        assert_eq!(value(&back, "w"), vec![1.0, 2.0]);

        let back = roundtrip(&PickleContainer, &bag_of(
            FormatKind::Torch,
            &[("a", &[3.0, 4.0]), ("b", &[5.0])],
        ));
        assert_eq!(back.entry_count(), 2);
        assert_eq!(value(&back, "a"), vec![3.0, 4.0]);
        assert_eq!(value(&back, "b"), vec![5.0]);
        assert_eq!(PickleContainer.kind(), FormatKind::Torch);
    });

    crate::rstest!(torch_bool_roundtrip_and_empty_rejected, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 0, 1],
            DType::Bool,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(
            storage,
            crate::std::shape::Shape::new(&[3]),
        )
        .expect("view");
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("flag", WeightEntry::new(view)).expect("insert");
        assert_eq!(host_bytes(&roundtrip(&PickleContainer, &bag), "flag"), &[1u8, 0, 1]);

        let mut out = Vec::new();
        assert!(PickleContainer
            .write(&WeightBag::new(FormatKind::Torch), &mut out)
            .is_err());
    });

    crate::rstest!(torch_reads_hand_built_index_member_with_root_prefix, [] {
        // data.pkl: 协议 2 OrderedDict（含 memo 操作），键 `w` 指向 storage 0 的 2 元素 F32 段；
        // 成员带归档根前缀。
        let pkl = torch_pkl("w", 0, &[2]);
        let archive = stored(&[("/data.pkl", &pkl), ("/data/0", &f32_bytes(&[1.0, 2.0]))]);
        let bag = PickleContainer.read(&archive).expect("torch read");
        assert_eq!(bag.entry_count(), 1);
        assert_eq!(value(&bag, "w"), vec![1.0, 2.0]);

        let archive = stored(&[("data.pkl", &torch_pkl("w", 0, &[4])), ("data/0", &[0u8; 4])]);
        assert!(PickleContainer.read(&archive).is_err(), "存储成员截断");
    });

    /// 手构协议 2 pickle（与写出线序不同：带 memo 操作），验证读取侧能力清单： OrderedDict { key: rebuild_tensor_v2(storage(id,
    /// FloatStorage), 0, shape, strides) }。
    fn torch_pkl(key: &str, storage: u32, shape: &[usize]) -> Vec<u8> {
        fn global(out: &mut Vec<u8>, module: &[u8], name: &[u8]) {
            out.push(b'c');
            out.extend_from_slice(module);
            out.push(b'\n');
            out.extend_from_slice(name);
            out.push(b'\n');
        }
        fn short_str(out: &mut Vec<u8>, text: &str) {
            out.push(b'\x8c');
            out.push(text.len() as u8);
            out.extend_from_slice(text.as_bytes());
        }
        fn int(out: &mut Vec<u8>, value: usize) {
            out.push(b'J');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }

        let mut out = vec![0x80, 2];
        global(&mut out, b"collections", b"OrderedDict");
        out.extend_from_slice(b"(tRq\x00"); // OrderedDict() + memo 0
        short_str(&mut out, key);
        out.extend_from_slice(b"q\x01"); // memo 键
        global(&mut out, b"torch._utils", b"_rebuild_tensor_v2");
        out.extend_from_slice(b"q\x02("); // memo 全局；参数元组起点
        out.push(b'('); // persistent id 元组起点
        short_str(&mut out, "storage");
        global(&mut out, b"torch", b"FloatStorage");
        short_str(&mut out, &storage.to_string());
        out.extend_from_slice(b"tQK\x00("); // 闭元组、BINPERSID、偏移 0、形状起点
        for dim in shape {
            int(&mut out, *dim);
        }
        out.extend_from_slice(b"t(");
        // C 序连续步长：末维 1，向前累乘形状。
        let mut strides = vec![1usize; shape.len()];
        for slot in (0..shape.len().saturating_sub(1)).rev() {
            strides[slot] = strides[slot + 1] * shape[slot + 1];
        }
        for step in strides {
            int(&mut out, step);
        }
        out.extend_from_slice(b"tNNtRs.");
        out
    }

    // ── 自描述数组成员 ──

    fn npy_file(descr: &str, shape: &[usize], data: &[u8]) -> Vec<u8> {
        let header = format!(
            "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}), }}",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut out = array_magic().to_vec();
        out.extend_from_slice(&[1, 0]);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    crate::rstest!(npy_single_roundtrip_and_rejections, [] {
        let back = ArrayContainer
            .read(&npy_file("<f4", &[2], &f32_bytes(&[1.0, 2.0])))
            .expect("npy read");
        assert_eq!(value(&back, "array"), vec![1.0, 2.0]);

        let back = roundtrip(&ArrayContainer, &bag_of(FormatKind::Numpy, &[("array", &[1.0, 2.0])]));
        assert_eq!(value(&back, "array"), vec![1.0, 2.0]);
        assert!(ArrayContainer
            .read(&npy_file("<f4", &[3], &[0u8; 8]))
            .is_err(), "数据段短于形状");
        assert!(ArrayContainer
            .read(&npy_file(">f4", &[2], &[0, 0, 0, 1, 0, 0, 0, 2]))
            .is_err(), "大端");
        let fortran = b"{'descr': '<f4', 'fortran_order': True, 'shape': (2,), }";
        let mut bytes = array_magic().to_vec();
        bytes.extend_from_slice(&[1, 0]);
        bytes.extend_from_slice(&(fortran.len() as u16).to_le_bytes());
        bytes.extend_from_slice(fortran);
        assert!(ArrayContainer.read(&bytes).is_err(), "Fortran 序");
    });

    crate::rstest!(npy_bool_roundtrip, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 0, 1],
            DType::Bool,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(
            storage,
            crate::std::shape::Shape::new(&[3]),
        )
        .expect("view");
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert("array", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        ArrayContainer.write(&bag, &mut out).expect("npy write");
        assert!(out.starts_with(array_magic()), "单条目落 .npy 而非 ZIP");
        assert_eq!(host_bytes(&ArrayContainer.read(&out).expect("read"), "array"), &[1u8, 0, 1]);
    });

    crate::rstest!(npy_descr_roundtrip, [] {
        for (dtype, suffix) in typestrings().iter() {
            let descr = descr_of(*dtype).expect("mapped dtype");
            assert_eq!(descr, if suffix.starts_with('?') { suffix.to_string() } else { format!("<{suffix}") });
            assert_eq!(dtype_of(&descr).expect("descr roundtrip"), *dtype);
            assert_eq!(dtype_of(&format!("|{suffix}")).expect("descr roundtrip"), *dtype);
        }
        assert!(dtype_of(">f4").is_err());
        assert!(dtype_of("").is_err());
        assert!(descr_of(DType::BF16).is_err());
    });

    crate::rstest!(npz_multi_roundtrip_and_memberless_rejected, [] {
        let back = roundtrip(&ArrayContainer, &bag_of(
            FormatKind::Numpy,
            &[("a", &[3.0, 4.0]), ("b", &[5.0])],
        ));
        assert_eq!(back.entry_count(), 2);
        assert_eq!(value(&back, "a"), vec![3.0, 4.0]);
        assert_eq!(value(&back, "b"), vec![5.0]);

        let mut out = Vec::new();
        assert!(ArrayContainer
            .write(&WeightBag::new(FormatKind::Numpy), &mut out)
            .is_err());
        assert!(ArrayContainer
            .read(&stored(&[("readme.txt", b"nothing")]))
            .is_err());
    });

    crate::rstest!(torch_rejects_rank_over_archive_limit, [] {
        use crate::test::fixture_f32;
        let rank = limits().max_rank + 1;
        let shape = vec![1usize; rank];
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("deep", WeightEntry::new(fixture_f32(&shape, &[0.5])))
            .expect("valid name");
        let mut out = Vec::new();
        crate::format::write(FormatKind::Torch, &bag, &mut out).expect("write");
        assert!(crate::format::read_as(FormatKind::Torch, &out).is_err());
    });

    crate::rstest!(zip_entries_carry_repo_crc32, [] {
        let data = [1u8, 2, 3, 4];
        let archive = stored(&[("data/a.bin", &data)]);
        let expect = crate::std::compress::crc32(&data).to_le_bytes();
        assert_eq!(&archive[14..18], &expect, "本地头 CRC");
        let cd = archive.len() - 22 - 46 - "data/a.bin".len();
        assert_eq!(&archive[cd + 16..cd + 20], &expect, "目录 CRC");
    });
}
