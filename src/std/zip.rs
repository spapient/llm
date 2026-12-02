//! ZIP STORED 容器几何（纯叶子）：中央目录 / ZIP64 宽字段解析、成员定位与分段落盘。
//!
//! 只承担「不可信字节流 ↔ 成员清单 + 原样字节」职责，不绑定权重 / 张量语义；成员含义由上层
//! 适配层解释。压缩条目、多盘归档显式拒绝，结构损坏 / 越界归 [`FrameError::Format`]。
//! CRC-32 复用 [`crate::std::crc::Crc32`]，写出与标准解压工具互通。

use crate::std::crc::Crc32;
use crate::std::error::{bad, FrameError, Result};
use crate::std::wire::{le_u16, le_u32, le_u64};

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

    /// 成员载荷字节长度（STORED 压缩长 == 原长）。
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

/// 区间读入源：目录解析按偏移 / 长度供给一次读入，不要求整包驻留。与上层 [`crate::storage::LazySource`]
/// 同构，基础层自定义边界避免反向依赖；适配由调用层完成。
pub(crate) trait RangeSource {
    /// 源承载的总字节数。
    fn len(&self) -> usize;
    /// 把 `[offset, offset + len)` 段拷进 `out`；`out` 长度须等于 `len`。
    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>;
}

/// 只持有成员目录（名字 / 方法 / 绝对区间）的档案索引，不借用整包字节；供惰性装载回路从
/// [`RangeSource`] 区间解析中央目录，存储成员字节不在装配期读入。
#[derive(Debug, Default)]
pub(crate) struct ArchiveIndex {
    entries: Vec<ArchiveEntry>,
}

impl ArchiveIndex {
    /// 从区间源解析中央目录：尾部窗口定位 EOCD → 读中央目录段 → 逐条解析成员区间。
    /// 条目数谎报超规模先拒绝；ZIP64 宽字段 / 多盘归档首版显式不支持（仓内写出只产窄 STORED）。
    pub(crate) fn read(source: &dyn RangeSource, max_entries: usize) -> Result<Self> {
        let file_len = source.len();
        let eocd = locate_eocd_source(source, file_len)?;
        let mut eocd_buf = [0u8; 22];
        source.read_into(eocd, 22, &mut eocd_buf)?;
        reject_multi_disk(
            le_u16(&eocd_buf, 4, "zip u16")?,
            le_u16(&eocd_buf, 6, "zip u16")?,
        )?;
        let total = usize::from(le_u16(&eocd_buf, 10, "zip u16")?);
        let cd_offset = le_u32(&eocd_buf, 16, "zip u32")?;
        let cd_size = usize::from(le_u16(&eocd_buf, 12, "zip u16")?);
        if cd_offset == WIDE_SENTINEL || total == usize::from(u16::MAX) {
            return Err(bad!("unsupported: zip64 archive lazy index"));
        }
        let cd_offset = narrow(u64::from(cd_offset))?;
        if total > file_len / 47 {
            return Err(bad!("zip: entry count exceeds body"));
        }
        let mut central = vec![0u8; cd_size];
        source.read_into(cd_offset, cd_size, &mut central)?;

        let mut entries = Vec::with_capacity(total.min(max_entries));
        let mut central_at = 0usize;
        for _ in 0..total {
            let (entry, next_central) = dir_record(&central, central_at, file_len)?;
            let data_start = local_start_source(source, entry.local_offset)?;
            let entry = ArchiveEntry {
                name: entry.name,
                method: entry.method,
                start: data_start,
                len: entry.csize,
            };
            if entry.method != STORED {
                return Err(bad!(
                    "unsupported: zip: compressed entry '{}' (method {})",
                    entry.name,
                    entry.method
                ));
            }
            entries.push(entry);
            central_at = next_central;
        }
        Ok(Self { entries })
    }

    /// 条目目录，按中央目录书写顺序。
    #[must_use]
    pub(crate) fn entries(&self) -> &[ArchiveEntry] {
        &self.entries
    }

    /// 按谓词取首个命中条目；需要成员绝对起点挂载惰性区间时用。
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
}

/// 中央目录记录的未落地字段：名字、方法、压缩长、本地头偏移、落段游标。
struct DirRecord {
    name: String,
    method: u16,
    csize: usize,
    local_offset: usize,
}

/// 解析一条中央目录记录（只依赖中央目录段字节）；ZIP64 宽字段哨兵首版显式不支持。
fn dir_record(central: &[u8], at: usize, file_len: usize) -> Result<(DirRecord, usize)> {
    let fixed = central
        .get(at..at + 46)
        .ok_or_else(|| bad!("zip: central record truncated"))?;
    if le_u32(fixed, 0, "zip u32")? != CD_SIG {
        return Err(bad!("zip: central signature mismatch"));
    }
    let method = le_u16(fixed, 10, "zip u16")?;
    let name_len = usize::from(le_u16(fixed, 28, "zip u16")?);
    let extra_len = usize::from(le_u16(fixed, 30, "zip u16")?);
    let comment_len = usize::from(le_u16(fixed, 32, "zip u16")?);
    let csize = le_u32(fixed, 20, "zip u32")?;
    let local = le_u32(fixed, 42, "zip u32")?;
    let disk = le_u16(fixed, 34, "zip u16")?;
    reject_multi_disk(disk, disk)?;
    if csize == WIDE_SENTINEL || local == WIDE_SENTINEL {
        return Err(bad!("unsupported: zip64 archive lazy index"));
    }
    let name_start = at + 46;
    let name = String::from_utf8(
        central
            .get(name_start..name_start + name_len)
            .ok_or_else(|| bad!("zip: name truncated"))?
            .to_vec(),
    )
    .map_err(|_| bad!("zip: name not utf-8"))?;
    let local = narrow(u64::from(local))?;
    let csize = narrow(u64::from(csize))?;
    let next = at
        .checked_add(46 + name_len + extra_len + comment_len)
        .ok_or_else(|| bad!("zip: cd offset overflow"))?;
    if local.checked_add(csize).is_none_or(|stop| stop > file_len) {
        return Err(bad!("zip: range '{}' out of bounds", name));
    }
    Ok((
        DirRecord {
            name,
            method,
            csize,
            local_offset: local,
        },
        next,
    ))
}

/// 本地头起点：区间读 30 字节固定段，签名对得上则按名字 / extra 长度推数据起点。
fn local_start_source(source: &dyn RangeSource, local: usize) -> Result<usize> {
    let mut head = [0u8; 30];
    source.read_into(local, 30, &mut head)?;
    if le_u32(&head, 0, "zip u32")? != LOCAL_SIG {
        return Err(bad!("zip: local signature mismatch"));
    }
    let name_len = usize::from(le_u16(&head, 26, "zip u16")?);
    let extra_len = usize::from(le_u16(&head, 28, "zip u16")?);
    local
        .checked_add(30 + name_len + extra_len)
        .ok_or_else(|| bad!("zip: local offset overflow"))
}

/// 尾部窗口反向定位 EOCD：窗口长 `22 + 65535`，返回 EOCD 绝对偏移。
fn locate_eocd_source(source: &dyn RangeSource, file_len: usize) -> Result<usize> {
    let window_len = (22 + 65535).min(file_len);
    let window_start = file_len - window_len;
    let mut window = vec![0u8; window_len];
    source.read_into(window_start, window_len, &mut window)?;
    let mut at = window_len.saturating_sub(4);
    loop {
        if le_u32(&window, at, "zip u32")? == EOCD_SIG {
            return Ok(window_start + at);
        }
        if at == 0 {
            break;
        }
        at -= 1;
    }
    Err(bad!("zip: EOCD missing"))
}

/// 已解析的 ZIP 目录，持有来源字节借用。
#[derive(Debug)]
pub(crate) struct Archive<'a> {
    bytes: &'a [u8],
    entries: Vec<ArchiveEntry>,
}

impl<'a> Archive<'a> {
    /// 解析中央目录；条目数谎报超规模先拒绝，不换一次巨额分配。
    pub(crate) fn parse(bytes: &'a [u8], max_entries: usize) -> Result<Self> {
        let (cd_offset, total) = directory(bytes)?;
        if total > bytes.len() / 47 {
            return Err(bad!("zip: entry count exceeds body"));
        }
        let mut entries = Vec::with_capacity(total.min(max_entries));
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
/// 条目计数与尺寸走 32 位窄字段；CRC-32 复用仓内 `std::crc::crc32`，与标准解压工具互通。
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

#[cfg(test)]
mod tests {
    use super::*;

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

    // ── ZIP 核心 ──

    crate::rstest!(zip_stored_roundtrip_and_member_lookup, [] {
        let archive = stored(&[("data/a.bin", &[9, 8, 7]), ("data/b.bin", &[1])]);
        let arch = Archive::parse(&archive, 64).expect("parse");
        assert_eq!(arch.data_where("a.bin", |e| e.name.ends_with("a.bin")).expect("entry"), &[9, 8, 7]);
        let entry = arch.entries().last().expect("entry");
        assert_eq!(arch.data(entry).expect("data"), &[1]);
    });

    crate::rstest!(zip_rejects_compressed_missing_and_multi_disk, [] {
        let mut archive = stored(&[("data/a.bin", &[9, 8, 7])]);
        // 中央目录起点 = 本地头 30 + 名长 10 + 载荷 3；方法码在中央目录 +10。
        archive[30 + 10 + 3 + 10] = 8;
        let arch = Archive::parse(&archive, 64).expect("parse");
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
        assert!(Archive::parse(&archive, 64).is_err());

        let name = "data/a.bin";
        let mut archive = stored(&[(name, &[9])]);
        archive[30 + name.len() + 1 + 34] = 1; // 条目起始盘号非 0。
        assert!(Archive::parse(&archive, 64).is_err());
    });

    crate::rstest!(zip64_wide_fields_resolved, [] {
        let archive = zip64_archive();
        let arch = Archive::parse(&archive, 64).expect("parse");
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
}
