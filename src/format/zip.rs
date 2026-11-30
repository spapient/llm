//! ZIP 归档只读目录：中央目录记录定位本地条目，STORED 原样字节视图；不做解压，
//! 压缩条目与多卷归档显式拒绝。32 位尺寸 / 偏移字段被哨兵截断时回退 ZIP64 EOCD 记录与
//! 条目 extra 槽位读取宽真值；字段偏移全部走越界判据，不在切片上 `unwrap`。

use crate::std::error::{FrameError, Result};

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
const MAX_ENTRY_PREALLOC: usize = 4096;

/// 一条中央目录条目：条目名、压缩方法、数据区间。
#[derive(Debug, Clone)]
pub(crate) struct ZipEntry {
    name: String,
    method: u16,
    start: usize,
    len: usize,
}

impl ZipEntry {
    #[must_use]
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

/// 已解析的 ZIP 目录，持有来源字节借用。
#[derive(Debug)]
pub(crate) struct Zip<'a> {
    bytes: &'a [u8],
    entries: Vec<ZipEntry>,
}

impl<'a> Zip<'a> {
    /// 解析中央目录；条目数谎报超规模先拒绝，不换一次巨额分配。
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self> {
        let (cd_offset, total) = directory(bytes)?;
        if total > bytes.len() / 47 {
            return Err(FrameError::Format("zip: entry count exceeds body".into()));
        }
        let mut entries = Vec::with_capacity(total.min(MAX_ENTRY_PREALLOC));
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
    pub(crate) fn entries(&self) -> &[ZipEntry] {
        &self.entries
    }

    /// 取后缀条目的原样字节；压缩条目归 `unsupported`，区间越界归 `Format`。
    pub(crate) fn data_suffix(&self, suffix: &str) -> Result<&'a [u8]> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.name.ends_with(suffix))
            .ok_or_else(|| FrameError::NotFound(format!("zip: entry {suffix}")))?;
        self.data(entry)
    }

    /// torch 存储条目：`data/<key>` 或归档根的 `/data/<key>`。
    pub(crate) fn storage_bytes(&self, key: &str) -> Result<&'a [u8]> {
        let plain = format!("data/{key}");
        let leading = format!("/data/{key}");
        let entry = self
            .entries
            .iter()
            .find(|e| e.name == plain || e.name == leading)
            .ok_or_else(|| FrameError::NotFound(format!("zip: storage '{key}'")))?;
        self.data(entry)
    }

    fn data(&self, entry: &ZipEntry) -> Result<&'a [u8]> {
        if entry.method != STORED {
            return Err(FrameError::Format(format!(
                "unsupported: zip: compressed entry '{}' (method {})",
                entry.name, entry.method
            )));
        }
        self.bytes
            .get(entry.start..entry.start + entry.len)
            .ok_or_else(|| FrameError::Format(format!("zip: range '{}' truncated", entry.name)))
    }
}

/// 中央目录起点与条目总数：EOCD 偏移或条目数被哨兵截断时走 ZIP64 回退。
fn directory(bytes: &[u8]) -> Result<(usize, usize)> {
    let eocd = locate_eocd(bytes)?;
    reject_multi_disk(u16_at(bytes, eocd + 4)?, u16_at(bytes, eocd + 6)?)?;
    let total = u16_at(bytes, eocd + 10)?;
    let cd_offset = u32_at(bytes, eocd + 16)?;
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

/// ZIP64 回退：定位器在 EOCD 前 20 字节，定位器 +8 指向 64 位 EOCD 记录；
/// 条目数在记录 +32，中央目录偏移在 +48。
fn zip64_directory(bytes: &[u8], eocd: usize) -> Result<(usize, usize)> {
    let locator = eocd
        .checked_sub(20)
        .ok_or_else(|| FrameError::Format("zip: zip64 locator short".into()))?;
    if u32_at(bytes, locator)? != LOCATOR_SIG {
        return Err(FrameError::Format(
            "zip: zip64 locator signature mismatch".into(),
        ));
    }
    let z64 = narrow(u64_at(bytes, locator + 8)?)?;
    if u32_at(bytes, z64)? != ZIP64_SIG {
        return Err(FrameError::Format(
            "zip: zip64 eocd signature mismatch".into(),
        ));
    }
    let disk = u32_at(bytes, z64 + 16)?;
    let cd_disk = u32_at(bytes, z64 + 20)?;
    reject_multi_disk(disk as u16, cd_disk as u16)?;
    let total = narrow(u64_at(bytes, z64 + 32)?)?;
    let at = narrow(u64_at(bytes, z64 + 48)?)?;
    Ok((at, total))
}

fn narrow(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| FrameError::Format("zip: wide value overflow".into()))
}

/// 一条中央目录记录：名字、方法、数据区间与下一条记录起点。
fn entry(bytes: &[u8], at: usize) -> Result<(ZipEntry, usize)> {
    let fixed = bytes
        .get(at..at + 46)
        .ok_or_else(|| FrameError::Format("zip: central record truncated".into()))?;
    if u32_at(fixed, 0)? != CD_SIG {
        return Err(FrameError::Format("zip: central signature mismatch".into()));
    }
    let method = u16_at(fixed, 10)?;
    let name_len = usize::from(u16_at(fixed, 28)?);
    let extra_len = usize::from(u16_at(fixed, 30)?);
    let comment_len = usize::from(u16_at(fixed, 32)?);

    let name_start = at + 46;
    let name = String::from_utf8(
        bytes
            .get(name_start..name_start + name_len)
            .ok_or_else(|| FrameError::Format("zip: name truncated".into()))?
            .to_vec(),
    )
    .map_err(|_| FrameError::Format("zip: name not utf-8".into()))?;

    let extra_start = name_start + name_len;
    let (csize, local) = sizes(bytes, at, extra_start, extra_len)?;
    let disk = entry_disk(bytes, at, extra_start, extra_len)?;
    reject_multi_disk(disk, disk)?;
    let local = narrow(local)?;
    let start = local_start(bytes, local)?;
    let len = narrow(csize)?;
    if start.checked_add(len).is_none_or(|stop| stop > bytes.len()) {
        return Err(FrameError::Format(format!(
            "zip: range '{}' out of bounds",
            name
        )));
    }
    let next = at
        .checked_add(46 + name_len + extra_len + comment_len)
        .ok_or_else(|| FrameError::Format("zip: cd offset overflow".into()))?;
    Ok((
        ZipEntry {
            name,
            method,
            start,
            len,
        },
        next,
    ))
}

/// 数据区间（压缩长、本地头偏移）：32 位真值；哨兵字段按 APPNOTE 固定顺序（原长槽 0、
/// 压缩长槽 1、本地偏移槽 2）回退到 ZIP64 extra 槽位。
fn sizes(bytes: &[u8], at: usize, extra_start: usize, extra_len: usize) -> Result<(u64, u64)> {
    let mut wide = [0u64; 3];
    for (idx, offset) in [(0usize, 24usize), (1, 20), (2, 42)] {
        let narrow = u32_at(bytes, at + offset)?;
        wide[idx] = if narrow != WIDE_SENTINEL {
            u64::from(narrow)
        } else {
            zip64_extra(bytes, extra_start, extra_len, idx)?
        };
    }
    Ok((wide[1], wide[2]))
}

/// 条目起始盘号（中央目录 @34）：哨兵回退 extra 槽 3；非 0 交多卷拒绝路径。
fn entry_disk(bytes: &[u8], at: usize, extra_start: usize, extra_len: usize) -> Result<u16> {
    let narrow = u16_at(bytes, at + 34)?;
    let disk = if narrow != DISK_SENTINEL {
        u64::from(narrow)
    } else {
        zip64_extra(bytes, extra_start, extra_len, 3)?
    };
    u16::try_from(disk).map_err(|_| FrameError::Format("zip: disk number overflow".into()))
}

/// 逐个 extra 块（id u16 + 长度 u16）查找 id `0x0001`，按槽位取第 `field` 个 8 字节真值。
fn zip64_extra(bytes: &[u8], extra_start: usize, extra_len: usize, field: usize) -> Result<u64> {
    let stop = extra_start.saturating_add(extra_len);
    let mut at = extra_start;
    while at.checked_add(4).is_some_and(|end| end <= stop) {
        let id = u16_at(bytes, at)?;
        let size = usize::from(u16_at(bytes, at + 2)?);
        let body = at + 4;
        if id == ZIP64_EXTRA_ID {
            return slot_value(bytes, body, size, field);
        }
        at = body.saturating_add(size);
    }
    Err(FrameError::Format("zip: zip64 extra missing".into()))
}

/// 第 `field` 个 8 字节真值：声明长度装不下该槽位显式失败，截断不许读成 0。
fn slot_value(bytes: &[u8], body: usize, size: usize, field: usize) -> Result<u64> {
    let end = field
        .checked_add(1)
        .and_then(|slots| slots.checked_mul(8))
        .ok_or_else(|| FrameError::Format("zip: zip64 slot overflow".into()))?;
    if end > size {
        return Err(FrameError::Format(format!(
            "zip: zip64 slot {field} truncated"
        )));
    }
    u64_at(bytes, body + end - 8)
}

/// 本地头起点：签名对得上，30 字节固定段 + 名字 + extra 之后就是数据。
fn local_start(bytes: &[u8], local: usize) -> Result<usize> {
    if u32_at(bytes, local)? != LOCAL_SIG {
        return Err(FrameError::Format("zip: local signature mismatch".into()));
    }
    let name_len = usize::from(u16_at(bytes, local + 26)?);
    let extra_len = usize::from(u16_at(bytes, local + 28)?);
    local
        .checked_add(30 + name_len + extra_len)
        .ok_or_else(|| FrameError::Format("zip: local offset overflow".into()))
}

/// EOCD 在文件尾部 22 + 65535 字节窗口内反向查找；窗口外一律拒。
fn locate_eocd(bytes: &[u8]) -> Result<usize> {
    let from = bytes.len().saturating_sub(22 + 65535);
    let mut at = bytes.len().saturating_sub(4);
    loop {
        if u32_at(bytes, at)? == EOCD_SIG {
            return Ok(at);
        }
        if at == from {
            break;
        }
        at -= 1;
    }
    Err(FrameError::Format("zip: EOCD missing".into()))
}

/// 装配窄 ZIP STORED 归档（写出路径；读取侧解析见 [`Zip`]）。条目计数与尺寸走 32 位窄字段，
/// 打包权重包规模远在 u16 / u32 范围内；CRC 不在读取校验路径上，置 0。
#[must_use]
pub(crate) fn build_stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    let mut central = Vec::new();
    let mut offsets = Vec::new();
    for (name, data) in entries {
        offsets.push(body.len() as u32);
        let name_bytes = name.as_bytes();
        let mut local = [0u8; 30];
        local[0..4].copy_from_slice(&LOCAL_SIG.to_le_bytes());
        local[4..6].copy_from_slice(&20u16.to_le_bytes());
        local[8..10].copy_from_slice(&STORED.to_le_bytes());
        local[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        local[28..30].copy_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&local);
        body.extend_from_slice(name_bytes);
        body.extend_from_slice(data);

        let mut cd = [0u8; 46];
        cd[0..4].copy_from_slice(&CD_SIG.to_le_bytes());
        cd[4..6].copy_from_slice(&20u16.to_le_bytes());
        cd[6..8].copy_from_slice(&20u16.to_le_bytes());
        cd[20..24].copy_from_slice(&(data.len() as u32).to_le_bytes());
        cd[24..28].copy_from_slice(&(data.len() as u32).to_le_bytes());
        cd[28..30].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd[42..46].copy_from_slice(&offsets.last().copied().unwrap_or(0).to_le_bytes());
        central.extend_from_slice(&cd);
        central.extend_from_slice(name_bytes);
    }
    let cd_start = body.len() as u32;
    let cd_size = central.len() as u32;
    body.extend_from_slice(&central);
    let mut eocd = [0u8; 22];
    eocd[0..4].copy_from_slice(&EOCD_SIG.to_le_bytes());
    eocd[10..12].copy_from_slice(&(entries.len() as u16).to_le_bytes());
    eocd[12..16].copy_from_slice(&cd_size.to_le_bytes());
    eocd[16..20].copy_from_slice(&cd_start.to_le_bytes());
    body.extend_from_slice(&eocd);
    body
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16> {
    let raw = bytes
        .get(at..at + 2)
        .ok_or_else(|| FrameError::Format("zip: u16 truncated".into()))?;
    Ok(u16::from_le_bytes([raw[0], raw[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
    let raw = bytes
        .get(at..at + 4)
        .ok_or_else(|| FrameError::Format("zip: u32 truncated".into()))?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn u64_at(bytes: &[u8], at: usize) -> Result<u64> {
    let raw = bytes
        .get(at..at + 8)
        .ok_or_else(|| FrameError::Format("zip: u64 truncated".into()))?;
    Ok(u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 最小窄 ZIP：若干 STORED 条目，本地头与中央目录依次装配。
    fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut locals: Vec<(String, u32, u32)> = Vec::new();
        for (name, payload) in entries {
            let local = out.len() as u32;
            out.extend(0x0403_4B50u32.to_le_bytes());
            out.extend(20u16.to_le_bytes());
            out.extend(&[0u8; 8]);
            out.extend(0u32.to_le_bytes());
            out.extend((payload.len() as u32).to_le_bytes());
            out.extend((payload.len() as u32).to_le_bytes());
            out.extend((name.len() as u16).to_le_bytes());
            out.extend(0u16.to_le_bytes());
            out.extend(name.as_bytes());
            out.extend_from_slice(payload);
            locals.push(((*name).to_string(), payload.len() as u32, local));
        }
        let cd_start = out.len() as u32;
        for (name, csize, local) in &locals {
            out.extend(0x0201_4B50u32.to_le_bytes());
            out.extend(20u16.to_le_bytes());
            out.extend(20u16.to_le_bytes());
            out.extend(&[0u8; 8]);
            out.extend(0u32.to_le_bytes());
            out.extend(csize.to_le_bytes());
            out.extend(csize.to_le_bytes());
            out.extend((name.len() as u16).to_le_bytes());
            out.extend(0u16.to_le_bytes());
            out.extend(0u16.to_le_bytes());
            out.extend(0u16.to_le_bytes());
            out.extend(0u16.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(local.to_le_bytes());
            out.extend(name.as_bytes());
        }
        let cd_size = (out.len() as u32).wrapping_sub(cd_start);
        out.extend(0x0605_4B50u32.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend((locals.len() as u16).to_le_bytes());
        out.extend((locals.len() as u16).to_le_bytes());
        out.extend(cd_size.to_le_bytes());
        out.extend(cd_start.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out
    }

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

    crate::rstest!(zip_stored_entry_roundtrip, [] {
        let archive = archive(&[("data/a.bin", &[9, 8, 7])]);
        let zip = Zip::parse(&archive).expect("parse");
        let data = zip.data_suffix("a.bin").expect("entry");
        assert_eq!(data, &[9, 8, 7]);
    });

    crate::rstest!(zip_compressed_entry_rejected, [] {
        let mut archive = archive(&[("data/a.bin", &[9, 8, 7])]);
        // 唯一一条本地头长度 30 + 名长 10 + 载荷 3；方法码在中央目录 +10。
        let cd_start = 30 + 10 + 3;
        archive[cd_start + 10] = 8;
        let zip = Zip::parse(&archive).expect("parse");
        let result = zip.data_suffix("a.bin");
        assert!(matches!(result, Err(FrameError::Format(_))));
    });

    crate::rstest!(zip_missing_entry_not_found, [] {
        let archive = archive(&[("data/a.bin", &[9])]);
        let zip = Zip::parse(&archive).expect("parse");
        assert!(matches!(
            zip.data_suffix("missing.bin"),
            Err(FrameError::NotFound(_))
        ));
    });

    crate::rstest!(zip_multi_disk_eocd_rejected, [] {
        let mut archive = archive(&[("data/a.bin", &[9, 8, 7])]);
        let eocd = archive.len() - 22;
        archive[eocd + 4] = 1; // 起始盘号非 0。
        assert!(Zip::parse(&archive).is_err());
    });

    crate::rstest!(zip_multi_disk_entry_rejected, [] {
        let name = "data/a.bin";
        let mut archive = archive(&[(name, &[9])]);
        let cd = 30 + name.len() + 1;
        archive[cd + 34] = 1; // 条目起始盘号非 0。
        assert!(Zip::parse(&archive).is_err());
    });

    crate::rstest!(zip64_wide_fields_resolved, [] {
        let archive = zip64_archive();
        let zip = Zip::parse(&archive).expect("parse");
        let data = zip.storage_bytes("0").expect("wide entry");
        assert_eq!(data, &[1, 2, 3, 4]);
    });
}
