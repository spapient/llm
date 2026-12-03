//! 远程缓存装饰簇：有效区间集、磁盘稀疏缓存、内存/磁盘缓存装饰器与跨片路由。
//!
//! 与 [`crate::std::remote`] 传输簇同属远程域；本文件只做缓存 / 分片装饰，回源仍委托
//! `RemoteTransport` 端口。纯 std 叶子，不回引存储 / 上层。

use super::RemoteTransport;
use crate::std::error::{FrameError, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

// ===== spans =====
// 有效字节区间并集（半开 `[start, end)`）：供远程缓存记录已物化字节，
// 自动合并重叠与相邻区间，求算请求区间的命中段与缺段。
//
// 纯 std 叶子：不回引网络 / 存储层；区间算术走溢出校验，非法区间归 [`FrameError::Format`]。

/// 互不重叠、升序排列的半开区间集；相邻区间在插入时合并。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpanSet {
    spans: Vec<(usize, usize)>,
}

impl SpanSet {
    /// 空区间集。
    pub fn new() -> Self {
        Self { spans: Vec::new() }
    }

    /// 全部区间（升序）。
    pub fn spans(&self) -> &[(usize, usize)] {
        &self.spans
    }

    /// 校验半开区间合法：`start <= end` 且 `end` 不溢出。
    fn checked(start: usize, end: usize) -> Result<()> {
        if start > end {
            return Err(FrameError::Format(format!(
                "remote span: start {start} > end {end}"
            )));
        }
        end.checked_sub(start)
            .ok_or_else(|| FrameError::Format("remote span: overflow".into()))?;
        Ok(())
    }

    /// 并入一段有效字节；重叠 / 相邻自动合并。空区间（`start == end`）忽略。
    pub fn insert(&mut self, start: usize, end: usize) -> Result<()> {
        Self::checked(start, end)?;
        if start == end {
            return Ok(());
        }
        let mut merged = self.spans.clone();
        merged.push((start, end));
        merged.sort_unstable_by_key(|(s, _)| *s);

        let mut out: Vec<(usize, usize)> = Vec::with_capacity(merged.len());
        for (s, e) in merged {
            match out.last_mut() {
                Some(last) if s <= last.1 => {
                    // 重叠或相邻（`s == last.1`）并入同一区间。
                    last.1 = last.1.max(e);
                }
                _ => out.push((s, e)),
            }
        }
        self.spans = out;
        Ok(())
    }

    /// `[start, end)` 是否已被有效字节完全覆盖。
    pub fn is_covered(&self, start: usize, end: usize) -> Result<bool> {
        Self::checked(start, end)?;
        Ok(self.missing(start, end).is_empty())
    }

    /// 返回 `[start, end)` 内尚未覆盖的缺段列表（升序、互不重叠）。
    pub fn missing(&self, start: usize, end: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut cursor = start;
        for &(s, e) in &self.spans {
            if e <= start {
                continue;
            }
            if s >= end {
                break;
            }
            if s > cursor {
                out.push((cursor, s));
            }
            cursor = cursor.max(e);
            if cursor >= end {
                break;
            }
        }
        if cursor < end {
            out.push((cursor, end));
        }
        out
    }

    /// 从有效集中剔除 `[start, end)`：覆盖段分裂为左右残段；空区间 no-op。
    pub fn remove(&mut self, start: usize, end: usize) -> Result<()> {
        Self::checked(start, end)?;
        if start == end {
            return Ok(());
        }
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(self.spans.len());
        for &(a, b) in &self.spans {
            if b <= start || a >= end {
                out.push((a, b));
                continue;
            }
            if a < start {
                out.push((a, start));
            }
            if end < b {
                out.push((end, b));
            }
        }
        self.spans = out;
        Ok(())
    }
}

// ===== disk =====
// 磁盘稀疏缓存：按目标键在缓存目录建二进制文件，随机写回填已取区间；
// 有效字节区间经 sidecar 文件持久化，区分稀疏洞（未取过、读回零）与真实零字节。
//
// 文件本身天然稀疏：未写洞在多数文件系统不占数据块；Linux 可选 punch hole 回收，
// 非 Linux 退化为普通文件，逻辑口径不变。本模块为 std 叶子，不回引存储 / 上层。

/// 一个远程对象的磁盘缓存句柄：二进制洞文件 + 有效区间 sidecar。
pub struct DiskCache {
    file: File,
    span: SpanSet,
    total: usize,
    span_path: std::path::PathBuf,
}

impl DiskCache {
    /// 打开（不存在则创建）对象缓存；`key` 为对象稳定标识（上层取摘要 hex），`total` 为载体总长。
    pub fn open(dir: &Path, key: &str, total: usize) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .map_err(|err| FrameError::Format(format!("remote cache: mkdir {err}")))?;
        let bin_path = dir.join(format!("{key}.bin"));
        let span_path = dir.join(format!("{key}.span"));

        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&bin_path)
            .map_err(|err| FrameError::Format(format!("remote cache: open {err}")))?;

        let mut span = SpanSet::new();
        if let Ok(text) = std::fs::read_to_string(&span_path) {
            for line in text.lines() {
                let Some((s, e)) = line.split_once('-') else {
                    continue;
                };
                if let (Ok(start), Ok(end)) = (s.parse::<usize>(), e.parse::<usize>()) {
                    let _ = span.insert(start, end);
                }
            }
        }

        Ok(Self {
            file,
            span,
            total,
            span_path,
        })
    }

    /// `[offset, offset + len)` 是否整段已落盘有效。
    pub fn is_covered(&self, offset: usize, len: usize) -> Result<bool> {
        self.span.is_covered(offset, offset + len)
    }

    /// 读取整段命中缓存；未整段覆盖返回 `Ok(false)`，由上层回源。容量不符拒绝。
    pub fn read(&mut self, offset: usize, len: usize, out: &mut [u8]) -> Result<bool> {
        if out.len() != len {
            return Err(FrameError::Format(format!(
                "remote cache: capacity {} != {len}",
                out.len()
            )));
        }
        if !self.is_covered(offset, len)? {
            return Ok(false);
        }
        self.file
            .seek(SeekFrom::Start(offset as u64))
            .map_err(|err| FrameError::Format(format!("remote cache: seek {err}")))?;
        self.file
            .read_exact(out)
            .map_err(|err| FrameError::Format(format!("remote cache: read {err}")))?;
        Ok(true)
    }

    /// 回填一段字节到稀疏文件并登记有效区间，随后持久化 sidecar。
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| FrameError::Format("remote cache: range overflow".into()))?;
        if end > self.total {
            return Err(FrameError::Format(
                "remote cache: range out of bounds".into(),
            ));
        }
        self.file
            .seek(SeekFrom::Start(offset as u64))
            .map_err(|err| FrameError::Format(format!("remote cache: seek {err}")))?;
        self.file
            .write_all(bytes)
            .map_err(|err| FrameError::Format(format!("remote cache: write {err}")))?;
        self.file
            .flush()
            .map_err(|err| FrameError::Format(format!("remote cache: flush {err}")))?;
        self.span.insert(offset, end)?;
        self.persist_span()
    }

    /// 淘汰 `[offset, offset + len)`：先从有效集登记失效并重写 sidecar，再回收物理块；
    /// 返回淘汰前该段是否整段已落盘有效。物理回收口径见 [`Self::punch_hole`]。
    pub fn evict(&mut self, offset: usize, len: usize) -> Result<bool> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| FrameError::Format("remote cache: range overflow".into()))?;
        if end > self.total {
            return Err(FrameError::Format(
                "remote cache: range out of bounds".into(),
            ));
        }
        let covered = self.span.is_covered(offset, end)?;
        self.span.remove(offset, end)?;
        self.persist_span()?;
        self.punch_hole(offset, len)?;
        Ok(covered)
    }

    /// 回收 `[offset, offset + len)` 的物理磁盘块（Linux punch hole）；非 Linux 或未开
    /// `remote-hole` feature 退化为 no-op。只释放块，不改动 sidecar 有效区间；
    /// 区间失效登记由 [`Self::evict`] 先行完成。
    pub fn punch_hole(&mut self, offset: usize, len: usize) -> Result<()> {
        #[cfg(all(target_os = "linux", feature = "remote-hole"))]
        {
            use std::os::unix::io::AsRawFd;
            let mode = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
            let rc =
                unsafe { libc::fallocate(self.file.as_raw_fd(), mode, offset as i64, len as i64) };
            if rc != 0 {
                return Err(FrameError::Format(format!(
                    "remote disk: punch hole failed at {offset}+{len}"
                )));
            }
        }
        let _ = (offset, len);
        Ok(())
    }

    /// 把有效区间重写回 sidecar（区间数量有限，整体覆写）。
    fn persist_span(&self) -> Result<()> {
        let mut text = String::new();
        for &(start, end) in self.span.spans() {
            text.push_str(&format!("{start}-{end}\n"));
        }
        std::fs::write(&self.span_path, text)
            .map_err(|err| FrameError::Format(format!("remote cache: sidecar {err}")))?;
        Ok(())
    }
}

// ===== cache =====
// 远程缓存装饰器：包一层 [`RemoteTransport`]，按有效区间去重回源，
// 缺段按块对齐预取扩窗、相邻缺段合并为单次 Range 请求；命中片段直接拷贝。
//
// 内存缓冲整包占位（洞填零，有效性以 span 为准）；可选挂 [`DiskCache`] 把回填区间落盘。
// 回源仍委托底层端口，端口隔离与错误传播口径不变。

/// 缓存 / 预取口径：块大小、相邻合并间隔、可选磁盘目录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachePolicy {
    /// 预取对齐块字节数；`0` 表示不扩窗，仅按缺段原样回源。
    pub chunk_bytes: usize,
    /// 相邻缺段间隔 ≤ 该值时合并为一次回源请求。
    pub merge_gap: usize,
    /// 磁盘稀疏缓存目录；`None` 仅内存缓存。
    pub disk_dir: Option<PathBuf>,
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self {
            chunk_bytes: 256 * 1024,
            merge_gap: 64 * 1024,
            disk_dir: None,
        }
    }
}

/// 内存缓存：有效区间 + 整包字节缓冲（洞为零，以 span 判有效）。
struct MemoryCache {
    span: SpanSet,
    bytes: Vec<u8>,
}

impl MemoryCache {
    fn new(total: usize) -> Self {
        Self {
            span: SpanSet::new(),
            bytes: vec![0u8; total],
        }
    }
}

/// 合并相邻 / 间隔 ≤ `gap` 的回源段。
fn coalesce_segments(mut segments: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if gap == 0 {
        return segments;
    }
    segments.sort_unstable_by_key(|(s, _)| *s);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (s, e) in segments {
        match out.last_mut() {
            Some(last) if s <= last.1 + gap => {
                last.1 = last.1.max(e);
            }
            _ => out.push((s, e)),
        }
    }
    out
}

/// 在途回源登记：发起者完成后唤醒等待方；等待方醒来先查内存覆盖，未覆盖则兜底自行回源。
struct Flight {
    done: Condvar,
    ready: Mutex<bool>,
}

impl Flight {
    fn new() -> Self {
        Self {
            done: Condvar::new(),
            ready: Mutex::new(false),
        }
    }
}

/// 带缓存的远程端口：回源委托 `source`，回填经内存层（可选磁盘层）。
pub struct CachedRemote {
    source: Arc<dyn super::RemoteTransport>,
    total: usize,
    policy: CachePolicy,
    cache: Mutex<MemoryCache>,
    disk: Mutex<Option<DiskCache>>,
    inflight: Mutex<HashMap<(usize, usize), Arc<Flight>>>,
}

impl CachedRemote {
    /// 装配缓存装饰器；`cache_key` 为对象稳定标识（磁盘文件名 stem），`disk_dir` 见 [`CachePolicy`]。
    pub fn wrap(
        source: Arc<dyn super::RemoteTransport>,
        policy: CachePolicy,
        cache_key: &str,
    ) -> Result<Arc<dyn super::RemoteTransport>> {
        let total = source.content_len()?;
        let disk = match &policy.disk_dir {
            Some(dir) => Some(DiskCache::open(dir, cache_key, total)?),
            None => None,
        };
        Ok(Arc::new(Self {
            source,
            total,
            policy,
            cache: Mutex::new(MemoryCache::new(total)),
            disk: Mutex::new(disk),
            inflight: Mutex::new(HashMap::new()),
        }))
    }

    /// 把缺段按块对齐扩窗到 `[lo, hi)`，裁剪在 `[0, total)` 内。
    fn expand_window(&self, start: usize, end: usize) -> (usize, usize) {
        let chunk = self.policy.chunk_bytes;
        if chunk == 0 {
            return (start, end.min(self.total));
        }
        let lo = (start / chunk) * chunk;
        let hi = end.div_ceil(chunk) * chunk;
        (lo, hi.min(self.total))
    }

    /// 回源一段并回填内存 / 磁盘层。
    fn fetch(&self, start: usize, end: usize) -> Result<()> {
        let len = end
            .checked_sub(start)
            .ok_or_else(|| FrameError::Format("remote cache: fetch overflow".into()))?;
        let mut scratch = vec![0u8; len];
        self.source.read_range(start, len, &mut scratch)?;

        let mut cache = self
            .cache
            .lock()
            .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
        cache.bytes[start..end].copy_from_slice(&scratch);
        cache.span.insert(start, end)?;

        if let Ok(mut guard) = self.disk.lock() {
            if let Some(disk) = guard.as_mut() {
                disk.write(start, &scratch)?;
            }
        }
        Ok(())
    }

    /// 并发同段回源去重：首个线程作为发起者回源，其余线程在途等待；发起者完成后等待方
    /// 命中内存，发起者失败则内存未覆盖，等待方兜底自行回源。
    fn fetch_deduped(&self, start: usize, end: usize) -> Result<()> {
        let key = (start, end);
        let (flight, initiator) = {
            let mut table = self
                .inflight
                .lock()
                .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
            match table.get(&key) {
                Some(flight) => (flight.clone(), false),
                None => {
                    let flight = Arc::new(Flight::new());
                    table.insert(key, flight.clone());
                    (flight, true)
                }
            }
        };

        if !initiator {
            let mut ready = flight
                .ready
                .lock()
                .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
            while !*ready {
                ready = flight
                    .done
                    .wait(ready)
                    .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
            }
            let covered = self
                .cache
                .lock()
                .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?
                .span
                .is_covered(start, end)?;
            return if covered {
                Ok(())
            } else {
                self.fetch(start, end)
            };
        }

        let result = self.fetch(start, end);
        {
            let mut ready = flight
                .ready
                .lock()
                .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
            *ready = true;
        }
        flight.done.notify_all();
        // 完成条目保留为同段快速路径：迟到线程见到 ready 即命中内存，不再二次回源；
        // 条目随装饰器释放，键为合并后的回源段，数量受 chunk 对齐约束。
        result
    }
}

impl super::RemoteTransport for CachedRemote {
    fn content_len(&self) -> Result<usize> {
        Ok(self.total)
    }

    fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = super::check_range(self.total, offset, len, out, "remote cache")?;

        // 计算内存缺段 → 先尝试磁盘回填 → 剩余段扩窗合并回源。
        let missing = {
            let cache = self
                .cache
                .lock()
                .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
            cache.span.missing(offset, end)
        };
        let mut still_missing: Vec<(usize, usize)> = Vec::new();
        for (s, e) in missing {
            let len = e - s;
            let mut buf = vec![0u8; len];
            let from_disk = self.read_from_disk(s, len, &mut buf).unwrap_or(false);
            if from_disk {
                let mut cache = self
                    .cache
                    .lock()
                    .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
                cache.bytes[s..e].copy_from_slice(&buf);
                cache.span.insert(s, e)?;
            } else {
                still_missing.push((s, e));
            }
        }
        if !still_missing.is_empty() {
            let expanded: Vec<(usize, usize)> = still_missing
                .into_iter()
                .map(|(s, e)| self.expand_window(s, e))
                .collect();
            for (s, e) in coalesce_segments(expanded, self.policy.merge_gap) {
                self.fetch_deduped(s, e)?;
            }
        }

        let cache = self
            .cache
            .lock()
            .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
        out.copy_from_slice(&cache.bytes[offset..end]);
        Ok(())
    }

    fn evict(&self, offset: usize, len: usize) -> Result<bool> {
        if len == 0 {
            return Ok(false);
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| FrameError::Format("remote cache: range overflow".into()))?;
        if end > self.total {
            return Err(FrameError::Format(
                "remote cache: range out of bounds".into(),
            ));
        }
        let mut cache = self
            .cache
            .lock()
            .map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))?;
        let covered = cache.span.is_covered(offset, end)?;
        cache.span.remove(offset, end)?;
        cache.bytes[offset..end].fill(0);

        if let Ok(mut guard) = self.disk.lock() {
            if let Some(disk) = guard.as_mut() {
                disk.evict(offset, len)?;
            }
        }
        Ok(covered)
    }
}

impl CachedRemote {
    /// 从磁盘缓存读一段；未覆盖 / 读取失败返回 `Ok(false)`，由上层回源。
    fn read_from_disk(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<bool> {
        let Ok(mut guard) = self.disk.lock() else {
            return Ok(false);
        };
        let Some(disk) = guard.as_mut() else {
            return Ok(false);
        };
        disk.read(offset, len, out)
    }
}

// ===== shard =====
// 跨片远程路由：把全局字节坐标映射到各分片端口；跨片区间自动切分到所属片，
// 按片内相对偏移读取后拼接进输出缓冲。分片表在装配期校验有序、连续、不重叠。

/// 分片装配输入：全局 `[start, end)` 区间与其远程 URL；门面据此逐片探测并包装缓存端口。
pub struct RemoteShardSource {
    pub start: usize,
    pub end: usize,
    pub url: String,
}

/// 一个分片：全局 `[start, end)` 区间与其远程端口。
pub struct ShardEntry {
    pub start: usize,
    pub end: usize,
    pub transport: Arc<dyn RemoteTransport>,
}

/// 分片路由表：按全局坐标转发到对应分片端口。
pub struct RemoteShardSet {
    shards: Vec<ShardEntry>,
    total: usize,
}

impl RemoteShardSet {
    /// 装配分片表；校验非空、按起始有序、区间连续不重叠。
    pub fn wrap(mut shards: Vec<ShardEntry>) -> Result<Arc<dyn RemoteTransport>> {
        if shards.is_empty() {
            return Err(FrameError::Format("remote shard: empty table".into()));
        }
        shards.sort_by_key(|s| s.start);
        let mut cursor = 0usize;
        for shard in &shards {
            if shard.start != cursor {
                return Err(FrameError::Format(format!(
                    "remote shard: gap or overlap at {} (expected {cursor})",
                    shard.start
                )));
            }
            if shard.end <= shard.start {
                return Err(FrameError::Format("remote shard: empty interval".into()));
            }
            cursor = shard.end;
        }
        let total = cursor;
        Ok(Arc::new(Self { shards, total }))
    }
}

impl RemoteTransport for RemoteShardSet {
    fn content_len(&self) -> Result<usize> {
        Ok(self.total)
    }

    fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = super::check_range(self.total, offset, len, out, "remote shard")?;

        let mut written = 0usize;
        for shard in &self.shards {
            let lo = offset.max(shard.start);
            let hi = end.min(shard.end);
            if lo >= hi {
                continue;
            }
            let rel = lo - shard.start;
            let part = hi - lo;
            shard
                .transport
                .read_range(rel, part, &mut out[written..written + part])?;
            written += part;
        }
        if written != len {
            return Err(FrameError::Format(
                "remote shard: incomplete coverage".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    mod spans_tests {
        use super::super::*;

        crate::rstest!(span_inserts_and_merges_adjacent_and_overlap, [] {
            let mut spans = SpanSet::new();
            spans.insert(0, 3).expect("span");
            spans.insert(3, 6).expect("adjacent merge");
            spans.insert(4, 8).expect("overlap merge");
            assert_eq!(spans.spans(), &[(0, 8)]);
        });

        crate::rstest!(span_missing_and_covered_partition_request, [] {
            let mut spans = SpanSet::new();
            spans.insert(2, 4).expect("span");
            spans.insert(7, 9).expect("span");
            assert_eq!(spans.missing(0, 10), &[(0, 2), (4, 7), (9, 10)]);
            assert!(!spans.is_covered(0, 10).expect("covered"));
            assert!(spans.is_covered(2, 4).expect("covered"));
        });

        crate::rstest!(span_rejects_invalid_range, [] {
            let mut spans = SpanSet::new();
            assert!(spans.insert(5, 2).is_err());
            assert!(!spans.missing(2, 5).is_empty() || spans.spans().is_empty());
        });

        crate::rstest!(span_empty_range_is_noop, [] {
            let mut spans = SpanSet::new();
            spans.insert(3, 3).expect("empty noop");
            assert!(spans.spans().is_empty());
        });

        crate::rstest!(span_remove_splits_covered_segment, [] {
            let mut spans = SpanSet::new();
            spans.insert(0, 8).expect("span");
            spans.remove(3, 5).expect("remove middle");
            assert_eq!(spans.spans(), &[(0, 3), (5, 8)]);
            spans.remove(0, 8).expect("remove all");
            assert!(spans.spans().is_empty());
            spans.remove(2, 2).expect("empty remove noop");
        });
    }
    mod disk_tests {
        use super::super::*;

        fn cache_path(tag: &str) -> std::path::PathBuf {
            std::env::temp_dir().join(format!("llm-remote-disk-{}-{}", tag, std::process::id()))
        }

        crate::rstest!(disk_cache_writes_reads_and_persists_span, [] {
            let dir = cache_path("roundtrip");
            let mut cache = DiskCache::open(&dir, "obj", 10).expect("open");
            cache.write(2, &[7, 8, 9]).expect("write");

            let mut out = [0u8; 3];
            assert!(cache.read(2, 3, &mut out).expect("hit"));
            assert_eq!(out, [7, 8, 9]);

            let mut miss = [0u8; 2];
            assert!(!cache.read(5, 2, &mut miss).expect("miss"));

            // 重开后 sidecar 恢复有效区间，命中依旧。
            let mut reopened = DiskCache::open(&dir, "obj", 10).expect("reopen");
            let mut again = [0u8; 3];
            assert!(reopened.read(2, 3, &mut again).expect("reopen hit"));
            assert_eq!(again, [7, 8, 9]);

            let _ = std::fs::remove_dir_all(&dir);
        });

        crate::rstest!(disk_cache_rejects_out_of_bounds, [] {
            let dir = cache_path("oob");
            let mut cache = DiskCache::open(&dir, "obj", 4).expect("open");
            assert!(cache.write(3, &[1, 2]).is_err());
            let _ = std::fs::remove_dir_all(&dir);
        });

        crate::rstest!(disk_cache_punch_hole_is_noop_off_linux, [] {
            let dir = cache_path("hole");
            let mut cache = DiskCache::open(&dir, "obj", 10).expect("open");
            cache.write(2, &[7, 8, 9]).expect("write");
            // 非 Linux / 未开 remote-hole 退化为 no-op；Linux 真回收路径不改动本口径。
            cache.punch_hole(2, 3).expect("hole");
            let _ = std::fs::remove_dir_all(&dir);
        });

        crate::rstest!(disk_cache_evict_deregisters_span_and_drops_hit, [] {
            let dir = cache_path("evict");
            let mut cache = DiskCache::open(&dir, "obj", 10).expect("open");
            cache.write(2, &[7, 8, 9]).expect("write");
            assert!(cache.evict(2, 3).expect("evict"));

            let mut miss = [0u8; 3];
            assert!(!cache.read(2, 3, &mut miss).expect("miss after evict"));

            // sidecar 已重写：重开后该段仍视为未覆盖，须回源。
            let mut reopened = DiskCache::open(&dir, "obj", 10).expect("reopen");
            assert!(!reopened.read(2, 3, &mut miss).expect("reopen miss"));
            let _ = std::fs::remove_dir_all(&dir);
        });
    }
    mod cache_tests {
        use super::super::*;
        use crate::std::remote::RemoteOwned;

        fn source(bytes: Vec<u8>) -> Arc<dyn crate::std::remote::RemoteTransport> {
            Arc::new(RemoteOwned::new(bytes))
        }

        /// 计数回源桩：统计底层 `read_range` 调用次数，验证去重 / 预取命中。
        struct CounterRemote {
            bytes: Vec<u8>,
            calls: Mutex<u32>,
        }

        impl CounterRemote {
            fn calls(&self) -> u32 {
                *self.calls.lock().unwrap_or_else(|e| e.into_inner())
            }
        }

        impl crate::std::remote::RemoteTransport for CounterRemote {
            fn content_len(&self) -> Result<usize> {
                Ok(self.bytes.len())
            }

            fn read_range(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
                *self
                    .calls
                    .lock()
                    .map_err(|e| FrameError::Format(e.to_string()))? += 1;
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| FrameError::Format("remote cache test: overflow".into()))?;
                out.copy_from_slice(&self.bytes[offset..end]);
                Ok(())
            }
        }

        crate::rstest!(cache_serves_from_memory_after_first_fetch, [] {
            let policy = CachePolicy {
                chunk_bytes: 0,
                merge_gap: 0,
                disk_dir: None,
            };
            let cached = CachedRemote::wrap(source(vec![1, 2, 3, 4, 5, 6]), policy, "obj")
                .expect("cached");
            let mut out = [0u8; 3];
            cached.read_range(2, 3, &mut out).expect("read");
            assert_eq!(out, [3, 4, 5]);
        });

        crate::rstest!(cache_dedups_repeat_read_without_refetch, [] {
            let policy = CachePolicy {
                chunk_bytes: 0,
                merge_gap: 0,
                disk_dir: None,
            };
            let counter = Arc::new(CounterRemote {
                bytes: vec![0u8; 16],
                calls: Mutex::new(0),
            });
            let cached = CachedRemote::wrap(counter.clone(), policy, "obj").expect("cached");
            let mut out = [0u8; 2];
            cached.read_range(2, 2, &mut out).expect("first");
            cached.read_range(2, 2, &mut out).expect("second");
            assert_eq!(counter.calls(), 1);
        });

        crate::rstest!(cache_prefetch_window_covers_adjacent_read, [] {
            let policy = CachePolicy {
                chunk_bytes: 8,
                merge_gap: 0,
                disk_dir: None,
            };
            let counter = Arc::new(CounterRemote {
                bytes: vec![9u8; 16],
                calls: Mutex::new(0),
            });
            let cached = CachedRemote::wrap(counter.clone(), policy, "obj").expect("cached");
            let mut first = [0u8; 2];
            cached.read_range(3, 2, &mut first).expect("first");
            // 预取窗口对齐到 [0, 8)，相邻偏移 7 落在窗口内，二次读取不再回源。
            let mut adjacent = [0u8; 1];
            cached.read_range(7, 1, &mut adjacent).expect("adjacent");
            assert_eq!(adjacent, [9]);
            assert_eq!(counter.calls(), 1);
        });

        crate::rstest!(cache_merge_segments_coalesces_within_gap, [] {
            let merged = coalesce_segments(vec![(0, 2), (5, 7)], 10);
            assert_eq!(merged, vec![(0, 7)]);
            let split = coalesce_segments(vec![(0, 2), (20, 22)], 10);
            assert_eq!(split, vec![(0, 2), (20, 22)]);
        });

        crate::rstest!(cache_rejects_out_of_bounds, [] {
            let policy = CachePolicy::default();
            let cached = CachedRemote::wrap(source(vec![1, 2, 3]), policy, "obj").expect("cached");
            let mut bad = [0u8; 2];
            assert!(cached.read_range(2, 2, &mut bad).is_err());
        });

        crate::rstest!(cache_inflight_dedups_concurrent_same_range, [] {
            let policy = CachePolicy {
                chunk_bytes: 0,
                merge_gap: 0,
                disk_dir: None,
            };
            let counter = Arc::new(CounterRemote {
                bytes: vec![7u8; 64],
                calls: Mutex::new(0),
            });
            let cached = CachedRemote::wrap(counter.clone(), policy, "obj").expect("cached");
            let mut handles = Vec::new();
            for _ in 0..8 {
                let cached = cached.clone();
                handles.push(std::thread::spawn(move || {
                    let mut out = [0u8; 4];
                    cached.read_range(10, 4, &mut out).expect("concurrent read");
                    out
                }));
            }
            let mut seen = Vec::new();
            for handle in handles {
                seen.push(handle.join().expect("join"));
            }
            assert!(seen.iter().all(|out| *out == [7u8; 4]));
            // 8 线程同段并发：仅首个发起回源，其余在途等待后命中内存。
            assert_eq!(counter.calls(), 1);
        });

        crate::rstest!(cache_reads_back_from_disk_on_second_wrap, [] {
            let dir = std::env::temp_dir().join(format!(
                "llm-remote-disk-cache-{}",
                std::process::id()
            ));
            let policy = CachePolicy {
                chunk_bytes: 0,
                merge_gap: 0,
                disk_dir: Some(dir.clone()),
            };
            let source1 = Arc::new(CounterRemote {
                bytes: vec![3u8; 16],
                calls: Mutex::new(0),
            });
            let first = CachedRemote::wrap(source1.clone(), policy.clone(), "diskobj")
                .expect("first");
            let mut out = [0u8; 4];
            first.read_range(2, 4, &mut out).expect("first read");
            assert_eq!(out, [3; 4]);
            assert_eq!(source1.calls(), 1);

            // 新装饰器内存为空，挂同一磁盘目录与对象键；同段从磁盘回填，不回第二源。
            let source2 = Arc::new(CounterRemote {
                bytes: vec![9u8; 16],
                calls: Mutex::new(0),
            });
            let second = CachedRemote::wrap(source2.clone(), policy, "diskobj").expect("second");
            let mut again = [0u8; 4];
            second.read_range(2, 4, &mut again).expect("second read");
            assert_eq!(again, [3; 4]);
            assert_eq!(source2.calls(), 0);
            let _ = std::fs::remove_dir_all(&dir);
        });

        crate::rstest!(cache_evict_drops_memory_hit_and_refetches, [] {
            let policy = CachePolicy {
                chunk_bytes: 0,
                merge_gap: 0,
                disk_dir: None,
            };
            let counter = Arc::new(CounterRemote {
                bytes: vec![5u8; 16],
                calls: Mutex::new(0),
            });
            let cached = CachedRemote::wrap(counter.clone(), policy, "obj").expect("cached");

            let mut out = [0u8; 4];
            cached.read_range(2, 4, &mut out).expect("first");
            assert_eq!(counter.calls(), 1);

            assert!(cached.evict(2, 4).expect("evict"));
            cached.read_range(2, 4, &mut out).expect("refetch");
            assert_eq!(out, [5; 4]);
            assert_eq!(counter.calls(), 2);
        });
    }
    mod shard_tests {
        use super::super::*;
        use crate::std::remote::RemoteOwned;

        crate::rstest!(shard_routes_within_single_shard, [] {
            let set = RemoteShardSet::wrap(vec![
                ShardEntry {
                    start: 0,
                    end: 3,
                    transport: Arc::new(RemoteOwned::new(vec![1, 2, 3])),
                },
                ShardEntry {
                    start: 3,
                    end: 6,
                    transport: Arc::new(RemoteOwned::new(vec![4, 5, 6])),
                },
            ])
            .expect("shard set");

            let mut out = [0u8; 2];
            set.read_range(1, 2, &mut out).expect("within first");
            assert_eq!(out, [2, 3]);

            let mut cross = [0u8; 3];
            set.read_range(2, 3, &mut cross).expect("cross shard");
            assert_eq!(cross, [3, 4, 5]);
            assert_eq!(set.content_len().expect("total"), 6);
        });

        crate::rstest!(shard_rejects_gap_overlap_and_oob, [] {
            let gap = RemoteShardSet::wrap(vec![
                ShardEntry {
                    start: 0,
                    end: 2,
                    transport: Arc::new(RemoteOwned::new(vec![1, 2])),
                },
                ShardEntry {
                    start: 3,
                    end: 5,
                    transport: Arc::new(RemoteOwned::new(vec![3, 4])),
                },
            ]);
            assert!(gap.is_err());

            let set = RemoteShardSet::wrap(vec![ShardEntry {
                start: 0,
                end: 3,
                transport: Arc::new(RemoteOwned::new(vec![1, 2, 3])),
            }])
            .expect("single");
            let mut bad = [0u8; 2];
            assert!(set.read_range(2, 2, &mut bad).is_err());
        });
    }
}
