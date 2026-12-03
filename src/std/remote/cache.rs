//! 远程缓存装饰器：包一层 [`RemoteTransport`]，按有效区间去重回源，
//! 缺段按块对齐预取扩窗、相邻缺段合并为单次 Range 请求；命中片段直接拷贝。
//!
//! 内存缓冲整包占位（洞填零，有效性以 span 为准）；可选挂 [`DiskCache`] 把回填区间落盘。
//! 回源仍委托底层端口，端口隔离与错误传播口径不变。

use super::disk::DiskCache;
use super::spans::SpanSet;
use crate::std::error::{FrameError, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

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
        if out.len() != len {
            return Err(FrameError::Format(format!(
                "remote cache: capacity {} != {len}",
                out.len()
            )));
        }
        if len == 0 {
            return Ok(());
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| FrameError::Format("remote cache: range overflow".into()))?;
        if end > self.total {
            return Err(FrameError::Format(
                "remote cache: range out of bounds".into(),
            ));
        }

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

#[cfg(test)]
mod tests {
    use super::super::RemoteOwned;
    use super::*;

    fn source(bytes: Vec<u8>) -> Arc<dyn super::super::RemoteTransport> {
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

    impl super::super::RemoteTransport for CounterRemote {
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
}
