//! 磁盘稀疏缓存：按目标键在缓存目录建二进制文件，随机写回填已取区间；
//! 有效字节区间经 sidecar 文件持久化，区分稀疏洞（未取过、读回零）与真实零字节。
//!
//! 文件本身天然稀疏：未写洞在多数文件系统不占数据块；Linux 可选 punch hole 回收，
//! 非 Linux 退化为普通文件，逻辑口径不变。本模块为 std 叶子，不回引存储 / 上层。

use super::spans::SpanSet;
use crate::std::error::{FrameError, Result};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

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

    /// 回收 `[offset, offset + len)` 的物理磁盘块（Linux punch hole）；非 Linux 或未开
    /// `remote-hole` feature 退化为 no-op。洞回收只释放块，不改动 sidecar 有效区间；
    /// 淘汰路径须先登记区间失效再调用本方法。
    #[allow(dead_code)] // 预留缓存淘汰 / 换出切口；调用方随 LRU 淘汰器后续接线。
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
