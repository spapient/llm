//! 跨片远程路由：把全局字节坐标映射到各分片端口；跨片区间自动切分到所属片，
//! 按片内相对偏移读取后拼接进输出缓冲。分片表在装配期校验有序、连续、不重叠。

use super::RemoteTransport;
use crate::std::error::{FrameError, Result};
use std::sync::Arc;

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
        if out.len() != len {
            return Err(FrameError::Format(format!(
                "remote shard: capacity {} != {len}",
                out.len()
            )));
        }
        if len == 0 {
            return Ok(());
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| FrameError::Format("remote shard: range overflow".into()))?;
        if end > self.total {
            return Err(FrameError::Format(
                "remote shard: range out of bounds".into(),
            ));
        }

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
    use super::super::RemoteOwned;
    use super::*;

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
