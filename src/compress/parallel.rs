//! 块级独立流并行聚合：切块、块表索引与并发调度，熵内核复用 rANS。

use super::rans::{decode_rans, pick_entropy};
use super::wire::{
    put_u32_le, put_u8, read_u32_le, read_u8, size_mismatch, trailing, unknown_mark,
};
use crate::std::error::{FrameError, Result};
use std::thread;

const KIND_RANS: u8 = 0;
const KIND_STORE: u8 = 1;

/// 并行聚合装配边界；字段均为输入，不在调度器内回退硬编码策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressParallelConfig {
    enabled: bool,
    block_size: usize,
    min_parallel: usize,
    max_workers: usize,
}

impl Default for CompressParallelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            block_size: 64 * 1024,
            min_parallel: 256 * 1024,
            max_workers: 0,
        }
    }
}

impl CompressParallelConfig {
    pub const MAX_WORKERS: usize = 64;

    fn validate(block_size: usize, min_parallel: usize, max_workers: usize) -> Result<()> {
        if block_size == 0 || min_parallel == 0 || max_workers > Self::MAX_WORKERS {
            return Err(FrameError::Format(format!(
                "compress parallel: invalid boundary block_size={block_size} min_parallel={min_parallel} max_workers={max_workers}"
            )));
        }
        Ok(())
    }

    pub fn new(block_size: usize, min_parallel: usize, max_workers: usize) -> Result<Self> {
        Self::from_fields(true, block_size, min_parallel, max_workers)
    }

    pub(crate) fn from_fields(
        enabled: bool,
        block_size: usize,
        min_parallel: usize,
        max_workers: usize,
    ) -> Result<Self> {
        Self::validate(block_size, min_parallel, max_workers)?;
        Ok(Self {
            enabled,
            block_size,
            min_parallel,
            max_workers,
        })
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }
    #[must_use]
    pub fn block_size(&self) -> usize {
        self.block_size
    }
    #[must_use]
    pub fn min_parallel(&self) -> usize {
        self.min_parallel
    }
    #[must_use]
    pub fn max_workers(&self) -> usize {
        self.max_workers
    }
}

/// 解码块条目：载荷偏移、压缩长、原始长与块类型。
struct BlockEntry {
    payload_off: usize,
    comp_len: usize,
    orig_len: usize,
    kind: u8,
}

fn plan(src: &[u8], block_size: usize) -> Vec<(usize, usize)> {
    (0..src.len())
        .step_by(block_size)
        .map(|at| (at, block_size.min(src.len() - at)))
        .collect()
}

/// 并发 worker 数：自动取可用并行度，再与块数、上限取小；`max_workers=0` 为自动。
fn worker_count(blocks: usize, max_workers: usize) -> usize {
    if blocks <= 1 {
        return 1;
    }
    let auto = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let cap = if max_workers == 0 { auto } else { max_workers };
    cap.min(blocks).max(1)
}

fn join_or_resume<T>(handle: thread::ScopedJoinHandle<'_, T>) -> T {
    match handle.join() {
        Ok(value) => value,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// 编码单块：rANS 帧严格更小时走熵编码，否则原样存储。返回 `(kind, body)`。
fn encode_block(block: &[u8]) -> (u8, Vec<u8>) {
    let (entropy, body) = pick_entropy(block);
    (if entropy { KIND_RANS } else { KIND_STORE }, body)
}

/// 编码为聚合帧体（不含外层标记）；不足并行条件或单块时返回 `None`。
pub(crate) fn encode_parallel(src: &[u8], config: &CompressParallelConfig) -> Option<Vec<u8>> {
    if src.len() < config.min_parallel {
        return None;
    }
    let ranges = plan(src, config.block_size);
    if ranges.len() < 2 {
        return None;
    }

    let blocks: Vec<&[u8]> = ranges.iter().map(|&(at, len)| &src[at..at + len]).collect();
    let workers = worker_count(blocks.len(), config.max_workers());

    let blocks = &blocks;
    let encoded: Vec<Option<(u8, Vec<u8>)>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                scope.spawn(move || {
                    (worker..blocks.len())
                        .step_by(workers)
                        .map(|index| (index, encode_block(blocks[index])))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut owned: Vec<Option<(u8, Vec<u8>)>> = (0..blocks.len()).map(|_| None).collect();
        for handle in handles {
            for (index, block) in join_or_resume(handle) {
                owned[index] = Some(block);
            }
        }
        owned
    });

    // 任一槽位未回填属调度不变量破坏；退化为单块路径，不产出错位聚合帧。
    let encoded = encoded
        .into_iter()
        .collect::<Option<Vec<(u8, Vec<u8>)>>>()?;
    let mut payload_len = 0usize;
    let entries: Vec<(u32, u32, u8)> = ranges
        .iter()
        .zip(&encoded)
        .map(|(&(_, len), (kind, body))| {
            payload_len += body.len();
            (
                u32::try_from(body.len()).unwrap_or(u32::MAX),
                u32::try_from(len).unwrap_or(u32::MAX),
                *kind,
            )
        })
        .collect();

    let meta = 4 + entries.len() * (4 + 4 + 1);
    let mut out = Vec::with_capacity(meta + payload_len);
    put_u32_le(&mut out, u32::try_from(entries.len()).unwrap_or(u32::MAX));
    for &(comp_len, orig_len, kind) in &entries {
        put_u32_le(&mut out, orig_len);
        put_u32_le(&mut out, comp_len);
        put_u8(&mut out, kind);
    }
    for (_, body) in &encoded {
        out.extend_from_slice(body);
    }
    Some(out)
}

/// 解码聚合帧体到 `dst`；`dst` 长度即期望原长。
pub(crate) fn decode_parallel(body: &[u8], dst: &mut [u8]) -> Result<()> {
    let mut cur = body;
    let block_count = read_u32_le(&mut cur)? as usize;

    // 每条目元数据 9 字节；预留容量按剩余字节上界截断，拒绝超大计数过量预留。
    let meta_cap = cur.len() / 9;
    let mut entries: Vec<BlockEntry> = Vec::with_capacity(block_count.min(meta_cap));
    let mut payload_off = 0usize;
    let mut total_orig = 0usize;
    for _ in 0..block_count {
        let orig_len = read_u32_le(&mut cur)? as usize;
        let comp_len = read_u32_le(&mut cur)? as usize;
        let kind = read_u8(&mut cur)?;
        total_orig = total_orig.checked_add(orig_len).ok_or_else(|| {
            FrameError::Format("compress parallel: original length overflow".into())
        })?;
        let next_off = payload_off.checked_add(comp_len).ok_or_else(|| {
            FrameError::Format("compress parallel: payload offset overflow".into())
        })?;
        entries.push(BlockEntry {
            payload_off,
            comp_len,
            orig_len,
            kind,
        });
        payload_off = next_off;
    }

    if total_orig != dst.len() {
        return Err(size_mismatch(total_orig, dst.len()));
    }
    if cur.len() != payload_off {
        return Err(trailing(cur.len()));
    }
    let payload = cur;

    // 前缀原始长：各块在 dst 中的起始偏移，解码前一次算定。
    let dst_off: Vec<usize> = {
        let mut off = 0usize;
        entries
            .iter()
            .map(|entry| {
                let start = off;
                off += entry.orig_len;
                start
            })
            .collect()
    };

    let workers = worker_count(block_count, 0);
    let entries = &entries;
    let dst_off = &dst_off;
    let payload = &payload;
    let outputs: Vec<(usize, Result<Vec<u8>>)> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                scope.spawn(move || {
                    (worker..block_count)
                        .step_by(workers)
                        .map(|index| {
                            let entry = &entries[index];
                            let body =
                                &payload[entry.payload_off..entry.payload_off + entry.comp_len];
                            let decoded = match entry.kind {
                                KIND_RANS => {
                                    let mut out = vec![0u8; entry.orig_len];
                                    decode_rans(body, &mut out).map(|()| out)
                                }
                                KIND_STORE => {
                                    if body.len() != entry.orig_len {
                                        Err(size_mismatch(body.len(), entry.orig_len))
                                    } else {
                                        Ok(body.to_vec())
                                    }
                                }
                                other => Err(unknown_mark(other)),
                            };
                            (index, decoded)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut owned: Vec<(usize, Result<Vec<u8>>)> = Vec::with_capacity(block_count);
        for handle in handles {
            owned.extend(join_or_resume(handle));
        }
        owned
    });

    for (index, decoded) in outputs {
        let block = decoded?;
        let entry = &entries[index];
        dst[dst_off[index]..dst_off[index] + entry.orig_len].copy_from_slice(&block);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::support::{random, skew};

    crate::rstest!(parallel_default_valid, [] {
        let cfg = CompressParallelConfig::default();
        assert!(cfg.enabled());
        assert_eq!(cfg.block_size(), 64 * 1024);
        assert_eq!(cfg.min_parallel(), 256 * 1024);
        assert_eq!(cfg.max_workers(), 0);
    });

    crate::rstest!(parallel_rejects_zero_boundaries, [] {
        assert!(CompressParallelConfig::new(0, 256, 2).is_err());
        assert!(CompressParallelConfig::new(1024, 0, 2).is_err());
        assert!(CompressParallelConfig::new(1024, 256, 100).is_err());
    });

    crate::rstest!(parallel_roundtrips_multi_block, [] {
        let cfg = CompressParallelConfig::new(1024, 512, 2).expect("boundaries valid");
        let bytes = skew(4096);
        let body = encode_parallel(&bytes, &cfg).expect("aggregate body produced");
        let mut out = vec![0u8; bytes.len()];
        decode_parallel(&body, &mut out).expect("aggregate decodes");
        assert_eq!(out, bytes);
    });

    crate::rstest!(parallel_decodes_blocks_in_index_order, [] {
        // 每块填专属标记：并行调度若按完成序而非块索引回填，区块标记会错位。
        let cfg = CompressParallelConfig::new(256, 512, 4).expect("boundaries valid");
        let mut bytes = Vec::with_capacity(1024);
        for block in 0..4u8 {
            bytes.extend(std::iter::repeat_n(block + 1, 256));
        }
        let body = encode_parallel(&bytes, &cfg).expect("aggregate body produced");
        let mut out = vec![0u8; bytes.len()];
        decode_parallel(&body, &mut out).expect("aggregate decodes");
        for (index, &value) in out.iter().enumerate() {
            let expected = (index / 256) as u8 + 1;
            assert_eq!(value, expected, "block {} shuffled", index / 256);
        }
    });

    crate::rstest!(parallel_mixed_kinds_roundtrip, [] {
        let cfg = CompressParallelConfig::new(777, 256, 4).expect("boundaries valid");
        let bytes = random(0xABCDEF, 3000);
        let body = encode_parallel(&bytes, &cfg).expect("aggregate body produced");
        let mut out = vec![0u8; bytes.len()];
        decode_parallel(&body, &mut out).expect("mixed aggregate decodes");
        assert_eq!(out, bytes);
    });

    crate::rstest!(parallel_huge_block_count_rejected, [] {
        let mut body = Vec::new();
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut out = Vec::new();
        assert!(decode_parallel(&body, &mut out).is_err());
    });

    crate::rstest!(parallel_unknown_block_kind_rejected, [] {
        let mut body = Vec::new();
        body.extend_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.push(9);
        let mut out = Vec::new();
        assert!(decode_parallel(&body, &mut out).is_err());
    });
}
