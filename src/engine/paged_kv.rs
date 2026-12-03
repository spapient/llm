//! 分页 KV 缓存（PagedAttention）。
//!
//! 对照 vLLM：KV 池切成固定大小的物理块；每请求维护逻辑块 → 物理块的块表，
//! 物理块不必连续；块按需分配，最后一块的未填充部分是唯一内部碎片。
//! 块带引用计数：前缀共享 / 并行采样 / fork 时多表指向同一物理块，纯共享引用语义；
//! 写时复制（CoW）属 P2 接线边界，骨架期 fork 即共享同一物理块表。引用计数归零才归还空闲池。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Copy, Debug)]
pub struct PagedKvConfig {
    pub block_size: usize,
    pub num_blocks: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
}

impl PagedKvConfig {
    /// 单块字节数：2(K/V) · block_size · heads · head_dim · layers · dtype 字节。
    /// 连乘溢出时返回错误，不回绕。
    pub fn block_bytes(&self) -> Result<usize> {
        let elem = self.dtype.scalar_bytes().max(1);
        let bytes = 2usize
            .checked_mul(self.block_size)
            .and_then(|v| v.checked_mul(self.num_kv_heads))
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(self.num_layers))
            .and_then(|v| v.checked_mul(elem))
            .ok_or_else(|| FrameError::InvalidState("paged kv block_bytes overflow".into()))?;
        Ok(bytes)
    }
}

/// 单请求的块表与已填充 token 数（同键状态内聚，避免双表同步漂移）。
#[derive(Clone, Debug, Default)]
struct ReqEntry {
    table: Vec<usize>,
    filled: usize,
}

#[derive(Clone, Debug)]
pub struct PagedKvManager {
    config: PagedKvConfig,
    /// 空闲物理块队列。
    free: VecDeque<usize>,
    /// 物理块引用计数；归零归还空闲池。
    refcount: HashMap<usize, usize>,
    /// 请求 id → 块表与填充进度。
    entries: HashMap<u64, ReqEntry>,
}

impl PagedKvManager {
    pub fn new(config: PagedKvConfig) -> Self {
        Self {
            free: (0..config.num_blocks).collect(),
            refcount: HashMap::new(),
            entries: HashMap::new(),
            config,
        }
    }

    pub fn available(&self) -> usize {
        self.free.len()
    }

    /// 为请求追加 `tokens` 个 token 的块；不足返回 OOM。
    pub fn alloc(&mut self, req: u64, tokens: usize) -> Result<Vec<usize>> {
        let entry = self.entries.entry(req).or_default();
        let next = entry
            .filled
            .checked_add(tokens)
            .ok_or_else(|| FrameError::InvalidState("token count overflow".into()))?;
        let needed_blocks = next.div_ceil(self.config.block_size);
        let block_bytes = self.config.block_bytes()?;
        let mut allocated = Vec::new();

        while entry.table.len() < needed_blocks {
            let block = self.free.pop_front().ok_or(FrameError::OutOfMemory {
                requested: block_bytes,
                available: 0,
            })?;
            self.refcount.insert(block, 1);
            entry.table.push(block);
            allocated.push(block);
        }
        entry.filled = next;
        Ok(allocated)
    }

    /// fork：源请求块表共享（引用计数 +1）。目标必须不存在，且不得与源同键；
    /// 覆盖既有目标会漏减旧块引用，自拷贝会虚增计数永不归还。CoW 写时复制留 P2。
    pub fn fork(&mut self, src: u64, dst: u64) -> Result<()> {
        if src == dst {
            return Err(FrameError::InvalidState(format!(
                "fork source {src} equals destination"
            )));
        }
        if self.entries.contains_key(&dst) {
            return Err(FrameError::InvalidState(format!(
                "fork destination {dst} already exists"
            )));
        }
        let source = self
            .entries
            .get(&src)
            .cloned()
            .ok_or_else(|| FrameError::NotFound(format!("request {src}")))?;
        for &block in &source.table {
            *self.refcount.entry(block).or_insert(0) += 1;
        }
        self.entries.insert(dst, source);
        Ok(())
    }

    /// 释放请求块：引用计数递减，归零归还空闲池。
    pub fn free(&mut self, req: u64) {
        if let Some(entry) = self.entries.remove(&req) {
            for block in entry.table {
                let rc = self.refcount.entry(block).or_insert(0);
                *rc -= 1;
                if *rc == 0 {
                    self.refcount.remove(&block);
                    self.free.push_back(block);
                }
            }
        }
    }

    /// 每 token 的物理槽位映射：`(block_id, slot_in_block)`。
    pub fn slot_map(&self, req: u64) -> Vec<(usize, usize)> {
        let Some(entry) = self.entries.get(&req) else {
            return Vec::new();
        };
        let filled = entry.filled;
        let mut slots = Vec::with_capacity(filled);
        for (token_idx, &block) in entry.table.iter().enumerate() {
            let base = token_idx * self.config.block_size;
            for off in 0..self.config.block_size {
                if base + off >= filled {
                    break;
                }
                slots.push((block, off));
            }
        }
        slots
    }

    pub fn table(&self, req: u64) -> Option<&[usize]> {
        self.entries.get(&req).map(|e| e.table.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(num_blocks: usize) -> PagedKvConfig {
        PagedKvConfig {
            block_size: 4,
            num_blocks,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            dtype: DType::F32,
        }
    }

    crate::rstest!(block_bytes_checked, [] {
        // 2(K/V) · block 4 · heads 1 · head_dim 1 · layers 1 · f32 4B = 32B。
        assert_eq!(config(4).block_bytes().expect("block bytes"), 32);
    });

    crate::rstest!(block_bytes_scales_with_dtype, [] {
        // 同一拓扑下字节数随标量宽度派生：f32 4B → 32B；FP8 / I8 1B → 8B。
        let mut f32 = config(4);
        f32.dtype = DType::F32;
        assert_eq!(f32.block_bytes().expect("block bytes"), 32);
        let mut fp8 = config(4);
        fp8.dtype = DType::F8E4M3;
        assert_eq!(fp8.block_bytes().expect("block bytes"), 8);
        let mut i8 = config(4);
        i8.dtype = DType::I8;
        assert_eq!(i8.block_bytes().expect("block bytes"), 8);
    });

    crate::rstest!(alloc_rounds_up_to_blocks, [] {
        let mut manager = PagedKvManager::new(config(4));
        let blocks = manager.alloc(1, 5).expect("alloc");
        assert_eq!(blocks.len(), 2);
        assert_eq!(manager.available(), 2);
        assert_eq!(manager.slot_map(1).len(), 5);
    });

    crate::rstest!(fork_shares_block_until_both_freed, [] {
        let mut manager = PagedKvManager::new(config(2));
        manager.alloc(1, 4).expect("alloc src");
        manager.fork(1, 2).expect("fork");
        manager.free(1);
        // 源释放后目标仍持有同一块，已分配块不得归还；未占用块仍在空闲池。
        assert_eq!(manager.available(), 1);
        assert_eq!(manager.table(2).expect("dst table").len(), 1);
        manager.free(2);
        assert_eq!(manager.available(), 2);
    });

    crate::rstest!(alloc_oom_when_pool_exhausted, [] {
        let mut manager = PagedKvManager::new(config(1));
        assert!(manager.alloc(1, 8).is_err());
    });

    crate::rstest!(fork_rejects_self_copy_and_existing_dst, [] {
        let mut manager = PagedKvManager::new(config(4));
        manager.alloc(1, 4).expect("alloc src");
        // 自拷贝：引用计数虚增，块永不归还，直接拒绝。
        assert!(manager.fork(1, 1).is_err());
        // 目标已存在：覆盖会漏减旧块引用，先释放旧表再 fork。
        manager.alloc(2, 4).expect("alloc dst");
        assert!(manager.fork(1, 2).is_err());
        manager.free(2);
        assert!(manager.fork(1, 2).is_ok());
    });

    crate::rstest!(fork_unknown_source_rejected, [] {
        let mut manager = PagedKvManager::new(config(4));
        assert!(manager.fork(99, 2).is_err());
    });

    crate::rstest!(free_recycles_single_owner_block_to_pool, [] {
        let mut manager = PagedKvManager::new(config(4));
        manager.alloc(1, 5).expect("alloc");
        assert_eq!(manager.available(), 2);
        manager.free(1);
        // 独占块引用计数归零，全部归还空闲池。
        assert_eq!(manager.available(), 4);
        assert!(manager.table(1).is_none());
    });

    crate::rstest!(slot_map_maps_block_and_in_block_offset, [] {
        let mut manager = PagedKvManager::new(config(4));
        manager.alloc(1, 5).expect("alloc");
        let slots = manager.slot_map(1);
        assert_eq!(
            slots,
            vec![
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 0),
            ]
        );
    });

    crate::rstest!(unknown_request_has_empty_table_and_slots, [] {
        let manager = PagedKvManager::new(config(4));
        assert!(manager.table(99).is_none());
        assert!(manager.slot_map(99).is_empty());
    });

    crate::rstest!(alloc_appends_additional_blocks_on_second_call, [] {
        let mut manager = PagedKvManager::new(config(4));
        manager.alloc(1, 3).expect("first alloc");
        assert_eq!(manager.table(1).expect("table").len(), 1);
        // 追加到 6 token：复用首块，按需补第二块，不重分配已有块。
        manager.alloc(1, 3).expect("second alloc");
        assert_eq!(manager.table(1).expect("table").len(), 2);
        assert_eq!(manager.slot_map(1).len(), 6);
    });

    crate::rstest!(free_unknown_request_is_silent_noop, [] {
        let mut manager = PagedKvManager::new(config(4));
        manager.alloc(1, 4).expect("alloc");
        let before = manager.available();
        manager.free(99);
        assert_eq!(manager.available(), before);
    });
}
