//! 分页 KV 缓存（PagedAttention）。
//!
//! 对照 vLLM：KV 池切成固定大小的物理块；每请求维护逻辑块 → 物理块的块表，
//! 物理块不必连续；块按需分配，最后一块的未填充部分是唯一内部碎片。
//! 块带引用计数：前缀共享 / 并行采样 / fork 时多表指向同一物理块，
//! 写时复制；引用计数归零才归还空闲池。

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
    pub fn block_bytes(&self) -> usize {
        2 * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * self.num_layers
            * self.dtype.scalar_bytes().max(1)
    }
}

/// 物理块池：空闲块链表 + 引用计数。
#[derive(Clone, Debug, Default)]
pub struct BlockPool {
    free: VecDeque<usize>,
    refcount: HashMap<usize, usize>,
}

#[derive(Clone, Debug)]
pub struct PagedKvManager {
    config: PagedKvConfig,
    pool: BlockPool,
    /// 请求 id → 物理块表。
    tables: HashMap<u64, Vec<usize>>,
    /// 请求已填充 token 数。
    filled: HashMap<u64, usize>,
}

impl PagedKvManager {
    pub fn new(config: PagedKvConfig) -> Self {
        let pool = BlockPool {
            free: (0..config.num_blocks).collect(),
            ..Default::default()
        };
        Self {
            config,
            pool,
            tables: HashMap::new(),
            filled: HashMap::new(),
        }
    }

    pub fn available(&self) -> usize {
        self.pool.free.len()
    }

    /// 为请求追加 `tokens` 个 token 的块；不足返回 OOM。
    pub fn alloc(&mut self, req: u64, tokens: usize) -> Result<Vec<usize>> {
        let filled = *self.filled.get(&req).unwrap_or(&0);
        let needed_blocks = (filled + tokens).div_ceil(self.config.block_size);
        let table = self.tables.entry(req).or_default();
        let mut allocated = Vec::new();

        while table.len() < needed_blocks {
            let block = self.pool.free.pop_front().ok_or(FrameError::OutOfMemory {
                requested: self.config.block_bytes(),
                available: 0,
            })?;
            self.pool.refcount.insert(block, 1);
            table.push(block);
            allocated.push(block);
        }
        *self.filled.entry(req).or_insert(0) = filled + tokens;
        Ok(allocated)
    }

    /// fork：源请求块表共享（引用计数 +1），目标随后写时复制。
    pub fn fork(&mut self, src: u64, dst: u64) -> Result<()> {
        let src_table = self
            .tables
            .get(&src)
            .cloned()
            .ok_or_else(|| FrameError::NotFound(format!("request {src}")))?;
        for &block in &src_table {
            *self.pool.refcount.entry(block).or_insert(0) += 1;
        }
        self.tables.insert(dst, src_table);
        self.filled
            .insert(dst, *self.filled.get(&src).unwrap_or(&0));
        Ok(())
    }

    /// 释放请求块：引用计数递减，归零归还空闲池。
    pub fn free(&mut self, req: u64) {
        if let Some(table) = self.tables.remove(&req) {
            for block in table {
                let rc = self.pool.refcount.entry(block).or_insert(0);
                *rc -= 1;
                if *rc == 0 {
                    self.pool.refcount.remove(&block);
                    self.pool.free.push_back(block);
                }
            }
        }
        self.filled.remove(&req);
    }

    /// 每 token 的物理槽位映射：`(block_id, slot_in_block)`。
    pub fn slot_map(&self, req: u64) -> Vec<(usize, usize)> {
        let Some(table) = self.tables.get(&req) else {
            return Vec::new();
        };
        let filled = *self.filled.get(&req).unwrap_or(&0);
        let mut slots = Vec::with_capacity(filled);
        for (token_idx, &block) in table.iter().enumerate() {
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
        self.tables.get(&req).map(|v| v.as_slice())
    }
}
