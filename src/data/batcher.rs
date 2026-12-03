//! 批组配置与索引切批：把一轮样本索引切成定长批，末批按配置丢弃或保留。
//!
//! 切批只操作下标，不读样本；样本装配在 [`crate::data::loader`](loader) 层按批索引回取。

use crate::std::error::{FrameError, Result};

/// 批组配置：批大小、末批策略、是否洗牌与洗牌种子。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchConfig {
    pub batch_size: usize,
    pub drop_last: bool,
    pub shuffle: bool,
    pub seed: u64,
}

impl BatchConfig {
    /// 校验不变量：批大小必须 > 0。
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(FrameError::InvalidState("batch_size must be > 0".into()));
        }
        Ok(())
    }

    /// 把一轮索引切成定长批；`drop_last` 时丢弃不足一批的末批，否则保留残批。
    pub fn split(&self, indices: &[usize]) -> Vec<Vec<usize>> {
        let mut batches = Vec::new();
        for chunk in indices.chunks(self.batch_size) {
            if chunk.len() < self.batch_size && self.drop_last {
                continue;
            }
            batches.push(chunk.to_vec());
        }
        batches
    }
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            batch_size: 1,
            drop_last: false,
            shuffle: false,
            seed: 0,
        }
    }
}

/// 一个批：样本下标与其对应样本（样本在 loader 装配后填入）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch<S> {
    pub indices: Vec<usize>,
    pub samples: Vec<S>,
}

impl<S> Batch<S> {
    /// 批内样本数。
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// 是否空批。
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(batcher_split_keeps_partial_tail_by_default, [] {
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: false,
            shuffle: false,
            seed: 0,
        };
        let batches = cfg.split(&[0, 1, 2, 3, 4]);
        assert_eq!(batches, vec![vec![0, 1], vec![2, 3], vec![4]]);
    });

    crate::rstest!(batcher_split_drops_partial_tail, [] {
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: true,
            shuffle: false,
            seed: 0,
        };
        let batches = cfg.split(&[0, 1, 2, 3, 4]);
        assert_eq!(batches, vec![vec![0, 1], vec![2, 3]]);
    });

    crate::rstest!(batcher_rejects_zero_batch_size, [] {
        let cfg = BatchConfig {
            batch_size: 0,
            drop_last: false,
            shuffle: false,
            seed: 0,
        };
        assert!(cfg.validate().is_err());
    });
}
