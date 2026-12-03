//! 数据集端口与内存 concrete 实现。
//!
//! 数据层只持有样本与索引，不绑定张量 / 设备；批张量化与设备搬运在训练步闭包内完成，
//! 保持低层纯数据可独立单测。样本类型由 [`Dataset::Sample`] 关联，实现须可跨线程共享。

use crate::std::error::{FrameError, Result};

/// 数据集端口：按下标取一条样本，长度可探测。
pub trait Dataset: Send + Sync {
    /// 样本类型（token 序列 / 特征向量 / 样本-标签对等，由实现定义）。
    type Sample: Clone + Send + Sync;

    /// 样本总数。
    fn len(&self) -> usize;

    /// 是否空集。
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 按下标取样本；越界返回不变量错误。
    fn sample(&self, index: usize) -> Result<Self::Sample>;
}

/// 内存向量数据集：样本挂在 [`Vec`] 内，适合夹具 / 小批量 / 已读入主机的语料。
pub struct VecDataset<S> {
    items: Vec<S>,
}

impl<S: Clone + Send + Sync> VecDataset<S> {
    /// 由样本向量构造。
    pub fn new(items: Vec<S>) -> Self {
        Self { items }
    }

    /// 样本总数（与 [`Dataset::len`] 同口径，便于不擦除泛型处直取）。
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// 是否空集。
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// 取底层样本切片。
    pub fn items(&self) -> &[S] {
        &self.items
    }
}

impl<S: Clone + Send + Sync> Dataset for VecDataset<S> {
    type Sample = S;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn sample(&self, index: usize) -> Result<Self::Sample> {
        self.items
            .get(index)
            .cloned()
            .ok_or_else(|| FrameError::InvalidState(format!("dataset index {index} out of range")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(vec_dataset_returns_cloned_samples_and_rejects_oob, [] {
        let ds = VecDataset::new(vec![10i32, 20, 30]);
        assert_eq!(ds.len(), 3);
        assert_eq!(ds.sample(1).expect("sample"), 20);
        assert!(ds.sample(3).is_err());
    });
}
