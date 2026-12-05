//! 数据侧：数据集端口、批组配置、加载器与分布式切片采样。
//!
//! 纯数据层只持有样本与下标，不回引张量 / 设备 / 通信；张量化与设备搬运在训练步闭包内完成。

pub mod batcher;
pub mod dataset;
pub mod loader;

pub use batcher::{Batch, BatchConfig};
pub use dataset::{CursorDataset, Dataset, IterDataset, LineDataset, StreamDataset, VecDataset};
pub use loader::{DataLoader, DistributedSampler, StreamLoader};
