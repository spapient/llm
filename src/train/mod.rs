//! 训练子系统：自动微分反向图、优化器、检查点。
//!
//! 集合通信契约属并行基础设施，下沉到中立模块 [`crate::contract`]，供流水 / 数据 / 张量
//! 并行共用，训练子系统不反向持有通信定义。

pub mod autodiff;
pub mod checkpoint;
pub mod optimizer;

pub use autodiff::{GradEdge, GradFn, GradGraph};
pub use checkpoint::{Checkpoint, CheckpointIo};
pub use optimizer::{
    AdamW, AdamWConfig, AdamWState, Optimizer, OptimizerParamState, OptimizerSnapshot, Sgd,
    SgdConfig,
};
