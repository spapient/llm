//! 训练子系统：自动微分反向图、优化器、检查点、并行通信。

pub mod autodiff;
pub mod checkpoint;
pub mod comm;
pub mod optimizer;

pub use autodiff::{GradEdge, GradFn, GradGraph};
pub use checkpoint::{Checkpoint, CheckpointIo};
pub use comm::{Communicator, CommunicatorOf, ReduceOp};
pub use optimizer::{
    AdamW, AdamWConfig, AdamWState, Optimizer, OptimizerSnapshot, ParameterOptimizer, Sgd,
    SgdConfig,
};
