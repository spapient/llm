//! 调度层：按 `Device / DType / Layout / OpKind` 选择具体内核。
//!
//! 参照 Burn 的 Tensor → Bridge → Dispatch → Backend 路径与 Burn-Compute 的
//! autotuning 思路：同一算子可登记多个候选内核，按代价模型择优；
//! 未命中精确键时退回算子族回退实现。
//!
//! 职责拆分：
//! - [`contract`]：擦除算子 / 内核 / 注册表抽象 trait 与选核键；
//! - [`registry`]：`Dispatcher` 双轨登记、资格过滤、策略链排序与 redispatch 顺延。

mod contract;
mod registry;

pub use contract::{Kernel, KernelRegistry, OpKey, Operator};
pub use registry::Dispatcher;
