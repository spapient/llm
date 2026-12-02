//! 形状 / 步长 / 内存布局几何域模块（与 `storage`、`dtype` 平级的叶子层）。
//!
//! 只持中性几何值类型，向下复用 [`crate::std::error`]，不回引 tensor / device /
//! dtype 等上层；几何推导的溢出与越界统一走 [`crate::std::error::Result`]。

pub mod rank;
#[allow(clippy::module_inception)]
pub mod shape;

pub use rank::{Rank, RankClass};
pub use shape::{BlockTile, MemoryLayout, Shape, Strides};
