//! 内存分配与计量域模块（与 `shape`、`storage`、`compress` 平级的叶子层）。
//!
//! 当前承载两类基座原语：分配取证设施（线程局部计数分配器与测量窗口），以及并发共享态
//! 懒加载缓存。未来内存池、缓冲复用与容量原语归本模块；本层不绑定张量 / 设备语义，
//! 向下只复用基座原语，不回引上层。

pub mod cache;
pub mod measure;

pub use measure::{measure, AllocStats, CountingAlloc};
