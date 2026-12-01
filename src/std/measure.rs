//! 分配取证原语：计数分配器包装 + 测量窗口。
//!
//! 只埋取证设施，不参与生产热路径决策；为缓冲复用 / 热路径减量提供分配计数基线。
//! 计数按线程局部隔离，测试 harness 与其它线程不污染测量窗口。
//!
//! 安装：测试 / bench 二进制在根部声明
//! `#[global_allocator] static ALLOC: std::measure::CountingAlloc = std::measure::CountingAlloc::new();`
//! 并在初始化时调 [`CountingAlloc::mark_active`]。lib 单测不替换全局分配器，故未安装时
//! [`measure`] 返回 [`None`]，零分配断言必须先查 [`CountingAlloc::is_active`]，不得空过。

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// 计数器是否已安装为全局分配器；未安装时计数恒为 0，零分配断言须先查本标志。
static ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static ALLOCS: AtomicUsize = const { AtomicUsize::new(0) };
    static FREES: AtomicUsize = const { AtomicUsize::new(0) };
    static BYTES: AtomicUsize = const { AtomicUsize::new(0) };
}

/// 计数分配器：透传 [`System`]，累加当前线程的分配次数 / 释放次数 / 请求字节。
pub struct CountingAlloc {
    inner: System,
}

impl CountingAlloc {
    pub const fn new() -> Self {
        Self { inner: System }
    }

    /// 标记计数器已安装；由持有本分配器的二进制初始化处调用一次。
    pub fn mark_active() {
        ACTIVE.store(true, Ordering::Relaxed);
    }

    /// 计数器是否已安装。未安装时分配计数不可信，[`measure`] 据此返回 [`None`]。
    pub fn is_active() -> bool {
        ACTIVE.load(Ordering::Relaxed)
    }
}

impl Default for CountingAlloc {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.fetch_add(1, Ordering::Relaxed));
        BYTES.with(|b| b.fetch_add(layout.size(), Ordering::Relaxed));
        self.inner.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        FREES.with(|c| c.fetch_add(1, Ordering::Relaxed));
        self.inner.dealloc(ptr, layout)
    }
}

/// 一个测量窗口内的分配统计（按当前线程，窗口增量口径）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocStats {
    /// 窗口内分配次数。
    pub alloc_count: usize,
    /// 窗口内释放次数。
    pub free_count: usize,
    /// 窗口内请求字节数（分配器流量，含窗口内又释放的缓冲；非驻留峰值）。
    pub requested_bytes: usize,
}

impl AllocStats {
    /// 两快照逐字段相减；调用方保证 `self` 为后快照、`prev` 为先快照。
    fn subtract(self, prev: AllocStats) -> AllocStats {
        AllocStats {
            alloc_count: self.alloc_count - prev.alloc_count,
            free_count: self.free_count - prev.free_count,
            requested_bytes: self.requested_bytes - prev.requested_bytes,
        }
    }
}

fn snapshot() -> AllocStats {
    AllocStats {
        alloc_count: ALLOCS.with(|c| c.load(Ordering::Relaxed)),
        free_count: FREES.with(|c| c.load(Ordering::Relaxed)),
        requested_bytes: BYTES.with(|b| b.load(Ordering::Relaxed)),
    }
}

/// 执行闭包并返回其在当前线程上的分配增量与返回值。
///
/// 返回 [`None`] 当计数器未安装（[`CountingAlloc::is_active`] 为 false）：调用方必须据此
/// 跳过零分配断言，避免未装分配器时“零分配”空过（vacuously pass）。
pub fn measure<F, R>(f: F) -> Option<(AllocStats, R)>
where
    F: FnOnce() -> R,
{
    if !CountingAlloc::is_active() {
        return None;
    }
    let before = snapshot();
    let result = f();
    let after = snapshot();
    Some((after.subtract(before), result))
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(measure_returns_none_when_allocator_inactive, [] {
        // lib 单测不替换全局分配器：未安装时 measure 必须 None，而不是给出伪零分配。
        assert!(!CountingAlloc::is_active());
        let outcome = measure(|| 42);
        assert!(outcome.is_none());
    });

    crate::rstest!(alloc_stats_subtract_is_fieldwise, [] {
        let after = AllocStats {
            alloc_count: 7,
            free_count: 3,
            requested_bytes: 2048,
        };
        let prev = AllocStats {
            alloc_count: 2,
            free_count: 1,
            requested_bytes: 512,
        };
        let delta = after.subtract(prev);
        assert_eq!(
            delta,
            AllocStats {
                alloc_count: 5,
                free_count: 2,
                requested_bytes: 1536,
            }
        );
    });
}
