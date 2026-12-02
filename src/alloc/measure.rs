//! 分配取证原语：计数分配器包装 + 测量窗口（`alloc` 域模块的分配计量子件）。
//!
//! 只埋取证设施，不参与生产热路径决策；为缓冲复用 / 热路径减量提供分配计数基线。
//! 计数按线程局部隔离，测试 harness 与其它线程不污染测量窗口。
//!
//! 安装：测试 / bench 二进制在根部声明
//! `#[global_allocator] static ALLOC: llm::alloc::measure::CountingAlloc = CountingAlloc::new();`
//! 并在初始化时调 [`CountingAlloc::mark_active`]。lib 单测不替换全局分配器，故未安装时
//! [`measure`] 返回 [`None`]，零分配断言必须先查 [`CountingAlloc::is_active`]，不得空过。

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// 计数器是否已安装为全局分配器；未安装时计数恒为 0，零分配断言须先查本标志。
static ACTIVE: AtomicBool = AtomicBool::new(false);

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
    /// 全零初始值；const 初始化线程局部计数器。
    pub const ZERO: Self = Self {
        alloc_count: 0,
        free_count: 0,
        requested_bytes: 0,
    };

    /// 两快照逐字段相减；调用方保证 `self` 为后快照、`prev` 为先快照。
    /// 用回绕减法：异常时序下快照倒挂时回绕而非在 debug 下 panic。
    fn subtract(self, prev: AllocStats) -> AllocStats {
        AllocStats {
            alloc_count: self.alloc_count.wrapping_sub(prev.alloc_count),
            free_count: self.free_count.wrapping_sub(prev.free_count),
            requested_bytes: self.requested_bytes.wrapping_sub(prev.requested_bytes),
        }
    }
}

thread_local! {
    // const 初始化、无 Drop 的 `Cell`：在分配器内触碰它既不分配也不重入分配器；
    // 线程局部单线程访问，无需原子序。
    static STATS: Cell<AllocStats> = const { Cell::new(AllocStats::ZERO) };
}

/// 计数分配器：把底层分配器 `A` 包装一层线程局部分配计量（分配次数 / 释放次数 / 请求字节）。
///
/// 泛型参数 `A` 为被包装的 [`GlobalAlloc`]；`Sync` 约束满足 `#[global_allocator]` 静态装配要求。
/// 默认包装 [`System`]，故 [`CountingAlloc::new`] 的装配写法与具体底层解耦。
pub struct CountingAlloc<A: GlobalAlloc + Sync = System> {
    inner: A,
}

impl<A: GlobalAlloc + Sync> CountingAlloc<A> {
    /// 以任意底层分配器 `inner` 包装为计数分配器（可接 jemalloc / mimalloc / 测试替身等）。
    pub const fn wrap(inner: A) -> Self {
        Self { inner }
    }
}

impl CountingAlloc<System> {
    /// 以系统分配器为底层构造计数分配器。
    pub const fn new() -> Self {
        Self::wrap(System)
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

impl Default for CountingAlloc<System> {
    fn default() -> Self {
        Self::new()
    }
}

/// 就地更新当前线程计数。`try_with` 在线程拆卸期 TLS 已销毁时静默降级，
/// 分配器内绝不 panic（[`GlobalAlloc`] 契约禁止 unwind）。
#[inline]
fn record(update: impl FnOnce(&mut AllocStats)) {
    let _ = STATS.try_with(|cell| {
        let mut stats = cell.get();
        update(&mut stats);
        cell.set(stats);
    });
}

/// 分配计数：次数 +1，请求字节按布局大小累加。
#[inline]
fn tally_alloc(bytes: usize) {
    record(|s| {
        s.alloc_count += 1;
        s.requested_bytes += bytes;
    });
}

/// 释放计数：次数 +1。
#[inline]
fn tally_free() {
    record(|s| s.free_count += 1);
}

/// 重分配计数：不另计 alloc/free 次数；请求字节按新块口径累加，避免 trait 默认实现拆成
/// alloc + dealloc 双算次数与字节流量。
#[inline]
fn tally_realloc(bytes: usize) {
    record(|s| s.requested_bytes += bytes);
}

// SAFETY: 包装器仅把 alloc/dealloc/realloc 透传给底层 `A`，不自行管理指针或布局；计数为无副作用的
// 就地增量，不改变返回指针的生命周期与有效性。`A: Sync` 保证底层句柄跨线程共享安全，满足 `GlobalAlloc` 契约。
unsafe impl<A: GlobalAlloc + Sync> GlobalAlloc for CountingAlloc<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        tally_alloc(layout.size());
        self.inner.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        tally_free();
        self.inner.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        tally_realloc(new_size);
        self.inner.realloc(ptr, layout, new_size)
    }
}

fn snapshot() -> AllocStats {
    STATS.try_with(Cell::get).unwrap_or(AllocStats::ZERO)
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

    crate::rstest!(subtract_wraps_underflow_without_panic, [] {
        // 倒挂快照（异常时序）下回绕减法不 panic，结果与整数回绕一致。
        let after = AllocStats {
            alloc_count: 1,
            free_count: 0,
            requested_bytes: 3,
        };
        let prev = AllocStats {
            alloc_count: 5,
            free_count: 2,
            requested_bytes: 9,
        };
        let delta = after.subtract(prev);
        assert_eq!(delta.alloc_count, 1usize.wrapping_sub(5));
        assert_eq!(delta.free_count, 0usize.wrapping_sub(2));
        assert_eq!(delta.requested_bytes, 3usize.wrapping_sub(9));
    });
}
