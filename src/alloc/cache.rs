//! 并发共享态基座原语：进程级按键懒加载缓存（`alloc` 域模块的共享状态子件）。
//!
//! 收口同一套“首次触发装载、后续命中复用、锁中毒静默降级”的注册表缓存样板。
//! 本层不绑定张量 / 设备语义，只提供标准库原语薄封装；上层后端桥、上下文等注册表
//! 经泛型键 / 值接入。
//!
//! 并发口径：当前引擎为单线程骨架，锁竞争不可达；故采用单把 [`Mutex`] 保护的
//! [`HashMap`]，不引入分片并发 Map 依赖。锁中毒分支保留静默降级，共享线程模型落地
//! 后在本类型一处改为上抛错误即可，无需逐调用点改动。

// 消费方为后端 feature 门控的 `device::driver::native`；默认零后端构建不编译该段，
// 整体豁免 dead_code，待更多基座缓存接入后移除。
#![allow(dead_code)]

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, OnceLock};

/// 进程级、按键懒加载的并发共享表。
///
/// - 首次访问某键时调 `loader` 装配并落表；后续命中直接返回值克隆，不再重复装载。
/// - 内部 [`OnceLock`] 只初始化一次 [`Mutex`]；表在首次访问前不占锁。
/// - `V: Clone`：返回克隆而非借出内部 `MutexGuard`，调用方无需持锁跨越业务逻辑。
///
/// 当前消费方为后端 feature 门控的 `device::driver::native` 注册表；默认零后端构建
/// 不编译该段，故此处豁免 dead_code，待共享线程模型落地后扩展到更多基座缓存。
pub(crate) struct LazyCache<K, V> {
    inner: OnceLock<Mutex<HashMap<K, V>>>,
}

impl<K, V> LazyCache<K, V> {
    /// const 初始化：未触发装载前不分配内部表。
    pub const fn new() -> Self {
        Self {
            inner: OnceLock::new(),
        }
    }
}

impl<K: Eq + Hash + Clone, V: Clone> LazyCache<K, V> {
    /// 命中返回值克隆；未命中用 `loader` 装配落表后返回克隆。
    ///
    /// 经 [`HashMap::entry`] 单次查找完成查 + 插；锁中毒时返回 [`None`]（单线程骨架
    /// 不可达，口径见模块头）。
    pub fn get_or_insert_with(&self, key: &K, loader: impl FnOnce(&K) -> V) -> Option<V> {
        let cache = self.inner.get_or_init(|| Mutex::new(HashMap::new()));
        let Ok(mut map) = cache.lock() else {
            return None;
        };
        let value = map.entry(key.clone()).or_insert_with(|| loader(key));
        Some(value.clone())
    }

    /// 全表值克隆；表未初始化或锁中毒时返回空 [`Vec`]。
    pub fn values_cloned(&self) -> Vec<V> {
        let Some(cache) = self.inner.get() else {
            return Vec::new();
        };
        let Ok(map) = cache.lock() else {
            return Vec::new();
        };
        map.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    crate::rstest!(lazy_cache_loads_once_then_hits, [] {
        let cache: LazyCache<&str, String> = LazyCache::new();
        let loads = AtomicUsize::new(0);

        let first = cache
            .get_or_insert_with(&"a", |_| {
                loads.fetch_add(1, Ordering::Relaxed);
                "alpha".to_string()
            })
            .expect("cache usable");
        let again = cache
            .get_or_insert_with(&"a", |_| {
                loads.fetch_add(1, Ordering::Relaxed);
                "beta".to_string()
            })
            .expect("cache usable");

        assert_eq!(first, "alpha");
        assert_eq!(again, "alpha");
        assert_eq!(loads.load(Ordering::Relaxed), 1, "命中后不再触发 loader");
    });

    crate::rstest!(lazy_cache_values_cloned_collects_all, [] {
        let cache: LazyCache<&str, usize> = LazyCache::new();
        cache.get_or_insert_with(&"x", |_| 1).unwrap();
        cache.get_or_insert_with(&"y", |_| 2).unwrap();

        let mut values = cache.values_cloned();
        values.sort_unstable();
        assert_eq!(values, vec![1, 2]);
    });

    crate::rstest!(lazy_cache_empty_before_init, [] {
        let cache: LazyCache<&str, usize> = LazyCache::new();
        assert!(cache.values_cloned().is_empty());
    });
}
