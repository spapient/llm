# alloc

内存分配与计量域模块，与 `shape`、`storage`、`compress` 平级的叶子层。

## 子件

- `measure.rs`：线程局部计数分配器 `CountingAlloc<A>`（默认包装 `System`，泛型可接任意
  `GlobalAlloc`；累加分配 / 释放次数与请求字节，`realloc` 不双算）、统计值 `AllocStats`
  与测量窗口 `measure`。未安装分配器时 `measure` 返回 `None`，零分配断言须先查
  `CountingAlloc::is_active`，不得空过。
- `cache.rs`：`LazyCache<K, V>` 进程级、按键懒加载的并发共享表（`OnceLock<Mutex<HashMap>>`
  薄封装）。首次访问触发 `loader` 装配落表，命中返回值克隆；`entry` 单次查找完成查 + 插，
  锁中毒口径集中在一处。当前由后端 feature 门控的 `device::driver::native` 注册表接入。

## 分层与依赖方向

```
std（alloc/sync 基座） ─← alloc ─← testkit / bench 取证入口
```

- 本模块不绑定张量 / 权重 / 设备语义，不回引上层；分配器只在最终 binary 根部以
  `#[global_allocator]` 安装。
- 预留扩展：内存池、缓冲复用、容量对齐与预留原语后续归此模块，不回填 `std` 基座；并发懒加载缓存已由 `cache.rs` 收口。

## 口径

- 计数按线程局部隔离，测试 harness 与其它线程不污染测量窗口。
- `requested_bytes` 为分配器累计请求流量（含窗口内又释放的缓冲），非驻留峰值。
- `realloc` 只按新块请求字节累加，不另计 alloc/free 次数，避免一次重分配被双算。
