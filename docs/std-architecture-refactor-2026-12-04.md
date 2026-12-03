# std 基座重构设计（ADR）— 2026-12-04

> 范围：`src/std/` 全量。目标：重构重新设计模块划分、统一区间源端口、收敛重复校验与
> 错误构造、净减代码行数；对外 `crate::std::*` 路径与既有数值断言保持兼容。
> 基线：lib `1058 passed / 7 ignored / 0 failed`，其中 `std::remote` 36 passed。

## 1. 现状基线（已逐文件取证）

### 1.1 文件清单与行数（工作树）

| 文件 | 行数 | 职责 | 内部依赖 |
| --- | --- | --- | --- |
| `mod.rs` | 21 | 模块挂载与分层注释 | — |
| `error.rs` | 127 | 统一 `FrameError` / `Result` / `bad!` 宏 | — |
| `crc.rs` | 126 | CRC-32 八路查表 | — |
| `sha2.rs` | 95 | SHA-256（委托 RustCrypto） | — |
| `rng.rs` | 143 | `Rng` 端口 + `XorShift64` | error |
| `scalar.rs` | 211 | 分层数值能力 trait + blanket impl + 宏登记 | — |
| `name.rs` | 146 | 封闭/开放枚举名表代码生成宏 | — |
| `i18n.rs` | 139 | 文案目录 + 占位符插值 | toml |
| `toml.rs` | 277 | TOML 装载 + `FromSource` 转换契约 + 装配辅助 | error |
| `json.rs` | 443 | JSON 子集编解码 | error |
| `wire.rs` | 360 | 字节线原语：`Cursor` / `Writer` / 对齐 / FNV | error |
| `zip.rs` | 653 | ZIP STORED 几何 + `RangeSource` 区间源 | crc, wire |
| `remote.rs` | 859 | `RemoteTransport` 端口 / `RemoteOwned` / `RemoteConfig` / HTTP 客户端 | remote 簇 |
| `remote/cache.rs` | 452 | 缓存装饰器 `CachedRemote` / `CachePolicy` / 在途去重 | disk, spans, 端口 |
| `remote/conn.rs` | 314 | URL 解析 / `Conn` 抽象 / 代理 / TLS 包装 | error |
| `remote/disk.rs` | 182 | 磁盘稀疏缓存 `DiskCache` | spans |
| `remote/shard.rs` | 154 | 跨片路由 `RemoteShardSet` | 端口 |
| `remote/spans.rs` | 125 | 有效区间集 `SpanSet` | error |
| `remote/pool.rs` | 88 | keep-alive 连接池 `ConnPool` | conn |
| `coord.rs`（在途未跟踪） | 35 | 组内坐标校验 / 锁 poison 映射 | error |
| `stream.rs`（在途未跟踪） | 38 | 阻塞定长读写 / 长度前缀帧 | error |

### 1.2 依赖方向与外部消费

- 内部依赖单向：`i18n → toml`、`zip → crc + wire`；remote 簇内 `disk → spans`、`cache → disk + spans`、`pool → conn`、`shard → 端口`。std 不回引 device/tensor/dtype 等上层（叶子分层成立）。
- 外部 80+ 文件经 `crate::std::*` 消费；remote 族直接引用方：
  - `weight/config.rs`：`RemoteConfig`、`ProxyConfig`、`ProxyAuth`
  - `format/mod.rs`：`HttpRemote`、`CachedRemote`、`RemoteShardSource`、`ShardEntry`、`RemoteShardSet`
  - `storage.rs`：`RemoteTransport`
- 在途隔离：`coord.rs` / `stream.rs` / `wire.rs` / `cli/comm/*` 属并行会话半成品，本批不卷入提交。

## 2. 审计发现（分级）

### P0 — 结构：remote 嵌套目录待拆

`remote/` 六件与 `remote.rs` 同属一个远程域，但目录层级把强内聚的连接 / 池 / 客户端
拆到三处；装饰簇（缓存 / 磁盘 / 区间集 / 分片）又与传输簇交织。按内聚归并到两个文件，
消除嵌套目录，且不新增多余平级文件。

### P1 — 抽象：三套同构区间源端口分叉

| 端口 | 位置 | 长度方法 | 读取方法 | 可见性 |
| --- | --- | --- | --- | --- |
| `LazySource` | `storage.rs:52` | `len() -> usize` | `read_into(offset,len,out)` | pub |
| `RangeSource` | `zip.rs:54` | `len() -> usize` | `read_into(offset,len,out)` | pub(crate) |
| `RemoteTransport` | `remote.rs:34` | `content_len() -> Result<usize>` | `read_range(offset,len,out)` | pub |

- `LazyRange`（`format/container.rs:29`）是 `LazySource → RangeSource` 的纯签名委托适配桥，
  两端口方法完全一致，属可消除的冗余层。
- `RemoteTransport` 的 `Result<usize>` 长度来自探测期可能失败；探测成功后总长已缓存于
  `HttpRemote.total` / 各装饰器，端口稳态可退化为 `len() -> usize`，与另两端口对齐。

### P2 — 减码与质量

- **容量 / 区间校验重复**：`out.len() != len` 容量检查在 remote 族 3 处（`cache.rs:213`、
  `disk.rs:64`、`shard.rs:59`）与 storage 5 处（`storage.rs:90/142/274/319/1178`）重复；
  `offset+len` 溢出与越界检查同构重复。可抽一个私有 `check_range(total, offset, len, out)`。
- **错误构造散落**：remote 族仍大量直写 `FrameError::Format(format!(...))`，未复用
  `error.rs` 既有的 `bad!` 宏（`wire.rs:6` 已用）。
- **响应头读取循环重复**：`conn.rs:162 read_connect_status` 与 `remote.rs:344 read_response`
  两段逐字节扫 `\r\n\r\n` 循环同构，可抽 `read_head(stream) -> Result<Vec<u8>>`。
- **锁错误映射重复**：`cache.rs` 内 6+ 处 `lock().map_err(|e| FrameError::Format(format!("remote cache: lock {e}")))`。

### 性能观察（非热路径，P2）

- `spans.rs:43 insert` 先 `self.spans.clone()` 再排序；插入频次低，收益有限，列观察项不强改。
- `cachedremote` 预取扩窗 / 相邻合并 / 在途去重逻辑保留，不动算法语义。

## 3. 目标架构

### 3.1 remote 族两簇归并映射（P0）

| 旧文件 | 新落点 | 簇 |
| --- | --- | --- |
| `remote/conn.rs` | `remote.rs` | 传输簇：URL / 连接抽象 / 代理 / TLS |
| `remote/pool.rs` | `remote.rs` | 传输簇：连接池 |
| `remote.rs` 主体 | `remote.rs` | 传输簇：端口 / 内存回退 / 配置 / HTTP 客户端 |
| `remote/spans.rs` | `remote_cache.rs` | 装饰簇：区间集 |
| `remote/disk.rs` | `remote_cache.rs` | 装饰簇：磁盘稀疏缓存 |
| `remote/cache.rs` | `remote_cache.rs` | 装饰簇：内存 / 磁盘缓存装饰器 |
| `remote/shard.rs` | `remote_cache.rs` | 装饰簇：跨片路由 |

- 仅新增 `remote_cache.rs` 一个平级文件；删除 `remote/` 目录。
- `remote.rs` 经 `pub use remote_cache::{...}` 再导出，对外路径 `crate::std::remote::*`
  保持不变（`HttpRemote`、`CachedRemote`、`CachePolicy`、`ProxyAuth`、`ProxyConfig`、
  `RemoteShardSource`、`ShardEntry`、`RemoteShardSet`、`RemoteTransport`、`RemoteOwned`、
  `RemoteConfig`）。
- `DiskCache` / `SpanSet` 原本即私有实现细节，保持模块内可见，不进对外 re-export。

### 3.2 统一区间源端口（P1）

在 std 中立基座定义唯一区间源端口（归属随 P0 落地时定：优先挂 `wire.rs` 字节读写域，
或紧邻 error 的叶子段；不新增第二个文件）：

```rust
pub trait RangeSource: Send + Sync {
    /// 承载总字节数（构造 / 探测期已定，稳态不再返回错误）。
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool { self.len() == 0 }
    /// 把 `[offset, offset+len)` 拷进 `out`；`out.len() == len`，越界 / 溢出归 Format。
    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>;
}
```

兼容映射：

- `storage::LazySource` → 保留为 `pub use crate::std::RangeSource as LazySource` 别名，
  storage 既有引用零改动；后续可逐处切换到本名。
- `zip::RangeSource` 删除，改复用 std `RangeSource`；`container.rs::LazyRange` 适配桥消除，
  `Arc<dyn LazySource>` 直接满足端口约束。
- `remote::RemoteTransport` 对齐为本端口：`len()` 替代 `content_len()`，`read_into` 替代
  `read_range`；保留 `pub use RangeSource as RemoteTransport` 别名兼容外部引用。
  探测期失败仍在 `HttpRemote::open` 返回 `Result`，不回退到端口方法报错。

## 4. 落地步骤与门禁

1. **P0 归并**：按 3.1 搬运两簇，改内部 `super::` 路径为 `crate::std::remote::*` /
   `remote_cache::*`；合并各文件 `mod tests`；删 `remote/` 目录。
2. **P2 减码**：抽 `check_range` / `read_head` / 锁映射辅助；remote 族错误构造改走 `bad!`。
3. **P1 端口统一**：按 3.2 定义 `RangeSource`，切换 zip / storage / remote 三处实现与适配，
   消除 `LazyRange` 桥。
4. **门禁**：`cargo check --workspace --all-targets`；`cargo clippy --workspace --all-targets
   -- -D warnings`；`cargo test --workspace -- --test-threads=1`。当前受并行在途 comm/test
   重构影响，全量门禁若在 `cli/comm/*` 报错属在途断裂；device/lib 层以
   `cargo check --lib` 与 `cargo test --lib` 作隔离验证。

## 5. 风险与边界

- 不改 `reference.rs` 数值语义与既有测试断言；归并只搬结构、不改算法。
- `remote-tls` / `remote-hole` feature cfg 与 `#[allow(dead_code)]` 预留切口保留。
- 提交隔离：只 `git add` 点名本批文件；coord/stream/wire/comm/serve/nn 等在途半成品不卷入。
- 对外 API 兼容优先：路径与类型经 re-export / 别名保持，外部 80+ 调用方不改。
- `name_enum!` / `open_enum!` / `scalar_impl!` 等宏归登记职责，本轮不重写。
