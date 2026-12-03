# std 基座重大重构 — 阶段 0 测绘与方案（未写实现）

> 范围：`src/std/` 全量。本文只做测绘、减码机会评估与分批方案，**不含重构实现代码**。
> 所有数字来自 2026-12-04 工作树实测；锚点精确到 `文件:行号`。
> 硬红线：能力零下降、不删仍被使用的功能、不引入第三方依赖、不删测试、不靠 `#[allow]` 压警告。

## 0. 结论先行（可达性判定）

- std 生产代码 **3575 行**、测试 1395 行（占 28%），已经过前序多轮「blanket impl + 宏登记 + 叶子分层」重构，重复度低于一般业务仓。
- 在「不删能力、不加 crate、不删测试」三条红线内，**可可靠净减约 63 行（生产行的 1.8%）**；唯一的大额单项是未被消费的 `i18n.rs`（139 行），但删除它属于「能力取舍」，须显式拍板，不能默认执行。
- **净减 ≥40%（约 1430 生产行）在现有红线内不可达**：缺口只能靠 (a) 删除未用能力、(b) 引入 serde_json/reqwest 等外部 crate、(c) 删测试 三条路填补，三条均触红线。本文第 6 节给出逐项依据。

## 1. 模块清单（M1）

基线：17 个 `.rs`，总计 **4970 行**（生产 3575 / 测试 1395）。

| 文件 | 总行 | 生产 | 测试 | 职责（一句话） | 死代码标记 |
| --- | --- | --- | --- | --- | --- |
| `mod.rs` | 21 | 21 | 0 | 模块挂载与分层注释 | 活 |
| `error.rs` | 127 | 127 | 0 | 统一 `FrameError`/`Result`/`bad!` 宏 | 活，全域核心 |
| `crc.rs` | 126 | 91 | 35 | CRC-32 八路查表（一次性 + 流式状态） | 活 |
| `sha2.rs` | 95 | 55 | 40 | SHA-256 委托 RustCrypto | 活 |
| `rng.rs` | 143 | 83 | 60 | `Rng` 端口 + `XorShift64` | 活 |
| `scalar.rs` | 211 | 186 | 25 | 数值能力分层 trait + blanket impl + 登记宏 | 活 |
| `name.rs` | 146 | 146 | 0 | 封闭/开放枚举名表代码生成宏 | 活，仅 device 2 文件用 |
| `i18n.rs` | 139 | 91 | 48 | 文案目录 + 占位符插值 | **外部 0 引用，待裁定** |
| `toml.rs` | 277 | 207 | 70 | TOML 装载 + `FromSource` 转换契约 + 装配辅助 | 活，13 文件用 |
| `json.rs` | 443 | 373 | 70 | JSON 子集递归下降编解码 | 活，7 文件用 |
| `wire.rs` | 360 | 286 | 74 | 字节线原语：游标/写出器/对齐/FNV/前缀文本 | 活，2 文件用 |
| `zip.rs` | 653 | 519 | 134 | ZIP STORED 几何 + 目录索引 + 区间源端口 | 活，仅 format/container 用 |
| `remote.rs` | 1246 | 705 | 541 | `RemoteTransport` 端口 + HTTP/1.1 客户端 + 连接池/代理/TLS | 活，3 文件用 |
| `remote_cache.rs` | 910 | 612 | 298 | 区间集/磁盘稀疏缓存/缓存装饰器/跨片路由 | 活，随 remote |
| `coord.rs` | 35 | 35 | 0 | 组内 rank/world/peer 校验 + 锁 poison 映射 | 活，cli 2 文件用 |
| `stream.rs` | 38 | 38 | 0 | 阻塞定长读写 + 长度前缀帧 | 活，cli/format/storage 用 |

> 职责混杂判定：未发现一个文件承载两个无关 pub 概念的硬伤；超 400 行的 `remote.rs`/`remote_cache.rs`/`zip.rs`/`json.rs` 均为单一域内聚集，超长主因是测试段与协议细节，不是职责串味。

## 2. 反向依赖测绘（M2）

### 2.1 模块级外部引用次数（`crate::std::<mod>`，已剔除 std 内部）

| 模块 | 外部引用文件数 | 高频/单点 |
| --- | --- | --- |
| `error` | 69 文件 | 高频核心，全域 `Result`/`FrameError` |
| `toml` | 13 | 高频装配层 |
| `remote` | 3（`weight/config.rs`、`storage.rs`、`format/mod.rs`） | 中频 |
| `json` | 7 | 中频 |
| `scalar` | 7 | 中频 |
| `wire` | 2（`storage.rs`、`format/wire.rs`） | 低频 |
| `crc` | 4 | 低频 |
| `rng` | 3 | 低频 |
| `name` | 2（`device/framework.rs:51`、`device/device.rs:67`） | 低频 |
| `sha2` | 2 | 低频 |
| `zip` | 1（`format/container.rs`） | 单点 |
| `i18n` | **0** | **无消费方** |

### 2.2 关键 pub 项外部出现次数（词边界统计）

| 项 | 外部次数 | 判定 |
| --- | --- | --- |
| `Result` / `FrameError` | 1030 / 797 | 核心，不可动 |
| `Json` | 99 | 核心 |
| `Scalar` / `Float` | 38 / 12 | 能力边界 |
| `Cursor` / `Writer` | 26 / 15 | 线协议核心 |
| `XorShift64` / `crc32` / `Rng` | 13 / 11 / 8 | 实现类型 |
| `RemoteShardSource` / `RemoteTransport` / `ArchiveIndex` | 6 / 5 / 5 | 中频 |
| `RemoteConfig` / `HttpRemote` / `CachedRemote` / `RemoteShardSet` | 3 / 2 / 2 / 2 | 单点簇 |
| `ShardEntry` / `ProxyAuth` / `build_stored` | 1 / 1 / 2 | 单次引用，随所在簇保留 |
| `Crc32`（流式结构体） | 0 外部 | 仅 `zip.rs:477` 内部用，非死代码 |

### 2.3 隐式依赖三类

- **通配导入**：无 `use crate::std::*`；仓内通配仅测试模块 `use super::*`（合法，不计入）。
- **宏内写死路径**：`name.rs:98`、`name.rs:109` 两处 `$crate::std::name::OpenPayload::...`，宏自引用，路径稳定，无跨层耦合。
- **`#[cfg]` 分支引用**：`remote.rs:623/657/1019/1044/1071/1111/1187/1198`（`remote-tls`）；`remote_cache.rs:209`（`linux + remote-hole`）。feature 切口保留。

### 2.4 绕过 std 的重复实现（已逐项核查）

| 候选 | 结论 |
| --- | --- |
| CRC-32 | 无第二份实现；`zip.rs:7` 复用 `crc::Crc32`，`weight/patch.rs:12`、`compress/frame.rs` 复用 `crc32` |
| base64 | 仅 `remote.rs:595` 一处，无重复 |
| 定长读写/前缀帧 | 仅 `stream.rs` 一处封装，外部未自写 |
| JSON | 外部只消费 `Json` 类型，无第二份解析器 |

## 3. 减码机会清单（M3，A–H）

每条给锚点、当前行数、可减行数与依据、风险。可减行数 = 现状行数 − 抽取后落点行数。

### A 表驱动（≥5 同构分支仅数据不同）

| 锚点 | 现状 | 可减 | 依据 / 风险 |
| --- | --- | --- | --- |
| `scalar.rs:146-158` 11 个标量登记 | 13 行 | 0 | 已由 `scalar_impl!` 宏表驱动，无第二份手写登记 |
| `scalar.rs:161-183` 15 个浮点方法转发 | 23 行 | 0 | 已由 `float_impl!` 宏折叠，展开即一行转发 |
| `json.rs` 值类型 match 编解码 | — | 0 | 递归下降固有语法分支，非同构数据分支，不可表驱动 |

**A 类净减：0 行。**

### B 配置化（同逻辑 N 份仅常量/顺序不同）

| 锚点 | 现状 | 可减 | 依据 / 风险 |
| --- | --- | --- | --- |
| `remote.rs:76-118` `RemoteConfig` | 已集中 | 0 | 重试/超时/池/预取/代理/磁盘目录已收进单一配置结构体，无散落参数副本 |

**B 类净减：0 行。** 仓内不存在「同一逻辑写 N 份仅常量不同」的待配置化块。

### C 泛型合并（函数体逐行相同仅类型不同）

| 锚点 | 现状 | 可减 | 依据 / 风险 |
| --- | --- | --- | --- |
| `wire.rs:30-42` `le_u16/le_u32/le_u64` | 13 行 | ≈6 | 三体仅宽度/目标类型不同，可泛型 `le_int::<N,T>`；`at_array::<N>` 已是泛型底座。风险低；收益小（每体 2 行薄封装） |
| `toml.rs:134-157` extract 族 | 24 行 | 0 | 已泛型（`FromSource` trait + `from_source/from_many`） |

**C 类净减：≈6 行。**

### D 声明式注册（手工清单散落多处）

| 锚点 | 现状 | 可减 | 依据 / 风险 |
| --- | --- | --- | --- |
| 标量登记 `scalar.rs:146-158` | 集中一处 | 0 | 单一宏调用，未散落 |
| 枚举名表 `name.rs` 两个宏 | 集中 | 0 | 装配点在调用方，定义单点 |

**D 类净减：0 行。** 无散落路由/枚举/映射表。

### E 删除伪抽象（单实现 trait / 单次封装 / 纯转发 wrapper）

| 锚点 | 现状 | 可减 | 依据 / 风险 |
| --- | --- | --- | --- |
| `format/container.rs:27-40` `LazyRange` | 14 行 | 14 | `Arc<dyn LazySource>` → `RangeSource` 纯签名委托桥，两端口方法完全一致；端口统一后整段删除。风险中：依赖 #77 端口统一先落地 |
| `zip.rs:54-59` `RangeSource` trait | 6 行 | 6 | 与中立端口同构，统一后删除本侧定义。风险中 |
| `storage.rs:52-65` `LazySource` | 14 行 | ≈0 | 保留为中立端口别名/子 trait 以兼容 4 个 impl 与外部 `Arc<dyn LazySource>`，不删定义 |
| `remote.rs:24` `RemoteTransport` | — | ≈0 | 对齐到中立端口方法名，保留别名兼容 `storage.rs:8` 与 `remote_cache` 实现 |
| `toml.rs:155-157` `table_array` | 3 行 | 0 | 单行语义委托，命名清晰度高于内联；调用方少，**判定不值得减**（成本 3 行改名/内联，收益 0） |
| `crc.rs:35-37` `crc32()` vs `Crc32` | — | 0 | 一次性 vs 流式两种用途，非伪抽象，保留 |

**E 类净减：≈20 行（含桥 14 + zip trait 6）；新增中立 trait 定义 ≈12 行，净额 ≈8 行。**

### F 合并碎片（<80 行单调用方文件 / 单类型 types.rs）

| 锚点 | 现状 | 可减 | 依据 / 风险 |
| --- | --- | --- | --- |
| `coord.rs` 35 行 | 35 | 0 | 被 `cli/protocol.rs`、`cli/transport.rs` 共用；职责是坐标校验，与字节流不同域，不宜并入 std 大文件 |
| `stream.rs` 38 行 | 38 | 0 | 被 cli/format/storage 共用，线流域，保留独立 |
| `i18n.rs` 139 行 | 139 | 139 **（条件）** | 外部 0 引用（见 2.1）；仅当裁定「文案目录为废弃预留」才整删，含测试 48 行。若为承诺能力则保留并补消费方。**此项须用户拍板，不默认删** |

**F 类净减：条件性 139 行；不拍板则 0。**

### G 类型消校验（重复运行时校验 → 抽取/类型消灭）

| 锚点 | 现状段 | 可减 | 依据 / 风险 |
| --- | --- | --- | --- |
| `remote.rs:52-58` `RemoteOwned::read_range` 三件套 | 7 行 | 6 | 容量 + 溢出 + 越界；抽 `check_range(total, offset, len, out, label)` 后 1 行调用 |
| `remote.rs:390-401` `HttpRemote::read_range` | 12 行 | 10 | 同上；`len==0` 短路保留 |
| `remote_cache.rs:163-168` `DiskCache::read` | 6 行 | 5 | 容量校验；覆盖判断保留 |
| `remote_cache.rs:184-190` `DiskCache::write` | 7 行 | 6 | 溢出 + 越界 |
| `remote_cache.rs:443-459` `CachedRemote::read_range` | 17 行 | 14 | 三件套 + 空段短路 |
| `remote_cache.rs:572-586` `RemoteShardSet` 读取 | 15 行 | 13 | 三件套 |
| 锁错误映射 `remote_cache.rs:466/478/498` 等 6 处 | 各 2 行 | ≈3 | 同款 `lock().map_err(|e| Format(format!("…lock {e}")))`；抽守卫辅助后每处 1 行 |

抽取新增：`check_range` 辅助 ≈10 行 + 锁守卫 ≈3 行。
**G 类净减：≈46（校验）+3（锁）= ≈49 行。** 风险中：`DiskCache::read` 校验与「未覆盖返回 false」分支交织，抽取须先保语义再收校验。

### H 依赖替代（手写 → 成熟 crate 一行）

| 锚点 | 生产行 | 替代 crate | 裁定 |
| --- | --- | --- | --- |
| `json.rs` | 373 | serde_json | **否决**：仓红线不加第三方依赖；子集可控性与重复键/转义闭合口径是自研理由 |
| `crc.rs` | 91 | crc32fast | **否决**：零依赖；八路查表已是性能取向 |
| `remote.rs` HTTP 客户端 | ≈300 | reqwest | **否决**：同步阻塞 + 可选 TLS + 桥接口径，零外部网络依赖是设计约束 |
| `remote.rs:595-617` base64 | 22 | base64 | **否决**：仅代理 Basic 头 22 行，引 crate 不划算 |

**H 类净减：0 行（全部触零依赖红线）。**

### 3.1 减码台账汇总（生产行口径）

| 手法 | 可减（毛） | 新增 | 净减 | 风险 |
| --- | --- | --- | --- | --- |
| A 表驱动 | 0 | 0 | 0 | — |
| B 配置化 | 0 | 0 | 0 | — |
| C 泛型合并 | 6 | 0 | 6 | 低 |
| D 注册 | 0 | 0 | 0 | — |
| E 伪抽象 | 20 | 12 | 8 | 中 |
| F 碎片 | 0（条件 139） | 0 | 0 / 139 | 条件 |
| G 校验消重 | 56 | 13 | 43 | 中 |
| H 依赖替代 | 0 | 0 | 0 | 否决 |
| **确定合计** | | | **≈57 行** | |
| **含 i18n 废弃** | | | **≈196 行** | |

占生产 3575 行：确定 **1.6%**；含条件项 **5.5%**。距 40%（1430 行）缺口 ≈1373 行，无可辩护的来源。

## 4. 配置化准入评估（M4-B）

| 拟配置化项 | 替代分支/重复（行号） | 需新增 schema+校验+默认+文档 | 净减 | 热路径？ | 裁定 |
| --- | --- | --- | --- | --- | --- |
| 远程口径 | 已在 `RemoteConfig`（`remote.rs:76-118`） | 无新增 | — | 装配期解析，运行期读字段 | 已到位，不再搬 TOML |
| 标量登记 | `scalar.rs:146-158` | 宏登记表即 schema | 0 | 编译期 | 保留宏，不引入运行期表 |
| 枚举名表 | `name.rs` 宏 | 宏即声明式 | 0 | 编译期 | 保留 |

**净减 ≤0 的配置化项：无新增。** 运行期零字符串匹配、零表查找的约束在现有实现中已满足（登记均在编译期宏）。

## 5. 量化基线（实测）

| 指标 | 基线值 | 采集方式 |
| --- | --- | --- |
| 总文件（.rs） | 17 | `git ls-files src/std` |
| 总行数 | 4970 | `wc -l` |
| 生产行 / 测试行 | 3575 / 1395（28%） | 按 `#[cfg(test)]` 切片 |
| pub 项（含 pub(crate)） | 79（其中 pub(crate) 32） | 行首正则 |
| 分支（`match`/`if` 关键字口径） | ≈222 | grep 计数 |
| unsafe | 1（`remote_cache.rs:214`，`remote-hole` feature） | grep |
| 生产 `unwrap`/`expect` | 1（`json.rs:98` `expect("key present")`） | 剔除测试段扫描 |
| `#[allow(dead_code)]` | 1（`remote_cache.rs:207` `punch_hole` 预留切口，未接线） | grep |
| `.clone()` | ≈20（remote 族 18） | grep |
| 测试（`rstest!`） | 85（全仓 1207） | grep |
| 直接基础依赖 | 2（`toml 1.2`、`sha2 0.11`）；其余为可选后端/TLS | Cargo.toml |
| debug 增量编译 | ≈1.4 s | `time cargo build --lib` |
| target/debug 体积 | 4.4 G（含全部后端产物，非 lib 单测） | `du` |
| 最长生产函数 | `CachedRemote::read_range` 60 行（`remote_cache.rs:442`）；`json.rs:177 value` 64 行 | 函数跨度脚本 |
| 兜底模块名 | 0 | grep utils/common/helper/misc/base/manager/types |

> 待阶段 1 补测：release 单 rlib/二进制体积、关键路径 bench（CRC/SHA/JSON parse/zip 目录定位）、覆盖率数值。当前仓无 std 专项 bench 与覆盖率门槛。

## 6. 目标架构（阶段 0 设计，不落码）

### 6.1 依赖方向（现状保持，单向叶子）

```
error ← {crc, sha2, rng, scalar, name, toml, json, wire, zip, remote*, stream, coord}
toml ← i18n（唯一内部横向）
zip ← {crc, wire}
remote_cache ← remote(RemoteTransport 端口)
外部上层：weight / format / storage / device / cli … 单向依赖 std，std 不回引
```

### 6.2 关键 trait 收敛（#77）

中立端口上移到 std 叶子段（建议挂 `wire.rs` 字节读写域，不新增第二个文件）：

```
trait RangeSource: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool { self.len() == 0 }
    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()>;
}
```

- `storage::LazySource` = 别名 / 子 trait 兼容 4 个 impl 与外部 `Arc<dyn LazySource>`。
- `zip::RangeSource` 删除，复用中立端口；`LazyRange` 桥删除。
- `remote::RemoteTransport` 对齐 `len()`/`read_into`，保留别名兼容。

### 6.3 数据流（远程按需读取，不变）

```
HttpRemote.open → 探测总长 → Arc<dyn RangeSource>
  → CachedRemote(内存 span + 可选 DiskCache) → 缺段回源 / 跨片 ShardSet
  → storage LazyRemote 适配 → format 装配 ZIP/Manifest
```

## 7. 命名与职责复核

- 模块名均为领域概念（error/crc/sha2/rng/scalar/name/toml/json/wire/zip/remote/coord/stream），**无 utils/common/helper/misc/base/manager/types 兜底**。
- 待正名项：未发现与 std 标准库撞名的模块；`remote_cache` 为簇名，可在落地时复核是否改为 `cache` 以贴领域词。
- 模块头 doc 现状：多数已写职责/不变量/线程模型；`coord.rs`、`stream.rs` 为在途新文件，落地时补齐「它不负责什么」段。

## 8. 分批计划（每阶段可编译、测试全绿）

### P0 — 端口统一（E + #77）
- 文件：`wire.rs`（中立 trait 落点）、`storage.rs`、`zip.rs`、`remote.rs`、`format/container.rs`
- 净减：≈8 行（删 LazyRange 桥 14 + zip trait 6，新增中立 trait 12）
- 风险：中高，跨四侧；回滚：单 commit，`git revert`
- 门禁：`cargo check --lib`、`cargo test --lib` 保持 1058 passed

### P1 — 校验与锁映射消重（G）
- 文件：`remote.rs`、`remote_cache.rs`
- 净减：≈43 行；抽 `check_range` + 锁守卫
- 风险：中；先抽辅助再逐处切换，每处对照既有断言
- 门禁：remote 36 测试 + lib 全绿

### P2 — 泛型薄封装（C）+ 生产 expect 收口
- 文件：`wire.rs`、`json.rs:98`
- 净减：≈6 行；`json.rs:98` 生产 expect 改为带上下文的 `?`/校验（不算减码，属红线合规）
- 风险：低

### 条件项 — i18n 处置（须先拍板）
- 若废弃：删 `i18n.rs` + mod 挂载 + 7 测试，净减 139 行；同步移除 `toml.rs:4` 注释引用
- 若保留：补一个真实消费方，或降级为未接入预留并在 doc 标注

### 条件项 — `punch_hole` 预留切口（须先拍板）
- `remote_cache.rs:207-219` `#[allow(dead_code)]` 包裹的 punch-hole 回收，当前无调用方（LRU 淘汰器未接线）。
- 处置二选一：(a) 随淘汰器接线后去掉 allow；(b) 确认远期不用则删除该段（含 feature `remote-hole` 关联），消除唯一 allow 遗留。

## 9. 不值得减的项（引用次数 / 成本 / 收益）

| 项 | 引用 | 改动成本 | 收益 | 裁定 |
| --- | --- | --- | --- | --- |
| `toml::table_array` | 2 调用 | 内联/改名 | 0 行，损语义名 | 保留 |
| `crc32` 一次性 API | 11 外部 | 合并进 Crc32 | 0 行，损便捷 | 保留 |
| `coord.rs` / `stream.rs` 碎片 | cli 各 2 文件 | 并入大文件 | 减 2 个文件，增耦合 | 保留独立 |
| 手写 JSON/CRC/HTTP/base64 | 见 H | 引外部 crate | 大但触红线 | 否决替代 |
| scalar/name 登记宏 | 编译期 | 改运行期表 | 负收益 | 保留宏 |

## 10. 待用户裁定

1. **i18n.rs（139 行）**：废弃预留可删，还是承诺能力需补消费方？这是唯一能把减码比例拉高的单项。
2. **40% 减码目标**：在「不加依赖、不删能力、不删测试」红线下实测可达 ≈1.6%（确定）/ 5.5%（含 i18n）。是否放宽某条红线（例如允许引入指定成熟 crate、或确认一批预留能力可删），需明确后再定目标。
3. 中立端口 trait 落点：`wire.rs` 字节域，还是紧邻 `error` 的叶子段（阶段 1 落地前定）。
