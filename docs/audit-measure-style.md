# measure 视角全仓推广：可同类优化点盘点

> 基线：工作树 `/Users/fei/Documents/llm`，rustc/cargo 1.100.0 stable，edition 2021。
> 口径沿用 `audit-recheck.md`：带锚点陈述为【事实】；无 bench / 分配计数支撑的性能判断标【推断】，不写倍数。
> 本轮视角与 `src/alloc/measure.rs` 已落地的一套优化对齐：① unsafe 边界收到最小强制面；② 泛型抽象闭合；
> ③ 判断原子/Cell 是否真有必要；④ 热路径内联；⑤ 防御性下溢 / 降级；⑥ 重复代码收敛、减码。
> 前序 21 项问题池见 `audit-recheck.md`，本文只做本轮全仓复核、增量定位与误改路径排除，不重复其大段论证。

## 0 基线实测

| 项 | 实测 | 口径 |
|---|---|---|
| src `.rs` 物理行 | 31423 | `find src -name '*.rs' \| xargs wc -l` |
| unsafe 分布 | driver.rs 88 / storage.rs 6 / measure.rs 4 / reference.rs 2 | `grep -rc unsafe` |
| unwrap/expect/panic 总量 | 641（含测试段） | `grep -rn` |
| 生产段（首 `mod tests` 之前）unwrap/expect/panic | 18 处，逐条分类见 §2 | 脚本按测试模块边界切分 |
| 窄化数值 cast（u8/i8/u16/i16/u32/i32/u64/i64） | 190 处（含 codec/dtype 位级受控路径） | `grep -rn ' as u8…'` |
| 冗余零初始化 `vec![0;` | 1 处，且在测试段 | `grep -rn` |
| 裸 `#[test]` | 仅宏定义（test.rs / testkit iai/bench），业务代码无违规 | `grep -rn '#[test]'` |
| 原子类型 | 除 measure.rs 外仅 `sampler.rs` `AtomicU64` 一处 | 见 §3 排除项 |

测试基线（上一轮门禁）：lib 482 passed/6 ignored、agent 18、cli 12、testkit 95/2、xtask 34、0 failed。本轮未改源码。

## 1 五视角扫描结论

| 视角 | 结论 | 证据 |
|---|---|---|
| unsafe 边界 | 已收敛到 Rust 安全模型强制面，无可再删；剩余 4 文件均为 C ABI 函数指针类型 / `unsafe impl Send/Sync` / GlobalAlloc unsafe trait / extern C FFI / 裸指针造切片与 Vec 重解释 / Pod 拷贝 | driver.rs、storage.rs、measure.rs、reference.rs |
| 泛型抽象闭合 | measure 已补 `wrap(inner: A)` 构造路径；其余生产泛型未见"参数无外部构造入口"同类缺口 | 逐文件核查 |
| 原子必要性 | 仅 sampler 一处原子，属 trait `Send + Sync` 契约强制，**不可**降 Cell（§3 排除） | sampler.rs:37,53 |
| 防御性 | measure 已 `wrapping_sub` 防倒挂；其余下溢/截断缺口集中在 json UTF-8 与 zip 位宽（§2-P0） | json.rs:280、zip.rs |
| 重复收敛 | 数值工具（clamp/argmax/softmax/gelu）跨模块无手写重复；softmax/gelu 分层为参考 oracle 泛型 / 采样器 f32 / 真机桥桩，语义不同构，不强行合并 | reference.rs、sampler.rs、driver.rs |

## 2 分级清单

### P0 正确性硬缺陷（前序已记，本轮复核仍在，建议优先修）

| # | 锚点 | 现状【事实】 | 机理 / 建议动作 | 风险 |
|---|---|---|---|---|
| P0-1 | `src/std/json.rs:280` | 解析 JSON 文本字面量时逐字节 `out.push(b as char)` | 非 ASCII 的多字节 UTF-8 序列被逐字节当 Latin-1 字符回填，损坏文本。建议：连续非转义字节累积进 `Vec<u8>`，结束后 `String::from_utf8`（失败回退 U+FFFD）再回填；与 `:270` 的 `from_u32(…).unwrap_or('\u{fffd}')` 口径一致 | 中（重写该解析循环，需补多字节中文/emoji 回归用例） |
| P0-2 | `src/std/zip.rs:155-156, 305, 311-313, 325-327, 332-333, 337, 413-415, 421, 438-439, 447, 449` | 写侧 `len as u32` / `name_bytes.len() as u16` / `entries.len() as u16` / `cd_size as u32` / `local_offset as u32`；读侧 `le_u32(…) as u16`，均无宽度校验 | 超宽静默截断，产出损坏 zip。建议：打包前校验 `len <= u32::MAX`、名字长度与条目数 `<= u16::MAX`，超限返回 `FrameError::Format`；读侧 u32→u16 同样比对后报错而非截断 | 中（需补超宽输入拒绝用例） |
| P0-3 | `src/dtype/codec.rs:680-683` | `unpack_q3_scales(raw: &[u8])` 内 `raw[k*4..k*4+4]` 直接切片，长度契约只靠调用方保证 | 契约破坏时切片越界 panic。建议：入口补 `raw.len() >= 12` 校验或文档化前置不变量；与 `read_bytes` 的 `get(...).ok_or_else(…)?` 口径对齐 | 低 |

### P1 低风险、可立即落地（measure 同类小改进）

| # | 锚点 | 现状【事实】 | 建议动作 | 收益口径 |
|---|---|---|---|---|
| P1-1 | `src/std/json.rs:80-91` | 先 `map.keys().collect()` 排序，再 `map.get(*key).expect(...)` 二次哈希查找 | 收集 `(&key, &value)` 元组按 key 排序后直接持有 value，消除二次查找与该处 expect | 【推断】省一次哈希查表；减一行 expect |
| P1-2 | `src/dtype/codec.rs:154-158, 172-174` | `read_bytes` / `read_u32` 内 `raw.try_into().unwrap()` | 长度由 `block.get(at..at+N)` / `unwrap_or(&[0;4])` 前置保证，try_into 不可能失败；属前置不变量型，保留 unwrap 即可，补一行注释说明长度已保证 | 文档口径一致，无行为改动 |
| P1-3 | `src/device/driver.rs:224`、`src/weight/mod.rs:55-59` | `ctx.as_ref().expect(...)`、闭集 REGISTRY 查表 `.expect(...)` | supports 为真时 ctx 必 Some；REGISTRY 与 FormatKind 一一对应。均为闭集不变量型，保留；补不变量注释即可 | 文档口径一致 |
| P1-4 | `src/format/format.rs:191-202`、`src/device/driver.rs:587-593, 899-905`、`src/reference.rs:1715-1723` | 装配期加载随仓 `registry.toml` / format 档案，路径 utf-8、解析、档案有效均用 expect | 属随仓打包不变量（构建缺陷而非运行时输入错误），OnceLock 闭包不能返 Err，改造需把装配结果改走显式 `Result` 入口；当前可保留，建议注释标明"装配期不变量" | 低；彻底加固列入 P2 |
| P1-5 | `Cargo.toml:14` | `toml` 启用 `serde` feature；src 内无 `Deserialize/Serialize` derive | 注释写明 "serde only exposes Value/Table, no derive"，该 feature 可能是 Value/Table 解析路径所需，**不是确定冗余**。删除前须先实测关闭后 `cargo check --workspace` 是否编译通过；未验证前勿删 | 待验证 |

### P2 留待：热路径 / 架构重构（前序已建档，本轮不展开改动）

| 类别 | 条目（详见 audit-recheck.md 对应编号） | 本轮复核口径 |
|---|---|---|
| 热路径重复分配 / 重排 | D4：registry ordered `to_vec+sort`、top-p 全量 sort、scheduler 每步重排、`Shape::new` 恒 `to_vec` | Engine 未闭环，无可达热路径，留待真实 forward 落地后以 bench / 分配计数驱动，禁止凭推断改 |
| 全物化 / 零初始化 | D1：read_view 解码进新 Vec、write_view 新建 Vec | 参考 oracle 路径，性能归厂商栈（D2 matmul tiling 同理不改） |
| 后端清单单点派生 | B1 / 盲19：framework ports_for 7 臂、pipeline 6 块字符串比较 + 硬编码 `gpu(vendor,0)` | 新增一栈需同步 6 处；收敛为单一常量派生属架构项，风险中 |
| 胖接口拆分 | C2：Dispatcher 同体承担注册/过滤/排序/回退/执行；Communicator 9 方法违反 ISP | 依赖错误模型先稳（#4），高触碰面，靠后 |
| 错误链与静默降级 | C3 / 盲9 / 盲10 / 盲11：run_any 只留 last、error source 恒 None、三处静默降级、锁中毒 else 分支 | 桥/上下文缓存的锁中毒口径已随 `LazyCache` 集中到 `alloc/cache.rs`；graph.rs:204-217 读侧中毒回退 0/空表且写侧上抛 InvalidState，口径自洽 |
| 枚举 ↔ TOML ↔ 工厂完整性 | B2 / 盲20：未知名静默降级 Custom；无 OpKind↔工厂编译期闭包校验 | 建议 xtask 装配期校验，未知名硬失败 |
| 死扩展点 | 盲21：`autotune_cost` 恒 0.0，全仓无生产覆写 | 接线或删访问器二选一，待 P2 范围裁决 |
| 并发语义 | 盲14：sampler load→xor→store 非事务 Relaxed | 当前 Engine `&mut self` 单线程，竞态不可达；真共享并发时再改事务化 |

## 3 本轮排除的误改路径（实测证据，避免下游重复尝试）

1. **sampler `AtomicU64` 不可降 `Cell<u64>`**：`Sampler: Send + Sync`（`src/engine/sampler.rs:37`），`TopPSampler.state` 必须满足 Sync；`Cell<u64>` 非 Sync，改了会违反 trait 边界。这与 measure 的 TLS `Cell` 不同——measure 计数在线程本地、不跨线程共享。
2. **`src/weight/source.rs:234` `vec![0; 4]` 在 rstest 测试段**（`capacity_mismatch_rejected`），非生产代码，无需优化。
3. **toml `serde` feature 暂不能判定冗余**：依赖内注释表明 Value/Table 解析启用该 feature；src 无 derive 不代表依赖内部不用。删除前以关闭 feature 后的编译结果为准。
4. **codec 位级 f16/bf16/fp8 转换不是重复实现**：集中在 `src/dtype/float.rs` 单模块（带 RNE/次正规/NaN），driver 经 `use` 复用，codec 为消费方（前序 D6 结论本轮复核成立）。
5. **生产段 18 处 unwrap/expect 多数为前置不变量型**：闭集查表、装配期随仓档案、长度已被 `get` 保证、空集合已被前置分支排除；不构成错误处理缺口，不应一律改 `?`。

### 3.1 并发 / 分配标杆调研与落地决策（2026-12-02）

联网对标标准库与 Rust 生态标杆，结论与处置：

| 方向 | 标杆口径 | 本仓决策 | 依据 |
|---|---|---|---|
| 并发懒加载缓存 | 低竞争用 `Mutex<HashMap>`；高竞争多线程才需 DashMap 分片锁 | **落地** `alloc::cache::LazyCache<K,V>`，收口 driver `BRIDGES`/`CTXS` 两处同构 `OnceLock<Mutex<HashMap<…>>>`；不引入 DashMap | 引擎当前单线程骨架，锁竞争不可达，分片锁属过度设计 |
| Arena / bump 分配 | 适用同生命周期、phase-oriented 的大量短生命周期分配；批量释放快但不支持逐个回收、不跑 Drop | **不落地** | Engine 未闭环、无可达热路径，现在造 Arena 是无消费死代码（同 R7 休眠设施教训） |
| 对象池 / VecPool | 复用容器免反复分配；但无 bench 对比 `Vec::with_capacity` 时属不必要复杂度 | **不落地** | 无回收场景与分配计数基线；留待真实 forward 路径以 bench 驱动 |
| 新 `Allocator` trait | 1.100 stable 但仍为 `unsafe trait`，deallocate/grow/shrink 仍 unsafe fn；`#[global_allocator]` 只认旧 `GlobalAlloc` | **维持** measure 走旧 `GlobalAlloc` 路线 | 前序探针实测：新 trait 不能注册全局分配器，也躲不掉 unsafe |

落地改动：`src/alloc/cache.rs`（`LazyCache`：`get_or_insert_with` entry 单次查找、`values_cloned` 遍历克隆、锁中毒口径集中一处）；`device/driver.rs` 两处缓存改接入，净减约 15 行；顺手删除 native 段顶层冗余的 `HashMap/OnceLock` import（使用方均有局部 use）。

### 3.2 alloc 模块粒度复盘（第二轮，少文件 / 高复用取向）

**现状体量**：`src/alloc` 共 332 行——`measure.rs` 215（分配取证）、`cache.rs` 107（并发共享态）、`mod.rs` 10（注册与文档）。两子件原语不重叠（TLS+Cell+原子计数 vs OnceLock+Mutex+映射表），无公共样板可抽。

**剩余候选逐项裁决**（本轮全仓精扫，判断是否值得再进一个文件）：

| 候选 | 落点 | 裁决 | 理由 |
|---|---|---|---|
| 只读装配单例 `OnceLock<T>` | meta.rs:118、format.rs:192、format/mod.rs:55、driver.rs:387/2158/2173/2638/2793/3119 | **不提取** | OnceLock 是 std 直通原语，loader/返回类型各异；再包一层 `LazyOnce` 属薄封装过度抽象，不减实质代码 |
| 计数表 `Mutex<HashMap<OpKind, usize>>` | graph.rs:198 `KindCount` | **不复用** LazyCache | 语义为持锁累加已有值；LazyCache 是 miss→loader 装配→克隆返回，不修改已存值，不同构 |
| 容量 / 对齐计算 | weight/compress/stream 等 `with_capacity`、`div_ceil` | **不提取** | 容量表达式各按业务形状推算，无重复通用辅助；位宽分片属 codec 域 |
| `Arc<dyn …>` 工厂注册 | nn/layers、format、framework、registry | **不进 alloc** | trait 对象所有权共享属业务装配域，不是分配基座原语 |
| Arena / 对象池 | 预留位 | **不落地** | 标杆（burn chunk/slice Arc 计数回收、ruvllm generation 批量 reset + KV 多 size class 池、oxc AST arena）都以"热路径分配密集 + 明确生命周期/回收"为前提；本仓 Engine 未闭环、无回收场景与计数基线，现在建即死代码 |

**模块设计原则对照**（Rust Book / Google Rust Guide / 工程实践）：按 capability/domain 组织，不做 file-per-type 堆砌；叶子模块用单文件；标准库原语直通不包薄封装；子模块是实现细节，根模块按需重导出。据此 alloc 维持两子件，**不新增第三个文件**。

**本轮减码**：删除 `cache.rs` 中零消费的 `Default` impl（构造一律走 `LazyCache::new()`，静态装配不要求 Default）；`measure.rs` 的 `Default` 作为分配器类型既有约定保留。

## 4 建议落地顺序

1. 先修 P0-1 / P0-2 / P0-3（正确性，带回归用例）；
2. P1-1 顺手收敛二次查找；P1-2/3/4 补不变量注释；P1-5 实测后再决定去留；
3. P2 各项待 Engine 闭环与架构排期，按 `audit-recheck.md` §4 判决清单推进。

## 自检

- 锚点均回源码核实；行号以本轮工作树为准，源码后续演进时以符号为准。
- 性能收益均标【推断】，无 bench / 分配计数，未出现"提升 X 倍"表述。
- 本轮 alloc 改动（cache 接入收口、删未消费 Default）后已复跑 `check` / `clippy -D warnings` / `test`：lib 485 passed/6 ignored、agent 18、cli 12、testkit 95/2、xtask 34，0 failed；P0/P1 改动落地后须再复跑并对照计数基线。
