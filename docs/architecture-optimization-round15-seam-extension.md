# 架构长寿与代码增长控制（round15）— 接缝收口、单源化与扩展手册

> 目标：提升整体架构能力、长期不腐化；后续落地新功能时尽量少加代码；提升质量、压缩整体项目代码量。
> 取证口径：仓内源码实测；改动均通过 check / clippy / fmt / 全量测试回归。冻结的 P2 执行面
> （真实设备内核执行、权重二进制、单态张量通路）在评分与建议中按占位处理，不伪称已生效。

## 1. 基线快照（本轮实测）

| 项 | 基线 |
| --- | --- |
| `src` | 31,339 行 / 87 个 `.rs` |
| `testkit` | 5,317 行 / 18 个 `.rs` |
| `xtask` | 1,142 行 |
| `agent` | 1,321 行 |
| 代码生成原语（`macro_rules!`） | 22 个，覆盖测试、枚举名表、参考内核、厂商栈、标量、字节序、档案来源等重复模式 |
| `rstest!` 用例登记 | 540 处 |
| `src/api/` 接缝 | 5 文件 / 235 行：`contract`（基座）、`operator`（算子内核族）、`dispatch`（选核执行族）、`communicator`（通信族）、`mod` |
| 回归 | lib 481 passed / 6 ignored；testkit 95 passed / 2 ignored；agent 18 passed；xtask 编译通过 |

### 既有防腐化资产（本轮复核仍成立）

- **分层单向依赖**：上层 `engine / pipeline / nn / train / graph` 只依赖 `api` 端口与 `prof` 算子定义，不回引 `Dispatcher` 或厂商内核具体结构（DIP 落地）。
- **注册表 + 工厂注入**：`register_kernels` 只认 `KernelFactoryFn` 函数契约；新增后端只注入工厂，装配遍历不动。
- **双轨登记泛型收敛**：`CandidateTable<K, F>` 消除精确键 / 按名两套 HashMap 字段与存取样板。
- **名表单源**：封闭枚举走 `name_enum!`、开放轴走 `open_enum!` / `open_label!`，`as_str` / `from_name` / `Display` 同源生成，新增变体不会漏同步映射。
- **栈内宏**：参考内核 `ref_unary!` / `ref_binary!` / `ref_kernel_factory!`；厂商栈 `native_l3!` / `native_l4!`；层 `stateless_layer!` / `norm_layer!` / `leaf_store!`。

## 2. 本轮落地改动

### 2.1 门控 feature 清单单源化（消除两份手写字表）

**位置**：`src/device/framework.rs:551`（`gated_features!` 宏）、`:568`（清单调用）。

**改动前**：`feature_enabled` 的 11 个匹配臂手写一遍 feature 字面量；`#[cfg(test)]` 的
`KNOWN_GATED_FEATURES` 又手写同一组 11 个名字。两份列表靠对账测试保持一致，新增栈要改两处，
漏改其一即出现「档案登记了 feature 但门控静默回落未启用」或「测试枚举游离」。

**改动后**：`gated_features![...]` 只登记一份字面量清单，宏同时生成：

- `feature_enabled(feature)` 的 `cfg!(feature = $feat)` 匹配臂；
- 测试枚举 `KNOWN_GATED_FEATURES`（仍 `#[cfg(test)]`）。

新增后端 feature 的代码路径：清单追加一个字面量 → `Cargo.toml` 的 `[features]` 接线 →
`framework.toml` 档案登记；不再手写第二份名字表。

**收敛效果**：删除 11 行重复匹配臂 + 11 行重复测试清单；门控判定与测试枚举同源，对账测试
`archive_features_align_with_manifest_and_gate_table`（`framework.rs:892`）继续把关三方一致。

### 2.2 api 接缝收口（前几轮成果，本轮复核锚点）

- 公共边界（`Send + Sync`）、输入 / 输出载荷别名、共享类型只在 `contract.rs` 定义一次；
  组合 trait 不再重复声明 `Port`。
- 端口按族分文件，依赖链无环：`contract → operator → dispatch`，`communicator` 独立。
- 12 个端口符号 + `Port / Inputs / Outputs` 由 `mod.rs` 统一再导出，消费方路径不变。

## 3. 扩展手册：新功能最少代码路径

> 原则：先找对应接缝与既有宏；重复样板先抽宏 / 泛型，不在上层复制分支。下表是各类产物的落点。

| 新增产物 | 改动点（接缝 / 宏 / 档案） | 不应做的事 |
| --- | --- | --- |
| 参考内核（主机 oracle） | 用 `ref_unary!` / `ref_binary!` 描述解包与逐元素运算；在 `ref_kernel_factory!` 清单加 `("ref-<op>", $struct)`；`registry.toml` 加内核条目 | 不手写 `Operator` / `Kernel` 全套 impl；不在装配侧按算子名写 if 分支 |
| 厂商栈内核 | 栈内 `native_l4!` 注入 backend / 字段 / 前缀 / 工厂 / 映射缓存；工厂满足 `KernelFactoryFn`；档案登记门控与精度集合 | 不在 `pipeline` 装配桥里加按栈分支；不复制 probe/driver/firmware 三件套（走 `native_l3!` 通用适配器） |
| 算子族 | `prof::operator::OpKind` 经 `open_enum!` 加一行族名；需要反向规则时在装配桥挂 `Operator::adjoint` | 不另起一套算子族标识；不手写 `as_str` / `from_name` 映射 |
| 模型层 | 无状态 / 归一化层走 `stateless_layer!` / `norm_layer!`；有状态复合层实现 `Layer` 并经 `LayerFactory` 登记到 `LayerRegistry` | 不在核心层写按具体层类型的 match 派发 |
| 封闭枚举（策略 / 精度 / 状态 / 绑定等） | `name_enum!` 加一行 `Variant => "snake_name"` | 不手写 `Display` / 反解映射两份 |
| 门控后端 feature | `gated_features!` 清单 + `Cargo.toml` feature 聚合 + `framework.toml` 档案；平台约束由档案声明 | 不在各处复制 `cfg!(feature = "...")` 字面量；判定只进 `feature_enabled` |
| 配置驱动选核偏好 | `profile::OperatorConfig`（签名 / 策略链 / 资格谓词 / 回退链）经档案装载；内核只暴露 `strategy` / `autotune_cost` | 不在算子内核里硬编码设备 / 精度 / 布局偏好 |

## 4. 防腐化规则（后续提交自检）

1. **依赖方向**：`std / storage / shape / dtype → device / tensor → prof / strategy / profile → api → registry / reference → context / graph / nn / pipeline / train / engine`。上层不得回引下层具体装配结构。
2. **上层只依赖端口**：`pipeline / graph / nn / train` 持 `dyn KernelRegistry / KernelRunner / ExecutionContext / Operator`；新增实现不改变上层签名。
3. **名表与键单源**：规范名、注册键、档案锚点只在一处定义；第二处出现同名列表即应抽宏或常量。
4. **重复三次即抽象**：同一结构在两个以上栈 / 算子 / 层复制时，先抽泛型或宏，再复制条目。
5. **配置进档案**：设备归属、精度集合、策略链、回退序、后端门控由 TOML 档案决定；代码只留判定与遍历。
6. **错误可追溯**：候选失败沿 `FrameError` 链收敛，根因不被末错误覆盖；新增错误走既有 `FrameError` 变体。
7. **测试只走 `rstest!`**：不新增裸 `#[test]`；夹具经 `src/test.rs` 统一暴露。

## 5. 分级 backlog（承接审计 docs/kimi.md）

### P0（闭环前必须，属功能落地，非代码压缩）

1. ~~引擎公开驱动链路：请求入队 → 调度 → 流水 → 采样 → 输出；消除 `Engine` 占位 dead code，补端到端主回路测试。~~ **round17 已闭环**：见 §12。
2. `Context.results` 并发策略：加锁或明确单流持有；补 `unsafe impl Send/Sync` 不变量注释与校验。
3. 真实句柄生命周期：替换 `placeholder_handle` 的 NULL 占位，补打开 / 关闭 / 析构路径。

### P1（架构收敛，直接降低未来代码增长）

4. **god 文件按栈 / 按层拆子模块**：`device/driver.rs`（3,502 行）按后端栈拆 `driver/<stack>.rs`；`reference.rs`（2,497 行）按算子族拆 `reference/kernel/`。拆分只搬移、不改语义，先于后续栈扩张。
5. **Dispatcher 职责拆分**：登记 / 配置装载归装配侧，选核查询归 `KernelSelector` 实现，执行顺延归 `KernelRunner` 实现；缩小单一结构体职责面。
6. **工厂表化**：后端端口构造按「档案 binding → 端口构造函数注册表」分派，替代 `ports_for` 的规则遍历；新增后端向工厂表注册构造函数。

### P2（增强与打磨）

7. 接口拆分：`Communicator` 已拆 `Collective / P2P`；`KernelRegistry` 查询与执行面可按使用方再收窄。
8. 错误源链：`FrameError` 包装底层 `io::Error` / FFI 错误码，Display 输出 cause 链。
9. 配置通道：补环境变量 / CLI 对档案的覆写；评估运行时局部重载（注册表重建边界已存在）。
10. 单态内核通路：装配桥接通 `B::Tensor<E>` 与 `TypedTensor<R, E>`，释放 `KernelOp / Forward` 编译期零成本抽象收益。
11. autotune 代价：用 `BenchSpec` 实测代价回填 `autotune_cost`，替代默认 0 与登记顺序。

## 6. 本轮回归证据

- `cargo check --all-targets`：无 error / warning
- `cargo clippy --all-targets`：0 warning / 0 error
- `cargo fmt --check`：干净
- `cargo test --lib`：481 passed / 0 failed / 6 ignored
- `cargo test -p testkit`：95 passed / 0 failed / 2 ignored
- `cargo test -p agent`：18 passed / 0 failed
- `cargo build -p xtask`：通过

---

# round16 — 业界对照、全域扫描与复用收口

## 7. 基线快照（本轮实测）

| 项 | 基线 |
| --- | --- |
| `src` | 31,524 行 / 89 个 `.rs` |
| `testkit` / `xtask` / `agent` | 5,317 / 1,142 / 1,321 行 |
| `rstest!` 登记 | 540 处 |
| `.clone()` / `.to_vec()` / `.collect` | 283 处（绝大多数为 `Arc<Storage>` / `Arc<dyn Kernel>` 引用计数克隆与装配期值克隆，非热路径字节拷贝） |
| 新增基座域 | `src/alloc/`：`measure`（计数分配器 + 测量窗口）、`cache`（`LazyCache` 按键懒加载并发表） |

## 8. 业界框架对照（联网调研 → 本仓现状差距）

| 维度 | Burn / Candle 等成熟实践 | 本仓现状 | 差距与去向 |
| --- | --- | --- | --- |
| 分层链路 | Burn：`Tensor → Bridge → Dispatch → Backend`；后端目录固定，装饰器在 dispatch/train 层包裹，不侵入张量 | `api` 端口 → `registry` 选核执行 → `reference`/`device` 后端 → `pipeline/nn/train/engine` 上层；`Backend`/`BackendTensorLike` 装饰位已留 | 链路对齐；剩余差距在单态装配桥（见 P2-10） |
| 张量视图 | Candle：`Arc<Storage>` + `Layout`，reshape/slice 只改元数据、不拷字节 | `TensorView` 共享 `Arc<Storage>`，`view`/`slice` 只改几何元数据 | 视图语义对齐；几何容器仍是 `Vec<usize>`，每片走堆分配（见 P1-12） |
| 内核选择 | 查表分派，键含 `(arch, op, shape-bucket)`；编译期默认 + 实测覆写，分派点无散落 match | `CandidateTable<K,F>` 双轨表（精确键 + 族回退），策略链位次 + autotune 代价排序 | 表化雏形已在；shape 未入键、代价默认 0（见 P2-11、P2-13） |
| 内存 | 计数分配器埋点基线；缓冲池 / arena 复用；单 encoder 图内批量提交 | `alloc::measure::CountingAlloc` 线程局部计数；`LazyCache` 已被后端桥/上下文复用（`driver.rs:736,789`） | 取证基线就位；池化复用属后端落地项（P2-14） |
| 错误 | 底层 `io::Error` / FFI 错误码经 cause 链包装，Display 可追溯根因 | `FrameError` 变体收敛，末错误上抛 | 源链包装缺口（沿用 P2-8） |

## 9. 本轮落地改动

### 9.1 候选排序：位次与代价在比较器外各算一次（`src/registry.rs:479`）

原实现把 `strategy()` / `autotune_cost(inputs)` 放进 `sort_by` 闭包：排序配对为 O(n log n) 次，每个候选的策略位次与代价被重复计算。改为先映射成 `(rank, cost, Arc<dyn Kernel>)` 元组数组，再按元组排序、取回内核。

- 行为等价：排序键（先位次后代价）、平局口径（`partial_cmp` 退化为 `Equal`）不变；
- 收益： trait 调用从 O(n log n) 次降到 O(n)；未来 `autotune_cost` 接入实测回填后，同一次选择不会被重复采样；
- `Arc` 克隆次数不变（每候选一次），未新增字节拷贝。

## 10. 扫描发现：复用与优化点（分级 + 锚点）

### P1（落地前优先收敛，直接降低未来代码增长）

12. **几何容器去堆分配**：`Shape.dims: Vec<usize>`（`shape.rs:16`）、`Strides.strides: Vec<usize>`（`shape.rs:123`）；`slice` 经 `dims().to_vec()` + `as_slice().to_vec()` 各建一次堆数组（`tensor.rs:128-141`）。ML 张量秩普遍 ≤ 4，可换 `SmallVec<[usize; 4]>` 或定长秩位掩码，消除视图切片的堆分配。前置：`shape` 与 `tensor` 当前带未提交改动，先稳定工作树再迁。
13. **god 文件按族拆子模块**（沿用 P1-4）：`device/driver.rs`、`reference.rs` 体量最大；拆分只搬移不改语义，先于后端栈扩张。

### P2（增强与打磨）

14. **分配池化 / 缓冲复用**：在 `alloc` 域落地 arena / 复用表；后端缓冲申请走池，避免每算子新建 `Vec<u8>`。当前计数分配器只提供基线。
15. **选择键补 shape-bucket**：`OpKey` 增加形状桶（decode m=1 / prefill m=K），与实测代价回填一起接入 autotune；分派点继续走查表，不增 match 臂。
16. **日志解码复用 canonical 原语**：`engine/sampler.rs:144` `read_logits` 手写 F32/F64 字节解包；`dtype.rs:136` `decode_host_f64` 已是全精度单点解码。收敛到该原语可删重复解包与截断判定；注意 logits 仅接受浮点精度，复用前保留精度白名单，避免把整型误纳入。
17. **注册表泛型基座（可选，克制）**：`format/mod.rs:54` 编解码静态表与 `nn/layer.rs:89` `LayerRegistry` 同为 `HashMap<Kind, Arc<dyn Factory>>` 的登记/解析样板。若第三处同类注册表出现，再抽 `Registry<K: Eq+Hash+Clone, V: Clone>` 泛型基座；当前两处差异（静态 OnceLock vs 持有可变表、返回 `Result<Arc>` vs `Option<&Arc>`）不强行统一，避免过度抽象。
18. **设备标识借用访问器**：`DeviceId` 含 `Vendor`（`Box<str>`，`name.rs:131`）非 Copy；`TensorView::device()` 与 `Backend::device_id()` 返回 owned，分派路径多次调用会重复克隆厂商字符串。可补 `device_ref() -> &DeviceId` 借用入口，只在需要跨边界持有处才克隆。
19. **存储构造折叠**：`storage.rs:247/260/273` 三个 `from_host*` 构造体同构；可抽私有 `from_owned(bytes, dtype, device)` 收口 `Arc::new(Self{..})` 样板（幅度小，随存储域稳定后再做）。

### 维持现状（刻意不抽象）

- `engine/sampler.rs:135` `sampler_for` 仅两分支（贪心 / nucleus），工厂表化属过度设计；第三策略出现再入注册表。
- `reference.rs` 内 F32/F64 单态分派臂为泛型实例化入口，保留显式双臂；收敛交由既有 `ref_*!` 宏。

## 11. 本轮回归证据

- `cargo check --all-targets`：无 error / warning
- `cargo clippy --all-targets`：0 warning / 0 error
- `cargo fmt --check`：干净
- `cargo test --lib`：486 passed / 0 failed / 6 ignored
- `cargo test -p testkit`：95 passed / 0 failed / 2 ignored
- `cargo test -p agent`：18 passed / 0 failed
- `cargo build -p xtask`：通过

---

# round17 — 推理主回路闭环（Model 端口 + 引擎真实产出）

## 12. 本轮落地：从占位骨架到可运行主回路

### 12.1 缺口定位

`Engine` 此前是 `#[allow(dead_code)]` 占位：`step()` 调度、分配 KV 后直接返回空 `Vec`，前向 / 采样 / 解码全部悬空；调度器、请求状态机、分页 KV、采样器、分词器各自单测就位，但从未拼成一条闭环，仓内无任何构造调用方。

### 12.2 设计：抽出 `Model` 前向端口

新增 `src/engine/model.rs`（15 行）：

```rust
pub trait Model: Send + Sync {
    fn forward(&self, ids: &[u32], vocab_size: usize) -> Result<TensorView>;
}
```

- 引擎只依赖该端口取一维 logits，再交采样器抽 token；网络结构、权重包、设备句柄、编译产物全部归模型实现持有。
- 引擎**不再持有** `pipeline: DevicePipeline` 与 `weights: WeightBag`：消除第二份参数源与执行归属，避免权重 / 前向状态双向漂移。`DevicePipeline` 仍供 nn / optimizer 经 `run_one` 使用，职责不重叠。

### 12.3 `Engine.step` 真实链路

调度批次（prefill ∪ decode）→ prefill 按 prompt 长度分配 KV → 每请求快照序列与采样配置 → `model.forward` → `sampler.sample` → 分词器解码 → 累计 token，按 `max_new_tokens` 或 eos 判定结束 → 回收结束请求 KV。

- 借用边界：先在 `get_mut` 借用内快照 `ids` 与 `sampling`，释放调度器可变借用后再跨模型 / 采样器 / 分词器调用，无别名泄漏。
- 结束口径：达上限 `Request::is_finished()` 或命中 `tokenizer.eos_token()` 即 `finished`；实际 KV 回收沿既有调度器 `take_finished` 下一跳完成。

### 12.4 端到端测试（`rstest!`，无裸 `#[test]`）

- `engine_loop_prefill_decode_finish_and_recycle`：submit → prefill 产出首 token → 两步 decode 恒定抽同一 token → 达上限结束 → 下一批次为空、请求回收。
- `engine_loop_stops_at_eos_token`：命中 eos 即结束，不等 `max_new_tokens`。
- 测试内 `StubTokenizer` / `FixedModel` 为确定性占位适配真实 `Tokenizer` / `Model` 契约；真实模型实现后续替换该桩，引擎回路与测试不变。

### 12.5 仍属后续落地（不在本轮伪称生效）

- 真实模型前向：nn 层栈 + 注册表选核 + 权重包经 `Model` 实现装配；当前 logits 由占位模型产出。
- 每请求采样器持久化状态：Top-P 采样器内部 xorshift 状态随引擎级单实例持有，按请求独立 RNG 流属 P2。
- 连续批 decode 的 KV 增量读写、prefix cache 命中长度回填，仍由调度器 / KV 管理器后续接通。

## 13. round17 回归证据

- `cargo check --all-targets`：无 error / warning
- `cargo clippy --all-targets`：0 warning / 0 error
- `rustfmt --check`（本轮 `src/engine/**`）：干净
- `cargo test --lib`：494 passed / 0 failed / 6 ignored（引擎域 29 passed，含 2 条新闭环测试）
- `cargo test -p testkit`：95 passed / 0 failed / 2 ignored
- `cargo test -p agent`：18 passed / 0 failed
- `cargo build -p xtask`：通过

## 14. round18：`src/std` 基座评估（架构 / 性能 / 质量 / 减量）

### 14.1 盘点基线（本轮实测）

`src/std` 共 11 个 `.rs`、2544 行，纯叶子层（不回引 device/tensor/dtype 上层），对内仅再导出 `Table/Value/Json/Digest/Crc32/Archive` 等少数类型，其余 `pub(crate)`。

| 文件 | 行数 | 角色 | 成熟度判定 |
| --- | --- | --- | --- |
| error.rs | 127 | 统一 `FrameError` + 源链 + `From<io::Error>` | 对齐良好，保留 |
| name.rs | 146 | 名表单源宏（`name_enum!/open_enum!/open_label!`） | 对齐良好，保留 |
| scalar.rs | 207 | 分层能力 trait + blanket impl + 宏登记 | 对齐良好，保留 |
| toml.rs | 268 | 外部 `toml` crate 薄适配 + `FromSource` 抽取契约 | 已是适配层，保留 |
| wire.rs | 356 | 字节线原语 + `Cursor/Writer` 对称游标 | 宏驱动、越界判据齐备，保留 |
| crc.rs | 126 | 八路查表 CRC-32，冻结向量锁定 | 正确，标量实现；见 14.4 |
| sha2.rs | 284 | 手写 FIPS 180-4 SHA-256，NIST 向量锁定 | 正确，纯标量；见 14.4 |
| zip.rs | 476 | 手写 ZIP 几何（仅 STORED，复用 crc+wire） | 刻意最小子集；见 14.4 |
| json.rs | 435 | 手写 JSON 子集（值模型 + 编解码） | 本轮修复缺口；见 14.3 |
| i18n.rs | 103 | 目录取值 + 占位符插值 | 功能正确，目录重读留 P2 |
| mod.rs | 16 | 模块清单 | — |

### 14.2 架构结论

- 分层方向正确：std 不反向依赖上层，error/name/scalar/wire 为无状态原语，toml/zip/json 为端口化编解码面；与 Burn 后端分层、Candle Tensor 只认数据不认设备的隔离口径一致。
- 没有发现需要新增 trait 抽象的热点：现有宏（`scalar_impl!/writer_prims!/cursor_prims!`）已消除定宽原语的 if-else 重复；再抽一层会变成无收益的间接层。
- 依赖边界清晰：`toml` 是唯一配置解析器三方依赖；JSON 编解码、内核后端均为可选/端口化。是否为 sha2/json 引入三方 crate 属改变依赖策略，未拍板前不擅自加依赖。

### 14.3 本轮落地改进（json 无新依赖；sha2 见 14.3.2）

#### 14.3.1 `src/std/json.rs`（无新依赖）

1. **修复非 ASCII UTF-8 误码（质量缺陷）**：旧 `string()` 把每个字节 `b as char` 单字符回填，多字节 UTF-8 序列被拆成 Latin-1 续接字符（`é`→`Ã©`、`中文` 乱码）。改为按首字节判定序列宽度（`utf8_len`），整段切片后 `from_utf8` 校验再 `push_str`；非法/续接字节由 `from_utf8` 拒绝，闭合失败即报错。
2. **补齐 UTF-16 代理对（RFC 8259 缺口）**：新增 `read_codepoint()`，高代理（`D800–DBFF`）后紧跟低代理（`DC00–DFFF`）时组合为 `0x10000 + …` 码点；孤立代理回落 `U+FFFD`。
3. **消除对象键克隆（减量）**：`HashMap::entry` 单次查表完成重复键判定与插入，去掉每条目一次的 `key.clone()`；重复键错误仍携带占用键名。
4. 回归测试：`non_ascii_string_roundtrip`、`surrogate_pair_roundtrip`（含字面 `\uD83D\uDE00` 转义两条路径）。

#### 14.3.2 `src/std/sha2.rs`：手写实现 → RustCrypto `sha2` 薄适配（P1 已落地）

- **接口不变**：对外仍为 `Digest = [u8; 32]`、`DIGEST_LEN = 32`、`Sha256::new()/update(&[u8])/finish() -> Digest`、自由函数 `digest(&[u8]) -> Digest`；`weight/merkle.rs` 零改动。
- **实现委托**：内层 `sha2::Sha256`，trait 方法经 `sha2::Digest as Sha2Digest` 引入；`finalize()` 输出 `Array<u8, U32>` 复制进定长数组。NIST 锁定向量（空串 / `abc`）与分块对齐、不同输入不同摘要 4 条测试原样保留并通过。
- **性能/质量收益**：后端运行期检测 x86 SHA-NI、ARMv8 `sha2`、WASM simd，其余目标 soft 兜底；Merkle 完整性摘要按权重体量喂字节，指令路径数倍于旧标量循环；密码学家族经审计。
- **减量**：`sha2.rs` 284 → 95 行（−189 行，约 −66%），删除 64 轮常量 `K`、初始链 `H0` 与手写块压缩 `compress`。
- **依赖代价**：`Cargo.toml` 新增 `sha2 = { version = "0.11" }`（table 形式，兼容 framework 档案对账测试）；传递依赖为纯 Rust 小型密码学工具链 `digest / crypto-common / block-buffer / generic-array / typenum / cpufeatures / hybrid-array / const-oid`，无 C 绑定、无 optional feature 门控（非内核后端，常驻编译）。
- **口径**：`sha2` 是摘要原语，不是配置解析器、也不是设备后端；TOML 仍是唯一配置解析器依赖。

### 14.4 手写原语换 crate 评估（分级决策，未落地）

调用面已核：`sha2` 仅 `weight/merkle.rs`（完整性 Merkle 树，按权重 blob 喂字节）；`json` 用于 `weight/manifest.rs`、`format/stream.rs`、`format/wire.rs`、`format/container.rs`（内部清单/头编码，非网络边界）；`zip` 仅 `std/zip.rs` 内部；`crc` 用于 `weight/patch.rs`、`compress/frame.rs`、`format/container.rs`、`zip.rs`。

| 原语 | 候选 crate | 收益 | 代价 / 风险 | 分级建议 |
| --- | --- | --- | --- | --- |
| sha2.rs | RustCrypto `sha2` 0.11（纯 Rust、no_std 可选、自动 SHA-NI / ARMv8 `sha2` / WASM simd 后端） | 完整性摘要按权重体量跑 megabytes，指令加速数倍于标量循环；家族经安全审计；`Sha256::new/update/finish→[u8;32]` 可做薄适配，`Digest`/`DIGEST_LEN` 类型不变 | 新增一条密码学依赖 + 纯 Rust 传递工具链；NIST 向量回归保留；`finish` 输出映射到定长数组 | **已落地 round18**（见 14.3.2）：薄适配，merkle.rs 语义不变，284→95 行 |
| json.rs | `serde_json` 1.0（反序列化 500–1000 MB/s、序列化 600–900 MB/s，转义/数字/越界边界长期打磨） | 消除手写解析器的转义、代理对、数字精度等长尾缺陷；若未来开放外部清单边界可直接复用 | 当前是内部值模型（自有 `Json` 枚举、确定键序、重复键拒绝）；换 crate 要么保留枚举只换 parse/encode，要么迁到 `serde_json::Value`，牵动 4 个调用点；引入 serde 依赖树 | **P2 维持**：本轮先修缺口；仅当清单要接外部/不可信 JSON 时再评估 |
| zip.rs | `zip` 9.1（捆绑 deflate/deflate64/lzma/zstd 等可选 codec）；`zipcore` 为只解析容器的轻量替代 | 标准解压互通已由现有实现保证；几何解析边界已越界锁定 | 本仓只做 STORED 几何，不做压缩；`zip` crate 拉入未用的压缩 codec 与 time 依赖，违背最小子集；`zipcore` 生态年轻 | **维持手写**：刻意不抽象、不换 |
| crc.rs | `crc32fast`（baseline 16 字节/轮，x86 pclmulqdq / aarch64 crc32 指令加速） | 大流量 CRC 流的 SIMD 提速 | 现有八路查表已属标量优解；调用点多为单帧/单条目校验，非热循环；收益边际 | **P2 暂缓**：仅当压缩帧批处理成为性能热点再评估 |

### 14.5 内部改进与 backlog（无依赖）

#### 本轮已落地

- **i18n 目录缓存（性能）**：`read()` 旧实现每次 `lang()` 都从磁盘重读 `.cargo/i18n/<lang>.toml` 并重跑 TOML 解析。改为 `LazyLock<RwLock<HashMap<lang, HashMap<key, value>>>>`：命中路径只走读锁查键；未命中才读盘解析整条 messages 字典并入缓存，文件缺失记空字典避免重复读盘；读锁中毒按未命中回退，不 panic。新增 `catalog_cache_repeats_stable` 一致性测试。
- **toml 枚举解析去重（减量）**：`enum_list`/`enum_opt` 抽出共用 `parse_enum(name, parse, owner, what)` 单值解析入口；清单传 `label`、单值传 `key` 进错误信息，文案口径不变。`table_array` 作为 `extract_array` 的可读别名保留命名意图，不强行合并。

#### 维持 P2（附约束理由）

- **json 数字口径**：`Num(f64)` 对超 i64 大整数静默取整；`number()` 词法扫描允许零散的 `.eE+-`，靠 `f64::parse` 失败兜底。当前清单里的维度 / 计数均在 2^53 内，无精度事故场景；拆 `NumInt(i64)/NumFloat(f64)` 会牵动枚举定义、序列化与 4 个调用点，待出现真实大整型键 / 计数再做。
- **error.rs io 源链**：`From<io::Error>` 映射为 `Format` 时丢弃 `source()` 链。错误基座的既定取向是只持中性值类型、不回引域模块、不持 `dyn Error`；新增 `Box<dyn Error + Send + Sync>` 变体会背离该取向，故维持现状。待结构化 IO 根因追溯成为刚需时，再连同错误展示层一起评审。

## 15. round18 回归证据

- `cargo check --all-targets`：无 error / warning
- `cargo clippy --all-targets`：本轮 `src/std/{json,sha2,i18n,toml}.rs` 0 warning；全量仅余 `src/compress/parallel.rs:320` 存量 `manual_repeat_n` 一条（既有 WIP，非本轮改动面）
- `rustfmt --check`（本轮 `src/std/json.rs`、`src/std/sha2.rs`、`src/std/i18n.rs`、`src/std/toml.rs`）：干净
- `cargo test --lib`：529 passed / 0 failed / 6 ignored（std::json 8、std::sha2 4、std::i18n 7 含缓存一致性测试、weight::merkle 6 均通过）
- `cargo test -p testkit`：117 passed / 0 failed
- `cargo test -p agent`：18 passed / 0 failed
- `cargo build -p xtask`：通过

# round19 — 权重格式维度 Parity 达标计划（对照 `~/code/llm.u` 与 burn/candle/mistral.rs/vllm/sglang/unsloth/mlx）

- 专项计划见 `docs/weight-format-parity-plan-2026-12-03.md`：十一维评分卡、按 A 纯档案 / B 薄接线 / C 算法密集三档落地、依赖选型与回归门禁。
- 基线口径：本仓 format 3206 + weight 2055 + compress 1302 行；格式/weight/compress 135 条 rstest；全仓 608。
