# 架构优化第四轮：Trait 抽象 / 泛型 / 配置驱动 深度收口

> 范围：主 crate 根级模块 `context / contract / device / dtype / engine / format / graph / meta / nn / pipeline / profile / reference / registry / std / storage / strategy / tensor / tile / train / weight`。
> 方法：仅基于当前仓源码取证，结论标注锚点【文件:行号】；区分【事实】代码现状与【推断】设计意图。本轮不触碰冻结的设备 FFI / 真实后端边界（各栈 Backend、原生句柄、`.metal/.air` 内核注册留 P2）。
> 测试约定：仅使用自研 `crate::rstest!` 宏，不引入裸 `#[test]`。

## 1. 闸门基线与本轮结果

| 项 | 本轮前 | 本轮结果 |
| --- | --- | --- |
| `cargo check --workspace` | 0 error | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning | 0 warning |
| `cargo fmt --check` | 通过 | 通过 |
| `cargo test --workspace` | lib 355 / bin 12 / testkit 56(15 ignored) / xtask 19 | 同基线，**0 failed** |

### 1.1 已落地改动（净减 31 行，删除重复样板、内聚扩展点）

| 模块 | 文件 | 改动 | 行数 |
| --- | --- | --- | --- |
| nn | `src/nn/layers.rs` | 新增私有 `LeafBag` 轨 + blanket `Module` 实现，6 个袋持叶子层删除重复的 `name/parameters/parameters_mut` 委托；9 个工厂空结构体 + `LayerFactory` 实现收敛为单一 `FnFactory` + 构造闭包注册表 | 1050 → **985**（−65） |
| train | `src/train/optimizer.rs` | Sgd / AdamW 两处重复的「可训练且有梯度」过滤循环改走统一迭代条目 | 561 → **557**（−4） |
| prof | `src/prof/parameter.rs` | 新增 `GradEntry` 条目与 `grad_entries()`，把 eligibility 规则上提到参数集类型化迭代 | 120 → **144**（+24，能力内聚） |
| format | `src/format/mod.rs` | 读 / 写两条按族 `match` 分派合并为单一 `OnceLock` 注册表；新增格式只登记一次 | 240 → **254**（+14，去双份分派） |

合计四个文件 1971 → 1940，**净 −31 行**；样板代码删除，扩展性与内聚度提升。所有公开构造器、注册表内容、`state_dict` / `children` / `attrs` / `forward_one` 行为保持不变。

---

## 2. 逐模块诊断矩阵

图例：抽象=trait 端口完备度；泛型=单态轨与零成本抽象；配置=行为可由档案驱动；性能=骨架期占位程度；减码=残留重复样板。评级 ● 良好 / ◐ 部分 / ○ 待补。

### 2.1 context（`src/context.rs`，220 行）

- 【事实】端口：`Stream`(:13)、`StreamQueue`(:21)、`MemoryPool`(:46)、`Context`(:101)；`Context` 实现中立 `ExecutionContext`(:184)。
- 【事实】`MemoryPool::cap()`(:87) 返回硬编码 `usize::MAX / 4`，注释标明真实上限来自 `EngineConfig.gpu_memory_utilization` 探测——容量尚未配置注入。
- 【推断】`StreamQueue` 轮转策略固定为 round-robin，未把选流策略抽象为可替换端口。
- 评级：抽象 ● / 泛型 ◐ / 配置 ○ / 性能 ◐ / 减码 ●。残留项见 §4-P0-2。

### 2.2 contract（`src/contract.rs`，195 行）

- 【事实】中立端口齐备：`ExecutionContext`(:27)、`ExecutableKernel`(:41)、`Communicator`(:58)、`Operator`(:88)、`Kernel`(:123)、`KernelRegistry`(:154)；`Operator` blanket 成 `ExecutableKernel`(:139-147)。
- 【事实】错误标签散落 `format!("{kind:?}")` / `op: name.to_string()`，无统一标签值对象。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ◐。残留项见 §4-P0-3。

### 2.3 device（`src/device/`，1505 行）

- 【事实】`Framework` 开放栈标签(:20)、`Capability`(:46)、`FrameworkAdapter`(:94)、`Platform`(:110)、`FrameworkRegistry`(:236)；`Platform` 的 probe/driver/report 端口默认 `None`(:118-130)。
- 【事实】`Adapter` 原生上下文懒初始化、实测能力探测均标 P2 占位（`framework.rs:167,206,224`）。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ○ / 减码 ●。真实后端接入属冻结边界，见 §6-P2。

### 2.4 dtype（`src/dtype/`，1998 行）

- 【事实】`DType` 27 变体；`QuantCodec` trait(:codec.rs) 固定块布局 + 块解码 / 打包；`Scheme::Legacy` 走布局描述符、`Scheme::Custom` 挂函数指针派发。
- 【推断】codec 内部仍有按 `DType` 枚举的多条 match 分支（57 处 `match`/`DType::` 命中），可进一步按 `QuantCodec` 注册表收敛。
- 评级：抽象 ◐ / 泛型 ● / 配置 ● / 性能 ◐ / 减码 ◐。见 §5-P1-4。

### 2.5 engine（`src/engine/`，1029 行）

- 【事实】`Scheduler`(:scheduler.rs:49)、`PagedKvManager`(:paged_kv.rs:53)、`Sampler` trait(:sampler.rs:37)、`Tokenizer` trait(:tokenizer.rs:5)；`Engine::step` 前向 / 采样为占位(:mod.rs:142-180)。
- 【事实】`Engine::new` 硬编码装箱 `GreedySampler`(:mod.rs:62)，采样器未由配置选择；`estimate_blocks` 可用显存硬编码 1 GiB(:mod.rs:122)，未用 `gpu_memory_utilization`(:profile.rs:50)。
- 评级：抽象 ● / 泛型 ● / 配置 ◐ / 性能 ○ / 减码 ●。见 §5-P1-5、§4-P0-2。

### 2.6 format（`src/format/`，3614 行）

- 【事实】`WeightFormat` trait(:mod.rs:109)；本轮读 / 写分派改为 `registry()`(:117) + `format_of()`(:132) 查表，5 种格式族登记一次。
- 【事实】`pickle` / `zip` 为 `pub(crate)` 内部辅助模块；各格式解析主体为领域逻辑，抽象层已到位。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ◐ / 减码 ●（本轮已收口分派重复）。

### 2.7 graph（`src/graph.rs`，462 行）

- 【事实】`Pass`(:112)、`PassPipeline`(:118)、`NodeVisitor`(:154)；`VMInstruction`(:269)、`Executable`(:286)、`VMExecutor`(:313)，`run` 按 pc 解释(:331-386)。
- 【事实】`Graph → Executable` 指令发射标 P2(:293-295)；拓扑排序按节点编号构造序，环校验留 Pass(:84)。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ○ / 减码 ●。lowering 落地见 §6-P2。

### 2.8 meta（`src/meta.rs`，175 行）

- 【事实】`SCHEMA_VERSION`(:12)、键白名单 `validate_meta`(:18)、`ArchivePaths`(:53) 清单元数据装配 + `OnceLock` 缓存(:99-104)。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ●。无残留重复。

### 2.9 nn（`src/nn/`，1286 行）

- 【事实】`Layer`(:contract.rs:24)、`LayerCore<B,E>`(:63)、`LayerFactory`(:69)、`LayerRegistry`(:85)；9 族内置层。
- 【事实】本轮：`LeafBag` 轨(:layers.rs:23) blanket 供给叶子层 `Module`；`FnFactory`(:611) + `factory()`(:631) 取代 9 个工厂结构体。
- 【推断】叶子层 `weight()` 取参访问器在 4 个含参层间形态一致，可再抽 `ParamIndex` 小壳，但收益有限。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ◐ / 减码 ●（本轮已大幅收口）。

### 2.10 pipeline（`src/pipeline.rs`，158 行）

- 【事实】`PipelineStage`(:19)、`DevicePipeline`(:67) 持 `Box<dyn KernelRegistry>`(:69)；`run_one`(:52) 收敛「选核 → 前向 → 首视图」序列。
- 【事实】`forward` 每步新建 `VMExecutor`(:113)，注释标明真实实现复用 `Executable`(:112)。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ◐ / 减码 ●。执行体缓存复用见 §6-P2。

### 2.11 profile（`src/profile.rs`，1706 行）

- 【事实】`Config` trait(:37) `validate`；三层合并 `merge`(:466/:744)、`resolve`(:758)、装载链 `load_device_file`(:778) / `load_shipped`(:820)；算子资格 `KernelEligibility` 纯判定。
- 【事实】布局集合 / 形状下界「待装配期从算子签名派生，骨架期空集合放行」(:443)。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ●。签名派生见 §6-P2。

### 2.12 reference（`src/reference.rs`，2140 行）

- 【事实】`ReferenceKernel` trait(:677) + 泛型 `HostKernel<H: ReferenceKernel>`(:1414)；`register_reference`(:1469) 登记 14 个主机 oracle 内核；`compare`(:1559) / `allclose`(:1569) 对拍。
- 【推断】14 条登记语句形态同构，可宏批量化，但当前可读性优先，收益小。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ◐ / 减码 ◐。

### 2.13 registry（`src/registry.rs`，691 行）

- 【事实】`CandidateTable<K,F>` 已泛型化双轨(:36-78)；`Dispatcher`(:86) 族路径 + 按名路径；`KernelRegistry` trait 对 `Dispatcher` 做五方法委托(:397-442)。
- 【推断】trait 委托样板属对象安全所必需，可接受；`kind_index` 族→配置名索引已是哈希反查。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ◐。

### 2.14 std（`src/std/`，3021 行）

- 【事实】标量能力分层 trait 栈(`Scalar/Zero/One/Numeric/Arithmetic/Comparable/Float`，`scalar.rs:24-108`)，blanket impl + `scalar_impl!` / `float_impl!` 宏登记；`name_enum!` / `open_label!` 名表代码生成(`name.rs:19/65`)；`toml/json/sha2/i18n/compress` 叶子工具。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ●。名表宏可复用于开放枚举，见 §4-P0-1。

### 2.15 storage（`src/storage.rs`，336 行）

- 【事实】`MemoryBlock` trait(:31)；`StorageKind` 三态 Owned/Slice/Foreign(:120)；`MmapBlock` 零拷贝映射 + `unsafe Send/Sync`(:47-50) + `Drop` 解映射(:108)。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ●。

### 2.16 strategy（`src/strategy.rs`，145 行）

- 【事实】`KernelStrategy`(:15) 名表宏生成；`KernelEligibility`(:38) `matches`/`explain` 纯判定；`KernelPolicy`(:95) 策略链 + 分块 / 线程 / ISA + `validate`(:130)。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ●。

### 2.17 tensor（`src/tensor.rs`，328 行）

- 【事实】`TensorView` 擦除视图(:17)；`Backend`(:169) 关联 `Buffer` / `Tensor<E>`；`BackendTensorLike<E>`(:154)；`TypedTensor<R,E>`(:185) 与 `BackendTensor<B>`(:222) 各自包 `view: TensorView` + `PhantomData`。
- 【推断】两个包装结构重复同一「视图 + 标记」壳，可抽公共 `ViewHolder`。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ● / 减码 ◐。见 §5-P1-1。

### 2.18 tile（`src/tile/`，222 行）

- 【事实】`TileStmt` IR(`dsl.rs`)、`TileLowering` trait、`TilePrimitiveKernel` trait(`primitives.rs:32`)、`ScheduleAnnot` 注解承载线程绑定 / 流水 / 布局。
- 评级：抽象 ● / 泛型 ● / 配置 ● / 性能 ○ / 减码 ●。lowering 落地同 graph 边界。

### 2.19 train（`src/train/`，800 行）

- 【事实】`GradEdge/GradNode/GradGraph`(`autodiff.rs:24/30/41`)；`Optimizer` trait(:32)、`Sgd`(:103) / `AdamW`(:231)、`CheckpointIo`(:checkpoint.rs:39)；本轮 `grad_entries` 统一迭代资格。
- 【推断】`SgdState` / `AdamWState` 可泛型到 `OptimizerState` trait，支撑快照与扩展优化器。
- 评级：抽象 ● / 泛型 ◐ / 配置 ● / 性能 ◐ / 减码 ●。见 §5-P1-2。

### 2.20 weight（`src/weight/`，2056 行）

- 【事实】`WeightBag`(:mod.rs:381)；`Source`(:source.rs:12) / `Reader`(:52) / `Loader`(:58) 三读端契约；`FormatDescriptor`/`REGISTRY`(:92/100)；manifest / merkle / naming / patch 内聚。
- 【推断】`Reader` 借切片与 `Loader` 拷入两条路径边界清晰，但三 trait 职责可再审视合并条件。
- 评级：抽象 ◐ / 泛型 ● / 配置 ● / 性能 ● / 减码 ●。见 §6-P2-4。

---

## 3. 本轮已落地 P0 详述

### 3.1 nn：叶子层 `Module` 委托 blanket 化（`src/nn/layers.rs:23-40`）

**问题（事实）**：6 个袋持叶子层（Linear / Embedding / RmsNorm / LayerNorm / Softmax / Gelu）各重复一份 `impl Module`，`name/parameters/parameters_mut` 三方法全部委托同一 `ParamBag`；样板随层族数线性增长。

**改造**：
- 新增私有 `LeafBag`：`bag(&self) -> &ParamBag` + `bag_mut(&mut self) -> &mut ParamBag`。
- blanket `impl<T: LeafBag + Send + Sync> Module for T` 统一供给三方法；组合容器（GatedMlp / Sequential / Residual）不实现本轨，保留显式 `children` / `children_mut` 遍历。

**替代方案对比**：

| 方案 | 优点 | 缺点 | 适用 |
| --- | --- | --- | --- |
| A. blanket `Module` over `LeafBag`（已采用） | 新增叶子层只写 `bag()` 两访问器；委托零样板；编译期单态 | 私有轨不可跨 crate 复用 | 叶子层参数遍历形态一致的当前仓 |
| B. 每层内嵌 `ParamBag` 并手写委托 | 显式、无 blanket 约束 | 样板重复，层族越多漂移越大 | 仅在各层参数遍历策略分化时 |

### 3.2 nn：函数式工厂取代 9 个工厂结构体（`src/nn/layers.rs:611-631`）

**问题（事实）**：9 族工厂各为一个空单元结构体 + 一段 `LayerFactory` 实现，`kind()` 常量与 `build()` 闭包分离在两处；新增层族要加结构体、加 impl、加注册三动作。

**改造**：`FnFactory { kind, build: Box<BuildLayer> }`；`factory(kind, closure)` 直接产出 `Arc<dyn LayerFactory>`；`builtin_registry` 内每条登记为「族标识 + 构造闭包」。抽出 `require_param`(:636) 统一缺参错误。

**替代方案对比**：

| 方案 | 优点 | 缺点 | 适用 |
| --- | --- | --- | --- |
| A. 闭包工厂（已采用） | 一族一行登记；工厂状态为零；与 `LayerRegistry` 哈希装配一致 | 闭包无法携带复杂工厂状态 | 构造逻辑只读蓝图 / 参数 / 子层的当前九族 |
| B. 保留结构体工厂 | 工厂可持有缓存 / 校验状态 | 样板重复，vtable 外多一层单例 | 工厂需要跨步复用装配状态时 |

### 3.3 train：优化步资格迭代上提到参数集（`src/prof/parameter.rs:84,115`；`src/train/optimizer.rs:122,252`）

**问题（事实）**：Sgd 与 AdamW 循环头部各写一遍「`requires_grad` 检查 → `grad().cloned()` 跳过无梯度 → `tensor().clone()`」三道判断；资格规则散落两处。

**改造**：`GradEntry<'a> { param, grad, tensor }` + `ParameterSet::grad_entries()` 统一过滤；两个优化器循环只消费条目，不再重复资格判断。

**替代方案对比**：

| 方案 | 优点 | 缺点 | 适用 |
| --- | --- | --- | --- |
| A. 类型化条目迭代器（已采用） | 资格规则单点定义；条目字段类型安全；优化器体更短 | 新增公共 `GradEntry` 类型 | 多优化器共用同一梯度资格口径 |
| B. 内部闭包过滤 | 不扩公共类型 | 规则仍留在 optimizer 模块，反向累加无法复用 | 仅单一优化器时 |

### 3.4 format：双 match 分派合并为注册表（`src/format/mod.rs:117-138`）

**问题（事实）**：`read_as` / `write` 各一条 5 臂 `match`，同族格式在两处各登记一次；新增格式要改两条分支。

**改造**：`OnceLock<HashMap<FormatKind, Arc<dyn WeightFormat>>>` 单次装配；`format_of(kind)` 查表，未登记显式报错；读 / 写共用同一查找表。

**替代方案对比**：

| 方案 | 优点 | 缺点 | 适用 |
| --- | --- | --- | --- |
| A. 静态注册表（已采用） | 格式登记单点；与 `LayerRegistry`/`FrameworkRegistry` 范式一致；查表 O(1) | 查表失败为运行期错误（match 为编译期穷尽） | 格式族可插件化扩展的方向 |
| B. 保留双 match | 编译器穷尽性检查；无查表 | 双份分派样板，扩展改两处 | 格式族封闭且极少新增时 |

---

## 4. P0 剩余快速项（改动小、收益大）

### 4-P0-1 开放枚举名表双 match 同源化 ✅ 第五轮已落地（§8.2）

**证据**：`OpKind::as_str`(`operator.rs:53`) 与 `from_name`(:85) 各 25 臂；`LayerKind::as_str`(`kind.rs:24`) / `from_name`(:41) 各 9 臂；两张表手工同步，新增变体易漏一边。`name_enum!`(`name.rs:19`) 目前只支持无载荷单元变体。

**改造思路**：扩展一个 `open_enum!` 宏，名表只写一份，同时展开 `as_str` / `from_name`，`Custom` 臂由宏参数指定载荷类型（`String` / `Box<str>`）；保留现有 `as_str -> String` / `from_name -> Self` 签名不变，测试 `layer_kind_roundtrip` 不回退。

```rust
// 示意：宏内按名表生成双向映射，Custom 臂归一为开放标签
open_enum! {
    enum OpKind {
        Matmul => "matmul", Gemv => "gemv", Add => "add", /* …25 臂… */
        Custom(String),
    }
}
```

**替代方案**：
- A. 宏生成双向映射（推荐）：名表单点维护；代价是宏要处理两种 Custom 载荷。
- B. 保留双 match，补一条一致性守卫测试：改动小，但名表仍双份，漂移风险留在代码里。

### 4-P0-2 内存池 / KV 预算容量由档案注入 ✅ 第五轮已落地（§8.2）

**证据**：`MemoryPool::cap()`(`context.rs:87`) 硬编码 `usize::MAX/4`；`Engine::estimate_blocks`(`engine/mod.rs:122`) 硬编码 1 GiB；`EngineConfig.gpu_memory_utilization`(`profile.rs:50`) 已存在且校验 (0,1](:82)，但未传到池容量与块数估算。

**改造思路**：`MemoryPool::with_capacity(bytes)` 取代固定 `cap()`；`Context::from_profile` / `Engine::with_default_kv` 按 `utilization · 探测总量 − 权重 − 激活` 推导池上限与 `num_blocks`；探测总量缺失时保留当前占位下限并标注来源。

**替代方案**：
- A. 容量构造期注入（推荐）：池 / KV 上限来自档案，行为可配置；探测仍占位。
- B. 维持代码内常量：零改动，但 OOM 阈值与块数估算不可配置，骨架后必须返工。

### 4-P0-3 派发错误标签归一为 `OpLabel` ✅ 第五轮已落地（§8.2）

**证据**：`registry.rs` 多处 `format!("{kind:?}")` / `name.to_string()` 进 `FrameError::Dispatch.op`；调试标签口径不统一（族 Debug 名 vs 规范蛇形名）。

**改造思路**：新增 `OpLabel { kind: OpKind, name: Option<Box<str>> }`，`Display` 输出 `kind:name` 或仅 `kind`；`run_one` / 优化器入口统一构造，错误串不再散落拼接。

**替代方案**：
- A. 值对象标签（推荐）：标签规则单点；与 `OpKind::as_str` 同口径。
- B. 各调用点继续拼字符串：改动最小，但标签格式随调用点漂移。

---

## 5. P1 模块级重构

### 5-P1-1 抽取张量视图公共壳 `ViewHolder` ✅ 第五轮已落地（§8.2）

**证据**：`TypedTensor<R,E>`(`tensor.rs:185`) 与 `BackendTensor<B>`(:222) 均为 `view: TensorView` + `PhantomData<…>`，`view()` / `into_view()` 访问器重复。

**重构方向**：
```text
ViewHolder { view: TensorView }  ← 持有擦除视图 + into_view
  ├─ TypedTensor<R,E>   : ViewHolder + PhantomData<E>，构造期校验秩 / dtype
  └─ BackendTensor<B>   : ViewHolder + PhantomData<B>
```
- 核心接口：`fn view(&self) -> &TensorView`、`fn into_view(self) -> TensorView` 上提到壳；类型标记校验留在两个子类。
- 替代方案：
  - A. 组合 `ViewHolder`（推荐）：访问器零重复，子类只留类型不变量。
  - B. 泛型 `TensorWrap<M>` 单态化标记：更抽象，但标记类型（秩常量 / 后端 / 精度）约束不同，泛型参数组合复杂。

### 5-P1-2 优化器状态泛型化 `OptimizerState` ⏸ 暂缓（§8.3）

**证据**：`SgdState`(`optimizer.rs:99`) 与 `AdamWState`(:224) 各自持 `Option<TensorView>` 缓冲；快照 `OptimizerSnapshot`(:397) 目前只挂 AdamW 状态。

**重构方向**：
```text
trait OptimizerState: Send + Sync + Clone {
    fn as_snapshot(&self) -> OptimizerSnapshot;
}
impl Optimizer for Sgd    { state: HashMap<String, SgdState> }
impl Optimizer for AdamW  { state: HashMap<String, AdamWState> }
```
- 核心接口：状态生命周期（初始化 / 步进 / 快照）收进 trait；新增优化器只实现状态 trait + step。
- 替代方案：
  - A. 状态 trait（推荐）：快照与扩展优化器有统一边界；状态仍按优化器单态持有。
  - B. 状态擦除为 `HashMap<String, Value>`：灵活但丢类型，矩估计 / 偏差校正无法编译期核对。

### 5-P1-3 reference 内核登记批量化 ✅ 第五轮已落地（§8.2）

**证据**：`register_reference`(`reference.rs:1469`) 内 14 条 `Arc::new(HostKernel::new(…))` 登记语句(:1473-1486)同构。

**重构方向**：一条 `reference_kernel!(RefMatmul, RefAdd, …)` 宏展开登记循环；`HostKernel<H: ReferenceKernel>` 泛型轨保持不变。
- 替代方案：
  - A. 登记宏（推荐）：新增 oracle 内核只在列表加一名。
  - B. 保留逐条登记：显式可读，内核数稳定时不必引入宏。

### 5-P1-4 dtype codec 按 `QuantCodec` 注册表收敛 ✅ 已具备（§8.2）

**证据**：`QuantCodec` trait(`codec.rs`) 已定义块布局 / 解码 / 打包契约；Legacy 布局描述符 + Custom 函数指针两轨；分派处仍有多处 `DType` match。

**重构方向**：启动期把各量化方案的 `Box<dyn QuantCodec>` 按 `DType` 登记进注册表，去量化 / 打包查表调用；未登记方案返回 `UnsupportedDtype`，不静默出数。
- 替代方案：
  - A. codec 注册表（推荐）：新增量化位宽只加一个 codec 实现 + 登记；分派无 match。
  - B. 保留 match 分派：穷尽性检查强，但位宽扩展改分派分支。

### 5-P1-5 采样器由配置选择 ✅ 第五轮已落地（§8.2）

**证据**：`Engine::new`(`engine/mod.rs:62`) 硬编码 `GreedySampler`；`Sampler` trait(:sampler.rs:37) 与 `TopPSampler` 已就位；`SamplingConfig`(:16) 持温度 / top-k / top-p。

**重构方向**：按 `SamplingConfig` 或引擎档案段构造 `Box<dyn Sampler>`（贪心 / top-p 路由），注入 `Engine`；采样策略成为配置项而非代码分支。
- 替代方案：
  - A. 工厂按配置产采样器（推荐）：策略可配置，trait 边界不变。
  - B. `Sampler` 内部按 cfg 分支：单实现内部分流，但违背端口隔离。

---

## 6. P2 长期演进（架构级，含风险）

### 6-P2-1 graph lowering 与执行体复用

- 现状：`Graph → Executable` 指令发射标 P2(`graph.rs:293-295`)；`pipeline::forward` 每步新建执行器(`pipeline.rs:113`)。
- 路线：落地 Pass 链 lowering 产出 `VMInstruction` 流；`PipelineStage.executable` 缓存复用；VM 寄存器文件按指令帧复用。
- 风险：lowering 触及形状推导与内核绑定，须先补图签名校验测试；执行体缓存生命周期与设备流同步需后置。

### 6-P2-2 真实后端 FFI / 能力探测（冻结边界）

- 现状：`FrameworkAdapter` 原生句柄懒初始化、实测能力探测标 P2(`framework.rs:167,206,224`)；`Foreign` 存储不透明(`storage.rs:130`)。
- 路线：各栈实现 `Platform` / `FrameworkAdapter` / `NativeDriver` / `DeviceProbe`；能力画像从档案静态值过渡到探测实测。
- 风险：跨 crate FFI 与线程安全（`Send/Sync` 契约）须逐栈校验；运行库放置与版本固化沿用旧仓教训，不把缺库回退误记为已验证。

### 6-P2-3 算子资格形状下界从签名派生

- 现状：`KernelEligibility.min_shape` / 布局集合骨架期空放行(`profile.rs:443`)。
- 路线：装配期从 `OpDef` 输入输出形状引用派生资格集合，回填到算子配置；选核过滤有真实形状下界可依。
- 风险：形状推导依赖图签名完备度，需与 lowering 同步推进。

### 6-P2-4 weight 读端三 trait 职责审视

- 现状：`Source`(:12) 全份字节、`Reader`(:52) 借切片、`Loader`(:58) 拷入；`read_f32`/`load_f32` 两条解包共用判据。
- 路线：评估 `Reader`/`Loader` 是否可合并为带 Borrow/Cow 语义的单一来源端口；保留零拷贝与物化两条内部分支。
- 风险：合并会改动权重装载调用面，须保持 mmap 零拷贝路径不回退。

---

## 7. 四维评分与闭环目标

### 7.1 评分（10 分制，骨架口径）

| 维度 | 第三轮 | 本轮 | 依据 |
| --- | --- | --- | --- |
| 可维护性 | 8.5 | **8.7** | 叶子层 / 工厂 / 格式分派 / 优化资格四处样板收敛，新增扩展点单点登记 |
| 可扩展性 | 8.7 | **8.9** | 格式、层族、优化器资格均走注册表 / 闭包 / 迭代轨，新增项不改既有分派 |
| 可测试性 | 7.5 | **7.5** | 测试基线未回退；仍受限于真实后端 / lowering 未落地，端到端回路在 testkit |
| 性能 | 6.0 | **6.0** | 骨架期唯一执行内核为主机参考档；池容量 / KV 块数 / 执行体复用均为占位，待 P2 |
| **综合** | 7.7 | **7.9** | 抽象与配置位已就位，性能分待真实后端与 lowering 抬升 |

### 7.2 闭环检查

- 所有改动保持公开 API 兼容；构造器、注册表内容、state dict 路径、对拍口径不变。
- 测试仅经 `rstest!`，未新增裸 `#[test]`；`cargo check / clippy / fmt / test --workspace` 全绿。
- 未触碰：设备 FFI、原生句柄解引用、`.metal/.air` 内核注册、真实算子后端——均留 P2。

### 7.3 下一步优先级

1. ~~P0-1 开放枚举名表宏；P0-2 容量配置注入；P0-3 `OpLabel` 归一~~（第五轮已落地，见 §8）。
2. ~~P1-1 `ViewHolder` 抽取；P1-5 采样器配置化；P1-3 参考内核登记宏~~（第五轮已落地，见 §8）。
3. P1-2 `OptimizerState` trait：暂缓，待第三个优化器或多状态检查点落地再抽（见 §8.2）。
4. P2 随 lowering 与真实后端栈落地并行推进。

---

## 8. 第五轮收口：残留 P0 / P1 落地核对

### 8.1 闸门基线

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error |
| `cargo clippy --workspace --all-targets` | 0 warning |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib **359**（+4）/ bin 12 / testkit 56(15 ignored) / xtask 19，**0 failed** |

### 8.2 已完成项（含锚点）

| 编号 | 落地内容 | 证据锚点 |
| --- | --- | --- |
| P0-1 | `OpenPayload` 双向转换 trait + `open_enum!` 宏，`OpKind` / `LayerKind` 名表单点生成，删除两份手写 match | `std/name.rs:55,90`；`prof/operator.rs:51`；`nn/kind.rs:22` |
| P0-2 | `EngineConfig.memory_bytes: Option<u64>` 接入白名单与校验；`MemoryPool::with_capacity` / `capacity`；KV 块数按 `memory_bytes × utilization` 折算，探测缺失回退 `HOST_PLACEHOLDER_BYTES` | `profile.rs:54`；`context.rs:65,109`；`engine/mod.rs:101,125` |
| P0-3 | `OpLabel { kind, name }` 值对象，`kind_only / named / name_only` 三构造，Display 输出规范蛇形名；registry 五处错误标签统一走该轨，不再用 `{kind:?}` Debug 名 | `prof/operator.rs:81`；`registry.rs` 选核 / 按名 / 桩失败五处 |
| P1-1 | `ViewHolder` 公共视图壳持有擦除视图，`TypedTensor` / `BackendTensor` / 桩 `CpuTensor` 复用 `view / into_view`，类型标记校验留在子类 | `tensor.rs:182` |
| P1-3 | `ref_kernel_list!` 宏按算子类型列表展开 14 条 `HostKernel::new` 登记，新增参考算子只追加类型名 | `reference.rs:1467` |
| P1-5 | `sampler_for(&SamplingConfig)` 工厂：有 top-k / top-p 截断走 nucleus，否则贪心；`Engine` 默认装配改走工厂，不再硬编码具体采样器 | `engine/sampler.rs:135`；`engine/mod.rs:62` |
| P1-4 | 取证结论：codec 已有静态 `CODECS` 注册表 + `codec(dtype)` 查表；剩余 match 是单适配器内 `Scheme` 分支，非按 `DType` 分派，无需重构 | `dtype/codec.rs:105,1088` |

新增回归用例（均 `rstest!`）：`memory_pool_capacity_rejects_over_limit`、`engine_rejects_zero_memory_bytes`、`sampler_for_picks_greedy_without_cutoff`、`sampler_for_picks_nucleus_with_top_p`。

### 8.3 暂缓项与分寸感判断

- **P1-2 `OptimizerState` trait（暂缓）**：`SgdState` 仅持 `velocity`，`AdamWState` 持 `m / v / vmax / step`，两状态无公共字段；此刻抽公共 trait 只会得到空标记抽象，属过度设计。触发条件：出现第三个优化器，或检查点需要跨优化器序列化状态时，再把生命周期（初始化 / 步进 / 快照）收进 trait。
- **未触碰冻结边界**：设备 FFI、原生句柄解引用、`.metal/.air` 内核注册、真实算子后端、图 lowering——保持 P2。

### 8.4 复评（10 分制，骨架口径）

| 维度 | 第四轮 | 第五轮 | 依据 |
| --- | --- | --- | --- |
| 可维护性 | 8.7 | **8.9** | 枚举名表 / 池容量 / 错误标签 / 视图壳 / 采样选择重复收口，新增项单点登记 |
| 可扩展性 | 8.9 | **9.0** | 枚举、格式、层族、采样器、参考内核、codec 六条扩展轨均走注册表 / 宏 / 工厂 |
| 可测试性 | 7.5 | **7.7** | 新增 4 例回归覆盖容量上限、配置校验、采样分支；端到端回路仍在 testkit |
| 性能 | 6.0 | **6.0** | 骨架期执行内核仍为主机参考档；真实显存探测 / 执行体复用待 P2 |
| **综合** | 7.9 | **8.1** | 抽象与配置位基本收口，性能分待真实后端与 lowering 抬升 |
