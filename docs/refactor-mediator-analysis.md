# 重构前置分析：中介者骨架 + 泛型/配置化重组

> 范围：删除 `src/comm.rs`、`src/exec.rs`、`src/pipeline/`、`src/config/` 四块，按
> 「顶层中介者（Mediator）为骨架，配套一组正交、低侵入模式，与泛型/配置化融合」重组到
> `meta.rs / profile.rs / pipeline.rs / context.rs / reference.rs / storage.rs / std/contract.rs / strategy.rs`。
> 本文**只做方案分析，不落地代码**。
>
> 口径：所有结论标注源码锚点【文件:行号】；「客观事实」直接描述代码；「分析推断」基于代码证据推导；
> 源码未体现的能力明确标注。行号基于当前工作树（2026-11-30），重构落地前需以当次树复核。

---

## 一、本轮范围与不变约束

### 1.1 删除清单（客观事实）

| 旧路径 | 行数 | 现状模块角色 |
|---|---|---|
| `src/comm.rs` | 43 | 集合通信契约 `ReduceOp` / `Communicator` |
| `src/exec.rs` | 31 | 执行接缝中立契约 `ExecutionContext` / `ExecutableKernel` |
| `src/pipeline/` | 3282（含子目录，wc 实测） | 上下文、流水编排、选核契约/注册表、参考后端、数值对拍 |
| `src/config/` | 1846（wc 实测） | 运行画像、算子声明式配置、策略、档案装载、schema 校验 |

### 1.2 用户锁定的设计口径（必须遵守）

- 配置化 + 泛型抽象 + 最小代码量；**不堆模式**。
- 顶层中介者为骨架；子模式是泛型抽象的配套，不是额外负担。
- 配置化是数据驱动，不是硬编码分支；所有子模式服务于：可配置、可替换、类型安全、减少 `if-else`。
- 未覆盖的后续只加少量配置即可扩展；架构与设计长期不腐化。
- 其余未列入删除清单的文件名保持不变。

### 1.3 既有约束（重构不得违反，来自仓内长期约定）

- 测试只准用自研 `rstest!` 宏，禁止裸 `#[test]`；现状目标块内测试均为 `crate::rstest!` 形态
  【`src/config/mod.rs:234-428`、`src/pipeline/context.rs:193-202`、`src/pipeline/pipeline.rs:140-157`】。
- 工具链固定 stable 1.100；普通 check/clippy/fmt/test 直接 `cargo`。
- 测试夹具落主机 CPU 参考路径（reference oracle）。

---

## 二、现状盘点（客观事实，锚点可核）

### 2.1 逐文件职责与导出符号

#### 2.1.1 `src/comm.rs`（43 行）

- `enum ReduceOp { Sum, Mean, Max, Min }`【`comm.rs:12-18`】：归约算子档位。
- `trait Communicator: Send + Sync`【`comm.rs:21-43`】：`rank/world/all_reduce/all_gather/reduce_scatter/broadcast/send/recv/barrier`，方法全部吃擦除视图 `TensorView`。
- 现状消费方：仅 `pipeline/pipeline.rs:107` 的 `forward(..., comm: Option<&dyn Communicator>)`；`train/mod.rs:3` 为文档注释引用，代码内无 `Communicator` 实现或调用（分析推断：通信后端属 P2 占位，契约先行）。

#### 2.1.2 `src/exec.rs`（31 行）

- `trait ExecutionContext: Send + Sync { fn device(&self) -> DeviceId }`【`exec.rs:18-21`】：内核/执行器读取调度环境的最小中立接口。
- `trait ExecutableKernel: Send + Sync { fn forward(&self, ctx: &dyn ExecutionContext, inputs: &[TensorView]) -> Result<Vec<TensorView>> }`【`exec.rs:27-31`】：图编译产物持有的内核句柄抽象。
- 分层自述【`exec.rs:1-8`】：位于 `tensor/device` 之上、`graph/pipeline` 之下；图 IR 与执行器只依赖本接缝，不接触 pipeline 装配细节。
- 现状消费方：`graph.rs:10`、`pipeline/dispatch/contract.rs:10`、`pipeline/reference/bridge.rs:10`、`pipeline/reference/kernels.rs`、`pipeline/context.rs:6`、`train/optimizer.rs:543`。

#### 2.1.3 `src/pipeline/`

| 文件 | 行数 | 核心符号（锚点） | 职责 |
|---|---|---|---|
| `mod.rs` | 11 | 子模块 `compare/context/dispatch/pipeline/reference`；`pub use pipeline::*` | 目录聚合 |
| `context.rs` | 203 | `Stream`【13-17】、`StreamQueue`【21-41】、`MemoryPool`【46-89】、`Context`【99-180】、`impl ExecutionContext for Context`【182-186】 | 设备绑定、Stream 轮转、尺寸分级内存簿籍、中间结果存取 |
| `pipeline.rs` | 158 | `PipelineStage`【19-35】、`assemble_dispatcher`【42-46】、`run_one`【52-61】、`DevicePipeline`【67-127】 | 图绑定阶段、装配桥、阶段流水执行、阶段间通信交接 |
| `dispatch/contract.rs` | 129 | `OpKey`【48-54】、`Operator`【22-45】、`Kernel: Operator`【57-69】、`impl<K: Operator> ExecutableKernel for K`【73-81】、`KernelRegistry`【88-129】 | 擦除态算子/内核/选核注册表契约；只定义查询与执行面 |
| `dispatch/registry.rs` | 685 | `NameQuery`【23】、`CandidateTable`【36-84】、`Dispatcher`【86-438】、纯函数 `ordered/input_dtype/strategy_rank`【440-478】 | 精确键/按名双表注册表、策略链择优、资格过滤、回退链逐级降级 |
| `reference/bridge.rs` | 99 | `HostKernel<H: ReferenceKernel>`【22-39】、`impl Operator`【41-61】、`impl Kernel`【63-71】、`register_reference`【77-99】 | 单态参考内核 → 擦除 `dyn Kernel` 装配桥；登记族回退 |
| `reference/host.rs` | 633 | 主机标量编解码、物化视图/索引、后端无关纯数学 helper（可见性多为 `pub(crate)`） | 参考后端主机侧工具 |
| `reference/kernels.rs` | 726 | `ReferenceKernel` 契约、`Ref*` 各族 oracle 实现、同族 `*Adjoint` | 参考内核私有契约与数值基准 |
| `reference/mod.rs` | 356 | `pub use bridge::register_reference`；测试夹具 | 参考后端聚合 + 测试 |
| `compare.rs` | 267 | `Mismatch`【16】、`CompareReport`【29】、`compare`【65】、`allclose`【75】 | reference oracle 与候选内核同输入双跑的逐张量一致性核对 |

#### 2.1.4 `src/config/`

| 文件 | 行数 | 核心符号（锚点） | 职责 |
|---|---|---|---|
| `mod.rs` | 448 | `trait Config`【41-43】、`ArchivePaths`【55-88】、`archive_paths`/`PATHS`【124-129】、`parse_compress`【94-122】、`ProfileConfig`【135-222】 | 顶层运行画像、三层合并 `merge`【148-159】、统一校验 `resolve`【162-177】、档案装载 `load_device_file/load_shipped`【182-210】、注册表/适配解析【213-221】 |
| `meta.rs` | 61 | `SCHEMA_VERSION`【10】、`META_KEYS`【12】、`validate_meta`【16-33】 | 档案 schema 版本锚点、meta 段键白名单 |
| `operator.rs` | 653 | `TensorSpec`【14-52】、`ToleranceSpec`【56-113】、`BenchSpec`【117-148】、`KernelEligibility`【156-209】、`KernelStrategy`【213-229】、`KernelPolicy`【233-284】、`OperatorConfig`【291-341】、`OperatorSetConfig`【345-…】、`OverlayMerge` 及合并 helper【368-416】 | 算子签名画像、资格谓词、策略档位/偏好链、单算子/算子组声明式配置 |
| `profile.rs` | 301 | `EngineConfig`【11-58】、`PrecisionConfig`【63-…】、`ParallelDim`【106】、`ParallelConfig`【114-…】、`QuantScheme`【153】、`QuantConfig`【165-…】 | 引擎预算、计算/存储/KV 精度、三维并行、量化方案 |
| `loader.rs` | 383 | `parse_operators`【57】、`load_operators_file`【86】、`parse_operator/parse_specs/parse_bench/parse_attrs/parse_tolerances`【101-229】 | 算子 TOML 档案 → typed 结构装配；键白名单拒绝拼写漂移 |

### 2.2 现状外部依赖（grep 实测，重构迁移面）

| 被依赖模块 | 引用方（非目标块内） |
|---|---|
| `comm` | `lib.rs:66`（prelude 再导出）；`pipeline/pipeline.rs:7`（块内） |
| `exec` | `graph.rs:10`；`train/optimizer.rs:543`（测试）；块内 contract/bridge/kernels/context |
| `config` | `nn/spec.rs:3`（文档）；`device/framework.rs:360`（**测试**）；`device/registry.rs:103`（**生产**）；`engine/mod.rs:13`；`lib.rs:67-68`；块内多处 |
| `pipeline` | `nn/contract.rs:10-11`、`nn/layers.rs:10-12`；`graph.rs:400`（测试）；`engine/mod.rs:19`；`train/autodiff.rs:8`、`train/optimizer.rs:12-13` 及多处 `run_one`；`test.rs:35,37`；`lib.rs:77` |

### 2.3 现状生产期耦合与一处隐性循环（客观事实 + 分析推断）

- **config ↔ device 生产循环**：`config/mod.rs:32-33` 反向依赖 `device::framework::FrameworkRegistry`、`device::{DeviceArchive, DeviceConfig, FrameworkAdapter}`；同时 `device/registry.rs:103` 在**非测试**装配路径调用 `config::meta::validate_meta`。分析推断：`meta` 段校验本身只吃 `std::toml::Table`，是叶子纯函数，被放在 config 包内才构成回边；目标布局把 `meta` 下沉到叶子可顺带消除该循环。
- `device/framework.rs:360` 的 `archive_paths` 引用在 `#[cfg(test)]` 内，不进生产图。
- 目标块内无 `unsafe`；`unsafe` 仅存在于块外 `storage.rs` 的 `mmap_ffi` 段【`storage.rs:10`】。

---

## 三、目标布局：旧 → 新映射方案

### 3.1 新文件职责定义（建议落点）

| 新文件 | 定位 | 应装入的现状符号 | 依赖方向（建议） |
|---|---|---|---|
| `src/meta.rs` | 档案元信息叶子：schema 版本、键白名单、档案路径锚点 | `SCHEMA_VERSION`/`META_KEYS`/`validate_meta`（`config/meta.rs`）；`ArchivePaths`/`workspace_root`/`PATHS`/`archive_paths`（`config/mod.rs:50-88,124-129`） | 只依赖 `std::toml`、`std::error`、`std::path`；**不依赖 device/profile** |
| `src/profile.rs` | 运行画像 + 算子声明式档案：可校验数据结构、三层合并、档案装配 | `trait Config`（`config/mod.rs:41-43`）；`ProfileConfig` 及 `merge/resolve/load_device_file/load_shipped/registry/active_adapter/parse_compress`（`config/mod.rs:94-221`）；`Engine/Precision/Parallel/Quant` 子配置与 `ParallelDim/QuantScheme`（`config/profile.rs`）；`TensorSpec/ToleranceSpec/BenchSpec/OperatorConfig/OperatorSetConfig` 及 `OverlayMerge` 与合并 helper（`config/operator.rs`）；`loader.rs` 全部档案解析函数 | 依赖 `meta`、`strategy`、`device`、`dtype`、`prof::operator`、`std::*` |
| `src/strategy.rs` | 内核选择策略：档位枚举、偏好链、资格谓词、择优纯函数 | `KernelStrategy`（`operator.rs:213-229`）；`KernelPolicy`（`operator.rs:233-284`）；`KernelEligibility` 及 `matches/explain`（`operator.rs:156-209`）；`strategy_rank`、`ordered`（`registry.rs:440-478`） | 依赖 `dtype`、`device`、`std::shape`、`prof::operator`；**不依赖注册表结构、不依赖 profile** |
| `src/context.rs` | 执行资源上下文：Stream 队列、内存簿籍、结果表 | `Stream/StreamQueue/MemoryPool/Context/size_class`（`pipeline/context.rs` 全部） | 依赖 `contract`（实现 `ExecutionContext`）、`device`、`tensor`、`std::error` |
| `src/contract.rs`（见 3.4 落点裁决） | 中立接缝端口：执行上下文、可执行内核、算子/内核/注册表契约、通信契约 | `ExecutionContext/ExecutableKernel`（`exec.rs`）；`ReduceOp/Communicator`（`comm.rs`）；`OpKey/Operator/Kernel/KernelRegistry` 与 `impl<K: Operator> ExecutableKernel for K`（`dispatch/contract.rs`） | 依赖 `device`、`dtype`、`std::shape`、`prof::operator`、`tensor`、`std::error`；不依赖 pipeline/context/profile |
| `src/pipeline.rs` | 中介者：装配桥 + 具体注册表 + 阶段流水编排 | `PipelineStage/assemble_dispatcher/run_one/DevicePipeline`（`pipeline/pipeline.rs`）；`Dispatcher/CandidateTable/NameQuery` 及选核/回退链实现（`dispatch/registry.rs`） | 依赖 `contract`、`context`、`profile`、`strategy`、`reference`、`graph`、`prof::operator` |
| `src/reference.rs` | 主机参考后端（oracle） | `host.rs` + `kernels.rs` + `bridge.rs` + `reference/mod.rs` 测试夹具；建议并入 `compare.rs`（见 3.3） | 依赖 `contract`、`strategy`、`dtype`、`tensor`、`storage`、`prof::operator` |
| `src/storage.rs` | **现状已存在，保持不变** | `MemoryBlock/MmapBlock/StorageKind/Storage`【`storage.rs:31-263`】 | 现状依赖不动 |

### 3.2 映射依据（关键归属裁决）

1. **`KernelPolicy/Strategy/Eligibility` 归 `strategy.rs`，不归 `profile.rs`**：它们是选择规则（纯判定 + 排序），不是档案数据；`OperatorConfig` 在 `profile.rs` 内持有 `policy: KernelPolicy`，方向为 profile → strategy，无回边。依据：`operator.rs:233-242` 策略字段与 `registry.rs:177-180,464-478` 择优链路均把策略当作可计算规则。
2. **`OperatorConfig/OperatorSetConfig/TensorSpec/ToleranceSpec/BenchSpec` 归 `profile.rs`**：它们是声明式档案条目，随 TOML 装载、随 `merge` 覆盖、随 `resolve` 校验；`loader.rs` 的表装配函数与档案条目同生共死，一并并入 `profile.rs`（或其私有子段）。依据：`operator.rs:286-341` 注释「新增算子时先在此声明……再把内核按名绑到注册表」。
3. **`validate_meta` 与 `ArchivePaths` 归 `meta.rs`**：二者都不依赖画像内容；下沉后切断 `device → config::meta` 的回边（见 2.3）。
4. **`Dispatcher` 具体实现归 `pipeline.rs`**：注册表是中介者持有的协作组件，不是中立端口；中立查询/执行面在 `contract.rs`，具体表与顺延算法随装配桥落 `pipeline.rs`。依据：`dispatch/contract.rs:83-87` 自述「注册装配留在具体 Dispatcher；本 trait 只下沉查询与执行面」。
5. **通信契约归 `contract.rs`**：`Communicator` 与 `ExecutionContext` 同属中立接缝，消费方只有流水线交接点；按 `exec.rs:1-8` 的接缝定位并入同一端口文件。

### 3.3 未列入清单符号的落点裁决

| 现状符号 | 建议落点 | 理由 / 备选 |
|---|---|---|
| `compare.rs`（`Mismatch/CompareReport/compare/allclose`） | 并入 `reference.rs` | 对拍器只消费擦除 `TensorView`，与 reference oracle 同属质量基准边界【`compare.rs:1-13`】。备选：保留根级 `compare.rs`（文件名不变）。**待裁决，见 9.3** |
| `loader.rs` 档案解析私有 helper | `profile.rs` 内私有段 | 档案装配与 `ProfileConfig::load_device_file` 同链路【`config/mod.rs:182-205`】 |
| `OverlayMerge` 私有 trait | `profile.rs` | 仅服务算子条目按名合并【`operator.rs:368-416`】，不外露 |
| `parse_compress` | `profile.rs` | 产出 `CodecConfig`，属画像的压缩子段【`config/mod.rs:94-122`】；`meta.rs` 不承担运行时配置 |

### 3.4 关键分层裁决：`std/contract.rs` 还是根级 `contract.rs`

用户清单写的是 `std/contract.rs`。现状 `std` 是叶子基座：`std/mod.rs` 子模块 `compress/convert/error/json/name/scalar/sha2/shape/toml`，均不反向依赖 `device/tensor/dtype`。而契约端口要引用：

- `device::DeviceId`【`exec.rs:10`、`contract.rs:8`】
- `dtype::DType`【`contract.rs:9,52`】
- `tensor::TensorView`【`exec.rs:12`】
- `prof::operator::{OpDef, OpKind, Adjoint}`【`contract.rs:12`】
- `std::shape::MemoryLayout`【`contract.rs:14`】

**分析推断（风险）**：若把这些端口放进 `std/`，`std` 将不再是叶子，形成 `std → device/tensor/dtype/prof` 的上向边，与 `lib.rs:3-25` 自述的「自底向上、上层只依赖下层」分层冲突，也会让 `std` 的可复用基座属性被污染。

**建议**：端口文件落在 crate 根级 `src/contract.rs`（与 `exec.rs` 现状的接缝定位一致），`std` 保持纯叶子。若用户坚持 `std/contract.rs`，需在文档中显式承认 `std` 分层降级为「含中立端口的混合层」，并接受上向依赖。**待裁决，见 9.2**。

---

## 四、顶层中介者骨架设计

### 4.1 中介者角色与协作端口（分析推断，基于现状装配链反推）

现状事实上的协调者有两个：`assemble_dispatcher`（装配）与 `DevicePipeline::forward`（运行）。目标布局建议把「装配 + 运行」收敛为 `pipeline.rs` 内的一个中介者外观，持有并协调下列正交协作者，协作者之间不直接互持引用：

```text
                 ┌──────────────────── pipeline.rs（中介者）────────────────────┐
                 │  assemble：profile → context → registry → reference 回退登记  │
                 │  run：请求 → 选核(contract) → strategy 择优 → forward → 阶段交接 │
                 └───────┬───────────┬───────────┬───────────┬───────────┬───────┘
                         │           │           │           │           │
              ┌──────────▼──┐  ┌─────▼─────┐  ┌──▼──────┐  ┌▼─────────┐  ┌▼────────┐
              │ profile.rs  │  │ context.rs│  │strategy │  │reference │  │ contract│
              │ 声明式档案    │  │ 资源上下文 │  │ 选择规则 │  │ oracle   │  │ 中立端口 │
              └─────────────┘  └───────────┘  └─────────┘  └──────────┘  └─────────┘
```

- **profile**：不可变声明式数据 + 校验/合并；不执行、不持有内核。
- **context**：设备/Stream/池/结果表资源持有者；只实现端口，不选核。
- **strategy**：纯规则（偏好链、资格谓词、代价排序）；不注册表、不读上下文句柄。
- **reference**：oracle 内核集合；只实现端口，经装配桥登记为回退。
- **contract**：全部中立 trait/键类型；中介者与协作者都只面向端口。
- **pipeline（中介者）**：唯一知道「profile 如何装配成 context/registry」「阶段间何时走通信端口」的组装点。

### 4.2 装配链路（现状锚点 → 目标形态）

现状装配链【`pipeline/pipeline.rs:42-46`、`context.rs:131-138`、`registry.rs:98-102`】：

1. `ProfileConfig::load_shipped()` 读设备档案 + 算子档案并 `resolve` 校验【`config/mod.rs:182-210`】；
2. `Dispatcher::from_profile(profile)` 灌入算子配置【`registry.rs:98-102`】；
3. `register_reference(&mut dispatcher, device)` 登记主机回退内核【`bridge.rs:77-99`】；
4. `Context::from_profile(&profile)` 解析活动适配并绑定【`context.rs:131-138`】；
5. `DevicePipeline::new(registry, parallel)` 装箱 `Box<dyn KernelRegistry>`【`pipeline.rs:74-80`】。

目标形态：链路顺序不变，只把类型归属按 3.1 重排；中介者对外暴露「画像进、管线出」的单一入口，上层（`engine`/`nn`/`train`）只见 `contract::KernelRegistry` 与 `context::Context`，不见 `Dispatcher` 结构与 reference 细节——现状 `pipeline.rs:64-66` 已确立该口径。

### 4.3 中介者必须守住的薄边界（防上帝对象，分析推断）

- 中介者只做**组装、路由、阶段编排**；不内联算子算法、不内联档案校验规则、不内联资格判定。
- 选择规则全部下沉 `strategy.rs`；档案数据全部下沉 `profile.rs`；资源管理全部下沉 `context.rs`。
- 新增后端/算子时，中介者代码不变：新内核实现端口后经注册表登记，档案条目补充偏好链即可。
- 反例（需规避）：把 `KernelEligibility::matches`、`ToleranceSpec::resolve`、档案 `merge` 等纯判定搬入 `pipeline.rs`，会使中介者退化为大杂烩。

---

## 五、正交配套模式盘点（现状锚点 → 目标保留方式）

### 5.1 模式清单

| 模式（归类） | 现状锚点 | 实现方式 | 服务目标 | 目标保留方式 | 合理性评价 |
|---|---|---|---|---|---|
| **中介者**（行为型） | `pipeline.rs:42-46` 装配桥；`pipeline.rs:104-127` 阶段编排 | 流水线持有阶段序列 + `Box<dyn KernelRegistry>` + `ParallelConfig`；阶段间经 `Option<&dyn Communicator>` 交接 | 集中协调上下文/注册表/通信，协作者互不直接引用 | 收敛到 `pipeline.rs`，按 4.3 守薄边界 | 现状已具雏形；需防止装配细节与编排逻辑继续膨胀 |
| **策略**（行为型） | `operator.rs:213-229` `KernelStrategy`；`operator.rs:233-265` 偏好链；`registry.rs:177-180` 链解析；`registry.rs:464-478` `strategy_rank`/`ordered` | 内核声明策略档位；选核按配置偏好链排序，缺省回 `Reference` | 可配置择优，新增档位不改选核算法 | 整体迁入 `strategy.rs`，保持纯函数形态 | 选型合理；策略链来自档案数据，符合「配置驱动」 |
| **注册表 / 仓库**（结构型） | `registry.rs:36-84` `CandidateTable`；`registry.rs:86-90` `Dispatcher` 双表（精确键 + 按名） | 精确键 `OpKey→Vec<Arc<dyn Kernel>>`；按名 `String→Vec`；另存 `op_configs` | 按算子族/名查找，内核可替换、可追加 | 具体表实现留 `pipeline.rs`；查询端口留 `contract.rs` | 合理；键不含形状维度（形状入代价估算），口径见 `contract.rs:47` |
| **适配器 / 桥**（结构型） | `bridge.rs:22-39` `HostKernel<H>`；`bridge.rs:41-71` 双 trait 实现 | 泛型 `H: ReferenceKernel` 构造期单态化，vtable 只见擦除 `Operator::forward` | 单态核心 ↔ 擦除注册表边界转换，主机字节/标量类型不上漏 | 随 `reference.rs` 保留；泛型桥模式不变 | 合理；与 `contract.rs:73-81` 的 `ExecutableKernel` 桥接配套 |
| **工厂**（创建型） | `registry.rs:98` `from_profile`；`context.rs:110-128` `new/with_adapter`；`context.rs:131` `from_profile`；`pipeline.rs:74` `new<R>` | 由画像/参数装配具体对象；构造期定泛型，运行期装箱 | 装配集中化，上层不手填依赖 | 留 `pipeline.rs`/`context.rs` | 合理；无重复构造分支 |
| **空对象 / 可选依赖**（结构型） | `context.rs:102` `adapter: Option<...>`；`context.rs:154-158` 能力查询返 `None`；`operator.rs:153-154` 空集合放行 | 适配缺失时裸设备绑定；能力画像缺失保守拒绝必备能力 | 测试桩/主机参考路径可不挂后端 | 保留现状口径 | 合理；属边界兜底，非模式堆砌 |
| **迭代器 / 轮转**（行为型） | `context.rs:21-41` `StreamQueue` | `VecDeque<Arc<dyn Stream>>` + `round` 取模轮转，`advance` 回绕 | 多 Stream 分派，后端可按依赖选流 | 随 `context.rs` 保留 | 合理；占位队列，原生队列属 P2 |
| **组合（trait 对象）**（结构型） | `pipeline.rs:69` `Box<dyn KernelRegistry>`；`registry.rs:52,104-108` `Arc<dyn Kernel>`；`contract.rs:22,57,88` | 面向 trait 持有装箱对象，不继承 | 后端/内核可替换 | 保留 | 与泛型单态轨（`KernelOp<B,E>`）正交并存 |

### 5.2 模式如何不成为额外负担（与泛型/配置的融合点）

- **策略不是独立类层次**：`KernelPolicy` 是档案上的数据结构，`strategy.rs` 只提供纯判定/排序函数；没有为每种策略造一个策略对象。
- **注册表不是抽象层堆叠**：`KernelRegistry` 是查询端口，`Dispatcher` 是其唯一具体实现；端口存在的唯一理由是让 `nn/train/graph/engine` 不依赖具体表结构【`contract.rs:83-87`】。
- **适配器只在边界出现一次**：单态参考内核经 `HostKernel<H>` 一次桥接进擦除态，之后全链路 `dyn`；不存在每层重复转发。
- **配置不藏在模式内部**：偏好链、资格集合、回退链、并行开关全部来自 `OperatorConfig`/`ParallelConfig` 档案条目；模式代码不写死档位选择。

### 5.3 现状待消除的分支点位（目标：数据/注册表驱动）

| # | 现状分支 | 锚点 | 现状形态 | 目标处理 |
|---|---|---|---|---|
| B1 | 参考内核前向按 dtype 分派 | `bridge.rs:51-55` | `match dtype { F32 => run_typed::<f32>, F64 => run_typed::<f64>, other => Err }` | 登记期按支持精度实例化类型化包装并按 `OpKey.dtype` 入表；运行时不再做 dtype match（见 7.3 接入路径 3） |
| B2 | 容差按精度分级 | `operator.rs:76-107` | `match dtype { F64/F32/F16/BF16/F8… => 常量 }` | 改成 `DType → ToleranceSpec` 静态分级表 + 档案覆盖分层；match 退化为表查 |
| B3 | 族反查配置线性扫描 | `registry.rs:191-193` | `op_configs.values().find(\|c\| c.kind() == *kind)` | 装配期预建 `HashMap<OpKind, &OperatorConfig>`；查询 O(1) |
| B4 | 算子禁用判定 | `registry.rs:238-244` | `cfg.is_some_and(\|c\| !c.enabled) => Err` | 保留：这是配置字段的读取，不是硬编码分支；无需改 |
| B5 | 回退链递归 | `registry.rs:269-273` | `fallback.first()` + `visited` 环检测递归 | 保留：链本身是档案数据；算法不变 |
| B6 | 流水并行交接 | `pipeline.rs:118-124` | `if parallel.is_pipeline_parallel() && 非末阶段 { comm.send(...) }` | 保留为策略查询；并行维度来自 `ParallelConfig`【`profile.rs:114-135`】，不在此处选算子/选后端 |
| B7 | 内存大小类 | `context.rs:91-95` | 对齐 → 2 的幂分级 | 纯簿籍函数，保留；非业务分支 |
| B8 | 算子条目按名合并 | `operator.rs:354-366` | `match find(name) { Some => overlay, None => push }` | 保留：合并规则由 `OverlayMerge` 泛型实现承载【`operator.rs:368-383`】，无逐字段条件 |

> 范围说明：`weight/format` 的 magic/扩展名 match、`device/framework.rs` feature 编译门控、`OpKind` 名称宏等不在本次删除块内，仅在旧审计 `docs/kimi.md` 中记录，本轮不处理。

---

## 六、配置化架构落点

### 6.1 配置来源、加载与校验流程（现状锚点 → 目标归属）

现状流程【`config/mod.rs:182-210`】：

1. **路径锚点**：`ArchivePaths::load` 读 `Cargo.toml` 的 `[package.metadata.paths]`，缺省回退 `.cargo/device/device.toml` / `operators.toml`；`OnceLock` 缓存【`config/mod.rs:46-88,124-129`】→ 目标 `meta.rs`。
2. **设备档案**：`DeviceArchive::from_table` 解析 + `validate`；`validate_meta` 校验 schema 版本与未知键【`device/registry.rs:97-103`、`config/meta.rs:16-33`】→ meta 校验留 `meta.rs`，档案结构留 device 侧不变。
3. **算子档案**：`loader::parse_operators` 表装配，键白名单拒绝拼写漂移，容差按精度交集挂到算子【`loader.rs:57-84`】→ 目标 `profile.rs`。
4. **叠默认 + 校验**：`merge(default, overlay)`，算子/档案按名合并，标量段 overlay 覆盖【`config/mod.rs:148-159`】；`resolve` 逐子配置 `validate` + 量化方案↔存储精度跨检 + 算子清单/档案校验【`config/mod.rs:162-177`】→ 目标 `profile.rs`。

### 6.2 配置层级与覆盖关系（客观事实）

- 三层：内置 `Default` → 档案 overlay → 运行时覆写；`merge` 规则：可选字段 `Some` 才覆盖、集合字段非空才覆盖【`operator.rs:374-383`】。
- 跨配置一致性：`QuantConfig::storage_matches(precision.storage)` 在 `resolve` 阶段把关【`config/mod.rs:167-173`、`profile.rs:94`】。
- **运行时动态更新**：源码未体现热更新；画像在装配期一次性解析并缓存（`OnceLock` 路径锚点、`ProfileConfig` 按装配实例持有）。分析推断：目标布局保持该口径——配置是启动期数据，不是运行时可写状态。

### 6.3 可配置行为清单（改档案即可变，无需改代码）

| 行为 | 配置字段 | 锚点 |
|---|---|---|
| 活动设备 / 框架绑定 | `archive.active.device/framework` | `config/mod.rs:195`、`device/registry.rs:104-114` |
| 算子精度集合 / 必备能力 / 偏好设备·精度·布局 | `OperatorConfig::{dtypes,requires,device,dtype,layout}` | `operator.rs:297-313` |
| 内核策略偏好链 / 分块 / 线程 / ISA | `KernelPolicy::{strategy,tile_m,n,k,threads,isa}` | `operator.rs:235-241` |
| 算子回退链 / 启停 | `OperatorConfig::{fallback,enabled}` | `operator.rs:315-317` |
| 跨后端对拍容差 | `OperatorConfig.tolerances` / `ToleranceSpec` | `operator.rs:319`、`operator.rs:110-112` |
| 引擎预算（批/序列/块/KV 利用率/token 预算） | `EngineConfig` | `profile.rs:11-19` |
| 计算/存储/KV 精度 | `PrecisionConfig` | `profile.rs:63` |
| 三维并行坐标 | `ParallelConfig` | `profile.rs:114-135` |
| 量化方案 / 组大小 | `QuantConfig` | `profile.rs:165-…` |
| 压缩校验和 / 并行边界 | `CodecConfig`（`parse_compress`） | `config/mod.rs:94-122` |

### 6.4 配置与代码解耦程度（现状评价）

- 已解耦：算子签名、策略档、容差、基准档、并行坐标均为 typed struct，编译期字段齐备，启动期校验【`config/mod.rs:3-13`】。
- 残留耦合点：B1 的 dtype match 写在装配桥内；B3 的族反查未建索引；二者在目标布局中转为表/注册表驱动（5.3）。
- 配置层不依赖运行时视图：画像只存签名画像与纯判定，视图↔签名对账在装配/选核边界完成【`operator.rs:11-13`】，目标保持该边界。

---

## 七、泛型与类型系统设计

### 7.1 保留的单态核心与擦除边界（客观事实）

- 单态编译期核心：`prof::operator::KernelOp<B, E>`（未列入删除清单，保持不变）。
- 擦除边界：`contract.rs` 内 `Operator/Kernel/KernelRegistry/Communicator` 方法全部吃 `&[TensorView]`/`&dyn ExecutionContext`，无泛型方法，保证 trait object-safe。
- 构造期单态化：`HostKernel<H: ReferenceKernel>`【`bridge.rs:22`】；`DevicePipeline::new<R: KernelRegistry + 'static>` 构造期泛型、随后 `Box::new` 装箱【`pipeline.rs:74-78`】。

### 7.2 泛型约束与零成本抽象（分析推断）

- 端口 trait 约束统一 `Send + Sync`【`exec.rs:18,27`、`comm.rs:21`、`contract.rs:22,57,88`】；无多余 trait 边界。
- 零成本点：策略排序、资格谓词、大小类等均为编译期泛型/纯函数，无运行时反射；`dyn` 装箱只出现在装配边界。
- 现状无生命周期参数标注：目标块结构体字段为 `Arc/RwLock/HashMap/Vec`，调用期借用 `&[TensorView]`；目标布局不引入新的生命周期约束。

### 7.3 类型安全的新接入路径（目标形态）

1. **新后端适配**：实现 `FrameworkAdapter`（device 侧，不变）+ 后端内核实现 `contract::Kernel`；按 `OpKey` 登记进注册表；档案补充算子条目与策略链。
2. **新算子**：档案 `[[operator]]` 声明签名/策略/回退 → 实现 `ReferenceKernel` 或后端 `Kernel` → 按名/按族绑定；不改既有选核分支。
3. **新精度**：在支持精度集合内登记类型化包装；不新增 match 臂（消除 B1）。

---

## 八、影响面与迁移清单

### 8.1 必须改路径的非目标文件（基于 2.2 实测）

| 文件 | 现状引用 | 迁移动作 |
|---|---|---|
| `src/lib.rs` | 模块声明 `comm/config/exec/pipeline`【42-52】；prelude【66-68,77】 | 模块声明改为新文件集合；prelude 导出名保持 `Communicator/ReduceOp/Context/parse_operators` 及 `config::*` 名称（映射到新归属），避免上层破窗 |
| `src/graph.rs` | `exec::{ExecutableKernel, ExecutionContext}`【10】 | 改引 `contract` |
| `src/engine/mod.rs` | `config::EngineConfig`【13】、`pipeline::DevicePipeline`【19】 | 改引 `profile::EngineConfig`、`pipeline::DevicePipeline` |
| `src/nn/contract.rs` | `pipeline::context::Context`【10】、`pipeline::dispatch::KernelRegistry`【11】 | 改引 `context::Context`、`contract::KernelRegistry` |
| `src/nn/layers.rs` | `pipeline::context::Context`【10】、`pipeline::dispatch::KernelRegistry`【11】、`pipeline::run_one`【12】 | 同上 + `pipeline::run_one` |
| `src/nn/spec.rs` | 文档引用 `config::OperatorConfig`【3】 | 文档路径更新 |
| `src/train/optimizer.rs` | `pipeline::context::Context`【12】、`pipeline::dispatch::KernelRegistry`【13】、多处 `pipeline::run_one`【71…378】、测试内 `pipeline::dispatch::Operator`【415,536】、`exec::ExecutionContext`【543】 | 路径批量替换；`run_one` 归属 `pipeline.rs` 不变名 |
| `src/train/autodiff.rs` | `pipeline::context::Context`【8】 | 改引 `context` |
| `src/device/registry.rs` | `config::meta::validate_meta`【103，生产】；测试内 `config::archive_paths`【349】 | 改引 `meta::validate_meta` / `meta::archive_paths`；顺带解除 config↔device 回边 |
| `src/device/framework.rs` | 测试内 `config::archive_paths`【360】 | 改引 `meta::archive_paths` |
| `src/test.rs` | `pipeline::dispatch::Dispatcher`【35】、`pipeline::reference::register_reference`【37】 | 改引 `pipeline::Dispatcher`、`reference::register_reference` |

### 8.2 保持不变的外部面

- `storage.rs` 文件名与符号不动；`prof`、`tensor`、`device`、`dtype`、`std`、`graph`、`nn`、`train`、`engine`、`weight`、`format`、`tile`、`test` 文件名不变。
- prelude 既有导出名（`Context`、`Communicator`、`ReduceOp`、`EngineConfig` 等）建议保留别名，上层 `use llm2::prelude::*` 不破窗。

### 8.3 测试约束迁移

- 所有随迁测试保持 `crate::rstest!` 形态；禁止在重构中顺手改成裸 `#[test]`。
- reference 测试夹具（`reference/mod.rs:41-45` 的 `view_f32/view_i32`）随 `reference.rs` 迁移；主机 CPU 参考路径不变。

---

## 九、风险、张力与待裁决点

### 9.1 文件扁平化 vs 内聚（高优先）

`Dispatcher` 实现 685 行 + `DevicePipeline`/`assemble`/`run_one` 约 158 行，若全部摊进单个 `pipeline.rs`，约 840 行，违背高内聚与最小文件量目标。候选：

- **方案 A（建议）**：`pipeline.rs` 内保留私有 `mod registry { ... }`，文件级扁平、模块级内聚；对外仍只暴露中介者外观。
- **方案 B**：允许新增一个根级 `registry.rs`（偏离用户给定清单，需用户确认）。
- 不建议：把注册表表结构拆进 `strategy.rs`——策略是规则，注册表是容器，混在一起会模糊 4.3 的薄边界。

### 9.2 `contract.rs` 落点：`std/` 还是根级（高优先）

见 3.4。建议根级 `src/contract.rs`，保住 `std` 叶子纯度；若放 `std/contract.rs`，需显式承认分层降级。**待用户裁决。**

### 9.3 `compare.rs` 归属（中优先）

并入 `reference.rs`，或保留根级 `compare.rs`。两者都不影响架构方向；建议并入，使 oracle 与对拍器同文件簇。**待裁决。**

### 9.4 端口回漏档案类型（中优先，分析推断）

`KernelRegistry::config` 端口方法的返回类型是 `&OperatorConfig`【`dispatch/contract.rs:128`】，即中立接缝直接引用了档案数据结构。目标布局若 `OperatorConfig` 归 `profile.rs`，会形成 `contract → profile` 边，削弱端口中立性。候选处理：

- **方案 A（建议）**：把 `OperatorConfig` 及其画像段放到一个中立数据模块（`profile.rs` 内对 `contract` 可见的纯数据层），端口只依赖该数据层，不依赖装配/校验逻辑；
- **方案 B**：端口方法改为返回最小投影（签名/偏好/回退链的只读视图 trait），`OperatorConfig` 留在 profile；
- **方案 C**：接受 `contract → profile` 单向边，并在分层文档中注明端口不是纯叶子。

### 9.5 隐性依赖与循环复核

- 目标布局落地后应复核：`meta.rs` 不反向依赖 `device/profile`；`strategy.rs` 不依赖 `registry/context`；`profile.rs` 不依赖 `pipeline/reference`。
- 现状唯一生产回边 `device/registry.rs:103 → config::meta` 在 meta 下沉后消除。

### 9.6 代码量与防腐能力的诚实评估（分析推断）

- **代码量**：本次以搬迁 + 归属重排为主，文件扁平化本身不减行；真实减量来自：目录聚合/再导出层收敛（`pipeline/mod.rs`、`dispatch/mod.rs`）、B1/B2 分支转表、B3 建索引。预估目标块总规模与现状 5202 行大体持平或略降，不应以「大幅减行」作为既定承诺。
- **长期防腐**：防腐能力来自三点——端口与实现分离（`contract` vs `pipeline/reference`）、选择规则与档案数据分离（`strategy` vs `profile`）、新接入走「实现端口 + 登记 + 档案条目」路径。若中介者越界内联规则/数据（4.3），防腐承诺失效。
- **未覆盖能力仍是占位**：真实后端句柄、图 lowering、类型化通信通道、运行时配置热更新在源码中均未体现；本次重组不补这些 P2 实现，只把占位边界摆到正确归属。

### 9.7 待用户确认清单

1. 契约端口落根级 `contract.rs` 还是 `std/contract.rs`（9.2）。
2. `Dispatcher` 采用文件内私有子模块，还是允许新增 `registry.rs`（9.1）。
3. `compare.rs` 并入 `reference.rs` 还是保留独立文件（9.3）。
4. `KernelRegistry::config` 端口回漏 `OperatorConfig` 的处理方案 A/B/C（9.4）。
5. prelude 是否保留旧导出名做别名兼容（8.2），还是允许一次性更新上层引用。

---

## 十、建议落地顺序（P0/P1/P2，本轮不执行）

- **P0（端口先搬，不动行为）**：抽 `contract.rs`（exec/comm/dispatch-contract）；`meta.rs` 下沉；编译路径批量替换；`cargo check` + 既有 `rstest!` 全绿。
- **P1（规则与数据分离）**：`strategy.rs` 拆出策略/资格/择优纯函数；`profile.rs` 收拢画像 + 算子档案 + loader；`context.rs` 平移；消除 B1/B2/B3。
- **P2（编排收拢）**：`pipeline.rs` 收装配 + 流水 + 注册表；`reference.rs` 收 oracle + 对拍；复核依赖方向与循环；补充新后端/新算子接入路径的文档化样例。
