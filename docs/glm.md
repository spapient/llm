# `llm` 源码架构与设计审计报告

> 审计对象：仓根 `/Users/fei/Documents/llm` 全部源码（主 crate `llm` + workspace 成员 `testkit`、`xtask`）。
> 证据口径：本报告结论仅来自所提供源码与随仓档案（`.cargo/**/*.toml`、`Cargo.toml`）；未引用任何外部文档或框架官方说明，不脑补设计意图。
> 标注约定：
> - **【事实】**：可在锚点代码中直接读到的结构、字段、签名与控制流。
> - **【推断】**：基于代码证据推导的设计意图；证据不足处显式标注「源码未明确体现」。
> - 锚点格式：`【文件相对路径:起始行-结束行】`；行号以本次审计快照为准。
> - 总体状态：源码自述为「框架骨架（skeleton）」【Cargo.toml:5】。大量后端 FFI、设备句柄、真实内核执行、图 lowering 在注释中标记为 P2 占位。审计按「已落地契约 + 预留扩展点」两层分别评价。
> - 本次为静态源码审计，未执行 `cargo check` / `cargo test`；测试覆盖结论以仓内测试登记宏与 testkit harness 结构为准。

---

## 一、项目全局概览（客观事实）

### 1.1 项目定位与核心功能

**【事实】** 清单自述：`Single-crate industrial-grade LLM inference/training framework skeleton: generic, config-driven, annotation-first`，包名 `llm`，版本 `0.1.0`，MIT 许可，edition `2021`，`rust-version = "1.100"`【Cargo.toml:2-7】。

**【事实】** 主 crate 同时暴露一个 lib 目标与一个 bin 目标：`[lib] name="llm" path="src/lib.rs"`，`[[bin]] name="llm" path="src/cli/main.rs"`【Cargo.toml:20-26】。workspace 成员为 `xtask`、`testkit`【Cargo.toml:38-39】。

**【事实】** 源码按能力域覆盖以下功能面，当前以「契约 / 画像 / 纯判定 / 主机参考实现」形态落地，设备侧真实执行多为预留：

| 能力域 | 落地形态（源码事实） | 占位 / 边界证据 |
| --- | --- | --- |
| 算子与模块契约 | 算子族 `OpKind`、算子定义 `OpDef`、擦除算子 `Operator`/内核 `Kernel`、单态内核 `KernelOp`、模块 `Module`/`Forward`、参数 `Parameter`/`ParameterSet`、参数袋 `ParamStore`【src/prof/operator.rs:16-227】【src/prof/module.rs:13-94】【src/prof/parameter.rs:9-118】【src/prof/store.rs:14-52】 | `KernelOp`/`Forward` 在仓内无内置后端实现；编译期边界仅由 `#[cfg(test)]` 桩后端断言 |
| 设备与框架适配 | 身份 `DeviceId`/`DeviceKind`/`IsaPreference`、开放栈标签 `Framework`、能力画像 `Capability`/`CapabilityFlag`、适配 `FrameworkAdapter`、平台捆绑 `Platform`、设备/栈/驱动/固件/内核五张档案【src/device/device.rs:11-146】【src/device/framework.rs:47-140】【src/device/registry.rs:27-1174】 | `NativeHandle` 以值类型占位；`ports_for` 未命中已登记绑定族时回退 `ConfigProbe/ConfigDriver/ConfigFirmware` 占位端口【src/device/framework.rs:306-315】 |
| 算子分派 | 擦除契约 `Operator`/`Kernel`/`OpKey`/`KernelRegistry`，双轨注册表 `Dispatcher`，资格过滤、策略链位次、代价排序、失败顺延【src/contract.rs:88-195】【src/registry.rs:86-323】 | 候选内核当前主要为主机参考档；`register_reference` 经内核档案装配【src/reference.rs:1622-1644】 |
| 张量与存储 | 擦除视图 `TensorView`、后端抽象 `Backend`、编译期秩/精度包装 `TypedTensor`、后端标记包装 `BackendTensor`、存储 `Storage`/`MemoryBlock`/`MmapBlock`【src/tensor.rs:17-260】【src/storage.rs:31-310】 | 设备侧不透明句柄 `Foreign { opaque: usize }` 占位，主机侧不解引用【src/storage.rs:129-130】 |
| 图与执行 | 静态图 `Graph`、优化遍 `Pass`/`NodeVisitor`、指令 `VMInstruction`、编译产物 `Executable`、寄存器式 `VMExecutor`【src/graph.rs:18-386】 | `Graph → Executable` 的指令发射（lowering）注释标注 P2，`Executable::new` 供装配层直接绑定已选内核【src/graph.rs:293-301】 |
| 推理引擎 | 请求 `Request`/`RequestState`、调度器 `Scheduler`/`Batch`、分页 KV `PagedKvManager`、采样 `Sampler`/`GreedySampler`/`TopPSampler`、分词契约 `Tokenizer`【src/engine/request.rs:8-59】【src/engine/scheduler.rs:14-145】【src/engine/paged_kv.rs:13-141】【src/engine/sampler.rs:16-135】【src/engine/tokenizer.rs:5】 | `Engine::step` 的模型前向与 logits 采样为占位路径，真实 logits 边界注释为「执行边界（P2）」【src/engine/mod.rs:167-169】 |
| 权重与格式 | 权重包 `WeightBag`/`WeightEntry`/`Metrics`、源读端 `Source`/`Reader`/`Loader`、分片清单、Merkle、命名过滤/改名、增量补丁；格式族 `FormatKind`（L2m/SafeTensors/Gguf/Torch/Numpy）与 `WeightCodec` 契约【src/weight/mod.rs:24-391】【src/weight/source.rs:12-58】【src/format/mod.rs:41-100】 | 二进制内核解码与设备侧装载属适配点；`std::zip` 为格式内部只读辅助模块【src/std/zip.rs:1-6】 |
| 训练 | 反向图 `GradGraph`、伴随 `Adjoint`/`GradFn`、优化器 `Optimizer` + `Sgd`/`AdamW`、快照 `Checkpoint`/`CheckpointIo`【src/train/autodiff.rs:24-143】【src/train/optimizer.rs:25-250】【src/train/checkpoint.rs:12-39】 | 逐元素张量运算下沉到注册内核；优化器只持状态生命周期与偏差校正【src/train/optimizer.rs:7-8】 |
| 分块 DSL | 语句 IR `TileStmt`、内核 `TileKernel`/`CompiledKernel`、lowering 契约 `TileLowering`、调度注解 `ScheduleAnnot`【src/tile/dsl.rs:27-200】【src/tile/desc.rs:22-118】 | 数据流与调度解耦，lowering 落地属后续适配点【src/tile/mod.rs:1-5】 |
| 基座工具 | 统一错误 `FrameError`、形状步长 `Shape`/`Strides`/`MemoryLayout`、TOML 装载原语、最小 JSON、SHA-256、无损压缩帧（rANS/CRC）、标量能力栈、i18n 字典、线字节原语、ZIP 几何【src/std/error.rs:9-41】【src/std/shape.rs:12-158】【src/std/toml.rs:20-152】【src/std/json.rs:1-3】【src/std/sha2.rs:1-3】【src/std/compress/mod.rs:1-29】 | — |

**【推断】** 从模块划分与注释口径看，仓内核心目标是「先把跨后端的契约、画像、选核与对拍骨架定型，设备/厂商实现后续挂载」；当前主机参考内核是数值 oracle 与回退兜底，而非性能目标路径。

### 1.2 技术栈与依赖

**【事实】** 主 crate 运行时强制依赖：`toml = { version = "1.2", default-features = false, features = ["std", "parse", "serde"] }`【Cargo.toml:13】。清单注释说明：JSON codec 与 mmap 走 trait 端口，serde 仅暴露 `Value/Table`，不使用 derive【Cargo.toml:9-11】。

**【事实】** 可选（optional）原生绑定：`cudarc = 0.19.10`（driver/runtime/cublas/cublaslt/curand/nvrtc/f16/cuda-13000 子能力）、`libloading = 0.9.1`【Cargo.toml:14-15】；Apple target 专属可选依赖 `objc2`/`objc2-foundation`/`objc2-metal`/`block2`/`objc2-mps`/`objc2-mps-graph`【Cargo.toml:19-25】。

**【事实】** feature 门控分三轴【Cargo.toml:30-52】：
- 后端存在轴：`cuda / metal / opencl / sycl / vulkan / rocm / musa`，`default = []`，`backends-all` 聚合七条原生栈；
- 子能力轴：`cuda-cudnn / cuda-nccl / metal-mps / metal-mpsgraph`，从属主栈；
- 各栈 feature 经 `dep:<crate>` 聚合 optional 绑定 crate。

**【事实】** 仓内已存在 `cfg(feature = ...)` 编译分支：`ports_for` 按 `DriverBinding` + feature 路由到 `driver::ports`【src/device/framework.rs:271-305】；`device/driver.rs` 下有 `#[cfg(feature = "cuda")] mod cuda`、`#[cfg(feature = "musa")] mod musa`、`#[cfg(feature = "opencl")] mod opencl`、`#[cfg(feature = "metal-mps")]` 分段【src/device/driver.rs:1175,1469,1653,1809】。

**【事实】** release 剖面 `opt-level = 3`、`lto = "thin"`【Cargo.toml:27-28】。

**【事实】** 测试体系：唯一测试登记入口是宏 `rstest!`（内部展开为标准 `#[test]`），测试源码禁止裸写 `#[test]`；基准另有 `bench_case!`（仓内）与 testkit 的 `bench`/`iai` 入口【src/test.rs:23-36】。

**【事实】** `testkit` 依赖 `llm = { path = ".." }` 与同一 `toml` 1.2；`xtask` 依赖 `llm` 与 `testkit`，无其他外部 crate【testkit/Cargo.toml:13-15】【xtask/Cargo.toml:13-15】。

**【事实】** `unsafe` 集中在存储模块：Unix 下 `mmap`/`munmap` 外部符号与只读映射块【src/storage.rs:13-23,41-117】；另有两个 `Vec` 位模式重解释助手（`Vec<f32>`/`Vec<u16>` → `Vec<u8>`，经 `ManuallyDrop` + `Vec::from_raw_parts`，长度/容量按字节换算并做 `isize::MAX` 溢出断言）【src/storage.rs:325-346】。

### 1.3 文件结构与模块划分

**【事实】** 主 crate 根级模块声明（`src/lib.rs:45-67`）：

| 模块路径 | 职责（源码事实） | 关键文件 |
| --- | --- | --- |
| `context` | 执行上下文：设备/框架/适配/Stream 队列/内存池/结果表 | src/context.rs |
| `contract` | 中立接缝：执行上下文、可执行内核、擦除算子/内核/注册表端口、集合通信 | src/contract.rs |
| `device` | 设备身份、档案目录、平台装配（适配/探测/驱动/上报） | src/device/{device,driver,framework,hardware,firmware,registry,mod}.rs |
| `dtype` | 精度枚举、浮点窄化编解码、量化 codec 查表 | src/dtype/{dtype,float,codec,mod}.rs |
| `engine` | 请求、连续批调度、分页 KV、采样、分词契约、引擎装配 | src/engine/{mod,request,scheduler,paged_kv,sampler,tokenizer}.rs |
| `format` | 主流权重格式读写适配 + 自有 L2MF 流格式 + 线字节容器 | src/format/{mod,format,container,stream,wire}.rs |
| `graph` | 计算图 IR、Pass 流水线、访问者、VM 指令与执行器 | src/graph.rs |
| `meta` | 档案 schema 版本校验、档案路径锚点 | src/meta.rs |
| `nn` | 层契约/工厂注册表、层族标识、层蓝图、内置层实现 | src/nn/{contract,kind,spec,layers,mod}.rs |
| `pipeline` | 阶段编排、装配调度器、单算子便捷执行、设备流水 | src/pipeline.rs |
| `prof` | 算子定义/属性/单态内核契约、模块树、参数与参数袋 | src/prof/{operator,module,parameter,store,mod}.rs |
| `profile` | 运行画像与算子档案：引擎/精度/并行/量化/签名/容差/基准档 | src/profile.rs |
| `reference` | 主机 oracle 参考内核、装配桥、跨内核对拍（内联 host/kernels/bridge/compare 四块） | src/reference.rs |
| `registry` | 双轨选核注册表与候选排序/顺延执行 | src/registry.rs |
| `std` | 错误、形状步长、TOML/JSON、标量能力、SHA-2、压缩帧、i18n、命名宏、线原语、ZIP | src/std/{error,shape,toml,json,sha2,scalar,i18n,name,wire,zip}.rs、src/std/compress/ |
| `storage` | 内存块抽象、归属枚举、主机/映射/设备句柄存储 | src/storage.rs |
| `strategy` | 内核策略档位、资格谓词、策略档与校验 | src/strategy.rs |
| `tensor` | 擦除视图、后端抽象、类型化包装 | src/tensor.rs |
| `tile` | 分块描述、基线配置、数据流 DSL、tile 级原语 | src/tile/{config,desc,dsl,primitives,mod}.rs |
| `train` | 反向自动微分、优化器、检查点 | src/train/{autodiff,optimizer,checkpoint,mod}.rs |
| `weight` | 权重包、源读端、清单、Merkle、命名、补丁 | src/weight/{mod,source,manifest,merkle,naming,patch}.rs |
| `test` | 测试登记宏与共享主机夹具（`#[cfg(test)]` 为主） | src/test.rs |

**【事实】** bin 入口 `src/cli/` 四文件：`main.rs`（进程边界）、`cmd.rs`（目录表 + 解析 + 健康自检）、`app.rs`（处理器）、`cli.rs`（编排根）。

**【事实】** workspace 成员：`testkit`（baseline/bench/cases/corpus/cov/e2e/fuzz/gate/iai/measure/mutate/prop/rng/shrink/unit/verify 十六层 harness）【testkit/src/lib.rs:30-45】；`xtask`（stage 阶段表 + runner 执行 + 入口 + 测试夹具）【xtask/src/main.rs:7-19】【xtask/src/stage.rs:86-314】。

### 1.4 核心符号索引

**【事实】** 按子系统列出关键结构体 / Trait / 函数 / 全局配置项（行号为本次快照）：

| 子系统 | 符号 | 锚点 |
| --- | --- | --- |
| 错误 | `FrameError`（10 变体）、`Result<T>` | src/std/error.rs:9-41 |
| 标量 | `Scalar`/`Zero`/`One`/`Numeric`/`Arithmetic`/`Comparable`/`Float` | src/std/scalar.rs:24-108 |
| 形状 | `Shape`、`Strides`、`MemoryLayout` | src/std/shape.rs:12,182,154 |
| 命名宏 | `name_enum!`、`open_enum!`、`open_label!` | src/std/name.rs:19,90,127 |
| 档案元信息 | `validate_meta`、`ArchivePaths`、`archive_paths` | src/meta.rs:18,62,141 |
| 设备 | `DeviceKind`、`IsaPreference`、`DeviceId` | src/device/device.rs:11,37,79 |
| 框架 | `Framework`、`CapabilityFlag`、`Capability`、`NativeHandle`、`FrameworkAdapter`、`Platform`、`FrameworkRegistry` | src/device/framework.rs:20,47,66,115,125,140,509 |
| 设备档案 | `DeviceConfig`、`DeviceEntry`、`DeviceArchive` | src/device/registry.rs:27,46,102 |
| 栈档案 | `FrameworkStatus`、`LinkMode`、`TargetPlatform`、`FrameworkDep`、`FrameworkEntry`、`FrameworkArchive` | src/device/registry.rs:261,282,306,338,349,385 |
| 驱动档案 | `DriverBinding`、`HandleKind`、`LibraryPath`、`DriverEntry`、`DriverArchive` | src/device/registry.rs:676,694,715,723,737 |
| 固件档案 | `AttributeRef`、`ArchFlag`、`CapabilityProbe`、`FirmwareEntry`、`FirmwareArchive` | src/device/registry.rs:931,939,946,955,965 |
| 内核档案 | `KernelEntry`、`KernelArchive` | src/device/registry.rs:1114,1143 |
| 精度 | `DType`、量化 codec 查表入口 | src/dtype/dtype.rs:9-65；src/dtype/codec.rs:17 |
| 存储 | `MemoryBlock`、`StorageKind`、`Storage`、`MmapBlock` | src/storage.rs:31,120,167,41 |
| 张量 | `TensorView`、`BackendTensorLike`、`Backend`、`TypedTensor`、`BackendTensor` | src/tensor.rs:17,154,169,206,243 |
| 契约 | `ExecutionContext`、`ExecutableKernel`、`ReduceOp`、`Communicator`、`Operator`、`OpKey`、`Kernel`、`KernelRegistry` | src/contract.rs:27,41,50,58,88,115,123,154 |
| 选核 | `Dispatcher`、`CandidateTable<K,F>`、`NameQuery`、`KindCandidates` | src/registry.rs:86,36,23,20 |
| 上下文 | `Stream`、`StreamQueue`、`MemoryPool`、`Context` | src/context.rs:13,21,46,122 |
| 策略 | `KernelStrategy`、`KernelEligibility`、`KernelPolicy` | src/strategy.rs:15,38,95 |
| 画像 | `Config`、`EngineConfig`、`PrecisionConfig`、`ParallelDim`、`ParallelConfig`、`QuantScheme`、`QuantConfig`、`OperatorConfig`、`OperatorSetConfig`、`ProfileConfig` | src/profile.rs:40,48,110,153,161,200,222,415,469,759 |
| 算子 | `OpKind`、`AttrValue`、`AttrMap`、`OpDef`、`Adjoint`、`KernelOp` | src/prof/operator.rs:16,126,135,195,220,227 |
| 模块/参数 | `Module`、`Forward`、`ModuleTree`、`Parameter`、`GradEntry`、`ParameterSet`、`ParamStore` | src/prof/module.rs:13,88,94；src/prof/parameter.rs:9,68,76；src/prof/store.rs:14 |
| 层 | `LayerKind`、`Layer`、`LayerCore`、`LayerFactory`、`LayerRegistry`、`ParamSpec`、`OpStep`、`LayerSpec`、内置层 `Linear/Embedding/RmsNorm/LayerNorm/Softmax/Gelu/GatedMlp/Sequential/Residual`、`builtin_registry` | src/nn/kind.rs:8；src/nn/contract.rs:24,63,69,85；src/nn/spec.rs:12,45,53；src/nn/layers.rs:158,242,330,392,463,557 |
| 图 | `NodeId`、`Edge`、`Node`、`Graph`、`Pass`、`PassPipeline`、`NodeVisitor`、`VisitorPass`、`KindCount`、`DeadBranchElimination`、`VMInstruction`、`Executable`、`VMExecutor` | src/graph.rs:18,22,29,39,112,118,154,175,197,237,269,286,313 |
| 编排 | `PipelineStage`、`assemble_dispatcher`、`run_one`、`DevicePipeline` | src/pipeline.rs:19,43,124,139 |
| 引擎 | `Engine`、`RequestState`、`Request`、`Scheduler`、`SchedulerConfig`、`Batch`、`SchedulePolicy`、`PagedKvConfig`、`PagedKvManager`、`SamplingConfig`、`Sampler`、`GreedySampler`、`TopPSampler`、`Tokenizer` | src/engine/mod.rs:33；src/engine/request.rs:8,23；src/engine/scheduler.rs:14,24,42,47；src/engine/paged_kv.rs:13,46；src/engine/sampler.rs:16,37,42,52；src/engine/tokenizer.rs:5 |
| 训练 | `GradEdge`、`GradNode`、`GradGraph`、`GradFn`(= `Adjoint`)、`Optimizer`、`SgdConfig`、`Sgd`、`AdamWConfig`、`AdamWState`、`AdamW`、`Checkpoint`、`CheckpointIo` | src/train/autodiff.rs:24,30,40,20；src/train/optimizer.rs:25,93,119,210,234,250；src/train/checkpoint.rs:12,39 |
| 权重 | `FormatKind`、`Tier`、`CodecCategory`、`FormatDescriptor`、`REGISTRY`、`probe`、`validate_name`、`QuantMeta`、`ShardMeta`、`WeightEntry`、`Metrics`、`WeightBag`、`Source`、`Reader`、`Loader` | src/weight/mod.rs:24,35,46,93,103,166,196,221,245,252,273,391；src/weight/source.rs:12,52,58 |
| 格式 | `WeightCodec`、`detect`、`read`、`read_file`、`read_as`、`write` | src/format/mod.rs:41,77,83,88,95,100 |
| 分块 | `TileDim`、`ScheduleAnnot`、`TileBinding`、`TileStmt`、`ReduceKind`、`TileKernel`、`CompiledKernel`、`TileLowering`、`TilePrimitiveKernel` | src/tile/desc.rs:31,65,118；src/tile/dsl.rs:35,27,83,95,103；src/tile/primitives.rs:54 |
| 对拍 | `reference_factory`、`register_kernels`、`register_reference`、`Mismatch`、`CompareReport`、`compare`、`allclose` | src/reference.rs:1549,1581,1622,1663,1676,1712,1722 |
| CLI | `Command`、`Handler`、`COMMANDS`、`Selection`、`parse`、`health`、`Ctx`、`Action`、`run` | src/cli/cmd.rs:9,22,34,63,86,121；src/cli/app.rs:10,24 |
| 门禁 | `CATEGORIES`、`STAGES`、`Selection`、`parse`、stage 查询 | xtask/src/stage.rs:86,92,197,215,309 |

---

## 二、架构分层与依赖体系

### 2.1 架构分层图（文字描述）

**【事实】** `src/lib.rs:3-28` 的模块注释给出自底向上的单向分层声明；结合各文件 `use` 语句可核对依赖方向：

```text
┌─────────────────────────────────────────────────────────────┐
│ engine    请求 · 连续批调度 · 分页 KV · 采样 · 权重装配        │
│ pipeline  阶段编排 · 图绑定设备上下文 · 设备流水               │
├─────────────────────────────────────────────────────────────┤
│ nn        层契约 / 工厂注册表 / 层蓝图 / 内置层实现             │
│ train     反向图 · 优化器 · 检查点                              │
│ graph     计算图 IR · Pass 流水线 · VM 执行器                 │
│ tile      分块 DSL · 数据流/调度注解 · tile 原语               │
├─────────────────────────────────────────────────────────────┤
│ contract  执行上下文 / 可执行内核 / 算子·内核·注册表端口 / 通信 │
│ registry  双轨选核注册表（实现 contract::KernelRegistry）     │
│ strategy  策略档位 · 资格谓词 · 策略档                           │
│ profile   运行画像与算子档案（typed 结构 + 校验）              │
│ reference 主机 oracle 参考内核 + 装配桥 + 对拍                  │
├─────────────────────────────────────────────────────────────┤
│ weight    权重包 · 源读端 · 清单 · Merkle · 命名 · 补丁        │
│ format    主流格式适配 + 自有 L2MF 流格式                       │
├─────────────────────────────────────────────────────────────┤
│ context   执行上下文：设备/适配/Stream 队列/内存池/结果表        │
│ meta      schema 版本 · 档案路径锚点                            │
│ device    设备标识 · 厂商框架适配 · 能力画像 · 五张设备档案      │
├─────────────────────────────────────────────────────────────┤
│ tensor    擦除视图 + 后端抽象 + 类型化包装                     │
│ storage   内存块 · 归属枚举 · 主机/映射/设备句柄                 │
│ dtype     精度枚举 · 浮点窄化 · 量化 codec                      │
│ std       错误 · 形状步长 · TOML/JSON · 标量能力 · SHA-2 · 压缩 │
└─────────────────────────────────────────────────────────────┘
```

**【事实】** 分层约束在源码中以「叶子不回引上层」方式体现：`std::error::FrameError` 只持中性值类型（字符串/整数/维度向量），注释明确不回引 `shape`/`dtype` 等域模块【src/std/error.rs:1-4,21】；`std::scalar::Scalar` 只登记精度名字符串，不引用上层 `DType` 枚举【src/std/scalar.rs:22-27】。

**【事实】** 跨层接缝集中在 `contract`：上层（`nn`/`pipeline`/`graph`/`train`）只面向 `KernelRegistry`/`ExecutionContext` 等端口，不接触具体注册表结构或厂商内核【src/contract.rs:149-153】。

### 2.2 模块依赖关系与耦合强度

**【事实】** 已核对的关键依赖方向：

- `registry::Dispatcher` 实现 `contract::KernelRegistry`，依赖 `contract` 端口、`device::framework::Capability`、`device::DeviceId`、`dtype::DType`、`prof::operator::OpKind`、`profile::{OperatorConfig,OperatorSetConfig}`、`strategy::KernelStrategy`、`std::shape::MemoryLayout`、`tensor::TensorView`。它不反向依赖 `engine`/`nn`/`pipeline`。
- `pipeline::DevicePipeline` 持 `Box<dyn KernelRegistry>`（擦除端口），装配桥 `assemble_dispatcher` 才构造具体 `Dispatcher`；流水层不依赖 `Dispatcher` 结构【src/pipeline.rs:139-141】。
- `context::Context` 依赖 `contract::ExecutionContext`、`device::framework::{Capability,FrameworkAdapter}`、`device::DeviceId`、`tensor::TensorView`，并可由 `profile::ProfileConfig` 装配【src/context.rs:4-10,164】。
- `profile` 依赖 `device`、`meta`、`std::compress`、`std::error`、`std::toml`、`strategy`、`device::framework::CapabilityFlag`、`dtype::DType`、`prof::operator`、`std::shape::MemoryLayout`。
- `nn::Layer` 依赖 `contract::{ExecutionContext,KernelRegistry}`、`prof::module::Module`、`prof::parameter::ParameterSet`、`tensor::{Backend,TensorView}`【src/nn/contract.rs:8-17】。
- `engine` 依赖 `pipeline::DevicePipeline`、`profile::EngineConfig`、`weight::WeightBag` 与内部调度/KV/采样组件【src/engine/mod.rs:13-21】。

**【推断】** 耦合强度：端口 trait 与其具体实现分离（`KernelRegistry` ↔ `Dispatcher`、`FrameworkAdapter` ↔ `Platform`、`WeightCodec` ↔ 各格式实现），上层对具体实现是弱耦合；同层内 `profile` 与 `device`/`strategy`/`prof` 存在较强的结构依赖（共享 typed 配置类型），属配置层内聚，不是跨层反向依赖。

### 2.3 跨层通信机制

**【事实】** 仓内跨层交互以**同步方法调用 + trait 对象分发**为主，未见事件总线 / 消息队列机制：

- 执行调用：内核/层/优化器经 `&dyn ExecutionContext` 取设备与能力，经 `&dyn KernelRegistry` 选核并 `forward`【src/contract.rs:27-45,154-183】。
- 数据流：层间与算子间传递 `TensorView`（`Arc<Storage>` 共享视图），不复制字节【src/tensor.rs:17-26】。
- 集合通信：`Communicator` trait 暴露 `all_reduce/all_gather/reduce_scatter/broadcast/send/recv/barrier`，按并行维度分组【src/contract.rs:58-80】。
- 装配期绑定：注册表在装配桥把配置与参考内核装入 `Dispatcher`，运行时只查询/执行【src/pipeline.rs:42-46】【src/reference.rs:1581-1631】。
- 结果暂存：`Context` 持 `HashMap<String,TensorView>` 登记中间结果（VM 寄存器 / 流水线阶段产物）【src/context.rs:107,206-210】。

**【源码未明确体现】** 异步任务调度、回调订阅、消息传递式的松耦合执行机制；当前链路均为同步调用。

### 2.4 架构风格判断

**【事实 + 推断】** 综合证据，本仓是**分层架构为主干 + 端口/适配器（六边形）内核 + 插件注册表**的混合风格：

1. **严格单向分层**：`std → device/storage/dtype → contract/registry/profile → nn/graph/train/tile → engine/pipeline`，层间依赖方向在 `src/lib.rs:3-28` 注释与各 `use` 语句中可核对【事实】。
2. **端口与适配器**：`ExecutionContext`/`Operator`/`Kernel`/`KernelRegistry`/`FrameworkAdapter`/`Communicator`/`WeightCodec`/`Sampler`/`Tokenizer`/`CheckpointIo`/`TileLowering`/`QuantCodec` 均为中立 trait，具体后端/格式/设备以适配器身份注册【src/contract.rs:27-195】【src/device/framework.rs:125-140】【src/format/mod.rs:41-51】【src/engine/sampler.rs:37-39】【src/engine/tokenizer.rs:5-11】【src/train/checkpoint.rs:39】【src/tile/dsl.rs:103】。
3. **插件化注册表**：`Dispatcher`（算子/内核）、`FrameworkRegistry`（平台）、`LayerRegistry`（层工厂）、`REGISTRY`（格式族描述符）四处闭集/开放登记表【src/registry.rs:86-92】【src/device/framework.rs:509-521】【src/nn/contract.rs:85-87】【src/weight/mod.rs:103-136】。
4. **非微内核**：未见独立的内核消息总线或运行时插件加载器；注册表是装配期/进程内对象集合，不是可动态卸载的独立进程组件【推断，依据：所有注册表均为进程内 `Vec`/`HashMap` 持有 `Arc<dyn …>`，如 src/registry.rs:86-92、src/device/framework.rs:509-514】。

---

## 三、核心抽象体系设计

### 3.1 顶层抽象盘点

**【事实】** 顶层 trait / 接口按职责分组：

| 抽象 | 定义锚点 | 能力范围 | 默认行为 |
| --- | --- | --- | --- |
| `ExecutionContext` | src/contract.rs:27-35 | 读取绑定设备标识与能力画像 | `capability()` 默认 `None` |
| `ExecutableKernel` | src/contract.rs:41-45 | 图编译产物持有的可执行内核句柄 | 无默认 |
| `Operator`（擦除算子） | src/contract.rs:88-111 | 算子定义、族/名、前向、可选 adjoint | `kind()`/`op_name()` 由 `def()` 派生；`adjoint()` 默认 `None` |
| `Kernel`（内核） | src/contract.rs:123-135 | 在算子之上补选核键、策略档位、代价评估 | `strategy()` 默认 `Reference`；`autotune_cost()` 默认 `0.0` |
| `KernelRegistry` | src/contract.rs:154-195 | 按族/按名选核、便捷执行、读算子配置 | 无默认 |
| `Communicator` | src/contract.rs:58-80 | 集合通信与点对点传递 | 无默认 |
| `Backend` | src/tensor.rs:169-177 | 后端缓冲句柄与关联张量关联类型、设备标识 | 无默认 |
| `BackendTensorLike<E>` | src/tensor.rs:154-160 | 后端张量向擦除视图出口 | 无默认 |
| `Module` | src/prof/module.rs:13-82 | 参数/子模块注册、state dict 扁平化与回填 | 参数/子模块/可变子模块默认空；`collect`/`load` 递归默认实现 |
| `Forward<B,E>` | src/prof/module.rs:88-91 | 单态模块前向 | 无默认 |
| `KernelOp<B,E>` | src/prof/operator.rs:227-233 | 单态内核契约 | 无默认 |
| `Adjoint`/`GradFn` | src/prof/operator.rs:220；src/train/autodiff.rs:20 | 局部反向函数 | 无默认 |
| `Layer` | src/nn/contract.rs:24-56 | 擦除层：族、属性、多 IO 前向 | `forward` 默认包装 `forward_one`；`attrs` 默认 `None` |
| `LayerCore<B,E>` | src/nn/contract.rs:63-66 | 单态层前向（预留轨） | 无默认 |
| `LayerFactory` | src/nn/contract.rs:69-81 | 按蓝图 + 参数 + 子层构造层实例 | 无默认 |
| `FrameworkAdapter` | src/device/framework.rs:125-136 | 栈归属适配：框架、设备支持、句柄、能力 | 无默认 |
| `Platform` | src/device/framework.rs:140-157 | 一条硬件栈捆绑适配 + 探测/驱动/上报 | 后三个端口默认 `None` |
| `WeightCodec` | src/format/mod.rs:41-51 | 格式读/写契约（crate 内可见） | 无默认 |
| `Sampler` | src/engine/sampler.rs:37-39 | logits → 下一个 token | 无默认 |
| `Tokenizer` | src/engine/tokenizer.rs:5-11 | 文本 ↔ token id | 无默认 |
| `Optimizer` | src/train/optimizer.rs:25-40 | 每步经注册表更新、清梯度、命名 | `zero_grad` 默认批量清空 |
| `CheckpointIo` | src/train/checkpoint.rs:39 | 快照保存/恢复适配点 | 无默认 |
| `TileLowering` | src/tile/dsl.rs:103 | 分块内核 lowering 契约 | 无默认 |
| `MemoryBlock` | src/storage.rs:31-37 | 可切片共享内存块 | `is_empty()` 默认由 `len()` 派生 |
| `Stream` | src/context.rs:13-17 | 命令入队、同步、空闲查询 | 无默认 |

**【事实】** 泛型单态轨与擦除轨成对设计：`KernelOp<B,E>`（src/prof/operator.rs:227-233）/`Forward<B,E>`（src/prof/module.rs:88-91）/`LayerCore<B,E>`（src/nn/contract.rs:63-66）在装配边界转成 `TensorView` 进入 dyn 注册表；注释明确泛型核心不进 vtable。

### 3.2 抽象边界评估

**【事实】** 单一职责观察：

- `contract` 只定义接缝，不持注册表结构、上下文装配或参考内核【src/contract.rs:1-8】。
- `strategy` 只存纯数据 + 纯判定，不持注册表/上下文/档案装载；择优纯函数由 `registry` 调用【src/strategy.rs:1-5】。
- `profile` 只存画像与不依赖运行时视图的纯判定；视图 ↔ 签名对账归装配/选核边界【src/profile.rs:11-12】。
- `weight` 只承载中性数据，格式编解码契约与分派在 `format`，避免双向直连【src/weight/mod.rs:8-9】。

**【推断】** 粒度评价：端口 trait 方法数偏少而内聚（如 `FrameworkAdapter` 4 方法、`Operator` 5 方法），符合接口隔离；`Module` 把参数树、子模块树、state dict 递归收拢在一个 trait 内，默认实现承担递归遍历，叶子层只需覆写少量方法，职责集中在「模块组织」而非计算本身。

**【推断】** 扩展是否需改原有代码：新增算子/层/格式/设备栈主要走「实现端口 + 登记进对应注册表」，既有匹配臂不扩写——`LayerRegistry` 注释明确解析路径无按层 `match`【src/nn/contract.rs:83-87】；`OperatorConfig` 注释称新增算子先声明配置、再按名绑内核，无需改既有枚举匹配逻辑。但封闭轴枚举（`OpKind`/`LayerKind`/`KernelStrategy`/`DType`/`DeviceKind`）新增变体仍需改枚举与名表，属编译期扩展点。

### 3.3 多态实现方式

**【事实】** 仓内同时使用两种分派：

- **动态分派（dyn trait 对象）**：注册表/上下文/适配/格式/采样/通信均以 `Arc<dyn …>` 或 `&dyn …` 分发：`Dispatcher` 存 `Vec<Arc<dyn Kernel>>`【src/registry.rs:37-38】；`DevicePipeline` 持 `Box<dyn KernelRegistry>`【src/pipeline.rs:141】；`VMExecutor` 持 `Box<dyn ExecutionContext>`【src/graph.rs:314】；`Context` 持 `Option<Arc<dyn FrameworkAdapter>>`【src/context.rs:125】。
- **静态分派（泛型单态）**：`CandidateTable<K, F>` 泛型化双轨表【src/registry.rs:36-56】；`run_one<R: KernelRegistry + ?Sized>` 与 `DevicePipeline::new<R: KernelRegistry + 'static>` 走泛型形参【src/pipeline.rs:124,147】；`Backend` 关联类型 + `KernelOp<B,E>`/`Forward<B,E>` 在编译期单态化【src/tensor.rs:169-177】；`FromSource<'a,S>` 抽取入口按目标类型回推单态【src/std/toml.rs:20-27】。

**【事实】** 存在一条桥接 blanket impl：凡 `K: Operator + ?Sized` 自动满足 `ExecutableKernel`，把擦除算子契约转发到 `Operator::forward`，避免每种内核重复写前向转发【src/contract.rs:139-147】。

**【推断】** 选型合理性：跨后端边界用 dyn（对象安全、可装入同构 `Vec`/`HashMap`），后端/精度单态核心用泛型（保住编译期类型检查、无 vtable 间接）；这与注释「装配边界单态化、注册表只吃擦除视图」的口径一致【src/tensor.rs:179-183】。

### 3.4 扩展性设计

**【事实】** 预留扩展点与实现方式：

| 扩展维度 | 扩展方式 | 锚点 |
| --- | --- | --- |
| 后端/设备栈 | 实现 `FrameworkAdapter`/`Platform`/`NativeDriver`/`DeviceProbe`/`FirmwareReport`，向 `FrameworkRegistry` 登记；栈名走开放字符串 `Framework`，归属由档案登记 | src/device/framework.rs:125-157,548 |
| 厂商/参考内核 | 实现 `Operator`/`Kernel` 或 `KernelOp<B,E>`，经 `register`/`bind_named` 入 `Dispatcher` | src/registry.rs:106-136 |
| 自定义算子 | 配置层声明 `OperatorConfig`（族落 `OpKind::Custom`），按名绑内核；回退链有向降级 | src/prof/operator.rs:47-49；src/registry.rs:254-289 |
| 层族 | 实现 `Layer`/`LayerFactory`，登记进 `LayerRegistry`；蓝图 `LayerSpec` 描述参数/子层/算子链 | src/nn/contract.rs:24-81；src/nn/spec.rs:53-62 |
| 权重格式 | 实现 `WeightCodec`，在 `FormatKind`/`REGISTRY` 加槽位 | src/format/mod.rs:41-51；src/weight/mod.rs:93-136 |
| 并行通信 | 实现 `Communicator` 注入流水阶段 | src/contract.rs:58-80；src/pipeline.rs:107-124 |
| 量化精度 | 注册 `QuantCodec`，按 `DType` 查表 | src/dtype/codec.rs:17,105 |
| 分块 lowering | 实现 `TileLowering` 把 IR 落到具体后端 | src/tile/dsl.rs:103 |
| 编译门控 | 七条栈 feature + 子能力位 + 聚合轴，optional 依赖已按 feature 聚合，cfg 装配分支已留口 | Cargo.toml:30-52；src/device/framework.rs:271-305 |

**【源码未明确体现】** 运行期热插拔、插件动态加载（`dlopen`/动态库扫描）；当前扩展均为编译期装配进注册表。

---

## 四、泛型与类型系统设计

### 4.1 泛型架构盘点

**【事实】** 核心泛型结构 / 函数及其参数含义：

| 泛型定义 | 参数与含义 | 锚点 |
| --- | --- | --- |
| `CandidateTable<K, F>` | `K` 列表键、`F` 回退键，均 `Eq + Hash + Clone`；双轨（族路径 / 按名路径）候选队列 + 回退结构同构复用一份存取助手 | src/registry.rs:36-78 |
| `Backend` | 关联类型 `Buffer: Send + Sync`、`Tensor<E: Scalar>`；`device_id()`；后端资源抽象 | src/tensor.rs:169-177 |
| `BackendTensorLike<E: Scalar>` | 后端张量擦除视图出口 `view()`/`into_view()` | src/tensor.rs:154-160 |
| `TypedTensor<const R: usize, E: Scalar>` | 编译期秩 `R` + 元素精度 `E`，`PhantomData<E>` 携带类型 | src/tensor.rs:206-217 |
| `BackendTensor<B: Backend>` | 后端标记包装，`PhantomData<B>` | src/tensor.rs:243-249 |
| `KernelOp<B: Backend, E: Scalar>` | 单态算子：后端 `B`、精度 `E`，输入输出 `B::Tensor<E>` | src/prof/operator.rs:227-233 |
| `Forward<B: Backend, E: Scalar>` | 单态模块前向 | src/prof/module.rs:88-91 |
| `LayerCore<B: Backend, E: Scalar>` | 单态层前向（预留轨，无内置实现） | src/nn/contract.rs:63-66 |
| `FromSource<'a, S>` | 源值 `S` → 目标 `T` 的中性转换契约，`'a` 绑定源值生命周期 | src/std/toml.rs:20-27 |
| `run_one<R: KernelRegistry + ?Sized>` | 注册表泛型形参，允许 trait 对象引用 | src/pipeline.rs:52-61 |
| `DevicePipeline::new<R: KernelRegistry + 'static>` | 装配期收具体注册表，装箱为 `Box<dyn KernelRegistry>` | src/pipeline.rs:74-80 |
| 标量能力 blanket impl | `Numeric`/`Arithmetic`/`Comparable` 对满足 `std::ops` 组合的 `T` 自动实现 | src/std/scalar.rs:42-60 |

**【事实】** 非泛型的具体实现：`Dispatcher`/`Context`/`Scheduler`/`PagedKvManager`/`WeightBag`/`Sgd`/`AdamW` 等均为具体结构体，内部经 `TensorView`（擦除视图）与注册表交互，不在自身字段上绑定后端精度。

### 4.2 泛型约束设计

**【事实】** 约束粒度核对：

- `Scalar: Copy + Default + Send + Sync + 'static`【src/std/scalar.rs:24】：可逐元素持有、可跨线程注册进 dyn 注册表；注释说明 `Send + Sync` 的用途【src/std/scalar.rs:23】。
- `Backend: 'static + Send + Sync`；`Buffer: Send + Sync`；`Tensor<E: Scalar>`【src/tensor.rs:169-174】。
- `KernelOp`/`Forward`/`LayerCore`/`LayerFactory`/`Module`/`Optimizer` 等端口均 `Send + Sync`（部分加 `'static`）【src/prof/operator.rs:227】【src/prof/module.rs:88】【src/nn/contract.rs:63,69】【src/prof/module.rs:13】【src/train/optimizer.rs:25】。
- 注册表键约束 `K: Eq + Hash + Clone`、`F: Eq + Hash + Clone`【src/registry.rs:36】；查询键经 `Borrow<Q>` 兼容 `&str` 查 `String` 键【src/registry.rs:62-77】。

**【推断】** 约束充足性：`'static + Send + Sync` 是对象安全与跨线程注册的必要上界，未见把不必要的 `Copy`/`Default` 强加给后端张量类型；精度边界收在 `Scalar` 之上，浮点能力另由 `Float` 子 trait 叠加，避免一个宽 trait 钉死整数/布尔可用精度【src/std/scalar.rs:1-14】。约束不足之处：`Backend::Tensor<E>` 未对 `E` 之外的后端张量方法（如设备同步）设约束，当前仓内后端未落地，该边界是否足够「源码未明确体现」。

### 4.3 零成本抽象实现

**【事实】** 编译期展开 / 无运行时开销的关键设计：

- 标量能力为 blanket impl，新增原语只在 `scalar_impl!`/`float_impl!` 登记一行，不写重复 impl【src/std/scalar.rs:127,158】。
- `FromSource` 抽取按目标类型单态化，`integer<T: TryFrom<i64>>` 泛型复用一份整数窄化【src/std/toml.rs:25-27,85-87】。
- `TypedTensor`/`BackendTensor` 仅以 `PhantomData` 携带类型标记，运行时与 `TensorView` 同构，不增加元素存储【src/tensor.rs:206-209,243-246】。
- 候选表泛型化后双轨 HashMap 的字段与存取助手只写一份【src/registry.rs:31-56】。
- 枚举规范名经 `name_enum!` 在编译期展开 `as_str`/`from_name`/`Display`，名表只写一份【src/std/name.rs:19-44】。

**【推断】** 擦除边界（dyn vtable、`Arc` 引用计数、`HashMap` 查询）是运行时开销所在；泛型单态轨（`KernelOp`/`Forward`/`LayerCore`）在装配边界之前不产生 vtable。当前仓内单态轨无内置实现，其「零成本」收益要等真实后端接入后才能在性能上验证；骨架期只能从 trait 形态上判断为预留零成本轨。

### 4.4 生命周期与 unsafe 设计（Rust 补充）

**【事实】** 生命周期标注：

- `SourceSlice<'a>(&'a [u8])`：读端借用源字节，生命周期绑定源切片【src/weight/source.rs:19-23】。
- `FromSource<'a, S>`：借用视图随源值借用，自有类型忽略该参数【src/std/toml.rs:19-22】。
- `Ctx<'a>`：CLI 处理器上下文持有 `Option<&'a ProfileConfig>`，`Ctx::profile()` 借用取引用【src/cli/app.rs:10-17】。
- 注册表查询助手 `list<Q>`/`fallback<Q>` 以 `Borrow<Q>` 借用查询键，不强迫键克隆【src/registry.rs:62-77】。

**【事实】** `unsafe` 使用集中在存储模块，分两类：

- mmap 映射块：`extern "C"` 声明 `mmap`/`munmap`【src/storage.rs:13-23】；`MmapBlock { ptr: *const u8, len: usize }`【src/storage.rs:41-44】；手工 `unsafe impl Send for MmapBlock` 与 `unsafe impl Sync for MmapBlock`【src/storage.rs:47-50】；`bytes()` 用 `std::slice::from_raw_parts` 由裸指针 + 长度构造切片【src/storage.rs:98-104】；`Drop` 中 `munmap`【src/storage.rs:108-117】。
- `Vec` 位模式重解释：`vec_f32_into_bytes`/`vec_u16_into_bytes` 经 `ManuallyDrop` 取 `(ptr,len,cap)`，再用 `Vec::from_raw_parts` 按字节长度/容量重建 `Vec<u8>`，前置 `isize::MAX` 溢出断言【src/storage.rs:325-334,337-346】。

**【推断】** 必要性与合理性：映射段来自内核驻留文件、只读私有映射（`PROT_READ`/`MAP_PRIVATE`），`Send/Sync` 由只读不变量支撑；长度在构造期登记，`Drop` 按登记长度解除映射，注释声明「无越界风险」【src/storage.rs:39,68-89,108-117】。`Vec` 重解释前后指向同一分配，u8 无对齐要求，len/cap 已乘宽度换算。风险点：`Send/Sync` 的安全性依赖「映射段在 `Arc` 存活期间不被外部修改」这一约定；`Foreign` 设备句柄以 `usize` 占位，未包任何 unsafe 解引用【src/storage.rs:129-130】。两类 unsafe 之外，仓内未见其他裸指针解引用块（以本次通读为准）。

---

## 五、配置化架构体系

### 5.1 配置入口与加载流程

**【事实】** 配置唯一运行时依赖是 TOML；装载入口链路：

1. `ProfileConfig::load_shipped() -> Result<Self>`【src/profile.rs:965-967】：无入参；内部调 `load_device_file(archive_paths())`。
2. `archive_paths()` 经 `OnceLock` 缓存，首次调用从清单 `[package.metadata.paths]` 装配绝对路径，缺段回退内置约定路径【src/meta.rs:141-143,62-89】。
3. `load_device_file` 依次读设备档案、算子档案、画像基线档案、顶层覆写档案；文件缺失回退空表（档案可选），非法 TOML 归 `FrameError::Format`【src/profile.rs:898-962】【src/std/toml.rs:35-48】。
4. 装配出 `ProfileConfig` 后依次 `apply_profile_layer` 叠加画像层与覆写层，最后 `resolve()` 统一校验【src/profile.rs:798-818】。
5. 档案 `[meta]` 段过键白名单 + schema 版本核对，拒绝未来/过期版本与未知键【src/meta.rs:14-35】。

**【事实】** 校验逻辑：`Config` trait 定义 `validate()`【src/profile.rs:40-42】；`resolve()` 调用 precision/parallel/quant/engine/operators/archive 各自 `validate()`，并做跨配置一致性核对（量化方案 ↔ 存储精度同族）【src/profile.rs:798-818】。画像各段与算子档案设顶层键 / 条目键 / 签名槽位 / 基准档 / 容差子表多组白名单，未知键拒绝【src/profile.rs:683-739,1022-1130】。

### 5.2 配置层级

**【事实】** 三层合并口径（注释与代码一致）：内置 `Default` → `profile.toml` 画像基线 → `llm.toml` 顶层覆写；`ProfileConfig::merge` 中设备/精度/并行/量化/引擎/压缩段整体取 overlay，算子清单与设备档案按名合并（不整表冲掉）【src/profile.rs:780-795】【src/device/registry.rs:231】。

**【事实】** 档案清单在 `ProfileConfig` 上分五组：`archive`（设备画像）、`frameworks`（栈编译/绑定）、`drivers`（驱动原语/库绑定）、`firmwares`（版本/健康/实测）、`kernels`（内核实现与族/后端/策略绑定），外加 `compress` 编解码段【src/profile.rs:759-776】。

**【源码未明确体现】** 除基准轮次环境变量外，运行期环境变量覆写业务画像的通道；CLI 也不读环境配置（见 `src/cli/` 仅解析 argv）。

### 5.3 配置与代码的解耦程度

**【事实】** 解耦措施：

- 配置全部为 typed 具体 struct（`EngineConfig`/`PrecisionConfig`/`OperatorConfig` 等），不是松散键值表；编译期字段齐备，启动期校验不变量【src/profile.rs:3-12】。
- 装载原语（文件读入、取值导航、`Value → T` 转换）收拢在 `std::toml`，装配层只写「表 → typed 结构」闭包【src/std/toml.rs:1-4】。
- 归属与能力画像以设备档案为唯一事实源，代码只固定编译门控与装配路径；厂商/栈名不进代码枚举【src/device/mod.rs:1-4】【src/device/framework.rs:20-27】。
- 档案路径不按同目录推导，由清单 metadata 显式声明【src/profile.rs:775-777】【Cargo.toml:66-71】。

**【推断】** 运行时动态更新：`archive_paths` 用 `OnceLock` 只读缓存，`ProfileConfig` 在装配时一次性 `resolve()`，未见热重载 / 文件监听 / 配置变更回调机制；当前配置生命周期等同于进程装配期。

### 5.4 配置驱动能力

**【事实】** 无需改代码即可由配置变更的行为：

| 行为面 | 配置项 | 锚点 |
| --- | --- | --- |
| 活动设备 / 框架 | `active.device` / `active.framework`，未注册栈回退设备兜底适配 | src/profile.rs:971-984；src/device/framework.rs:565-584 |
| 精度 | compute / storage / kv_cache 分别指定 | src/profile.rs:110-126 |
| 并行 | 数据 / 张量 / 流水三维 rank/world | src/profile.rs:161-183 |
| 量化 | 方案族 + group_size，与存储精度同族校验 | src/profile.rs:222-258 |
| 引擎预算 | 批大小 / 序列长 / 块大小 / 显存利用率 / token 预算 | src/profile.rs:48-73 |
| 算子偏好 | 偏好设备/精度/布局、策略链、分块/线程/ISA、资格能力、回退链、启用开关 | src/profile.rs:402-433；src/strategy.rs:95-104 |
| 选核资格 | dtype / layout / 形状下界 / 必备能力标志过滤 | src/strategy.rs:38-91 |
| 对拍容差 | 按精度登记容差，未登记回分级基线 | src/profile.rs:303-359 |
| 基准档 | 形状 / 填充值 / 采样口径 / 估算工作量与字节 | src/profile.rs:364-376 |
| 栈/驱动/固件/内核登记 | feature 名、平台约束、链接模式、从属依赖、驱动绑定、内核族/后端/策略 | src/device/registry.rs:349-421,723-814,955-1174 |

**【推断】** 仍需改代码才能扩展的行为：新增算子族（`OpKind` 封闭变体）、新增层族（`LayerKind` 稳定变体）、新增精度（`DType` 变体 + codec）、新增集合通信语义；这些是编译期结构轴，不走纯配置。

---

## 六、设计模式全量盘点

> 评级口径：「合理」= 选型与职责边界匹配；「可商榷」= 能用但存在更紧的替代；「过度设计」= 抽象收益小于样板成本。仅依据源码证据评价。

### 6.1 注册表 / 插件模式（创建型 + 结构型）

- **锚点**：`Dispatcher`【src/registry.rs:86-92】、`FrameworkRegistry`【src/device/framework.rs:509-514】、`LayerRegistry`【src/nn/contract.rs:85-87】、`FormatDescriptor`/`REGISTRY`【src/weight/mod.rs:93-136】。
- **实现方式**：进程内 `Vec`/`HashMap` 持有 `Arc<dyn …>` 或描述符；按键（`OpKey`/设备/`LayerKind`/`FormatKind`）查询；新增实现经 `register`/`bind_named`/`register_config` 入列。
- **设计意图**：上层只面向端口，后端/格式/层以插件身份挂载，核心匹配臂不为每种实现分支。
- **合理性评价**：合理。四处注册表职责不同（内核选核、平台装配、层工厂、格式探测），未强行抽象成单一通用注册表；`Dispatcher` 双轨（族路径 + 按名路径）用泛型 `CandidateTable` 复用样板【src/registry.rs:31-56】。

### 6.2 适配器模式（结构型）

- **锚点**：`FrameworkAdapter`【src/device/framework.rs:125-136】、`WeightCodec`【src/format/mod.rs:41-51】、`Communicator`【src/contract.rs:58-80】、`Stream`【src/context.rs:13-17】、`Tokenizer`【src/engine/tokenizer.rs:5-11】、`CheckpointIo`【src/train/checkpoint.rs:39】、`TileLowering`【src/tile/dsl.rs:103】、`MemoryBlock`【src/storage.rs:31-37】。
- **实现方式**：中立 trait 定义目标接口，具体库/设备/格式实现该接口后注册或注入。
- **设计意图**：隔离厂商/格式差异，上层依赖稳定端口。
- **合理性评价**：合理；端口方法均为该适配域必需操作，未见为单一实现预留的空方法（除 `Platform` 后三端口按落地情况返回 `None`，属显式预留）。

### 6.3 策略模式（行为型）

- **锚点**：`KernelStrategy` 档位 + `KernelPolicy::strategy_chain()`【src/strategy.rs:15-24,121-127】；`SchedulePolicy`【src/engine/scheduler.rs:14-21】；`Optimizer`（SGD/AdamW）【src/train/optimizer.rs:25-40】；`Sampler`（Greedy/TopP）【src/engine/sampler.rs:37-59】。
- **实现方式**：策略为封闭枚举或 trait 实现；选核按策略链位次排序，调度按策略排序 admitted 顺序，优化器/采样器经 trait 对象替换。
- **设计意图**：择优/调度/更新/抽取算法可替换，与上下文数据分离。
- **合理性评价**：合理。`KernelStrategy` 是档位标签而非算法本身（算法在内核），符合「策略链排序 + 内核执行」的分工；资格谓词 `KernelEligibility` 独立于策略链，避免条件散落。

### 6.4 访问者模式（行为型）

- **锚点**：`NodeVisitor`【src/graph.rs:154】、`Graph::accept`/`accept_mut`【src/graph.rs:95-103】、`VisitorPass`【src/graph.rs:175】、`KindCount`【src/graph.rs:197】、`DeadBranchElimination`【src/graph.rs:237】。
- **实现方式**：图节点遍历接受访问者；统计/消除等横向能力以 visitor 叠加，不改节点结构。
- **设计意图**：把图遍历算法与图结构解耦。
- **合理性评价**：合理；当前内置 visitor 仅计数与死分支消除，访问者接口规模与现有用例匹配。

### 6.5 组合模式（结构型）

- **锚点**：`Module::children`/`collect`/`load` 递归【src/prof/module.rs:27-76】、`ModuleTree`【src/prof/module.rs:94-139】、`Sequential`【src/nn/layers.rs:392】、`Residual`【src/nn/layers.rs:463】、`LayerSpec.children`【src/nn/spec.rs:60】。
- **实现方式**：叶子与容器统一实现 `Module`/`Layer` 端口；state dict 按 `parent.child.param` 点分路径递归收集/回填。
- **设计意图**：任意模型拓扑可嵌套组装，参数树统一遍历。
- **合理性评价**：合理；`Module` 默认实现承担递归，叶子层只覆写参数/子节点访问器，样板收敛。

### 6.6 桥接模式（结构型）

- **锚点**：`Backend` 关联类型 + `BackendTensorLike`【src/tensor.rs:154-177】；擦除 `TensorView` 与单态 `TypedTensor`/`BackendTensor` 双轨【src/tensor.rs:17,206,243】；`KernelOp<B,E>` ↔ `Operator` 分工【src/prof/operator.rs:222-233】。
- **实现方式**：抽象（视图/端口）与实现（后端张量/内核）沿两个维度独立变化，装配边界做类型转换。
- **设计意图**：后端品牌与元素精度正交扩展，注册表保持对象安全。
- **合理性评价**：合理；桥接边界集中在装配桥，泛型核心不进 vtable。

### 6.7 门面模式（结构型）

- **锚点**：`DevicePipeline`【src/pipeline.rs:139-190】、`Engine`【src/engine/mod.rs:33-189】、`assemble_dispatcher`【src/pipeline.rs:43】、`ProfileConfig::load_shipped`【src/profile.rs:965-967】。
- **实现方式**：对外提供少数粗粒度入口，内部聚合调度器/KV/流水线/采样/上下文/注册表。
- **设计意图**：屏蔽子系统装配细节，调用方经门面接线。
- **合理性评价**：合理；但 `Engine::step` 前向仍是占位（见 8.3），门面当前主要聚合骨架组件。

### 6.8 规格模式（行为型）

- **锚点**：`KernelEligibility`【src/strategy.rs:38-91】、`TensorSpec::matches`【src/profile.rs:274,293】、`ParamSpec::validate`【src/nn/spec.rs:21-41】、`LayerSpec::validate`【src/nn/spec.rs:67-104】、`ToleranceSpec`【src/profile.rs:316-359】。
- **实现方式**：纯数据谓词/规格对象做资格与不变量判定，返回首个不满足维度或错误。
- **设计意图**：把「能否处理 / 是否一致」的规则从内核与装配代码中抽出，可独立测试。
- **合理性评价**：合理；`explain()` 返回约束维度标签，便于派发错误定位【src/strategy.rs:57-90】。

### 6.9 工厂模式（创建型）

- **锚点**：`LayerFactory`【src/nn/contract.rs:69-81】、`builtin_registry`【src/nn/layers.rs:557-575】、`FormatDescriptor` 静态表【src/weight/mod.rs:93-136】、`reference_factory`【src/reference.rs:1549-1575】。
- **实现方式**：工厂按蓝图 + 参数集 + 子层构造层实例；格式族以描述符表登记探测/扩展名/档位；参考内核按档案条目经工厂函数产出。
- **设计意图**：层实例化与具体层结构解耦，注册表按族名派发。
- **合理性评价**：合理；工厂签名收 `&ParameterSet` 与 `Vec<Box<dyn Layer>>`，权重查找不在工厂内重复【src/nn/contract.rs:73-80】。

### 6.10 空对象 / 参考回退（行为型）

- **锚点**：`register_reference` 登记主机参考内核为各族回退【src/reference.rs:1622-1644】；`Kernel::strategy()` 默认 `Reference`【src/contract.rs:127-129】；`Platform` 未落地端口返回 `None`【src/device/framework.rs:118-130】；`Context::new` 适配留空、能力返回 `None`【src/context.rs:133-135,187】。
- **实现方式**：无合格后端时由参考 oracle 兜底；可选端口以 `None` 表达未落地，不制造假实现。
- **设计意图**：保证同输入可复算对拍；未落地能力显式缺席而非静默通过。
- **合理性评价**：合理；参考档定位为策略链末位基准，不冒充高性能路径。

### 6.11 模式盘点小结

**【事实】** 仓内未见：观察者订阅链、责任链的独立处理器对象（回退链在注册表内递归降级，属数据驱动链【src/registry.rs:274-278】）、解释器模式（`TileStmt` 是 IR 而非运行时解释器实现）、原型克隆模式（未见 `clone` 作为创建手段的专门抽象）。

**【推断】** 整体模式使用克制：端口 trait + 注册表 + 规格谓词为主干，未出现为复用而引入的多余抽象层；样板重复主要被泛型 `CandidateTable`、默认递归实现、代码生成宏三类手段消除。

---

## 七、核心链路全流程深度拆解

> 选取三条主链路：① 画像装配 → 注册表选核 → 单算子执行；② 图 VM 指令执行；③ 反向自动微分 → 优化步 → 检查点。链路中标注为占位的环节如实标出。

### 7.1 链路一：画像装配 → 注册表选核 → 单算子执行

**【事实】** 入口签名与下游依赖：

- `ProfileConfig::load_shipped() -> Result<Self>`【src/profile.rs:965-967】：无入参；内部调 `load_device_file(archive_paths())`。
- `Context::from_profile(profile: &ProfileConfig) -> Self`【src/context.rs:164-171】：读取活动设备/框架，取 `profile.active_adapter()` 构造上下文。
- `assemble_dispatcher(profile: &ProfileConfig) -> Dispatcher`【src/pipeline.rs:43】。
- `Dispatcher::from_profile(profile: &ProfileConfig) -> Dispatcher`【src/registry.rs:100-104】；`register_reference(&mut Dispatcher, DeviceId)`【src/reference.rs:1622】。
- `DevicePipeline::new<R: KernelRegistry + 'static>(registry: R, parallel: ParallelConfig) -> Self`【src/pipeline.rs:147】；`pipeline.bind(graph, context)`【src/pipeline.rs:155】；`pipeline.forward(inputs, comm)`【src/pipeline.rs:176-190】。
- `run_one<R: KernelRegistry + ?Sized>(ctx, registry, op, inputs, label) -> Result<TensorView>`【src/pipeline.rs:124-130】。

**【事实】** 逐环节语义：

1. **档案装载**：`load_device_file` 读设备/算子/画像/覆写四张表，文件缺失回退空表；`apply_profile_layer` 叠加画像层与覆写层；`resolve()` 跑各段 `validate()` 与跨段一致性核对【src/profile.rs:898-962,798-818】。
2. **上下文装配**：`Context::from_profile` 把活动设备标识、框架标签、可选适配装进 `Context`；能力画像默认 `None`，无适配时回退中性上下文【src/context.rs:164-171,187】。
3. **注册表装配**：`Dispatcher::from_profile` 把画像中的算子配置按族/按名入表；`register_reference` 读取随仓 `registry.toml` 内核档案，经 `register_kernels` + `reference_factory` 把主机参考内核登记为各族候选/回退【src/reference.rs:1622-1644,1581-1615】。
4. **选核**：族路径 `run`【src/registry.rs:323】先 `input_dtype` 取精度，`kind_candidates`【src/registry.rs:167】按 `OpKey` 取精确键候选并按策略链 `ordered`【src/registry.rs:446】排序，产出 `(exact, fallback)`；`exact` 非空交 `run_any`【src/registry.rs:377】依次顺延、首个成功返回，否则末位回退内核 `forward`。按名路径 `run_named`【src/registry.rs:293】经 `prepare_name`【src/registry.rs:236】做启用校验与偏好覆盖，`eligible_named`【src/registry.rs:345】过滤资格后 `ordered` 排序；无合格候选时 `resolve_name`【src/registry.rs:255】走按名回退与配置 `fallback` 链逐级降级。
5. **执行**：内核 `forward(ctx, inputs)` 经 `ExecutionContext` 取设备/能力，返回 `Vec<TensorView>`；便捷入口 `run_one` 取单结果，缺失/多结果归 `InvalidState`【src/pipeline.rs:52-61】【src/contract.rs:98-103】。

**【推断】** 设计考量：装配期一次性把画像与参考内核入表，运行时只做查询与顺延；画像配置与具体内核解耦，新增内核不改选核主流程。

**【潜在问题】** 当前合格候选主要为主机参考档，策略链位次/代价排序在单一候选下不产生实际分流效果；真实后端内核未接入，选核正确性尚未经双候选对拍检验；`run_one` 对多结果算子（如 split）只能取首结果并报错，语义受限。

### 7.2 链路二：计算图 → Executable → VM 指令执行

**【事实】** 结构与签名：

- `Graph { nodes: Vec<Node>, edges: Vec<Edge> }`【src/graph.rs:39-42】；`Node { id, kind, inputs, outputs, attrs }`【src/graph.rs:29-36】。
- `Pass`【src/graph.rs:112】、`PassPipeline::apply`【src/graph.rs:118-137】；`NodeVisitor`【src/graph.rs:154】。
- `VMInstruction`：`Call { kernel: usize, inputs: Vec<usize>, outputs: Vec<usize> }` / `Ret(Vec<usize>)` / `Goto(usize)` / `If { cond: usize, label: usize }`【src/graph.rs:269-282】。
- `Executable { kernels: Vec<Arc<dyn ExecutableKernel>>, code: Vec<VMInstruction>, constants: HashMap<String, TensorView> }`【src/graph.rs:286-290】；`Executable::new(kernels, code)`，另提供 `code()`/`constants()` 访问器【src/graph.rs:295-309】。
- `VMExecutor { context: Box<dyn ExecutionContext>, frame: Vec<Option<TensorView>> }`【src/graph.rs:313-316】；`VMExecutor::new(context)`【src/graph.rs:319-324】；`run(&mut self, exec: &Executable, inputs: &[TensorView]) -> Result<Vec<TensorView>>`【src/graph.rs:331】。

**【事实】** `run` 逐指令语义（src/graph.rs:331-386）：

1. 入参先映射为 `Some(TensorView)` 写入寄存器帧 `frame`，初始化程序计数器 `pc`【src/graph.rs:332-333】；
2. 逐条匹配 `exec.code()`：
   - `Call`：按 `inputs` 寄存器号从 `frame` 取参数（缺失归 `InvalidState`），调 `exec.kernels[*kernel].forward(ctx, &args)?`，结果按 `outputs` 寄存器号经 `ensure_slot` 写回 `frame`【src/graph.rs:338-357】；
   - `Ret(slots)`：把指定寄存器作为最终输出收集（缺失归 `InvalidState`），随后 `break` 结束执行【src/graph.rs:358-370】；
   - `Goto(label)`：`pc = label`，`continue`【src/graph.rs:371-374】；
   - `If { cond, label }`：`cond` 寄存器非空则跳 `label`【src/graph.rs:375-381】；
3. 未命中 `Ret` 则循环走到指令流末尾，返回已收集的 `outputs`。

**【事实】** 占位证据：`Graph → Executable` 的指令发射在注释中标 P2；`Executable::new` 供装配层与测试回路直接绑定已选内核，图节点到指令的 lowering 不在仓内实现【src/graph.rs:293-295】。

**【推断】** 设计考量：`frame` 是 `Vec<Option<TensorView>>` 寄存器文件，指令槽位即寄存器号；指令流与内核句柄表分离，便于替换后端执行器；Pass 流水线与访问者在 lowering 之前先定型图优化扩展点。

**【潜在问题】** `Goto`/`If` 仅骨架控制流，无标号表边界校验；`frame` 以寄存器号索引，槽位与指令的一致性在 lowering 未落地前无法被编译器保证；`Call` 内 `exec.kernels[*kernel]` 下标未做越界防御（依赖 lowering 产出合法句柄索引）；`If` 的条件判定只看寄存器是否 `Some`，未定义数值真假。

### 7.3 链路三：反向自动微分 → 优化步 → 检查点

**【事实】** 结构与签名：

- `GradEdge { node: usize, slot: usize }`（指向某节点的第 `slot` 个输出）【src/train/autodiff.rs:24-27】；`GradNode { func: Box<dyn GradFn>, inputs: Vec<GradEdge>, saved: Vec<TensorView>, leaf_param: Option<String> }`，节点下标即图身份【src/train/autodiff.rs:30-36】；`GradGraph { nodes: Vec<GradNode>, roots: Vec<GradEdge> }`【src/train/autodiff.rs:40-43】。`GradFn` 即 `Adjoint` 的图侧别名【src/train/autodiff.rs:20】【src/prof/operator.rs:220】。
- `record(func, inputs, saved) -> usize`、`record_leaf(param_name) -> usize`、`set_root(edge)`、`backward(root_grad, params, ctx, registry)`、`node_count`【src/train/autodiff.rs:47-143】；私有 `AccumulateGrad` 实现 `GradFn`；自由函数 `add_views`/`accumulate`【src/train/autodiff.rs:142-188】。
- `Optimizer::step(params, ctx, registry) -> Result<()>`【src/train/optimizer.rs:26-31】；`zero_grad` 默认 `zero_grad_all`【src/train/optimizer.rs:33-37】；`Sgd`/`AdamW` 为内置实现【src/train/optimizer.rs:119,250】。
- `Checkpoint::new(step)`、`insert_param`、`set_metadata`；`CheckpointIo`【src/train/checkpoint.rs:12-39】。

**【事实】** 逐环节语义：

1. **记录**：普通算子节点 `record` 存伴随函数 `func`、入边 `inputs`、前向保存量 `saved`，返回节点 id；叶子参数节点 `record_leaf` 绑定参数名并挂 `AccumulateGrad`；`set_root` 把输出边登记为根【src/train/autodiff.rs:47-79】。
2. **反向**：`backward(root_grad, params, ctx, registry)` 用 `grads: HashMap<usize, Vec<Vec<TensorView>>>` 按节点号 + 输出槽位收集上游梯度；根边与 `root_grad` 逐槽播种；节点按记录序逆序遍历，每节点各槽位多路径梯度先经 `accumulate`（内部 `add_views` 走注册表 `Add` 内核）累加；`leaf_param` 节点把梯度并入对应参数已有梯度（无则直接写入）；其余节点调 `func.apply(grad_out, saved)` 回算各输入梯度，沿入边推回上游节点【src/train/autodiff.rs:83-138,155-188】。
3. **优化步**：`Optimizer::step` 收 `&mut ParameterSet`、上下文、注册表；内置 SGD/AdamW 经注册表 `Scale` 等算子做参数更新，状态缓冲按参数名留存【src/train/optimizer.rs:26-72,119,250】。
4. **快照**：`Checkpoint` 聚合参数视图与元数据，持久化/恢复走 `CheckpointIo` 适配点【src/train/checkpoint.rs:12-39】。

**【事实】** 占位证据：逐元素张量运算下沉到注册内核；优化器只持状态生命周期与偏差校正，不直接写设备内存【src/train/optimizer.rs:7-8】。

**【潜在问题】** 反向次序依赖节点记录序逆序，未见显式环检测或重复边合并；梯度累加由 `add_views` 做形状/精度对账，形状不一致返回 `shape_mismatch`，但仓内未展开异构广播路径；优化器状态以主机视图初始化，设备侧状态迁移通道未落地。

---

## 八、整体设计评价与优化建议（强化版）

### 8.1 架构综合评分（10 分制）

> 评分基于本次快照的「契约完备度 + 已落地实现 + 测试证据」，区分骨架设计潜力与可运行成熟度；分数为基于代码证据的工程判断，非外部基准对比。

| 维度 | 得分 | 评分依据（锚点） |
| --- | --- | --- |
| 可维护性 | **8.5** | 单向分层与模块注释清晰【src/lib.rs:3-28】；配置 typed、名表单事实源【src/profile.rs:3-12】【src/std/name.rs:19-44】；测试经 `rstest!` 集中登记【src/test.rs:23-36】。扣分：跨多文件的骨架面较大，部分 P2 占位与真实实现混排；档案五张表的字段一致性靠校验测试兜底。 |
| 可扩展性 | **8.7** | 端口 + 四处注册表支撑后端/内核/层/格式扩展【src/contract.rs:154-195】【src/device/framework.rs:548】【src/nn/contract.rs:85-87】【src/weight/mod.rs:103-136】。扣分：稳定轴枚举（`OpKind`/`LayerKind`/`DType`/`DeviceKind`）新增变体必须改代码与名表。 |
| 可测试性 | **7.5** | 主机参考 oracle + 对拍报告 `compare`/`allclose`【src/reference.rs:1712-1722】；testkit 十六层 harness【testkit/src/lib.rs:30-45】。扣分：内置后端为 `#[cfg(test)]` 桩，e2e 链路薄，真实内核/设备路径尚无测试覆盖（本次静态审计未运行测试套件）。 |
| 性能 | **6.0** | 泛型单态轨 + `PhantomData` 零尺寸标记预留零成本抽象【src/tensor.rs:206-246】；`Arc<Storage>` 视图共享避免拷贝【src/tensor.rs:17-26】。扣分：设备句柄/内存池/执行器多为占位【src/storage.rs:129-130】【src/context.rs:62】；当前唯一执行内核是 CPU 参考档，无真实后端性能数据。 |
| **总得分** | **7.7** | 骨架契约质量高于可运行成熟度；性能分受阶段所限，不等同后端接入后的终局水平。 |

### 8.2 核心设计亮点

**亮点 1：擦除端口与单态泛型双轨分离，装配边界做类型转换**

- 证据：运行时注册表只吃 `TensorView` 擦除视图与 `&dyn Kernel`【src/contract.rs:88-135】；编译期单态轨 `KernelOp<B,E>`/`Forward<B,E>`/`LayerCore<B,E>` 不进 vtable【src/prof/operator.rs:227-233】【src/nn/contract.rs:58-66】；`Backend` 以关联类型把后端缓冲与张量绑死【src/tensor.rs:169-177】。
- 价值：跨后端集合可对象安全装入同构注册表，同时保留后端/精度的编译期类型检查；避免「全 dyn 丢类型」与「全泛型无法入注册表」两种极端。

**亮点 2：配置画像全 typed + 白名单校验 + 策略链表驱动，五张档案正交分工**

- 证据：`Config` trait 统一 `validate`【src/profile.rs:40-42】；档案键白名单拒绝未知键【src/profile.rs:839-859】；选核资格 `KernelEligibility` 与策略链 `KernelPolicy` 纯数据判定【src/strategy.rs:38-127】；画像驱动设备/精度/并行/量化/算子偏好；设备/栈/驱动/固件/内核五张档案按轴拆分【src/device/registry.rs:102,385,737,965,1143】。
- 价值：错误在装配期收敛为 `FrameError`，选核规则可独立测试；新增算子/设备主要补配置条目，不动匹配臂；档案正交使编译门控、运行归属、探测上报各自可对账。

**亮点 3：参考实现作为数值 oracle 与回退兜底，对拍闭环内聚**

- 证据：`register_reference` 经内核档案装配主机参考内核为末位回退【src/reference.rs:1622-1644】；`compare`/`allclose` 产出 `CompareReport`/`Mismatch`，结构对账先行再逐元素容差核对【src/reference.rs:1663-1722】；容差按精度分级登记【src/profile.rs:303-359】。
- 价值：任何后端接入后都可与同输入主机参考档对拍，保证数值正确性基线；参考档同时是无后端时的可运行兜底。

### 8.3 核心设计缺陷（按严重程度排序）

**D1｜执行链路占位比例高，契约未经真实后端检验（严重）**

- 根因：骨架期优先定型端口与画像，设备/内核实现后置。
- 证据：`native_handle` 返回零句柄并标注 P2【src/device/framework.rs:115-124】；`Foreign` 设备存储为不透明占位【src/storage.rs:129-130】；`Engine::step` 前向与 logits 采样为占位【src/engine/mod.rs:167-169】；图 lowering 标注 P2【src/graph.rs:293-295】；内存池容量占位 `usize::MAX / 4`【src/context.rs:62】。
- 负面影响：端口在真实资源句柄、并发队列、设备内存边界上的约束是否足够，尚未被验证；骨架通过不代表后端可落地。
- 触发场景：接入首个真实后端栈时，可能发现端口缺少同步/事件/流排序等必要方法，需回头改 trait 签名。

**D2｜封闭稳定轴枚举扩展需改代码，开放标签与封闭变体一致性靠人工（中）**

- 根因：`OpKind`/`LayerKind`/`DType`/`DeviceKind`/`KernelStrategy` 为封闭枚举，名表由 `name_enum!`/`open_enum!` 登记；`Vendor`/`Framework` 为开放字符串【src/prof/operator.rs:16-49】【src/nn/kind.rs:8-17】【src/dtype/dtype.rs:9-65】【src/device/device.rs:11-23,56-62】【src/strategy.rs:15-31】。
- 负面影响：新增稳定变体要同步改枚举、`ALL`/名表、注册表与测试；开放标签错拼不会被编译期拒绝，只能在装配/对拍时暴露。
- 触发场景：新增一种量化精度或一个稳定层族，遗漏名表映射会导致 `from_name` 回退 `Custom` 或报错。

**D3｜配置一次性 resolve，无运行时更新与覆写出口（中）**

- 根因：档案路径 `OnceLock` 只读缓存，画像装配期一次性校验；未见环境变量覆写业务画像的通道【src/meta.rs:141-143】【src/profile.rs:798-818】。
- 负面影响：无法在不重启进程时切换设备/精度/算子偏好；CLI 仅检视命令，未暴露配置覆写。
- 触发场景：多设备 A/B 对比、运行时降级到参考档等需求需改代码重启。

**D4｜单态轨转换助手不完整，无内置后端实现（中）**

- 根因：`TypedTensor`/`BackendTensor` 与擦除 `TensorView` 之间仅 `new`/`view`/`into_view` 少量出口【src/tensor.rs:206-260】；`KernelOp`/`Forward`/`LayerCore` 在仓内无内置后端实现。
- 负面影响：单态轨的类型安全收益当前无法被端到端利用；装配桥需要手写视图转换。
- 触发场景：实现第一个后端内核时，需补齐类型化张量 ↔ 擦除视图的成套转换与形状/精度断言。

**D5｜并发与通信抽象无实现，边界待检验（轻）**

- 根因：`Communicator`/`Stream`/`DeviceProbe`/`NativeDriver`/`FirmwareReport` 为端口，仓内仅主机 CPU 参考实现与配置占位实现【src/contract.rs:58-80】【src/context.rs:13-17】【src/device/framework.rs:118-130】。
- 负面影响：并行维度配置（data/tensor/pipeline）当前只做 rank 范围校验，不参与真实通信【src/profile.rs:171-183】。

**D6｜VM 指令流缺静态校验，运行期下标依赖 lowering 合法性（轻）**

- 根因：lowering 未落地，`Call` 内核句柄下标、寄存器槽位、`Goto/If` 标号均无装配期校验【src/graph.rs:338-381】。
- 负面影响：一旦 lowering 产出越界索引，错误只能在执行期暴露；`If` 条件仅判空，无数值真假语义。

### 8.4 SOLID 原则逐条审计

| 原则 | 评级 | 代码例证 |
| --- | --- | --- |
| 单一职责 SRP | **良好** | `strategy` 只存纯数据/纯判定【src/strategy.rs:1-5】；`profile` 不持运行时视图【src/profile.rs:11-12】；`contract` 只定义接缝【src/contract.rs:1-8】。可商榷点：`Module` 同时管理参数树、子模块树与 state dict 递归收集/回填【src/prof/module.rs:13-82】，属组合内聚，未越界到计算。 |
| 开闭原则 OCP | **良好** | 新增内核/层/格式/设备走实现端口 + 登记注册表，不改既有匹配臂【src/registry.rs:106-138】【src/nn/contract.rs:83-87】【src/format/mod.rs:54-66】。缺口：封闭枚举变体扩展需改代码（D2）。 |
| 里氏替换 LSP | **优秀** | 所有 dyn 端口实现可互换；blanket impl 把 `Operator` 转发到 `ExecutableKernel`，不改变前向语义【src/contract.rs:139-147】；未见实现覆写基类默认行为造成契约破坏的证据。 |
| 接口隔离 ISP | **优秀** | `FrameworkAdapter` 4 方法、`Operator` 5 方法、`Platform` 后三端口可选返回 `None`【src/device/framework.rs:125-157】；未出现胖接口强迫实现方做空方法。 |
| 依赖倒置 DIP | **优秀** | `pipeline`/`graph`/`train`/`nn` 依赖 `contract` 端口（`KernelRegistry`/`ExecutionContext`），具体 `Dispatcher`/`Context` 为装配期注入【src/pipeline.rs:139-155】【src/graph.rs:313-316】【src/train/optimizer.rs:26-31】；上层不反向依赖注册表具体结构。 |

### 8.5 分级重构方案

#### P0 高优先级（改动小、收益大）

**P0-1 内存池与设备占位常量改为配置驱动**

- 现状：`MemoryPool::PLACEHOLDER_CAP = usize::MAX / 4`【src/context.rs:62】。
- 改造：把容量上界从 `EngineConfig`（显存利用率 / 块大小）派生，装配期经 `with_capacity` 传入；去掉魔数。
- 替代方案对比：
  - 方案 A（采用）：配置驱动上界。优点：与现有画像体系一致，可测试；成本：补一段字段映射。
  - 方案 B：保持占位但标注 `P2` 并在 `health` 自检中拒绝进入真实执行。优点：改动极小；成本：只是延缓问题，不解决。

**P0-2 统一选核失败的错误定位标签**

- 现状：`run_one` 与优化器经 `label` 传错定位，但各入口标签格式不统一【src/pipeline.rs:52-61】【src/train/optimizer.rs:71】。
- 改造：抽一个 `OpLabel` 辅助构造「族/名/槽位」错误串，避免散落字符串拼接。示意：

```rust
// src/contract.rs 或新增 src/std/label.rs
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpLabel {
    pub kind: OpKind,
    pub name: Option<Box<str>>,
}

impl OpLabel {
    pub fn named(kind: OpKind, name: impl Into<Box<str>>) -> Self {
        Self { kind, name: Some(name.into()) }
    }
    pub fn kind_only(kind: OpKind) -> Self { Self { kind, name: None } }
}

impl fmt::Display for OpLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.name {
            Some(n) => write!(f, "{}:{}", self.kind.as_str(), n),
            None => write!(f, "{}", self.kind.as_str()),
        }
    }
}
```

`run_one` 与优化器入口把现有的 `label: &str` 形参换成 `OpLabel`，`FrameError::Dispatch { op: label.to_string(), .. }` 统一从该类型派生。
- 替代方案对比：
  - 方案 A（采用）：轻量标签助手函数。优点：改动局部；成本：有限。
  - 方案 B：错误类型内嵌算子键与候选上下文。优点：定位信息更全；成本：要扩 `FrameError` 变体，影响面更大，留 P1。

**P0-3 VM 指令装配期基础校验**

- 现状：`Executable::new` 不校验内核句柄下标与寄存器槽位【src/graph.rs:295-301】。
- 改造：在 `Executable::new` 内对每条 `Call` 的 `kernel` 下标、`inputs/outputs` 槽位集合做一次边界对账，非法即返回 `InvalidState`；`Goto/If` 标号先记入标号表再校验闭合。
- 替代方案对比：
  - 方案 A（采用）：装配期校验。优点：错误提前到编译产物构造时；成本：一段遍历。
  - 方案 B：执行期遇越界再报错。优点：实现快；成本：错误暴露晚、定位难。

#### P1 中优先级（模块级重构）

**P1-1 贯通单态 ↔ 擦除转换层**

- 目标：为 `TypedTensor`/`BackendTensor` 补成套 `view`/`from_view` 与形状/精度断言；在装配桥把 `KernelOp<B,E>` 包成 `Operator` 入注册表。
- 重构后接口方向：

```text
Backend::Tensor<E> ──into_view──▶ TensorView（擦除，入注册表）
TensorView         ──view::<E>──▶ TypedTensor<R,E>（编译期秩/精度）
KernelOp<B,E>      ──wrap──────▶ Arc<dyn Operator>
```

- 替代方案对比：
  - 方案 A（采用）：保留双轨，在装配桥转换。优点：不丢泛型安全；成本：转换层需写齐断言。
  - 方案 B：放弃单态轨，全量 dyn。优点：样板最少；成本：丢失编译期秩/精度检查，与既有设计意图相悖。

**P1-2 完成图 lowering 与指令校验**

- 目标：实现 `Graph → Executable`：拓扑排序生成 `Call/Ret` 指令，校验内核句柄索引、槽位存在性、标号闭合；`Goto/If` 接标号表。可复用 `Graph::topo_order`【src/graph.rs:85-87】。
- 替代方案对比：
  - 方案 A（采用）：静态 lowering + 装配期校验。优点：错误提前到编译/装配期；成本：需写 lowering 规则。
  - 方案 B：运行时解释图节点。优点：实现快；成本：每次执行重复遍历，性能与可优化性差。

**P1-3 接入一个真实后端栈做契约验证**

- 目标：以一条栈（CPU 已有参考档之上补一个正式 `FrameworkAdapter`，或按 `ports_for` 已接线的 metal-mps/cuda 分段走通）贯通 `Context → Dispatcher → Kernel → TensorView` 全链路，跑通 testkit e2e 对拍。
- 替代方案对比：
  - 方案 A（采用）：先补 CPU/参考档正式适配。优点：无第三方依赖即可验证端口；成本：性能收益有限。
  - 方案 B：直接接 GPU 栈。优点：贴近终局；成本：FFI/驱动/内存边界问题集中爆发，风险高。

#### P2 长期优化（架构级调整）

**P2-1 后端 feature 门控与档案接线收口**

- 路线：七条后端 feature 已挂 optional 依赖与 `dep:` 聚合【Cargo.toml:30-52】；逐步把 `device/driver.rs` 下各 cfg 分段从占位句柄推进到真实 FFI，未启用栈不进 `FrameworkRegistry`；档案 `framework.toml` 与 Cargo feature 对账测试防漂移。
- 风险：`cfg` 分支增多后需保证注册表在各 feature 组合下可编译；建议用 testkit 矩阵覆盖栈组合。

**P2-2 执行与通信异步化**

- 路线：`Stream` 从命令队列占位演进为异步提交/同步句柄；`Communicator` 接真实集合通信后端；调度器按 `SchedulePolicy` 做连续批与流水并行。
- 风险：跨线程句柄生命周期、内存回收顺序需在端口层定型；当前 `Send + Sync` 上界为此预留了空间。

**P2-3 配置可热更新与覆写链**

- 路线：画像分「启动期档案 / 运行期覆写」两层，覆写经 CLI 或 API 入口改 `Dispatcher` 偏好与活动设备；保留装配期基线做回滚。
- 风险：运行中切换内核/设备涉及在途请求与 KV 迁移，需先定义会话亲和与排空策略。

### 8.6 四维小结

- **可维护性**：分层、命名、配置与测试登记集中，维护成本受控；主要负担在骨架面广与五张档案字段一致性需测试兜底。
- **可扩展性**：端口与注册表体系到位，稳定枚举是唯一硬扩展边界。
- **可测试性**：对拍 oracle 与 harness 完备，但缺真实后端路径的端到端验证。
- **性能**：零成本抽象与视图共享方向正确，性能数据须待真实后端接入后再评估；当前不应对参考 CPU 档做性能结论。

> 审计结论：本仓是一份**契约先行、配置驱动、双轨类型设计克制得当**的推理/训练框架骨架。架构层面的端口划分、依赖方向、注册表与对拍闭环具备工业级雏形；主要差距不在设计选型，而在执行链路与真实后端尚未落地，以及随之而来的端口待检验与封闭枚举扩展边界问题。建议按 P0（占位常量/错误标签/VM 校验）→ P1（类型转换、lowering、单后端贯通）→ P2（feature 收口、异步通信、热更新）顺序闭环。

> 注（2026-12-02）：`src/prof/param_store.rs` 已更名为 `src/prof/store.rs`（类型 `ParamStore` 不变），上文路径已按新名对齐；其余结论与行号仍是审计时点证据，未改写。
