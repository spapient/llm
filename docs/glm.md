# `llm2` 源码架构与设计审计报告

> 审计对象：仓根 `/Users/fei/Documents/llm` 全部源码（主 crate `llm2` + workspace 成员 `testkit`、`xtask`）。
> 证据口径：本报告结论仅来自所提供源码与随仓档案（`.cargo/**/*.toml`）；未引用任何外部文档或框架官方说明。
> 标注约定：
> - **【事实】**：可在锚点代码中直接读到的结构、字段、签名与控制流。
> - **【推断】**：基于代码证据推导的设计意图；证据不足处显式标注「源码未明确体现」。
> - 锚点格式：`【文件相对路径:起始行-结束行】`；行号以当前仓快照为准。
> - 总体状态：源码自述为「框架骨架（skeleton）」，大量后端 FFI、设备句柄、真实内核执行在注释中标记为 P2 占位（见 `src/device/framework.rs:1-6`、`src/engine/mod.rs` 前向桩路径、`src/pipeline/reference/mod.rs:1-15`）。审计结论按「已落地契约 + 预留扩展点」两层分别评价。

---

## 一、项目全局概览（客观事实）

### 1.1 项目定位与核心功能

**【事实】** 清单自述：`Single-crate industrial-grade LLM inference/training framework skeleton: generic, config-driven, annotation-first`【Cargo.toml:6】。版本 0.1.0，MIT 许可【Cargo.toml:2-7】。

**【事实】** 源码按能力域覆盖以下功能面（均为契约/骨架形态）：

| 能力域 | 落地形态（源码事实） | 占位证据 |
| --- | --- | --- |
| 算子与模块契约 | 算子族枚举 `OpKind`、算子定义 `OpDef`、可执行内核 trait `KernelOp`、模块 trait `Module`/`Forward`、参数持有 `Parameter`/`ParameterSet`【src/prof/operator.rs:15-227】【src/prof/module.rs:12-87】【src/prof/parameter.rs:10-85】 | `KernelOp` 在当前仓无具体后端实现；测试桩后端仅出现在 `#[cfg(test)]`【src/tensor.rs:260-264】 |
| 设备与框架适配 | 设备身份 `DeviceId`/`DeviceKind`/`Vendor`/`IsaPreference`、框架 `Framework`、能力画像 `Capability`、适配 trait `FrameworkAdapter`、设备档案 `DeviceArchive`【src/device/device.rs:9-163】【src/device/framework.rs:25-121】【src/device/registry.rs:23-218】 | 原生句柄以 `usize` 占位保存【src/device/framework.rs:104-108】；真实库探测/FFI/句柄注册注释为 P2【src/device/framework.rs:1-6】 |
| 算子分派 | 擦除态 `Operator`/`Kernel`/`OpKey`/`KernelRegistry` trait 与 `Dispatcher` 注册表、资格过滤、策略选择、参考档回退内核【src/pipeline/dispatch/contract.rs:22-96】【src/pipeline/dispatch/registry.rs:36-462】 | 回退参考内核为纯 CPU 主机路径【src/pipeline/reference/mod.rs:1-15】 |
| 张量与存储 | 擦除视图 `TensorView`、后端抽象 `Backend`、编译期秩/精度包装 `TypedTensor`、后端标记包装 `BackendTensor`、存储块 `Storage`/`MemoryBlock`/`MmapBlock`【src/tensor.rs:17-251】【src/storage.rs:31-263】 | 设备侧不透明句柄 `Foreign { opaque: usize }` 占位【src/storage.rs:129-130】 |
| 图与执行 | 静态图 `Graph`、优化遍 trait `Pass`/`NodeVisitor`、指令枚举 `VMInstruction`、可执行产物 `Executable`、VM 执行器 `VMExecutor`【src/graph.rs:18-331】 | VM 寄存器帧路径走桩前向【testkit/src/e2e.rs:5】 |
| 推理引擎 | 请求状态 `Request`、调度器 `Scheduler`/`Batch`、分页 KV `PagedKvManager`、采样 `Sampler`/`GreedySampler`/`TopPSampler`、分词契约 `Tokenizer`【src/engine/request.rs:7-56】【src/engine/scheduler.rs:14-152】【src/engine/paged_kv.rs:13-148】【src/engine/sampler.rs:17-194】【src/engine/tokenizer.rs:5-11】 | `Engine::step` 的模型前向未接通真实后端（源码内为桩路径，见 7.2 节） |
| 权重与格式 | 权重包 `WeightBag`/`WeightEntry`、源读取 `Source`/`Reader`/`Loader`、分片清单 `ShardManifest`、Merkle 树、命名过滤/重映射、补丁；格式族 `FormatKind`（登记 5 族：L2m/Gguf/Torch/Numpy/SafeTensors）与 `WeightFormat` trait，`pickle`/`zip` 为 torch 格式内部只读辅助模块【src/weight/mod.rs:24-131,239,381】【src/weight/source.rs:12-117】【src/weight/manifest.rs:13-105】【src/weight/merkle.rs:21-123】【src/weight/naming.rs:12-136】【src/weight/patch.rs:31-180】【src/format/mod.rs:15-21,107】 | 二进制内核解码与设备侧装载属 P2【testkit/src/e2e.rs:5】 |
| 训练 | 自动微分图 `GradGraph`、伴随 trait `Adjoint`、优化器 trait `Optimizer` + `Sgd`/`AdamW`、检查点 `Checkpoint`/`CheckpointIo`【src/train/autodiff.rs:18-146】【src/train/optimizer.rs:33-397】【src/train/checkpoint.rs:12-43】 | 逐元素张量运算下沉到注册内核，优化器只持状态生命周期【src/train/optimizer.rs:7-8】 |
| tile 级 DSL | 分块描述 `TileDim`/`ScheduleAnnot`/`TileBinding`、语句 IR `TileStmt`、内核 trait `TileKernel`、lowering trait `TileLowering`、tile 原语 `TilePrimitive`【src/tile/desc.rs:11-68】【src/tile/dsl.rs:15-91】【src/tile/primitives.rs:13-50】 | lowering 产物尚未接 dispatch【src/tile/primitives.rs:31-35】 |
| 配置档案 | 画像 `ProfileConfig`、算子配置 `OperatorConfig`/`KernelPolicy`、引擎/精度/并行/量子子配置、TOML 解析与键白名单、schema 版本校验【src/config/mod.rs:41-218】【src/config/profile.rs:11-165】【src/config/operator.rs:14-355】【src/config/loader.rs:57-229】【src/config/meta.rs:10-33】 | 见第五章 |
| 测试/门禁工具链 | `testkit`：夹具、属性/模糊/e2e/基准/确定性基准/覆盖层、门禁配置与基线裁决；`xtask`：阶段选择、dry-run、命令派发【testkit/src/lib.rs:1-37】【xtask/main.rs:17-19】【xtask/stage.rs:9-27】【xtask/runner.rs:18-241】 | 真实 libfuzzer/覆盖率反馈、设备内核执行、权重装载属 P2【testkit/src/lib.rs:22-23】 |

**【推断】** 项目意图构建一个「配置驱动、泛型内核核心、擦除态装配边界、多后端可插拔」的 LLM 推理/训练框架；当前仓内落地的是类型体系、契约 trait、档案校验与主机参考回退链路，设备真实执行层尚未实现。该推断由各模块注释的分层口径与 P2 标注共同支撑。

### 1.2 技术栈与依赖

**【事实】**

- 语言/工具链：Rust，edition 2021，`rust-version = "1.100"`【Cargo.toml:4-5】。
- 唯一运行时第三方依赖：`toml = 1.2`，`default-features = false`，启用 `std/parse/serde`；注释明确 serde 仅暴露 `Value/Table`，不使用 derive【Cargo.toml:9-13】。
- workspace：成员 `xtask`、`testkit`，resolver 2【Cargo.toml:34-36】；`testkit` 单向路径依赖 `llm2` + `toml`【testkit/Cargo.toml:12-14】；`xtask` 路径依赖 `llm2` + `testkit`【xtask/Cargo.toml:12-14】。
- 编译特性门控：`default = []`；`metal / cuda / opencl / sycl / vulkan / rocm` 六个空 feature（当前不挂 optional 依赖）【Cargo.toml:25-32】。
- 发布剖面：`opt-level = 3`，`lto = "thin"`【Cargo.toml:19-21】。
- 档案布局锚点：`device_archive = ".cargo/device/device.toml"`、`operators_archive = ".cargo/device/operators.toml"`，由清单 metadata 提供相对路径【Cargo.toml:38-42】。
- 随仓档案：`.cargo/` 下含 `config.toml`、`device/device.toml`、`device/operators.toml`、`device/registry.toml`、`engine.toml`、`format.toml`、`i18n/en.toml`、`i18n/zh.toml`、`profile.toml`、`tensor.toml`、`tile/dsl.toml`、`tile/tile.toml`、`weight.toml`（`find .cargo -type f` 实测）；门禁口径不再单列档案，并入根清单 `[package.metadata.gate]`。
- 标准库使用：`Arc/RwLock/RwLockReadGuard`、`VecDeque`、`HashMap/BTreeMap`、`std::fs`、`std::os::unix::io::AsRawFd`；唯一 `unsafe` 集中在 mmap 块（见 4.4 节）。
- 自实现 PRNG：采样器 xorshift64【src/engine/sampler.rs:57-73】；测试夹具 splitmix64【src/test.rs:91-101】。

**【事实】** 仓内未出现 serde derive、未出现 `cudarc`/`metal`/`libloading`/`ndarray`/`rand` 等外部计算依赖；无外部随机数库，PRNG 均为仓内自实现（见上一条）。

### 1.3 文件结构与模块划分

**【事实】** 主 crate 模块树（`src/lib.rs:3-58` 声明）与职责：

> 口径说明：树中文件区间为该模块核心定义所在行，不含尾部 `#[cfg(test)] mod tests` 测试代码；符号级精确锚点以 1.4 节及后续章节为准。

```text
llm2 (src/lib.rs)
├── std/                       无业务依赖的基础层
│   ├── error.rs               FrameError 统一错误枚举 + Result 别名【std/error.rs:7-39】
│   ├── shape.rs               Shape / Strides / MemoryLayout / BlockTile【std/shape.rs:12-161】
│   ├── scalar.rs              Scalar 分级标量 trait 体系 + 内置类型实现宏【std/scalar.rs:24-158】
│   ├── convert.rs              FromSource<'a, S> 档案值转换契约【std/convert.rs:9-19】
│   ├── name.rs                name_enum! 单元枚举双向名表生成宏【std/name.rs:17-36】
│   ├── toml.rs                TOML 解析/装载/键白名单/类型抽取/i18n 渲染【std/toml.rs:16-227】
│   ├── json.rs                最小 JSON 子集编解码【std/json.rs:11-50】
│   ├── sha2.rs                SHA-256 摘要与增量器【std/sha2.rs:11-182】
│   └── compress.rs            CRC32、位打包、帧/并行压缩配置【std/compress.rs:49-831】
├── dtype/                     精度体系
│   ├── dtype.rs               DType 枚举（浮点/整型/布尔/块量化）+ 位宽/字节/解码【dtype/dtype.rs:9-208】
│   ├── codec.rs               QuantCodec 量化编解码 trait 与注册表位【dtype/codec.rs:18-111】
│   └── float.rs               浮点标量辅助运算（模块内文件）
├── storage.rs                 MemoryBlock / MmapBlock / StorageKind / Storage【storage.rs:31-263】
├── tensor.rs                  TensorView / Backend / BackendTensorLike / TypedTensor / BackendTensor【tensor.rs:17-251】
├── device/                    设备身份 + 框架适配 + 档案登记
│   ├── device.rs              DeviceKind / IsaPreference / Vendor / DeviceId【device/device.rs:9-163】
│   ├── framework.rs           Framework / Capability / CapabilityFlag / NativeHandle / FrameworkAdapter / FrameworkRegistry【device/framework.rs:25-252】
│   └── registry.rs            DeviceConfig / DeviceEntry / DeviceArchive【device/registry.rs:23-218】
├── config/                    档案装载、画像、算子配置、版本锚点
│   ├── mod.rs                 Config trait / ArchivePaths / ProfileConfig / 装载入口【config/mod.rs:41-218】
│   ├── profile.rs             EngineConfig / PrecisionConfig / ParallelDim / ParallelConfig / QuantScheme / QuantConfig【config/profile.rs:11-165】
│   ├── operator.rs            TensorSpec / ToleranceSpec / BenchSpec / KernelEligibility / KernelStrategy / OperatorConfig【config/operator.rs:14-355】
│   ├── loader.rs             算子档案解析与字段抽取【config/loader.rs:57-229】
│   └── meta.rs                SCHEMA_VERSION + validate_meta【config/meta.rs:10-33】
├── prof/                      算子/模块/参数核心契约
│   ├── operator.rs            OpKind / AttrValue / AttrMap / OpDef / Adjoint / KernelOp【prof/operator.rs:15-227】
│   ├── module.rs              Module / Forward / ModuleTree【prof/module.rs:12-87】
│   └── parameter.rs           Parameter / ParameterSet【prof/parameter.rs:10-85】
├── pipeline/                  擦除态装配与分派
│   ├── context.rs             Stream / StreamQueue / MemoryPool / Context【pipeline/context.rs:13-180】
│   ├── dispatch/
│   │   ├── contract.rs       Operator / OpKey / Kernel / ExecutableKernel / KernelRegistry【pipeline/dispatch/contract.rs:22-96】
│   │   └── registry.rs        CandidateTable / Dispatcher（资格/策略/回退/派发）【pipeline/dispatch/registry.rs:36-462】
│   ├── reference/             主机参考回退内核族 + 桥接适配
│   │   ├── mod.rs             模块声明 + `register_reference` 再导出【pipeline/reference/mod.rs:12-16】
│   │   ├── kernels.rs         ReferenceKernel 内部 trait + 各参考内核实现【pipeline/reference/kernels.rs:19-588】
│   │   ├── host.rs            主机视图读取辅助【pipeline/reference/host.rs】
│   │   └── bridge.rs          HostKernel<H> 单态→dyn 桥【pipeline/reference/bridge.rs:22 起】
│   ├── pipeline.rs            PipelineStage / assemble_dispatcher / run_one / DevicePipeline【pipeline/pipeline.rs:19-157】
│   └── compare.rs             参考结果比对 Mismatch / CompareReport / compare【pipeline/compare.rs:16-65】
├── nn/                        经典网络层
│   └── nn.rs                  Layer / Linear / Embedding / RmsNorm / LayerNorm / Softmax / Gelu / GatedMlp / Sequential / Residual【nn/nn.rs:20-479】
├── graph.rs                   Graph / Pass / PassPipeline / NodeVisitor / VisitorPass / KindCount / DeadBranchElimination / VMInstruction / Executable / VMExecutor【graph.rs:18-331】
├── engine/                    推理服务侧
│   ├── mod.rs                 EngineOutput / Engine 装配门面【engine/mod.rs:25-180】
│   ├── request.rs             RequestState / Request【engine/request.rs:7-56】
│   ├── scheduler.rs           SchedulePolicy / SchedulerConfig / Batch / Scheduler【engine/scheduler.rs:14-152】
│   ├── paged_kv.rs            PagedKvConfig / BlockPool / ReqEntry / PagedKvManager【engine/paged_kv.rs:13-148】
│   ├── sampler.rs             SamplingConfig / Sampler / GreedySampler / TopPSampler【engine/sampler.rs:17-194】
│   └── tokenizer.rs           Tokenizer 契约【engine/tokenizer.rs:5-11】
├── weight/                    权重包与分片溯源
│   ├── mod.rs                 FormatKind / Tier / FormatDescriptor / REGISTRY / QuantMeta / ShardMeta / WeightEntry / Metrics / WeightBag【weight/mod.rs:24-472】
│   ├── source.rs              Source / SourceSlice / SourceOwned / Reader / Loader【weight/source.rs:12-117】
│   ├── manifest.rs             ShardRef / ShardManifest【weight/manifest.rs:13-105】
│   ├── merkle.rs              叶子/根/证明/校验【weight/merkle.rs:21-123】
│   ├── naming.rs              FilterRule / FilterConfig / RemapRule / NamingConfig【weight/naming.rs:12-136】
│   └── patch.rs               PatchEntry / Patch / diff/apply/encode/decode【weight/patch.rs:31-180】
├── format/                    权重文件格式适配
│   ├── mod.rs                 字节视图辅助 + WeightFormat trait + detect/read/write【format/mod.rs:33-130】
│   ├── gguf.rs / npy.rs / own.rs / safe_tensors.rs / torch.rs / zip.rs / pickle.rs  各格式子模块
├── tile/                      tile 级 DSL 与原语
│   ├── desc.rs                MemLevel / TileDim / ScheduleAnnot / TileBinding【tile/desc.rs:11-68】
│   ├── dsl.rs                 ReduceKind / TileStmt / TileKernel / CompiledKernel / TileLowering【tile/dsl.rs:15-91】
│   └── primitives.rs          RouterConfig / TilePrimitive / TilePrimitiveKernel / RoutingResult / QuantBlock【tile/primitives.rs:13-50】
├── train/                     训练侧
│   ├── autodiff.rs            GradFn(=Adjoint) / GradEdge / GradNode / GradGraph / AccumulateGrad【train/autodiff.rs:18-146】
│   ├── optimizer.rs           Optimizer / SgdConfig / Sgd / AdamWConfig / AdamWState / AdamW / OptimizerSnapshot【train/optimizer.rs:33-397】
│   └── checkpoint.rs          Checkpoint / CheckpointIo【train/checkpoint.rs:12-43】
├── comm.rs                    ReduceOp / Communicator 通信契约【comm.rs:13-21】
├── exec.rs                    ExecutionContext / ExecutableKernel 中立接缝【exec.rs:18-27】
└── test.rs                    rstest! 登记宏 + 共享夹具/断言/参考注册表桩【test.rs:20-107】

testkit/ (src/lib.rs:25-37)
├── baseline.rs  基线归档与容差裁决；bench.rs wall-clock 基准；cases.rs Boundary 契约 + 注册表
├── cov.rs 覆盖率契约；e2e.rs 跨层装配回路；fuzz.rs 模糊 harness；gate.rs 门禁口径配置
├── iai.rs 确定性基准；measure.rs 测量统计；prop.rs 属性测试；rng.rs 共享 PRNG
├── unit.rs 主机夹具；verify.rs 比对核验
xtask/ (main.rs:17-19; stage.rs:9-27; runner.rs:18-241)
├── main.rs 入口；stage.rs 阶段常量表；runner.rs 成员枚举/命令派发/失败聚合；test.rs 测试入口辅助
```

**【事实】** 模块声明口径：`src/lib.rs:3-58` 逐模块 `pub mod`；`nn/mod.rs:3-6` 对同名内部模块 `nn` 做 `#[allow(clippy::module_inception)]` 后 `pub use nn::*`；`train/mod.rs:6-12` 导出 autodiff/checkpoint/optimizer 公共符号；`device/mod.rs:3-11` 聚合导出设备层符号。

### 1.4 核心符号索引

**【事实】** 关键结构体 / Trait / 函数 / 配置项（按层分组，含锚点）：

#### 基础与类型层

| 符号 | 种类 | 锚点 |
| --- | --- | --- |
| `FrameError` | 错误枚举（10 变体） | `src/std/error.rs:7-37` |
| `Result<T>` | 错误别名 | `src/std/error.rs:39` |
| `Shape` / `Strides` / `MemoryLayout` / `BlockTile` | 形状与布局值对象 | `src/std/shape.rs:12,161,133,115` |
| `Scalar` / `Zero` / `One` / `Numeric` / `Arithmetic` / `Comparable` / `Float` | 分级标量 trait | `src/std/scalar.rs:24,30,36,42,47,58,66` |
| `FromSource<'a, S>` | 档案值转换契约 | `src/std/convert.rs:9` |
| `name_enum!` | 代码生成宏 | `src/std/name.rs:17-36` |
| `Json` | JSON 枚举 | `src/std/json.rs:11-18` |
| `Sha256` / `Digest` | 摘要增量器 / 摘要类型 | `src/std/sha2.rs:95,11` |
| `DType` | 精度枚举 | `src/dtype/dtype.rs:9` |
| `QuantCodec` | 量化编解码 trait | `src/dtype/codec.rs:18` |
| `MemoryBlock` / `MmapBlock` / `StorageKind` / `Storage` | 内存块抽象 / mmap 块 / 归属枚举 / 存储 | `src/storage.rs:31,41,120,147` |
| `TensorView` | 擦除张量视图 | `src/tensor.rs:17` |
| `Backend` / `BackendTensorLike<E>` | 后端抽象 / 后端张量出口 | `src/tensor.rs:175,160` |
| `TypedTensor<R,E>` / `BackendTensor<B>` | 编译期秩精度包装 / 后端标记包装 | `src/tensor.rs:191,231` |

#### 设备与配置层

| 符号 | 种类 | 锚点 |
| --- | --- | --- |
| `DeviceKind` / `IsaPreference` / `Vendor` / `DeviceId` | 设备身份值对象 | `src/device/device.rs:9,41,71,101` |
| `Framework` | 开放栈名包装 | `src/device/framework.rs:25` |
| `Capability` / `CapabilityFlag` / `NativeHandle` | 能力画像 / 能力标志 / 不透明句柄 | `src/device/framework.rs:63,88,106` |
| `FrameworkAdapter` | 框架适配 trait | `src/device/framework.rs:111` |
| `FrameworkRegistry` | 适配注册表 | `src/device/framework.rs:195` |
| `DeviceConfig` / `DeviceEntry` / `DeviceArchive` | 活动绑定 / 登记条目 / 设备档案 | `src/device/registry.rs:23,42,83` |
| `Config` | 配置自校验 trait | `src/config/mod.rs:41` |
| `ArchivePaths` / `archive_paths()` | 档案路径解析 | `src/config/mod.rs:56,127` |
| `ProfileConfig` | 顶层运行画像 | `src/config/mod.rs:135` |
| `EngineConfig` / `PrecisionConfig` / `ParallelConfig` / `QuantConfig` | 画像子配置 | `src/config/profile.rs:11,63,114,165` |
| `TensorSpec` / `ToleranceSpec` / `BenchSpec` | 算子张量/容差/基准规格 | `src/config/operator.rs:14,56,117` |
| `KernelEligibility` / `KernelStrategy` / `KernelPolicy` | 资格 / 策略 / 策略包 | `src/config/operator.rs:156,213,233` |
| `OperatorConfig` / `OperatorSetConfig` | 单算子配置 / 算子集合配置 | `src/config/operator.rs:291,345` |
| `SCHEMA_VERSION` / `validate_meta()` | 版本锚点 / meta 校验 | `src/config/meta.rs:10,16` |

#### 算子、模块与分派层

| 符号 | 种类 | 锚点 |
| --- | --- | --- |
| `OpKind` | 算子族枚举（含 `Custom` 开放变体） | `src/prof/operator.rs:15` |
| `AttrValue` / `AttrMap` | 属性值 / 属性表 | `src/prof/operator.rs:119,128` |
| `OpDef` | 算子定义 | `src/prof/operator.rs:188` |
| `Adjoint` | 伴随（反向）trait | `src/prof/operator.rs:213` |
| `KernelOp<B,E>` | 单态内核 trait | `src/prof/operator.rs:227` |
| `Module` / `Forward<B,E>` / `ModuleTree` | 模块 trait / 单态前向 trait / 模块树 | `src/prof/module.rs:12,81,87` |
| `Parameter` / `ParameterSet` | 参数持有 / 参数集合 | `src/prof/parameter.rs:10,85` |
| `Operator` | 擦除态算子契约 | `src/pipeline/dispatch/contract.rs:22` |
| `OpKey` | 选核键（族 + 设备 + 精度 + 布局） | `src/pipeline/dispatch/contract.rs:49` |
| `Kernel` | 擦除态内核 trait | `src/pipeline/dispatch/contract.rs:57` |
| `KernelRegistry` | 注册表/选核 trait | `src/pipeline/dispatch/contract.rs:88` |
| `Dispatcher` | 注册表实现 | `src/pipeline/dispatch/registry.rs:86` |
| `Context` | 执行上下文集合 | `src/pipeline/context.rs:99` |
| `Stream` / `StreamQueue` / `MemoryPool` | 流契约 / 轮转队列 / 簿籍内存池 | `src/pipeline/context.rs:13,21,46` |
| `DevicePipeline` / `assemble_dispatcher` / `run_one` | 装配门面 / 装配函数 / 单算子执行 | `src/pipeline/pipeline.rs:67,42,52` |

#### 上层应用与侧路

| 符号 | 种类 | 锚点 |
| --- | --- | --- |
| `Layer` | 网络层前向契约 | `src/nn/nn.rs:20` |
| `Graph` / `Pass` / `NodeVisitor` / `PassPipeline` | 图 / 优化遍 / 访问者 / 遍流水线 | `src/graph.rs:39,112,154,118` |
| `VMInstruction` / `Executable` / `VMExecutor` | 指令 / 可执行产物 / VM 执行器 | `src/graph.rs:269,286,313` |
| `Engine` / `EngineOutput` | 推理门面 / 输出 | `src/engine/mod.rs:33,25` |
| `Request` / `Scheduler` / `Batch` / `PagedKvManager` | 请求 / 调度器 / 批 / 分页 KV | `src/engine/request.rs:20`；`src/engine/scheduler.rs:48,42`；`src/engine/paged_kv.rs:53` |
| `Sampler` / `Tokenizer` | 采样 / 分词契约 | `src/engine/sampler.rs:38`；`src/engine/tokenizer.rs:5` |
| `WeightBag` / `WeightEntry` / `Source` / `Reader` / `Loader` | 权重包 / 条目 / 源 / 读取器 / 装载器 | `src/weight/mod.rs:381,239`；`src/weight/source.rs:12,52,58` |
| `WeightFormat` | 格式适配 trait | `src/format/mod.rs:107` |
| `TileKernel` / `TileLowering` / `TilePrimitiveKernel` | tile 内核 / lowering / 原语契约 | `src/tile/dsl.rs:71,91`；`src/tile/primitives.rs:32` |
| `GradGraph` / `Optimizer` / `CheckpointIo` | 反向图 / 优化器 / 检查点 IO | `src/train/autodiff.rs:39`；`src/train/optimizer.rs:33`；`src/train/checkpoint.rs:39` |
| `Communicator` | 集合通信契约 | `src/comm.rs:21` |
| `ExecutionContext` / `ExecutableKernel` | 中立执行接缝 | `src/exec.rs:18,27` |
| `Boundary` | 测试基准边界契约 | `testkit/src/cases.rs:26` |
| `Stage` / `STAGES` | 门禁阶段值对象 / 常量表 | `xtask/stage.rs:9,27` |

---

## 二、架构分层与依赖体系

### 2.1 架构分层图（文字描述）

**【事实】** 按 `src/lib.rs:3-58` 的模块声明顺序与模块内注释口径，仓内依赖自下而上可划分为七层；下层不引用上层：

```text
L0 基础基座 std/  +  dtype/                       无业务依赖
  error / shape / scalar / convert / name / json / sha2 / compress / toml
  DType / QuantCodec
        │
L1 存储与张量 storage.rs / tensor.rs             依赖 L0、dtype、device（DeviceId 标记）
  MemoryBlock / MmapBlock / Storage / TensorView / Backend / TypedTensor
        │
L2 设备身份与适配 device/                         依赖 L0、dtype
  device.rs(身份) / framework.rs(适配+能力+注册表) / registry.rs(档案)
        │
L3 配置档案 config/                               依赖 L0、dtype、device、storage/shape
  profile.rs(画像子配置) / operator.rs(算子/策略) / loader.rs(档案解析) / meta.rs(版本)
        │
L4 算子契约 prof/                                依赖 L0、tensor、device
  operator.rs(OpKind/OpDef/Adjoint/KernelOp) / module.rs(Module/Forward) / parameter.rs
        │
L5 装配与分派 pipeline/                          依赖 L1、L2、L3、L4、exec
  context.rs(执行上下文) / dispatch(contract+registry) / reference(参考回退) / pipeline.rs / compare.rs
        │
L6 应用侧 nn/ graph.rs engine/ weight/ format/ tile/ train/ comm/ exec/
  nn → prof + pipeline；engine → pipeline + weight；weight/format 相对独立；
  train → prof + pipeline；tile/ 自包含 DSL；comm.rs 为通信契约；exec.rs 为中立接缝
```

**【事实】** 依赖方向证据：
- L5 依赖 L4：`src/pipeline/dispatch/contract.rs:12` `use crate::prof::operator::{Adjoint, OpDef, OpKind}`；`src/pipeline/pipeline.rs:7` 引入 `Communicator`，`src/pipeline/pipeline.rs:11` 引入 `Dispatcher`。
- L6 `nn` 依赖 L5：`src/nn/nn.rs:5-7` 引入 `Context`、`KernelRegistry`、`Module`；层前向经 `run_one` 选核【src/nn/nn.rs:67-81】。
- L6 `engine` 依赖 L5：`src/engine/mod.rs:19` `use crate::pipeline::DevicePipeline`。
- L6 `train` 依赖 L4/L5：`src/train/autodiff.rs:8-11` 引入 `Context`、`ParameterSet`、`TensorView`。
- L3 配置不反向依赖 L5/L6：`src/config/` 内只出现 `dtype`、`std::error`、`std::shape` 与自身子模块（见 `src/config/mod.rs:1-38` 导入）。

### 2.2 模块依赖关系与耦合强度

**【事实】** 耦合强度评级（基于 `use` 语句与类型引用统计）：

| 关系 | 方向 | 耦合强度 | 证据 |
| --- | --- | --- | --- |
| std ↔ 各业务层 | 各层 → std | 弱（只取值对象/错误/工具） | `src/std/error.rs:1-6` 不引用任何上层模块；`src/std/shape.rs:1-6` 同理 |
| tensor ↔ device | tensor → device（仅 `DeviceId` 标记） | 弱 | `src/tensor.rs:17` 视图字段含 `device: DeviceId`；未引用 framework 适配 |
| prof ↔ tensor | prof → tensor（`Backend`/`TensorView`/`Scalar`） | 中 | `src/prof/module.rs:9` `use crate::tensor::{Backend, TensorView}` |
| pipeline ↔ prof/device/config | pipeline → 全部三层 | 中偏强（选核键类型贯穿） | `src/pipeline/dispatch/contract.rs:7-15` 同时引入 config、device、dtype、exec、context、prof、std::shape、tensor |
| nn ↔ pipeline | nn → pipeline（`Context` + `dyn KernelRegistry`） | 中（依赖抽象 trait，不依赖 `Dispatcher` 实现） | `src/nn/nn.rs:6` 仅引入 `KernelRegistry` trait；入参为 `&dyn KernelRegistry`【src/nn/nn.rs:25】 |
| engine ↔ pipeline/weight | engine → pipeline + weight | 中 | `src/engine/mod.rs:19,21` |
| weight ↔ format | weight → format（`FormatKind` 登记）；format 自包含字节工具 | 中 | `src/weight/mod.rs:24` 格式族枚举；`src/format/mod.rs:33-130` 独立字节视图辅助 |
| testkit → llm2 | 单向 | 弱（仅公共 API） | `testkit/src/lib.rs:1-4` 注释明确单向路径依赖；`testkit/src/e2e.rs:7-17` 仅 `use llm2::...` 公共符号 |
| xtask → testkit + llm2 | 单向 | 弱 | `xtask/Cargo.toml:12-14` |

**【事实】** 依赖倒置已落地的接缝：
- `DevicePipeline` 持有 `Box<dyn KernelRegistry>`，不依赖 `Dispatcher` 具体结构【src/pipeline/pipeline.rs:67-70】；构造函数泛型 `R: KernelRegistry + 'static`【src/pipeline/pipeline.rs:74】。
- `Engine` 持有 `Box<dyn Sampler>` 与 `Box<dyn Tokenizer>`【src/engine/mod.rs:38-39】。
- `FrameworkAdapter` 以 `dyn` 注册进 `FrameworkRegistry`【src/device/framework.rs:111,195】。
- `Context` 内适配字段为 `Option<Arc<dyn FrameworkAdapter>>`【src/pipeline/context.rs:102】。

**【事实】** 反向耦合点（上层具体类型出现在下层签名/上层未完全依赖抽象）：
- `Layer::forward` 第一形参为具体 `&Context`，而非中立 `ExecutionContext`【src/nn/nn.rs:24】；中立接缝 `ExecutionContext` 定义于 `src/exec.rs:18`，`Context` 仅实现其 `device()`【src/pipeline/context.rs:182-186】。
- `KernelRegistry::run / run_named` 形参为具体 `&Context`【src/pipeline/dispatch/contract.rs:113,121】，未走 `&dyn ExecutionContext`；同 trait 的 `forward` 路径却接受 `&dyn ExecutionContext`【src/pipeline/dispatch/contract.rs:35】。

### 2.3 跨层通信机制

**【事实】** 仓内跨层交互全部为进程内 Rust 调用，未出现消息队列、事件总线或回调注册以外的异步机制：

1. **Trait 对象动态分派**：注册表/适配/采样/分词/优化器/通信等接缝以 `dyn` 持有，运行时经 vtable 分派——`Arc<dyn Kernel>`【src/pipeline/dispatch/registry.rs:37】、`Box<dyn FrameworkAdapter>`【src/pipeline/context.rs:102】、`Box<dyn Sampler>`【src/engine/mod.rs:38】、`Box<dyn Communicator>`【src/pipeline/pipeline.rs:107】。
2. **泛型静态分派（预留核心）**：`KernelOp<B: Backend, E: Scalar>`、`Forward<B: Backend, E: Scalar>` 在装配边界恢复单态类型【src/prof/operator.rs:227】【src/prof/module.rs:81】；当前仓内无具体后端实现挂入。
3. **值对象传递**：层间数据载体为 `TensorView`（`Arc<Storage>` 共享，视图不复制字节）【src/storage.rs:1-2】【src/tensor.rs:17】；配置以 `ProfileConfig`/`OperatorConfig` 等普通 `Clone` 结构体传递【src/config/mod.rs:135-144】。
4. **错误通道**：所有跨层返回 `Result<T, FrameError>`，禁止 `unwrap` 穿透边界（`src/std/error.rs:1` 注释）。
5. **可变共享状态**：`Context` 内流队列与内存池以 `Arc<RwLock<…>>` 共享【src/pipeline/context.rs:103-104】；调度器/KV 池持所有权可变引用【src/engine/scheduler.rs:48】【src/engine/paged_kv.rs:53】。

### 2.4 架构风格判断

**【推断】（基于代码证据）** 主体为**分层架构 + 端口/适配器（六边形）雏形 + 注册表插件**的混合风格：

- **分层**：模块按 2.1 节自下而上排列，下层不反向引用上层；证据见 2.1 依赖方向。
- **端口/适配器雏形**：核心域（prof、tensor）只定义 trait 端口（`Backend`/`KernelOp`/`Operator`/`FrameworkAdapter`），适配器（reference 回退内核、未来厂商后端）在装配桥注册；证据 `src/pipeline/dispatch/contract.rs:1-5` 注释「新增后端或量化变体时，上层模块签名不变」。
- **注册表插件化**：双轨注册表 `exact`（`OpKey` 精确键）+ `named`（名键）【src/pipeline/dispatch/registry.rs:80-89】；设备框架注册表【src/device/framework.rs:195】；权重格式静态注册表 `REGISTRY`【src/weight/mod.rs:100】；测试边界注册表 `REGISTRY`【testkit/src/cases.rs:57】。
- **非微内核**：仓内未见独立内核进程/插件 ABI/动态库加载；`feature` 门控当前为空位【Cargo.toml:25-32】。
- **非微服务**：单 crate 进程内装配，无网络通信抽象（`Communicator` 为进程内集合通信契约，非 RPC）【src/comm.rs:21】。

---

## 三、核心抽象体系设计

### 3.1 顶层抽象盘点

**【事实】** 核心 Trait/接口按职责分组（含设计目的注释与能力范围）：

#### 3.1.1 基础与标量抽象

| Trait | 锚点 | 能力范围 | 设计目的（源码注释） |
| --- | --- | --- | --- |
| `Scalar` | `src/std/scalar.rs:24` | `Copy + Default + Send + Sync + 'static` + 关联 `DTYPE` | 精度类型的公共上界 |
| `Zero` / `One` | `src/std/scalar.rs:30,36` | 零/一常量 | 初始化与中性元 |
| `Numeric` / `Arithmetic` / `Comparable` | `src/std/scalar.rs:42,47,58` | 加减乘除、比较 | 分级能力约束，避免标量 trait 过宽 |
| `Float` | `src/std/scalar.rs:66` | 超越函数（含 `erf` 等 14 个标量方法） | 浮点域算子口径 |
| `FromSource<'a, S>` | `src/std/convert.rs:9` | 档案值 → 类型转换 | 配置抽取的统一契约 |
| `MemoryBlock` | `src/storage.rs:31` | `len` / `bytes`；`is_empty` 默认 | 可切片共享的内存块抽象 |
| `QuantCodec` | `src/dtype/codec.rs:18` | 量化编解码 | 块量化类型编解码端口 |

#### 3.1.2 后端与张量抽象

| Trait | 锚点 | 能力范围 |
| --- | --- | --- |
| `BackendTensorLike<E: Scalar>` | `src/tensor.rs:160` | 后端张量出口（视图/形状/设备标记） |
| `Backend` | `src/tensor.rs:175` | 关联 `type Buffer`、`type Tensor<E>`；`device_id` |
| `FrameworkAdapter` | `src/device/framework.rs:111` | `framework` / `supports` / `native_handle` / `capability` |
| `Stream` | `src/pipeline/context.rs:13` | `submit` / `sync` / `is_idle` |

#### 3.1.3 算子/模块/参数抽象

| Trait | 锚点 | 能力范围 |
| --- | --- | --- |
| `Adjoint` | `src/prof/operator.rs:213` | `name` / `apply(grad_out, saved) -> 各输入梯度` |
| `KernelOp<B: Backend, E: Scalar>` | `src/prof/operator.rs:227` | `def` / `forward(backend, &[B::Tensor<E>])` 单态内核 |
| `Module` | `src/prof/module.rs:12` | 参数/子模块树、`state_dict`、`load_state_dict`、`collect`/`load` 递归 |
| `Forward<B: Backend, E: Scalar>` | `src/prof/module.rs:81` | 后端张量单态前向 |
| `Layer` | `src/nn/nn.rs:20` | 擦除态单输入单输出层前向（`Context` + `dyn KernelRegistry`） |

#### 3.1.4 分派与执行抽象

| Trait | 锚点 | 能力范围 |
| --- | --- | --- |
| `Operator` | `src/pipeline/dispatch/contract.rs:22` | `def` / `kind` / `op_name` / `forward(&dyn ExecutionContext, &[TensorView])` / `adjoint` |
| `Kernel` | `src/pipeline/dispatch/contract.rs:57` | 继承 `Operator`；`key: OpKey` / `strategy` / `autotune_cost` |
| `KernelRegistry` | `src/pipeline/dispatch/contract.rs:88` | `select` / `select_name` / `run` / `run_named` / `config` |
| `ExecutableKernel` | `src/exec.rs:27` | `forward(&dyn ExecutionContext, &[TensorView])` |
| `ExecutionContext` | `src/exec.rs:18` | `device()` 中立上下文查询 |
| `Communicator` | `src/comm.rs:21` | `rank` / `world` / `all_reduce` / `all_gather` / `reduce_scatter` / `broadcast` / `send` / `recv` / `barrier` |

#### 3.1.5 上层应用抽象

| Trait | 锚点 | 能力范围 |
| --- | --- | --- |
| `Pass` / `NodeVisitor` | `src/graph.rs:112,154` | 图优化遍 / 节点访问 |
| `Executable` | `src/graph.rs:286` | 可执行图产物 |
| `Sampler` | `src/engine/sampler.rs:38` | `sample` |
| `Tokenizer` | `src/engine/tokenizer.rs:5` | `encode` / `decode` / `vocab_size` / `eos_token` |
| `Source` / `Reader` / `Loader` | `src/weight/source.rs:12,52,58` | 字节源 / 读取 / 装载 |
| `WeightFormat` | `src/format/mod.rs:107` | `kind` / `read` / `write` |
| `TileLowering` / `TilePrimitiveKernel` | `src/tile/dsl.rs:91` / `src/tile/primitives.rs:32` | DSL 下沉 / tile 原语执行 |
| `Optimizer` | `src/train/optimizer.rs:33` | `step` / `zero_grad`（default） / `name` |
| `CheckpointIo` | `src/train/checkpoint.rs:39` | `save` / `load` |
| `Boundary` | `testkit/src/cases.rs:26` | 基准边界：`LABEL`/`AREA`/`step`/`bytes_per_iter`/`ops_per_iter` |

### 3.2 抽象边界评估

**【事实】** 粒度与单一职责观察：

- **职责切分较清晰的抽象**：
  - `Operator`（擦除执行）与 `KernelOp`（单态内核）分离：前者走 vtable，后者保留编译期后端/精度检查，注释明确「泛型核心不进 vtable」【src/prof/operator.rs:222-226】。
  - `Module`（参数树/序列化）与 `Forward`（单态前向）正交分离【src/prof/module.rs:77-84】；`Layer` 再叠一层擦除态前向【src/nn/nn.rs:15-19】。
  - `Kernel` 在 `Operator` 上只追加选核键/策略/代价，不重复定义前向【src/pipeline/dispatch/contract.rs:56-69】。

- **边界偏宽或职责重叠的抽象**：
  - `Context` 同时持有设备、框架、适配、流队列、内存池、结果表六类状态【src/pipeline/context.rs:99-106】；内存池与流队列是可独立抽取的资源管理器。
  - `Layer::forward` 同时接 `Context` 与 `&dyn KernelRegistry`【src/nn/nn.rs:22-27】，上下文携带的资源与注册表职责在层方法形参上未做区分。
  - `Engine` 聚合调度器、KV、pipeline、sampler、tokenizer、权重包六类组件【src/engine/mod.rs:33-42】，作为门面合理，但字段为私有且无独立子装配接缝。

**【事实】** 扩展是否需要修改原有代码（开闭方向）：
- 新增内核：实现 `Kernel` 后经 `Dispatcher::register / bind_named` 注册，上层 trait 签名不变【src/pipeline/dispatch/contract.rs:3-5】【src/pipeline/dispatch/registry.rs:104-109】。
- 新增权重格式：在 `REGISTRY` 登记描述符并实现 `WeightFormat`【src/weight/mod.rs:100】【src/format/mod.rs:107】。
- 新增设备适配：实现 `FrameworkAdapter` 后 `FrameworkRegistry::register`【src/device/framework.rs:241】。
- **需改代码的扩展点**：`OpKind` 内置族为封闭枚举，新内置算子族需改枚举与 `as_str/from_name` 双映射【src/prof/operator.rs:15,53,85】；自定义算子走 `OpKind::Custom(String)`【src/prof/operator.rs:48】。

### 3.3 多态实现方式

**【事实】**

- **动态分派（vtable）**：擦除装配层全部使用 `dyn`——`Arc<dyn Kernel>`【registry.rs:37】、`dyn FrameworkAdapter`【framework.rs:111】、`dyn Sampler/Tokenizer`【engine/mod.rs:38-39】、`dyn Pass`/`dyn Module`【graph.rs / module.rs】。`Operator` trait 方法均为对象安全方法（无泛型入参、返回 `Vec<TensorView>`）【contract.rs:22-45】。
- **静态分派（泛型单态）**：`KernelOp<B,E>`、`Forward<B,E>`、`BackendTensor<B>`、`CandidateTable<K,F>`、`DevicePipeline::new<R: KernelRegistry + 'static>` 为泛型签名，编译期单态化【src/prof/operator.rs:227】【src/prof/module.rs:81】【src/tensor.rs:231】【src/pipeline/dispatch/registry.rs:36】【src/pipeline/pipeline.rs:74】。
- **Blanket 实现**：`Numeric`/`Comparable` 对满足条件的 `T` 自动实现【src/std/scalar.rs:44,60】；`ExecutableKernel` 对任意 `K: Operator + ?Sized`  blanket 实现，图产物可直接持 `dyn ExecutableKernel`【src/pipeline/dispatch/contract.rs:73-81】。

**【推断】** 选型合理性：在装配边界做类型擦除、在算子核心保留泛型单态，是 Rust 框架兼顾对象安全与零成本的常见分工；注释与 trait 拆分与此一致【src/prof/operator.rs:222-226】。当前问题在于单态核心尚无具体实现落位，泛型路径处于「定义完备、装配未闭环」状态（见 8.3 缺陷 D2）。

### 3.4 扩展性设计

**【事实】** 已预留的扩展点与实现方式：

| 扩展点 | 方式 | 锚点 |
| --- | --- | --- |
| 新增后端内核 | 实现 `Kernel`/`KernelOp` 后注册表登记 | `src/pipeline/dispatch/registry.rs:104-135` |
| 新增设备框架 | 实现 `FrameworkAdapter` 注册进 `FrameworkRegistry` | `src/device/framework.rs:111,241` |
| 新增权重格式 | `REGISTRY` 描述符 + `WeightFormat` 实现 | `src/weight/mod.rs:100`；`src/format/mod.rs:107` |
| 新增优化器 | 实现 `Optimizer` trait | `src/train/optimizer.rs:33` |
| 新增采样策略 | 实现 `Sampler` trait | `src/engine/sampler.rs:38` |
| 新增图优化遍 | 实现 `Pass`/`NodeVisitor`，挂入 `PassPipeline` | `src/graph.rs:112,118,154` |
| 自定义算子 | `OpKind::Custom(String)` + `bind_named` | `src/prof/operator.rs:48`；`src/pipeline/dispatch/registry.rs:128` |
| 厂商栈编译门控 | 六个空 feature 预留 | `Cargo.toml:25-32` |
| tile DSL 下沉 | `TileLowering` trait | `src/tile/dsl.rs:91` |

**【事实】** 扩展载体以 **trait + 注册表**为主，组合（`ModuleTree`/`Sequential`/`Residual`）用于模型拓扑；未见「继承式」扩展（Rust 无类继承）。配置驱动扩展见第五章。

---

## 四、泛型与类型系统设计

### 4.1 泛型架构盘点

**【事实】** 核心泛型实体：

| 泛型实体 | 约束 | 锚点 | 参数含义 |
| --- | --- | --- | --- |
| `KernelOp<B: Backend, E: Scalar>` | `B: Backend`，`E: Scalar`；`Send + Sync` | `src/prof/operator.rs:227` | 后端类型 `B`、元素精度 `E` |
| `Forward<B: Backend, E: Scalar>` | 同上 | `src/prof/module.rs:81` | 后端 `B`、精度 `E` |
| `BackendTensorLike<E: Scalar>` | `E: Scalar` | `src/tensor.rs:160` | 后端张量的元素类型 |
| `Backend`（关联类型） | `type Buffer`、`type Tensor<E: Scalar>: BackendTensorLike<E>` | `src/tensor.rs:175-190` | 后端缓冲与张量出口 |
| `TypedTensor<const R: usize, E: Scalar>` | 编译期秩 `R`、元素 `E` | `src/tensor.rs:191` | 秩在类型层固定 |
| `BackendTensor<B: Backend>` | `B: Backend` | `src/tensor.rs:231` | 后端标记包装 |
| `CandidateTable<K, F>` | `K: Eq + Hash + Clone`，`F: Eq + Hash + Clone` | `src/pipeline/dispatch/registry.rs:36` | 精确键 `K`、回退键 `F` |
| `FromSource<'a, S>` | 生命周期 `'a`、源类型 `S` | `src/std/convert.rs:9` | 档案借用源 |
| `SourceSlice<'a>` | 生命周期 `'a` | `src/weight/source.rs:19` | 只读借用切片 |
| `run_one<R: KernelRegistry + ?Sized>` | `R` 可 unsized | `src/pipeline/pipeline.rs:52` | 注册表类型 |
| `DevicePipeline::new<R: KernelRegistry + 'static>` | `R: KernelRegistry + 'static` | `src/pipeline/pipeline.rs:74` | 注册表类型 |

### 4.2 泛型约束设计

**【事实】**

- **上界选择**：后端 `B` 要求实现 `Backend`；元素 `E` 要求实现 `Scalar`；注册条目 `K/F` 要求 `Eq + Hash + Clone`（键可入 `HashMap`）【registry.rs:36】。
- **约束粒度观察**：
  - `Scalar` 上界已收敛到 `Copy + Default + Send + Sync + 'static`【scalar.rs:24】，未把算术/比较能力塞进基础上界；算术能力由 `Numeric`/`Arithmetic`/`Comparable`/`Float` 逐级追加，粒度较细。
  - `KernelOp` 未额外要求 `B::Tensor<E>: Send` 等传输约束；该侧约束当前由后端关联类型定义承担，仓内无违反证据。
- **约束不足处（源码事实 + 推断）**：
  - `Backend::device_id` 为唯一显式行为方法，`type Buffer`/`type Tensor<E>` 之外无内存分配/视图转换契约；后端可实现面在当前定义中偏薄【src/tensor.rs:175-190】。
  - `Optimizer::step` 等上层泛型/状态接口未在仓内挂泛型参数，优化器直接操作 `ParameterSet` 擦除视图。

### 4.3 零成本抽象实现

**【事实】** 保障设计：

1. **擦除边界单一**：泛型核心（`KernelOp`/`Forward`/`TypedTensor`）不进 vtable；类型擦除发生在装配桥，注释明确「注册到 dyn 注册表前，由擦除适配器把 `B::Tensor<E>` 转成 `TensorView`，在装配单态边界恢复类型」【src/prof/operator.rs:222-226】。
2. **视图零拷贝**：`TensorView` 共享 `Arc<Storage>`，视图间不复制字节【src/storage.rs:1-2】【src/tensor.rs:17】；`MmapBlock` 切片视图不经过 `Vec` 物化【src/storage.rs:39-44】。
3. **编译期秩**：`TypedTensor<const R, E>` 把形状秩编码进类型，运行时不保留秩分派分支【src/tensor.rs:191】。
4. **发布剖面**：`opt-level = 3` + `thin LTO`【Cargo.toml:19-21】，具备内联与跨 crate 优化条件。

**【推断】** 当前无法验证零成本目标的实际达成：单态核心无具体后端实现，`dyn Kernel` 注册表为运行时主路径；性能相关结论须待后端落地后以基准复核（仓内 `testkit/bench.rs`、`iai.rs` 为基准口径预留）。

### 4.4 生命周期与 unsafe 设计（Rust 补充）

**【事实】**

- **生命周期标注**：
  - `FromSource<'a, S>`：档案值借用生命周期 `'a`【src/std/convert.rs:9】。
  - `SourceSlice<'a>`：只读字节切片借用源生命周期【src/weight/source.rs:19】；`SourceOwned` 为持有版本【src/weight/source.rs:36】。
  - `Module::children_mut()` 返回 `Vec<&mut (dyn Module + '_)>`，生命周期跟随 `&mut self`【src/prof/module.rs:72】。
  - `TensorView` 内部持 `Arc<Storage>`，无借用生命周期参数，视图可跨作用域移动【src/tensor.rs:17】。
- **unsafe 使用清单**（全仓集中于 mmap 块）：
  - `unsafe impl Send for MmapBlock {}` / `unsafe impl Sync for MmapBlock {}`【src/storage.rs:47,50】。
  - `mmap` FFI 声明与调用【src/storage.rs:13-21,69-78】。
  - `std::slice::from_raw_parts` 构造切片【src/storage.rs:102】。
  - `munmap` 在 `Drop` 中调用【src/storage.rs:112-114】。
- **必要性评估（基于代码证据）**：
  - `Send/Sync` 手工实现：块内为 `*const u8` + `len`，只读映射且 `Arc` 共享，跨线程只读访问语义成立；`Sync` 安全性依赖「映射段在 `Drop` 前不被解除」与只读权限，代码在 `Drop` 中按登记长度解除【src/storage.rs:107-117】。
  - `from_raw_parts`：长度来自文件 `metadata().len()`【src/storage.rs:58-61】，空文件走 null 分支【src/storage.rs:62-67,99-101】。
  - **风险点**：`MmapBlock::open` 未保留文件描述符生命周期，映射段依赖 `Arc` 持有块；`mmap` 返回值非空检查到位【src/storage.rs:79-84】，但 `Drop` 中 `munmap` 返回值被忽略【src/storage.rs:112-114】。
- **其他 unsafe**：grep 仓内未发现设备句柄解引用、裸指针算术或外部 FFI 注册代码；设备侧不透明句柄以 `usize` 占位【src/storage.rs:129-130】【src/device/framework.rs:104-108】。

---

## 五、配置化架构体系

### 5.1 配置入口与加载流程

**【事实】** 配置来源与装载链路：

1. **路径锚点**：档案相对路径声明于清单 `[package.metadata.paths]`【Cargo.toml:40-42】；`ArchivePaths` 经 `OnceLock` 懒加载为 `&'static ArchivePaths`【src/config/mod.rs:56,127-129】。
2. **入口函数**：`ProfileConfig::load_shipped()`【src/config/mod.rs:208-210】→ `ProfileConfig::load_device_file(&paths)`【src/config/mod.rs:182-205】。
3. **解析方式**：
   - 设备档案：`std::toml::load_table(path)`，文件缺失返回空表（档案可选）【src/std/toml.rs:24-32】；TOML 文本经 `parse` 走 `toml::from_str::<Table>`【src/std/toml.rs:19-21】。
   - 设备表：`DeviceArchive::from_table(&table)`【src/config/mod.rs:188】。
   - 算子档案：`loader::load_operators_file(operators_path)`【src/config/mod.rs:193】；内部 `parse_operators` / `parse_operator` / `parse_specs` / `parse_bench` / `parse_attrs` / `parse_tolerances` 逐级抽取【src/config/loader.rs:57,86,101,165,183,198,229】。
4. **校验逻辑**：`ProfileConfig::resolve` 依次调用各子配置 `validate()`（precision / parallel / quant / engine / operators / archive），并做跨配置一致性对账：`quant.storage_matches(precision.storage)`【src/config/mod.rs:162-177】。档案 meta 段走键白名单 + `SCHEMA_VERSION` 核对【src/config/meta.rs:12-33】；档案键白名单由 `reject_unknown` 在抽取层拦截拼写漂移【src/std/toml.rs:148】。
5. **压缩配置**：从设备档案表内联解析 `parse_compress(&table)`【src/config/mod.rs:202】。

### 5.2 配置层级

**【事实】** 代码内存在的合并层级为两层结构体叠加 + 一层默认值：

- **L0 默认值**：各子配置 `Default` 实现（如 `EngineConfig::default` 32/4096/16/0.9/8192【src/config/profile.rs:21-31】；`PrecisionConfig::default` F32/F32/F16【src/config/profile.rs:69-77】；`KernelPolicy::default` 空策略链 + 0 瓦片 + Auto ISA【src/config/operator.rs:244-255】）。
- **L1 档案层（base）**：随仓 `.cargo/**/*.toml` 解析出的 `ProfileConfig`【src/config/mod.rs:194-203】。
- **L2 内存覆写层（overlay）**：`ProfileConfig::merge(base, overlay)`，标量子配置整条取 overlay，算子清单按名合并，设备档案按身份键合并【src/config/mod.rs:148-159】；算子字段级叠加规则见 `overlay()` 与 `merge_operator`【src/config/operator.rs:367-415】。

**【事实】** 未出现的层级：
- **环境变量层**：全仓 `std::env` 仅出现在测试临时目录路径【src/storage.rs:321,333】【src/format/mod.rs:200】，未见 `env::var` 读取配置、未实现 env → 配置覆写。
- **命令行层**：`xtask` 仅派发门禁命令【xtask/stage.rs:27-60】，未向 `llm2` 传入运行时配置参数；主 crate 无 CLI 解析入口。
- **用户档案层（home 目录 / 工作区覆盖档）**：源码未体现。

**【推断】** 设计意图：当前阶段配置事实源为随仓档案，环境/CLI 覆写通道留待后续；代码注释中「设备默认值由装配层按探测结果覆写」【src/config/mod.rs:133】说明 overlay 机制已为运行时探测预留，但该探测代码当前未落地。

### 5.3 配置与代码的解耦程度

**【事实】**

- 配置全部为普通 `Clone` 结构体 / 枚举，不持有内核、句柄或闭包【src/config/mod.rs:135-144】；行为差异在分派层读取配置（策略链、资格谓词、设备/精度/布局偏好、回退链）【src/pipeline/dispatch/registry.rs:177-180,237-247,347-367】。
- 配置校验内聚到各 `Config::validate` 实现【src/config/profile.rs:33-58】【src/config/operator.rs:268-282】；业务层不重复做子配置不变量检查。
- **运行时动态更新**：源码未体现热更新、文件监听或配置变更通知；`ProfileConfig` 在装配期一次性 `resolve` 后克隆进入 `Context`/`Dispatcher`【src/pipeline/context.rs:131-138】【src/pipeline/dispatch/registry.rs:98-102】。

### 5.4 配置驱动能力

**【事实】** 已由配置变更即可改行为（无需改代码）的模块行为：

| 行为 | 配置项 | 锚点 |
| --- | --- | --- |
| 活动设备 / 框架适配 | `ProfileConfig.device`（`[active]` 段） | `src/config/mod.rs:218-221`；`src/device/registry.rs:23` |
| 计算 / 存储 / KV 精度 | `PrecisionConfig` | `src/config/profile.rs:63-102` |
| 三维并行标记 | `ParallelConfig` / `ParallelDim` | `src/config/profile.rs:106-132` |
| 量化方案与存储精度对账 | `QuantConfig` / `QuantScheme` | `src/config/profile.rs:153-193` |
| 批大小 / 序列长 / 块大小 / 利用率 / token 预算 | `EngineConfig` | `src/config/profile.rs:11-58` |
| 内核策略偏好链 / 瓦片 / 线程 / ISA | `KernelPolicy` | `src/config/operator.rs:233-265` |
| 算子启用 / 设备精度布局偏好 / 资格谓词 / 回退链 / 容差 / 基准规格 | `OperatorConfig` | `src/config/operator.rs:156,291` |
| 压缩帧与并行参数 | `CodecConfig` / `FrameConfig` / `CompressParallelConfig` | `src/std/compress.rs:802,825,492` |

**【事实】** 配置未驱动的部分：内核实现选择最终仍依赖注册表中已登记的具体 `Kernel`；配置只决定排序与资格过滤，不生成内核代码。

---

## 六、设计模式全量盘点

### 6.1 注册表 / 插件模式（创建型 + 结构型）

**【事实】**

- **代码锚点**：
  - 内核双轨注册表 `Dispatcher`（`exact: CandidateTable<OpKey, OpKind>` + `named: CandidateTable<String, String>`）【src/pipeline/dispatch/registry.rs:86-89】；登记入口 `register` / `register_fallback` / `bind_named` / `bind_named_fallback` / `register_config`【src/pipeline/dispatch/registry.rs:104-135】。
  - 框架适配注册表 `FrameworkRegistry`【src/device/framework.rs:195,213,241,252】。
  - 权重格式静态表 `REGISTRY`【src/weight/mod.rs:100-131】。
  - 测试边界注册表 `REGISTRY`【testkit/src/cases.rs:57】。
- **实现方式**：键（`OpKey` / 名 / 框架名 / 格式族 / 边界标签）→ `Arc<dyn Kernel>` 或适配对象的 `HashMap` 索引；查询时按键取候选队列。
- **设计意图**：新增后端/格式/边界只追加登记项，上层选核接口不变【src/pipeline/dispatch/contract.rs:3-5】。
- **合理性评价**：选型合理，是当前架构扩展主通道。过度设计点：`CandidateTable<K,F>` 为双泛型，但仓内仅以两对固定参数实例化【src/pipeline/dispatch/registry.rs:36-39】，泛型抽象在当前规模下收益有限；未观察到第二对实例化。

### 6.2 适配器模式（结构型）

**【事实】**

- **代码锚点**：
  - `FrameworkAdapter`：厂商框架适配契约【src/device/framework.rs:111-121】；内置 `Adapter` 包装档案【src/device/framework.rs:124-127】。
  - `HostKernel<H: ReferenceKernel>`：把单态参考内核适配成擦除 `Kernel`【src/pipeline/reference/bridge.rs:22-71】。
  - `WeightFormat`：格式读写适配端口【src/format/mod.rs:107】。
  - `CheckpointIo`：检查点存储适配【src/train/checkpoint.rs:39】；`Tokenizer` / `Sampler` 同为外部能力适配端口。
- **实现方式**：目标侧定义 trait，适配器持有被适配对象（`H` 或档案 `Arc<DeviceArchive>`），在 trait 方法内做类型/字节转换。
- **合理性评价**：方向正确。`HostKernel` 同时承担「单态→dyn」桥接职责（见 6.6），适配器与桥接角色合一，语义略重叠。

### 6.3 策略模式（行为型）

**【事实】**

- **代码锚点**：
  - 内核策略档位链 `KernelStrategy{Reference, Vectorized, Blas, Vendor}` + `KernelPolicy.strategy`【src/config/operator.rs:213-229,233-242】；选核排序 `ordered` 按策略链位次再按代价【src/pipeline/dispatch/registry.rs:440-456】。
  - 优化器策略：`Optimizer` trait + `Sgd`【src/train/optimizer.rs:103】/ `AdamW`【src/train/optimizer.rs:231】。
  - 采样策略：`Sampler` trait + `GreedySampler`【src/engine/sampler.rs:43】/ `TopPSampler`【src/engine/sampler.rs:53】。
  - 调度策略：`SchedulePolicy{Fcfs, Priority, CacheAwareLongestPrefix}`【src/engine/scheduler.rs:14】。
- **实现方式**：同一上下文可替换算法对象；策略参数收敛到 `*Config` 值对象。
- **合理性评价**：职责清晰。策略链排序依赖 `autotune_cost` 默认 0【src/pipeline/dispatch/contract.rs:66-68】，当前退化为注册顺序 + 档位位次；真实代价模型未落地。

### 6.4 访问者模式（行为型）

**【事实】**

- **代码锚点**：`NodeVisitor`【src/graph.rs:154】；`VisitorPass` 包装访问者为 `Pass`【src/graph.rs:175】；`PassPipeline` 顺序执行多遍【src/graph.rs:118】；`DeadBranchElimination` 为内置遍【src/graph.rs:237】。
- **实现方式**：图节点被访问，访问者携带遍状态；新增遍不改节点结构。
- **合理性评价**：对静态图优化场景选型恰当；当前内置遍数量少，访问者接口是否需要遍历族枚举/回退能力，源码未明确体现。

### 6.5 组合模式（结构型）

**【事实】**

- **代码锚点**：`Module` 的参数/子模块递归 `collect`/`load`【src/prof/module.rs:43-52,54-69】；通用容器 `ModuleTree`【src/prof/module.rs:87-134】；`Sequential`【src/nn/nn.rs:380】；`Residual`【src/nn/nn.rs:447】。
- **实现方式**：叶子参数与组合容器都实现同一 `Module` trait，子节点以 `Box<dyn Module>` 持有。
- **合理性评价**：与参数树序列化需求匹配；`Sequential`/`Residual` 在 `Layer` 擦除态前向上叠层，组合节点与叶子节点同走 `Layer::forward`。

### 6.6 桥接模式（结构型）

**【事实】**

- **代码锚点**：`HostKernel<H>` 泛型字段 `op: H`，`Kernel`/`Operator` 实现只暴露擦除签名【src/pipeline/reference/bridge.rs:22-26,41-71】；泛型单态核心 `KernelOp<B,E>` 与擦除 `Operator` 分居两层【src/prof/operator.rs:222-227】【src/pipeline/dispatch/contract.rs:18-21】。
- **实现方式**：实现维度（后端/精度单态）与抽象维度（dyn 注册表）分离，装配桥负责两侧转换。
- **合理性评价**：这是当前类型系统的关键设计；但桥接另一侧的真实后端 `B` 尚未实现，桥目前只接通参考内核 `H`。

### 6.7 门面模式（结构型）

**【事实】**

- **代码锚点**：`Engine` 聚合调度器/KV/pipeline/sampler/tokenizer/权重【src/engine/mod.rs:33-42】；`DevicePipeline` 聚合阶段序列与注册表【src/pipeline/pipeline.rs:67-71】；`WeightBag` 聚合条目与度量【src/weight/mod.rs:381】；`Context` 聚合设备/框架/适配/流/池/结果【src/pipeline/context.rs:99-106】。
- **合理性评价**：`Engine`/`DevicePipeline`/`WeightBag` 门面收敛子系统入口，合理；`Context` 门面同时承担资源管理器与结果表职责，粒度偏宽（见 8.3 缺陷 D9）。

### 6.8 规格模式（行为型）

**【事实】**

- **代码锚点**：`KernelEligibility` 资格谓词（`matches` / `explain`）【src/config/operator.rs:156,165,176】；`ToleranceSpec` 容差分档【src/config/operator.rs:56】；`Boundary` 基准边界规格【testkit/src/cases.rs:26】。
- **实现方式**：资格/容差/边界判定参数化，与候选执行分离。
- **合理性评价**：资格解释链可回带不命中原因【src/pipeline/dispatch/registry.rs:274-278】，可观测性较好。

### 6.9 工厂 / 构造模式（创建型）

**【事实】**

- **代码锚点**：`OpDef::new`【src/prof/operator.rs:197-205】；`SgdConfig`/`AdamWConfig` 构造标量配置【src/train/optimizer.rs:77,200】；`PagedKvManager::new`【src/engine/paged_kv.rs:61】；`Dispatcher::from_profile` 批量装配【src/pipeline/dispatch/registry.rs:98-102】；`assemble_dispatcher` 装配生产注册表【src/pipeline/pipeline.rs:42-46】。
- **合理性评价**：无独立抽象工厂，装配函数职责清晰；未出现产品族多级工厂的复杂度。

### 6.10 空对象 / 参考回退（行为型）

**【事实】**

- **代码锚点**：`Operator::adjoint` 默认 `None`【src/pipeline/dispatch/contract.rs:42-44】；参考内核作为策略链末位 oracle 登记为族回退【src/pipeline/reference/bridge.rs:73-99】；`MemoryPool` 空池簿籍【src/pipeline/context.rs:46-79】。
- **合理性评价**：参考回退保证同输入可复算，对拍定位价值明确；默认 `None` 伴随的反向路径未在所有算子族接通。

### 6.11 模式盘点小结

**【事实】** 仓内未观察到：观察者事件总线、命令队列、状态机封装以外的行为模式、代理/虚拟代理、对象池以外的记忆模式。`Communicator` 为通信端口，非中介者模式实现。

---

## 七、核心链路全流程深度拆解

本章选取三条主执行链路：**链路 A** 档案装配 → 上下文绑定 → 注册表选核 → 参考内核执行；**链路 B** 推理引擎单步调度；**链路 C** 反向自动微分 → 优化器步。每条链路按调用顺序逐函数拆解，标注桩/占位位置。

### 7.1 链路 A：档案装配 → 上下文 → 选核 → 参考内核执行

#### 7.1.1 入口：`ProfileConfig::load_shipped`

**锚点**【src/config/mod.rs:208-210】

```rust
pub fn load_shipped() -> Result<Self> {
    Self::load_device_file(archive_paths())
}
```

- 入参：无；出参：`Result<ProfileConfig>`。
- 语义：取静态档案路径 `&'static ArchivePaths`（`OnceLock` 懒加载【src/config/mod.rs:127-129】），转交 `load_device_file`。
- 设计考量：测试、夹具、装配入口共用同一路径事实源，避免各处拼目录段。

#### 7.1.2 档案解析与三层合并：`load_device_file`

**锚点**【src/config/mod.rs:182-205】

逐行语义：

1. `paths.device.to_str()`：路径非 UTF-8 时报 `Format`【183-186】。
2. `toml::load_table(device_path)`：文件缺失返回空表；非法 TOML 包装为 `Format`【187】【src/std/toml.rs:24-32】。
3. `DeviceArchive::from_table(&table)`：解析 `[active]` 与设备条目表【188】。
4. `loader::load_operators_file(operators_path)`：解析算子画像档案【193】。
5. 构造 `overlay`：设备取档案 `active`；精度/并行/量化/引擎取 `Default`；算子清单来自档案；压缩段内联解析【194-203】。
6. `Self::merge(&Self::default(), &overlay).resolve()`：默认值被档案 overlay 覆盖，随后统一校验【204】。

**下游依赖**：`DeviceArchive::from_table`【src/device/registry.rs:91】、`loader::load_operators_file`【src/config/loader.rs:86】、`ProfileConfig::merge`【src/config/mod.rs:148-159】、`resolve`【src/config/mod.rs:162-177】。

**设计考量**：算子档案缺失退空清单（档案可选）；跨配置对账（量化方案 ↔ 存储精度）在装配期一次性失败，不把不一致带进运行时。

#### 7.1.3 上下文绑定：`Context::from_profile`

**锚点**【src/pipeline/context.rs:131-138】

```rust
pub fn from_profile(profile: &crate::config::ProfileConfig) -> Self {
    let adapter = profile.active_adapter();
    Self::with_adapter(profile.device.device.clone(), profile.device.framework.clone(), adapter)
}
```

- `active_adapter()`：由档案构造 `FrameworkRegistry` 后按活动设备/框架 `resolve`【src/config/mod.rs:218-221】；解析失败适配为 `None`，上下文按裸设备/框架绑定。
- `with_adapter`：流队列初始为空、内存池为默认簿籍、结果表为空【src/pipeline/context.rs:115-128】。

#### 7.1.4 注册表装配：`assemble_dispatcher`

**锚点**【src/pipeline/pipeline.rs:42-46】

1. `Dispatcher::from_profile(profile)`：批量灌入算子配置（签名/偏好/回退），不绑定内核【src/pipeline/dispatch/registry.rs:98-102,121-125】。
2. `register_reference(&mut dispatcher, profile.device.device.clone())`：登记 14 个主机参考内核为族回退【src/pipeline/reference/bridge.rs:77-99】。

**参考内核登记清单（事实）**：`RefMatmul / RefAdd / RefSub / RefMul / RefScale / RefSqrt / RefRecip / RefMaximum / RefSilu / RefRmsNorm / RefLayerNorm / RefSoftmax / RefGelu / RefEmbedding`【src/pipeline/reference/bridge.rs:81-94】；全部以 `F32` + `RowMajor` + `KernelStrategy::Reference` 登记【src/pipeline/reference/bridge.rs:78-79,68-70】。

#### 7.1.5 层调用：`run_one`

**锚点**【src/pipeline/pipeline.rs:52-61】

- 入参：`ctx: &Context`、`registry: &R`（`R: KernelRegistry + ?Sized`）、`op: OpKind`、`inputs: &[TensorView]`、`label: &str`。
- 逐行：`registry.run(op, ctx, inputs, RowMajor)` → `tensor::first_view(outs, label)` 取首输出。
- 设计考量：nn 层与优化器共用「选核 → 前向 → 取首视图」序列，避免两侧重复【src/pipeline/pipeline.rs:48-51】。

#### 7.1.6 选核执行：`Dispatcher::run`

**锚点**【src/pipeline/dispatch/registry.rs:317-336】

1. `input_dtype(inputs)`：取首输入精度，空输入按 F32 兜底【324】【459-461】。
2. `kind_candidates(kind, ctx.device(), dtype, layout, inputs)` 解析候选：
   - 构造 `OpKey{kind, device, dtype, layout}`【171-176】。
   - 配置策略链：`config_by_kind(&kind)` 取算子配置，空则 `[Reference]`【177-180】。
   - 精确键候选 `exact.list(&key)` 经 `ordered` 排序；族回退 `exact.fallback(&kind)`【181-186】。
3. 精确候选非空 → `run_any` 依次尝试；否则取族回退，无回退报 `Dispatch`【327-335】。

#### 7.1.7 排序与顺延：`ordered` / `run_any`

**锚点**【src/pipeline/dispatch/registry.rs:440-456】【371-388】

- `ordered`：先按策略链位次 `strategy_rank`，同位次再按 `autotune_cost` 升序；未列入链的档位排最后【446-454】。
- `run_any`：遍历候选，**首个成功即返回**；全部失败保留末一个错误【376-387】。

#### 7.1.8 桥接执行：`HostKernel::forward`

**锚点**【src/pipeline/reference/bridge.rs:41-61】

- 逐行：读首输入精度；`F32 => run_typed::<f32>`、`F64 => run_typed::<f64>`；其余精度报 `UnsupportedDtype`【51-55】。
- `adjoint()` 透传参考内核挂出的伴随【58-60】。
- 下游：`ReferenceKernel::run_typed`（内部 trait，泛型单态主机实现）【src/pipeline/reference/kernels.rs:19-36】。

**链路 A 结论（事实）**：该链路在仓内可跑通的最远端是「主机 F32/F64 参考回退内核」；设备/库内核、窄化精度与量化类型在桥接边界显式拒绝，不静默降级【src/pipeline/reference/mod.rs:9-10】。

### 7.2 链路 B：推理引擎单步调度（含桩边界）

#### 7.2.1 请求接入：`Engine::submit`

**锚点**【src/engine/mod.rs:125-132】

1. `tokenizer.encode(prompt)?`：文本 → token id 序列；`Tokenizer` 为 trait 对象，仓内无具体实现【src/engine/tokenizer.rs:5-11】。
2. `id = next_id; next_id += 1`：自增请求号【127-128】。
3. `Request::new(id, prompt_ids, sampling.max_new_tokens, sampling)` 构造等待态请求【129】【src/engine/request.rs:34-45】。
4. `scheduler.submit(req)` 入等待队列【130】。

#### 7.2.2 单步主流程：`Engine::step`

**锚点**【src/engine/mod.rs:140-178】逐行拆解：

1. **调度**：`let batch: Batch = self.scheduler.schedule(&self.kv);`【141】。
2. **Prefill 分配**：遍历 `batch.prefill`，`get_mut(id)` 命中后 `kv.alloc(id, req.prompt.len())?`【144-148】。
3. **前向桩边界**：`let _ = &batch;`【151】——**未调用 `pipeline.forward`，未产出 logits**；注释「真实 logits 由 pipeline 产出；此处为执行边界」【150】。
4. **采样回填桩边界**：遍历 `batch.all`；`let _ = req.sampling.clone();`【160】——**未调用 `sampler.sample`**；`req.is_finished()` 成立时释放 KV 并推入占位 `EngineOutput{token: 0, text: "", finished: true}`【162-170】。`Request::append_token`【src/engine/request.rs:56-58】在本链路未被调用。
5. **回收**：`take_finished()` 取出结束请求，逐个 `kv.free`【174-176】。

#### 7.2.3 调度策略：`Scheduler::schedule`

**锚点**【src/engine/scheduler.rs:83-149】

1. 续算 draining：running 中已结束的置 `Finished` 入 `finished`；其余置 `Running` 进 `decode`【87-97】。
2. 策略排序：`Fcfs` 不动；`Priority` 按 `priority` 降序；`CacheAwareLongestPrefix` 按 `prefix_match_len` 逆序【100-113】。
3. 预算准入：`fits_batch`（running+prefill < max_batch）、`fits_budget`（`used_tokens + prompt.len() <= token_budget`）、`kv.available() > 0` 三者同时满足才进 `prefill`，否则留 `remaining_waiting`【121-137】。
4. 产出 `Batch{prefill, decode, all}`【142-148】。

#### 7.2.4 KV 块分配：`PagedKvManager::alloc`

**锚点**【src/engine/paged_kv.rs:78-99】

1. 条目 `or_default()`；`filled.checked_add(tokens)` 溢出报 `InvalidState`【79-83】。
2. `needed_blocks = next.div_ceil(block_size)`【84】；`block_bytes()` 走 checked 链【85】。
3. 块表不足时从 `pool.free` 弹块，空池报 `OutOfMemory`；登记引用计数 1，推入块表【88-96】。
4. 回填 `filled`【97】。`fork`（引用计数 +1）【102-113】、`free`（计数归零归还）【116-127】为配套语义。

#### 7.2.5 桩边界与问题点（事实）

- 可用显存估算固定下限 1 GiB：`usable_bytes = 1024*1024*1024`，未减权重/激活，未读 `gpu_memory_utilization`【src/engine/mod.rs:119-121】。
- 前向未接 `pipeline`；采样未接 `sampler`；输出 token 恒为占位 0【src/engine/mod.rs:150-170】。
- `Engine` 标注 `#[allow(dead_code)]`，`weights`/`sampler` 字段在当前 `step` 内未参与计算【src/engine/mod.rs:32,38,40】。

### 7.3 链路 C：反向自动微分 → 优化器步

#### 7.3.1 图登记：`record` / `record_leaf` / `set_root`

**锚点**【src/train/autodiff.rs:46-78】

- `record(func, inputs, saved)`：普通算子节点，`id = nodes.len()`，`leaf_param: None`【46-61】。
- `record_leaf(param_name)`：叶子累积节点，`func: Box::new(AccumulateGrad)`，`leaf_param: Some`【64-74】。
- `set_root(edge)`：登记损失根边【76-78】。

#### 7.3.2 反向传播：`GradGraph::backward`

**锚点**【src/train/autodiff.rs:81-121】逐行：

1. 入参：`root_grad: &[TensorView]`、`params: &mut ParameterSet`、`_ctx: &Context`（**ctx 未使用**【85】）。
2. `grads: HashMap<usize, Vec<Vec<TensorView>>>`：节点 id → 各槽位上游梯度列表【88】。
3. 根种子：`roots` 与 `root_grad` 配对写入对应槽位【89-92】。
4. **逆序遍历** `nodes.iter().rev()`：节点按登记序排列，逆序即反向拓扑序【94】。
5. 取本节点入边梯度，经 `accumulate` 合并【95-99】。
6. 叶子分支：`leaf_param` 命中时，从 `params.get_mut` 取参数，**取合并后首份梯度** `set_grad(Some(g))`，不再向下游传【101-108】。
7. 普通分支：`node.func.apply(&grad_out, &node.saved)?` 得各输入梯度；按入边槽位塞回上游节点【111-118】。

#### 7.3.3 梯度合并：`accumulate`（占位）

**锚点**【src/train/autodiff.rs:142-146】

- 语义：`list.into_iter().next()`——**多路径汇聚时只保留首份梯度，其余丢弃**；空分支报 `InvalidState`。
- 注释明示「骨架阶段保留首份，逐元素加法由注册内核完成」【141】。

#### 7.3.4 优化器步：`Optimizer::step`

**锚点**【src/train/optimizer.rs:33-46】

- trait 契约：`step(params, ctx, registry)`；`zero_grad` 默认走 `zero_grad_all`；`name`。
- 实现侧：`Sgd`【103】/ `AdamW`【231】持有状态缓冲，逐元素更新经注册表派发（`scale_view` 走 `OpKind::Scale`【63-72】），优化器只持状态生命周期与偏差校正，不直接操作设备字节。
- **关联事实**：`Parameter::set_grad` 为覆盖写，不在参数内相加【src/prof/parameter.rs:62-65】；`ParameterSet::validate_shapes` 占位返回 `Ok(())`【src/prof/parameter.rs:117-119】。

---

## 八、整体设计评价与优化建议（强化版）

### 8.1 架构综合评分（10 分制）

| 维度 | 得分 | 评分依据（锚点） | 主要扣分点 |
| --- | --- | --- | --- |
| 可维护性 | **7.5** | 分层单向依赖清晰【src/lib.rs:3-58】；统一 `FrameError/Result` 通道【src/std/error.rs:7-39】；模块注释与职责口径齐备；配置/算子/分派边界命名一致 | 占位逻辑散落在多模块且以注释标记；`Context` 职责偏宽【src/pipeline/context.rs:99-106】；反查为线性扫描 |
| 可扩展性 | **8.0** | 注册表 + trait 端口覆盖内核/适配/格式/优化器/采样/遍【6.1-6.3】；`OpKind::Custom` 开放扩展名【src/prof/operator.rs:48】；六栈 feature 门控预留【Cargo.toml:25-32】 | `OpKind` 内置族为封闭枚举；后端抽象关联面薄；配置无 env/CLI 覆写通道；单态后端核心无实现挂接 |
| 可测试性 | **7.0** | 自研 `rstest!` 登记入口 + 共享夹具【src/test.rs:19-27,51-107】；`testkit` 按 unit/prop/fuzz/e2e/bench/iai/cov 分层单向依赖【testkit/src/lib.rs:25-37】；参考 oracle 内核 + 比对报告【src/pipeline/reference/mod.rs:58-355】【src/pipeline/compare.rs:29-65】 | `rstest!` 丢弃入参；占位边界（前向/采样/权重回填/形状校验）不可测；无具体后端实现可端到端验证 |
| 性能 | **5.5** | 视图 `Arc<Storage>` 零拷贝【src/storage.rs:1-2】；形状/数量走 checked 算术【src/std/shape.rs:49】；release `opt-level=3` + thin LTO【Cargo.toml:19-21】；策略位次 + 代价排序预留【registry.rs:440-456】 | 主路径为 `dyn` vtable 分派；内存池仅簿籍、上限占位【src/pipeline/context.rs:85-88】；无真实设备内核；`autotune_cost` 默认 0【contract.rs:66-68】；梯度未做逐元素累加 |
| **总得分** | **7.0** | 四维算术均值：(7.5+8.0+7.0+5.5)/4 = 7.0 | 架构契约设计成熟度高于执行落地成熟度 |

**【推断】** 评分反映的是「骨架契约层」质量：抽象与扩展设计接近目标态，执行/性能兑现受 P2 占位约束，不能据此判断真实后端性能。

### 8.2 核心设计亮点

#### 亮点 1：擦除态与单态双层分离，装配桥收口类型转换

- **设计思路**：编译期核心 `KernelOp<B: Backend, E: Scalar>` / `Forward<B,E>` 保留后端与精度类型检查【src/prof/operator.rs:227】【src/prof/module.rs:81】；注册表侧只暴露擦除签名 `Operator::forward(&dyn ExecutionContext, &[TensorView])`【src/pipeline/dispatch/contract.rs:22-45】；两侧由 `HostKernel<H>` 这类装配桥在边界恢复/擦除类型【src/pipeline/reference/bridge.rs:22-39】。
- **价值**：既保住 Rust 泛型零成本与类型安全，又不破坏注册表的对象安全；新增后端时上层 vtable 签名不变。`ExecutableKernel` 对任意 `Operator` blanket 实现，图产物可直接持 `dyn ExecutableKernel`【src/pipeline/dispatch/contract.rs:73-81】。

#### 亮点 2：档案配置强校验闭环，配置与业务逻辑分离

- **设计思路**：配置为纯数据结构体；子配置各自实现 `Config::validate`【src/config/mod.rs:41】；装配期 `resolve` 串联子校验 + 跨配置对账（量化方案 ↔ 存储精度）【src/config/mod.rs:162-177】；档案键白名单拒绝拼写漂移【src/std/toml.rs:148】；meta 段 schema 版本核对，拒绝未来/过期档案【src/config/meta.rs:12-33】。
- **价值**：不一致配置在装配期失败，不把矛盾带进执行期；新增算子档位只需追加档案条目与配置字段，不改分派代码路径。

#### 亮点 3：参考 oracle 回退 + 分层对拍测试体系

- **设计思路**：14 族主机朴素参考内核作为策略链末位回退，同输入可复算【src/pipeline/reference/bridge.rs:73-99】；伴随函数随参考内核挂出，前向/反向共用同一算子族标识【src/prof/operator.rs:213-220】；`testkit` 提供属性/模糊/e2e/基准/覆盖分层与基线容差裁决【testkit/src/lib.rs:6-17】；比对按 `|a-e| ≤ atol + rtol·|e|` 出报告【src/pipeline/compare.rs:74-80】。
- **价值**：后端内核落地后可直接与 oracle 对拍定位数值偏差；e2e 回路把档案→画像→上下文→调度器→图→VM 串成可复跑路径【testkit/src/e2e.rs:43-90】。

### 8.3 核心设计缺陷（按严重程度排序）

#### D1 执行主链路多处占位，端到端当前不可运行（严重）

- **根因**：项目自述骨架阶段，设备执行/显存/权重回填等边界以注释桩替代【src/engine/mod.rs:150,159】【testkit/src/lib.rs:22-23】。
- **证据与负面影响**：
  - 前向未接通：`let _ = &batch;`，无 logits 产出【src/engine/mod.rs:151】；采样未调用，token 恒 0【src/engine/mod.rs:160-169】。
  - 权重回填不写数据：`Module::load` 仅在形状相等时清梯度，未把 state dict 写回参数张量【src/prof/module.rs:54-69】。
  - 形状校验空钩：`ParameterSet::validate_shapes` 直接 `Ok(())`【src/prof/parameter.rs:117-119】。
  - 资源估算占位：内存池上限 `usize::MAX/4`【src/pipeline/context.rs:85-88】；KV 可用显存固定 1 GiB【src/engine/mod.rs:119-121】；原生句柄返回零值占位【src/device/framework.rs:149】。
- **触发场景**：真实模型请求、权重加载、设备显存约束、窄化精度/量化路径。
- **替代方案对比**：
  - 方案 A（推荐 P0 标注 + P1 落地）：先在桩边界补 `NotImplemented` 显式错误与单元断言，避免静默成功；再按链路 A→B→C 顺序补实现。改动小，可观测性立即提升。
  - 方案 B（接口先行）：把桩边界提升为 trait 方法（如 `Executor::forward`），以 `StubExecutor` 实现占位。结构更稳，但在当前后端未定时增加一层间接，前期成本较高。

#### D2 泛型后端核心无具体实现，单态路径悬空（严重）

- **根因**：`Backend` 仅定义关联类型与 `device_id`；仓内除 `#[cfg(test)]` 测试桩后端外无具体 `Backend` 实现【src/tensor.rs:175-190,261】；`KernelOp`/`Forward` 无挂载实例。
- **负面影响**：类型系统预留的编译期后端/精度检查在当前不参与装配；单态→dyn 桥只有参考内核一侧被验证；新增真实后端时缺少可参照的闭环样例。
- **触发场景**：接入 CUDA/Metal/CPU 原生后端、编译期精度/秩校验生效。
- **替代方案对比**：
  - 方案 A（推荐 P1）：先落一个 CPU `NativeBackend` 实现 `Backend` 关联类型 + 若干 `KernelOp`，经装配桥注册进 `Dispatcher`，跑通单态→dyn 闭环后再扩设备栈。
  - 方案 B（直接做多后端）：并行定义多后端 trait 实现。隔离性好，但在第一批内核未稳定前重复投入，回归面大。

#### D3 多路径梯度汇聚语义不完整（中高）

- **根因**：`accumulate` 只取首份梯度【src/train/autodiff.rs:142-146】；`Parameter::set_grad` 覆盖写【src/prof/parameter.rs:62-65】。
- **负面影响**：同一参数被多条上游路径使用时，其余梯度被静默丢弃，反向结果错误且不报错。
- **触发场景**：残差连接、共享权重（如 embedding 复用）、MoE 路由到同一参数。
- **替代方案对比**：
  - 方案 A（注册表加法）：经 `run_one(OpKind::Add, …)` 逐元素累加，与现有分派路径一致；优点是复用内核扩展位，缺点是多一次内核调用。
  - 方案 B（主机侧直加）：在 `AccumulateGrad` 内对主机视图直接元素相加；优点是路径短，缺点是设备侧梯度无法复用，后端落地后仍需重写。

#### D4 配置覆写通道与运行时更新缺失（中）

- **根因**：仅有「默认 → 档案 → 内存 overlay」结构合并【src/config/mod.rs:147-159】；无环境变量/命令行读取（`std::env` 仅见于测试临时目录）；无热更新/监听机制。
- **负面影响**：部署时按环境调设备/精度/预算必须改档案或重编译；配置变更无重载边界。
- **触发场景**：多机部署、调试期临时调整批大小/策略链、A/B 档位对比。
- **替代方案对比**：
  - 方案 A（推荐 P1）：在 `load_device_file` 之后叠加 env/CLI overlay 层，键名沿用档案字段；实现简单，与现有 `merge` 规则兼容。
  - 方案 B（配置服务化）：引入外部配置源 + 变更订阅。能力完整，但当前骨架阶段过重，属 P2。

#### D5 抽象接缝仍依赖具体 `Context`（中）

- **根因**：`Layer::forward` 第一形参为具体 `&Context`【src/nn/nn.rs:22-27】；`KernelRegistry::run/run_named` 形参同为 `&Context`【src/pipeline/dispatch/contract.rs:113,121】；中立接缝 `ExecutionContext` 只提供 `device()`【src/exec.rs:18-27】。
- **负面影响**：层与注册表无法脱离 `Context` 测试或替换执行上下文；中立 `ExecutionContext` 与具体 `Context` 之间存在双轨。
- **触发场景**：主机纯函数单测、远程/影子执行上下文、多上下文复用同一注册表。
- **替代方案对比**：
  - 方案 A（推荐 P0）：把接缝形参收窄为 `&dyn ExecutionContext`，`Context` 实现该 trait；注册表只读 device/能力所需信息。改动集中在 trait 签名。
  - 方案 B（上下文泛型化）：`Layer::forward<C: ExecutionContext>` 泛型分派。类型更紧，但与 `dyn KernelRegistry` 的擦除边界混用，对象安全需额外处理。

#### D6 身份与配置反查为线性扫描，键设计粒度不足（中）

- **根因**：`DeviceArchive::find` 仅按 `kind + vendor` 匹配，型号留待探测回填【src/device/registry.rs:121-127】；`config_by_kind` 用 `values().find` 线性反查【src/pipeline/dispatch/registry.rs:191-193】；`get/get_mut` 参数按名线性 `find`【src/prof/parameter.rs:106-111】。
- **负面影响**：设备条目/算子配置/参数规模增大后选核与装载 O(n)；同厂商多型号设备无法在目录层精确区分。
- **触发场景**：多设备档案、大算子清单、参数量百万级 state dict。
- **替代方案对比**：
  - 方案 A（推荐 P0/P1）：为 `OpKind → 算子配置名`、参数名 → 索引建 `HashMap`；设备键补型号段。索引维护成本低，查询降为 O(1)。
  - 方案 B（保持线性 + 注释规模假设）：接受骨架期规模，仅标注复杂度。零改动，但后续重构时索引结构要补建。

#### D7 测试宏丢弃用例入参（中低）

- **根因**：`rstest!` 把参数展开为 `let _ = ($( $arg ),*);` 后接 body，参数不进入函数形参【src/test.rs:21-27】。
- **负面影响**：参数化用例无法按入参驱动；宏注释声称「参数由调用方字面量直接传入」【src/test.rs:4】，与实现不符；属性/边界数据无法透传到断言。
- **触发场景**：表驱动用例、多形状/多精度矩阵测试。
- **替代方案对比**：
  - 方案 A（宏透传形参）：将参数列表展开为 `fn $name($( $arg:expr ),*)`；需统一调用方括号语法。
  - 方案 B（宏闭包捕获）：body 以闭包形式持有参数；不改签名，但闭包生命周期与断言失败位置需处理。

#### D8 `OpKind` 双映射手写，与 `name_enum!` 宏并存且开放名无冲突校验（中低）

- **根因**：`as_str`/`from_name` 为手写双 match【src/prof/operator.rs:53-114】；仓内已有 `name_enum!` 单元枚举同源映射宏【src/std/name.rs:17-36】；`Custom(String)` 与内置名碰撞时无校验。
- **负面影响**：新增内置族需同步两处 match，易漏同步；`Custom` 名与内置名相同时解析语义依赖 `from_name` 兜底顺序。
- **触发场景**：新增内置算子、档案声明自定义算子名与内置族重名。
- **替代方案对比**：
  - 方案 A（推荐 P1）：无载荷变体改由 `name_enum!` 生成，仅 `Custom` 保留手写；解析层加内置/自定义名冲突拒绝。
  - 方案 B（保持手写 + 一致性测试）：补一条遍历枚举双向 round-trip 测试。改动最小，但未消除漏同步风险。

#### D9 `Context` 职责过宽（中低）

- **根因**：单结构体持有设备、框架、适配、流队列、内存池、结果表六类状态【src/pipeline/context.rs:99-106】。
- **负面影响**：资源管理、结果缓存、设备绑定三类变更相互牵连；单测时需构造完整上下文。
- **替代方案对比**：
  - 方案 A（推荐 P1）：拆为 `DeviceContext`（设备/框架/适配）、`ResourceHub`（流/池）、`ResultStore`（结果表），`Context` 聚合三者。
  - 方案 B（保持聚合 + 只读访问器收敛）：不拆结构，仅把可变资源访问收敛到独立方法。改动小，但职责边界仍在同一类型内。

#### D10 内存池 / 句柄簿籍与真实资源脱节（低，属 P2 落地项）

- **根因**：`MemoryPool` 只记 `allocated_bytes` 与槽位号，无真实指针/VA【src/pipeline/context.rs:46-79】；`Foreign { opaque: usize }` 与 `NativeHandle { raw: usize }` 为占位【src/storage.rs:129-130】【src/device/framework.rs:104-108】。
- **负面影响**：池复用/释放语义在主机簿籍层成立，接设备内存后需重做对齐、回收与别名校验。
- **替代方案对比**：
  - 方案 A（P2 随后端落地）：簿籍接口保留，真实分配下沉到 `FrameworkAdapter`/后端内存 trait。
  - 方案 B（先抽内存 trait）：现在就定义 `MemoryAllocator` 端口，簿籍与设备实现分离。前置投入大，但后端接入时改动小。

### 8.4 SOLID 原则逐条审计

| 原则 | 评级 | 代码例证 |
| --- | --- | --- |
| 单一职责 SRP | **良好** | `prof`（算子/模块/参数）、`pipeline`（分派/上下文/参考内核）、`weight`（包/源/清单/溯源）分域清晰【1.3 模块树】；扣分项：`Context` 六类状态同聚【D9】，`Engine` 门面聚合可接受但子装配未拆分【src/engine/mod.rs:33-42】。 |
| 开闭原则 OCP | **良好** | 新内核实现 `Kernel` 后注册即可被选中，上层 trait 签名不变【src/pipeline/dispatch/contract.rs:3-5】【registry.rs:104-109】；扣分项：内置算子族 `OpKind` 封闭，新族需改枚举与双映射【D8】；后端能力扩展受限于薄 `Backend` 定义【D2】。 |
| 里氏替换 LSP | **优秀** | `Kernel` 继承 `Operator` 且不违背默认约定【contract.rs:57-69】；`ExecutableKernel` blanket 适配任意 `Operator`【contract.rs:73-81】；参考内核、未来厂商内核均可替换同一注册表条目；源码未观察到覆写默认方法后破坏契约的实现。 |
| 接口隔离 ISP | **一般偏良** | 擦除 `Operator` 与单态 `KernelOp` 分接口，避免后端张量泄漏到 vtable【prof/operator.rs:222-226】；扣分项：`Communicator` 单 trait 含 9 个方法【src/comm.rs:21】，只用集合通信子集的实现需空实现；`Layer` 固定单输入单输出【src/nn/nn.rs:21】，多输入算子只能绕到 `run_one`。 |
| 依赖倒置 DIP | **良好** | 上层依赖 `dyn KernelRegistry`/`dyn Sampler`/`dyn Tokenizer`/`dyn FrameworkAdapter` 抽象【src/pipeline/pipeline.rs:69】【src/engine/mod.rs:38-39】；扣分项：`Layer` 与注册表便捷执行仍依赖具体 `Context`【D5】，中立 `ExecutionContext` 未贯穿接缝。 |

### 8.5 分级重构方案

#### P0 高优先级：改动小、收益大

**P0-1 配置/身份反查索引化**

- 现状：`config_by_kind` 线性 `values().find`【registry.rs:191-193】。
- 改造思路：`Dispatcher` 增加 `kind_index: HashMap<OpKind, String>`，`register_config` 时写入族 → 配置名映射；查询改索引命中。

```rust
// 示意：注册时同步索引
fn register_config(&mut self, config: OperatorConfig) {
    self.kind_index.insert(config.kind(), config.name.clone());
    self.op_configs.insert(config.name.clone(), config);
}
fn config_by_kind(&self, kind: &OpKind) -> Option<&OperatorConfig> {
    self.kind_index.get(&kind).and_then(|name| self.op_configs.get(name))
}
```

- 收益：选核配置查询 O(1)；不改变公开 trait。
- 备选：保持线性仅加规模注释（方案 B，见 D6）。

**P0-2 测试宏参数透传**

- 现状：入参被 `let _ = (...)` 丢弃【test.rs:21-27】。
- 改造思路：参数列表展开为测试函数形参，body 直接使用；保持 `#[test]` 单一入口约束。

```rust
#[macro_export]
macro_rules! rstest {
    ($name:ident, [$( $arg:expr ),*] $body:block) => {
        #[test]
        fn $name($( $arg:expr ),*) { $body }
    };
}
```

- 注意：需同步核对既有用例第二括号实参类型；若调用方语义为「夹具数组」，方案 B（闭包捕获）改动更小，见 D7。

**P0-3 接缝去具体 `Context`**

- 现状：`Layer::forward` / `KernelRegistry::run` 接 `&Context`【nn.rs:24】【contract.rs:113,121】。
- 改造思路：形参改为 `&dyn ExecutionContext`；`Context` 补实现能力查询所需方法；`run_one` 入参同步收窄。

```rust
fn forward(&self, ctx: &dyn ExecutionContext, registry: &dyn KernelRegistry,
           x: &TensorView) -> Result<TensorView>;
```

- 收益：层/注册表可独立于上下文做单测；消除双轨上下文。
- 备选：上下文泛型化（方案 B，见 D5），对象安全需单独评估。

**P0-4 梯度汇聚补语义或显式失败**

- 现状：`accumulate` 取首份【autodiff.rs:142-146】。
- 改造思路（方案 A）：同槽位多份梯度经 `OpKind::Add` 累加；在加法内核落地前，多于一份时返回 `NotImplemented` 而非静默丢弃。

```rust
fn accumulate(list: Vec<TensorView>, registry: &dyn KernelRegistry,
              ctx: &Context) -> Result<TensorView> {
    let mut it = list.into_iter();
    let first = it.next().ok_or_else(|| /* empty branch */)?;
    match it.next() {
        None => Ok(first),
        Some(second) => /* 经注册表 Add 累加，余者续加 */
    }
}
```

- 备选：主机侧直加（方案 B，见 D3），后端落地后再替换。

#### P1 中优先级：模块级重构

**P1-1 落地 CPU NativeBackend 闭环**

- 目标：验证单态核心 → 擦除桥 → 注册表全链路。
- 重构后结构：

```text
Backend (trait, tensor.rs:175)
 └─ NativeCpuBackend            关联 Buffer/Tensor<E>
KernelOp<NativeCpu, E>          若干 CPU 单态内核
   └─ 通过装配桥 → Arc<dyn Kernel> → Dispatcher
```

- 核心接口：补齐 `Backend` 分配/视图转换关联面；桥接适配器接收 `KernelOp` 产出 `B::Tensor<E>` 并降为 `TensorView`；参考内核保留为 oracle 回退。
- 风险：`Backend` 关联类型约束需一次定稳，避免后续设备栈返工；建议先只覆盖 F32 逐元素与 matmul 族。

**P1-2 拆分 `Context` 职责**

- 重构后：`DeviceContext`（设备/框架/适配/能力）、`ResourceHub`（StreamQueue/MemoryPool）、`ResultStore`（结果表）；`Context` 聚合三者并实现 `ExecutionContext`。
- 收益：资源管理与结果缓存独立演化；流/池可单独替换测试。
- 备选：保持聚合结构、仅收敛访问器（方案 B，见 D9）。

**P1-3 配置 overlay 通道补齐**

- 层级：`Default → 档案 → 环境变量 → CLI 覆写`；合并规则复用现有 `merge`/`overlay`【config/operator.rs:367-415】。
- 边界：加载后仍走 `resolve` 校验；运行期不可变，热更新留 P2。
- 风险：env/CLI 键名与档案字段需建立映射表，避免拼写漂移。

#### P2 长期优化：架构级演进

**P2-1 设备 FFI 与资源探测**

- 路线：`FrameworkAdapter::native_handle/capability` 从零句柄占位落到真实库探测；内存池对齐/回收下沉到后端内存端口；`estimate_blocks` 改由 profiling forward + 权重/激活占用推导。
- 风险：FFI 生命周期（句柄释放、线程约束）需与 `Arc`/`Send/Sync` 约定对齐；跨平台库探测失败路径要回退参考档。

**P2-2 tile DSL 接入分派**

- 路线：`TileLowering::lower` 产物对接 `Kernel` 注册；`TilePrimitiveKernel` 挂入按名注册表。
- 风险：IR 校验、目标后端 lowering 质量与回退策略需在落地前定口径。

**P2-3 图编译缓存与执行复用**

- 现状：`DevicePipeline::forward` 每次构造 `VMExecutor`，注释标注真实实现复用 `Executable`【src/pipeline/pipeline.rs:112-115】。
- 路线：编译产物按图指纹缓存；指令寄存器帧与内核绑定结果复用。

**P2-4 通信拓扑与并行分组**

- 路线：`Communicator` 按并行维度（数据/张量/流水线）分组实例化；调度器与流水线阶段经通信组传递激活【src/pipeline/pipeline.rs:117-124】。
- 风险：跨 rank 失败语义、超时与降级策略在骨架期未定义，需随分布式落地补齐。

### 8.6 四维总结

- **可维护性**：分层、错误通道、命名与注释基础好；主要债务是占位散点与个别宽职责类型。
- **可扩展性**：注册表/trait 端口覆盖主要扩展面；下一步短板是内置族封闭、后端抽象偏薄、配置通道不全。
- **可测试性**：测试基座分层与 oracle 对拍设计到位；先修宏参数透传与桩边界显式失败，再随后端闭环补端到端用例。
- **性能**：零拷贝与编译期优化预留到位；真实性能取决于 P2 后端内核、内存池落地与选核代价模型，当前不得据骨架路径下性能结论。

> 本报告所有结论均可回溯至上述锚点；凡标注「源码未明确体现」「基于代码推测」处，均不作为已落地事实认定。



