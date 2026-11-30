# llm2 全维度架构与设计审计报告

> 审计对象：本机工程目录 `/Users/fei/Documents/llm`（crate 名 `llm2`，`Cargo.toml:2`）。
> 审计方法：仅遍历本仓 `src/`、`testkit/`、`xtask/`、`.cargo/` 内源码与随仓档案；结论锚定到源码行号。未引用任何外部官方文档；凡代码未直接体现的设计意图，均标注「源码未明确体现」或「基于代码推测」。
> 证据分级：**【事实】**= 源码可直接核对的代码内容；**【推断】**= 由代码证据推导的判断；**【占位】**= 源码注释或结构显式声明为骨架 / P2 待落地。
> 规模基线：`src + testkit + xtask` Rust 源码合计 **25,352 行**（`wc -l` 实测）。

---

## 零、全局符号总览表

> 「被依赖次数」按**引用该符号的 `src/` 文件数**统计（`grep -rl` 口径，含 `use`、类型标注；数字为事实基线，不含测试夹具与纯文档注释文件）。

| 符号类型 | 符号名称 | 所在文件 | 核心职责 | 被依赖次数 |
|---|---|---|---|---|
| 错误类型 | `FrameError` | `src/std/error.rs:7` | 统一领域错误枚举（形状 / 派发 / 精度 / 设备 / 格式 / OOM / 未找到 / 不变量 / 未实现 / 内部） | 57（`Result` 链接口径） |
| 结果别名 | `Result<T>` | `src/std/error.rs:39` | 全仓跨层返回值别名 `Result<T, FrameError>` | 57 |
| 标量 trait | `Scalar` | `src/std/scalar.rs:24` | 元素类型基座：`Copy+Default+Send+Sync+'static` + 关联 `DTYPE` | 13 |
| 数值 trait | `Numeric` / `Arithmetic` / `Comparable` / `Float` | `src/std/scalar.rs:42,47,66` | 加法乘法 / 四则取余取负 / 序比较 / 浮点数学能力分层 | 6 |
| 形状 | `Shape` | `src/std/shape.rs:12` | 维度向量 + 逐维越界校验 + numel 受控溢出计算 | 21 |
| 布局 | `MemoryLayout` | `src/std/shape.rs:133` | 行主序 / 列主序 / 分块布局闭集 | 10 |
| 步长 | `Strides` | `src/std/shape.rs:161` | 行 / 列主序步长推导、偏移计算与连续性判定 | 8 |
| 块尺寸 | `BlockTile` | `src/std/shape.rs:115` | M/N/K 二维/三维 tile 尺寸值对象 | 2 |
| 精度枚举 | `DType` | `src/dtype/dtype.rs:9` | 27 种浮点 / 整型 / 块量化精度闭集 | 40 |
| 量化编解码 trait | `QuantCodec` | `src/dtype/codec.rs:18` | 块量化编解码契约：块长 / 块字节 / 解包 | 4 |
| 量化注册表 | `codec()` | `src/dtype/codec.rs:106` | `DType -> &'static dyn QuantCodec` 静态闭集查表 | 5 |
| 存储 | `Storage` | `src/storage.rs:147` | 设备/精度/对齐/块类型 + 主机字节视图 | 17 |
| 存储种类 | `StorageKind` | `src/storage.rs:120` | 主机字节 / mmap / 设备外存枚举 | 3 |
| mmap 块 | `MmapBlock` | `src/storage.rs:41` | 文件映射内存块，显式 `Send/Sync` 实现 | 2 |
| 后端 trait | `Backend` | `src/tensor.rs:175` | 后端关联类型 `Buffer` / `Tensor<E>` + 设备号 | 6 |
| 后端张量 trait | `BackendTensorLike<E>` | `src/tensor.rs:160` | 后端张量到擦除视图的出口约束 | 3 |
| 擦除视图 | `TensorView` | `src/tensor.rs:17` | 跨后端边界的形状/步长/精度/设备/存储句柄 | 32 |
| 定型张量 | `TypedTensor<const R, E>` | `src/tensor.rs:191` | 编译期秩标量 + 精度的包装 | 2 |
| 后端张量包装 | `BackendTensor<B>` | `src/tensor.rs:231` | 按后端参数化的视图包装 | 2 |
| CPU 后端 | `CpuBackend` / `CpuTensor<E>` | `src/tensor.rs:279` | 主机参考后端 `Backend` 实现 | 2 |
| 设备种类 | `DeviceKind` | `src/device/device.rs:9` | CPU/GPU/NPU/APU/加速器闭集 | 4 |
| 设备标识 | `DeviceId` | `src/device/device.rs:101` | 种类 + 厂商 + 索引，可解析可比较 | 13 |
| ISA 偏好 | `IsaPreference` | `src/device/device.rs:41` | 自动 / 厂商 / 指令集偏好枚举 | 4 |
| 框架标识 | `Framework` | `src/device/framework.rs:25` | 原生 / 厂商框架名值对象 | 6 |
| 能力画像 | `Capability` / `CapabilityFlag` | `src/device/framework.rs:63,88` | 浮点/FP8/INT8/tensor-core 能力标志集合 | 5 |
| 原生句柄 | `NativeHandle` | `src/device/framework.rs:106` | 后端不透明句柄占位 | 2 |
| 框架适配 trait | `FrameworkAdapter` | `src/device/framework.rs:111` | 框架端口：是否管理设备 / 句柄 / 能力画像 | 4 |
| 框架注册表 | `FrameworkRegistry` | `src/device/framework.rs:195` | 启动期装入适配、按设备解析 `Arc<dyn FrameworkAdapter>` | 3 |
| 设备配置 | `DeviceConfig` | `src/device/registry.rs:23` | 活动设备 / 框架选型配置 | 3 |
| 设备档案条目 | `DeviceEntry` | `src/device/registry.rs:42` | 厂商/型号/框架/ISA/精度/加速器画像 | 3 |
| 设备档案 | `DeviceArchive` | `src/device/registry.rs:83` | 设备条目集合：查表 / 分组 / 校验 / overlay 合并 | 4 |
| 配置校验 trait | `Config` | `src/config/mod.rs:41` | 子配置 `validate()` 不变量契约 | 8 |
| 顶层画像 | `ProfileConfig` | `src/config/mod.rs:135` | 设备/精度/并行/量化/引擎/算子清单/档案/压缩聚合 | 5 |
| 算子配置 | `OperatorConfig` | `src/config/operator.rs:291` | 签名/精度/能力/策略/偏好/回退链/容差/基准档 | 5 |
| 算子集配置 | `OperatorSetConfig` | `src/config/operator.rs:345` | 算子清单：按名合并 / 校验唯一性与回退可解析 | 4 |
| 签名画像 | `TensorSpec` | `src/config/operator.rs:14` | 秩/维度/精度/布局纯判定画像 | 3 |
| 容差 | `ToleranceSpec` | `src/config/operator.rs:56` | `atol/rtol` + 精度分级默认档 | 3 |
| 资格谓词 | `KernelEligibility` | `src/config/operator.rs:156` | 精度/布局/形状下界/能力逐项过滤与归因 | 3 |
| 策略档位 | `KernelStrategy` | `src/config/operator.rs:213` | 参考 / 向量化 / BLAS / 厂商 | 4 |
| 内核策略 | `KernelPolicy` | `src/config/operator.rs:233` | 偏好链 / tile 尺寸 / 线程 / ISA | 3 |
| 引擎预算 | `EngineConfig` | `src/config/profile.rs:11` | 批大小 / 序列长 / 块大小 / 显存利用率 / token 预算 | 2 |
| 精度配置 | `PrecisionConfig` | `src/config/profile.rs:63` | 计算 / 存储 / KV 缓存精度分离 | 2 |
| 并行配置 | `ParallelConfig` | `src/config/profile.rs:114` | 数据/张量/流水三维 rank/world | 3 |
| 量化配置 | `QuantConfig` / `QuantScheme` | `src/config/profile.rs:165,153` | 方案族 + group_size + 存储精度同族判定 | 2 |
| 算子族 | `OpKind` | `src/prof/operator.rs:15` | 25 内置族 + `Custom(String)` 扩展族 | 16 |
| 属性表 | `AttrMap` / `AttrValue` | `src/prof/operator.rs:127,119` | 类型化算子属性键值表 | 4 |
| 算子定义 | `OpDef` | `src/prof/operator.rs:188` | 族/名/输入输出形状/属性 | 5 |
| 反向契约 | `Adjoint` | `src/prof/operator.rs:213` | 局部反向函数：上游梯度 + 保存量 → 输入梯度 | 3 |
| 单态算子 trait | `KernelOp<B, E>` | `src/prof/operator.rs:227` | 编译期绑定后端与精度的前向契约 | 1 |
| 参数 | `Parameter` | `src/prof/parameter.rs:10` | 名 / 张量 / 可训练标志 / 梯度槽 | 5 |
| 参数集 | `ParameterSet` | `src/prof/parameter.rs:85` | 参数扁平集合 + 迭代 / 按名取 / 形状校验 | 4 |
| 模块 trait | `Module` | `src/prof/module.rs:12` | 参数树 / 子模块 / state dict / 按名回填 | 6 |
| 泛型前向 trait | `Forward<B, E>` | `src/prof/module.rs:81` | 单态后端张量前向契约 | 1 |
| 组合模块 | `ModuleTree` | `src/prof/module.rs:87` | 参数 + 子模块的通用组合节点 | 1 |
| 图节点 | `NodeId` / `Edge` / `Node` | `src/graph.rs:18,22,29` | IR 节点编号 / 输出槽边 / 节点定义 | 2 |
| 计算图 | `Graph` | `src/graph.rs:39` | 节点/边/输入输出/常量 + 拓扑序 + 裁剪 + 访问者 | 3 |
| 编译 Pass trait | `Pass` | `src/graph.rs:112` | 图变换阶段契约 | 1 |
| Pass 流水线 | `PassPipeline` | `src/graph.rs:118` | 顺序串联多个图变换 | 1 |
| 访问者 trait | `NodeVisitor` | `src/graph.rs:154` | 图节点遍历回调契约 | 2 |
| 计数访问者 | `KindCount` | `src/graph.rs:197` | 按算子族统计节点数 | 1 |
| 死分支消除 | `DeadBranchElimination` | `src/graph.rs:237` | 仅从输出可达的节点保留 | 1 |
| VM 指令 | `VMInstruction` | `src/graph.rs:269` | Call / Ret / Goto / If 指令集 | 1 |
| 编译产物 | `Executable` | `src/graph.rs:286` | 内核表 + 指令流 + 常量表 | 2 |
| 寄存器执行器 | `VMExecutor` | `src/graph.rs:313` | 帧 = 寄存器文件，逐条派发内核 | 2 |
| 执行上下文 trait | `ExecutionContext` | `src/exec.rs:18` | 中立设备标识访问接口 | 3 |
| 可执行内核 trait | `ExecutableKernel` | `src/exec.rs:27` | 图产物持有的擦除前向句柄 | 3 |
| 流 trait | `Stream` | `src/pipeline/context.rs:13` | 设备命令流抽象 | 1 |
| 流队列 | `StreamQueue` | `src/pipeline/context.rs:21` | 多流轮转 | 1 |
| 内存池 | `MemoryPool` | `src/pipeline/context.rs:46` | 槽位分配 / 释放 / 已分配字节统计 | 1 |
| 装配上下文 | `Context` | `src/pipeline/context.rs:99` | 设备/框架/适配/能力/流/池/结果槽聚合 | 13 |
| 擦除算子 trait | `Operator` | `src/pipeline/dispatch/contract.rs:22` | dyn 注册表可执行算子契约 + 可选 adjoint | 12 |
| 选核键 | `OpKey` | `src/pipeline/dispatch/contract.rs:49` | 族 + 设备 + 精度 + 布局 | 3 |
| 内核 trait | `Kernel` | `src/pipeline/dispatch/contract.rs:57` | 算子 + 键 + 策略档位 + 代价比价 | 23 |
| 注册表 trait | `KernelRegistry` | `src/pipeline/dispatch/contract.rs:88` | 选核 / 按名选核 / 执行 / 读配置抽象 | 7 |
| 派发器 | `Dispatcher` | `src/pipeline/dispatch/registry.rs:86` | 精确键表 + 按名表 + 配置表 + 候选排序 + 回退链 | 4 |
| 参考内核 trait | `ReferenceKernel` | `src/pipeline/reference/kernels.rs:21` | 主机参考内核：族 / 单态运行 / adjoint | 2 |
| 主机标量 trait | `HostScalar` | `src/pipeline/reference/host.rs:18` | `Float` + 小端编解码边界 | 2 |
| 数值比对 | `CompareReport` / `Mismatch` | `src/pipeline/compare.rs:29,16` | 双跑对拍报告与首个失配定位 | 2 |
| 层 trait | `Layer` | `src/nn/nn.rs:20` | `Module + Send + Sync` 模型层契约 | 3 |
| 线性层 | `Linear` | `src/nn/nn.rs:31` | 权重参数 + 输入/输出维 | 2 |
| 嵌入层 | `Embedding` | `src/nn/nn.rs:110` | 词表维度 + 权重 | 1 |
| 归一化 | `RmsNorm` / `LayerNorm` | `src/nn/nn.rs:165,215` | 权重 + eps | 1 |
| 激活 | `Softmax` / `Gelu` | `src/nn/nn.rs:265,299` | 无状态激活层 | 1 |
| 混合专家 MLP | `GatedMlp` | `src/nn/nn.rs:327` | gate/up/down 三线性组合 | 1 |
| 顺序容器 | `Sequential` | `src/nn/nn.rs:380` | 层序列组合 | 1 |
| 残差包裹 | `Residual` | `src/nn/nn.rs:447` | 内层 + 跳跃连接 | 1 |
| 通信 trait | `Communicator` | `src/comm.rs:21` | 集合通信 + 点对点 + 屏障 | 3 |
| 归约算子 | `ReduceOp` | `src/comm.rs:13` | Sum/Mean/Max/Min | 2 |
| 权重包 | `WeightBag` | `src/weight/mod.rs:381` | 命名条目集合 + 元数据 + 格式族 | 12 |
| 权重条目 | `WeightEntry` | `src/weight/mod.rs:239` | 视图 + 量化元 + 分片元 | 8 |
| 量化元 | `QuantMeta` | `src/weight/mod.rs:208` | 块长/块字节/组大小，由 codec 派生 | 2 |
| 分片元 | `ShardMeta` | `src/weight/mod.rs:232` | 切分维 + rank/world | 2 |
| 包度量 | `Metrics` | `src/weight/mod.rs:260` | 条目/参数/字节/参考体积/无损 + E8 裁决 | 2 |
| 格式族 | `FormatKind` / `Tier` | `src/weight/mod.rs:24,35` | 五格式族 + 接入档位 | 6 |
| 来源 trait | `Source` | `src/weight/source.rs:12` | 整份档案字节出口 | 1 |
| 读后端 trait | `Reader` | `src/weight/source.rs:52` | 零拷贝借条目字节 | 1 |
| 拷入后端 trait | `Loader` | `src/weight/source.rs:58` | 按需拷入调用方缓冲 | 1 |
| 格式契约 | `WeightFormat` | `src/format/mod.rs:107` | 读 / 写 / 格式族适配端口 | 2 |
| 请求状态 | `RequestState` | `src/engine/request.rs:7` | 等待/运行/等内存/完成/中止 | 1 |
| 请求 | `Request` | `src/engine/request.rs:20` | prompt/输出/上限/状态/优先级/采样 | 2 |
| 调度策略 | `SchedulePolicy` | `src/engine/scheduler.rs:14` | FCFS / 优先级 / 缓存感知最长前缀 | 1 |
| 调度器配置 | `SchedulerConfig` | `src/engine/scheduler.rs:24` | 批大小 / token 预算 / 策略 | 1 |
| 批次 | `Batch` | `src/engine/scheduler.rs:42` | prefill / decode / all 分组 | 1 |
| 调度器 | `Scheduler` | `src/engine/scheduler.rs:48` | 三态队列 + 策略排序 + 预算准入 | 1 |
| KV 池配置 | `PagedKvConfig` | `src/engine/paged_kv.rs:13` | 块长 / 层数 / 头维 | 1 |
| KV 管理器 | `PagedKvManager` | `src/engine/paged_kv.rs:53` | 块分配 / fork / 释放 / 槽位映射 | 1 |
| 采样配置 | `SamplingConfig` | `src/engine/sampler.rs:17` | 温度 / top-p / top-k / 种子 | 1 |
| 采样器 | `GreedySampler` / `TopPSampler` | `src/engine/sampler.rs:43,53` | 贪心 / top-p 采样 | 1 |
| 优化器 trait | `Optimizer` | `src/train/optimizer.rs:33` | step / zero_grad / name 契约 | 3 |
| SGD | `Sgd` / `SgdConfig` / `SgdState` | `src/train/optimizer.rs:103,77,99` | 动量 / Nesterov 优化器 | 1 |
| AdamW | `AdamW` / `AdamWConfig` / `AdamWState` | `src/train/optimizer.rs` | 解耦权重衰减优化器 | 1 |
| 检查点 | `Checkpoint` | `src/train/checkpoint.rs:12` | 步 / 参数 / 优化器快照 / 元数据 | 1 |
| 检查点 IO trait | `CheckpointIo` | `src/train/checkpoint.rs:39` | 保存 / 加载适配端口 | 2 |
| 反向图边 | `GradEdge` | `src/train/autodiff.rs:22` | 节点 + 输出槽 | 1 |
| 反向节点 | `GradNode` | `src/train/autodiff.rs:28` | 函数 / 入边 / 保存量 / 叶子参数 | 1 |
| 反向图 | `GradGraph` | `src/train/autodiff.rs:39` | 节点登记 + 根 + 逆序反向传播 | 1 |
| tile 内存层级 | `MemLevel` | `src/tile/desc.rs:11` | Global/Shared/Fragment/Local | 1 |
| tile 描述 | `TileDim` / `TileBinding` / `ScheduleAnnot` | `src/tile/desc.rs:20,62,38` | 块尺寸 / 绑定 / 调度注解 | 1 |
| tile 语句 IR | `TileStmt` | `src/tile/dsl.rs:23` | 分配/拷贝/GEMM/归约/并行/流水/计算/清零 | 1 |
| tile 内核 | `TileKernel` | `src/tile/dsl.rs:71` | 输入输出绑定 + 数据流 + 调度 | 1 |
| tile 编译产物 | `CompiledKernel` | `src/tile/dsl.rs:83` | 入口符号 + blob + 框架 | 1 |
| tile lowering trait | `TileLowering` | `src/tile/dsl.rs:91` | 硬件无关内核 → 框架映像端口 | 1 |
| tile 原语 trait | `TilePrimitiveKernel` | `src/tile/primitives.rs:32` | 路由/量化/门控原语执行契约 | 1 |
| 测试宏 | `rstest!` | `src/test.rs:20` | 唯一测试登记入口宏 | 仓内全测试树 |

---

## 一、项目全局概览（客观事实）

### 1. 项目定位与核心能力

**【事实】** 包描述（`Cargo.toml:6`）：`Single-crate industrial-grade LLM inference/training framework skeleton: generic, config-driven, annotation-first`——单 crate、泛型、配置驱动、注解优先的 LLM 推理/训练框架**骨架**。

源码内可核对的能力边界：

- **张量与存储底座**：擦除视图 `TensorView`（`src/tensor.rs:17`）、存储 `Storage`（`src/storage.rs:147`）、形状/步长/布局（`src/std/shape.rs`）、27 种精度与块量化 codec（`src/dtype/dtype.rs:9`、`src/dtype/codec.rs:18`）。
- **设备与框架适配**：设备标识 `DeviceId`、框架适配端口 `FrameworkAdapter`、能力画像 `Capability`、设备档案 `DeviceArchive`（`src/device/`）。
- **配置化画像**：设备/精度/并行/量化/引擎预算/算子声明式配置，TOML 档案装载与三层合并（`src/config/`）。
- **算子与模块模型**：算子族 `OpKind`、单态算子 `KernelOp`、擦除算子 `Operator`、参数/模块树 `Module`/`ParameterSet`、模型层 `nn`（`src/prof/`、`src/nn/`）。
- **图与执行**：计算图 `Graph`、编译 Pass、访问者、VM 指令流与寄存器执行器 `VMExecutor`（`src/graph.rs`）。
- **装配与派发**：上下文 `Context`、注册表 trait `KernelRegistry`、派发器 `Dispatcher`、主机参考内核集、数值对拍（`src/pipeline/`）。
- **推理引擎**：请求、三策略调度器、分页 KV 池、贪心/top-p 采样（`src/engine/`）。
- **训练子系统**：反向图 `GradGraph`、SGD/AdamW 优化器、检查点 IO 契约（`src/train/`）。
- **权重包与格式**：`WeightBag`、量化/分片元信息、目录清单/Merkle 证明/命名过滤重映射/增量补丁、五种格式族适配（`src/weight/`、`src/format/`）。
- **并行通信契约**：`Communicator` 集合通信与点对点（`src/comm.rs`）。
- **分块 DSL**：数据流语句 IR、tile 内核、lowering 端口、tile 原语（`src/tile/`）。

**【占位】** 源码注释多处显式声明真实后端落地属 P2：`FrameworkAdapter::native_handle` 返回零句柄占位（`src/device/framework.rs:149-151`）；图 lowering「`Graph → Executable` 的指令发射仍为 P2」（`src/graph.rs:293-294`）；`Communicator` 真实后端接 NCCL/HCCL 等，骨架只定义语义契约（`src/comm.rs:1-7`）；`Feature` 门控目前为空壳 feature，未挂 optional 依赖（`Cargo.toml:23-32`）。

**【推断】** 从模块齐全度与参考内核落地程度看：主机 CPU 参考路径可端到端跑通（`src/pipeline/pipeline.rs:140-157` 测试回路可验证），设备侧/厂商内核/真实通信/真实图编译为预留接缝。

### 2. 技术栈与依赖

**【事实】**

- 语言：Rust，edition 2021，`rust-version = "1.100"`（`Cargo.toml:4-5`）。
- 主 crate 唯一外部依赖：`toml 1.2`，`default-features = false`，仅启用 `std/parse/serde`，且注释说明 serde 只暴露 `Value/Table`、不引入 derive（`Cargo.toml:13`；`Cargo.toml:9-11` 注释）。`testkit` 同样依赖 `toml 1.2` 与路径依赖 `llm2`；`xtask` 仅路径依赖 `llm2`、`testkit`，无第三方 crate（`testkit/Cargo.toml`、`xtask/Cargo.toml`）。
- 工作区：`members = ["xtask", "testkit"]`，resolver `"2"`（`Cargo.toml:34-36`）。
- Release profile：`opt-level = 3`，`lto = "thin"`（`Cargo.toml:19-21`）。
- 构建门控 feature：`metal / cuda / opencl / sycl / vulkan / rocm`，`default = []`（`Cargo.toml:25-32`）；`compiled()` 按 `cfg!(feature=...)` 判定栈是否编入（`src/device/framework.rs:184-192`）。
- 工具链配置：`.cargo/config.toml`、`deny.toml`（cargo-deny 白名单）、`.typos.toml` 在位（见仓根与 `.cargo/`）。

**【事实】** 测试体系：唯一测试入口宏 `rstest!`（`src/test.rs:20-28`），宏展开为 `#[test] fn $name()`；跨层 harness 外置到 `testkit` 工作区成员（`src/test.rs:8-9`）。

### 3. 文件结构与模块划分

**【事实】** 主 crate 模块树（`src/lib.rs` 公开导出面 + 各 `mod.rs`）：

| 目录 / 文件 | 模块 | 核心职责 |
|---|---|---|
| `src/std/error.rs` | `std::error` | 统一错误枚举 `FrameError` 与 `Result` 别名 |
| `src/std/shape.rs` | `std::shape` | `Shape` / `Strides` / `MemoryLayout` / `BlockTile` 纯几何判定 |
| `src/std/scalar.rs` | `std::scalar` | 标量能力分层 trait（`Scalar→Numeric→Arithmetic→Comparable→Float`） |
| `src/std/convert.rs` | `std::convert` | 中性 `FromSource<'a,S>` 类型抽取契约 |
| `src/std/toml.rs` | `std::toml` | 自有 TOML 装载原语：parse/load/extract/数组/未知键拒绝/枚举映射 + i18n 字典渲染 |
| `src/std/json.rs` | `std::json` | JSON 最小子集：枚举 `Json` + encode/parse + 取值访问器 |
| `src/std/sha2.rs` | `std::sha2` | SHA-2 摘要（Merkle/校验用） |
| `src/std/compress.rs` | `std::compress` | CRC32、位打包/解包、帧配置、并行配置、压缩/解压 |
| `src/std/name.rs` | `std::name` | `name_enum!` 宏：枚举↔规范名双向映射同源生成 |
| `src/dtype/dtype.rs` | `dtype` | `DType` 闭集、属性查询、名称往返、精度族判定 |
| `src/dtype/float.rs` | `dtype` | 浮点标量在 `Scalar` 体系内的适配 |
| `src/dtype/codec.rs` | `dtype::codec` | `QuantCodec` 契约 + 静态 codec 注册表 + 反解包入口 |
| `src/storage.rs` | `storage` | `Storage`/`StorageKind`/`MemoryBlock`/`MmapBlock`/主机字节块 |
| `src/tensor.rs` | `tensor` | `TensorView`、`Backend`/`BackendTensorLike`、`TypedTensor`、`BackendTensor`、`CpuBackend` |
| `src/device/device.rs` | `device` | `DeviceKind`/`IsaPreference`/`Vendor`/`DeviceId` |
| `src/device/framework.rs` | `device::framework` | `Framework`/`Capability`/`CapabilityFlag`/`NativeHandle`/`FrameworkAdapter`/`FrameworkRegistry` |
| `src/device/registry.rs` | `device::registry` | `DeviceConfig`/`DeviceEntry`/`DeviceArchive` 档案装载与校验 |
| `src/config/mod.rs` | `config` | `Config` trait、`ProfileConfig`、档案路径锚点、三层合并与 `resolve` |
| `src/config/loader.rs` | `config::loader` | 算子 TOML 档案解析（算子/签名/基准/属性/容差） |
| `src/config/operator.rs` | `config::operator` | 算子声明式配置：签名/容差/基准/资格谓词/策略/回退 |
| `src/config/profile.rs` | `config::profile` | 引擎/精度/并行/量化子配置及其 `validate` |
| `src/config/meta.rs` | `config::meta` | 档案 schema 版本锚点与 meta 键白名单校验 |
| `src/prof/operator.rs` | `prof::operator` | `OpKind`/`AttrMap`/`OpDef`/`Adjoint`/`KernelOp` |
| `src/prof/module.rs` | `prof::module` | `Module`/`Forward<B,E>`/`ModuleTree` |
| `src/prof/parameter.rs` | `prof::parameter` | `Parameter`/`ParameterSet` |
| `src/graph.rs` | `graph` | IR 图、Pass、访问者、VM 指令与执行器 |
| `src/exec.rs` | `exec` | `ExecutionContext`/`ExecutableKernel` 中立执行接缝 |
| `src/pipeline/context.rs` | `pipeline::context` | `Stream`/`StreamQueue`/`MemoryPool`/`Context` |
| `src/pipeline/dispatch/contract.rs` | `pipeline::dispatch` | `Operator`/`OpKey`/`Kernel`/`KernelRegistry` 契约 |
| `src/pipeline/dispatch/registry.rs` | `pipeline::dispatch` | `Dispatcher` 装配、选核、排序、回退链执行 |
| `src/pipeline/reference/` | `pipeline::reference` | 主机参考内核：`bridge`/`host`/`kernels` |
| `src/pipeline/compare.rs` | `pipeline` | 双跑数值对拍报告 |
| `src/pipeline/pipeline.rs` | `pipeline` | 阶段编排 `PipelineStage`/`DevicePipeline`、装配函数 `assemble_dispatcher`、`run_one` |
| `src/nn/nn.rs` | `nn` | `Layer` 与全部模型层实现 |
| `src/comm.rs` | `comm` | `ReduceOp`/`Communicator` 并行通信契约 |
| `src/weight/mod.rs` | `weight` | `WeightBag`/`WeightEntry`/`QuantMeta`/`ShardMeta`/`Metrics`/格式族/探测/名校验/区间校验 |
| `src/weight/manifest.rs` | `weight` | 分片清单解析与多分片合并 |
| `src/weight/merkle.rs` | `weight` | Merkle 叶/根/证明/校验 |
| `src/weight/naming.rs` | `weight` | 前缀过滤与精确/前缀重命名规则 |
| `src/weight/patch.rs` | `weight` | 权重增量补丁：diff/apply/编解码 |
| `src/weight/source.rs` | `weight` | `Source`/`Reader`/`Loader` 读端双路径契约 |
| `src/format/mod.rs` | `format` | `WeightFormat` 契约、探测/读写分派、字节工具 |
| `src/format/{gguf,npy,own,pickle,safe_tensors,torch,zip}.rs` | `format` | 五格式族 + pickle/zip 内部适配 |
| `src/engine/` | `engine` | `request`/`scheduler`/`paged_kv`/`sampler`/`tokenizer` |
| `src/train/` | `train` | `autodiff`/`optimizer`/`checkpoint` |
| `src/tile/` | `tile` | `desc`/`dsl`/`primitives` |
| `src/test.rs` | 测试基座 | `rstest!` 宏与共享主机夹具 |
| `testkit/src/` | 外部测试基座 | gate/baseline/unit/cases/measure/rng/prop/fuzz/e2e/bench/iai/cov/verify |
| `xtask/` | 门禁编排 | `main`/`runner`/`stage`：本地与 CI 统一阶段入口 |

### 4. 核心符号索引

见「零、全局符号总览表」。补充跨层关键聚合入口：

- 配置装配入口：`ProfileConfig::load_shipped()`（`src/config/mod.rs:208`）。
- 派发装配入口：`assemble_dispatcher(profile)`（`src/pipeline/pipeline.rs:42`）。
- 单算子执行捷径：`run_one(ctx, registry, op, inputs, label)`（`src/pipeline/pipeline.rs:52`）。
- 引擎回路入口：`Scheduler::schedule(&mut self, kv)`（`src/engine/scheduler.rs:83`）。
- 训练反向入口：`GradGraph::backward(...)`（`src/train/autodiff.rs:81`）。
- 图执行入口：`VMExecutor::run(&mut self, exec, inputs)`（`src/graph.rs:331`）。

---

## 二、架构分层与依赖体系

### 1. 架构分层图（文字描述）

**【事实】** 依据各模块 `use crate::*` 实际引用关系（见「补充：全局依赖图谱」），代码呈现自下而上的五层结构：

```
┌─────────────────────────────────────────────────────────────┐
│ L5 应用/编排层  engine(请求·调度·KV·采样)  train(反向图·优化器·检查点) │
│                nn(模型层)  pipeline/pipeline(阶段流水编排)        │
├─────────────────────────────────────────────────────────────┤
│ L4 装配/派发层  pipeline/context(Context)                        │
│                pipeline/dispatch(Operator·Kernel·Registry·Dispatcher) │
│                pipeline/reference(主机参考内核)  pipeline/compare  │
├─────────────────────────────────────────────────────────────┤
│ L3 模型/IR 层  prof(Operator·Module·Parameter)  graph(IR·Pass·VM)│
│                exec(ExecutionContext·ExecutableKernel 中立接缝)   │
├─────────────────────────────────────────────────────────────┤
│ L2 设备/数据层  device(DeviceId·FrameworkAdapter·Registry·Archive)│
│                dtype(DType·QuantCodec)  storage  tensor(View·Backend)│
├─────────────────────────────────────────────────────────────┤
│ L1 标准基座层   std(error·shape·scalar·convert·toml·json·sha2·compress·name) │
└─────────────────────────────────────────────────────────────┘
旁路正交子系统：config(配置画像)  weight(权重包/清单/证明/补丁/命名)  format(格式适配)  comm(通信契约)  tile(分块 DSL)
工作区外部构件：testkit(单向依赖主 crate)  xtask(编排入口，依赖主 crate std::toml 渲染)
```

**【事实】** 分层边界的代码自证：

- `exec.rs` 模块注释明确其定位「位于 tensor/device 之上、graph/pipeline 之下；图 IR 与执行器只依赖本模块的上下文接口与内核句柄抽象，不接触 pipeline 的具体装配」（`src/exec.rs:1-8`）。
- `weight/mod.rs:8-9` 注释：本结构只承载中性数据；格式编解码契约与分派在 `crate::format`，避免 weight 与 format 双向直连。
- `comm.rs:3-7`：真实后端接 NCCL/HCCL/XCCL/MPI，骨架只定义语义契约；类型化通道待真实后端落地后再进泛型核心层。
- `testkit/src/lib.rs:1-4`：单向路径依赖主 crate `llm2`，主 crate 不反向依赖 testkit。

### 2. 模块依赖关系与耦合强度

**【事实】** 生产代码依赖方向（去除 `#[cfg(test)]` 与文档注释后）：

- `std` 不依赖任何业务模块；仅 `std/compress.rs` 引用 `dtype`（位打包精度相关），其余 std 子模块相互独立。
- `dtype` 依赖 `std`；`storage` 依赖 `device/dtype/std`；`tensor` 依赖 `device/dtype/prof/std/storage`。
- `device` 依赖 `std/dtype`；`config` 依赖 `device/dtype/prof/std`；`prof` 依赖 `std/tensor`。
- `graph` 依赖 `device/exec/prof/std/tensor`；`exec` 依赖 `device/std/tensor`。
- `pipeline` 依赖 `config/device/dtype/exec/prof/std/storage/tensor/comm/graph`；`nn` 依赖 `device/pipeline/prof/std/tensor`。
- `engine` 依赖 `config/dtype/pipeline/std/weight`；`train` 依赖 `comm/device/dtype/exec/pipeline/prof/std/storage/tensor`；`weight` 依赖 `device/dtype/std/storage/tensor`；`format` 依赖 `device/dtype/storage/tensor/weight/std`。
- `tile` 依赖 `device/dtype/prof/std/tensor`。

**【事实】** 耦合强度观察：

- **弱耦合（端口隔离）**：`pipeline`/`graph`/`train`/`nn` 持有的是 `dyn KernelRegistry`、`dyn FrameworkAdapter`、`dyn Communicator`、`dyn ExecutableKernel` 等 trait 对象，不绑定具体注册表结构或厂商内核。例：`DevicePipeline.registry: Box<dyn KernelRegistry>`（`src/pipeline/pipeline.rs:69`）；`DevicePipeline::new<R: KernelRegistry + 'static>`（`src/pipeline/pipeline.rs:74`）。
- **中等耦合（共享值对象）**：上层大量复用下层值对象 `TensorView / DType / Shape / DeviceId`，这些是无行为依赖的数据句柄，耦合落在数据结构而非实现。
- **强耦合点**：`Dispatcher` 内部直接持有 `exact`/`named`/`op_configs` 三张表与候选排序闭包（`src/pipeline/dispatch/registry.rs:86` 起）；`Context` 聚合设备/框架/适配/流/池/结果槽为具体结构（`src/pipeline/context.rs:99`）。二者位于装配层，被上层经 trait 引用，属合理的装配内聚。

**【事实】** 依赖倒置符合性：

- 高层策略（`nn`/`train`/`graph`）依赖 `KernelRegistry`、`Optimizer`、`Module`、`Adjoint` 等抽象；具体 `Dispatcher`、`Sgd`/`AdamW`、参考内核在装配边界注入。
- 例：`Optimizer::step(&mut self, params, ctx, registry: &dyn KernelRegistry, ...)`（`src/train/optimizer.rs:34-39`）——优化器面向注册表抽象，不绑定后端内核。
- 反例/瑕疵：`pipeline/reference/mod.rs:39` 在 `#[cfg(test)]` 下 `use crate::train::autodiff`，属测试期跨层引用，不进入生产依赖图；`weight/mod.rs:8,22` 对 `crate::format` 的引用仅为文档链接，非代码依赖。

### 3. 跨层通信机制

**【事实】** 仓内跨层交互全部为**进程内直接接口调用**，未发现消息总线 / 事件队列 / 观察者通知机制：

- 注册表查询调用：上层经 `KernelRegistry::select / select_name / run / run_named / config`（`src/pipeline/dispatch/contract.rs:90-128`）取核并执行。
- 图遍历回调：`Graph::accept(&self, visitor: &dyn NodeVisitor)`（`src/graph.rs:95`）以访问者 trait 回调传递节点。
- 装配结果回写：`Context::store_result / result / take_result`（`src/pipeline/context.rs:169-177`）按名暂存产物张量。
- 并行边界：`Communicator` 以 trait 方法表达集合通信与点对点（`src/comm.rs:26-42`），骨架期无真实通道实现。
- 配置到运行期：`ProfileConfig` 装配出 `FrameworkRegistry`（`src/config/mod.rs:213-215`）与 `Context::from_profile`（`src/pipeline/context.rs:131`），配置对象作为参数传入，不设运行时订阅机制。

### 4. 架构风格判断

**【推断】** 综合代码证据，本仓同时具备三种风格特征，主基调为**分层架构 + 端口-适配器（六边形）+ 注册表插件化**：

1. **分层架构**：五层单向依赖（见 §2），下层不反向引用上层。
2. **端口-适配器（六边形）**：对外能力均以 trait 端口暴露，适配器在装配边界接入——`FrameworkAdapter`（设备/框架）、`WeightFormat`（权重格式）、`CheckpointIo`（检查点）、`Source/Reader/Loader`（字节来源）、`TileLowering`（内核编译）、`Communicator`（通信）。
3. **注册表/插件化**：`FrameworkRegistry`、`Dispatcher`、`QuantCodec` 静态闭集、算子按名绑定，新内核实现 `Kernel` 后注册即可被选中，上层签名不变（`src/pipeline/dispatch/contract.rs:1-5` 注释）。

**【事实】** 不构成微内核架构：无独立内核消息调度、无运行时插件加载器；不构成微服务/分布式形态：进程内单 crate。**【推断】** tile DSL 与 graph IR 带有编译管线特征（IR → lowering/VM），但当前 lowering 发射与设备后端为占位。

---

## 三、核心抽象体系设计

### 1. 顶层抽象盘点

**【事实】** 全仓核心 trait 清单（按端口职责分组）：

| 抽象 | 定义锚点 | 设计目的（源码注释/签名直证） | 覆盖能力范围 |
|---|---|---|---|
| `Scalar` | `src/std/scalar.rs:24` | 元素类型基座，约束 `Copy+Default+Send+Sync+'static` 并挂关联 `DTYPE` | 所有张量元素类型的最小公共面 |
| `Numeric` | `src/std/scalar.rs:42` | 叠加加法/乘法，blanket 实现 | 乘加归约 |
| `Arithmetic` | `src/std/scalar.rs:47` | 四则、取余、取负 | 逐元素算术族 |
| `Comparable` | `src/std/scalar.rs:58` | 序比较 | 极值/符号/ReLU 族 |
| `Float` | `src/std/scalar.rs:66` | 浮点数学函数适配边界，blanket 到 f32/f64 | 参考内核浮点计算 |
| `QuantCodec` | `src/dtype/codec.rs:18` | 块量化编解码契约 | 块长/块字节/打包解包 |
| `Backend` | `src/tensor.rs:175` | 后端关联类型 `Buffer`/`Tensor<E>` + 设备号 | 后端类型家族锚点 |
| `BackendTensorLike<E>` | `src/tensor.rs:160` | 后端张量到擦除视图的出口 | 跨后端边界视图导出 |
| `FrameworkAdapter` | `src/device/framework.rs:111` | 框架端口：`framework/supports/native_handle/capability` | 厂商栈接入 |
| `Config` | `src/config/mod.rs:41` | 子配置 `validate()` 不变量契约 | 配置校验复用 |
| `Adjoint` | `src/prof/operator.rs:213` | 局部反向函数契约 | 反向图梯度传播 |
| `KernelOp<B,E>` | `src/prof/operator.rs:227` | 编译期单态算子契约 | 后端/精度类型安全前向 |
| `Module` | `src/prof/module.rs:12` | 参数树/子模块/state dict/按名回填 | 模型拓扑组织 |
| `Forward<B,E>` | `src/prof/module.rs:81` | 单态后端张量前向契约 | 模型层类型化前向 |
| `Pass` | `src/graph.rs:112` | 图变换阶段 | 编译优化管线 |
| `NodeVisitor` | `src/graph.rs:154` | 图节点遍历回调 | 统计/裁剪/检查 |
| `ExecutionContext` | `src/exec.rs:18` | 中立设备标识访问接口 | 内核调度最小环境面 |
| `ExecutableKernel` | `src/exec.rs:27` | 图产物持有的擦除前向句柄 | 编译产物派发 |
| `Stream` | `src/pipeline/context.rs:13` | 设备命令流 | 异步执行通道 |
| `Operator` | `src/pipeline/dispatch/contract.rs:22` | dyn 注册表可执行算子契约 + 可选 adjoint | 擦除态算子 |
| `Kernel` | `src/pipeline/dispatch/contract.rs:57` | 算子 + 选核键 + 策略档位 + 代价比价 | 可注册内核 |
| `KernelRegistry` | `src/pipeline/dispatch/contract.rs:88` | 选核/按名选核/执行/读配置 | 注册表抽象 |
| `Layer` | `src/nn/nn.rs:20` | `Module + Send + Sync` 模型层 | 可挂载层 |
| `Communicator` | `src/comm.rs:21` | 集合通信 + 点对点 + 屏障 | 并行基础设施 |
| `Source` | `src/weight/source.rs:12` | 整份档案字节出口 | 来源适配 |
| `Reader` | `src/weight/source.rs:52` | 零拷贝借条目字节 | 内存/mmap 读路径 |
| `Loader` | `src/weight/source.rs:58` | 按需拷入调用方缓冲 | 文件/压缩/远端读路径 |
| `WeightFormat` | `src/format/mod.rs:107` | 读/写/格式族 | 权重格式适配 |
| `Optimizer` | `src/train/optimizer.rs:33` | step/zero_grad/name | 优化策略 |
| `CheckpointIo` | `src/train/checkpoint.rs:39` | 保存/加载 | 检查点格式适配 |
| `TileLowering` | `src/tile/dsl.rs:91` | 硬件无关内核 → 框架映像 | tile 编译后端 |
| `TilePrimitiveKernel` | `src/tile/primitives.rs:32` | 路由/量化/门控原语执行 | tile 级算子 |
| `FromSource<'a,S>` | `src/std/convert.rs:9` | 源值抽取目标类型 | 配置/档案反序列化中性边界 |

### 2. 抽象边界评估

**【事实 + 推断】**

- **职责单一性良好的抽象**：
  - `ExecutionContext` 只暴露 `device()`（`src/exec.rs:18-21`），注释明确「其余句柄/队列/池资源由具体类型自持，不进本契约」（`src/exec.rs:14-17`）。边界最小化，避免装配细节回灌图层。
  - `KernelRegistry` 只下沉查询与执行面，注册装配留在 `Dispatcher`（`src/pipeline/dispatch/contract.rs:83-87`）。
  - `Source/Reader/Loader` 把所有权差异（借用 vs 拷入）拆成两条并行 trait，共用一份长度/类型判据（`src/weight/source.rs:1-5`）。
- **粒度偏粗的抽象**：
  - `Module` 同时承担参数登记、子模块登记、递归 state dict 收集与按名回填四类职责（`src/prof/module.rs:12-75`）；`collect/load` 递归为 trait 内默认实现。**【推断】** 对模型层便利，但参数遍历与序列化回填未进一步拆分接口。
  - `Operator` 把前向执行、算子族/名派生、可选 adjoint 挂在同一 trait（`src/pipeline/dispatch/contract.rs:22-45`）；`adjoint` 默认 `None`，属合理的可选能力扩展点。
- **开闭方向**：新增内核实现 `Kernel` 注册进注册表即可被选中，不需改动选核/执行既有逻辑（`src/pipeline/dispatch/contract.rs:1-5`）；新增格式实现 `WeightFormat` 并在 `read_as/write` 分派表登记（`src/format/mod.rs:131-150`）。**【事实】** 分派表仍是显式 `match` 闭集，新增格式需在该 match 与 `FormatKind` 枚举两处加条目，未做到纯插件自注册。

### 3. 多态实现方式

**【事实】** 仓内并存两种分派：

- **动态分派（`dyn`/vtable）**：`dyn FrameworkAdapter`（`src/device/framework.rs:241`）、`dyn Kernel`（`src/pipeline/dispatch/registry.rs:104`）、`dyn Operator`、`dyn ExecutableKernel`、`dyn Communicator`、`dyn WeightFormat`、`dyn Module`（`src/prof/module.rs:90`）、`dyn NodeVisitor`。对象安全：相关 trait 方法均以 `&self`/`&mut self` + 普通返回值，未使用泛型方法破坏对象安全。
- **静态分派（泛型单态化）**：`KernelOp<B,E>`（`src/prof/operator.rs:227`）、`Forward<B,E>`（`src/prof/module.rs:81`）、`Backend::Tensor<E>`、`FromSource<'a,S>`（`src/std/convert.rs:9-16`）、`run_one<R: KernelRegistry + ?Sized>`（`src/pipeline/pipeline.rs:52`）、`DevicePipeline::new<R: KernelRegistry + 'static>`（`src/pipeline/pipeline.rs:74`）。

**【推断】** 选型合理性：跨后端/跨格式边界因运行时才知具体实现，走 `dyn`；编译期可确定后端与精度的核心算子/模块走泛型单态。`src/prof/operator.rs:222-226` 注释明确这一意图：泛型核心不进 vtable，注册到 dyn 注册表前由擦除适配器把 `B::Tensor<E>` 转成 `TensorView`，在装配单态边界恢复类型——既保编译期检查又不破坏注册表对象安全。`ExecutableKernel` 对任意 `K: Operator + ?Sized` 提供 blanket 实现（`src/pipeline/dispatch/contract.rs:73-81`），避免每种内核重复前向转发。

### 4. 扩展性设计

**【事实】** 预留扩展点与实现方式：

| 扩展点 | 扩展方式 | 锚点 |
|---|---|---|
| 新后端/厂商栈 | 实现 `FrameworkAdapter`，经 `FrameworkRegistry::register` 装入；feature 门控编译 | `src/device/framework.rs:111,241` |
| 新算子内核 | 实现 `Kernel`（或 `KernelOp` 经桥接擦除），精确键/按名注册进 `Dispatcher` | `src/pipeline/dispatch/contract.rs:57`；`src/pipeline/dispatch/registry.rs:104,128` |
| 自定义算子 | `OpKind::Custom(String)` 承载配置声明的扩展名，进按名注册表 | `src/prof/operator.rs:47-48` |
| 新精度/量化块 | 实现 `QuantCodec` 并进静态注册表；`DType` 闭集加变体 | `src/dtype/codec.rs:18,106` |
| 新权重格式 | 实现 `WeightFormat`，在 `read_as/write` match 登记 | `src/format/mod.rs:107,131-150` |
| 新图 Pass | 实现 `Pass`，`PassPipeline::push` 串联 | `src/graph.rs:112,133` |
| 新采样策略 | 采样器为独立结构（`GreedySampler`/`TopPSampler`），契约面源码未抽象为统一 trait | `src/engine/sampler.rs:43,53` |
| 新优化器 | 实现 `Optimizer` trait | `src/train/optimizer.rs:33` |
| tile 编译后端 | 实现 `TileLowering`，按目标框架产出 `CompiledKernel` | `src/tile/dsl.rs:91` |
| 并行通信后端 | 实现 `Communicator` | `src/comm.rs:21` |
| 算子策略/偏好/回退 | 纯配置变更：`KernelPolicy.strategy` 偏好链、`OperatorConfig.fallback` 回退链 | `src/config/operator.rs:233,315` |

**【推断】** 组合（`ModuleTree`/`Sequential`/`Residual`/`GatedMlp`）用于模型拓扑扩展；泛型（`B,E` 参数）用于类型维度扩展；配置（算子清单/策略链/回退链）用于运行行为扩展。继承式扩展在 Rust trait 体系下以默认方法 + 组合实现，未见面向对象式类继承层级。

---

## 四、泛型与类型系统设计

### 1. 泛型架构盘点

**【事实】** 核心泛型参数与含义：

| 泛型签名 | 锚点 | 参数含义与约束边界 |
|---|---|---|
| `trait Backend: 'static + Send + Sync` | `src/tensor.rs:175` | 关联 `Buffer: Send+Sync`；`Tensor<E: Scalar>: BackendTensorLike<E>`；`device_id()` |
| `trait BackendTensorLike<E: Scalar>` | `src/tensor.rs:160` | 后端张量须能导出 `&TensorView` |
| `struct TypedTensor<const R: usize, E: Scalar>` | `src/tensor.rs:191` | 编译期秩 `R`（const 泛型）+ 元素精度 `E`；`rank()` 为 `const fn`（`src/tensor.rs:223`） |
| `struct BackendTensor<B: Backend>` | `src/tensor.rs:231` | 按后端参数化的擦除视图包装 |
| `trait KernelOp<B: Backend, E: Scalar>` | `src/prof/operator.rs:227` | 单态算子绑定后端 `B` 与精度 `E`；`forward(&B, &[B::Tensor<E>]) -> Vec<B::Tensor<E>>` |
| `trait Forward<B: Backend, E: Scalar>` | `src/prof/module.rs:81` | 模块单态前向：`forward(&B, &B::Tensor<E>) -> B::Tensor<E>` |
| `trait FromSource<'a, S>: Sized` | `src/std/convert.rs:9` | 生命周期 `'a` 绑定源值；`from_source(&'a S) -> Option<Self>` |
| `fn from_source<'a, T: FromSource<'a,S>, S>` | `src/std/convert.rs:14` | 类型由目标位置回推，单态化静态分派 |
| `fn run_one<R: KernelRegistry + ?Sized>` | `src/pipeline/pipeline.rs:52` | 注册表泛型参数，`?Sized` 允许直接传 trait 对象 |
| `DevicePipeline::new<R: KernelRegistry + 'static>` | `src/pipeline/pipeline.rs:74` | 注册表具体类型装箱为 `Box<dyn KernelRegistry>` |
| `ReferenceKernel::run_typed<E: HostScalar>` | `src/pipeline/reference/kernels.rs:29` | 参考内核按精度单态化 |
| `impl HostScalar for f32 / f64` | `src/pipeline/reference/host.rs:47,63` | 标量按类型单态接线 |

### 2. 泛型约束设计

**【事实】**

- 精度约束统一收敛到 `Scalar` 及其子 trait：`KernelOp`/`Forward` 的 `E: Scalar`；参考内核进一步要求 `E: HostScalar`（`Float + 编解码`）。
- 后端约束 `B: Backend`；跨线程约束在核心 trait 上普遍叠加 `Send + Sync`（`Backend`、`Operator`、`Kernel`、`Module`、`Optimizer`、`Communicator`、`WeightFormat`、`TileLowering` 等）。
- 配置抽取为 `T: FromSource<'a,S>`，无额外数值约束；类型不符返回 `None`（`src/std/convert.rs:10`）。

**【推断】** 约束粒度评估：

- **约束适度**：后端/精度 trait 只挂必需能力，未把 `Arithmetic/Comparable` 强加给纯数据载体；`Scalar` 不默认要求数值运算，数值能力由 `Numeric` 以上层级按需叠加。
- **约束不足/预留**：`Backend::Tensor<E>` 未在 trait 内要求张量具备形状/步长访问，只经 `BackendTensorLike::view()` 间接导出视图；**【推断】** 后续强类型后端张量的形状校验能力需补 trait 面。
- `TypedTensor<const R, E>` 的秩在构造时与视图形状校验（`src/tensor.rs:198`），但未见到秩与后端张量联动的更强类型索引；属骨架期简化。

### 3. 零成本抽象实现

**【事实】**

- `FromSource` 入口为泛型函数，注释标注「单态化、静态分派，无对象开销」（`src/std/convert.rs:13-16`）。
- `KernelOp<B,E>`/`Forward<B,E>` 为编译期单态核心，不进 vtable；dyn 边界只在装配桥出现（`src/prof/operator.rs:222-226`）。
- 值对象（`Shape`/`Strides`/`DeviceId`/`Framework`/`OpKey`/`DType`）均为栈上小结构体，`Copy` 派生（如 `DeviceId`、`DType`、`OpKey`、`TileDim`）。
- 泛型注册表 `R: KernelRegistry` 在 `run_one` 中按值/引用泛型调用，编译期可单态化；`DevicePipeline` 仅在装配完成后装箱 `Box<dyn ...>`。

**【占位】** 真实后端张量、设备指针与内核句柄尚未实现；当前零成本保证主要落在类型层与参考 CPU 路径，设备侧是否消除视图拷贝需待 P2 后端落地验证（源码未明确体现设备侧内存零拷贝）。

### 4. 生命周期与借用规则、unsafe 使用

**【事实】** 生命周期标注：

- `FromSource<'a, S>`：`'a` 绑定源值借用，自有类型可忽略该参数（`src/std/convert.rs:7-11`）。
- `SourceSlice<'a>(&'a [u8])`：零拷贝持有外部字节切片（`src/weight/source.rs:19`）。
- `OperatorConfig`/`WeightBag` 等装配类型拥有 `String/Vec/HashMap` 所有权，不跨函数悬挂借用；`TensorView` 内部持 `Arc<Storage>`（`src/tensor.rs:17,93`），存储引用计数共享，视图之间为 `Clone` 句柄而非借用。

**【事实】** `unsafe` 使用点全部集中在 `src/storage.rs` 的 mmap 块（`#[cfg(unix)]`）：

- `unsafe impl Send for MmapBlock` / `unsafe impl Sync for MmapBlock`（`src/storage.rs:47,50`）。
- `mmap` FFI 调用取映射指针（`src/storage.rs:69-78`）。
- `std::slice::from_raw_parts(self.ptr, self.len)` 由裸指针重建切片（`src/storage.rs:102`）。
- `Drop` 中 `munmap` 解除映射（`src/storage.rs:112-115`）。
- 除上述点外，生产代码无其他 `unsafe` 块（全仓 `grep unsafe` 核对）。

**【推断】** 必要性评估：mmap 块的指针/长度在构造期登记（`src/storage.rs:41-44,85-88`），`bytes()` 对空指针返回空切片（`src/storage.rs:99-101`），`Drop` 仅在非空时解除，切片重建长度取自登记值，边界受控；`Send/Sync` 声明与只读私有映射（`MAP_PRIVATE`，`src/storage.rs:74`）语义一致。裸设备指针/USM 句柄在骨架期未进入 `Storage`；`NativeHandle.raw: usize`（`src/device/framework.rs:106`）当前为零占位，未被解引用。

---

## 五、配置化架构体系

### 1. 配置入口与加载流程

**【事实】** 加载链路（`src/config/mod.rs`）：

1. 路径锚点：`ArchivePaths::load()` 读仓根 `Cargo.toml` 的 `[package.metadata.paths]`，缺段/缺键回退内置约定 `.cargo/device/device.toml`、`.cargo/device/operators.toml`（`src/config/mod.rs:63-88`；约定常量 `src/config/mod.rs:46-47`；清单声明 `Cargo.toml:40-42`）。路径经 `OnceLock` 只读缓存（`src/config/mod.rs:124-129`）。
2. `ProfileConfig::load_shipped()` → `load_device_file(paths)`（`src/config/mod.rs:208-210,182`）。
3. `load_device_file`：用 `std::toml::load_table` 读设备档案 → `DeviceArchive::from_table` 解析设备画像；`loader::load_operators_file` 解析算子档案（缺失退空清单）；`parse_compress` 解析压缩段（`src/config/mod.rs:183-203`）。
4. 组装 overlay：设备取档案 `active`，精度/并行/量化/引擎取 `Default`，算子清单来自档案，压缩段解析结果入档（`src/config/mod.rs:194-203`）。
5. `Self::merge(&Self::default(), &overlay).resolve()`：先三层合并，再统一校验（`src/config/mod.rs:204`）。

**【事实】** 校验逻辑：

- 各子配置实现 `Config::validate`：`EngineConfig`（块大小/批/序列长/利用率/token 预算，`src/config/profile.rs:33-58`）、`PrecisionConfig`（计算须浮点、存储非 Bool、KV 须浮点/FP8，`src/config/profile.rs:79-102`）、`ParallelConfig`（rank 越界，`src/config/profile.rs:137-149`）、`QuantConfig`（group-wise 须 group_size>0，`src/config/profile.rs:201-210`）、`KernelPolicy`（tile 非 MAX 溢出，`src/config/operator.rs:268-284`）。
- `ProfileConfig::resolve` 串联子配置校验 + 跨配置一致性（量化方案 ↔ 存储精度同族，`src/config/mod.rs:162-177`）+ 算子清单校验 + 档案校验。
- 算子清单校验：唯一性、回退链可解析、环路检测（`OperatorSetConfig::validate`，`src/config/operator.rs:418` 起；测试例 `src/config/mod.rs:254-285`）。
- 档案 schema：`validate_meta` 键白名单 + `schema_version` 必须命中当前版本（`src/config/meta.rs:12-33`，`SCHEMA_VERSION=1`，`src/config/meta.rs:10`）。
- 未知键拒绝：设备/压缩/算子各段经 `reject_unknown` 拦截拼写漂移（`src/config/mod.rs:98,103-107`；`src/std/toml.rs:148`）。

### 2. 配置层级

**【事实】** 三层覆盖关系（`src/config/mod.rs:7` 注释与 `merge` 实现）：

1. **内置默认值**：`ProfileConfig::default()` 及各子结构 `Default`。
2. **档案覆盖**：TOML 设备档案 + 算子档案 → 构成 overlay。
3. **运行时覆写**：`ProfileConfig::merge(base, overlay)` 允许调用方再叠一层运行时 overlay（`src/config/mod.rs:146-159`）。

**【事实】** 合并规则：标量子配置被 overlay 整体覆盖；算子条目按名合并——同名用 overlay 非默认字段覆盖，新条目并入（`OperatorSetConfig::merge`，`src/config/operator.rs:355-365`；字段叠加规则挂在 `OverlayMerge` 实现上，`src/config/operator.rs:367-369`）；设备档案同样按 `DeviceArchive::merge` 合并（`src/config/mod.rs:156`；`src/device/registry.rs:212`）。

### 3. 配置与代码的解耦程度

**【事实】**

- 配置全部为 typed 结构化 struct，非松散键值表（`src/config/mod.rs:4-6` 注释）；配置层只存画像与纯判定，视图 ↔ 签名对账归装配/选核边界（`src/config/operator.rs:11-13`）。
- 配置对象在装配期一次性解析为 `FrameworkRegistry`（`src/config/mod.rs:213-215`）与 `Context::from_profile`（`src/pipeline/context.rs:131`）。
- **【事实】** 未发现运行时热更新机制：无配置订阅、无重载入口；`OnceLock` 缓存路径（`src/config/mod.rs:124-129`）。配置在启动/装配期固化。**【推断】** 运行时动态更新能力源码未明确体现。

### 4. 配置驱动行为清单

**【事实】** 无需改代码即可由配置变更的行为：

- 活动设备/框架选型：`ProfileConfig.device` → `active_adapter`（`src/config/mod.rs:218-221`）。
- 计算/存储/KV 精度：`PrecisionConfig`（`src/config/profile.rs:63-77`）。
- 三维并行 rank/world：`ParallelConfig`（`src/config/profile.rs:114-121`）。
- 量化方案与 group_size：`QuantConfig`（`src/config/profile.rs:165-168`）。
- 引擎预算：批大小/序列长/块大小/显存利用率/token 预算（`src/config/profile.rs:11-19`）。
- 算子启停、允许精度、必备能力、签名画像、内核策略偏好链、tile 尺寸、线程数、ISA 偏好、偏好设备/精度/布局、回退链、对拍容差、基准档（`src/config/operator.rs:291-321`）。
- 压缩帧校验开关与块级并行边界：`CodecConfig`（`src/config/mod.rs:94-122`）。
- 门禁阶段口径：`xtask/stage.rs` 的 `STAGES` 表（独立于运行画像）。

**【占位】** 算子布局集合与形状下界「待装配期从签名派生，骨架期空集合放行」（`src/config/operator.rs:152-154,336-338`）；能力画像缺失时保守拒绝（`src/config/operator.rs:197-206`）。

---

## 六、设计模式全量盘点

> 类别按创建型 / 结构型 / 行为型划分；锚点为源码事实，评价为推断。

### 6.1 注册表 / 服务定位器（创建型 + 结构型）

- **锚点**：`FrameworkRegistry`（`src/device/framework.rs:195,241,246,252`）；`Dispatcher` 三表（`src/pipeline/dispatch/registry.rs:86,104,116,128`）；`codec()` 静态闭集（`src/dtype/codec.rs:106`）；`weight::REGISTRY`（`src/weight/mod.rs:100-131`）。
- **实现方式**：启动期把适配/内核/ codec 装入表，运行时按键（`OpKey` / 设备 / `DType` / 格式族）定位条目；`Arc<dyn Kernel>`/`Arc<dyn FrameworkAdapter>` 共享持有。
- **场景与意图**：屏蔽后端/格式/精度的具体类型，使上层按名/按族取实现；新实现注册即可用。
- **评价**：**【推断】** 选型恰当，是本仓插件化的主干。瑕疵：`WeightFormat` 分派仍为 `match` 闭集（`src/format/mod.rs:131-150`），未走注册表自注册；格式族 `FormatKind` 与 `REGISTRY`、`read_as/write` 三处需同步加条目，存在漂移面。

### 6.2 策略模式（行为型）

- **锚点**：`KernelStrategy` 偏好链 + `KernelPolicy.strategy_chain`（`src/config/operator.rs:213-222,259-266`）；`Optimizer` trait + `Sgd`/`AdamW`（`src/train/optimizer.rs:33,103`）；`SchedulePolicy`（`src/engine/scheduler.rs:14`）；`GreedySampler`/`TopPSampler`（`src/engine/sampler.rs:43,53`）；`TileLowering`（`src/tile/dsl.rs:91`）；`ReduceOp`（`src/comm.rs:13`）。
- **实现方式**：同一抽象下挂多可替换实现；选核按策略链排序择优；调度策略在 `schedule` 内 match 分流；优化器经 `Optimizer` trait 注入注册表执行。
- **场景与意图**：内核档位、优化算法、调度顺序、采样算法、编译后端可替换。
- **评价**：**【推断】** 优化器/调度/采样的策略面清晰；采样器未抽象为统一 trait（对比 `Optimizer`），策略一致性略弱，属可补齐点。

### 6.3 适配器 / 端口-适配器（结构型）

- **锚点**：`FrameworkAdapter`（`src/device/framework.rs:111`）；`WeightFormat`（`src/format/mod.rs:107`）；`CheckpointIo`（`src/train/checkpoint.rs:39`）；`Source/Reader/Loader`（`src/weight/source.rs:12,52,58`）；`TileLowering`（`src/tile/dsl.rs:91`）；`HostScalar`（`src/pipeline/reference/host.rs:18`）。
- **实现方式**：核心层面向端口 trait，厂商/格式/来源作为适配器实现端口；`Adapter` 内置适配把档案画像转成能力标志（`src/device/framework.rs:126-171`）。
- **场景与意图**：隔离外部系统差异，核心层不感知具体后端/格式。
- **评价**：**【推断】** 端口划分克制（见 §3.2）；`Reader` 与 `Loader` 按所有权拆双端口，判据复用，设计合理。

### 6.4 组合 / 复合模式（结构型）

- **锚点**：`ModuleTree`（`src/prof/module.rs:87`）；`Sequential`（`src/nn/nn.rs:380`）；`Residual`（`src/nn/nn.rs:447`）；`GatedMlp`（`src/nn/nn.rs:327`）；`PipelineStage`/`DevicePipeline`（`src/pipeline/pipeline.rs:19,67`）；`PassPipeline`（`src/graph.rs:118`）。
- **实现方式**：容器持有子节点/子阶段/子 pass，递归收集参数与 state dict；`Module.children()` 返回 `&dyn Module` 列表。
- **场景与意图**：任意模型拓扑、多阶段流水、多图变换串联。
- **评价**：**【推断】** 组合树与 `Module` 默认递归实现配合紧密；`Sequential::push<L: Layer + 'static>` 装箱为 `dyn`（`src/nn/nn.rs:394`），运行期擦除一致。

### 6.5 责任链（行为型）

- **锚点**：算子回退链 `OperatorConfig.fallback`（`src/config/operator.rs:315`）；`resolve_name` 沿回退链递归降级 + `visited` 防环（`src/pipeline/dispatch/registry.rs:249-284`）；策略偏好链 `strategy_chain`（`src/config/operator.rs:259-266`）；候选顺延 `run_any`（`src/pipeline/dispatch/registry.rs:300-301`）。
- **实现方式**：首选内核不合格 → 同算子按名回退 → 配置回退算子名逐级解析；策略链按档位排序候选。
- **场景与意图**：后端缺能力时逐级降级到参考 oracle，保证同输入可复算。
- **评价**：**【推断】** 链上有 visited 防环与资格归因 `explain`（`src/config/operator.rs:176-208`），健壮性考虑到位；回退链存在性/环路在配置期校验（`src/config/mod.rs:275-285`）。

### 6.6 访问者模式（行为型）

- **锚点**：`NodeVisitor`（`src/graph.rs:154`）；`KindCount`（`src/graph.rs:197`）；`VisitorPass`（`src/graph.rs:175`）；`DeadBranchElimination`（`src/graph.rs:237`）；`Graph::accept/accept_mut`（`src/graph.rs:95,103`）。
- **实现方式**：图结构遍历与节点处理分离，新分析/变换作为访问者注入。
- **场景与意图**：算子族计数、死分支消除等图扫描/裁剪。
- **评价**：**【推断】** 与 `Pass` 模式叠加（访问者包成 `VisitorPass` 进 `PassPipeline`），职责分层清晰。

### 6.7 建造者 / 工厂（创建型）

- **锚点**：`Context::new/with_adapter/from_profile`（`src/pipeline/context.rs:110,115,131`）；`Dispatcher::from_profile`（`src/pipeline/dispatch/registry.rs:98`）；`assemble_dispatcher`（`src/pipeline/pipeline.rs:42`）；`WeightBag::new`/`WeightEntry::new`（`src/weight/mod.rs:388,246`）；`Executable::new`（`src/graph.rs:295`）；`ReferenceKernel` 经 `register_reference` 批量装配（`src/pipeline/reference/bridge.rs:77`）。
- **实现方式**：聚合配置/注册表/参考内核产出可运行装配体；构造期完成校验与注册。
- **评价**：**【推断】** 装配函数集中在 pipeline 层，核心层不持有构造细节；未见独立流式 Builder，当前以构造函数 + 装配函数承担建造职责，对骨架规模恰当。

### 6.8 桥接模式（结构型）

- **锚点**：`Backend`/`BackendTensorLike`/`BackendTensor`（`src/tensor.rs:160,175,231`）；单态 `KernelOp<B,E>` ↔ 擦除 `Operator`（`src/prof/operator.rs:227`；`src/pipeline/dispatch/contract.rs:22`）。
- **实现方式**：后端类型家族与元素精度两个维度解耦；擦除视图作为两侧桥接句柄。
- **评价**：**【推断】** 桥接边界即装配单态边界；当前后端实现仅 `CpuBackend`（`src/tensor.rs:279`），桥接的多后端分化能力待 P2 验证。

### 6.9 备忘录 / 快照（创建型/行为型）

- **锚点**：`Checkpoint`（`src/train/checkpoint.rs:12`）；`OptimizerSnapshot`（`src/train/optimizer.rs` 导出）；`Metrics`（`src/weight/mod.rs:260`）；`GradNode.saved` 前向保存量（`src/train/autodiff.rs:32`）。
- **实现方式**：参数/优化器状态/元数据打包快照；反向节点保存前向中间量供 adjoint 使用。
- **评价**：**【推断】** 快照结构清晰；落盘经 `CheckpointIo` 端口适配，未与具体格式耦合。

### 6.10 享元 / 值对象（结构型）

- **锚点**：`Shape`/`Strides`/`DType`/`DeviceId`/`Framework`/`OpKey`/`TileDim`/`AttrValue`（`src/std/shape.rs:12,161`；`src/dtype/dtype.rs:9`；`src/device/device.rs:101`；`src/device/framework.rs:25`；`src/pipeline/dispatch/contract.rs:49`；`src/tile/desc.rs:20`；`src/prof/operator.rs:119`）。
- **实现方式**：小而不可变/`Copy` 的值对象，按值传递，不持有堆分配的后端状态。
- **评价**：**【推断】** 值对象边界统一，跨层传递开销低；`AttrMap`/`HashMap` 承载可变属性，与不可变值对象分工明确。

### 6.11 模式覆盖度说明

**【事实】** 仓内未观察到：观察者事件总线、责任链式中间件管道（除算子回退链）、依赖注入容器（装配以构造函数/参数注入为主）、原型克隆注册、解释器模式（VM 指令流属简化栈式执行，见 §7）。**【占位】** 真实事件/流式回调在源码中未明确体现。

---

## 七、核心链路全流程深度拆解

> 选取四条主链路：A 配置装配 → 派发执行；B 模型层前向；C 训练反向传播；D 推理调度准入。每条链路给出函数签名、逐行语义、下游依赖、设计考量与问题点。

### 链路 A：配置装配 → 上下文/注册表 → 选核 → 参考内核执行

#### A-1 `ProfileConfig::load_shipped` → `load_device_file`

**签名**（`src/config/mod.rs:208,182`）：
`pub fn load_shipped() -> Result<Self>`；`fn load_device_file(paths: &ArchivePaths) -> Result<Self>`。

**逐行语义**（`src/config/mod.rs:182-205`）：

1. `183-186`：取 `paths.device`，转 UTF-8 路径；失败抛 `FrameError::Format`。
2. `187`：`std::toml::load_table(device_path)` 读设备档案为 `Table`。
3. `188`：`DeviceArchive::from_table(&table)` 把设备条目表解析为档案结构。
4. `189-193`：算子档案路径转 UTF-8，`loader::load_operators_file(operators_path)` 解析算子清单；档案缺失退空清单。
5. `194-203`：组装 overlay——设备取档案 `active`；精度/并行/量化/引擎取各 `Default`；算子清单入档；`parse_compress(&table)` 解析压缩段。
6. `204`：`Self::merge(&Self::default(), &overlay).resolve()`——先默认与档案合并，再统一校验。

**下游依赖**：`std::toml`、`DeviceArchive::from_table`、`loader::load_operators_file`、`parse_compress`、`ProfileConfig::merge/resolve`。

**设计考量**：档案路径不按同目录推导，而由清单 `[package.metadata.paths]` 锚定（`src/config/mod.rs:54-80`）；算子档案可选缺失。**【占位】** 运行时 overlay 入口在结构上预留（`merge`），当前 shipped 回路未叠第二层。

**问题点**：`workspace_root()` 用 `env!("CARGO_MANIFEST_DIR")`（`src/config/mod.rs:50-52`），**【推断】** 编译期固化仓根；安装为二进制后档案路径解析会失效，源码未提供运行时档案路径覆盖。

#### A-2 `assemble_dispatcher` 与 `Context::from_profile`

**签名**（`src/pipeline/pipeline.rs:42`；`src/pipeline/context.rs:131`）：
`pub fn assemble_dispatcher(profile: &ProfileConfig) -> Dispatcher`；`pub fn from_profile(profile: &ProfileConfig) -> Self`。

**逐行语义**（`pipeline.rs:42-46`）：
1. `43`：`Dispatcher::from_profile(profile)` 批量灌入算子配置（签名/偏好/回退），不绑内核（`registry.rs:98-102,121-125`）。
2. `44`：`register_reference(&mut dispatcher, profile.device.device.clone())` 把 14 个主机参考内核登记为各族回退（`bridge.rs:77-99`）。
3. `45`：返回装配好的派发器。

**Context 装配**（`context.rs:131-138`）：`active_adapter()` 取活动适配 → `with_adapter(device, framework, adapter)`；内部建空流队列、空内存池、空结果表（`context.rs:120-127`）。

**下游依赖**：`Dispatcher`、`FrameworkAdapter`、`StreamQueue`、`MemoryPool`。

**设计考量**：参考档固定为策略链末位 oracle；后端/厂商内核同键命中时优先（`pipeline.rs:37-41` 注释）。上下文与注册表分离：上下文持环境，注册表持候选内核。

**问题点**：参考内核只以 `F32 + RowMajor` 登记精确/回退键（`bridge.rs:78-79`），F64 虽在 `HostKernel::forward` 下钻分支（`bridge.rs:51-55`），但注册表键仍是 F32；**【推断】** F64 输入选核键不匹配，可能落到回退路径后再报精度不支持。

#### A-3 选核与执行：`Dispatcher::run` → `resolve_name` → `HostKernel::forward`

**签名**（`registry.rs:317`；`contract.rs:110,119`）：
`fn run(&self, kind, ctx, inputs, layout) -> Result<Vec<TensorView>>`；`fn run_named(...)`；`fn select_name(...)`。

**逐行语义（按族 `run`）**：

1. `select`（`registry.rs:142-160`）：构 `OpKey{kind,device,dtype,layout}`；`kind_candidates` 取精确候选与族回退（`registry.rs:163-188`）。
2. `kind_candidates`：策略链来自 `config_by_kind` 的 `policy.strategy_chain()`，未登记退回 `[Reference]`（`registry.rs:177-180`）；精确候选经 `ordered` 按策略档/代价排序（`registry.rs:181-185`）；族回退取 `exact.fallback(kind)`（`registry.rs:186`）。
3. 精确候选首项直接返回；否则回退；都无则抛 `FrameError::Dispatch`（`registry.rs:152-159`）。
4. `run` 取选中内核 `forward(ctx, inputs)`，候选依次顺延、首个成功即返回（`registry.rs:317` 起；`run_any`，`registry.rs:301`）。

**按名 `resolve_name`**（`registry.rs:249-284`）：
1. `prepare_name`：查 `op_configs`；禁用算子抛错；配置偏好覆盖设备/精度/布局（`registry.rs:230-247,217-227`）。
2. `eligible_named` 按资格谓词过滤；`ordered` 排序后首项命中即返回（`registry.rs:261-265`）。
3. 未命中：先按名回退内核（`266-268`）；再沿配置 `fallback` 首项递归，`visited` 防环（`269-273`）。
4. 仍失败：用资格谓词 `explain` 归因到 `dtype/layout/shape/capability`（`registry.rs:274-278`；`operator.rs:176-208`），抛 `Dispatch`。

**内核前向桥**（`bridge.rs:41-61`）：`HostKernel<H>::forward` 取首输入精度，F32 → `run_typed::<f32>`，F64 → `run_typed::<f64>`，其余 `UnsupportedDtype`。

**参考内核逐行**（`kernels.rs:48-61`，`RefMatmul::run_typed`）：
1. `53-55`：解构 `[a,b]`，元数不符抛 `arity` 错误。
2. `56-57`：`read_view::<E>` 把主机字节解物化向量（边界拒绝设备侧不透明存储）。
3. `58`：`matmul(&a,&b)` 纯数学计算。
4. `59-60`：输出形状 `[a.dims[0], b.dims[1]]`，`write_view` 编码回视图，绑定 `ctx.device()`。

**设计考量**：选核与执行共用同一候选解析（`registry.rs:162`）；资格不满足有结构化归因；参考内核在 `HostScalar` 边界单态化，数学 helper 只吃物化向量（`host.rs:1-4`）。

**问题点**：
- 选核键不含形状（`contract.rs:47` 注释：形状进代价估算不进键）；**【推断】** 同键不同形状复用同一内核，尺寸适配责任落在内核内部。
- `config_by_kind` 用 `op_configs.values().find(...)` 线性扫描（`registry.rs:191-193`），算子量大时为 O(n)。
- 参考 matmul 未在审计源码中看到 bias/批维处理分支，逐元素族外的高维广播支持程度源码未明确体现。

### 链路 B：模型层前向（`Linear` → `run_one` → 注册表）

#### B-1 `Linear::forward`

**签名**（`nn.rs:60-66`）：
`fn forward(&self, ctx: &Context, registry: &dyn KernelRegistry, x: &TensorView) -> Result<TensorView>`。

**逐行语义**（`nn.rs:67-83`）：
1. `67-73`：`run_one(ctx, registry, OpKind::Matmul, &[x.clone(), weight.tensor().clone()], "matmul")`——矩阵乘输入与权重，取首输出。
2. `74-82`：若有 bias，再 `run_one(... OpKind::Add, &[y, bias...], "bias add")`。
3. `83`：无 bias 直接返回 `y`。

#### B-2 `run_one`

**签名**（`pipeline.rs:52-58`）：`pub fn run_one<R: KernelRegistry + ?Sized>(ctx, registry, op, inputs, label) -> Result<TensorView>`。

**逐行语义**（`pipeline.rs:59-60`）：
1. `59`：`registry.run(op, ctx, inputs, MemoryLayout::RowMajor)` 走链路 A 选核执行。
2. `60`：`tensor::first_view(outs, label)` 取首输出，空结果带标签报错（`tensor.rs:254`）。

#### B-3 容器串联

- `Sequential::forward`（`nn.rs:414-418`）：克隆入参 `x`，遍历 `layers` 逐个 `layer.forward(ctx, registry, &x)?`，结果回灌 `x`。
- `Residual`：内层前向后与输入逐元素相加，相加经注册表选核，包装器不写算法分支（`nn.rs:443-447` 注释；结构 `447-449`）。

**下游依赖**：`KernelRegistry`、`OpKind::Matmul/Add`、参考/后端内核。

**设计考量**：层只描述调用顺序，算法全部下沉注册表；参数经 `Module::parameters` 登记，state dict 按点分路径收集（`module.rs:43-52`）。

**问题点**：
- 层前向签名吃 `&TensorView` 擦除视图，`Forward<B,E>` 单态 trait（`module.rs:81`）当前未被 `Layer` 体系使用；**【推断】** 两套前向抽象并存，类型化前向通路在骨架期未接线到 `nn` 层。
- `Linear::new` 仅 `ensure_rank2`（`nn.rs:43`），未校验 in_dim 与输入形状一致；形状对账留给内核/装配边界。

### 链路 C：训练反向传播 `GradGraph::backward`

**签名**（`autodiff.rs:81-86`）：
`pub fn backward(&self, root_grad: &[TensorView], params: &mut ParameterSet, _ctx: &Context) -> Result<()>`。

**逐行语义**（`autodiff.rs:88-121`）：

1. `88`：`grads: HashMap<usize, Vec<Vec<TensorView>>>`——节点 id → 各输出槽已收上游梯度列表（多路径汇聚按分量累加）。
2. `89-92`：根边与根梯度 zip 入表；`resize_with(1, Vec::new)` 按槽位建桶。
3. `94`：`self.nodes.iter().rev()`——节点按前向记录顺序排列，逆序即反向拓扑序（`autodiff.rs:37` 注释）。
4. `95`：取出该节点入边累积的上游梯度；无则空默认。
5. `96-99`：`incoming.into_iter().map(accumulate)` 把每槽多份梯度归并为一份；`accumulate` 骨架期保留首份（`autodiff.rs:142-146`）。
6. `101-109`：叶子节点（`leaf_param` 非空）：在 `params` 按名取可变参数，`set_grad(Some(g))` 写入梯度槽；不再向下游传播。
7. `111`：普通节点 `node.func.apply(&grad_out, &node.saved)` 调 adjoint 得各输入梯度。
8. `112-118`：按入边 `(edge, g)` 回灌上游节点对应槽位；槽位不足则 `resize_with` 扩容。
9. `120`：遍历完成返回 `Ok(())`。

**下游依赖**：`Adjoint::apply`（`operator.rs:213-220`）、`ParameterSet::get_mut/set_grad`、`Context`（当前 `_ctx` 未使用）。

**设计考量**：前向/反向共用同一算子族标识与精度上下文（`operator.rs:208-212`）；叶子累积节点 `AccumulateGrad` 吸收梯度不再下传（`autodiff.rs:129-139`）；图每次迭代重建（`autodiff.rs:6` 注释）。

**问题点**：
- `accumulate` 只取首份梯度，未做逐元素相加（`autodiff.rs:141-146` 注释：逐元素加法由注册内核完成）；**【事实】** 多分支汇聚梯度在骨架期会丢分量。
- `_ctx` 未参与反向计算（`autodiff.rs:85`）；梯度张量设备/精度上下文未在反向图绑定。
- `GradNode.func: Box<dyn GradFn>` 为动态分派；保存量 `saved: Vec<TensorView>` 克隆持有，**【推断】** 内存复用与释放策略未体现。
- 未见自动挂载 adjoint 的前向记录闭环：`record` 由骨架逐条登记（`autodiff.rs:46-61`），真实前向算子自动落图属 P2。

### 链路 D：推理调度准入 `Scheduler::schedule`

**签名**（`scheduler.rs:83`）：`pub fn schedule(&mut self, kv: &PagedKvManager) -> Batch`。

**逐行语义**（`scheduler.rs:84-149`）：

1. **running 续算/回收**（`85-97`）：遍历 `running`；`is_finished()` 的置 `Finished` 入 `finished`，否则置 `Running`、记 decode id 并留在 `kept_running`；回写 `running`。
2. **候选排序**（`100-113`）：按 `config.policy` 分流——`Fcfs` 不乱序；`Priority` 按 `priority` 降序（`partial_cmp` 失败退 `Equal`）；`CacheAwareLongestPrefix` 按 `prefix_match_len` 逆序。
3. **预算准入**（`116-137`）：`used_tokens = decode.len()`；遍历 `waiting`：入队即完成的直接交接回收；`fits_batch = (running.len()+prefill.len()) < max_batch`；`fits_budget = used_tokens + prompt.len() <= token_budget`；且 `kv.available() > 0` 才准入，累计 token、入 `prefill/admitted`，其余留 `remaining_waiting`。
4. **回写与成批**（`139-148`）：`waiting = remaining_waiting`；`running.extend(admitted)`；`all = decode + prefill`；返回 `Batch{prefill, decode, all}`。

**下游依赖**：`Request::is_finished/append_token`、`PagedKvManager::available`、`SchedulePolicy`。

**设计考量**：decode 与 prefill 分批标记；批大小、token 预算、KV 余量三道准入；策略可配置。

**问题点**：
- 准入只检查 `kv.available() > 0` 布尔（`130`），未按请求 prompt 长度核算所需块数；**【推断】** 长 prompt 可能超分配，分配失败时点落在后续 `PagedKvManager::alloc`。
- 排序在每次 `schedule` 全量重排 waiting，未见堆结构；**【推断】** 大队列下为 O(n log n)。
- `RequestState::WaitingForMem`（`request.rs:10`）状态已定义，但 `schedule` 准入失败只回留 waiting，未见向 `WaitingForMem` 的状态迁移。

---

## 八、整体设计评价与优化建议

### 1. 架构设计优势（附代码依据）

1. **端口-适配器边界克制且一致**：执行接缝 `ExecutionContext` 只暴露 `device()`（`src/exec.rs:18-21`），注册表抽象 `KernelRegistry` 只留查询/执行面（`src/pipeline/dispatch/contract.rs:83-88`），装配细节不回灌上层；设备/格式/通信/检查点均以 trait 端口隔离。
2. **泛型单态与擦除分派分层清晰**：`KernelOp<B,E>`/`Forward<B,E>` 编译期单态，`Operator`/`Kernel` 装配边界擦除为 `TensorView`，并以 blanket `ExecutableKernel` 适配避免重复转发（`src/prof/operator.rs:222-227`；`src/pipeline/dispatch/contract.rs:73-81`）。
3. **配置全量 typed 化 + 启动期校验闭环**：算子签名、策略、容差、基准档均为具体 struct；`resolve` 串联子配置不变量与跨配置一致性（量化方案 ↔ 存储精度），回退链存在性与环路在装配期拦截（`src/config/mod.rs:162-177`；`src/config/operator.rs:418` 起）。
4. **参考 oracle 兜底保证可复算**：14 个主机参考内核登记为各族回退，后端/厂商内核同键优先、未命中回退参考（`src/pipeline/reference/bridge.rs:77-99`；`src/pipeline/pipeline.rs:37-41`）；数值对拍保留首个失配位置与最大偏差（`src/pipeline/compare.rs:16-35`）。
5. **错误与边界受控**：统一 `FrameError` 分类，跨层 `Result` 返回；形状/偏移/字节长度/区间重叠/参数名均在构造或装配期校验，切片访问不在边界 `unwrap`（`src/std/error.rs:7-37`；`src/weight/mod.rs:183-203,342-377`；`src/format/mod.rs:69-104`）。

### 2. 存在的问题与风险（按严重程度排序）

**P1-1 反向梯度多分支汇聚未真正累加**
- 位置：`src/train/autodiff.rs:142-146`（`accumulate` 取首份）；调用点 `96-99`。
- 负面影响：同一输出多条上游路径时梯度分量被丢弃，训练数值结果错误；当前仅注释声明逐元素加法待注册内核。

**P1-2 两套前向抽象并存且类型化通路未接线**
- 位置：单态 `Forward<B,E>`（`src/prof/module.rs:81-84`）与擦除 `Layer::forward(&Context, &dyn KernelRegistry, &TensorView)`（`src/nn/nn.rs:60-66`）。
- 负面影响：`Forward` 未被 `nn` 层使用，编译期后端/精度检查在模型层落空；长期易形成两套并行模型抽象。

**P1-3 设备侧能力与句柄为占位，端到端设备路径未验证**
- 位置：`FrameworkAdapter::native_handle` 返回零句柄（`src/device/framework.rs:149-151`）；图 lowering 发射标注 P2（`src/graph.rs:293-294`）；`Communicator` 无真实通道（`src/comm.rs:1-7`）。
- 负面影响：审计只能确认接缝与契约，不能确认设备内核执行、通信同步、图编译产物的正确性；风险集中在 P2 落地期。

**P2-1 配置路径编译期固化**
- 位置：`workspace_root()` 取 `env!("CARGO_MANIFEST_DIR")`（`src/config/mod.rs:50-52`）；`OnceLock` 缓存（`124-129`）。
- 负面影响：独立部署后档案定位依赖源码目录；无运行时档案路径注入入口。

**P2-2 选核配置反查为线性扫描**
- 位置：`config_by_kind` 遍历 `op_configs.values().find`（`src/pipeline/dispatch/registry.rs:191-193`）。
- 负面影响：算子清单扩大后选核前置查找为 O(n)；可补 `OpKind -> config` 索引。

**P2-3 参考内核精度/布局覆盖窄**
- 位置：回退键固定 `F32 + RowMajor`（`src/pipeline/reference/bridge.rs:78-79`）；`HostKernel::forward` 仅下钻 F32/F64（`bridge.rs:51-55`）。
- 负面影响：F16/BF16/FP8/量化与列主序输入在参考路径不可执行；对拍覆盖度受限。

**P2-4 调度准入与 KV 块核算脱节**
- 位置：`schedule` 仅判 `kv.available() > 0`（`src/engine/scheduler.rs:130`）；`WaitingForMem` 未迁移（`src/engine/request.rs:10`）。
- 负面影响：长 prompt 准入后可能分配失败；内存等待状态未闭环。

**P3-1 格式分派为 match 闭集，新增格式三处同步**
- 位置：`FormatKind` 枚举（`src/weight/mod.rs:24-31`）、`REGISTRY`（`100-131`）、`read_as/write` match（`src/format/mod.rs:131-150`）。
- 负面影响：扩展格式需改枚举 + 表 + 分派三处，存在漂移面。

**P3-2 算子签名布局/形状下界待派生，骨架期空集合放行**
- 位置：`KernelEligibility.layouts/min_shape` 空集合（`src/config/operator.rs:156-161,336-338`）。
- 负面影响：资格谓词在布局/形状维度暂不拦截，错误候选可能进入排序后才在内核报错。

### 3. SOLID 原则符合度

**单一职责（SRP）——符合度：高（局部偏粗）**
- 符合：`exec` 中立接缝、`std` 基座、`weight` 中性数据与 `format` 编解码分离（`src/weight/mod.rs:8-9`）。
- 偏粗：`Module` 同时管参数、子模块、state dict 收集与回填（`src/prof/module.rs:12-75`）；`Operator` 同时管前向、族名派生、adjoint 挂钩（`src/pipeline/dispatch/contract.rs:22-45`）。

**开闭原则（OCP）——符合度：中高**
- 符合：新增内核实现 `Kernel` 注册即可被选中，不改选核逻辑；新算子走 `OpKind::Custom` + 按名绑定（`src/prof/operator.rs:47-48`）。
- 不足：格式族、`DType`、`OpKind` 内置族为闭集枚举，新增需改枚举与分派 match；图 Pass、优化器、采样器、通信后端端口已开，但格式自注册未开。

**里氏替换（LSP）——符合度：高**
- 所有 trait 实现保持契约语义：参考内核、适配器、优化器、访问者均可替换基 trait 对象；`Kernel` 默认策略 Reference、`Operator` 默认 adjoint None，覆写不破坏基类承诺（`src/pipeline/dispatch/contract.rs:25-44,61-68`）。
- 风险点：`HostKernel` 仅支持 F32/F64，其余精度在运行时报 `UnsupportedDtype`（`bridge.rs:51-55`），属实现面受限而非契约违反。

**接口隔离（ISP）——符合度：高**
- 端口按能力拆分：`Reader`/`Loader` 分借/拷路径；`ExecutionContext` 最小化；`Scalar` 能力分层 `Numeric/Arithmetic/Comparable/Float`（`src/std/scalar.rs:42-66`）。
- 不足：`KernelRegistry` 把按族/按名/执行/读配置聚合在一个 trait（`contract.rs:88-129`），实现者需同时满足五类方法。

**依赖倒置（DIP）——符合度：高**
- 高层 `nn`/`train`/`graph` 依赖 `KernelRegistry`/`Optimizer`/`Module`/`Adjoint` 抽象，具体 `Dispatcher`/`Sgd`/参考内核在装配边界注入（`src/train/optimizer.rs:34-39`；`src/pipeline/pipeline.rs:69-77`）。
- 反向引用仅存在于测试期：`pipeline/reference/mod.rs:39` 的 `#[cfg(test)] use train::autodiff`；生产依赖图无上层下沉。

### 4. 重构优化建议（可落地、分优先级）

**P0（纠错与闭环，先于设备落地）**
1. 补齐梯度累加：在 `accumulate` 经注册表逐元素加总多分支梯度，或在反向节点按槽位累加后再传 adjoint（`src/train/autodiff.rs:96-99,142-146`）。
2. 打通类型化前向：让 `Layer` 持有/桥接 `Forward<B,E>`，或明确废弃 `Forward` 单一通路，消除双抽象（`src/prof/module.rs:81`；`src/nn/nn.rs:60`）。
3. 反向图绑定执行上下文：把 `_ctx` 用于设备/精度选择，梯度张量与参数同设备（`src/train/autodiff.rs:85`）。

**P1（装配与选核加固）**
4. 补 `OpKind -> OperatorConfig` 索引，消除 `config_by_kind` 线性扫描（`src/pipeline/dispatch/registry.rs:191-193`）。
5. 扩展参考内核精度/布局覆盖：为 F16/BF16 与列主序登记键，或在回退键解析时做精度降级对账（`src/pipeline/reference/bridge.rs:78-79`）。
6. 调度准入按 prompt 长度预核算 KV 块；准入失败迁移 `WaitingForMem`，待块释放后重新排队（`src/engine/scheduler.rs:128-137`）。
7. 配置路径支持运行时覆盖：`ProfileConfig` 接受显式路径参数，`OnceLock` 仅作测试缓存（`src/config/mod.rs:50-52,124-129`）。

**P2（扩展性与完备度）**
8. 格式适配注册表化：`WeightFormat` 自注册到 `FormatKind` 解析表，`read_as/write` 改为查表分派（`src/format/mod.rs:131-150`）。
9. 派生资格谓词的布局集合与形状下界，从 `TensorSpec` 自动填充 `KernelEligibility`（`src/config/operator.rs:333-340`）。
10. 抽样策略抽象为统一 trait（对齐 `Optimizer`），`Greedy/TopP` 为其实现（`src/engine/sampler.rs:43,53`）。
11. 模型层形状前置校验：`Linear` 构造/前向核对 in_dim 与输入维，错误在装配期暴露（`src/nn/nn.rs:43,67-73`）。

**【占位说明】** 设备后端 FFI、真实图 lowering、通信库对接、设备侧内存池与流队列实现属源码已标注的 P2 范围；本报告不对其内部实现质量下结论。

---

## 补充：全局依赖图谱

### 1. 模块间依赖矩阵

> 口径：生产代码 `use crate::…`（去除 `#[cfg(test)]` 与文档链接）；入度 = 被多少其他模块直接引用，出度 = 直接引用多少其他模块。度数为基于源码 import 的近似值。

| 模块 | 出度（直接依赖） | 入度（被依赖） | 定位 |
|---|---|---|---|
| `std` | 1（`compress→dtype`，余者自洽） | 极高（全仓基座） | 稳定基座，核心被依赖模块 |
| `dtype` | 1（`std`） | 高 | 精度/量化基础 |
| `storage` | 3（`device,dtype,std`） | 中高 | 数据承载 |
| `tensor` | 5（`device,dtype,prof,std,storage`） | 极高 | 跨边界视图枢纽 |
| `device` | 2（`std,dtype`） | 中高 | 设备/框架抽象 |
| `config` | 4（`device,dtype,prof,std`） | 中 | 配置画像 |
| `prof` | 2（`std,tensor`） | 中高 | 算子/模块/参数模型 |
| `exec` | 3（`device,std,tensor`） | 低中 | 中立执行接缝 |
| `graph` | 5（`device,exec,prof,std,tensor`） | 低中 | IR 与 VM |
| `pipeline/dispatch` | 7（`config,device,dtype,exec,prof,std,tensor`） | 高 | 派发装配核心 |
| `pipeline/reference` | 7（`device,dtype,exec,prof,std,storage,tensor`；测试期引 `train`） | 中 | 参考内核 |
| `pipeline/context` | 3（`device,dtype,std`） | 高 | 装配上下文 |
| `pipeline/pipeline` | 8（`comm,config,dtype,graph,prof,std,storage,tensor`） | 中 | 阶段编排 |
| `nn` | 5（`device,pipeline,prof,std,tensor`） | 低 | 模型层 |
| `engine` | 5（`config,dtype,pipeline,std,weight`） | 低 | 推理服务 |
| `train` | 9（`comm,device,dtype,exec,pipeline,prof,std,storage,tensor`） | 低 | 训练子系统 |
| `weight` | 5（`device,dtype,std,storage,tensor`） | 中 | 权重包 |
| `format` | 6（`device,dtype,storage,tensor,weight,std`） | 低 | 格式适配 |
| `comm` | 2（`std,tensor`） | 低中（`pipeline,train`） | 通信契约 |
| `tile` | 5（`device,dtype,prof,std,tensor`） | 低 | 分块 DSL |
| `testkit` | 单向依赖主 crate `llm2` | 0（外部构件） | 测试基座 |
| `xtask` | 依赖 `llm2::std::toml` 渲染 | 0（外部构件） | 门禁编排 |

**核心依赖模块**：`std`、`tensor`、`dtype`、`prof`（入度最高，被上层广泛复用）。
**不稳定/被改动风险模块**：`pipeline/dispatch`（出度 7，汇聚配置/设备/精度/执行接缝）、`train`（出度 9）、`format`（与 `weight` 双向仅文档注释、代码单向 `format→weight`）。

### 2. 循环依赖检测

**【事实】** 生产代码依赖图**未检出模块间循环依赖**：

- `weight ↔ format`：`format` 代码引用 `weight::WeightBag`（`src/format/mod.rs:28`）；`weight/mod.rs:8,22` 对 `crate::format` 仅为文档链接（`/// [` 注释），无 `use` 语句，不构成代码回边。
- `pipeline/reference ↔ train`：`reference/mod.rs:39` 的 `use crate::train::autodiff` 在 `#[cfg(test)]` 内，不进入生产编译。
- `config` 内部 `crate::config::Config` 为同 crate 自引用，非跨模块环。
- `testkit`/`xtask` 单向依赖主 crate，主 crate 不反向依赖（`testkit/src/lib.rs:1-4`）。

**【推断】** 若后续把 `train` 的类型化通道下沉到 `prof`/`tensor`，需保持 `train → pipeline/prof` 单向，避免 `reference ↔ train` 在生产侧成环。

### 3. 隐性依赖盘点（未经接口抽象、直接依赖具体实现的点位）

1. **`Dispatcher` 具体结构被装配函数直构**：`assemble_dispatcher` 直接返回具体 `Dispatcher`（`src/pipeline/pipeline.rs:42-46`）；`DevicePipeline` 内部装箱 `Box<dyn KernelRegistry>`，但装配源头绑定具体类型。
2. **参考内核清单硬编码在装配桥**：14 个内核类型逐一 `Arc::new(HostKernel::new(...))` 列入 `vec!`（`src/pipeline/reference/bridge.rs:80-95`）；新增参考算子需改该清单代码，非纯配置驱动。
3. **格式分派直连具体格式结构**：`read_as/write` 逐条匹配 `SafeTensorsFormat/GgufFormat/L2mFormat/...`（`src/format/mod.rs:131-150`），具体格式类型直接出现在编排 match 中。
4. **设备栈门控硬编码**：`compiled()` 以 `cfg!(feature=...)` 逐一列举 metal/cuda/opencl/sycl/vulkan/rocm（`src/device/framework.rs:184-192`）；栈→feature 映射留在代码内。
5. **压缩/位打包/sha2 为具体实现**：`std::compress`、`std::sha2` 直接提供函数式实现，未抽象为可替换 codec trait（对比 `QuantCodec` 的注册表模式）。
6. **采样器未走接口**：`GreedySampler`/`TopPSampler` 为具体结构，调度/引擎调用点未见统一采样 trait 抽象（`src/engine/sampler.rs:43,53`）。
7. **配置档案路径隐式约定**：缺省相对路径 `.cargo/device/*.toml` 固化在代码常量（`src/config/mod.rs:46-47`），路径事实源部分硬编码（清单 metadata 可覆盖）。

---

## 附：审计自检结论

- 本报告所有模块、trait、结构与函数均来自仓内源码遍历；行号锚点对应本次读取的源码版本。
- 事实与推断已分栏标注；设备后端、通信通道、图 lowering、设备侧内存管理等未落地部分，均按「占位/P2」处理，未据注释反推其实现正确性。
- 未引用仓外官方文档；仓内 `.cargo/device/*.toml`、`.cargo/i18n/*.toml` 作为随仓配置证据引用。

