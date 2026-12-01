# llm 全维度架构与设计审计报告

> 审计对象：本机工程目录 `/Users/fei/Documents/llm`（crate 名 `llm`，`Cargo.toml:2`）。
> 审计方法：仅遍历本仓 `src/`、`testkit/`、`xtask/`、`.cargo/` 内源码与随仓档案；所有结论锚定到源码行号。未引用任何外部官方文档；凡代码未直接体现的设计意图，均标注「源码未明确体现」或「基于代码推测」。
> 证据分级：**【事实】**= 源码可直接核对的代码内容；**【推断】**= 由代码证据推导的判断；**【占位】**= 源码注释或结构显式声明为骨架 / P2 待落地。
> 规模基线（本轮实测）：`src` Rust 源码合计 **30,409 行 / 81 个 `.rs` 文件**；工作区成员 `testkit` **5,142 行**、`xtask` **1,088 行**；`src` 内 `rstest!` 用例登记 **507** 处；宏定义在 `src/test.rs:23`；`unsafe` 关键字命中 **60** 处，分布于 `src/device/driver.rs`（49）、`src/storage.rs`（7）、`src/reference.rs`（4）；`P2` 待落地注释 **35** 处。
> 审计轮次：自主反思验证优化文档，结论以本轮源码快照为准。

---

## 零、全局符号总览表

> 「被依赖次数」口径：按引用该符号的 `src/` 文件数统计（词边界正则 `\b符号\b`，含 `use`、类型标注、trait 调用；含定义文件自身；测试模块计入）。未单独计数者记 `—`。符号定义锚点均经源码回读核对。

| 符号类型 | 符号名称 | 所在文件 | 核心职责 | 被依赖次数 |
|---|---|---|---|---|
| 错误枚举 | `FrameError` | `src/std/error.rs:9-39` | 统一领域错误：形状不匹配 / 派发失败 / 不支持精度 / 不支持设备 / 格式 / OOM / 未找到 / 不变量 / 未实现 / 内部 | 50 |
| 结果别名 | `Result<T>` | `src/std/error.rs:41` | 全仓跨层返回值别名 `Result<T, FrameError>` | 60 |
| 错误构造宏 | `bad!` | `src/std/error.rs:44-47` | 统一构造 `FrameError::Format` | — |
| 标量基座 trait | `Scalar` | `src/std/scalar.rs:24` | 元素类型约束：`Copy + Default + Send + Sync + 'static` + 关联 `DTYPE` | 8 |
| 数值能力 trait 栈 | `Zero / One / Numeric / Arithmetic / Comparable / Float` | `src/std/scalar.rs:30,36,42,47,58,66` | 零元 / 壹元 / 加法乘法 / 四则取余取负 / 序比较 / 浮点数学能力分层 | 6 |
| 形状值对象 | `Shape` | `src/std/shape.rs:12` | 维度向量 + 逐维越界校验 + numel 受控溢出计算 | 14 |
| 分块尺寸 | `BlockTile` | `src/std/shape.rs:136` | M/N/K 二维/三维 tile 尺寸值对象 | 1 |
| 内存布局 | `MemoryLayout` | `src/std/shape.rs:154` | 行主序 / 列主序 / 分块布局闭集 | 13 |
| 步长 | `Strides` | `src/std/shape.rs:182` | 步长推导、偏移计算与连续性判定 | 3 |
| 精度枚举 | `DType` | `src/dtype/dtype.rs:9` | 浮点 / 整型 / 块量化精度闭集 | 33 |
| 量化编解码 trait | `QuantCodec` | `src/dtype/codec.rs:17` | 块量化编解码契约：块长 / 块字节 / 解包 / 打包 | 3 |
| 量化注册表 | `codec()` | `src/dtype/codec.rs:105` | `DType -> &'static dyn QuantCodec` 静态闭集查表 | 3 |
| 内存块 trait | `MemoryBlock` | `src/storage.rs:31` | 不透明内存块端口（主机字节 / mmap / 设备外存） | 1 |
| mmap 块 | `MmapBlock` | `src/storage.rs:41` | 文件映射内存块，手工 `unsafe impl Send/Sync` | 1 |
| 存储种类 | `StorageKind` | `src/storage.rs:120` | 主机字节 / mmap / 设备外存枚举 | 1 |
| 存储 | `Storage` | `src/storage.rs:147` | 设备 / 精度 / 对齐 / 块类型 + 主机字节视图，`Arc` 计数 | 14 |
| 后端张量出口 trait | `BackendTensorLike<E>` | `src/tensor.rs:157` | 擦除视图出口：`view()` / `into_view()` | — |
| 后端抽象 trait | `Backend` | `src/tensor.rs:177` | 后端缓冲句柄 + 关联张量类型，`'static + Send + Sync` | 5 |
| 类型化张量 | `TypedTensor<R, E>` | `src/tensor.rs:196` | 编译期秩 `R` + 元素类型 `E` 绑定的包装 | — |
| 后端标记张量 | `BackendTensor<B>` | `src/tensor.rs:238` | 编译期阻止跨后端误用的包装 | — |
| 视图取首工具 | `first_view()` | `src/tensor.rs:285` | 取内核输出首视图，空列表按不变量违约上报 | — |
| 设备标识 | `DeviceId` | `src/device/device.rs` | 运行时实例：大类 + 厂商 + 序号 | 22 |
| 设备大类 | `DeviceKind` | `src/device/device.rs` | CPU/GPU/NPU/APU/加速器闭集 | — |
| 厂商标签 | `Vendor` | `src/device/device.rs` | 开放登记的厂商分类标签 | — |
| 探测端口 trait | `DeviceProbe` | `src/device/framework.rs:155` | 设备枚举端口 | — |
| 驱动端口 trait | `NativeDriver` | `src/device/driver.rs:84` | 能力判定 / 打开 / 取原生句柄 | — |
| 固件端口 trait | `FirmwareReport` | `src/device/framework.rs` | 版本 / 健康 / 能力实测 | — |
| 适配 trait | `FrameworkAdapter` | `src/device/framework.rs` | 框架画像 + 归属判定 + 句柄 + 能力 | 6 |
| 平台 trait | `Platform` | `src/device/framework.rs` | 三端口（probe/driver/report）聚合 | — |
| 参考平台 | `ReferencePlatform` | `src/device/framework.rs:319` | 常驻 CPU 参考平台实现 | — |
| 档案平台 | `BundlePlatform` | `src/device/framework.rs:374` | 档案归属快照 + 配置驱动端口 | — |
| 编译门控表 | `GATED_FEATURES` | `src/device/framework.rs:496` | `(feature 名, cfg! 判定)` 闭集 | — |
| 平台注册表 | `FrameworkRegistry` | `src/device/framework.rs:509` | 启动时装入平台，运行时按设备解析适配 | — |
| 执行上下文 trait | `ExecutionContext` | `src/contract.rs:27` | 设备标识 + 能力画像中立接口 | — |
| 可执行内核 trait | `ExecutableKernel` | `src/contract.rs:41` | 图编译产物持有的前向句柄 | — |
| 归约枚举 | `ReduceOp` | `src/contract.rs:50` | Sum/Mean/Max/Min | — |
| 通信组 trait | `Communicator` | `src/contract.rs:58` | all_reduce/all_gather/reduce_scatter/broadcast/send/recv/barrier | 3 |
| 擦除算子 trait | `Operator` | `src/contract.rs:88` | 定义 / 前向 / 可选 adjoint 钩子 | 9 |
| 选核键 | `OpKey` | `src/contract.rs:115` | 算子族 + 设备 + 精度 + 布局 | — |
| 内核 trait | `Kernel` | `src/contract.rs:123` | 算子 + 策略档位 + 可选 autotune 代价 | 7 |
| 注册表 trait | `KernelRegistry` | `src/contract.rs:154` | 选核 / 按名选核 / 便捷执行 / 读配置 | 9 |
| 策略档位 | `KernelStrategy` | `src/strategy.rs:15` | reference/vectorized/blas/vendor 档位 | — |
| 资格谓词 | `KernelEligibility` | `src/strategy.rs:38` | 精度 / 布局 / 形状 / 能力匹配 | — |
| 内核策略 | `KernelPolicy` | `src/strategy.rs:95` | 策略链 + 资格谓词组合 | — |
| 算子族枚举 | `OpKind` | `src/prof/operator.rs:16` | 内置族 + `Custom(String)` 开放标签 | 18 |
| 算子标签 | `OpLabel` | `src/prof/operator.rs:82` | 族 / 按名错误标签归一 | — |
| 属性值 | `AttrValue` / `AttrMap` | `src/prof/operator.rs:126,135` | 下沉内核的标量常量表 | — |
| 算子定义 | `OpDef` | `src/prof/operator.rs:195` | 族 + 唯一名 + 属性 | — |
| 反向函数 trait | `Adjoint` | `src/prof/operator.rs:220` | 局部反向：`apply(grad_out, saved)` | 4 |
| 单态内核 trait | `KernelOp<B, E>` | `src/prof/operator.rs:234` | 编译期后端 + 精度单态内核 | — |
| 参数 | `Parameter` | `src/prof/parameter.rs` | 持有值视图 + 梯度槽 | 6 |
| 参数集合 | `ParameterSet` | `src/prof/parameter.rs` | 名 → 参数表，梯度累积 | 6 |
| 模块 trait | `Module` | `src/prof/module.rs:13` | 参数 / 子模块 / state_dict 树遍历 | 5 |
| 前向 trait | `Forward<B, E>` | `src/prof/module.rs:88` | 后端 + 精度单态前向签名 | — |
| 模块树 | `ModuleTree` | `src/prof/module.rs:94` | 模块组合节点 | — |
| 参数仓库 | `ParamStore` | `src/prof/store.rs:14` | 参数登记与取值 | — |
| 配置基座 trait | `Config` | `src/profile.rs:40` | `validate()` 自校验 | — |
| 引擎配置 | `EngineConfig` | `src/profile.rs:48` | 批大小 / token 预算 / 块大小 / 显存利用率 | — |
| 精度配置 | `PrecisionConfig` | `src/profile.rs:110` | 计算 / 存储 / KV 精度 | — |
| 并行配置 | `ParallelConfig` | `src/profile.rs:161` | 并行维度与度 | — |
| 量化配置 | `QuantConfig` | `src/profile.rs:222` | 方案 / 组大小 / 族映射 | — |
| 张量规格 | `TensorSpec` | `src/profile.rs:274` | 形状 / 精度 / 布局基准规格 | — |
| 容差规格 | `ToleranceSpec` | `src/profile.rs:316` | atol/rtol，按精度取档 | — |
| 基准规格 | `BenchSpec` | `src/profile.rs:377` | 代表形状 / 采样 / 测量时长 / 字节数 | — |
| 算子配置 | `OperatorConfig` | `src/profile.rs:415` | 签名 / 偏好 / 资格 / 回退链 / 容差 | — |
| 算子集配置 | `OperatorSetConfig` | `src/profile.rs:469` | 算子配置列表容器 | — |
| 画像配置 | `ProfileConfig` | `src/profile.rs:759` | 设备 / 框架 / 算子 / 内核 / 并行 / 精度 / 量化聚合 | 8 |
| 图节点 id | `NodeId` | `src/graph.rs:18` | 图节点下标身份 | — |
| 图边 | `Edge` | `src/graph.rs:22` | 入边 + 输出槽 | — |
| 图节点 | `Node` | `src/graph.rs:29` | 算子定义 + 输入边 + 属性 | — |
| 计算图 | `Graph` | `src/graph.rs:39` | 节点 + 边 + 拓扑遍历 | 3 |
| 编译 Pass trait | `Pass` | `src/graph.rs:112` | 图变换入口 | 2 |
| Pass 流水线 | `PassPipeline` | `src/graph.rs:118` | Pass 有序列表 | — |
| 访问者 trait | `NodeVisitor` | `src/graph.rs:154` | 节点 / 图访问回调 | 1 |
| 访问者适配 Pass | `VisitorPass` | `src/graph.rs:175` | 把访问者包成 Pass | — |
| 指令枚举 | `VMInstruction` | `src/graph.rs:269` | 寄存器式 VM 指令闭集 | — |
| 可执行产物 | `Executable` | `src/graph.rs:286` | 编译后指令序列 | — |
| VM 执行器 | `VMExecutor` | `src/graph.rs:313` | 寄存器帧 + 指令派发 | — |
| 流 trait | `Stream` | `src/context.rs:13` | 命令入队 / 同步 / 空闲查询 | — |
| 流队列 | `StreamQueue` | `src/context.rs:21` | 多 Stream 轮转 | — |
| 内存池 | `MemoryPool` | `src/context.rs:46` | 尺寸分级空闲链表簿籍 | — |
| 执行上下文 | `Context` | `src/context.rs:122` | 设备 / 框架 / 适配 / 流 / 池 / 结果表 | 6 |
| 候选表泛型 | `CandidateTable<K, F>` | `src/registry.rs:36` | 列表键候选队列 + 回退键兜底同构抽象 | — |
| 选核注册表 | `Dispatcher` | `src/registry.rs:86` | 双轨登记 + 资格过滤 + 策略排序 + 失败顺延 | 7 |
| 流水阶段 | `PipelineStage` | `src/pipeline.rs:19` | 一段图 + 绑定上下文 + 编译产物 | — |
| 装配工厂 | `assemble_dispatcher()` | `src/pipeline.rs:43` | 画像配置 + 档案内核登记 | — |
| 单输出执行工具 | `run_one()` | `src/pipeline.rs:124` | 选核 → 前向 → 取首视图 | — |
| 设备流水 | `DevicePipeline` | `src/pipeline.rs:139` | 阶段序列 + 抽象注册表 + 并行配置 | — |
| 引擎输出 | `EngineOutput` | `src/engine/mod.rs:25` | 请求 id / token / 文本 / 完成标记 | — |
| 引擎 | `Engine` | `src/engine/mod.rs:33` | 调度器 + KV + 流水 + 采样 + 分词 + 权重 | — |
| 调度器 | `Scheduler` | `src/engine/scheduler.rs` | waiting/running 混批，token 预算 | 2 |
| 分页 KV 管理器 | `PagedKvManager` | `src/engine/paged_kv.rs` | 块池 + 块表 + 引用计数 CoW | 4 |
| 采样器 trait | `Sampler` | `src/engine/sampler.rs` | 采样策略端口 | 2 |
| 分词器 trait | `Tokenizer` | `src/engine/tokenizer.rs` | 编码 / 解码端口 | 2 |
| 请求 | `Request` | `src/engine/request.rs` | 输入 token / 停止条件 / 序列身份 | — |
| 格式枚举 | `FormatKind` | `src/weight/mod.rs:24` | 支持的权重格式闭集 | — |
| 格式描述符 | `FormatDescriptor` | `src/weight/mod.rs:93` | magic / 扩展名 / 读写字面量 | — |
| 格式注册表 | `REGISTRY` | `src/weight/mod.rs:103` | 随仓格式描述常量表 | — |
| 权重条目 | `WeightEntry` | `src/weight/mod.rs:252` | 名 / 形状 / 精度 / 量化元 / 分片元 / 字节 | — |
| 权重包 | `WeightBag` | `src/weight/mod.rs:391` | 条目表 + 指标 + 归属名校验 | 10 |
| 分片清单 | `ShardManifest` | `src/weight/manifest.rs:34` | 多分片归并引用表 | — |
| 过滤规则 | `FilterRule / FilterConfig` | `src/weight/naming.rs:12,38` | 后代前缀白/黑名单 | — |
| Merkle 根 | `root() / Proof` | `src/weight/merkle.rs:67,81` | 叶子摘要树 + 单条证明 | — |
| 流索引 trait | `StreamIndex` | `src/format/stream.rs:44` | 格式索引编解码端口 | — |
| 层 trait | `Layer` / `LayerCore` | `src/nn/contract.rs:24,63` | 模块扩展 + 族标识/属性/前向；编译期后端精度单态前向 | — |
| 层工厂 trait | `LayerFactory` | `src/nn/contract.rs:69` | 族标识 + 按蓝图/参数/子层装箱 | — |
| 算子层注册表 | `LayerRegistry` | `src/nn/contract.rs:85` | 族 → 工厂注册表，按蓝图解析构建 | 3 |
| 内置层注册表 | `builtin_registry()` | `src/nn/layers.rs:557` | 随仓内置层工厂装配 | — |
| 反向图边 | `GradEdge` | `src/train/autodiff.rs:24` | 节点 + 输出槽 | — |
| 反向图节点 | `GradNode` | `src/train/autodiff.rs:30` | 反向函数 + 入边 + 保存值 + 叶子参数 | — |
| 反向图 | `GradGraph` | `src/train/autodiff.rs:40` | 节点列表 + 根边，逆序拓扑 | — |
| 优化器 trait | `Optimizer` | `src/train/optimizer.rs:25` | `step / zero_grad / name` | — |
| SGD | `Sgd` | `src/train/optimizer.rs:119` | 标准动量随机梯度下降 | — |
| AdamW | `AdamW` | `src/train/optimizer.rs:250` | 解耦权重衰减 + 偏差校正 | — |
| 检查点 | `Checkpoint` / `CheckpointIo` | `src/train/checkpoint.rs:12,39` | 快照数据 + 存取端口 | — |
| 内核工厂函数 | `KernelFactoryFn` | `src/reference.rs:1546` | `fn(name, device, dtype, layout) -> Option<Arc<dyn Kernel>>` | — |
| 参考内核工厂 | `reference_factory()` | `src/reference.rs:1549` | ref-* 键实例化主机参考内核 | — |
| 配置驱动装配 | `register_kernels()` | `src/reference.rs:1581` | 档案遍历 + 门控 + 双轨登记 | — |
| 对拍报告 | `CompareReport / compare()` | `src/reference.rs:1676,1712` | 逐元素容差核对与失配定位 | — |
| 档案路径锚点 | `ArchivePaths / archive_paths()` | `src/meta.rs:62,141` | 随仓 TOML 路径事实源 | — |

---

## 一、项目全局概览（客观事实）

### 1.1 项目定位与核心能力

**【事实】** 本仓为单一 Rust crate，crate 名 `llm`，自述为「单 crate 大模型推理 / 训练框架骨架」（`src/lib.rs:1`；`README.md:1`）。`src/lib.rs:45-65` 声明的公开模块覆盖：执行上下文、中立契约、设备与框架适配、精度、引擎、权重格式、图 IR、元档案、神经网络层、流水编排、算子画像、主机参考内核、选核注册表、标准库、存储、策略、张量视图、分块 DSL、训练反向图与优化器、权重包。

**【事实】** 核心能力边界（由源码直接体现）：

- **张量与存储**：不可变视图 `TensorView`（`src/tensor.rs`）+ 存储块 `Storage`（`src/storage.rs:147`）+ 形状/步长/布局（`src/std/shape.rs`）+ 精度与量化块尺寸（`src/dtype/`）。
- **设备与框架适配**：设备标识、厂商框架端口（probe/driver/report）、平台注册表与编译门控（`src/device/`）。
- **算子与选核**：擦除算子/内核契约、双轨注册表、策略链位次与资格谓词、失败顺延（`src/contract.rs`、`src/registry.rs`）。
- **图与执行**：图节点/边、Pass 流水线、访问者、寄存器式 VM（`src/graph.rs`）；设备流水阶段编排（`src/pipeline.rs`）。
- **推理引擎**：请求、连续批处理调度、分页 KV、采样、分词端口（`src/engine/`）。
- **训练**：反向图、SGD/AdamW、检查点端口（`src/train/`）。
- **权重与格式**：命名权重包、分片清单、过滤/改名、Merkle 证明、safetensors/gguf/L2MF 适配（`src/weight/`、`src/format/`）。
- **压缩**：CRC32、帧编码、RANS/并行块压缩（`src/std/compress/`）。

**【占位】** 源码注释与 `#[allow(dead_code)]` 明确标注：真实设备内核执行、权重二进制加载、原生上下文句柄填充属 P2 待落地（`src/engine/mod.rs:32`；`src/reference.rs:1579`；`src/device/framework.rs:200,208,231`）。

### 1.2 技术栈与依赖

**【事实】** `Cargo.toml`：

- 语言：Rust（workspace 成员 `testkit`、`xtask`；根 crate `llm`）。
- 运行时依赖：仅引入 `toml`（解析 + serde，`README.md:2` 自述「不挂 derive / JSON」；JSON 由 `src/std/json.rs` 自研）。
- 编译特性门控：`cuda / metal / metal-mps / opencl / sycl / vulkan / rocm / musa`（`Cargo.toml` `[features]`；门控表 `src/device/framework.rs:496-505`）。
- 测试体系：自研 `rstest!` 宏（`src/test.rs:23`），禁止裸 `#[test]`（项目约定，见用户画像；源码内 507 处 `rstest!` 登记可核）。
- 构建方式：`cargo` 普通检查/测试；`xtask` 提供任务入口（`xtask/src/main.rs`、`runner.rs`、`stage.rs`、`test.rs`）。

**【事实】** 全仓 `unsafe` 分布：`src/device/driver.rs` 49 处（FFI 桥：`unsafe extern "C" fn`、`from_raw_parts`、`unsafe impl Send/Sync`）、`src/storage.rs` 7 处（mmap 块构造与切片）、`src/reference.rs` 4 处。

### 1.3 文件结构与模块划分

**【事实】** 按顶层模块（`src/lib.rs:45-65`）梳理：

| 模块目录 | 核心文件 | 职责 |
|---|---|---|
| `src/std/` | `error.rs`、`shape.rs`、`scalar.rs`、`toml.rs`、`json.rs`、`wire.rs`、`zip.rs`、`sha2.rs`、`name.rs`、`i18n.rs`、`compress/` | 叶子基础：错误、形状/步长/布局、标量能力 trait 栈、TOML 取值与 `FromSource` 中性转换契约、JSON 取值、LE 字节线序、压缩编码 |
| `src/storage.rs` | — | 不透明内存块 trait、mmap 实现、存储种类与 `Storage` |
| `src/tensor.rs` | — | 后端抽象、视图出口 trait、秩/精度/后端三层包装 |
| `src/dtype/` | `dtype.rs`、`codec.rs`、`float.rs` | 精度闭集、块量化编解码契约与静态注册表 |
| `src/device/` | `device.rs`、`framework.rs`、`registry.rs`、`driver.rs`、`hardware.rs`、`firmware.rs` | 设备标识、平台/适配/三端口、档案结构、厂商驱动 FFI 桥 |
| `src/meta.rs` | — | schema 版本、档案路径锚点 |
| `src/strategy.rs` | — | 策略档位、资格谓词、内核策略 |
| `src/profile.rs` | — | 各域配置结构、校验、分层合并、档案解析 |
| `src/contract.rs` | — | 执行上下文、可执行内核、通信组、擦除算子/内核/注册表中立契约 |
| `src/registry.rs` | — | `Dispatcher` 双轨登记与选核/执行 |
| `src/prof/` | `operator.rs`、`parameter.rs`、`module.rs`、`store.rs` | 算子定义、参数、模块树、参数仓库 |
| `src/graph.rs` | — | 图 IR、Pass、访问者、VM |
| `src/tile/` | `dsl.rs`、`desc.rs`、`config.rs`、`primitives.rs` | 分块 DSL、描述、调度注解、原语 |
| `src/nn/` | `contract.rs`、`kind.rs`、`spec.rs`、`layers.rs` | 层契约、层族、层规格、内置层与注册表 |
| `src/train/` | `autodiff.rs`、`optimizer.rs`、`checkpoint.rs` | 反向图、优化器、检查点 |
| `src/pipeline.rs` | — | 阶段编排、装配工厂、流水执行 |
| `src/engine/` | `mod.rs`、`scheduler.rs`、`paged_kv.rs`、`sampler.rs`、`request.rs`、`tokenizer.rs` | 请求调度、分页 KV、采样、分词 |
| `src/weight/` | `mod.rs`、`manifest.rs`、`naming.rs`、`merkle.rs`、`patch.rs`、`source.rs` | 权重包、分片、命名规则、摘要、补丁、来源 |
| `src/format/` | `mod.rs`、`format.rs`、`stream.rs`、`container.rs`、`wire.rs` | 主流格式适配与自有 L2MF 线序 |
| `src/reference.rs` | — | 主机 oracle 参考内核、工厂、配置驱动登记、对拍 |
| `src/cli/` | `cmd.rs`、`cli.rs`、`app.rs`、`build.rs`、`inspect.rs` | 命令目录、解析、分派、处理器 |
| `src/test.rs` | — | 自研测试宏与测试桩夹具 |
| `testkit/src/` | `unit.rs`、`prop.rs`、`e2e.rs`、`bench.rs`、`baseline.rs`、`cov.rs`、`gate.rs`、`fuzz.rs`、`verify.rs`、`corpus.rs`、`rng.rs`、`shrink.rs`、`mutate.rs`、`cases.rs`、`measure.rs`、`iai.rs` | 测试/基准/回归/覆盖/语料/变异工具集 |
| `xtask/src/` | `main.rs`、`runner.rs`、`stage.rs`、`test.rs` | 工程任务编排 |

### 1.4 核心符号索引

见「零、全局符号总览表」。补充全局配置项：随仓档案位于 `.cargo/device/`（`device.toml`、`framework.toml`、`operators.toml`、`registry.toml`、`driver.toml`、`firmware.toml`）与 `.cargo/format.toml`、`.cargo/profile.toml`、`.cargo/llm.toml`，路径常量锚定 `src/meta.rs:38-52`。

---

## 二、架构分层与依赖体系

### 2.1 架构分层图

**【事实】** `src/lib.rs:3-28` 注释显式声明「依赖方向严格单向，上层只依赖下层」，并给出分层（自底向上）：

```text
L6  engine        请求 · 连续批处理 · 分页 KV · 采样 · 分词 · 权重加载
L5  pipeline     图绑定设备 · 推理流水 · 阶段编排
L4  nn / train / graph / tile
        nn       模型层抽象 · 参数持有 · 结构树
        train    GradFn 反向图 · SGD/AdamW · 快照
        graph    计算图 IR · Pass 流水线 · VM 执行器
        tile     分块 DSL · 数据流/调度解耦
L3  contract / registry / strategy / profile / reference
        contract  算子·内核端口 · 注册表契约
        registry   按 Device/DType/Layout/OpKind 选核
        strategy   内核策略画像
        profile    设备/精度/并行/量化档案
        reference  主机 oracle 参考内核与对拍
L2  weight / format   权重包 · 主流格式适配 · 自有格式
L1  context / meta / device / framework
        context  执行上下文：设备/句柄/队列/缓存
        meta     档案 schema 版本与路径锚点
        device   设备标识 · 厂商框架适配与能力查询
L0  tensor / storage / shape / dtype / std
        tensor   Storage + Shape + Stride + DType + Device 视图
        storage  内存块
        shape    形状 · 步长 · 布局
        dtype    精度与量化块尺寸
        std      错误 · 档案/JSON 编解码 · 标量 trait 栈
```

**【事实】** 各层核心模块与职责边界：

- **L0 基础值对象层**：`std` 为叶子，`src/std/error.rs:3-4` 明确「错误基座只持中性值类型，不回引 shape/dtype 等域模块，保持 std 叶子单向分层」。
- **L1 设备/上下文层**：`device` 只暴露标识与端口；`context` 持设备绑定、流队列、内存池簿籍与结果表（`src/context.rs:122-129`）。
- **L3 契约与选核层**：`contract.rs:3-5` 自述「位于 tensor/device 之上、graph/pipeline/nn/train 之下；上层只依赖本模块端口抽象，不接触具体上下文装配、注册表选择器或参考档内核」。
- **L4 模型/图/训练层**：模块内组合参数、层节点、图节点、反向节点。
- **L5/L6 编排与引擎层**：流水阶段编排、请求调度与采样。

### 2.2 模块依赖关系

**【事实】** 以 `crate::<模块>` 引用计数（全 `src/` 命中次数，非文件数）观测到的入流热点：`std` 182、`prof` 92、`device` 127、`dtype` 67、`contract` 45、`tensor` 44、`profile` 28、`format` 23、`weight` 22、`meta` 22、`pipeline` 22、`storage` 22、`reference` 17、`registry` 14、`strategy` 14、`engine` 13、`nn` 9、`context` 8、`graph` 2、`train` 2、`tile` 1。

**【推断】** 依赖强度排序与分层注释一致：`std/dtype/shape/tensor` 被广泛复用，属稳定底座；`prof/operator`（`OpKind/OpDef/Adjoint`）被契约、注册表、图、训练、参考内核多处复用，是抽象枢纽。

**【事实】** 关键跨层引用：

- `contract.rs:10-17` 依赖 `device::framework::Capability`、`device::DeviceId`、`dtype::DType`、`prof::operator::{Adjoint, OpDef, OpKind}`、`profile::OperatorConfig`、`strategy::KernelStrategy`、`tensor::TensorView`。
- `pipeline.rs:7-16` 依赖 `context`、`contract`、`graph`、`prof::operator`、`profile`、`reference`、`registry`、`std`、`tensor`。
- `engine/mod.rs` 依赖 `scheduler`、`paged_kv`、`pipeline`、`sampler`、`tokenizer`、`weight`。

**【推断 / 折损点】** `contract`（中立接缝层）反向引用了 `profile::OperatorConfig` 与 `prof::operator` 的具体类型，使 L3 契约并非纯叶子；但所引均为同层抽象类型（配置值对象、算子定义），未触及具体注册表实现，依赖倒置在结构上仍成立。

### 2.3 跨层通信机制

**【事实】**

- **接口调用（trait 对象）**：上层持 `&dyn KernelRegistry`（`pipeline.rs:141`）、`Box<dyn KernelRegistry>`、`Box<dyn Sampler>`、`Box<dyn Tokenizer>`（`engine/mod.rs:38-39`）、`Arc<dyn Platform/FrameworkAdapter/NativeDriver/FirmwareReport/DeviceProbe>`（`device/framework.rs`）。
- **擦除视图贯穿**：所有端口方法吃 `TensorView`（`contract.rs:7-8` 注释：类型化通道待真实后端落地后再进泛型核心层）。
- **配置对象传递**：`ProfileConfig` 在装配阶段向下注入各子系统（`registry.rs:100`、`context.rs:164`、`pipeline.rs:43`）。
- **图内消息**：`Graph` 经 `Edge`（`graph.rs:22`）连接节点；VM 经寄存器帧槽位传递 `TensorView`（`graph.rs:389`）。
- **反向梯度消息**：`GradGraph` 经 `GradEdge` 在节点间传递梯度视图（`train/autodiff.rs:24`）。
- **通信组**：`Communicator` 端口提供集合通信与点对点收发（`contract.rs:58-80`）。

### 2.4 架构风格判断

**【推断】** 本仓主体为 **分层架构 + 端口/适配器（六边形）骨架**，并叠加 **注册表/插件化** 扩展机制：

1. **分层**：依赖单向自底向上（`lib.rs:3-28`）。
2. **六边形端口适配器**：`ExecutionContext`、`Operator/Kernel`、`Communicator`、`FrameworkAdapter`、`Platform`、`Stream`、`Sampler`、`Tokenizer`、`CheckpointIo`、`StreamIndex` 均为中立端口；具体实现（`Context`、`Dispatcher`、各平台、参考内核、格式实现）在装配桥注入。
3. **插件/注册表化**：内核经 `KernelFactoryFn` 按名实例化（`reference.rs:1546`），层经 `LayerRegistry` 工厂构建（`nn/contract.rs:85`），平台经 `FrameworkRegistry` 装入（`framework.rs:509`），格式经 `REGISTRY` 常量表探测（`weight/mod.rs:103`）。
4. **微内核倾向**：`Dispatcher` + `FrameworkRegistry` + `LayerRegistry` 构成内核式注册中枢，后端/层/格式以条目方式接入；但内核规则（选核顺序、资格谓词）仍固化在 `registry.rs` 内，尚未形成可插拔规则引擎。

**【事实】** 源码未体现进程间消息总线、事件订阅或运行时插件加载（无动态 `dlopen` 注册表反射；FFI 桥由编译特性门控装配）。

---

## 三、核心抽象体系设计

### 3.1 顶层抽象盘点

#### 3.1.1 张量 / 后端抽象（`src/tensor.rs`）

- **`Backend`**（`tensor.rs:177`）：`type Buffer`、`type Tensor<E: Scalar>`；约束 `'static + Send + Sync`。设计目的：隔离后端缓冲句柄与关联张量，装饰器（Autodiff/Fusion/Router）在 dispatch/train 层包裹，不侵入视图。
- **`BackendTensorLike<E>`**（`tensor.rs:157`）：`view() -> &TensorView`、`into_view(self) -> TensorView`；跨后端边界统一经擦除视图进出。
- **`TypedTensor<R, E>`**（`tensor.rs:196`）：构造时校验运行时秩等于 `R`、运行时 dtype 与 `E::DTYPE` 对齐；`BackendTensor<B>`（`tensor.rs:238`）携带后端标记阻止跨后端误用。

#### 3.1.2 中立执行契约（`src/contract.rs`）

- **`ExecutionContext`**（`contract.rs:27`）：`device()` + 默认 `capability() -> None`。最小环境信息，句柄/队列/池由具体类型自持。
- **`ExecutableKernel`**（`contract.rs:41`）：`forward(&dyn ExecutionContext, &[TensorView]) -> Result<Vec<TensorView>>`。
- **`Operator`**（`contract.rs:88`）：`def()`、`kind()`/`op_name()` 默认派生、`forward()`、可选 `adjoint()` 钩子。
- **`Kernel`**（`contract.rs:123`）：在 `Operator` 之上追加 `key() -> OpKey`、`strategy()`、`autotune_cost()`。
- **`KernelRegistry`**（`contract.rs:154`）：`select / select_name / run / run_named / config` 五个查询与执行面；注册装配留在具体 `Dispatcher`。
- **`Communicator`**（`contract.rs:58`）：集合通信七方法端口。
- **Blanket 桥**（`contract.rs:139-147`）：`impl<K: Operator + ?Sized> ExecutableKernel for K`，擦除算子契约天然满足中立内核句柄，避免每种内核再写一遍前向转发。

#### 3.1.3 设备 / 平台抽象（`src/device/framework.rs`）

- **`DeviceProbe`**：设备枚举；**`NativeDriver`**（`driver.rs:84`）：`supports/open/handle`；**`FirmwareReport`**：`info/health/measure_capability`。
- **`FrameworkAdapter`**：`framework()/supports()/native_handle()/capability()`。
- **`Platform`**：聚合三端口 `probe()/driver()/report()`。
- **`FrameworkRegistry`**（`framework.rs:509`）：平台向量，`select/resolve/frameworks_for`。

#### 3.1.4 算子 / 参数 / 模块抽象（`src/prof/`）

- **`Adjoint`**（`operator.rs:220`）：`name()/apply(grad_out, saved)`；反向图侧别名 `GradFn`（`train/autodiff.rs:20`）。
- **`KernelOp<B, E>`**（`operator.rs:234`）：编译期后端 + 精度单态内核签名。
- **`Module`**（`module.rs:13`）：参数/子模块/state_dict 树遍历，提供 `collect/load` 默认递归。
- **`Forward<B, E>`**（`module.rs:88`）：`forward(&B, &B::Tensor<E>) -> Result<B::Tensor<E>>`。
- **`Parameter` / `ParameterSet`**（`parameter.rs`）：参数值 + 梯度槽；参数表。

#### 3.1.5 图 / 训练 / 引擎 / 权重抽象

- **`Pass`**（`graph.rs:112`）、**`NodeVisitor`**（`graph.rs:154`）。
- **`Optimizer`**（`optimizer.rs:25`）、**`CheckpointIo`**（`checkpoint.rs:39`）。
- **`Sampler` / `Tokenizer` / `Stream`** 端口。
- **`StreamIndex`**（`format/stream.rs:44`）：格式索引编解码。
- **`QuantCodec`**（`dtype/codec.rs:17`）：块量化编解码。

### 3.2 抽象边界评估

**【事实 / 评价】**

- **`ExecutionContext`**：仅 2 方法，粒度小，职责单一；能力画像走默认方法覆盖（`contract.rs:32-34`），扩展不改上层。
- **`Operator` vs `Kernel`**：`Kernel` 通过 trait 继承 `Operator` 追加选核键/策略/代价（`contract.rs:123`），分层清晰；`adjoint()` 默认 `None` 使纯推理算子无需实现反向（`contract.rs:108-110`）。
- **`KernelRegistry`**：查询面 5 方法（`contract.rs:154-195`），同时承载族路径与按名路径；**【推断】** 接口面略宽，可拆为 `KernelSelector` 与 `KernelRunner` 两个更小接口以符合接口隔离，但当前实现单一（`Dispatcher`），未构成强迫依赖。
- **`Communicator`**：7 方法（`contract.rs:58-80`），对仅做点对点流水传递的场景偏重；**【推断】** 存在接口隔离改进空间。
- **`Backend`**：关联类型 `Buffer`/`Tensor<E>` 把后端资源类型与元素精度隔离；当前主路径未使用关联张量（擦除贯穿），单态通道留 P2（`contract.rs:7-8`）。
- **扩展是否需改原有代码**：新增内核只改档案 + 工厂键（`reference.rs:1580` 注释）；新增平台只调 `registry.register`（`framework.rs:548`）；新增层在 `LayerRegistry` 登记工厂；新增格式在 `REGISTRY` 补描述符。

### 3.3 多态实现方式

**【事实】**

- **动态分派（`dyn`）**：主执行路径全部为 trait 对象——`Arc<dyn Kernel>`、`Box<dyn KernelRegistry>`、`Arc<dyn Platform/FrameworkAdapter>`、`Box<dyn Sampler/Tokenizer>`、`Box<dyn GradFn>`（`registry.rs:37`、`pipeline.rs:141`、`engine/mod.rs:38-39`、`framework.rs:510`、`autodiff.rs:31`）。
- **静态分派（泛型单态）**：`KernelOp<B, E>`、`Forward<B, E>`、`CandidateTable<K, F>`、`run_one<R: KernelRegistry + ?Sized>`（`pipeline.rs:124`）、`DevicePipeline::new<R: KernelRegistry + 'static>`（`pipeline.rs:146`）在装配桥边界单态化。
- **函数指针工厂**：`KernelFactoryFn = fn(...) -> Option<Arc<dyn Kernel>>`（`reference.rs:1546`），无泛型参数，按名实例化擦除态内核。

**【推断】** 选型合理性：骨架期主路径用动态分派以解除后端类型绑定、支撑参考/厂商双轨；泛型 trait 保留编译期单态通道供 P2 后端接入。代价是主路径每次调用经 trait 对象虚表，且泛型核心暂未被主链路使用（见第四章）。

### 3.4 扩展性设计

**【事实】**

- **组合**：`ModuleTree` 组合子模块（`module.rs:94`）；`Sequential`/`Residual` 组合层（`nn/layers.rs:392,463`）；`Ports` 组合三端口（`framework.rs:170-178`）。
- **泛型**：`CandidateTable<K,F>` 消除双轨 HashMap 样板（`registry.rs:31-39`）；`TypedTensor<R,E>` / `BackendTensor<B>` 类型参数化。
- **配置**：算子签名、策略链、资格、回退链、容差、内核清单与后端门控均由 TOML 档案驱动（`reference.rs:1577-1580`；`pipeline.rs:44-83`）。
- **注册表**：内核、层、平台、格式四类独立注册表。
- **开放标签**：`OpKind::Custom(String)`、`Vendor`、栈名开放登记；`DeviceKind` 为闭集。

---

## 四、泛型与类型系统设计

### 4.1 泛型架构盘点

| 泛型符号 | 定义锚点 | 参数含义与约束 |
|---|---|---|
| `CandidateTable<K, F>` | `registry.rs:36` | `K: Eq + Hash + Clone` 列表键；`F: Eq + Hash + Clone` 回退键；内部 `HashMap` 候选队列 + 回退表 |
| `KernelOp<B: Backend, E: Scalar>` | `operator.rs:234` | 后端类型 + 元素精度；前向吃 `&[B::Tensor<E>]` |
| `Forward<B: Backend, E: Scalar>` | `module.rs:88` | 同上，模块前向签名 |
| `TypedTensor<const R: usize, E: Scalar>` | `tensor.rs:196` | 编译期秩 + 元素类型；`PhantomData<E>` |
| `BackendTensor<B: Backend>` | `tensor.rs:238` | 后端标记；`PhantomData<B>` |
| `run_one<R: KernelRegistry + ?Sized>` | `pipeline.rs:124` | 注册表抽象，允许 dyn 透传 |
| `DevicePipeline::new<R: KernelRegistry + 'static>` | `pipeline.rs:146` | 装配期接收具体注册表后装箱 |
| `extract_or<'a, T: FromSource<'a, Value>>` | `profile.rs:1058` | 档案取值生命周期与中性转换契约 |
| `FromSource<'a, S>` | `src/std/toml.rs:20` | 档案取值中性转换 trait，不绑定具体值模型 |
| `List<Q>` 借用查表 | `registry.rs:62-77` | `K: Borrow<Q>, Q: Hash + Eq + ?Sized`，支持 `&str` 查 `String` 键 |

### 4.2 泛型约束设计

**【事实】**

- `Backend: 'static + Send + Sync`（`tensor.rs:177`）；`Scalar: Copy + Default + Send + Sync + 'static`（`scalar.rs:24`）；`Module: Send + Sync`、`KernelOp/Forward` 同此约束。
- 数值能力分层 trait 栈：`Numeric` 继承加法/乘法，`Arithmetic` 追加四则/取余/取负，`Comparable` 序比较，`Float` 数学函数（`scalar.rs:42,47,58,66`）。
- 档案查询用 `Borrow<Q>` 避免键类型拷贝（`registry.rs:63-66`）。

**【推断】**

- **约束充分性**：`Send + Sync + 'static` 是 trait 对象跨线程持有所必需，未见过度约束；`Copy` 对标量合理。
- **约束不足点**：`KernelOp<B,E>` 暂未在主链路使用，`B::Tensor<E>` 的缓冲/设备校验规则源码未明确体现；`CandidateTable` 未约束候选顺序语义以外的类型不变量。

### 4.3 零成本抽象实现

**【事实】**

- `Shape/Strides/BlockTile/OpKey` 为栈上值对象，`checked_mul/checked_add` 防溢出（`shape.rs:46-54,192-211,236-247`）。
- 泛型 `CandidateTable` 在编译期消除双轨重复字段与存取助手（`registry.rs:31-39` 注释）。
- `extract_or` 等档案取值为零堆拷贝取值（`profile.rs:1058`）。
- **【占位】** 主执行路径为 `dyn` 擦除，泛型单态内核尚未接入；编译期展开 / 无运行时开销的收益目前主要体现在泛型工具与值对象，后端张量路径的零成本抽象属 P2 落地范围。

### 4.4 生命周期设计（Rust 补充）

**【事实】**

- 借用标注：`NameQuery<'a>` 持有 `Option<&'a Capability>`（`registry.rs:23-29`）；`FromSource<'a, S>`（`std/toml.rs:20`）；`StreamIndex::records(planned: &[Planned<'_>], ...)`（`format/stream.rs:58`）。
- 所有权：`Storage` 经 `Arc` 计数（`storage.rs:147`）；`Context` 内 `streams/pool` 为 `Arc<RwLock<...>>`（`context.rs:126-127`）；平台句柄 `Arc<dyn Platform>`（`framework.rs:510`）。
- **`unsafe` 使用场景**：
  - `src/storage.rs`：mmap 块构造、`Vec::from_raw_parts`、`slice::from_raw_parts`、手工 `unsafe impl Send/Sync for MmapBlock`（7 处）。
  - `src/device/driver.rs`：FFI 桥 `unsafe extern "C" fn`、桥函数指针调用、`from_raw_parts`、各后端上下文 `unsafe impl Send/Sync`（49 处）。
  - `src/reference.rs`：4 处，集中于主机指针/字节视图转换。
- **【推断】** mmap 与 FFI 边界使用 `unsafe` 属必要场景；`unsafe impl Send/Sync` 的不变量证明（指针线程安全、生命周期有效性）源码未以注释逐条说明，是审计可见的风险点（见第八章）。

---

## 五、配置化架构体系

### 5.1 配置入口与加载流程

**【事实】**

- **路径事实源**：`ArchivePaths`（`meta.rs:62`）与 `archive_paths() -> &'static ArchivePaths`（`meta.rs:141`）；默认档案路径常量 `meta.rs:38-52`。
- **加载入口**：`ProfileConfig::load_shipped()`（`profile.rs:759` 起）；`Dispatcher::from_profile`（`registry.rs:100`）；`Context::from_profile`（`context.rs:164`）；参考内核 `shipped_kernel_archive()`（`reference.rs:1634-1644`）。
- **解析方式**：`std::toml::load_table` 取表；各域 `parse_engine/parse_precision/parse_parallel/parse_quant/parse_operator/parse_specs/parse_bench/parse_attrs/parse_tolerances`（`profile.rs:682-1190`）；键白名单常量 `ROOT_KEYS/ENGINE_KEYS/...`（`profile.rs:658-680,990-1012`）。
- **校验逻辑**：`Config::validate()`（`profile.rs:40-41`）；`EngineConfig::validate`（`74`）、`PrecisionConfig::validate`（`127`）、`ParallelConfig::validate`（`185`）、`QuantConfig::validate`（`259`）、`BenchSpec::validate`（`393`）；`ProfileConfig::reconcile()`（`824`）做跨域一致性复核；`meta::validate_meta`（`meta.rs:18`）校验 schema 版本。

### 5.2 配置层级

**【事实】**

- **默认层**：各配置结构 `Default` 实现兜底（如 `EngineConfig::default` `profile.rs:61`、`PrecisionConfig::default` `117`、`AdamWConfig::default` `220`）。
- **档案层**：随仓 TOML（`.cargo/device/*.toml`、`.cargo/format.toml`、`.cargo/profile.toml`）。
- **覆盖合并**：`OverlayMerge` trait（`profile.rs:493-526`）按字段合并；`apply_profile_layer`（`profile.rs:738`）逐层叠入；`merge_operator`（`538`）按算子名归并；`format.rs:83` 另有档案表 `merge`。
- **环境配置**：源码未体现环境变量覆盖通道；命令行位置参数 `trailing` 为「档案覆写通道预留，当前不消费」（`src/cli/cmd.rs:70-72`）。

### 5.3 配置与代码的解耦程度

**【事实】**

- 配置与内核实现分离：`register_config` 只载签名/偏好/回退，不绑定内核（`registry.rs:117-121`）；内核按名另行绑定。
- 后端门控、注入工厂按名实例化、兜底/精确双轨、精度集合均由档案决定（`reference.rs:1577-1615`）。
- **运行时动态更新**：源码未体现热更新；`framework.rs:520` 注释「档案变更后需重建注册表」。

### 5.4 配置驱动能力

**【事实】** 可通过档案变更、无需改代码的行为：

- 算子启用/禁用、精度集合、布局资格、能力需求（`OperatorConfig` `profile.rs:415`；资格谓词 `strategy.rs:38`）。
- 内核策略偏好链、族兜底/精确键登记、内核工厂键映射（`registry.toml`；`reference.rs:1589-1613`）。
- 设备归属、框架栈顺序、能力画像、驱动/固件绑定（`device.toml`/`framework.toml`/`driver.toml`/`firmware.toml`）。
- 引擎批大小/token 预算/块大小/显存利用率、并行度、量化方案与组大小、压缩帧策略与并行度（`profile.rs:48,161,222`；`compress/frame.rs:21,44`）。
- 跨后端对拍容差按精度取档（`ToleranceSpec` `profile.rs:316`；`reference.rs:1717`）。
- 权重格式探测 magic/扩展名（`weight/mod.rs:93-103`）。

---

## 六、设计模式全量盘点

### 6.1 策略模式（行为型）

- **锚点**：`src/strategy.rs:15`（`KernelStrategy`）、`src/registry.rs:446-475`（`ordered`/`strategy_rank`）。
- **实现方式**：内核携带策略档位；候选按配置偏好链位次排序，位次未列入链者排末位；同档位再按 `autotune_cost` 升序。
- **意图**：同一算子多实现间按档案策略择优，配置链可换。
- **评价**：选型合理；代价函数当前默认返回 0（`contract.rs:132-134`），autotune 实测留 P2。

### 6.2 注册表 + 工厂模式（创建型 / 结构型）

- **锚点**：`Dispatcher`（`registry.rs:86`）、`KernelFactoryFn`（`reference.rs:1546`）、`reference_factory`（`1549`）、`LayerRegistry`（`nn/contract.rs:85`）、`builtin_registry`（`nn/layers.rs:557`）、`FrameworkRegistry`（`framework.rs:509`）、`REGISTRY`（`weight/mod.rs:103`）。
- **实现方式**：工厂函数按名构造擦除态对象；注册表按键/族/名登记与查找。
- **意图**：新增内核/层/平台/格式只补档案条目与工厂键，装配遍历逻辑不动。
- **评价**：四类注册表职责清晰；工厂以函数指针而非 trait 对象注入，骨架期足够灵活。

### 6.3 适配器 / 端口模式（结构型）

- **锚点**：`FrameworkAdapter`、`Platform`、`NativeDriver`、`FirmwareReport`、`DeviceProbe`（`device/framework.rs`、`device/driver.rs:84`）；`StreamIndex`（`format/stream.rs:44`）。
- **实现方式**：中立端口定义契约，`ReferencePlatform`/`BundlePlatform`/`ConfigProbe`/`ConfigDriver`/`ConfigFirmware` 为骨架适配；真实 FFI 桥在 `device/driver.rs`。
- **意图**：上层不接触厂商框架细节。
- **评价**：端口划分完整；骨架适配大量返回占位（`framework.rs:200-260`），真实适配留 P2。

### 6.4 桥接模式（结构型）

- **锚点**：`src/contract.rs:139-147`（blanket `ExecutableKernel for K: Operator`）；FFI `Bridge` 结构（`device/driver.rs:602`）。
- **实现方式**：算子抽象与可执行句柄接口经 blanket 实现解耦；厂商库符号经 `Bridge` 函数指针表桥接。
- **意图**：图编译产物只持 `dyn ExecutableKernel`，不重复写前向转发。

### 6.5 装饰器 / 组合模式（结构型）

- **锚点**：`lib.rs:31-32` 注释（Autodiff/Fusion/Router 装饰器立场）；`ModuleTree`（`module.rs:94`）、`Sequential`（`nn/layers.rs:392`）、`Residual`（`463`）、`Ports`（`framework.rs:170`）。
- **实现方式**：能力以叠层方式包裹后端；子模块/子层组合成树。
- **评价**：装饰器在骨架期仅为立场注释，代码落点为反向记录层分离（`train/autodiff.rs`）；**【推断】** 运行时装饰器链未落地。

### 6.6 责任链模式（行为型）

- **锚点**：`registry.rs:255-290`（`resolve_name`）、`registry.rs:275-279`（配置 `fallback` 链递归）、`registry.rs:377-394`（`run_any` 候选顺延）。
- **实现方式**：精确候选 → 按名回退 → 配置回退链逐级降级；`visited` 哈希防环（`registry.rs:211,276`）；执行失败候选依次顺延，首成功即返回。
- **评价**：防环与末错误保留完备；回退链条目存在性由启动期校验把关（`operators.toml` 注释）。

### 6.7 访问者模式（行为型）

- **锚点**：`NodeVisitor`（`graph.rs:154`）、`VisitorPass`（`175`）、`KindCount`（`197`）、`DeadBranchElimination`（`237`）。
- **实现方式**：访问者回调 `visit_node/visit_node_mut/visit_graph`；`VisitorPass` 把访问者包成 `Pass` 入流水线。
- **意图**：图变换算法与图结构分离。

### 6.8 命令模式（行为型）

- **锚点**：`VMInstruction`（`graph.rs:269`）、`Executable`（`286`）、`VMExecutor`（`313`）。
- **实现方式**：图编译为指令序列，执行器按寄存器帧派发。

### 6.9 中介者模式（行为型）

- **锚点**：`DevicePipeline`（`pipeline.rs:139-152`）持 `Box<dyn KernelRegistry>` 协调阶段、流水与选核；`Dispatcher` 中介算子配置与内核候选。
- **意图**：阶段/算子不直接互持具体实现，经抽象注册表交互。

### 6.10 建造者模式（创建型）

- **锚点**：`ProfileConfig` 分层装配（`profile.rs:738,759`）；`Context::with_adapter/with_pool_capacity`（`context.rs:138,147`）；`PipelineStage::new`（`pipeline.rs:27`）。
- **评价**：多构造入口按装配来源分层，未引入独立 builder 对象。

### 6.11 缓存 / 单例模式（创建型）

- **锚点**：`CtxCache = OnceLock<Mutex<HashMap<&'static str, Option<Arc<Ctx>>>>>`（`device/driver.rs:707`）；`archive_paths() -> &'static ArchivePaths`（`meta.rs:141`）；`codec()` 静态查表（`dtype/codec.rs:105`）。

### 6.12 值对象模式（领域模式）

- **锚点**：`Shape/Strides/BlockTile/MemoryLayout`（`std/shape.rs`）、`OpKey`（`contract.rs:115`）、`WeightEntry`（`weight/mod.rs:252`）、`DeviceId`。
- **评价**：相等性与哈希可作键使用；校验在构造入口收敛。

### 6.13 模板方法模式（行为型）

- **锚点**：`Pass::run`（`graph.rs:114`）、`Module::collect/load` 默认递归（`module.rs:44,55`）、`Operator::kind/op_name` 默认派生（`contract.rs:91-98`）。

### 6.14 重复代码 / 坏味道盘点

**【事实】**

- `device/driver.rs` 3,096 行：多栈桥上下文、FFI 桥、内核实现与测试同文件（`grep` 见 1204-1687 行多栈测试段）。
- `reference.rs` 2,388 行：15 类参考内核 + 工厂 + 装配 + 对拍同文件。
- `pipeline.rs:56-116` 六个 `#[cfg(feature = ...)]` 装配块结构同构，仅设备厂商/工厂名不同。
- 未发现跨模块重复的值对象定义；双轨登记已由 `CandidateTable` 泛型收敛（`registry.rs:31-39`）。

---

## 七、核心链路全流程深度拆解

### 7.1 链路一：档案 → 画像 → 上下文 → 注册表装配（启动链路）

#### 7.1.1 入口与函数签名

**【事实】** 测试与装配共用入口：`ProfileConfig::load_shipped()`（`profile.rs:759`）；`Context::from_profile(&profile)`（`context.rs:164`）；`assemble_dispatcher(&profile) -> Dispatcher`（`pipeline.rs:43`）；端到端回路见 `testkit/src/e2e.rs:44`。

#### 7.1.2 逐环节语义

1. **路径解析**：`archive_paths()` 返回 `&'static ArchivePaths`（`meta.rs:141`），档案路径锚定 `.cargo/device/*.toml`（`meta.rs:38-52`）。
2. **档案解析与校验**：`load_shipped` 读取设备/框架/驱动/固件/算子/内核档案，逐域 `parse_*` 构造配置结构，`validate()` + `reconcile()` 复核（`profile.rs:759,824`）。
3. **平台注册表装配**：`FrameworkRegistry::from_archives(device, frameworks, drivers, firmwares)`（`framework.rs:521-545`）：
   - 先 `register(Arc::new(ReferencePlatform::new()))` 常驻 CPU 参考平台（`528`）；
   - `BundlePlatform::all(device)` 一趟扫描按栈分桶（`383-409`），同 `kind+vendor` 首条画像生效（`attach` `412-418`）；
   - `compiled(name, frameworks)` 判定栈是否随本编译编入（`480-492`）：档案登记 feature 名且 `GATED_FEATURES` 命中 + 平台约束命中；参考路径常驻；
   - 命中栈经 `ports_for`（`265-316`）生成三端口；未登记驱动的栈端口留空。
4. **上下文绑定**：`Context::from_profile` 取 `profile.active_adapter()` 绑定活动适配（`context.rs:164-171`）；池容量默认占位上限 `PLACEHOLDER_CAP`（`context.rs:62,143`）。
5. **注册表装配**：`assemble_dispatcher`（`pipeline.rs:43-118`）：
   - `Dispatcher::from_profile` 批量灌入算子配置（`registry.rs:100-104`）；
   - `register_kernels` 注入 `reference_factory` 登记 native 参考兜底（`pipeline.rs:46-52`；`reference.rs:1581-1615`）；
   - 按编译特性分别注入 `metal_factory/cuda_factory/musa_factory/sycl_factory/opencl_factory/vulkan_factory`，挂对应 GPU 设备精确键（`pipeline.rs:56-116`）。
6. **内核登记双轨**：`register_kernels` 逐档案条目：非 native 栈先过 `compiled` 门控（`reference.rs:1590-1594`）；`fallback=true` 按族登记回退（`1595-1600`）；否则按精度集合逐档 `register`（`1601-1613`）；工厂未提供的键返回 `None` 跳过，不伪接通。

#### 7.1.3 下游依赖与设计考量

- 下游：`KernelRegistry` 契约、`FrameworkAdapter`、`OperatorConfig`、`KernelFactoryFn`。
- 考量：档案（归属/清单）与编译 feature（链接）两层正交（`framework.rs:477-479`）；装配期一次派生归属快照，运行时按键直取不回扫（`framework.rs:369-371`）。

#### 7.1.4 潜在问题与优化点

- **【事实】** `ports_for` 内七个 `#[cfg]` 臂以 `driver.binding` + `driver.name` 字符串比对选桥（`framework.rs:271-305`），新增栈需改本函数代码，与「档案驱动」目标存在张力。
- **【占位】** 真实 FFI 句柄未填充：`placeholder_handle` 归属内返回 `NativeHandle::NULL`（`framework.rs:469-475`）。
- **【推断】** 档案变更需重建注册表（`framework.rs:520`），无热更新。

### 7.2 链路二：选核 → 执行 → 失败顺延（推理前向链路）

#### 7.2.1 函数签名

- `Dispatcher::select(kind, device, dtype, layout, inputs) -> Result<Arc<dyn Kernel>>`（`registry.rs:145`）
- `Dispatcher::select_name(name, device, dtype, layout, inputs) -> Result<Arc<dyn Kernel>>`（`registry.rs:203`）
- `Dispatcher::run(...) -> Result<Vec<TensorView>>`（`registry.rs:323`）；`run_named(...)`（`293`）
- `Operator::forward(ctx: &dyn ExecutionContext, inputs: &[TensorView]) -> Result<Vec<TensorView>>`（`contract.rs:101`）

#### 7.2.2 逐环节语义（族路径 `run`）

1. **输入精度取值**：`input_dtype(inputs)` 取首视图 dtype，空输入回退 F32（`registry.rs:465-467`）。
2. **候选解析**：`kind_candidates`（`167-192`）：构造 `OpKey{kind, device, dtype, layout}`；策略链取 `config_by_kind` 派生，未登记回退 `[Reference]`（`181-184`）；精确键候选经 `ordered` 排序，族回退单挂。
3. **排序**：`ordered`（`446-462`）先按策略链位次 `strategy_rank`（`470-475`），同位次按 `autotune_cost` 升序，`partial_cmp` 失败回退 `Equal`。
4. **执行顺延**：`run`（`323-342`）精确队列非空走 `run_any`；否则取族回退，无回退报 `Dispatch` 错误。
5. **`run_any`**（`377-394`）：遍历候选 `forward`，首成功返回；全部失败保留末一个错误。

#### 7.2.3 逐环节语义（按名路径 `select_name`）

1. **前置态**：`prepare_name`（`236-253`）：配置缺失或 `enabled=false` 报禁用错误；`resolve_prefs`（`223-233`）以配置设备/精度/布局覆盖运行时入参。
2. **资格过滤**：`eligible_named`（`345-374`）：按配置资格谓词 `matches(dtype, layout, shape, capability)` 过滤候选；资格谓词缺失不过滤。
3. **逐级降级**：`resolve_name`（`255-290`）：合格候选 → 按名回退 → 配置 `fallback` 链下一跳；`visited` 防环；失败原因经 `eligibility().explain` 回带维度（`280-284`）。
4. **便捷执行**：`run_named`（`293-320`）合格候选直接 `run_any`；无合格候选再走兜底选核后执行。

#### 7.2.4 下游依赖与设计考量

- 下游：`Kernel`/`Operator` 实现（参考档 `reference.rs`、厂商桥 `device/driver.rs`）；`ExecutionContext` 提供设备与能力。
- 考量：选核与执行共用同一候选解析（`registry.rs:166`）；图编译产物经 blanket 桥直接持 `dyn ExecutableKernel`（`contract.rs:139`）。

#### 7.2.5 潜在问题与优化点

- **【事实】** `autotune_cost` 默认 0（`contract.rs:132`），排序当前等价于登记顺序 + 策略链；实测代价未接入。
- **【推断】** 资格谓词在上下文能力缺失时（`capability: None`）由谓词自身决定放行/拒绝（`registry.rs:367`），主机参考上下文无能力画像，需注意声明 `tensor_core` 等需求的候选在主机侧被拒（测试 `registry.rs:672-690` 已覆盖）。
- **【事实】** 形状维度不进选核键，只进代价估算与资格匹配（`contract.rs:113` 注释）。

### 7.3 链路三：反向图记录 → 反向传播 → 优化器步进（训练链路）

#### 7.3.1 记录阶段

**【事实】**

- `GradGraph::record(func: Box<dyn GradFn>, inputs: Vec<GradEdge>, saved: Vec<TensorView>) -> usize`（`autodiff.rs:47-61`）：节点下标即图身份；`leaf_param: None`。
- `record_leaf(param_name: String)`（`64-73`）：挂 `AccumulateGrad` 节点，绑定叶子参数名。
- `set_root(edge)`（`75-77`）：登记根梯度入边。

#### 7.3.2 反向阶段 `backward`（`autodiff.rs:83-141`）

逐行语义：

1. **根梯度校验**：`root_grad.len() != roots.len()` 报 `InvalidState`（`91-97`）。
2. **梯度聚合表**：`grads: HashMap<usize, Vec<Vec<TensorView>>>`，节点 → 各输出槽已收上游梯度列表（`98`）；根边按槽位 `resize_with` 补空后推入根梯度（`99-105`）。
3. **逆序遍历**：`nodes.iter().enumerate().rev()`（`107`）——节点按前向记录顺序排列，逆序即反向拓扑序（`39` 注释）。
4. **入度汇聚**：`incoming` 移除本节点梯度；每路列表经 `accumulate` 逐元素累加为 `grad_out`（`108-112`）。
5. **叶子分支**：`leaf_param` 非空时，取首路梯度；参数已有梯度经 `add_views` 叠加后 `set_grad`，无则直接挂梯度；`continue` 不再下传（`114-129`）。
6. **普通节点**：`node.func.apply(&grad_out, &node.saved)` 得输入梯度（`131`）；按入边槽位推回上游节点（`132-138`）。

#### 7.3.3 优化器步进

**【事实】** `Optimizer::step(params: &mut ParameterSet, ctx, registry, lr)`（`optimizer.rs:26`）；`Sgd`（`119`）与 `AdamW`（`250`）实现；`AdamW` 状态 `AdamWState`（`234`）含一阶/二阶矩与步计数，偏差校正 `bias_correction`（`265`）；`OptimizerSnapshot`（`406`）供检查点。辅助：`ema_update`（`70`）、`scale_view`（`58`）、`zero_like`（`49`）。

#### 7.3.4 设计考量与问题

- **【事实】** 多路径汇聚梯度经注册表 `Add` 内核逐元素累加，不取首份不覆盖（`autodiff.rs:81-82,111`）。
- **【占位】** 图每次迭代重建（`autodiff.rs:6` 注释）；复杂控制流分支节点记录由装配层逐条登记。
- **【推断】** 梯度中间视图全程擦除态，未利用 `TypedTensor` 类型安全；保存值 `saved: Vec<TensorView>` 的生命周期与内存回收策略源码未明确体现。

### 7.4 链路四：引擎请求 → 调度 → 流水 → 采样（推理骨架）

**【事实】**

- `Engine::new(config, kv, pipeline, tokenizer, weights)`（`engine/mod.rs:45-67`）：按引擎预算构造 `SchedulerConfig`（`max_batch/token_budget/policy=CacheAwareLongestPrefix`，`52-56`）；采样器 `sampler_for(&SamplingConfig::default())`（`62`）。
- `with_default_kv`（`72-98`）：`estimate_blocks` 按头数/头维/层数/精度推导 KV 块数，`kv_config` 组装 `PagedKvConfig`。
- 调度器：waiting/running 按 token 预算混批（`scheduler.rs`）；KV 块池 + 块表 + 引用计数 CoW（`paged_kv.rs`）。
- 流水：`DevicePipeline::forward(inputs, comm)`（`pipeline.rs:176-199`）逐阶段 `VMExecutor::run`；流水并行非末阶段经 `Communicator::send` 传激活。
- **【占位】** `Engine` 字段标注 `#[allow(dead_code)]`（`engine/mod.rs:32`）；源码未体现请求入队 → 采样出字的完整公开驱动方法（审计范围内未见 `Engine::run/step` 公开实现）。

---

## 八、整体设计评价与优化建议

### 8.1 架构设计优势

1. **依赖倒置落地充分**：上层只依赖中立端口（`KernelRegistry`/`Operator`/`ExecutionContext`/`FrameworkAdapter`/`Communicator`），具体 `Dispatcher`/`Context`/平台实现仅在装配桥注入（`contract.rs:149-153`；`pipeline.rs:137-141`）。新增后端不改流水与图层代码。
2. **双轨选核 + 配置驱动闭环完整**：精确键/族回退、按名/按名回退双轨同构泛型化（`CandidateTable` `registry.rs:36`）；资格谓词、策略链、回退链、容差全部档案声明；防环与末错误保留完备（`registry.rs:211,276,377-394`）。
3. **分层单向、基础叶子纯净**：`std` 不回引域模块（`error.rs:3-4`）；形状/步长全路径 `checked_mul/checked_add` 防溢出（`shape.rs:46-54,192-247`）；错误类型不持域模块引用。
4. **类型层次分离清晰**：擦除 `TensorView` 贯穿 dispatch/engine/format，编译期秩/精度/后端由三层包装在装配边界恢复（`tensor.rs:196,238`）；单态 `KernelOp/Forward` 与擦除 `Operator` 双通道并存。
5. **测试与装配同路径**：单元/属性/端到端共用 `load_shipped` 档案与 `assemble_dispatcher` 装配函数（`registry.rs:587-594`；`testkit/e2e.rs:44-80`）；自研 `rstest!` 统一用例登记（`test.rs:23`）。

### 8.2 存在的问题与风险（按严重程度排序）

**P0 — 骨架占位与真实执行缺口**

- **事实**：引擎主结构 `#[allow(dead_code)]`（`engine/mod.rs:32`）；探测空枚举（`framework.rs:200-206`）；驱动句柄返回 `NULL` 占位（`469-475`）；固件版本留空、能力回退档案（`231-260`）；泛型单态内核未接主路径（`contract.rs:7-8`）。
- **负面影响**：当前可验证的是装配/选核/参考内核路径，真实设备执行、显存管理、流同步、权重二进制加载均未闭环；审计结论对运行期正确性不具证明力。

**P1 — 装配桥仍存在按栈硬编码分支**

- **事实**：`ports_for` 七段 `#[cfg]` + `driver.name == "cuda"/"opencl"/...` 字符串比对（`framework.rs:271-305`）；`assemble_dispatcher` 六段同构装配块只换厂商与工厂（`pipeline.rs:56-116`）。
- **负面影响**：新增栈需修改两处 Rust 代码，违背「新增后端只注入工厂、装配遍历不动」的自述目标；字符串标签与档案枚举存在漂移风险。

**P1 — 大文件内聚偏低**

- **事实**：`device/driver.rs` 3,096 行（FFI 桥 + 多栈上下文 + 内核 + 测试）；`reference.rs` 2,388 行（15 类内核 + 工厂 + 装配 + 对拍）。
- **负面影响**：编译单元过大、评审与回归面宽；按栈/按职责拆模块可降低耦合。

**P2 — 并发与内存可见性**

- **事实**：`Context.results: HashMap<String, TensorView>` 未加锁，而 `streams/pool` 均 `Arc<RwLock<...>>`（`context.rs:126-128,202-212`）；`Context` 派生 `Clone` 深拷结果表。
- **推断**：多流并发写结果表存在数据竞争风险；当前骨架期无并发写入路径，风险随 P2 后端接入暴露。
- **事实**：`unsafe impl Send/Sync` 分布于 mmap 与各后端上下文（`storage.rs`；`driver.rs`），源码未见逐条不变量注释。

**P2 — 错误模型与可观测性**

- **事实**：`FrameError` 各变体持 `String`/`Vec<usize>`，未保留原始错误源链（`error.rs:9-39,100-104`）；`Display` 不输出 source 链。
- **推断**：底层 FFI/IO 错误定位信息在转换中可能丢失。

**P2 — 抽象接口面**

- **事实**：`Communicator` 七方法（`contract.rs:58-80`）；`KernelRegistry` 五方法（`154-195`）。
- **推断**：可按使用方拆分为更小接口（如选举/执行分离、点对点/集合通信分离），降低未使用方法的强迫依赖。

**P2 — 配置通道**

- **事实**：无环境变量/CLI 覆写通道；`trailing` 预留未消费（`cli/cmd.rs:70-72`）；档案变更需重建注册表（`framework.rs:520`）。

### 8.3 SOLID 原则符合度

| 原则 | 符合度 | 代码依据与说明 |
|---|---|---|
| 单一职责 SRP | 良（局部折损） | 模块职责边界清晰（`lib.rs:3-28`）；`Dispatcher` 同时承担登记、配置装载、资格过滤、排序、回退链、执行顺延（`registry.rs:86-395`），职责偏多；两个超大文件内聚偏低（见 8.2-P1） |
| 开闭原则 OCP | 良（局部折损） | 内核/层/平台/格式经注册表与工厂扩展，不改装配遍历（`reference.rs:1580`；`framework.rs:548`）；`ports_for` 与 `assemble_dispatcher` 的按栈 `cfg!` 臂需改代码（`framework.rs:271-305`；`pipeline.rs:56-116`） |
| 里氏替换 LSP | 良 | `Kernel: Operator` 子类型追加能力；blanket 桥保证任意 `Operator` 可作 `ExecutableKernel`（`contract.rs:139`）；默认方法提供基线行为，未见违反前置/后置条件的覆写 |
| 接口隔离 ISP | 中 | `ExecutionContext`/`Operator`/`KernelOp` 粒度小；`Communicator` 与 `KernelRegistry` 接口面偏宽，可按使用方拆分（见 8.2-P2） |
| 依赖倒置 DIP | 优 | 高层 `pipeline/engine/graph` 依赖抽象 `KernelRegistry/Communicator/Operator`，不依赖 `Dispatcher` 或厂商内核具体结构（`pipeline.rs:137-141`；`engine/mod.rs:38-39`）；具体实现装配期注入 |

### 8.4 重构优化建议（分优先级）

**P0（闭环前必须）**

1. 落地引擎公开驱动方法（请求入队 → 调度 → 流水 → 采样 → 输出），消除 `Engine` 的 `dead_code` 占位；补端到端主回路测试。
2. 明确 `Context.results` 并发策略：加锁或改为仅单流持有；为 `unsafe impl Send/Sync` 补充不变量注释与校验。
3. 填充真实句柄生命周期：替换 `placeholder_handle` 的 `NULL` 占位，补打开/关闭/析构路径。

**P1（架构收敛）**

4. 把 `ports_for` 的按栈 `cfg!` 分支改为「档案 binding → 端口构造函数注册表」：各后端向工厂表注册 `fn(DriverEntry, Option<FirmwareEntry>, &Ownership) -> Ports`，`ports_for` 查表分派，消除字符串比对。
5. 拆解大文件：`driver.rs` 按栈（cuda/metal/opencl/...）或按层（桥/上下文/内核/测试）拆子模块；`reference.rs` 按算子族拆 `kernel/` 子模块，工厂表集中装配。
6. 拆分 `Dispatcher`：登记/配置装载归装配侧，选核查询归 `KernelSelector`，执行顺延归 `KernelRunner`，缩小单一结构体职责。

**P2（增强与打磨）**

7. 接口拆分：`Communicator` 拆 `PointToPoint` 与 `Collective`；`KernelRegistry` 拆查询与执行。
8. 错误源链：`FrameError` 包装底层 `std::io::Error`/FFI 错误码，`Display` 输出 cause 链。
9. 配置通道：补环境变量覆写与 CLI `trailing` 档案覆写；评估运行时局部重载（注册表重建边界已存在）。
10. 接入单态内核路径：在装配桥把 `B::Tensor<E>` 与 `TypedTensor<R,E>` 接通，让 `KernelOp/Forward` 参与主链路，释放泛型零成本抽象收益。
11. autotune 代价：用 `BenchSpec` 实测代价回填 `autotune_cost`，替代当前默认 0 与登记顺序。

---

## 补充：全局依赖图谱

### B.1 模块间依赖矩阵

> 入度/出度口径：`crate::<模块>` 引用命中次数（全 `src/`，含测试模块）；入度 = 被其他模块引用次数，出度 = 本模块引用其他模块次数。方向以 `lib.rs` 分层注释为准。

| 模块 | 入度（被引用） | 主要出向依赖 | 稳定性判断 |
|---|---:|---|---|
| `std` | 182 | 仅自身叶子子模块 | 最稳定底座 |
| `device` | 127 | `std`、`dtype`、`meta` | 高入度抽象枢纽，适配端口稳定、FFI 实现待落地 |
| `prof` | 92 | `std`、`tensor`、`device`、`dtype` | 算子/参数/模块定义枢纽 |
| `dtype` | 67 | `std` | 稳定值枚举 |
| `contract` | 45 | `device`、`dtype`、`prof`、`profile`、`strategy`、`tensor`、`std` | 中立接缝，同层引用偏多 |
| `tensor` | 44 | `storage`、`shape`、`dtype`、`device`、`std` | 视图抽象层 |
| `profile` | 28 | `std`、`dtype`、`meta`、`strategy` | 配置值对象层 |
| `format` | 23 | `std`、`weight`、`dtype`、`tensor` | 适配层 |
| `weight` | 22 | `std`、`dtype`、`tensor` | 领域包层 |
| `meta` | 22 | `std`、`std::toml` | 路径/schema 锚点，稳定 |
| `pipeline` | 22 | `context`、`contract`、`graph`、`prof`、`profile`、`reference`、`registry`、`tensor` | 编排层 |
| `storage` | 22 | `std`、`device`、`dtype` | 内存层 |
| `reference` | 17 | `contract`、`registry`、`device`、`dtype`、`profile`、`strategy`、`tensor`、`std` | 参考实现层 |
| `registry` | 14 | `contract`、`device`、`dtype`、`prof`、`profile`、`strategy`、`tensor`、`std` | 选核中枢 |
| `strategy` | 14 | `std`、`dtype` | 策略值对象 |
| `engine` | 13 | `scheduler`、`paged_kv`、`pipeline`、`sampler`、`tokenizer`、`weight`、`profile` | 顶层编排 |
| `nn` | 9 | `prof`、`contract`、`tensor`、`std` | 模型层 |
| `context` | 8 | `contract`、`device`、`std`、`tensor` | 上下文层 |
| `graph` | 2 | `contract`、`prof`、`tensor`、`std` | IR 层 |
| `train` | 2 | `contract`、`prof`、`tensor`、`std`、`registry` | 训练层 |
| `tile` | 1 | `std`、`tensor` | DSL 描述层 |

**核心依赖模块**（高出度 + 高入度）：`registry`（选核中枢）、`contract`（接缝枢纽）、`device`（设备适配枢纽）、`prof`（算子定义枢纽）。
**不稳定模块**（待落地、变更风险高）：`device/driver.rs` FFI 桥、`engine` 骨架、`reference` 内核清单；`profile`/档案结构随模型演进可能扩展字段。

### B.2 循环依赖检测

**【事实】** 按模块 `use crate::...` 静态扫描：未发现顶层模块间直接循环 `use` 环。分层注释声明单向依赖（`lib.rs:3`）。

**【推断 / 需关注】**

- `contract ↔ prof`：`contract` 引用 `prof::operator::{OpKind, OpDef, Adjoint}`（`contract.rs:13`），`prof::operator` 反向依赖 `tensor::TensorView` 与 `std`，未回引 `contract`；二者属同层并列，不构成模块环，但契约层未能完全独立于算子定义层。
- `reference → registry`：`reference.rs` 调用 `Dispatcher` 登记接口（`reference.rs:1622-1631`），`registry` 不回引 `reference`；单向。
- `pipeline → reference/registry`：装配桥单向依赖实现层；实现层不回引 `pipeline`。

### B.3 隐性依赖盘点（未经接口抽象、直接依赖具体实现的点位）

1. **装配桥直连具体工厂**：`assemble_dispatcher` 直接调用 `crate::device::driver::{metal_factory, cuda_factory, musa_factory, sycl_factory, opencl_factory, vulkan_factory}`（`pipeline.rs:62,72,82,92,103,115`），工厂为具体函数符号，未走工厂注册表抽象。
2. **装配桥直连参考实现**：`pipeline.rs:12` `use crate::reference::{reference_factory, register_kernels}`；`reference.rs:1622` `register_reference` 直连 `Dispatcher` 具体结构。
3. **平台端口按档案 + cfg 构造**：`ports_for` 在 `framework.rs:271-305` 按 binding/name 直调 `crate::device::driver::ports`，未抽象为端口构造 trait。
4. **测试夹具直连具体类型**：`test.rs` 暴露 `fixture_cpu_ctx` 等夹具；`registry.rs:645,661,675` 测试直取 `crate::test::fixture_cpu_ctx()`。
5. **格式实现直连权重包**：`format/stream.rs` 的 `read/write` 直接消费 `WeightBag` 具体结构（`stream.rs:68,94`），未经独立权重包接口。
6. **档案路径硬编码**：`meta.rs:38-52` 默认路径常量写死 `.cargo/device/...`；无路径注入点。
7. **内核名硬编码于工厂宏表**：`reference_factory` 的 `ref-matmul`…`ref-embedding` 键清单写在宏调用列表（`reference.rs:1555-1574`），与 `registry.toml` 的 `name` 字段靠对账测试保持一致。

---

> 审计结论：本仓是一个分层清晰、端口抽象完备、配置驱动选核闭环已成型的推理/训练框架**骨架**；架构主干符合依赖倒置与开闭原则，主要缺口集中在真实设备执行闭环、装配桥按栈硬编码分支与超大文件内聚三个方向。所有未落地项均在源码注释中显式标注为 P2，未发现被伪称为已验证的实现路径。

> 注（2026-12-02）：`src/prof/param_store.rs` 已更名为 `src/prof/store.rs`（类型 `ParamStore` 不变），上文路径已按新名对齐；其余结论与行号仍是审计时点证据，未改写。
