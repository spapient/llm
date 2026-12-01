# llm 全维度架构与设计审计报告

> 审计对象：本机工程目录 `/Users/fei/Documents/llm`（crate 名 `llm`，`Cargo.toml:2`）。
> 审计方法：仅遍历本仓 `src/`、`testkit/`、`xtask/`、`.cargo/` 内源码与随仓档案；结论锚定到源码行号。未引用任何外部官方文档；凡代码未直接体现的设计意图，均标注「源码未明确体现」或「基于代码推测」。
> 证据分级：**【事实】**= 源码可直接核对的代码内容；**【推断】**= 由代码证据推导的判断；**【占位】**= 源码注释或结构显式声明为骨架 / P2 待落地。
> 规模基线：`src` Rust 源码合计 **23,398 行**（`find src -name '*.rs' | xargs wc -l` 实测）；工作区成员 `testkit` 3,007 行、`xtask` 929 行；lib 测试用例经自研 `rstest!` 宏登记，`src` 内代码用例调用 **367** 处；宏定义在 `src/test.rs:20`，另 `src/test.rs:13` 有 1 处文档示例；全仓 `unsafe` 仅集中在 mmap 块 5 处（`src/storage.rs:47,50,69,102,112`）。

---

## 零、全局符号总览表

> 「被依赖次数」口径：按**引用该符号的 `src/` 文件数**统计（词边界正则 `\b符号\b`，含 `use`、类型标注、trait 调用；含定义文件自身；测试模块计入）。数字由脚本对当前源码批量计算，不沿用历史报告口径。符号定义锚点均经逐行回读核对。

| 符号类型 | 符号名称 | 所在文件 | 核心职责 | 被依赖次数 |
|---|---|---|---|---|
| 错误枚举 | `FrameError` | `src/std/error.rs:9-39` | 统一领域错误：形状不匹配 / 派发失败 / 不支持精度 / 不支持设备 / 格式 / OOM / 未找到 / 不变量 / 未实现 / 内部 | 47 |
| 结果别名 | `Result<T>` | `src/std/error.rs:41` | 全仓跨层返回值别名 `Result<T, FrameError>` | 60 |
| 标量基座 trait | `Scalar` | `src/std/scalar.rs:24` | 元素类型约束：`Copy + Default + Send + Sync + 'static` + 关联 `DTYPE` | 8 |
| 数值能力 trait 栈 | `Zero / One / Numeric / Arithmetic / Comparable / Float` | `src/std/scalar.rs:30,36,42,47,58,66` | 零元 / 壹元 / 加法乘法 / 四则取余取负 / 序比较 / 浮点数学能力分层 | 6 |
| 形状值对象 | `Shape` | `src/std/shape.rs:12` | 维度向量 + 逐维越界校验 + numel 受控溢出计算 | 15 |
| 内存布局 | `MemoryLayout` | `src/std/shape.rs:130` | 行主序 / 列主序 / 分块布局闭集（`Blocked(BlockTile)`） | 11 |
| 步长 | `Strides` | `src/std/shape.rs:158` | 步长推导、偏移计算与连续性判定 | 3 |
| 分块尺寸 | `BlockTile` | `src/std/shape.rs:112` | M/N/K 二维/三维 tile 尺寸值对象 | 1 |
| 精度枚举 | `DType` | `src/dtype/dtype.rs:9` | 27 种浮点 / 整型 / 块量化精度闭集（F32…Q8_K） | 34 |
| 量化编解码 trait | `QuantCodec` | `src/dtype/codec.rs:17` | 块量化编解码契约：块长 / 块字节 / 解包 | 3 |
| 量化注册表 | `codec()` | `src/dtype/codec.rs:105` | `DType -> &'static dyn QuantCodec` 静态闭集查表 | 3 |
| 内存块 trait | `MemoryBlock` | `src/storage.rs:31` | 不透明内存块端口（主机字节 / mmap / 设备外存） | 1 |
| mmap 块 | `MmapBlock` | `src/storage.rs:41` | 文件映射内存块，手工 `unsafe impl Send/Sync` | 1 |
| 存储种类 | `StorageKind` | `src/storage.rs:120` | 主机字节 / mmap / 设备外存枚举 | 1 |
| 存储 | `Storage` | `src/storage.rs:147` | 设备 / 精度 / 对齐 / 块类型 + 主机字节视图，`Arc` 计数 | 14 |
| 擦除视图 | `TensorView` | `src/tensor.rs:17` | 跨后端边界：`Arc<Storage>` + 形状 / 步长 / 精度 / 设备 / 偏移 | 27 |
| 后端张量 trait | `BackendTensorLike<E>` | `src/tensor.rs:154` | 后端张量到擦除视图的出口约束（`view` / `into_view`） | 1 |
| 后端 trait | `Backend` | `src/tensor.rs:169` | 关联类型 `Buffer` / `Tensor<E: Scalar>` + 设备号 | 5 |
| 定型张量 | `TypedTensor<const R, E>` | `src/tensor.rs:185` | 编译期秩 `R` + 元素精度 `E` 包装，构造期校验秩与 dtype | 2 |
| 后端张量包装 | `BackendTensor<B>` | `src/tensor.rs:222` | 按后端参数化的视图包装 | 2 |
| 测试桩后端 | `CpuBackend` / `CpuTensor<E>` | `src/tensor.rs:262,270,280` | `#[cfg(test)]` 内泛型边界校验桩后端，非生产后端实现 | 1 |
| 设备种类 | `DeviceKind` | `src/device/device.rs:11` | CPU / GPU / NPU / APU / 加速器闭集 | 6 |
| ISA 偏好 | `IsaPreference` | `src/device/device.rs:37` | 自动 / 厂商 / 指令集偏好枚举 | 5 |
| 厂商标签 | `Vendor` | `src/device/device.rs:61` | 开放字符串厂商标签（`open_label!` 宏生成） | 6 |
| 设备标识 | `DeviceId` | `src/device/device.rs:79` | 种类 + 厂商 + 索引，可解析（`parse`）、可比较、CPU 便捷构造 | 25 |
| 框架标签 | `Framework` | `src/device/framework.rs:26` | 开放字符串框架栈名；`native()` 参考回退；`compiled` feature 门控 | 12 |
| 能力画像 | `Capability` | `src/device/framework.rs:46` | 能力标志集合 + `supports` 谓词 | 9 |
| 能力标志 | `CapabilityFlag` | `src/device/framework.rs:71` | 浮点 / FP8 / INT8 / tensor-core 等标志闭集 | 4 |
| 原生句柄 | `NativeHandle` | `src/device/framework.rs:89` | 后端不透明句柄占位 | 1 |
| 框架适配 trait | `FrameworkAdapter` | `src/device/framework.rs:94` | 框架端口：是否管理设备 / 句柄 / 能力画像 | 6 |
| 平台 trait | `Platform` | `src/device/framework.rs:110` | 平台注册轴：枚举可提供的适配 / 探测 / 驱动 / 固件报告 | 1 |
| 框架注册表 | `FrameworkRegistry` | `src/device/framework.rs:236` | 启动期装入平台、按设备解析 `Arc<dyn FrameworkAdapter>` | 4 |
| 设备配置 | `DeviceConfig` | `src/device/registry.rs:23` | 活动设备 / 框架选型配置 | 3 |
| 设备档案条目 | `DeviceEntry` | `src/device/registry.rs:42` | 厂商 / 型号 / 框架 / ISA / 精度 / 加速器画像 | 6 |
| 设备档案 | `DeviceArchive` | `src/device/registry.rs:93` | 设备条目集合：查表 / 分组 / 校验 / overlay 合并 | 7 |
| 设备探测 trait | `DeviceProbe` | `src/device/hardware.rs:33` | 硬件枚举端口；`CpuProbe` 内置桩 | 1 |
| 原生驱动 trait | `NativeDriver` | `src/device/driver.rs:14` | 设备驱动端口；`CpuDriver` 内置桩 | 1 |
| 固件报告 trait | `FirmwareReport` | `src/device/firmware.rs:37` | 固件 / 健康状态报告端口 | 1 |
| 配置校验 trait | `Config` | `src/profile.rs:37` | 子配置 `validate() -> Result<()>` 不变量契约 | 1 |
| 引擎预算 | `EngineConfig` | `src/profile.rs:45` | 批大小 / 序列长 / 块大小 / 显存利用率 / token 预算 | 3 |
| 精度配置 | `PrecisionConfig` | `src/profile.rs:97` | 计算 / 存储 / KV 缓存精度分离 | 1 |
| 并行配置 | `ParallelConfig` | `src/profile.rs:148` | 数据 / 张量 / 流水三维 rank/world + 三判定谓词 | 2 |
| 量化配置 | `QuantConfig` / `QuantScheme` | `src/profile.rs:209` | 方案族 + group_size + 存储精度同族判定 | 1 |
| 算子配置 | `OperatorConfig` | `src/profile.rs:402` | 签名 / 精度集 / 能力 / 策略 / 偏好设备·精度·布局 / 回退链 / 容差 / 基准档 | 5 |
| 算子集配置 | `OperatorSetConfig` | `src/profile.rs:456` | 算子清单：按名合并 / 校验唯一性与回退可解析 | 2 |
| 张量签名画像 | `TensorSpec` | `src/profile.rs:261` | 秩 / 维度 / 精度 / 布局纯判定画像 | 1 |
| 容差 | `ToleranceSpec` | `src/profile.rs:303` | `atol/rtol` + 精度分级默认档（`resolve`） | 2 |
| 基准档 | `BenchSpec` | `src/profile.rs:364` | m/k/n、填充值、采样轮次、计时时长、ops / bytes 估算 | 1 |
| 顶层画像 | `ProfileConfig` | `src/profile.rs:731` | 设备 / 精度 / 并行 / 量化 / 引擎 / 算子清单 / 档案 / 压缩聚合 | 6 |
| 策略档位 | `KernelStrategy` | `src/strategy.rs:15` | Reference / Vectorized / Blas / Vendor | 5 |
| 资格谓词 | `KernelEligibility` | `src/strategy.rs:38` | 精度 / 布局 / 形状下界 / 能力逐项过滤与归因（`matches` / `explain`） | 2 |
| 内核策略 | `KernelPolicy` | `src/strategy.rs:95` | 偏好链 / tile_m/n/k / 线程 / ISA；`strategy_chain` 空表回退 Reference；`validate` | 2 |
| 算子族枚举 | `OpKind` | `src/prof/operator.rs:15` | 25 内置族 + `Custom(String)` 扩展族；`as_str` / `from_name` 双向映射 | 15 |
| 属性值 | `AttrValue` | `src/prof/operator.rs:119` | I64 / F32 / Bool / Str / Shape 判别联合 | 3 |
| 属性表 | `AttrMap` | `src/prof/operator.rs:128` | 类型化取值访问器（`i64` / `f32` / `bool` / `str` / `shape`） | 5 |
| 算子签名 | `OpDef` | `src/prof/operator.rs:188` | 族 / 名 / 输入输出形状 / 属性 | 7 |
| 反向 trait | `Adjoint` | `src/prof/operator.rs:213` | 局部反向函数：`name` + `apply(grad_out, saved) -> 输入梯度` | 4 |
| 单态算子 trait | `KernelOp<B, E>` | `src/prof/operator.rs:227` | 编译期绑定后端 `B` 与元素精度 `E` 的前向核心 | 5 |
| 参数 | `Parameter` | `src/prof/parameter.rs:10` | 张量 + 梯度标记 + 梯度槽；`trainable` / `frozen` / 前缀重组 | 7 |
| 参数集合 | `ParameterSet` | `src/prof/parameter.rs:85` | 按名存取、可训练迭代、形状校验占位钩子 | 6 |
| 参数袋 | `ParamBag` | `src/prof/param_bag.rs:14` | 扁平参数命名袋：`add_param` 返回槽位索引；`Module` 实现委托袋内参数 | 5 |
| 模块 trait | `Module` | `src/prof/module.rs:13` | 参数树 + 子模块树：`parameters` / `children` / `state_dict` / `load_state_dict` 默认递归 | 6 |
| 单态模块前向 | `Forward<B, E>` | `src/prof/module.rs:88` | 后端 `B` / 精度 `E` 单态前向契约（装配边界恢复类型） | 3 |
| 组合节点 | `ModuleTree` | `src/prof/module.rs:94` | 参数袋 + 子模块树；参数侧委托 `ParamBag` | 2 |
| 层 trait（擦除） | `Layer` | `src/nn/contract.rs:24` | `Module` 子约束：`kind` / `attrs` / `forward`（多 IO）/ `forward_one` | 4 |
| 层核心 trait（单态） | `LayerCore<B, E>` | `src/nn/contract.rs:63` | 后端 / 精度单态前向预留轨，当前无内置实现 | 2 |
| 层工厂 trait | `LayerFactory` | `src/nn/contract.rs:69` | 按蓝图 + 参数集 + 子层构造 `Box<dyn Layer>` | 3 |
| 层注册表 | `LayerRegistry` | `src/nn/contract.rs:85` | `LayerKind -> Arc<dyn LayerFactory>` 哈希表；`register` / `resolve` / `contains` | 4 |
| 层族枚举 | `LayerKind` | `src/nn/kind.rs:8` | 九族内置 + `Custom(Box<str>)`；规范名双向映射 | 6 |
| 参数蓝图 | `ParamSpec` | `src/nn/spec.rs:12` | 名 / 秩 / 维度 / 可选精度 / 可训练标记 + 不变量校验 | 4 |
| 算子链步 | `OpStep` | `src/nn/spec.rs:45` | 族 + 上游张量名 + 输出名 | 2 |
| 层蓝图 | `LayerSpec` | `src/nn/spec.rs:53` | 族 / 名 / IO 弧数 / 属性 / 参数 / 子蓝图 / 算子链 + 递归校验 | 4 |
| 执行上下文 trait | `ExecutionContext` | `src/contract.rs:27` | `device()` + 可选 `capability()` 中立接口 | 11 |
| 可执行内核句柄 | `ExecutableKernel` | `src/contract.rs:41` | 图编译产物持有的前向端口；`Operator` 经 blanket impl 自动满足 | 3 |
| 归约枚举 | `ReduceOp` | `src/contract.rs:50` | Sum / Mean / Max / Min | 2 |
| 通信组 trait | `Communicator` | `src/contract.rs:58` | rank/world + 全归约 / 全收集 / 归约散列 / 广播 / 点对点 / 屏障 | 3 |
| 擦除算子 trait | `Operator` | `src/contract.rs:88` | `def` / `kind` / `op_name` / `forward` / 可选 `adjoint` | 8 |
| 选核键 | `OpKey` | `src/contract.rs:115` | 族 + 设备 + 精度 + 布局（形状不进键） | 4 |
| 内核 trait | `Kernel` | `src/contract.rs:123` | `Operator` 子约束：`key` / 策略档位 / autotune 代价 | 7 |
| 注册表端口 | `KernelRegistry` | `src/contract.rs:154` | `select` / `select_name` / `run` / `run_named` / `config` 查询与执行面 | 9 |
| 图节点 | `Node` | `src/graph.rs:29` | 算子定义 + 入边 + 出边槽位 | 1 |
| 图 IR | `Graph` | `src/graph.rs:39` | 节点 / 输入边 / 输出边 / 常量表；增删节点、拓扑序、访问者遍历 | 3 |
| Pass trait | `Pass` | `src/graph.rs:112` | 图优化 Pass 契约：`name` + `run(&mut Graph)` | 2 |
| Pass 流水线 | `PassPipeline` | `src/graph.rs:118` | 按序执行 `Box<dyn Pass>` 链 | 1 |
| 图访问者 trait | `NodeVisitor` | `src/graph.rs:154` | 只读 / 可改写遍历回调 | 1 |
| VM 指令 | `VMInstruction` | `src/graph.rs:269` | Call / Ret / Goto / If 四类 opcode | 1 |
| 编译产物 | `Executable` | `src/graph.rs:286` | 内核表 + 指令流 + 常量表 | 2 |
| VM 执行器 | `VMExecutor` | `src/graph.rs:313` | 寄存器帧上执行指令流 | 3 |
| 执行流 trait | `Stream` | `src/context.rs:13` | 命令入队 / 同步 / 空闲查询 | 2 |
| 流轮转队列 | `StreamQueue` | `src/context.rs:21` | 多 Stream 轮转（`current` / `advance`） | 1 |
| 内存缓存池 | `MemoryPool` | `src/context.rs:46` | 尺寸分级空闲链簿籍分配；真实指针由 framework 适配托管 | 2 |
| 执行上下文 | `Context` | `src/context.rs:101` | 设备 / 框架 / 适配 / 流队列 / 池 / 结果表；实现 `ExecutionContext` | 9 |
| 候选表泛型 | `CandidateTable<K, F>` | `src/registry.rs:36` | 精确键 + 回退链双表；资格谓词过滤；可借用查询 | 1 |
| 派发注册表 | `Dispatcher` | `src/registry.rs:86` | 族候选表 + 按名候选表 + 算子配置 + 族索引；实现 `KernelRegistry` | 5 |
| 权重条目 | `WeightEntry` | `src/weight/mod.rs:239` | 视图 + 可选量化元信息 + 可选分片元信息 | 11 |
| 权重包 | `WeightBag` | `src/weight/mod.rs:381` | 命名张量集合 + 元数据 + 格式标签；中性数据表示 | 12 |
| 格式族 | `FormatKind` | `src/weight/mod.rs:24` | L2m / SafeTensors / Gguf / Torch / Numpy 闭集 | 7 |
| 容器度量 | `Metrics` | `src/weight/mod.rs:260` | 条目数 / 参数总数 / 工件字节 / FP16 参考体积 / 无损标志 + E8 裁决 | 1 |
| 格式编解码 trait | `WeightFormat` | `src/format/mod.rs:107` | `kind` / `read` / `write` 端口 | 7 |
| KV 块池 | `PagedKvManager` | `src/engine/paged_kv.rs:53` | 块池 + 块表 + 分配 / 分叉 / 回收 | 4 |
| 调度器 | `Scheduler` | `src/engine/scheduler.rs:48` | waiting / running / finished 三队列 + 策略排序 + 预算准入 | 2 |
| 请求 | `Request` | `src/engine/request.rs:20` | id / prompt / 新 token / 采样配置 / 状态机 | 3 |
| 采样器 trait | `Sampler` | `src/engine/sampler.rs:37` | logits → token；`GreedySampler` / `TopPSampler` 内置 | 2 |
| 分词器 trait | `Tokenizer` | `src/engine/tokenizer.rs:5` | encode / decode / 词表大小 / EOS id | 2 |
| 反向图边 | `GradEdge` | `src/train/autodiff.rs:24` | 指向节点第 slot 个输出 | 3 |
| 反向图节点 | `GradNode` | `src/train/autodiff.rs:30` | 反向函数 + 入边 + 保存量 + 叶子参数名 | 2 |
| 反向图 | `GradGraph` | `src/train/autodiff.rs:41` | 节点按记录序排列（逆序即拓扑序）；`record` / `record_leaf` / `set_root` / `backward` | 3 |
| 优化器 trait | `Optimizer` | `src/train/optimizer.rs:32` | `step` / `zero_grad` / `name`；面向 `KernelRegistry` 派发更新 | 2 |
| SGD | `Sgd` | `src/train/optimizer.rs:103` | 含动量 / Nesterov；按参数持有速度状态 | 2 |
| AdamW | `AdamW` | `src/train/optimizer.rs:231` | 解耦权重衰减 + 一 / 二阶矩 + 偏差校正 | 2 |
| 检查点 | `Checkpoint` | `src/train/checkpoint.rs:12` | 步号 + 参数张量表 + 自由元数据 | 2 |
| 检查点 IO trait | `CheckpointIo` | `src/train/checkpoint.rs:39` | save / load 端口 | 2 |
| 参考内核私有契约 | `ReferenceKernel` | `src/reference.rs:677` | 族 / 名 / 单态 `run_typed` / 可选 adjoint；装配桥下钻 | 1 |
| 参考装配桥 | `HostKernel<H>` | `src/reference.rs:1414` | 把单态参考内核接到擦除 `Operator` / `Kernel` 注册表 | 1 |
| 参考登记入口 | `register_reference` | `src/reference.rs:1469` | 14 个 F32 主机 oracle 登记为各族回退内核 | 1 |
| 失配定位 | `Mismatch` | `src/reference.rs:1510` | 首个失配下标 + 期望值 / 实际值 / 绝对·相对偏差 | 1 |
| 比对报告 | `CompareReport` | `src/reference.rs:1523` | 匹配标志 / 元素数 / 最大偏差 / 首个失配 + 诊断文本 | 1 |
| 比对入口 | `compare` / `allclose` | `src/reference.rs:1559,1569` | 容差解析后逐元素 `|a−e| ≤ atol + rtol·|e|`；NaN 按失配 | 1 |
| 档案 schema 版本 | `SCHEMA_VERSION` | `src/meta.rs:12` | 当前档案格式版本常量 | 1 |
| meta 校验 | `validate_meta` | `src/meta.rs:18` | 键白名单 + 版本命中校验 | 1 |
| 档案路径锚点 | `ArchivePaths` | `src/meta.rs:53` | 设备 / 算子 / 画像 / 覆写四档案绝对路径 | 1 |
| 路径缓存 | `archive_paths` | `src/meta.rs:102` | `OnceLock` 只读缓存，首次调用装配 | 1 |
| tile 绑定 | `TileBinding` | `src/tile/desc.rs:62` | 分块尺寸 + 调度注解 + 内存层级绑定 | 3 |
| 测试宏 | `rstest!` | `src/test.rs:20` | 全仓唯一测试登记入口宏，禁止裸 `#[test]` | 8 |

---

## 一、项目全局概览（客观事实）

### 1. 项目定位与核心功能

**【事实】** 库根文档首行定义项目为「单 crate 大模型推理 / 训练框架骨架」（`src/lib.rs:1`）；`Cargo.toml:4` 描述为 *"Single-crate industrial-grade LLM inference/training framework skeleton: generic, config-driven, annotation-first"*。

**【事实】** 源码覆盖的能力边界（按模块职责归纳，均有锚点）：

- 推理执行：请求接入 → 连续批处理调度 → 分页 KV → 图 / VM 执行 → 采样 → 输出（`src/engine/mod.rs:1-5,142-180`）。
- 模型层：九族内置层 + 组合容器 + 按蓝图工厂装配（`src/nn/contract.rs:24-107`，`src/nn/layers.rs:775-785`）。
- 算子与选核：擦除算子 / 内核契约 + 双轨注册表（族精确键 + 按名回退链）+ 资格谓词 + 策略链择优（`src/contract.rs:88-182`，`src/registry.rs:86-444`）。
- 训练侧：反向自动微分图、SGD / AdamW、检查点 IO 端口（`src/train/autodiff.rs:41-139`，`src/train/optimizer.rs:32-405`，`src/train/checkpoint.rs:12-43`）。
- 权重与格式：中性权重包 + 五族格式适配 + 分片清单 + Merkle 证明 + 命名过滤 / 重映射 + 权重补丁（`src/weight/mod.rs:1-15`，`src/format/mod.rs:107-145`）。
- 档案配置：设备 / 算子 / 画像 / 覆写四层 TOML 档案 + 启动期校验（`src/profile.rs:731-822`，`src/meta.rs:53-104`）。
- 主机 oracle：14 族 F32 参考内核作为跨后端对拍基准（`src/reference.rs:1-13,1469-1491`）。

**【占位】** 多处结构显式声明为骨架待落地：图 lowering（`Graph → Executable` 指令发射）留 P2（`src/graph.rs:289-293` 注释）；设备侧真实 FFI / 句柄注册留 P2（`Cargo.toml` feature 注释，`src/context.rs:87-90` 池上限占位）；`LayerCore` 单态轨当前无内置实现（`src/nn/contract.rs:58-62`）；优化器逐元素张量运算下沉注册内核（`src/train/optimizer.rs:7-9`）。

### 2. 技术栈与依赖

**【事实】** 构建与语言基线（`Cargo.toml:1-44`）：

- 语言：Rust `edition = "2021"`，`rust-version = "1.100"`。
- 外部依赖：唯一依赖 `toml = 1.2`，`default-features = false`，启用 `std / parse / serde`（serde 仅暴露 Value/Table，无 derive）（`Cargo.toml:13`）。
- 产物：lib `llm`（`src/lib.rs`）；bin `llm`（`src/cli/main.rs`）。
- release：`opt-level = 3`，`lto = "thin"`（`Cargo.toml:24-25`）。
- feature 门控：`default = []`，可选 `metal / cuda / opencl / sycl / vulkan / rocm`（`Cargo.toml:30-36`）；未启用栈不编译进注册表。
- 工作区：`members = ["xtask", "testkit"]`，`resolver = "2"`（`Cargo.toml:39-40`）。

**【事实】** 测试体系：lib 测试树只用自研 `rstest!` 宏登记（`src/test.rs:20-28`），跨层 harness（基准 / 属性 / 模糊 / 回路 / 覆盖率）外置到 `testkit`，单向依赖主 crate（`testkit/src/lib.rs:1-9`）；`xtask` 为任务运行器（`../xtask/src/main.rs`）。

### 3. 文件结构与模块划分

**【事实】** 公开模块清单（`src/lib.rs:45-67`）：`context, contract, device, dtype, engine, format, graph, meta, nn, pipeline, prof, profile, reference, registry, std, storage, strategy, tensor, tile, train, weight, test`；prelude 再导出见 `src/lib.rs:72-98`。

| 模块（文件 / 目录） | 规模（.rs 行数） | 核心职责 | 关键锚点 |
|---|---|---|---|
| `std/` | 3,021 | 错误、标量 trait 栈、形状 / 布局 / 步长、TOML / JSON 编解码、SHA-2、开放标签宏、i18n、无损压缩基座（crc / wire / rans / parallel / frame） | `src/std/mod.rs:5-13`，`src/std/compress/mod.rs:1-19` |
| `dtype/` | 1,998 | 精度枚举、量化编解码注册表、浮点转换 | `src/dtype/dtype.rs:9`，`src/dtype/codec.rs:17,105` |
| `storage.rs` | 336 | 内存块端口、mmap 实现、设备 / 精度 / 对齐簿籍 | `src/storage.rs:31,41,120,147` |
| `tensor.rs` | 328 | 擦除视图、后端 trait、定型张量、后端张量包装、CPU 桩 | `src/tensor.rs:17,154,169,185,222,262` |
| `device/` | 1,505 | 设备标识 / 种类 / 厂商 / ISA、框架适配与注册表、设备档案、探测 / 驱动 / 固件端口 | `src/device/mod.rs:6-22` |
| `meta.rs` | 175 | schema 版本、meta 键白名单、档案路径锚点与 `OnceLock` 缓存 | `src/meta.rs:12,18,53,102` |
| `profile.rs` | 1,706 | 全部 typed 子配置、算子档案装配、三层合并与 `resolve` 校验 | `src/profile.rs:37,731,744,758,778,820` |
| `strategy.rs` | 145 | 策略档位、资格谓词、内核策略纯数据 + 纯判定 | `src/strategy.rs:15,38,95` |
| `prof/` | 634 | 算子族 / 属性 / 签名 / 反向 / 单态算子、参数 / 参数袋 / 模块树 | `src/prof/mod.rs:3-6` |
| `contract.rs` | 195 | 中立接缝契约：上下文、可执行内核、通信组、算子、选核键、内核、注册表端口 | `src/contract.rs:27-182` |
| `registry.rs` | 691 | `CandidateTable` 泛型双表 + `Dispatcher` 选核 / 回退链 / 资格过滤 / 择优排序 | `src/registry.rs:36,86,145,202,254,376,396` |
| `reference.rs` | 2,140 | 主机 helper、14 族 oracle、装配桥、逐张量对拍比对 | `src/reference.rs:14,657,1391,1494` |
| `context.rs` | 220 | 执行上下文：设备绑定、流队列、内存池、中间结果表 | `src/context.rs:13,21,46,101` |
| `graph.rs` | 462 | 图 IR、Pass / 访问者、VM 指令与执行器 | `src/graph.rs:39,112,118,154,269,286,313` |
| `pipeline.rs` | 158 | 阶段编排、调度器装配桥、单输出算子执行便捷函数 | `src/pipeline.rs:19,42,52,67,104` |
| `nn/` | 1,351 | 层契约 / 工厂注册表、层族、蓝图、九族内置层 | `src/nn/mod.rs:11-22`，`src/nn/layers.rs:775` |
| `train/` | 804 | 反向图、SGD / AdamW / 快照、检查点 | `src/train/mod.rs:6-12` |
| `engine/` | 1,029 | 请求、调度器、分页 KV、采样器、分词器、引擎编排 | `src/engine/mod.rs:7-19` |
| `weight/` | 2,056 | 权重包 / 条目 / 度量、分片清单、Merkle、命名规则、补丁、来源 | `src/weight/mod.rs:7-11` |
| `format/` | 3,600 | 五族格式适配 + pickle / zip 解析辅助 | `src/format/mod.rs:30,107,131-145` |
| `tile/` | 222 | 分块描述、DSL  lowering 注解、原始算子 / 路由 / 量化块 | `src/tile/mod.rs:7-9` |
| `cli/` | 413 | 命令表封闭分派、参数解析、动作上下文 | `src/cli/main.rs:1-5`，`src/cli/cmd.rs:9,22,34` |
| `test.rs` | 111 | `rstest!` 宏与 lib 测试共享夹具 | `src/test.rs:20-28` |

### 4. 核心符号索引

顶层抽象、核心结构体与函数的名称、文件锚点、被依赖次数见 **「零、全局符号总览表」**。本节不重复罗列；补充说明三类跨层入口符号：

- **装配入口**：`ProfileConfig::load_shipped`（`src/profile.rs:820`）→ `Context::from_profile`（`src/context.rs:133`）→ `assemble_dispatcher`（`src/pipeline.rs:42`）。
- **执行入口**：`KernelRegistry::run`（`src/contract.rs:176`）→ `Dispatcher::run_any`（`src/registry.rs:376`）→ `Kernel::forward`（`src/contract.rs:101`）。
- **模型入口**：`LayerRegistry::resolve`（`src/nn/contract.rs:100`）→ `LayerFactory::build`（`src/nn/contract.rs:75`）→ `Layer::forward_one`（`src/nn/contract.rs:50`）→ `pipeline::run_one`（`src/pipeline.rs:52`）。

## 二、架构分层与依赖体系

### 1. 架构分层图（文字描述）

**【事实】** 库根文档声明的分层自底向上、依赖方向严格单向（`src/lib.rs:3-23`）；以下分层与代码实际 `use` 语句核对一致：

```text
┌──────────────────────────────────────────────────────────────┐
│ L6 引擎层   engine：请求 · 连续批处理 · 分页 KV · 采样 · 权重加载 │
│ L5 模型/训练层 nn：层契约 · 工厂注册表 · 九族层；train：反向图 · 优化器 │
│ L4 编排层   pipeline：阶段编排 · 调度装配；graph：图 IR · Pass · VM │
├──────────────────────────────────────────────────────────────┤
│ L3 接缝层   contract：算子/内核/上下文/通信端口；registry：选核注册表 │
│            strategy：策略/资格纯判定；profile：typed 配置档案      │
│            reference：主机 oracle + 对拍；weight/format：权重包   │
├──────────────────────────────────────────────────────────────┤
│ L2 设备层   context：流队列/内存池/结果表；device：标识/适配/探测  │
│            tile：分块描述与 DSL 注解                            │
├──────────────────────────────────────────────────────────────┤
│ L1 基座层   tensor：擦除视图；storage：内存块；dtype：精度/编解码  │
│            std：错误 · 标量 trait 栈 · 形状 · 编解码 · 压缩       │
└──────────────────────────────────────────────────────────────┘
```

**【事实】** 各层职责边界（锚点）：

- L1 基座：`std` 不反向依赖任何业务模块；`dtype` 仅依赖 `std`；`storage` → `device / dtype / std`；`tensor` → `device / dtype / std / storage`（`src/tensor.rs:7-12`；`prof` 仅测试模块引用）。
- L2 设备：`device` → `dtype / meta / std`；`context` → `contract / device / std / tensor`（`profile` 为函数参数类型全限定引用，`src/context.rs:4-8,133`）。
- L3 接缝：`contract` → `device / dtype / prof / profile / std / strategy / tensor`（`src/contract.rs:10-18`）；`registry` → `contract / device / dtype / prof / profile / std / strategy / tensor`（`src/registry.rs:4-13`）；`reference` 聚合依赖本层与上下层（`src/reference.rs` 内联子模块 `host / kernels / bridge / compare`）。
- L4 编排：`graph` → `contract / prof / std / tensor`；`pipeline` → `context / contract / graph / prof / profile / reference / registry / std / tensor`（`dtype / storage` 仅测试模块，`src/pipeline.rs:7-16`）。
- L5 模型 / 训练：`nn` → `contract / dtype / pipeline / prof / std / tensor`（`context / device / profile` 仅测试模块）；`train` → `contract / device / dtype / pipeline(全限定) / prof / std / storage / tensor`（`context` 仅测试模块）。
- L6 引擎：`engine` → `dtype / pipeline / profile / std / tensor / weight`（`src/engine/mod.rs:13-21`）。

### 2. 模块依赖关系与耦合强度

**【事实】** 依赖矩阵（入度 / 出度为跨顶层模块计数；口径：`use crate::<模块>` 与文档链接分别核对，下表计入真实 `use`）：

| 模块 | 出度 | 入度 | 主要去向 | 耦合观察 |
|---|---|---|---|---|
| `std` | 1（dtype） | 22 | 被全部业务模块引用 | 纯基座，无业务回引 |
| `dtype` | 1（std） | 18 | — | 基座闭集 |
| `storage` | 3（device/dtype/std） | 8 | — | 基座 |
| `tensor` | 4（device/dtype/std/storage；prof 仅测试模块） | 15 | — | 视图中枢 |
| `device` | 3（dtype/meta/std） | 16 | — | 设备抽象中枢 |
| `prof` | 3（std/tensor/test） | 11 | — | 算子 / 参数抽象中枢 |
| `strategy` | 5（device/dtype/std/shape 等） | 4 | — | 纯数据纯判定 |
| `profile` | 6（device/dtype/meta/prof/std/strategy） | 9 | — | 配置中枢 |
| `contract` | 7（device/dtype/prof/profile/std/strategy/tensor） | 8 | — | 接缝中枢 |
| `registry` | 8（contract/device/dtype/prof/profile/std/strategy/tensor） | 5 | — | 装配中枢 |
| `context` | 5（contract/device/std/tensor；profile 为函数参数类型全限定引用） | 8 | — | 运行时句柄容器 |
| `reference` | 11（生产：context/contract/device/dtype/prof/profile/registry/std/storage/strategy/tensor；`train` 仅测试模块引用，`src/reference.rs:1789`） | 3 | — | 实现体量最大（2,140 行），但集中在私有子模块 |
| `graph` | 4（contract/prof/std/tensor） | 2 | — | IR 层 |
| `pipeline` | 9（context/contract/graph/prof/profile/reference/registry/std/tensor；dtype/storage 仅测试模块） | 3 | — | 编排装配 |
| `nn` | 6（生产：contract/dtype/pipeline/prof/std/tensor；context/device/profile 仅测试模块） | 1 | — | 见下文向上依赖 |
| `train` | 8（生产：contract/device/dtype/pipeline 全限定/prof/std/storage/tensor；context 仅测试模块） | 1 | — | 见下文向上依赖 |
| `tile` | 5（device/dtype/prof/std/tensor） | 0 | — | 独立描述层 |
| `weight` | 4（生产：dtype/std/storage/tensor；`format` 仅文档链接，非代码依赖） | 3 | — | 中性数据 |
| `format` | 7（device/dtype/std/storage/tensor/weight） | 1 | — | 适配层 |
| `engine` | 7（dtype/pipeline/profile/std/tensor/weight） | 0 | — | 顶层应用 |

**【事实】** 依赖倒置落点：上层均面向中立 trait 编程，不直接持有具体后端实现：

- `nn` 层前向面向 `&dyn KernelRegistry` 与 `&dyn ExecutionContext`（`src/nn/contract.rs:35-55`；`src/nn/layers.rs:68-102`）。
- `train` 优化器面向 `KernelRegistry` 派发更新（`src/train/optimizer.rs:28-45`）。
- `DevicePipeline` 字段持 `Box<dyn KernelRegistry>`，具体注册表只在装配桥构造（`src/pipeline.rs:67-101`）。

**【推断】** 两处相对分层图上移的边：`nn → pipeline`（`run_one` 便捷函数被各叶子层复用，`src/nn/layers.rs:93` 等）与 `train → pipeline`（`src/train/optimizer.rs:71` 复用 `run_one`）。这是为消除「选核 → 前向 → 取首视图」重复而抽取的共享工具函数，并非业务依赖；若严格按倒置，`run_one` 可下沉到 `contract` 或 `registry` 端口层。

### 3. 跨层通信机制

**【事实】** 层间交互全部为编译期 trait 调用，无消息总线 / 事件机制：

1. **trait 对象派发**：注册表、适配、工厂、访问者、采样器、分词器、通信组、优化器、检查点 IO 均以 `dyn` trait 对象在层间传递（锚点见总览表）。
2. **擦除视图穿越边界**：跨后端 / 跨层的数据载体统一为 `TensorView`（`src/tensor.rs:17`）；后端单态张量在装配桥边界转成视图，单态化在边界恢复（`src/prof/operator.rs:222-233`，`src/reference.rs:1414-1463`）。
3. **配置对象下传**：`ProfileConfig` 从档案装配后下传至上下文、注册表、引擎（`src/profile.rs:731-833`；`src/context.rs:133-140`；`src/pipeline.rs:42-46`）。
4. **并行通信端口**：`Communicator` trait 提供集合通信与点对点接口，流水并行阶段间激活经 `send` 传递（`src/contract.rs:58-80`；`src/pipeline.rs:118-124`）。

### 4. 架构风格判断

**【推断】** 主架构风格为 **六边形（端口-适配器）架构 + 插件化注册表**，辅以分层架构骨架：

- 端口抽象集中在 `contract` / `prof` / `device` / `format` / `engine` 各 trait；具体适配（参考内核、CPU 驱动 / 探测 / 固件、五族格式、采样器）实现端口后经注册表或构造器接入。
- 注册表双轨：`KernelRegistry`（族精确键 + 按名回退）、`FrameworkRegistry`（平台 → 适配）、`LayerRegistry`（族 → 工厂）、`QuantCodec` 静态查表，扩展以登记方式完成。
- 微内核特征：内核数学计算不进 VM，VM 只把指令派发给已编译内核（`src/graph.rs:1-8`）；当前内核实现主体为参考 oracle，厂商栈为 feature 门控空门（`Cargo.toml:30-36`）。

**【事实】** 代码中未见：消息队列、订阅发布、进程间 RPC、插件动态加载（`libloading` / `cdylib` 均未出现在依赖清单）。

## 三、核心抽象体系设计

### 1. 顶层抽象盘点

**【事实】** 按职责域分组的全部核心 trait / 接口：

**a. 算子与内核域（`contract.rs` + `prof/operator.rs`）**

- `ExecutionContext`（`src/contract.rs:27`）：运行时上下文中立接口，`device()` + 可选 `capability()`。
- `ExecutableKernel`（`src/contract.rs:41`）：图编译产物持有的可执行句柄；`impl<K: Operator + ?Sized> ExecutableKernel for K` 泛型桥自动满足（`src/contract.rs:139-147`）。
- `Operator`（`src/contract.rs:88`）：擦除算子契约，`def / kind / op_name / forward / adjoint`，默认实现从 `OpDef` 派生族与名。
- `Kernel`（`src/contract.rs:123`）：`Operator` 子约束，追加 `key() -> OpKey`、策略档位、autotune 代价。
- `KernelRegistry`（`src/contract.rs:154`）：查询 + 执行面端口（`select / select_name / run / run_named / config`）。
- `Adjoint`（`src/prof/operator.rs:213`）：局部反向函数契约。
- `KernelOp<B, E>`（`src/prof/operator.rs:227`）：编译期绑定后端 / 精度的单态算子轨。

**b. 模型参数域（`prof` + `nn`）**

- `Module`（`src/prof/module.rs:13`）：参数树 / 子模块树契约，内置 `state_dict` 递归收集与 `load_state_dict` 形状对账回填（`src/prof/module.rs:28-86`）。
- `Forward<B, E>`（`src/prof/module.rs:88`）：单态模块前向轨。
- `Layer`（`src/nn/contract.rs:24`）：`Module` 子约束，追加层族、属性、多 IO / 单 IO 前向。
- `LayerCore<B, E>`（`src/nn/contract.rs:63`）：单态层预留轨。
- `LayerFactory`（`src/nn/contract.rs:69`）：蓝图 + 参数集 + 子层 → 层实例。
- `LayerRegistry`（`src/nn/contract.rs:85`）：族到工厂的哈希注册表。

**c. 设备与后端域（`device` + `tensor` + `storage`）**

- `Backend`（`src/tensor.rs:169`）：关联类型 `Buffer` 与 `Tensor<E: Scalar>`。
- `BackendTensorLike<E>`（`src/tensor.rs:154`）：后端张量视图出口。
- `FrameworkAdapter`（`src/device/framework.rs:94`）：框架端口；`Platform`（`:110`）：平台注册轴。
- `DeviceProbe` / `NativeDriver` / `FirmwareReport`（`src/device/hardware.rs:33`，`src/device/driver.rs:14`，`src/device/firmware.rs:37`）：硬件枚举 / 驱动 / 固件报告端口。
- `MemoryBlock`（`src/storage.rs:31`）：不透明内存块端口。

**d. 执行与图域（`graph` + `engine` + `train`）**

- `Pass`（`src/graph.rs:112`）、`NodeVisitor`（`src/graph.rs:154`）：图优化与遍历端口。
- `Sampler`（`src/engine/sampler.rs:37`）、`Tokenizer`（`src/engine/tokenizer.rs:5`）：输出与词表端口。
- `Optimizer`（`src/train/optimizer.rs:32`）：参数更新端口。
- `CheckpointIo`（`src/train/checkpoint.rs:39`）：检查点持久化端口。

**e. 数据与格式域**

- `WeightFormat`（`src/format/mod.rs:107`）：格式编解码端口。
- `QuantCodec`（`src/dtype/codec.rs:17`）：量化块编解码端口。
- `Communicator`（`src/contract.rs:58`）：集合通信端口。

### 2. 抽象边界评估

**【事实】** 各抽象职责单一性核对：

- `Operator` 只描述算子身份与前向 / 反向钩子；选核策略在 `Kernel` 与 `registry`；资格判定在 `KernelEligibility`；三者分置（`src/contract.rs:88-135`，`src/strategy.rs:38-91`）。
- `Module` 只管参数树与状态字典，不管前向计算；前向分别由 `Forward<B,E>`（单态）与 `Layer::forward_one`（擦除）承担（`src/prof/module.rs:13-93`）。
- `ProfileConfig` 各子配置只持数据与 `validate`；选核择优纯函数在 `registry`，策略数据在 `strategy`（`src/strategy.rs:1-5` 模块头注释）。

**【推断】** 粒度合理点：擦除轨（`Operator / Layer / KernelRegistry`）与单态轨（`KernelOp / LayerCore / Forward`）成对出现，装配桥负责类型擦除与恢复，避免擦除视图在模型层丢失后端 / 精度标记（`src/nn/contract.rs:58-62`）。

**【事实】** 边界上尚不完备的点位：

- `KernelPolicy` 的布局集合与形状下界在资格谓词中留空放行（`src/profile.rs:444-451`；`src/strategy.rs:35-36` 注释「布局集合与形状下界待装配期从签名派生，骨架期空集合放行」）。
- `ParameterSet::validate_shapes` 为占位钩子，逐参数一致性断言待后端写入前补齐（`src/prof/parameter.rs:114-119`）。
- `LayerCore` 当前无内置实现（`src/nn/contract.rs:58-62`）。

### 3. 多态实现方式

**【事实】**

- **动态分派（`dyn`）**：注册表内候选存 `Arc<dyn Kernel>`（`src/registry.rs:86` 精确表 / 按名表）；工厂存 `Arc<dyn LayerFactory>`（`src/nn/contract.rs:86`）；适配存 `Arc<dyn FrameworkAdapter>`（`src/context.rs:104`）；执行上下文、采样器、分词器、优化器、通信组、访问者、Pass 均 trait 对象传递。
- **静态分派（泛型）**：`KernelOp<B, E>`、`Forward<B, E>`、`LayerCore<B, E>`、`TypedTensor<const R, E>`、`CandidateTable<K, F>`、`DevicePipeline::new<R: KernelRegistry + 'static>`（`src/pipeline.rs:74`）为编译期单态；注册表装配桥在边界做擦除。
- **泛型桥**：`Operator` blanket 实现 `ExecutableKernel`，避免每种内核重写前向转发（`src/contract.rs:139-147`）。

**【推断】** 选型合理：跨后端 / 跨精度的候选集合需要运行时枚举与择优，用动态分派；后端单态核心需要编译期类型检查，用泛型；两条轨在装配桥交汇，符合「注册表对象安全 + 核心零成本」的分工（`src/prof/operator.rs:222-226` 注释）。

### 4. 扩展性设计

**【事实】** 预留扩展点与实现方式：

| 扩展点 | 机制 | 锚点 |
|---|---|---|
| 新算子族 | `OpKind::Custom(String)` + 按名注册表；档案声明算子名 | `src/prof/operator.rs:47-48`，`src/registry.rs:131-139` |
| 新内核 | 实现 `Kernel` 后 `register` / `register_fallback` 登记 | `src/registry.rs:106-117` |
| 新层族 | 实现 `LayerFactory` 后 `LayerRegistry::register`；`builtin_registry` 仅为内置常驻 | `src/nn/contract.rs:95-97`，`src/nn/layers.rs:775-785` |
| 新设备栈 | `Platform` 注册到 `FrameworkRegistry`；档案登记设备条目；feature 门控编译 | `src/device/framework.rs:110,254,293`，`src/device/registry.rs:93` |
| 新权重格式 | 实现 `WeightFormat`；`FormatKind` 闭集登记；`read_as` match 分派 | `src/format/mod.rs:107,131-145` |
| 新图优化 | 实现 `Pass` 推入 `PassPipeline`；或实现 `NodeVisitor` 经 `VisitorPass` 包裹 | `src/graph.rs:112,118,154,190` |
| 新量化类型 | 实现 `QuantCodec` 并入静态注册表 | `src/dtype/codec.rs:17,105` |
| 新调度策略 | `SchedulePolicy` 枚举扩员并在 `schedule` 匹配 | `src/engine/scheduler.rs:14,100-113` |
| 配置驱动 | 算子签名 / 策略 / 偏好 / 回退链 / 容差 / 基准档全部档案声明 | `src/profile.rs:402-454` |

**【推断】** 除「权重格式」与「调度策略」两处走枚举 + match 分派外，其余扩展点均为 trait 登记式，新增实现不改既有派发代码；`FormatKind` 新增成员会强制 `read_as` / `write` 两处 match 补分支（编译期穷尽检查兜底）。

## 四、泛型与类型系统设计

### 1. 泛型架构盘点

**【事实】** 核心泛型结构体 / trait 及其参数含义：

| 泛型符号 | 定义锚点 | 类型参数与约束 | 含义 |
|---|---|---|---|
| `CandidateTable<K, F>` | `src/registry.rs:36` | `K: Eq + Hash + Clone`，`F: Eq + Hash + Clone`；查询键 `Q: Hash + Eq + ?Sized` 经 `Borrow<Q>` 可借用查询 | 双轨候选表：精确键表 + 回退键表，消除两套 HashMap 样板 |
| `KernelOp<B, E>` | `src/prof/operator.rs:227` | `B: Backend`，`E: Scalar`；`Send + Sync` | 编译期后端 / 精度单态算子轨 |
| `Forward<B, E>` | `src/prof/module.rs:88` | `B: Backend`，`E: Scalar`；`Send + Sync` | 单态模块前向轨 |
| `LayerCore<B, E>` | `src/nn/contract.rs:63` | `B: Backend`，`E: Scalar`；`Send + Sync + 'static` | 单态层预留轨 |
| `BackendTensorLike<E>` | `src/tensor.rs:154` | `E: Scalar`；`Send + Sync + Clone` | 后端张量视图出口约束 |
| `Backend` | `src/tensor.rs:169` | `'static + Send + Sync`；关联 `Buffer: Send + Sync`、`Tensor<E: Scalar>` | 后端抽象 |
| `TypedTensor<const R, E>` | `src/tensor.rs:185` | `const R: usize`，`E: Scalar`；`PhantomData<E>` | 编译期秩 + 精度包装 |
| `BackendTensor<B>` | `src/tensor.rs:222` | `B: Backend` | 按后端参数化的视图包装 |
| `DevicePipeline::new<R>` | `src/pipeline.rs:74` | `R: KernelRegistry + 'static` | 装配期接受具体注册表，入库即擦为 `Box<dyn KernelRegistry>` |
| `WeightFormat` 等实现 | 各格式适配 | 无泛型参数，对象安全 trait | 格式族动态分派 |

**【事实】** 数值能力分层 trait：`Scalar` 为根（`Copy + Default + Send + Sync + 'static`，关联 `DTYPE`）；`Zero` / `One` 零壹元；`Numeric` 聚合 `Add + Mul`；`Arithmetic` 四则与取余取负；`Comparable` 序比较；`Float` 聚合全部浮点能力（`src/std/scalar.rs:24-66`）。

### 2. 泛型约束设计

**【事实】** 约束粒度核对：

- 单态轨约束到 `Backend + Scalar`，不额外要求后端张量可比较 / 可运算——数值能力由元素类型 `E` 的 trait 栈承担，后端只负责持有关联类型。
- 注册表候选表键约束 `Eq + Hash + Clone`，与 `HashMap` 键需求对齐；`Borrow<Q>` 让 `&str` 可查 `String` 键而无需临时分配（`src/registry.rs:60-75`）。
- `Backend: 'static` 约束使注册表可长期持有 `Box<dyn KernelRegistry>` 与 `Arc<dyn FrameworkAdapter>`（`src/pipeline.rs:74-77`，`src/context.rs:104`）。

**【推断】** 未见过度约束：trait 方法参数以 `&[TensorView]` 擦除传递，未把 `Scalar` 全套运算能力塞进后端约束。约束不足点：`KernelPolicy` 的形状 / 布局资格尚未从 `TensorSpec` 派生（`src/profile.rs:444-451`），属骨架期占位而非类型系统缺陷。

### 3. 零成本抽象实现

**【事实】**

- 单态轨（`KernelOp / Forward / LayerCore / TypedTensor`）参数在编译期展开，不进 `dyn` vtable；注释明确「泛型核心不进 vtable，注册到 dyn 注册表前由擦除适配器转换」（`src/prof/operator.rs:222-226`，`src/nn/contract.rs:58-62`）。
- 注册表层统一 `Arc<dyn Kernel>`；跨层数据载体 `TensorView` 只持 `Arc<Storage>` + 元数据，视图不复制内存（`src/lib.rs:33-34` 设计立场；`src/tensor.rs:17`）。
- `CandidateTable` 用泛型消除双轨 HashMap 重复样板，运行时仍为普通 `HashMap<K, Vec<...>>`（`src/registry.rs:36-39`）。
- 编译产物 release `opt-level = 3` + `lto = "thin"`（`Cargo.toml:24-25`）。

**【推断】** 单态核心到擦除边界的转换发生在装配桥；桥之外的 nn / engine / format 链路只经 `TensorView` 与 `dyn` trait 对象，代价集中在边界一次类型下钻。

### 4. 生命周期设计与借用规则、unsafe 使用

**【事实】** 生命周期与所有权：

- `TensorView` 持有 `Arc<Storage>`，视图克隆即共享存储引用计数，无独立生命周期标注（`src/tensor.rs:17,90`）。
- `Context` 为 `#[derive(Clone)]`，流队列与内存池用 `Arc<RwLock<...>>` 共享（`src/context.rs:100-108,126-127`）。
- trait 方法普遍以 `&self` / `&mut self` 借用；返回 `TensorView` 克隆视图或 `Vec<TensorView>` 持有独立视图句柄；`Parameter` 持有自有 `TensorView`（`src/prof/parameter.rs:10-15`）。
- `LayerFactory::build` 入参 `&LayerSpec`、`&ParameterSet`、`Vec<Box<dyn Layer>>`，返回 `Box<dyn Layer>`（`src/nn/contract.rs:75-80`）。

**【事实】** `unsafe` 全仓 5 处，集中在 `MmapBlock`（`src/storage.rs:47,50,69,102,112`）：

- `unsafe impl Send / Sync for MmapBlock`（`:47,50`，`#[cfg(unix)]`）：只读私有映射段跨线程共享，语义为只读借用。
- `mmap` 调用（`:69`）、`from_raw_parts` 构造字节切片（`:102`）、`munmap` 回收（`:112`）：指针与长度在构造期登记，`Drop` 中按登记长度解除。
- 其余业务代码（算子、图、调度、权重、格式）未见 `unsafe` 块。

**【推断】** `unsafe impl Send/Sync` 的成立依据是映射段只读（`MAP_PRIVATE` + 只读保护，`src/storage.rs:69-75`）；若未来映射段可写，该手工实现的合理性需要重新核对。

## 五、配置化架构体系

### 1. 配置入口与加载流程

**【事实】** 入口为 `ProfileConfig::load_shipped()`（`src/profile.rs:820-822`），委托 `load_device_file(&ArchivePaths)`（`src/profile.rs:778-817`）；路径锚点由 `archive_paths()` 经 `OnceLock` 缓存（`src/meta.rs:99-104`），相对路径取自 `Cargo.toml [package.metadata.paths]`，缺段回退内置约定路径（`src/meta.rs:38-43,66-96`）。

加载顺序（逐行核对 `src/profile.rs:778-817`）：

1. 读 `device.toml` → `DeviceArchive::from_table`（`:783-784`）；
2. 读 `operators.toml` → `load_operators_file` 装配 `OperatorSetConfig`（`:786-790`）；
3. 读 `profile.toml` 画像基线表（`:792-796`）；
4. 读 `llm.toml` 顶层覆写表（`:798-802`）；
5. 以 `DeviceArchive.active` 为设备配置，其余子配置取 `Default`，算子与压缩档案就位（`:804-813`）；
6. `apply_profile_layer` 依次叠加画像基线、顶层覆写（`:814-815`）；
7. `resolve()` 统一校验后返回（`:816`）。

**【事实】** 解析期防护：根表 / 算子条目 / 张量槽位 / 基准档 / 容差子表均有键白名单，未知键拒绝（`src/profile.rs:839-861`）；`meta` 段键白名单 + schema 版本命中校验（`src/meta.rs:14,18-35`）；档案缺失退空表，解析错误带路径上报（`src/profile.rs:775-777` 注释）。

### 2. 配置层级

**【事实】** 三层合并：内置 `Default` → 档案基线 → 运行时覆写；`ProfileConfig::merge` 按层解析，算子条目按名合并不整表冲掉，设备档案 overlay 合并（`src/profile.rs:743-755`）；`OperatorSetConfig::merge` 按名合并（`src/profile.rs:466`）；`DeviceArchive::merge`（`src/device/registry.rs:222`）。

**【事实】** `resolve()` 跨配置一致性校验（`src/profile.rs:758-773`）：各子配置 `validate`；量化方案与存储精度同族判定（`storage_matches`，`:763-769`）；算子清单 / 档案校验。各子配置不变量：

- `EngineConfig`：块大小 / 批 / 序列长 > 0，序列长 ≥ 块大小，显存利用率 ∈ (0,1]，token 预算 > 0（`src/profile.rs:67-91`）。
- `PrecisionConfig`：计算精度必须浮点（`src/profile.rs:113-119`）。
- `KernelPolicy`：tile 尺寸 0 取默认，`usize::MAX` 视为溢出（`src/strategy.rs:130-144`）。
- `LayerSpec`：名非空、IO 弧数 ≥ 1、`eps > 0`、参数 / 子蓝图同级唯一、算子链槽位名非空，递归通过（`src/nn/spec.rs:67-90`）。

### 3. 配置与代码的解耦程度

**【事实】**

- 全部配置为 typed 具体 struct，非松散键值表；编译期字段齐备，启动期 `Config::validate` 校验不变量（`src/profile.rs:1-12` 模块头）。
- 装配层只写「表 → typed 结构」；画像层只存画像与不依赖运行时视图的纯判定，视图 ↔ 签名对账归选核 / 装配边界（`src/profile.rs:11-12`）。
- 代码内未见运行时热更新：`resolve(self)` 消费自身完成校验；重载配置需重新 `load_shipped()` 构造上下文 / 注册表。**【事实】** 源码未体现配置变更后对已装配 `Context` / `Dispatcher` / `Engine` 的增量刷新通道。

### 4. 配置驱动行为清单

**【事实】** 以下行为由档案变更驱动，无需改代码：

| 行为域 | 配置项 | 锚点 |
|---|---|---|
| 推理预算 | 批大小 / 序列长 / KV 块大小 / 显存利用率 / token 预算 | `src/profile.rs:45-53` |
| 精度路径 | 计算 / 存储 / KV 缓存精度分离 | `src/profile.rs:97-101` |
| 并行拓扑 | 数据 / 张量 / 流水 rank/world | `src/profile.rs:148-154` |
| 量化 | 方案族 / group_size，存储精度同族校验 | `src/profile.rs:209-213` |
| 算子资格 | 允许精度集 / 必备能力 / 输入输出签名 | `src/profile.rs:406-418`，`src/profile.rs:444-451` |
| 内核策略 | 策略偏好链 / tile_m/n/k / 线程 / ISA | `src/profile.rs:418`，`src/strategy.rs:95-104` |
| 选核偏好 | 偏好设备 / 精度 / 布局 | `src/profile.rs:420-424` |
| 回退链 | 按名逐级降级算子 | `src/profile.rs:426`，`src/registry.rs:254-290` |
| 对拍容差 | 按精度登记 atol/rtol，未登记回分级基线 | `src/profile.rs:430`，`src/reference.rs:1559-1567` |
| 活动设备 | 档案 `[active]` 段解析活动适配 | `src/profile.rs:830-833`，`src/context.rs:133-140` |
| 压缩帧 | 无损压缩帧配置 / 并行聚合 | `src/profile.rs:22,599-613` |
| 基准口径 | 轮次 / 回归容差 / 覆盖下限经清单 metadata 装配 | `Cargo.toml:44-60`；`testkit/src/lib.rs:7` |

## 六、设计模式全量盘点

> 分类按 GoF 创建型 / 结构型 / 行为型 + 架构模式标注；每个模式给出代码锚点、实现方式、场景与合理性评价。

### 6.1 注册表 / 服务定位器（创建型 + 结构型）

- **代码锚点**：`Dispatcher`（`src/registry.rs:86`）；`FrameworkRegistry`（`src/device/framework.rs:236`）；`LayerRegistry`（`src/nn/contract.rs:85`）；量化 `codec()` 静态查表（`src/dtype/codec.rs:105`）。
- **实现方式**：族 / 名 / 后端标签 → `Arc<dyn ...>` 哈希表；`Dispatcher` 双轨（精确键 `OpKey` + 按名 `String`）。
- **场景与意图**：上层只面向端口取核 / 取适配 / 取工厂，新增实现登记即可接入。
- **评价**：合理且为全仓主干扩展机制；`KernelRegistry` 端口与具体 `Dispatcher` 分离（`src/contract.rs:154`），上层不依赖注册表结构。

### 6.2 策略模式（行为型）

- **代码锚点**：`KernelStrategy` 四档 + `KernelPolicy.strategy` 偏好链（`src/strategy.rs:15-24,95-104`）；`ordered` 按链位次再按代价排序（`src/registry.rs:445-461`）；`SchedulePolicy` 三策略（`src/engine/scheduler.rs:14,100-113`）；`autotune_cost` 相对代价（`src/contract.rs:132`）。
- **实现方式**：策略档位枚举 + 配置链；运行时按链位次排序候选。
- **场景与意图**：同一算子在参考 / 向量化 / BLAS / 厂商内核间择优；调度在 FCFS / 优先级 / 前缀缓存间切换。
- **评价**：合理；策略数据与择优纯函数分置 `strategy` / `registry`，无单点条件散落。

### 6.3 适配器 / 端口-适配器（结构型）

- **代码锚点**：`FrameworkAdapter`（`src/device/framework.rs:94`）；`WeightFormat`（`src/format/mod.rs:107`）；`ReferenceKernel → HostKernel`（`src/reference.rs:677,1414`）；`Backend` / `BackendTensorLike`（`src/tensor.rs:154,169`）。
- **实现方式**：中立端口 trait，具体后端 / 格式 / 参考内核实现端口；装配桥做单态 ↔ 擦除转换。
- **场景与意图**：隔离设备厂商、权重格式、主机 oracle 与上层调度。
- **评价**：合理；`HostKernel` 同时实现 `Operator`（`src/reference.rs:1433`）与 `Kernel`（`src/reference.rs:1455`），桥接职责集中在 `bridge` 子模块。

### 6.4 组合 / 复合模式（结构型）

- **代码锚点**：`Module` 的 `parameters` / `children` 递归树（`src/prof/module.rs:13-86`）；`ModuleTree`（`src/prof/module.rs:94`）；`Sequential` / `Residual` 层容器（`src/nn/layers.rs:464,535`）；`LayerSpec.children` 递归蓝图（`src/nn/spec.rs:60`）。
- **实现方式**：叶子与容器同实现 `Module` 端口；`state_dict` / `load_state_dict` 递归扁平化为 `路径 → 张量`。
- **场景与意图**：任意模型拓扑搭树，参数按名前缀归集与回填。
- **评价**：合理；`ParamBag` 抽取后叶子层不再各自重复参数袋逻辑（`src/prof/param_bag.rs:14-59`）。

### 6.5 责任链（行为型）

- **代码锚点**：按名回退链 `resolve_name` 递归降级 + `visited` 防环（`src/registry.rs:254-289`，防环 `:275`）；族回退表（`src/registry.rs:113-115,189`）；候选顺延 `run_any`（`src/registry.rs:376-393`）。
- **实现方式**：配置 `fallback: Vec<String>` 逐级下钻；同算子多候选依次执行，首个成功返回；全失败保留末错误。
- **场景与意图**：后端 / 厂商内核未命中精确键时由参考 oracle 兜底，保证同输入可复算（`src/pipeline.rs:37-46`）。
- **评价**：合理；防环集合避免配置循环回退死递归。

### 6.6 访问者模式（行为型）

- **代码锚点**：`NodeVisitor`（`src/graph.rs:154`）；`Graph::accept / accept_mut`（`src/graph.rs:95-108`）；`VisitorPass` 把访问者包成 `Pass`（`src/graph.rs:190-200` 区间）。
- **实现方式**：只读 / 可改写双回调；优化以访问者追加，不改节点结构。
- **场景与意图**：统计 / 校验 / 逐节点重写类图优化。
- **评价**：合理；当前内置访问者为计数桩（`KindCount`，`src/graph.rs:197`），`VisitorPass` 包裹器见 `src/graph.rs:175`，真实优化 Pass 留 P2。

### 6.7 建造者 / 工厂（创建型）

- **代码锚点**：`LayerFactory`（`src/nn/contract.rs:69`）；`Platform` 生产适配（`src/device/framework.rs:110`）；`LayerSpec` 声明式蓝图（`src/nn/spec.rs:53`）；`Engine::with_default_kv` 推导 KV 配置（`src/engine/mod.rs:72-98`）。
- **实现方式**：工厂按蓝图 + 参数集 + 子层构造实例；注册表按族派发，核心无按层 `match`。
- **场景与意图**：档案驱动装配模型层；平台驱动设备适配。
- **评价**：合理；工厂只做一致性对账，不重复权重查找（`src/nn/contract.rs:73-75`）。

### 6.8 桥接模式（结构型）

- **代码锚点**：`Operator` ↔ `ExecutableKernel` blanket 泛型桥（`src/contract.rs:139-147`）；单态 `KernelOp/B, E` ↔ 擦除 `Operator`（`src/prof/operator.rs:222-233`）；`LayerCore` ↔ `Layer`（`src/nn/contract.rs:58-66`）。
- **实现方式**：抽象维度（后端 / 精度）与实现维度（擦除注册表）分离，装配桥转换。
- **场景与意图**：编译期类型检查与运行时对象安全并存。
- **评价**：合理；当前单态轨为预留，内置实现仅 CPU 桩（`src/tensor.rs:262-326`）。

### 6.9 备忘录 / 快照（创建型 / 行为型）

- **代码锚点**：`OptimizerSnapshot`（`src/train/optimizer.rs:397`）；`Checkpoint` + `CheckpointIo`（`src/train/checkpoint.rs:12,39`）；`WeightBag.metadata` 自由元数据（`src/weight/mod.rs:383`）。
- **实现方式**：优化器状态 / 参数张量按名固化，经 IO 端口持久化。
- **场景与意图**：训练续跑、权重回灌。
- **评价**：端口完备；快照内容的序列化格式与落盘实现为适配点（`src/train/checkpoint.rs:39-43`）。

### 6.10 享元 / 值对象（结构型）

- **代码锚点**：`Shape`（`src/std/shape.rs:12`）、`DType`（`src/dtype/dtype.rs:9`）、`DeviceId`（`src/device/device.rs:79`）、`Framework`（`src/device/framework.rs:25`）、`OpKey`（`src/contract.rs:115`）、`BlockTile`（`src/std/shape.rs:112`）。
- **实现方式**：小不可变值对象，按值 / `Arc` 共享；相等性与哈希派生闭集。
- **场景与意图**：选核键、形状、精度在全仓传递无身份歧义。
- **评价**：合理；`TensorView` 经 `Arc<Storage>` 共享大块存储，视图本身为轻量值。

### 6.11 模式覆盖度说明

**【事实】** 源码未见独立的装饰器包装实现：库根文档提及 `Autodiff / Fusion / Router` 以后端装饰器叠在基础后端上的设计立场（`src/lib.rs:31-32`），但当前代码中后端装饰器为概念分层，未见包裹 `Backend` 的具体装饰器结构体。**【推断】** 装饰器职责当前由 `framework` 适配 + `registry` 选核 + `train::autodiff` 反向记录三层分离承接（同段注释）。未见观察者、命令、中介者、解释器模式的独立实现。

## 七、核心链路全流程深度拆解

### 链路 A：配置装配 → 上下文 / 注册表 → 选核 → 参考内核执行

**入口**：`ProfileConfig::load_shipped`（`src/profile.rs:820`）；测试回路见 `src/pipeline.rs:140-157`。

**步骤 1：档案装载与校验**

- `load_shipped()`（`src/profile.rs:820-822`）调用 `load_device_file(archive_paths())`。
- `archive_paths()`（`src/meta.rs:102-104`）经 `OnceLock` 首次装配四档案绝对路径；缺段回退约定路径（`src/meta.rs:66-96`）。
- `load_device_file`（`src/profile.rs:778-817`）逐行：读设备表 → `DeviceArchive::from_table`；读算子档案 → `load_operators_file`；读画像基线表与覆写表；`apply_profile_layer` 两层叠加；`profile.resolve()` 校验子配置不变量与跨配置一致性（`src/profile.rs:758-773`）。

**步骤 2：上下文装配**

- `Context::from_profile`（`src/context.rs:133-140`）调 `profile.active_adapter()`（`src/profile.rs:830-833`）：`registry()` 由档案构造 `FrameworkRegistry`（`src/profile.rs:825-827`），`resolve` 按活动设备 / 框架取适配；`with_adapter` 绑定设备、框架、可选适配，初始化空流队列与默认内存池（`src/context.rs:117-130`）。
- `Context` 实现 `ExecutionContext`，仅下沉 `device()`（`src/context.rs:184-188`）；能力画像经适配 `capability()` 查询（`src/context.rs:156-160`）。

**步骤 3：调度器装配桥**

- `assemble_dispatcher`（`src/pipeline.rs:42-46`）：`Dispatcher::from_profile`（`src/registry.rs:100-104`）灌入算子配置（`register_configs`，`src/registry.rs:124-128`）；再 `register_reference` 把 14 个主机 oracle 登记为族回退内核（`src/reference.rs:1469-1491`，`register_fallback` `src/registry.rs:113-115`）。

**步骤 4：选核**

- 执行便捷入口 `run_one`（`src/pipeline.rs:52-61`）：`registry.run(op, ctx, inputs, RowMajor)` 后取首视图。
- `Dispatcher::run`（`src/registry.rs:322-341`）：`input_dtype` 取输入精度（`:464` 区间）；`kind_candidates` 构造 `OpKey{kind, device, dtype, layout}`（`:174-179`）；策略链取自配置 `policy.strategy_chain()`，未登记回 `[Reference]`（`:180-183`）；精确键候选经 `ordered` 排序（`:184-188`）；无精确候选时取族回退（`:189,335-340`）。
- `ordered`（`src/registry.rs:445-461`）：先按策略链位次 `strategy_rank`，同位次再按 `autotune_cost` 升序；未列入链的档位排最后。
- 资格过滤（按名路径）：`eligible_named` 用 `KernelEligibility::matches` 过滤精度 / 布局 / 形状 / 能力（`src/registry.rs:357-371`；`src/strategy.rs:47-90`）。

**步骤 5：执行与顺延**

- `run_any`（`src/registry.rs:376-393`）：候选依次 `kernel.forward(ctx, inputs)`，首个成功返回；失败记录末错误，全失败报 `Dispatch`。
- 前向落到 `Operator::forward`（`src/contract.rs:101-102`）；参考路径由 `HostKernel` 实现（`src/reference.rs:1433-1455`），下钻 `ReferenceKernel::run_typed`（`src/reference.rs:685-690`）。

**设计考量**：选核与执行分离在 `KernelRegistry` 端口；参考档为策略链末位 oracle，后端 / 库内核同键命中优先（`src/pipeline.rs:37-41`）。**潜在问题**：资格谓词的布局集合与形状下界当前留空放行（`src/profile.rs:444-451`），形状维度不进 `OpKey`（`src/contract.rs:113` 注释），超大形状选核可能落到非最优候选。

### 链路 B：模型层前向（`Linear` → `run_one` → 注册表）

**节点**：`Linear`（`src/nn/layers.rs:24-118`）。

- 构造 `Linear::new`（`:32-46`）：`ensure_rank2` 校验权重秩；`ParamBag::new` 建袋，`add_param` 返回槽位索引；偏置可选入袋；属性表记录 `bias` 标志。
- `Layer::kind` 返回 `LayerKind::Linear`（`:68-71`）；`attrs` 返回属性表（`:73-76`）。
- `forward_one`（`:82-102`）逐行：
  1. `run_one(ctx, registry, OpKind::Matmul, &[x, weight.tensor()], "matmul")` 计算 `y`；
  2. 若有偏置，再 `run_one(OpKind::Add, &[y, bias.tensor()], "bias add")`；无偏置直接返回 `y`。
- `Module` 实现（`:103-115`）：名 / 参数均委托 `ParamBag`。

**下游依赖**：`run_one` → `KernelRegistry::run`（链路 A 步骤 4-5）。**设计考量**：叶子层只描述算子序列与参数归属，算子调度不感知层类型。**潜在问题**：矩阵乘权重与输入的布局约定（行主序 `RowMajor` 固定，`src/pipeline.rs:59`）未在层侧校验，非连续视图的布局适配留待后端内核。

### 链路 C：训练反向传播 `GradGraph::backward`

**节点**：`GradGraph`（`src/train/autodiff.rs:41-139`）。

- 图结构：`GradEdge{node, slot}`（`:24-27`）；`GradNode{id, func, inputs, saved, leaf_param}`（`:30-37`）；`record` 登记普通算子节点（`:48-63`），`record_leaf` 登记 `AccumulateGrad` 叶子节点（`:66-76`），`set_root` 登记输出根边（`:78-80`）。
- `backward`（`:86-134`）逐行：
  1. `grads: HashMap<usize, Vec<Vec<TensorView>>>` 按节点 × 槽位收集多路径上游梯度（`:94`）；
  2. 根梯度按根边灌入对应节点槽位（`:95-98`）；
  3. `nodes.iter().rev()` 逆序遍历——节点按前向记录序排列，逆序即反向拓扑序（`:100`，注释 `:39-40`）；
  4. 取出该节点入度梯度，`accumulate` 经 `Add` 内核逐路径累加（`:101-105`；`accumulate` `:175-188`）；
  5. 叶子节点：已有梯度经 `add_views` 叠加后写回参数槽，清空则直接写入（`:107-121`）；
  6. 普通节点：`node.func.apply(&grad_out, &saved)` 得各输入梯度，按入边推回上游节点槽位（`:124-131`）。
- `AccumulateGrad.apply` 返回空向量，不再向下游传播（`:142-152`）。
- 形状 / 精度不符提前报错，不静默广播（`add_views` `:155-172`）。

**设计考量**：前向 / 反向共用 `OpKind` 与 `Adjoint` 契约（`src/prof/operator.rs:208-220`）；梯度累积走注册表 `Add` 内核，设备可替换。**潜在问题**：图每次迭代重建（`src/train/autodiff.rs:6` 注释），未见跨迭代图复用 / 剪枝；梯度累加依赖 `Add` 内核已登记，纯推理档案若缺 `Add`，反传在叶子汇聚处报错。

### 链路 D：推理调度准入 `Scheduler::schedule`

**节点**：`Scheduler`（`src/engine/scheduler.rs:48-149`）。

- 三队列：`waiting / running / finished`（`:49-52`）。
- `schedule`（`:83-149`）逐行：
  1. 排空 `running`：已完成转 `finished`，其余进 `decode` 并保留回 `running`（`:87-97`）；
  2. 候选 `waiting` 按策略排序：`Fcfs` 不动 / `Priority` 按优先级 / `CacheAwareLongestPrefix` 按 `prefix_match_len` 倒序（`:100-113`）；
  3. 预算准入：批大小上限 `max_batch` + token 预算 `token_budget` + KV 可用块 > 0（`:128-130`）；准入者进 `prefill` 与 `running`，未准入留 `remaining_waiting`（`:131-139`）；
  4. 合并 `all = decode + prefill`，返回 `Batch{prefill, decode, all}`（`:142-148`）。
- 引擎 `step`（`src/engine/mod.rs:142-180`）：`schedule` → prefill 分配 KV 块 → 前向边界（当前 logits 产出为占位）→ 逐请求采样 / 回收 → 释放结束请求 KV。

**设计考量**：连续批处理混批与 KV 占用挂钩；策略枚举扩展点明确。**潜在问题**：`step` 内前向与采样为执行边界占位（`src/engine/mod.rs:152-163` 注释「内核边界」）；KV 块数估算用固定 1GiB 下限（`src/engine/mod.rs:121-123`），未接真实显存探测。

## 八、整体设计评价与优化建议

### 1. 架构设计优势（附代码依据）

1. **端口倒置贯穿选核 / 模型 / 训练三条主链**。上层只面向 `KernelRegistry`（`src/contract.rs:154`）、`ExecutionContext`（`src/contract.rs:27`）、`LayerFactory`（`src/nn/contract.rs:69`）、`Optimizer`（`src/train/optimizer.rs:32`）等中立 trait；具体 `Dispatcher` 只在装配桥构造（`src/pipeline.rs:42-46,67-80`），模型层与优化器不接触注册表结构。
2. **擦除轨 / 单态轨成对，类型安全与对象安全兼得**。`TensorView` 穿越 dispatch / engine / format（`src/tensor.rs:17`），单态核心 `KernelOp<B,E>` / `Forward<B,E>` / `LayerCore<B,E>` 在装配桥边界恢复后端与精度（`src/prof/operator.rs:222-233`，`src/nn/contract.rs:58-66`）；`Operator` blanket 桥自动满足 `ExecutableKernel`，无重复转发样板（`src/contract.rs:139-147`）。
3. **配置全 typed、分层合并、启动期校验**。子配置 `Config::validate` 契约（`src/profile.rs:37-39`）；三层默认 → 档案 → 覆写按层合并、算子按名合并（`src/profile.rs:743-755`）；键白名单拒绝拼写漂移（`src/profile.rs:839-861`）；meta schema 版本校验（`src/meta.rs:18-35`）。
4. **参数树组合抽象收敛重复**。`Module` 递归归集 / 回填参数（`src/prof/module.rs:28-86`），`ParamBag` 作为可复用参数袋被各叶子层与 `ModuleTree` 委托持有（`src/prof/param_bag.rs:14-59`，`src/nn/layers.rs:24-46`），层定义不再各自实现参数袋逻辑。
5. **数值对拍闭环**。参考 oracle 登记为族回退（`src/reference.rs:1469-1491`），`compare / allclose` 按精度容差逐元素核对并保留首个失配定位与最大偏差（`src/reference.rs:1510-1569`）；回退链带 `visited` 防环（`src/registry.rs:275`）。

### 2. 存在的问题与风险（按严重程度排序）

**P0 — 骨架边界未闭合（源码注释明确标注为 P2 / 占位）**

- 图 lowering（`Graph → Executable` 指令发射）未实现，`Executable::new` 供装配层 / 测试直接绑定内核（`src/graph.rs:289-293`）。
- 引擎 `step` 的前向 logits 产出与采样为执行边界占位；KV 块数估算用固定 1GiB 下限（`src/engine/mod.rs:152-163,121-123`）。
- 设备栈真实 FFI / 句柄注册未落地，feature 仅为空门控位（`Cargo.toml:30-36`）；`LayerCore` 无内置实现（`src/nn/contract.rs:58-62`）。
- 影响：当前可验证的是装配 / 选核 / 参考计算 / 对拍链路，设备侧性能与多后端正确性不在已验证范围内。

**P1 — 抽象边界与职责仍有上移 / 欠约束点**

- `nn` 与 `train` 反向依赖 `pipeline` 取 `run_one` 共享函数（`src/nn/layers.rs:93`，`src/train/optimizer.rs:71`）；该函数是纯工具，置于编排层形成上层到编排层的工具边。
- 资格谓词的布局集合与形状下界未从 `TensorSpec` 派生，骨架期空集合放行（`src/profile.rs:444-451`，`src/strategy.rs:35-36`）；`OpKey` 不含形状（`src/contract.rs:113`），超大形状选核可能落非最优候选。
- 权重格式分派在 `read_as / write` 对 `FormatKind` 枚举直连五族 match（`src/format/mod.rs:131-145`）；新增格式需改两处 match 与枚举，未走注册表。
- 配置无运行时增量刷新通道：`resolve(self)` 消费自身，已装配的 `Context / Dispatcher / Engine` 不随档案变更更新（`src/profile.rs:758`）。
- 矩阵乘输入 / 权重布局固定行主序（`src/pipeline.rs:59`），层侧未校验连续性与布局适配。

**P2 — 结构整洁度与可维护性**

- `prof` 内部存在模块级互引：`module.rs` 用 `ParamBag`（`src/prof/module.rs:6`），`param_bag.rs` 用 `Module` trait（`src/prof/param_bag.rs:9`）；同 crate 内可编译，但职责边界可再拆。
- `reference.rs` 单文件 2,140 行，内联 `host / kernels / bridge / compare` 四子模块（`src/reference.rs:14,657,1391,1494`）；oracle 实现与装配桥、比对器同文件，后续扩容建议按子模块拆文件。
- `MemoryPool` 容量占位为 `usize::MAX / 4`，真实上限待接 `EngineConfig.gpu_memory_utilization` 探测（`src/context.rs:87-90`）。
- `OptimizerSnapshot` 仅持有 `kind + AdamWState` 映射（`src/train/optimizer.rs:397-405`），跨优化器类型的持久化格式未定义；`CheckpointIo` 实现为空适配点（`src/train/checkpoint.rs:39-43`）。
- `tile` 模块当前入度为 0（描述 / DSL / 原语未被 engine / pipeline 引用），属预留描述层；源码未体现其与 lowering 落地的接线。

### 3. SOLID 原则符合度

| 原则 | 符合度 | 代码依据 | 偏差 |
|---|---|---|---|
| 单一职责 SRP | 高 | 算子身份（`Operator`）、选核策略（`KernelStrategy` / `KernelPolicy`）、资格判定（`KernelEligibility`）、配置数据（`profile`）分置（`src/contract.rs:88`，`src/strategy.rs:15,38,95`） | `reference.rs` 单文件聚合四子职责 |
| 开闭 OCP | 较高 | 新内核 / 层族 / 适配 / 量化 codec 经登记接入，不改派发（`src/registry.rs:106`，`src/nn/contract.rs:95`，`src/dtype/codec.rs:105`） | 格式族、调度策略走枚举 match，扩员需改匹配分支 |
| 里氏替换 LSP | 高 | 端口 trait 对象可互换：`Dispatcher` 实现 `KernelRegistry`（`src/registry.rs:396-442`）；各 `LayerFactory` / `WeightFormat` / `Sampler` 实现同一端口 | 未见违反端口契约的覆写偏差 |
| 接口隔离 ISP | 高 | `ExecutionContext` 仅 2 方法（`src/contract.rs:27-35`）；`WeightFormat` 3 方法（`src/format/mod.rs:107`）；`Tokenizer` / `Sampler` 各自独立 | `Communicator` 聚合 8 个通信方法，单实现可能用不到全部（`src/contract.rs:58-80`） |
| 依赖倒置 DIP | 较高 | 上层依赖端口，具体注册表 / 适配在装配桥注入（`src/pipeline.rs:67-80`） | `engine` 持有具体 `DevicePipeline` 字段（`src/engine/mod.rs:37`）；`nn / train` 直调 `pipeline::run_one` 具体函数 |

### 4. 重构优化建议（可落地、分优先级）

**P0（随骨架闭合推进）**

1. 落地 `Graph → Executable` lowering：按拓扑序发射 `VMInstruction::Call`，绑定已选内核索引（`src/graph.rs:269-311`）。
2. 打通引擎前向：`Batch` → `DevicePipeline.forward` → logits → `Sampler.sample`（`src/engine/mod.rs:142-180`）；KV 块数接真实显存探测替换固定下限（`src/engine/mod.rs:100-124`）。
3. 按 feature 门控接入各栈平台 `Platform` 实现与库探测（`src/device/framework.rs:110,254`）。

**P1（边界与解耦）**

1. 把 `run_one` 下沉到 `contract` 或 `registry` 端口层，消除 `nn / train → pipeline` 工具边（`src/pipeline.rs:52-61`）。
2. 由 `TensorSpec` 派生资格谓词的布局集合与形状下界，补全 `KernelEligibility` 约束（`src/profile.rs:261,444-451`）。
3. 权重格式改注册表：`FormatKind → Arc<dyn WeightFormat>` 登记入表，`read_as / write` 只查表，新增格式不改正文 match（`src/format/mod.rs:131-145`）。
4. 明确配置刷新策略：要么文档声明「进程内不可热更新，重载需重建上下文」，要么补装配层增量重载通道。

**P2（整洁度）**

1. 拆分 `prof` 互引：`ParamBag` 的 `Module` 实现改为独立适配类型，或把袋内参数迭代收敛到不依赖 `Module` trait 的纯数据结构（`src/prof/param_bag.rs:9,59`）。
2. 按 `host / kernels / bridge / compare` 把 `reference.rs` 拆为独立文件。
3. `MemoryPool` 容量接 `EngineConfig` 与设备能力画像（`src/context.rs:87-90`）。
4. 定义 `OptimizerSnapshot` 跨类型序列化格式，接通 `CheckpointIo` 实现。

---

## 补充：全局依赖图谱

### 1. 模块间依赖矩阵

**【事实】** 入度 / 出度按跨顶层模块的 `use crate::<模块>` 与函数体内全限定路径统计；测试模块引用单独标注、不计入生产边；文档链接不计入代码依赖：

| 模块 | 入度 | 出度 | 依赖去向（真实 use） | 角色 |
|---|---|---|---|---|
| `std` | 22 | 1 | `dtype` | 最底层基座 |
| `dtype` | 18 | 1 | `std` | 精度 / 编解码基座 |
| `storage` | 8 | 3 | `device, dtype, std` | 内存基座 |
| `tensor` | 15 | 5 | `device, dtype, std, scalar, shape, storage` | 视图中枢 |
| `device` | 16 | 3 | `dtype, meta, std` | 设备抽象中枢 |
| `meta` | 2 | 1 | `std` | 档案锚点 |
| `prof` | 11 | 3 | `std, tensor`（+ 内部 param_bag / parameter） | 算子 / 参数抽象中枢 |
| `strategy` | 4 | 5 | `device, dtype, std, shape` | 策略纯判定 |
| `profile` | 9 | 6 | `device, dtype, meta, prof, std, strategy` | 配置中枢 |
| `contract` | 8 | 7 | `device, dtype, prof, profile, std, strategy, tensor` | 接缝中枢 |
| `registry` | 5 | 8 | `contract, device, dtype, prof, profile, std, strategy, tensor` | 装配中枢 |
| `context` | 8 | 4 | `contract, device, std, tensor`（profile 为参数类型全限定引用） | 运行时容器 |
| `reference` | 3 | 11 | `context, contract, device, dtype, prof, profile, registry, std, storage, strategy, tensor`（`train` 仅测试模块） | oracle 实现 |
| `graph` | 2 | 4 | `contract, prof, std, tensor` | IR 层 |
| `pipeline` | 3 | 9 | `context, contract, graph, prof, profile, reference, registry, std, tensor`（dtype/storage 仅测试模块） | 编排装配 |
| `nn` | 1 | 6 | `contract, dtype, pipeline, prof, std, tensor`（context/device/profile 仅测试模块） | 模型层 |
| `train` | 1 | 8 | `contract, device, dtype, pipeline(全限定), prof, std, storage, tensor`（context 仅测试模块） | 训练层 |
| `tile` | 0 | 5 | `device, dtype, prof, std, tensor` | 预留描述层 |
| `weight` | 3 | 4 | `dtype, std, storage, tensor`（format 仅文档链接） | 中性数据 |
| `format` | 1 | 7 | `device, dtype, std, storage, tensor, weight` | 格式适配 |
| `engine` | 0 | 7 | `dtype, pipeline, profile, std, tensor, weight` | 顶层应用 |

工作区成员单向依赖：`testkit → llm`（`testkit/Cargo.toml:14`），`xtask → llm` 与 `xtask → testkit`（`xtask/Cargo.toml:14-15`），主 crate 不反向依赖两者。

**统计口径说明：** 出度含模块内 `use` 语句与函数体内全限定路径（如 `crate::device::DeviceId::cpu()`）；测试（`#[cfg(test)]` / `tests` 模块）内的引用已单独标注，不计入生产边；文档链接（`[`crate::format`]` 形式）不计入代码依赖。入度按「被其他模块顶层 `use` 或函数体引用」统计，为近似口径。

### 2. 循环依赖检测

**【事实】** 跨顶层模块未检出编译期循环依赖：`std / dtype / storage / tensor / device` 基座层无回引；`contract → profile → prof → tensor` 为单向链；`registry → contract`，`contract` 不回引 `registry`（`contract.rs:153` 对 `registry` 仅为文档链接，非 `use`）；`reference → registry`，`registry` 不回引 `reference`。

**【事实】** 存在一处 crate 内部模块互引：`prof/module.rs:6` 引用 `prof::param_bag::ParamBag`，`prof/param_bag.rs:9` 引用 `prof::module::Module`。同 crate 内 Rust 允许此互引，但属 P2 边界整洁度问题（见 §8.4）。

### 3. 隐性依赖盘点（未经接口抽象、直接依赖具体实现的点位）

| 点位 | 依赖形式 | 锚点 | 说明 |
|---|---|---|---|
| 引擎持有流水线 | 字段持具体 `DevicePipeline`，非端口 | `src/engine/mod.rs:37` | 替换执行器需改 `Engine` 结构 |
| 层 / 优化器调共享函数 | 直调 `pipeline::run_one` 具体函数 | `src/nn/layers.rs:93`，`src/train/optimizer.rs:71` | 非 trait 分派；下沉工具可解 |
| 格式分派 | `FormatKind` 枚举 match 直连五族实现 | `src/format/mod.rs:131-145` | 新增格式需改 match |
| 参考登记清单 | `register_reference` 内联 14 个具体 oracle 结构体 | `src/reference.rs:1472-1487` | 清单式装配，非注册表驱动 |
| 内置层注册表 | `builtin_registry` 内联九个工厂构造 | `src/nn/layers.rs:775-785` | 内置常驻；外部层仍走 `LayerRegistry::register` |
| 调度策略 | `SchedulePolicy` 枚举在 `schedule` 内 match | `src/engine/scheduler.rs:100-113` | 新策略需扩枚举与匹配臂 |
| 设备档案 → 平台 | `FrameworkRegistry::from_archive` 按档案装配平台 | `src/device/framework.rs:254-293` | 平台注册仍经 `Platform` 端口，档案只选栈 |

## 附：审计自检结论

- **锚点有效性**：本报告全部文件路径来自当前仓 `find src -name '*.rs'` 清单；行号经逐文件回读核对。旧版报告中已失效的 `src/config/**`、`src/pipeline/dispatch/**`、`src/exec.rs`、`src/comm.rs`、`src/nn/nn.rs` 等路径未再引用。
- **事实 / 推断分离**：每条结论标注 **【事实】**（源码可核对）或 **【推断】**（代码证据推导）；骨架 / 占位内容标注 **【占位】**；代码未体现的能力（运行时热更新、后端装饰器实现、tile 接线）显式注明「源码未明确体现」。
- **覆盖范围**：21 个公开模块 + `cli / test` + 工作区成员均入表；核心 trait、结构体、主链路函数均已拆解；通用样板与测试夹具按规则简化。
- **三轮反思验证记录**：
  1. **第 1 轮 · 锚点存在性与行号越界**：脚本正则提取全部 479 处 `src/**/*.rs:行号[-行号]` 锚点，逐文件核对存在性与行号 ≤ 文件行数；修正 checkpoint 越界锚点、Framework/Vendor 宏体行、HostKernel 实现行、VisitorPass/KindCount 行、CpuBackend 测试桩标注。
  2. **第 2 轮 · 模块符号覆盖与生产 / 测试 / 文档边分离**：复核 22 个 `pub mod`、核心 trait / 结构体 / 函数入表；逐模块重算 `use crate::` 与函数体全限定路径，剔除测试模块引用与文档链接，标注为测试边 / 文档链接，不计入生产依赖边。
  3. **第 3 轮 · 叙述事实核对**：抽查 §0–§8 全部评价类语句对应的源码行，修正 manifest 行号、资格谓词区间、配置字段锚点、nn/train/weight/graph/pipeline/tensor 依赖清单、库根设计立场行、rstest 用例计数（367 处代码调用 + 1 文档示例）；枚举计数复核：`DType` 27 变体、`OpKind` 25 内置族 + `Custom`、`LayerKind` 九族 + `Custom`、参考 oracle 14 个、内置层工厂 9 个，均与源码一致。


