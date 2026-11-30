# 底层专项架构审计：性能 · 量化精度 · 内存资源（llm2 仓）

> 审计对象：仓根 `/Users/fei/Documents/llm`，单 lib crate `llm2` + 同包 bin `llm2`（`Cargo.toml:15-21`），工作区成员 `xtask`、`testkit`（`Cargo.toml:38-40`）。
> 审计口径：**仅基于仓内源码与随仓 TOML 档案**；所有结论附源码锚点【`相对路径:起始行-结束行`】；源码未落地、仅为 trait/占位/契约的内容，一律标注「源码未明确体现」，不反推设计意图。
> 审计日期：2026-12-01。工具链：`rust-version = "1.100"`（`Cargo.toml:5`）。

## 0. 基线门禁实测（审计前复核，非引用既有结论）

| 门禁 | 命令 | 结果 |
|---|---|---|
| 格式 | `cargo fmt --check` | 无 diff，干净 |
| 静态检查 | `cargo clippy --workspace --all-targets` | 无 warning / error |
| lib 单测 | `cargo test --workspace --all-targets` | lib **355 passed / 0 failed**；bin **12 passed / 0 failed** |
| 工作区 | 同上 | `testkit` **56 passed / 15 ignored**；`xtask` **19 passed / 0 failed** |
| 十阶段门禁 | `cargo run -p xtask` | all 10 stages passed（orphans / dupes / typos 等） |

源码规模实测：`src/` 下 Rust 文件合计 **23 398 行**；`crate::rstest!` 宏挂载 **369** 处，展开后 lib **355**、bin **12** 个测试用例通过（计数锚点：`src/test.rs:20`）；随仓设备档案 **22** 条 `[[devices]]`；算子档案 **25** 条 `[[operator]]`（另含 3 条 `[[operator.bench]]` 子表）（计数锚点：`.cargo/device/device.toml`、`.cargo/device/operators.toml`）。

依赖面实测：唯一第三方依赖为 `toml`（`std + parse + serde`，无 derive），`Cargo.toml:13`；六条原生栈 feature（`metal/cuda/opencl/sycl/vulkan/rocm`）均为空门控位，无 optional 依赖，`Cargo.toml:29-37`。

---

## 一、审计基线与范围

### 1.1 仓定位（源码自述）

- README 与 crate 描述：单 crate、泛型 + 配置化 + 注解优先的推理/训练框架**骨架**；厂商后端、内核、编解码、分词器均以 trait 适配点接入，骨架不绑定具体栈（`README.md:1-13`；`Cargo.toml:6`）。
- 发布 profile：`opt-level = 3`、`lto = "thin"`，`Cargo.toml:23-25`；无 `target-cpu` / 无 SIMD 显式声明。
- 模块挂载清单见 `src/lib.rs`（crate 根 `pub mod` 段）。

### 1.2 本次审计覆盖与不覆盖

**覆盖**：std 基座（shape/scalar/error/toml/json/sha2/convert/name/i18n/compress）、dtype 精度与 12 个量化 codec、storage/tensor 内存抽象、device 设备画像与探测/驱动/固件/框架适配、contract 算子契约与注册表、reference 主机 oracle 内核与对拍、graph IR/VM、pipeline 流水、nn 层、prof 参数/模块/算子、train 反向图/优化器/检查点、engine 调度/KV/采样/分词、weight/format 权重与格式、comm/tile 中立契约、cli 命令入口。

**不覆盖（源码未落地）**：真实厂商后端 FFI/句柄、设备侧内核、内存池真实 VA 映射、图 lowering 编译产物、Attention/RoPE/路由/量化通信算子的参考实现、真实分词器与模型装配。这些在相应章节标注为占位。

### 1.3 证据分级

- **已实现可执行**：有函数体、有 `rstest` 覆盖、门禁可跑通。
- **契约/骨架**：trait 定义或返回占位错误，无具体算法；其“能力”不计入已验证结论。
- **档案声明**：TOML 登记的设备/算子/精度/策略事实，代码消费与否单独核对。

---

## 二、总体架构与分层依赖

### 2.1 分层清单（自底向上，锚点为模块声明）

| 层 | 模块 | 锚点 |
|---|---|---|
| 基座 | `std`（shape/scalar/error/toml/json/sha2/name/i18n/compress）、`dtype`、`storage`、`tensor` | `src/std/shape.rs:12-19`、`src/std/scalar.rs:42-66`、`src/dtype/dtype.rs:9-42`、`src/storage.rs:120-131`、`src/tensor.rs:17-26` |
| 设备画像 | `device`（device/registry/framework/driver/firmware/hardware） | `src/device/device.rs:11-87`、`src/device/registry.rs:42-72`、`src/device/framework.rs:46-71`、`src/device/driver.rs:14-38`、`src/device/firmware.rs:31-50`、`src/device/hardware.rs:15-43` |
| 执行接缝 | `contract`（ExecutionContext / ExecutableKernel / Operator / Kernel / KernelRegistry / OpKey / Communicator） | `src/contract.rs:27-160` |
| 调度/选核 | `registry::Dispatcher`、`context::Context` | `src/registry.rs:86-112`、`src/context.rs:101-105` |
| 参考实现 | `reference`（主机标量/物化切片/内核/桥接/对拍，单文件） | `src/reference.rs:32-97`、`src/reference.rs:171-455`、`src/reference.rs:1414-1487`、`src/reference.rs:1494-1621` |
| 图与流水 | `graph`、`pipeline`、`reference::compare` | `src/graph.rs:39-44`、`src/pipeline.rs:27-127`、`src/reference.rs:1559-1621` |
| 模型/参数 | `nn`（kind/spec/contract/layers）、`prof`（module/parameter/param_bag/operator） | `src/nn/layers.rs:24-554`、`src/prof/module.rs:18-84`、`src/prof/parameter.rs:10-117`、`src/prof/param_bag.rs` |
| 训练 | `train`（autodiff/optimizer/checkpoint） | `src/train/autodiff.rs:41-139`、`src/train/optimizer.rs:77-388`、`src/train/checkpoint.rs:11-43` |
| 引擎 | `engine`（scheduler/paged_kv/sampler/request/tokenizer/mod） | `src/engine/scheduler.rs:24-83`、`src/engine/paged_kv.rs:53-130`、`src/engine/sampler.rs:13-131`、`src/engine/mod.rs:82-178` |
| 权重/格式 | `weight`（manifest/merkle/naming/patch/source/mod）、`format` | `src/weight/mod.rs:239-472`、`src/weight/source.rs:19-77`、`src/format/mod.rs:15-20` |
| 中立基础设施 | `contract::Communicator`、`tile` | `src/contract.rs:50-58`、`src/tile/primitives.rs:13-39` |

### 2.2 依赖方向核对

- `contract` 只依赖 `device::DeviceId`、`std::error`、`tensor::TensorView`，不回引 pipeline 装配细节（`src/contract.rs:10-15`、`src/contract.rs:27-41`）。
- `graph` 依赖 `contract` 的 `ExecutableKernel/ExecutionContext` 中立句柄，不直接依赖 `Dispatcher`（`src/graph.rs:10-13`）。
- `Communicator` 只吃擦除 `TensorView`，类型化通道未预埋（`src/contract.rs:50-58`）。
- 反向依赖风险点：`pipeline` 装配桥把 reference 内核挂进 `Dispatcher`（`src/pipeline.rs:42-44`），属上层向下层装配，方向合法。

### 2.3 依赖倒置点清单（trait 抽象）

| 抽象 | 作用 | 锚点 |
|---|---|---|
| `Layer` / `Module` / `Forward<B,E>` | 模型层擦除前向与单态前向双轨 | `src/nn/contract.rs`、`src/prof/module.rs:18-84` |
| `Backend` / `BackendTensor` / `TypedTensor` | 后端缓冲与张量类型锚点 | `src/tensor.rs:156-235` |
| `KernelRegistry` / `Kernel` / `Operator` / `OpKey` | 选核与算子契约 | `src/contract.rs:88-160` |
| `FrameworkAdapter`（`Framework`） | 厂商栈句柄/能力/归属 | `src/device/framework.rs:101-121` |
| `Communicator` | 集合通信与 P2P | `src/contract.rs:58-77` |
| `CheckpointIo` | 检查点读写适配 | `src/train/checkpoint.rs:39-43` |
| `TilePrimitiveKernel` | tile 原语内核注册点 | `src/tile/primitives.rs:32-35` |
| `Source/Reader/Loader` | 权重字节来源适配 | `src/weight/source.rs:19-77` |
| `DeviceProbe` / `NativeDriver` / `FirmwareReport` | 设备探测 / 驱动 / 固件上报端口 | `src/device/hardware.rs:33-43`、`src/device/driver.rs:14-22`、`src/device/firmware.rs:37-45` |

### 2.4 架构权衡与风险（基于源码事实）

- **擦除态贯穿 vs 类型安全**：跨层只传 `TensorView`（`storage + shape + strides + dtype + device`，`src/tensor.rs:17-26`），元素类型在装配桥边界才下钻到 `f32/f64`（`src/reference.rs:1443-1447`）。换来上层不按后端单态装箱；代价是 dtype 合法性只能在运行期匹配，窄化类型在桥位被显式拒绝。
- **配置档案 vs 代码枚举**：厂商/栈/ISA 名开放字符串，事实落在 TOML（`src/device/device.rs:79-91`、`src/device/framework.rs:24-53`）；代码只保留编译期 feature 门控这一条结构轴（`src/device/framework.rs:225-235`）。
- **骨架占位边界**：设备句柄、设备分配、原生上下文均返回零值占位（`src/device/framework.rs:166-179`、`src/storage.rs:176-181`），当前可执行计算只发生在主机 CPU 参考路径。

---

## 三、模块职责盘点（逐层内聚、耦合与问题）

### 3.1 基座层

**`std::shape`**：`Shape` 与 `Strides` 均以 `Vec<usize>` 堆存维度/步长（`src/std/shape.rs:12-19`、`src/std/shape.rs:158-166`）；`numel_checked` 走乘法溢出受控（`src/std/shape.rs:46-51`）；布局枚举 `RowMajor/ColMajor/Blocked`（`src/std/shape.rs:130`）。
- 问题点：每次 `Shape::new` 都 `to_vec()`（`src/std/shape.rs:17-19`），视图 reshape/slice 再拷贝 dims/strides（`src/tensor.rs:103-149`）。秩通常 ≤4，堆分配频次在算子热路径上被放大（详见 §8）。

**`std::scalar`**：能力分层 trait 栈 `Numeric → Arithmetic → Comparable → Float`（`src/std/scalar.rs:42-66`、`src/std/scalar.rs:66-108`）；`erf` 共用 A&S 7.1.26 近似（`src/std/scalar.rs:106-124`，注释声称 `|误差| < 1.5e-7`）；blanket 到 `f32/f64`（`src/std/scalar.rs:157-175`）。
- 问题点：窄化浮点（f16/bf16/fp8）与子字节量化没有可逐元素持有的原生标量，只能在 codec 层块级往返（`src/std/scalar.rs:13` 注释）。

**`dtype`**：27 个 `DType` 变体（6 浮点 + 8 整型 + 1 Bool + 12 量化，全集见 `DType::ALL`，`src/dtype/dtype.rs:46-74`；枚举定义 `src/dtype/dtype.rs:9-42`）；`scalar_bytes` 对量化变体回 codec 查询，未知返回 0（`src/dtype/dtype.rs:93-104`）；`byte_len` 对量化按块向上取整（`src/dtype/dtype.rs:196-204`）；`decode_host_f64` 覆盖原生精度（含 F16/BF16/FP8，`src/dtype/dtype.rs:225-228`），`width == 0`（子字节量化）直接 `UnsupportedDtype`（`src/dtype/dtype.rs:208-212`、`src/dtype/dtype.rs:238`）。

**`storage`**：三态归属 `Owned{Vec<u8>} / Slice{Arc<dyn MemoryBlock>, offset, len} / Foreign{opaque}`（`src/storage.rs:120-131`）；`MemoryBlock` trait 抽象 mmap/外部块（`src/storage.rs:31-37`）；`MmapBlock` 只读私有映射，Drop 时 `munmap`（`src/storage.rs:41-117`）。
- 问题点：`Storage::alloc` 在 CPU 侧用 `vec![0u8; byte_len]` 零初始化（`src/storage.rs:167`），入参 `align` 仅登记、未参与分配对齐（`Vec<u8>` 对齐恒为 1，`src/storage.rs:167-174`）；`from_host`/`from_block` 对齐固定记 1（`src/storage.rs:188-197`、`src/storage.rs:199-225`）；`Foreign` 句柄恒为 0 占位（`src/storage.rs:176-181`）。

**`tensor`**：不可变视图，`Arc<Storage>` 共享，`view/slice` 只改元数据不复制字节（`src/tensor.rs:103-127`、`src/tensor.rs:130-155`）；`TensorView::new` 用 `byte_len / scalar_bytes().max(1)` 估算存储可容纳元素数，量化类型按 1B 下限估算（`src/tensor.rs:29-46`，注释明示该口径为估算）。

### 3.2 设备层

**`device::DeviceId`**：`kind: DeviceKind` + `Vendor(Box<str>)` + `index: u32`；`parse` 支持 `cpu` / `cpu:<vendor>:<index>` / `<kind>:<vendor>:<index>`（`src/device/device.rs:79-129`）。
**`registry`**：`DeviceEntry` 身份轴（kind/vendor/model）、软件轴（frameworks/optimal_framework）、画像轴（arch/dtypes/isas/accelerator/容量/算力）正交（`src/device/registry.rs:42-72`）；装配期 `validate` 校验身份唯一、最优值落在支持清单内（`src/device/registry.rs:178-209`）；overlay 按键整条覆盖合并（`src/device/registry.rs:212-236`）。
**`framework`**：`Capability` 静态画像（fp16/bf16/fp8/int8/tensor_core/shared_mem/max_threads，`src/device/framework.rs:46-71`）；`entry_capability` 由档案 dtypes/accelerator 派生（`src/device/framework.rs:207-219`）；`compiled` 只认六条 feature（`src/device/framework.rs:225-235`）；`native_handle` 返回零句柄占位（`src/device/framework.rs:166-179`）。
**`driver / firmware / hardware`**：`NativeDriver`（supports/open/handle）、`FirmwareReport`（info/health/measure_capability）、`DeviceProbe`（probe 枚举设备）三条端口；CPU 参考实现 `CpuDriver` / `CpuFirmware` / `CpuProbe` 不触 OS 设备枚举（`src/device/driver.rs:27-38`、`src/device/firmware.rs:50-63`、`src/device/hardware.rs:38-45`）。
- 问题点：能力为目录静态画像；`Capability.shared_mem_bytes/max_threads` 字段已定义但档案派生路径未填充（`src/device/framework.rs:207-219`）；真实 OS/驱动枚举（CUDA 序号、Metal 设备、Level-Zero 枚举）源码未明确体现（`src/device/hardware.rs:1-5` 注释）。

### 3.3 调度/选核层

**`Dispatcher`**：精确键表 `exact` + 按名表 `named` + 族回退表 `fallback`（`src/registry.rs:86-91`）；`select` 先取精确候选有序表，空则回落族回退（`src/registry.rs:145-163`、`src/registry.rs:184-190`）；`kind_candidates` 从算子配置取策略链，无配置时默认 `Reference`（`src/registry.rs:166-183`）；`ordered` 拷贝候选 Vec 后按策略链位次 + `autotune_cost` 排序（`src/registry.rs:445-456`）。配置反查经 `kind_index: HashMap<OpKind,String>` + `op_configs: HashMap<String,OperatorConfig>`，为 O(1) 查表（`src/registry.rs:89-91`、`src/registry.rs:194-198`）。
**`Context`**：设备/框架/适配/`Arc<RwLock<StreamQueue>>`/`Arc<RwLock<MemoryPool>>`/结果表（`src/context.rs:101-105`）；`StreamQueue` 以 `round % len` 轮询当前流（`src/context.rs:21-39`）；`MemoryPool` 分尺寸类自由槽（`src/context.rs:46-91`）。

### 3.4 参考实现层

- `HostScalar` trait 只 blanket 到 `f32/f64`（`src/reference.rs:32-60`、`src/reference.rs:61-77`）；`Slice<E>` 为行主序物化向量（`src/reference.rs:94-103`）。
- 参考内核清单 14 族：Matmul/Add/Sub/Mul/Scale/Sqrt/Recip/Maximum/Silu/RmsNorm/LayerNorm/Softmax/Gelu/Embedding，全部以 `DType::F32` 登记 OpKey（`src/reference.rs:1469-1487`）。
- 其余已登记 `OpKind`（Gemv/Attention/RoPE/Gate/RouteTopK/Quantize/Dequantize/AllReduce/AllGather/ReduceScatter/Broadcast/Custom，`src/prof/operator.rs:17-48`）**无参考回退内核**；源码未明确体现其主机 oracle 实现。

### 3.5 图与流水层

- `Graph` 节点持 `OpDef + inputs: Vec<Edge> + outputs`（`src/graph.rs:29-35`）；`topo_order` 直接按构造编号返回，环校验留给 Pass（`src/graph.rs:85-87`，注释明示骨架）。
- `PassPipeline` 顺序执行 Pass（`src/graph.rs:118-143`）；当前内置 Pass 仅 `DeadBranchElimination` 反向可达性剪枝（`src/graph.rs:237-265`）；融合/布局提升/常量折叠/内存规划在 README 列为方向，源码未明确体现实现。
- `VMExecutor` 寄存器帧 `Vec<Option<TensorView>>`，Call 取输入副本、写输出槽（`src/graph.rs:313-316`、`src/graph.rs:336-356`）；`Executable` 装配器供测试回路绑定已选内核，Graph→Executable lowering 属 P2（`src/graph.rs:295-301` 注释）。
- `DevicePipeline::forward` 每阶段新建 `VMExecutor`，`Executable` 未跨步缓存（`src/pipeline.rs:112-115`，注释明示骨架期每次构造执行器）；流水并行时非末阶段逐张量 `comm.send`（`src/pipeline.rs:117-124`）。

### 3.6 模型/参数层

- `Linear`：先 matmul 再可选 bias add，两步独立派发（`src/nn/layers.rs:24-115`）；`Embedding` 查表（`src/nn/layers.rs:120-148`）；`RmsNorm/LayerNorm` 持有 `eps: f32` 字段并写入属性表，但前向未把 `eps` 传入内核（`src/nn/layers.rs:183-235`、`src/nn/layers.rs:257-301`）；`GatedMlp` 依次 gate/up/silu/mul/down（`src/nn/layers.rs:402-440`）；`Sequential` 逐层克隆输入视图（`src/nn/layers.rs:464-504`）；`Residual` 残差加（`src/nn/layers.rs:535-577`）。
- `Parameter`：值 + `requires_grad` + grad 槽（`src/prof/parameter.rs:10-33`）；`ParameterSet` 为 `Vec<Parameter>`，按名 `find` 线性查找（`src/prof/parameter.rs:85-111`）。
- `Module::load` 回填：形状不符返回 `ShapeMismatch` 错误；形状一致时 `set_tensor(t.clone())` 回填权重数据并清旧梯度（`src/prof/module.rs:55-70`）。

### 3.7 训练层

- `GradGraph`：节点按前向记录顺序排列，逆序即反向拓扑序（`src/train/autodiff.rs:37-42`）；`record/record_leaf/set_root` 登记（`src/train/autodiff.rs:48-78`）；`backward` 从根梯度逆序传播（`src/train/autodiff.rs:86-134`）。
- `Optimizer` 契约经注册表派发逐元素更新（`src/train/optimizer.rs:33-46`）；`Sgd` 含动量/dampening/nesterov/耦合权重衰减（`src/train/optimizer.rs:77-195`）；`AdamW` 解耦权重衰减、一阶/二阶矩、偏差校正、AMSGrad（`src/train/optimizer.rs:200-388`）；`OptimizerSnapshot` 仅快照 AdamW 状态（`src/train/optimizer.rs:396-409`）。
- `Checkpoint` 持参数视图映射 + 优化器快照 + 元数据；`CheckpointIo` 为 trait 适配点，无内置落盘实现（`src/train/checkpoint.rs:11-43`）。

### 3.8 引擎层

- `Scheduler`：waiting/running/finished 三队列；策略 Fcfs/Priority/CacheAwareLongestPrefix（`src/engine/scheduler.rs:13-38`）；每步 drain running 判定完成、对 waiting 排序后按 `max_batch` + `token_budget` + KV 可用数准入（`src/engine/scheduler.rs:83-149`）；`get_mut` 在 running 与 waiting 两次线性查找（`src/engine/scheduler.rs:75-80`）。
- `PagedKvManager`：空闲块 `VecDeque` + `refcount: HashMap` + 每请求 `{table, filled}`（`src/engine/paged_kv.rs:39-58`）；`alloc` 按 `filled+tokens` 向上取整块数（`src/engine/paged_kv.rs:78-99`）；`fork` 块表共享、引用计数 +1（`src/engine/paged_kv.rs:102-113`）；`free` 计数归零归还（`src/engine/paged_kv.rs:116-127`）；`slot_map` 每 token 生成 `(block, off)` 对（`src/engine/paged_kv.rs:130-146`）。
- `Sampler`：贪心 argmax 与 top-p 核采样；xorshift64 确定性 RNG（`src/engine/sampler.rs:75-79`）；温度退化阈值 `TEMP_EPS=1e-5`（`src/engine/sampler.rs:13`）；缩放→softmax→top-k→top-p→重归一化→抽取（`src/engine/sampler.rs:88-131`）。
- `Engine`：装配 scheduler/kv/pipeline/sampler/tokenizer/weights；`step` 调度→prefill 分配 KV→前向边界占位→逐请求采样回填→回收（`src/engine/mod.rs:33-42`、`src/engine/mod.rs:142-178`）；`estimate_blocks` 以固定 1GB 可用字节估算块数（`src/engine/mod.rs:100-122`，注释明示骨架占位）。

### 3.9 权重/格式层

- `WeightBag`：`HashMap<String, WeightEntry>` + 元数据 + 格式族（`src/weight/mod.rs:381-385`）；`slice_shard` 沿维度切分片视图，注释声明零拷贝（`src/weight/mod.rs:472-502`，底层走 `TensorView::slice`，`src/tensor.rs:130-155`）；`Metrics` 现算条目/参数/工件字节/FP16 参考体积/无损标志，不缓存派生值（`src/weight/mod.rs:427-444`）。
- 格式族 `L2m/SafeTensors/Gguf/Torch/Numpy`，档位 `Native/ImportReady/Reserved`（`src/weight/mod.rs:24-42`、`src/format/mod.rs:15-20`）；魔数 + 扩展名双路探测（`src/weight/mod.rs:135-177`）。
- `Source/Reader/Loader`：`SourceSlice` 借用路径可省一次 `Vec<u8>` 拷贝（`src/weight/source.rs:19-34`）；`SourceOwned` 持有 Vec（`src/weight/source.rs:36-46`）。

### 3.10 中立基础设施

- `comm`：`ReduceOp` Sum/Mean/Max/Min；`Communicator` 全归约/全收集/归约散列/广播/P2P/屏障（`src/contract.rs:50-77`）；真实后端接 NCCL/HCCL/XCCL/MPI 属注释方向，源码未明确体现实现。
- `tile`：`RouterConfig`/`TilePrimitive`（枚举）/`RoutingResult` 数据结构 + `TilePrimitiveKernel` trait（`src/tile/primitives.rs:13-39`）；无内置内核。

---

## 四、配置与选型体系

### 4.1 档案加载与校验

- 档案路径由 `Cargo.toml [package.metadata.paths]` 声明，缺段回退内置约定 `.cargo/device/device.toml` / `operators.toml`（`src/meta.rs:53-102`）；档案装载链路 `ProfileConfig::load_device_file`（`src/profile.rs:778`）。
- `ProfileConfig::resolve` 依次跑设备/算子/并行/精度等子配置校验（`src/profile.rs:758`）；算子档案装配期校验签名 dtype 属于 `dtypes`、容差 dtype 属于集合、fallback 链存在且无环（`src/profile.rs:553-583`）。
- 精度子配置校验：`compute` 必须浮点、`storage` 不得 Bool、`kv_cache` 必须浮点/FP8（`src/profile.rs:114-128`）。

### 4.2 选核契约两条路径

- **族路径（`select`）**：按 `OpKey{kind, device, dtype, layout}` 取精确候选，策略链排序；精确表空则回落族回退（`src/registry.rs:145-155`、`src/registry.rs:166-190`）。
- **按名路径（`select_name`）**：先应用配置偏好（设备/精度/布局/策略链），候选按策略档 + 代价排序，再走按名回退与配置 fallback 链（`src/registry.rs:202-285`）。
- 资格/能力谓词（`KernelEligibility` 过滤）只在按名路径参与；族路径候选未做 capability 过滤——源码核对：`kind_candidates` 仅构造 `OpKey` 并查精确表（`src/registry.rs:174-190`），未调用能力谓词；按名路径经 `eligible_named` 过滤（定义 `src/registry.rs:344-360`，调用点 `src/registry.rs:266`）。

### 4.3 配置字段消费现状

算子策略结构 `KernelPolicy` 登记 `strategy/tile_m/tile_n/tile_k/threads/isa`（`src/strategy.rs:95-111`）；算子档案 matmul 段登记 `tile_m/n/k=32`、`threads=0`、`isa="auto"`、策略链 `reference→blas→vendor`（`.cargo/device/operators.toml` `[[operator]] name="matmul"`）。
- 源码核对：参考内核装配只按 kind/device/dtype/layout 登记 OpKey（`src/reference.rs:1421-1427`、`src/reference.rs:1469-1487`），**未读取 tile/threads/isa 字段**；`ordered` 排序键为策略链位次与 `autotune_cost`（`src/registry.rs:445-456`）。这些分块/线程/ISA 提示当前是档案声明，源码未明确体现被内核消费。

### 4.4 选型权衡

- 配置驱动换来了新增厂商/栈不改代码（档案开放登记，`src/device/registry.rs:10-12` 注释）；代价是选型事实分散在代码 trait 与 TOML 两处，且策略字段与内核实现之间尚未闭环。

---

## 五、错误处理与不变量校验

### 5.1 错误类型族

`FrameError` 覆盖 `Internal/InvalidState/NotFound/ShapeMismatch/UnsupportedDtype/Format/Dispatch/OutOfMemory`（`src/std/error.rs:9-38`）；跨层统一 `Result<T, FrameError>`。

### 5.2 已落地校验锚点（节选）

| 不变量 | 锚点 |
|---|---|
| numel 乘法溢出受控 | `src/std/shape.rs:46-51` |
| 视图元素数不超存储容量 | `src/tensor.rs:29-46` |
| 切片越界/偏移溢出 | `src/tensor.rs:131-145` |
| 存储切片不越界块 | `src/storage.rs:206-214` |
| KV 块字节连乘溢出 | `src/engine/paged_kv.rs:25-35` |
| KV token 数溢出 | `src/engine/paged_kv.rs:80-83` |
| 量化块尺寸两轴核对 | `src/dtype/codec.rs:75-84` |
| 解码字节越界/宽度不符 | `src/reference.rs:126-141`、`src/dtype/codec.rs:137-148` |
| 设备档案身份/最优值/未知键 | `src/device/registry.rs:178-209`、`src/device/registry.rs:102-121` |
| 并行 rank 越界 | `src/profile.rs:171-182` |
| 参数 state dict 形状不符报错 | `src/prof/module.rs:61-65` |

### 5.3 校验缺口（源码事实，不含推测）

- `Foreign` 存储不校验句柄合法性，`opaque=0` 与“空指针”语义未区分（`src/storage.rs:176-181`）。
- `TensorView::new` 对量化类型用 1B 下限估算容量，边界校验偏宽松（`src/tensor.rs:29-46`）。
- 参考桥位对非 f32/f64 输入返回 `UnsupportedDtype`，但 OpKey 以 F32 登记，dtype 不匹配在选核期与执行期的双重拒绝路径源码未做对账测试覆盖（`src/reference.rs:1443-1447`）。

---

## 六、测试与对拍体系

### 6.1 测试入口约定

- 唯一测试入口 `rstest!` 宏，展开为 `#[test]`；仓内禁止裸写 `#[test]`（`src/test.rs:20-28`）。lib 内 355 个用例 + bin 12 个用例。
- 共享夹具：主机 CPU 存储/连续视图/f32 列表/参考注册表（`src/test.rs:59-92`）；夹具一律落主机参考路径，不触设备句柄（`src/test.rs:5-9` 注释）。
- 跨层 harness（基准/属性/模糊/回路/覆盖率）外置到工作区 `testkit`，单向依赖本 crate（`src/test.rs:8-9`）；实测 `testkit` 56 passed / 15 ignored，`xtask` 19 passed。

### 6.2 对拍（compare）机制与覆盖边界

- 流程：结构对账（dtype/形状/连续性/主机可读）先行，再逐元素 `|a−e| ≤ atol + rtol·|e|`（`src/reference.rs:1559-1568`、`src/reference.rs:1576-1621`）。
- 容差按输出精度分级：f64 1e-7、f32 atol1e-5/rtol1.3e-6、f16 rtol1e-3、bf16 rtol1.6e-2、FP8 atol1e-2/rtol5e-2、量化 atol1e-2/rtol1e-3、整型/Bool 逐位精确（`src/profile.rs:320-351`）。注释明示 FP8/量化先按保守宽限放行，实际误差上界留 P2（`src/profile.rs:301` 注释段）。
- **覆盖边界（源码事实）**：
  1. 要求两端 dtype 相同、形状相同、均连续（`src/reference.rs:1576-1589`）；
  2. 元素解码走 `decode_host_f64`，子字节量化类型 `width==0` 直接报错（`src/dtype/dtype.rs:208-212`），即**量化权重/激活产物当前无法进入逐元素对拍**；
  3. NaN 按失配记录（`src/reference.rs:1601-1612`）；
  4. 设备侧不透明存储返回“foreign device storage not comparable on host”（`src/reference.rs:1645-1647`）。

### 6.3 测试缺口

- 参考内核 14 族有夹具覆盖；Attention/RoPE/路由/通信/量化算子无 oracle 也无对拍用例（对照 `src/reference.rs:1469-1487` 与 `src/prof/operator.rs:17-48`）。
- 反传链路用例覆盖 silu/gelu adjoint 与优化器步长（`src/train/optimizer.rs:421-554`）；多路径梯度汇聚已由 Add 内核累加实现（见 §7.3），跨广播梯度归约的边界用例仍以现有夹具为限。

---

## 七、端到端数据流追踪（精度变化 · 内存生命周期 · 调度路径）

### 7.1 权重加载链路

```
格式文件/字节段
  → Source/Reader/Loader 取字节（借用路径零拷贝，持有路径 Vec<u8>）
    → WeightBag{HashMap<String, WeightEntry{tensor: TensorView, quant, shard}>}
      → StorageKind::Slice{Arc<dyn MemoryBlock>} 或 Owned{Vec<u8>}
        → slice_shard 沿维度切视图（只改 strides/offset，不复制字节）
```
- 锚点：`src/weight/source.rs:19-77`、`src/weight/mod.rs:239-253`、`src/weight/mod.rs:472-502`、`src/storage.rs:120-131`、`src/tensor.rs:130-155`。
- mmap 路径：`MmapBlock::open` 映射只读私有段，`Arc` 共享，Drop `munmap`（`src/storage.rs:55-117`）；格式层注释：mmap 零拷贝与单张量懒加载为后续适配点，当前部分路径走主机字节段往返（`src/format/safe_tensors.rs:14` 注释；加载处 `src/format/safe_tensors.rs:198` `data: Vec<u8>`）。

### 7.2 单次前向计算链路（主机参考路径，逐跳）

```
nn Layer::forward_one(ctx, registry, x)
  → pipeline::run_one(ctx, registry, kind, inputs, label)
    → registry.run(kind, ctx, inputs, RowMajor)
      → Dispatcher::kind_candidates 选核 → HostKernel::forward
        → 按首输入 dtype 匹配 F32/F64 → run_typed::<E>
          → read_view::<E>：坐标缓冲复用 + strides 偏移 + E::decode 物化 Vec<E>
            → host 算子（matmul / norm / softmax / activation / embedding…）
          → write_view：逐元素 E::encode 追加 Vec<u8> → Storage::from_host → TensorView
        → 回传首个视图
```
- 锚点：`src/nn/layers.rs:77-93`、`src/pipeline.rs:52-61`、`src/registry.rs:317-330`、`src/reference.rs:1443-1447`、`src/reference.rs:126-141`、`src/reference.rs:147-158`、`src/storage.rs:188-197`、`src/tensor.rs:245-258`（`first_view` 取首输出）。
- **每一跳的精度/拷贝事实**：输入视图先整块解码为 `Vec<E>`（一次物化拷贝），输出再整块编码为新 `Vec<u8>` 并分配新 `Storage`/`Arc<Storage>`（一次编码 + 一次分配）；中间没有原地写回通道。

### 7.3 反向链路

```
前向 record 登记 GradNode{func, inputs: Vec<GradEdge>, saved: Vec<TensorView>, leaf_param}
  → GradGraph::backward(root_grad, params, ctx)
    → 逆序遍历节点；grads{node → slot → Vec<TensorView>} 汇聚
      → accumulate：同一输出的多条上游梯度经 Add 内核逐元素累加（空分支报内部错误）
      → AccumulateGrad 叶子：已有梯度先经 add_views 叠加，再 set_grad(Some(summed))
      → 普通节点：func.apply(grad_out, saved) → 沿入边回流
```
- 锚点：`src/train/autodiff.rs:48-78`、`src/train/autodiff.rs:86-134`、`src/train/autodiff.rs:155-172`、`src/train/autodiff.rs:175-188`。
- 现状：梯度多路径汇聚已闭环为 Add 内核逐元素累加；叶子参数在写回前与已有梯度叠加（`src/train/autodiff.rs:113-119`）。

### 7.4 推理服务链路

```
Engine::submit(prompt, sampling)
  → tokenizer.encode → Request{prompt, output, state, prefix_match_len, priority, sampling}
    → Scheduler::submit 入 waiting
每步 Engine::step
  → scheduler.schedule(kv)：running 续算 decode / waiting 按策略 + 预算准入 prefill
    → prefill 请求 kv.alloc(prompt.len())
      → 前向执行边界（源码占位：logits 由 pipeline 产出的内核边界注释）
        → sampler.sample(logits)：read_logits → 温度/softmax/截断/重归一化 → token
          → req.append_token；结束请求 kv.free
```
- 锚点：`src/engine/mod.rs:125-132`、`src/engine/scheduler.rs:83-149`、`src/engine/paged_kv.rs:78-99`、`src/engine/mod.rs:142-178`、`src/engine/sampler.rs:88-131`、`src/engine/request.rs:56-58`。
- 源码未明确体现：pipeline 真实产出 logits、KV 块与张量的物理写入、采样结果回填请求输出串的完整闭环；`Engine::step` 内前向段为占位（`src/engine/mod.rs:150-160` 注释）。

### 7.5 精度变化节点表（前向主机路径）

| 节点 | 输入精度 | 计算精度 | 输出精度 | 锚点 |
|---|---|---|---|---|
| 视图解码 | 存储 dtype（F32/F64 可读） | `E=f32/f64` | `Vec<E>` | `src/reference.rs:126-141` |
| 逐元素/二元/一元 | `E` | `E` | `Vec<E>` | `src/reference.rs:197-224` |
| matmul 累加 | `E` | `E`（同精度累加，无加宽） | `Vec<E>` | `src/reference.rs:180-193` |
| 归一化 | `E` | `E` 累加均值/方差 | `Vec<E>` | `src/reference.rs:295-342` |
| softmax | `E` | `E` 累加 exp/sum | `Vec<E>` | `src/reference.rs:357-375` |
| 输出编码 | `E` | — | `E::HOST_DTYPE` 字节 | `src/reference.rs:147-158` |
| 采样读 logits | F32 直读；F64 截为 f32 | f32 | f32 概率 | `src/engine/sampler.rs:134-162` |
| 量化打包 | f32 块内 | f32 搜索/尺度 | f16 尺度 + 低位码 | `src/dtype/codec.rs:349-414` |
| 量化解包 | 块字节 | f32 块内乘法 | f32 输出 | `src/dtype/codec.rs:110-132` |

### 7.6 内存生命周期表（前向单跳）

| 阶段 | 分配 | 拷贝 | 归属/释放 |
|---|---|---|---|
| 输入视图 | 复用已有 `Arc<Storage>` | 视图克隆（Arc 引用） | 上游持有 |
| `read_view` | `Vec<E>`（`with_capacity(numel)`） | 逐元素解码写新 Vec；坐标缓冲单次复用 | 函数内，出作用域释放 |
| 算子中间量 | `Vec<E>` 输出 / 逐行临时 Vec | 元素运算 | 函数内 |
| `write_view` | `Vec<u8>`（`with_capacity`）+ 新 `Storage::from_host` | 逐元素编码追加 | 新 `Arc<Storage>` 归输出视图 |
| 优化器每步 | 每个中间结果经 `run_one` 新建视图；标量视图每次新建 4B Vec | 见 §10.3 | 旧视图出作用域释放 |
| KV 块 | 仅块 id 池与 refcount，无物理缓冲登记 | — | `free` 计数归零归还 |
- 锚点：`src/reference.rs:135`、`src/reference.rs:152`、`src/storage.rs:188-197`、`src/train/optimizer.rs:48-60`、`src/engine/paged_kv.rs:78-127`。

---

## 八、性能架构深度审计

### 8.1 计算调度体系

**8.1.1 并行现状（源码核对）**

- 主机参考路径为**全串行同步纯函数**：`reference` 内无线程、无 rayon、无通道、无并行归约；每个内核在 `forward` 内一次性返回 `Vec<TensorView>`（`src/reference.rs:1438-1448`、`src/reference.rs:1414-1431`）。
- `StreamQueue` 以 `round % streams.len()` 轮询当前流，但参考内核提交不绑定具体流句柄，无队列、无事件、无同步点实体（`src/context.rs:21-39`）。
- VM 指令按 `Executable` 指令序逐条执行，无指令级并行、无异步提交接口（`src/graph.rs:331-386`）。
- 引擎层连续批：running 续算 decode、waiting 按策略与预算准入 prefill（`src/engine/scheduler.rs:83-149`）；批内请求前向在骨架期为单段占位（`src/engine/mod.rs:150-160`）。
- 优化器逐参数串行循环，单参数内多次派发算子（`src/train/optimizer.rs:262-376`）。
- **负载均衡**：源码未明确体现。无 batch 分组、无张量并行切分后的工作分配；`Communicator` 为中立 trait（`src/contract.rs:58-77`）。

**8.1.2 调度链路事实**

- 选核每次 `run` 都走 `kind_candidates → ordered` 解析与排序（`src/registry.rs:151-155`、`src/registry.rs:317-330`）；结果不按 `OpKey` 缓存。
- 流水并行：非末阶段逐张量 `comm.send`，无批量传输聚合（`src/pipeline.rs:117-124`）。

### 8.2 算子设计盘点（逐族：实现方式 · 循环结构 · 向量化程度）

| 算子族 | 实现方式 | 循环/算法 | 向量化/展开 | 锚点 |
|---|---|---|---|---|
| Matmul | 主机三元循环，`E` 同精度累加 | 循环序 `i-p-j`；`a[i,p]` 常驻标量，`b[p,j]` 沿行连续跨步；`acc = Σ a·b` | 无 tile、无 SIMD、无展开 | `src/reference.rs:171-194` |
| Gemv | OpKind 已登记，**无参考内核** | — | — | `src/prof/operator.rs:18`；对照登记清单 `src/reference.rs:1469-1487` |
| 二元 Add/Sub/Mul/Maximum/Scale | 逐元素 zip，物化输入后按坐标取值 | 每元素一次 `unroll_into` 坐标求解 | 无 SIMD | `src/reference.rs:197-216` |
| 一元 Sqrt/Recip/Silu/Gelu | `iter().map().collect()` | 单遍逐元素 | 无 SIMD | `src/reference.rs:219-224`、`src/reference.rs:259-277`、`src/reference.rs:380-404` |
| RmsNorm | 行内均值平方一遍 + 归一化一遍 | 每 row 遍历 chunk 两次；`mean_sq` 同精度累加 | 无 SIMD | `src/reference.rs:279-307` |
| LayerNorm | 三遍：求 mean → 求 var → 写输出 | 两 pass 方差；`diff·diff` 同精度累加 | 无 SIMD、非 Welford | `src/reference.rs:310-345` |
| Softmax | 三遍：求行 max → 算 exps+sum → 写概率 | 逐行独立；exps 直接写入输出缓冲，无独立逐行 Vec | 无 SIMD | `src/reference.rs:348-377` |
| Embedding | ids 行号查表 | 逐 id 拷贝一行权重 | 无 SIMD | `src/reference.rs:406-426` |
| ReduceTo | 沿指定维度归约 | 目标形状遍历 + 源坐标映射 | 无 SIMD | `src/reference.rs:427-455` |
| 反传族 | matmul_grad_a/b、softmax_grad、rms/layer_norm_grad、embedding_grad | 每个 adjoint 物化 `grad_out/x/w` 三路视图后再算 | 无 SIMD | `src/reference.rs:456-614`；typed 下钻 `src/reference.rs:750-1380` |
| 量化打包/解包 | codec 块级算法 | K-quant 分段最小二乘 / 5 轮坐标下降；解包块内逐元素乘加 | 无 SIMD、无循环展开 | `src/dtype/codec.rs:523-598`、`src/dtype/codec.rs:600-666`、`src/dtype/codec.rs:110-132` |

**8.2.1 matmul 内循环逐指令拆解**（`src/reference.rs:182-191`）

1. `for i in 0..m`：遍历输出行；
2. 取 `a_row = &a.elems[i*k..(i+1)*k]`、`out_row = &mut out[i*n..(i+1)*n]` 两个行切片；
3. `for p in 0..k`：`ap = a_row[p]`（寄存器标量），`b_row = &b.elems[p*n..(p+1)*n]`；
4. 内层 `for (o, &bp) in out_row.iter_mut().zip(b_row.iter())`：`*o = *o + ap * bp`；
5. 累加器在 `E`（f32/f64）内，无加宽；`b` 沿行连续访问，无列 gather，但仍无分块、无向量原语。

**8.2.2 设计权衡（记录牺牲与所得）**

- 参考内核用纯 scalar Rust + 物化 `Vec<E>` 换取 oracle 可读性、跨平台可测、与对拍口径一致；牺牲缓存局部性、向量吞吐与带宽利用率。
- 擦除态 `TensorView` 贯穿换取层间统一装配；代价是每个算子入口必须走坐标→偏移→解码的物化路径（`src/reference.rs:126-141`）。
- 算法选型上归一化取两/三遍朴素实现，换取值域清晰；牺牲一遍式 Welford 数值稳定性与遍历次数（详见 §9.5）。

### 8.3 性能瓶颈识别（按预估热点排序，基于源码复杂度与分配事实）

| 编号 | 热点路径 | 代价来源（锚点） | 复杂度/重复度 |
|---|---|---|---|
| P-H1 | 参考 matmul | i-p-j 循环；无分块无 SIMD；累加器同精度 | O(M·N·K)，内层标量乘加（`src/reference.rs:182-193`） |
| P-H2 | 每跳双物化 | 每个算子入口 `read_view` 新建 `Vec<E>` 解码，出口 `write_view` 新建 `Vec<u8>` 并分配新 `Storage`/`Arc` | 逐算子一次解码拷贝 + 一次编码拷贝 + 一次堆分配（`src/reference.rs:126-158`、`src/storage.rs:188-197`） |
| P-H3 | 解码坐标/偏移 | `read_view` 坐标缓冲单次复用，但每元素仍走 `strides.offset_checked` + `E::decode`；`dims` 每次 `to_vec` | O(numel) 次偏移计算与解码调用（`src/reference.rs:131-141`、`src/std/shape.rs:17-19`） |
| P-H4 | 优化器步 | 单参数 g²/两次缩放/两次加/两次校正缩放/可选 vmax/sqrt/加/recip/mul/衰减/末加，多次 `run_one`，每次双物化 | 参数量 × 多跳（`src/train/optimizer.rs:286-376`） |
| P-H5 | 逐行/逐视图临时向量 | 归一化与反传在 typed 路径物化 `xhat/gxhat` 等中间切片 | O(rows) 次小 Vec（`src/reference.rs:525-593`） |
| P-H6 | 选核重复排序 | `ordered` 每次拷贝候选 Vec 并排序；配置反查已为 HashMap | 每次 `run` 一次候选排序（`src/registry.rs:445-456`、`src/registry.rs:194-198`） |
| P-H7 | 元数据堆分配 | `Shape/Strides` 每次 `to_vec`；视图 `view/slice` 再拷贝 dims/strides | 逐视图（`src/std/shape.rs:17-19`、`src/tensor.rs:103-149`） |
| P-H8 | 调度器重建 | 每步 waiting 排序后重建 Vec；`get_mut` 双列表线性扫描 | 每步 O(waiting·log waiting) + O(running+waiting)（`src/engine/scheduler.rs:75-80`、`src/engine/scheduler.rs:83-105`） |
| P-H9 | 采样截断 | top-k 已用 `select_nth_unstable_by` 部分选择；top-p 仍对幸存集全量排序 | top-k O(n·k) 部分选择；top-p O(m log m)（`src/engine/sampler.rs:194-206`、`src/engine/sampler.rs:208-223`） |
| P-H10 | 分配零初始化 | `Storage::alloc` CPU 侧 `vec![0u8; len]`；内存池未接入分配路径 | 每次分配一次零写（`src/storage.rs:167`、`src/context.rs:53-74`） |

### 8.4 硬件适配设计

- **ISA 轴**：`IsaPreference` 枚举登记 `Auto/Neon/Avx2/Avx512/Sse/Vendor`（`src/device/device.rs:35-45`）；算子策略可挂 `isa` 字段（`src/strategy.rs:103`）。源码核对：**无 `target_feature`、无 ISA 分路径函数、无运行时探测**；参考内核为纯 scalar Rust。
- **编译期 feature**：六条原生栈 feature 为空门控位；`compiled` 仅按 `cfg!` 判定（`src/device/framework.rs:225-235`、`Cargo.toml:29-37`）。
- **能力画像**：`Capability` 字段由档案 dtypes/accelerator 静态派生（`src/device/framework.rs:207-219`）；探测端口 `DeviceProbe` 在位，CPU 参考实现不触 OS 枚举，真机 ISA/显存/算力运行时回写源码未明确体现（`src/device/hardware.rs:33-45`、`src/device/firmware.rs:45`）。
- **扩展点**：`Framework`/`Backend` trait 预留句柄/能力/归属接口（`src/device/framework.rs:101-121`、`src/tensor.rs:156-235`）；设备侧执行、FFI、设备分配当前为占位（`src/storage.rs:176-181`、`src/device/framework.rs:166-179`）。
- **权衡**：骨架期不绑定任何栈，换取后端可插拔；代价是当前不存在任何硬件加速路径，ISA/能力字段为档案事实而非已验证能力。

### 8.5 性能权衡点汇总

| 设计选择 | 牺牲 | 换来 | 源码锚点 |
|---|---|---|---|
| 物化 `Vec<E>` 输入输出 | 带宽与分配次数 | oracle 正确性、对拍可读、视图不感知元素类型 | `src/reference.rs:126-158` |
| 擦除态 `TensorView` 贯穿 | 桥位 dtype 匹配 + 解码开销 | 层间统一、后端可替换 | `src/reference.rs:1443-1447` |
| 策略链运行期排序择优 | 每次选核排序 | 配置可改、回退链可声明 | `src/registry.rs:445-456` |
| 纯 scalar 参考内核 | 向量吞吐 | 可移植、可测、无 SIMD 栈耦合 | `src/reference.rs:1414-1431` |
| 权重切片零拷贝视图 | 块归属依赖源块存活 | 分片不复制字节 | `src/weight/mod.rs:472-502` |

---

## 九、量化与精度体系审计

### 9.1 全链路精度设计

- **精度族**：原生浮点 F32/F64/F16/BF16/F8E4M3/F8E5M2；整型 I8/I16/I32/I64/U8/U16/U32/U64；Bool；量化 12 变体，合计 27 个 `DType`（`src/dtype/dtype.rs:9-42`、`src/dtype/dtype.rs:46-74`）。
- **配置三分离**：`compute / storage / kv_cache` 三个独立 dtype 槽，装配期校验 compute 必浮点、storage 非 Bool、kv_cache 浮点或 FP8（`src/profile.rs:98-128`）。
- **计算精度落地现状**：参考桥只匹配 F32/F64，其余 dtype 在执行位返回 `UnsupportedDtype`（`src/reference.rs:1443-1447`）；F16/BF16/FP8/量化**没有可执行计算路径**。
- **量化注册**：12 个 codec 在 `CODECS` 表登记，元信息含 `weight_bits/scalar_bytes/block_len/block_bytes`（`src/dtype/codec.rs:49-72`、`src/dtype/codec.rs:1088` 附近注册表）。

### 9.2 量化编解码逐指令拆解

#### 9.2.1 对称量化（Q4_0/Q5_0/Q8_0 族）

1. 块内扫描：`max_abs(v)` = `max(|min|, |max|)`（`src/dtype/codec.rs:86-89`）；
2. 尺度：`d = max_abs / range`（`src/dtype/codec.rs:352`）；`inv = safe_inv(d)`，`d==0` 时 `inv=0`（`src/dtype/codec.rs:184-194`）；
3. 编码：`code = nearest_int(v * inv)`，`nearest_int` = `(value).round() as i32`，Rust `f32::round` 半值远离零（`src/dtype/codec.rs:179-181`）；无符号码域经 `clamp_code` 回卷（`src/dtype/codec.rs:174-176`）；
4. 尺度落盘：`f32 → f16` RNE 截断写入块头（`src/dtype/codec.rs:99-103`；`src/dtype/float.rs:40-71`）；
5. 解包：f16 尺度先回 f32，逐元素 `w = d · unpack(code)`（`src/dtype/codec.rs:110-132`、`src/dtype/codec.rs:276-320`）。

#### 9.2.2 仿射 legacy（Q4_1/Q5_1/Q8_1）

- `d = (max − min) / range`；`m = min`；`d==0` 时 inv=0、码全 0、重建值恒为 `min`（`src/dtype/codec.rs:386-414`）；重建 `w = m + d · code`。

#### 9.2.3 K-quant 打包

- `make_qkx2_quants`：步长 32 分段；初块用 min/abs 初量化；每段以最小二乘解 `scale/min`（`Σxy/Σxx` 形式，`denom > 0` 保护）；全程 f32（`src/dtype/codec.rs:523-598`）。
- `make_q3_quants`：5 轮坐标下降调整候选尺度与最小码（`src/dtype/codec.rs:600-666`）。
- 块内权重位宽、scale/min 类型由 codec meta 描述（`src/dtype/codec.rs:49-56`）。

#### 9.2.4 打包侧误差源（逐条对应）

| 误差源 | 机制 | 锚点 |
|---|---|---|
| 尺度 f16 截断 | 块尺度 f32 落 f16，解包再回 f32 | `src/dtype/codec.rs:99-103`、`src/dtype/float.rs:40-71` |
| 最近整数舍入 | 无随机舍入、无 dithering | `src/dtype/codec.rs:179-181` |
| 对称尺度 outlier 敏感 | 尺度由 `max_abs` 单点决定；无 clip、无均值绝对尺度 | `src/dtype/codec.rs:86-89` |
| 分段残差 | 最小二乘仅段内最优，跨段不共享尺度 | `src/dtype/codec.rs:568-597` |
| 坐标下降非全局最优 | 5 轮局部调整 | `src/dtype/codec.rs:633-657` |
| NaN/Inf 特判缺失 | 打包入口未清洗非有限值；`round` 对 NaN 行为未在代码内显式定义 | `src/dtype/codec.rs:179-181`；**源码未明确体现 NaN/Inf 处理** |

### 9.3 误差控制机制

- **零尺度保护**：`safe_inv` 对 0 尺度返回 0，避免除零（`src/dtype/codec.rs:184-194`）。
- **码域回卷**：`clamp_code` 把越界无符号码压回合法区间（`src/dtype/codec.rs:174-176`）。
- **归一化 eps**：主机内核函数签名已带 `eps: E` 形参（`src/reference.rs:282`、`src/reference.rs:313`、`src/reference.rs:529`、`src/reference.rs:569`）；但装配桥在三处把 `eps` 硬编码为 `E::from_f64(1e-5)`（`src/reference.rs:1090`、`src/reference.rs:1137`、`src/reference.rs:1236`）；nn 层持有 `eps` 字段且写入属性表，前向未传入（`src/nn/layers.rs:187-235`、`src/nn/layers.rs:257-301`）。
- **对拍容差分级**：f64 1e-7；f32 atol1e-5/rtol1.3e-6；f16 rtol1e-3；bf16 rtol1.6e-2；FP8 atol1e-2/rtol5e-2；量化 atol1e-2/rtol1e-3；整型/Bool 逐位精确（`src/profile.rs:320-351`）。注释明示 FP8/量化先按保守宽限放行，实际误差上界留 P2（`src/profile.rs:301` 注释段）。
- **采样侧稳定**：温度低于 `TEMP_EPS=1e-5` 退贪心；softmax 减行内最大值；概率重归一化；全 `-inf`/非有限和退均匀分布（`src/engine/sampler.rs:13`、`src/engine/sampler.rs:177-187`、`src/engine/sampler.rs:112-118`）。
- **梯度汇聚**：多路径上游梯度经 Add 内核逐元素累加，叶子在写回前叠加已有梯度（`src/train/autodiff.rs:102-119`、`src/train/autodiff.rs:175-188`）；该链路由 `OpKind::Add` 参考内核完成，未覆盖量化/非 f32 累加。

### 9.4 精度-性能权衡

| 权衡点 | 当前取舍 | 代价 | 锚点 |
|---|---|---|---|
| 块量化 vs 全精度 | 换存储/带宽；打包付出段内搜索/最小二乘成本 | 重建误差；且量化视图当前无法直接进算子，收益未兑现 | `src/dtype/codec.rs:523-598`；`src/reference.rs:1443-1447` |
| 计算精度 | 参考路径 f32 为主、f64 备选 | F16/BF16/FP8 未接内核，无法在低精度域验证 | `src/reference.rs:1443-1447` |
| 累加器精度 | GEMM/归约在 `E` 内累加，f32 路径无 f64 加宽、无 Kahan/补偿求和 | 大 K 下误差累积 | `src/reference.rs:180-193`、`src/reference.rs:296-300` |
| 仿射双字段 | min+scale 覆盖零值/负区间 | 块头两字段、解码一次乘一次加 | `src/dtype/codec.rs:389-414` |
| 尺度落 f16 | 块头紧凑 | f32→f16 截断误差 | `src/dtype/codec.rs:99-103` |

### 9.5 数值稳定性评估

- **Softmax（主机内核）**：减行 max 防 exp 溢出（`src/reference.rs:359-364`）；`sum` 为 f32 顺序累加；**源码未明确体现 `sum==0`（全行极大负值）除零兜底**（`src/reference.rs:366-374`）。采样侧独立 softmax 已有均匀分布兜底（`src/engine/sampler.rs:182-185`）。
- **LayerNorm**：两 pass 方差，先求 mean 再求 `Σ(x−mean)²`，存在均值相减抵消；非 Welford；近常向量 `diff≈0` 时方差噪声占比放大（`src/reference.rs:328-339`）。
- **RmsNorm**：`mean_sq` 同精度累加，`rms = sqrt(mean_sq·d_inv + eps)`（`src/reference.rs:296-301`）。
- **GELU**：erf 走 A&S 7.1.26 近似，注释称 `|误差| < 1.5e-7`（`src/std/scalar.rs:106-124`）；反传 pdf 项 `v·exp(−0.5v²)`，大 `|v|` 时 exp 下溢为 0，行为可接受；无 NaN 传播特判（`src/reference.rs:390-404`）。
- **AdamW 预条件**：分母 `sqrt(v̂) + eps`；`v̂ ≥ 0` 依赖二阶矩非负，源码未体现 `v` 下限保护（`src/train/optimizer.rs:341-356`）。
- **采样**：F64 logits 读入时截为 f32（`src/engine/sampler.rs:152-158`）；温度退化阈值兜底（`src/engine/sampler.rs:92-98`）。
- **极端输入风险点**：算子入口无统一 NaN/Inf 清洗；量化打包对 NaN/Inf 的码域行为源码未定义；整型视图与浮点视图混算在桥位被 dtype 匹配拦截（`src/reference.rs:1443-1447`）。

### 9.6 精度缺口清单

1. F16/BF16/FP8 与 12 个量化类型无参考内核（`src/reference.rs:1443-1447`）；其中子字节量化元素在 `decode_host_f64` 直接报错、无法进对拍（`src/dtype/dtype.rs:208-212`），F16/BF16/FP8 虽可主机解码（`src/dtype/dtype.rs:225-228`），但无内核桥接可计算。
2. 归一化 eps 未从配置/层下沉：内核形参在位，装配桥硬编码 1e-5，nn 层字段未传（`src/reference.rs:1090`、`src/nn/layers.rs:233`）。
3. GEMM/归约无加宽累加器；无 f64 对照 oracle 链路。
4. 量化/FP8 误差上界未实测标定，容差为保守宽限（`src/profile.rs:301` 注释段）。

---

## 十、内存与资源管理审计

### 10.1 内存布局设计

- **对齐**：`Storage::alloc` 入参 `align` 仅登记到视图，实际 `Vec<u8>` 分配对齐恒为 1，未按 align 做对齐分配（`src/storage.rs:167-174`）；`from_host`/`from_block` 对齐固定记 1（`src/storage.rs:188-197`、`src/storage.rs:199-225`）。
- **元数据布局**：`Shape.dims`、`Strides.strides` 均为 `Vec<usize>` 堆存（`src/std/shape.rs:12-19`、`src/std/shape.rs:158-166`）；小秩定长数组方案存在空间但源码未明确体现。
- 量化块布局：块长度/块字节由 codec 提供，`byte_len` 按块向上取整（`src/dtype/dtype.rs:191-204`）；张量视图不感知块内打包边界与对齐。
- **缓存友好性**：matmul 已按行连续访问 B（`src/reference.rs:187-190`），但无 tile 分块；档案登记的 `tile_m/n/k` 未被代码消费（§4.3）。
- **冷热数据**：参数值、梯度、优化器一阶/二阶矩分立字段存储（`src/prof/parameter.rs:10-33`、`src/train/optimizer.rs:224-229`）；源码未明确体现冷热搬迁、显存/内存分层登记。

### 10.2 内存生命周期

- **分配路径**：CPU `alloc` 零初始化新 Vec；`from_host` 复制字节；`from_block` 引用外部块；`Foreign` 占位（`src/storage.rs:157-226`）。
- **释放路径**：Owned Vec 出作用域释放；Slice 随 `Arc<dyn MemoryBlock>` 引用计数归零 drop；`MmapBlock::drop` 执行 `munmap`（`src/storage.rs:108-117`、`src/storage.rs:120-131`）。
- **单跳拷贝次数**：输入解码 1 次物化 `Vec<E>` → 算子输出 `Vec<E>` → 出口编码 1 次 `Vec<u8>` → 新 `Storage`；视图克隆仅 Arc 引用，不复制字节（`src/tensor.rs:106-155`）。
- **权重生命周期**：Slice 共享源块；`slice_shard` 零拷贝切片视图（`src/weight/mod.rs:472-502`）；`SourceOwned` 持有 `Vec<u8>`（`src/weight/source.rs:36-46`）；部分格式加载走整段主机 Vec 往返（`src/format/safe_tensors.rs:198`）。

### 10.3 资源复用机制

- **MemoryPool**：按 `size_class` 分桶自由槽（`BTreeMap<usize, Vec<usize>>`）；`alloc` 先取同尺寸复用槽，未命中再记 `allocated_bytes`；`release` 归还槽并**回补** `allocated_bytes`（`src/context.rs:53-81`）；容量上限 `usize::MAX/4` 占位（`src/context.rs:87-90`）。
  - 缺陷 1：槽位是不透明 `usize`，不映射真实 VA/缓冲，**未与 `Storage::alloc` 打通**（`src/storage.rs:157-185` 对照 `src/context.rs:53-74`）。
  - 缺陷 2：无跨尺寸复用、无收缩策略、无 LRU（源码未明确体现）。
  - 说明：旧版 `release` 不回补 `allocated_bytes` 的会计漂移已在当前源码修正（`src/context.rs:79-80` 注释与实现）。
- **无 Vec/Slice 对象池**：归一化与反传 typed 路径仍逐切片新建中间 Vec（`src/reference.rs:525-593`）。
- **VM 寄存器**：帧 `Vec<Option<TensorView>>` 单次 `run` 内只增，Call 写槽后无 liveness 回收（`src/graph.rs:313-316`、`src/graph.rs:343-356`）；`VMExecutor`/`Executable` 每阶段新建，不跨步缓存（`src/pipeline.rs:112-115`）。
- **优化器态**：`HashMap<name, AdamWState>` 长期驻留（`src/train/optimizer.rs:270-278`）。
- **权重视图复用**：state_dict/参数间 Arc 共享（`src/prof/module.rs:31-35`）。

### 10.4 资源泄漏与风险点

| 风险 | 源码事实 | 锚点 |
|---|---|---|
| Foreign 句柄语义 | `opaque=0` 占位，无所有权/释放规则定义 | `src/storage.rs:176-181` |
| 池未接分配路径 | 池槽位为簿籍 ID，Storage 分配不经过池；跨尺寸复用与收缩未实现 | `src/context.rs:46-91`、`src/storage.rs:157-185` |
| VM 帧单调增长 | 单次执行内槽位不回收；执行器每阶段重建 | `src/graph.rs:313-316`、`src/pipeline.rs:112-115` |
| KV fork 别名 | fork 共享块表 + refcount+1；**源码未明确体现写时复制拆分路径**，fork 后两请求写同块存在别名风险 | `src/engine/paged_kv.rs:102-113` |
| 锁粒度 | 池与流队列各持一把 `RwLock`；源码核对无嵌套加锁段；流队列无实体句柄 | `src/context.rs:101-105` |
| Arc 环 | GradNode 保存输入/保存视图；源码未明确体现循环引用排查 | `src/train/autodiff.rs:28-35` |
| mmap 细节 | fd 在 `open` 作用域结束关闭，MAP_PRIVATE 映射存活有效；无 `madvise` 顺序/随机提示 | `src/storage.rs:55-89` |
| 检查点 | snapshot 仅持视图克隆，无持久化句柄/文件描述符 | `src/train/checkpoint.rs:11-34` |
| KV 物理缓冲 | 池只登记块 id 与 refcount，未登记物理张量/缓冲归属 | `src/engine/paged_kv.rs:39-58` |

---

## 十一、整体优化方案（底层导向）

> 收益为基于源码事实的定性推断；骨架期无后端基准，未量化提速比。难度分级：低 = 单函数/单算子；中 = 模块结构调整；高 = 架构/后端落地。

### 11.1 P0 算子级优化（单函数/单算子，收益明确、改动量小）

| 编号 | 问题描述 | 代码锚点 | 改造思路 | 预期收益 | 难度 |
|---|---|---|---|---|---|
| P0-1 | 装配桥把归一化 eps 硬编码 1e-5，nn 层 `eps` 字段未传入 | `src/reference.rs:1090`、`src/reference.rs:1137`、`src/reference.rs:1236`、`src/nn/layers.rs:233`、`src/nn/layers.rs:280` | 内核签名/OpKey 携带 `eps: E`；nn 层前向把 `self.eps` 传入 | 消除配置与实现漂移；对齐模型真实 eps | 低 |
| P0-2 | top-p 对幸存集全量排序 | `src/engine/sampler.rs:208-223` | top-p 前缀截断复用 top-k 部分选择结果；仅对达到阈值的前缀排序 | 采样从 O(m log m) 降到 O(m·p) 量级 | 低 |
| P0-3 | `Storage::alloc` 一律零初始化 | `src/storage.rs:167` | 增加“未初始化”分配选项（`Vec::with_capacity` + `set_len`，需逐算子保证先写）；输出缓冲场景免零写 | 省一次整缓冲零写 | 低 |
| P0-4 | 每次 `run` 重复 clone 候选 Vec 并排序 | `src/registry.rs:445-456` | 按 `OpKey` 缓存有序候选；候选未变时命中缓存 | 消除选核热路径的排序 | 低 |
| P0-5 | `read_view` 每元素走偏移求解 + 解码；连续行主序无快路径 | `src/reference.rs:131-141` | 连续行主序且步长为 1 时按扁平下标直读；`dims` 复用视图已有形状 | 减少每元素坐标/偏移计算 | 低 |
| P0-6 | 主机 softmax 无 `sum==0` 兜底 | `src/reference.rs:366-374` | 对齐采样侧：和非有限/≤0 时退均匀分布 | 全行极大负值不产出 NaN/Inf | 低 |

### 11.2 P1 模块级优化（数据结构/流程重构，中等改动、收益显著）

| 编号 | 问题描述 | 代码锚点 | 改造思路 | 预期收益 | 难度 |
|---|---|---|---|---|---|
| P1-1 | 内存池未接分配路径；无跨尺寸复用/收缩 | `src/context.rs:53-81`、`src/storage.rs:157-185` | `Storage::alloc` 经池取槽；按尺寸类回收并引入跨尺寸归还与 LRU 收缩 | 降低反复分配峰值；容量会计真实可信 | 中 |
| P1-2 | 每跳新建 Storage/Arc，无原地写回通道 | `src/reference.rs:147-158`、`src/storage.rs:188-197` | 引入可写缓冲句柄；同形状同 dtype 输出复用上游/池缓冲；算子支持 `&mut [E]` 写出 | 消灭每跳一次编码拷贝 + 一次堆分配 | 中 |
| P1-3 | 参考内核纯 scalar，无分块/向量化入口 | `src/reference.rs:171-194`、`src/strategy.rs:98-102` | 先落地 M/N/K 分块循环；再按 ISA 单态化 NEON/SSE/AVX 向量路径（档案 tile 字段接通） | 算子吞吐数量级提升；缓存局部性改善 | 中 |
| P1-4 | 族路径未做 capability/dtype 资格过滤 | `src/registry.rs:174-190`、`src/registry.rs:344-360` | 族候选同按能力谓词/dtype 清单过滤；与按名路径资格判定统一 | 选核正确性 | 中 |
| P1-5 | F16/BF16/FP8 无内核桥接（主机解码已具备） | `src/reference.rs:1443-1447`、`src/dtype/dtype.rs:225-228` | 桥位按 dtype 选解码标量；补窄化浮点参考内核；对拍通路放开非量化原生精度 | 低精度计算可测可对拍 | 中 |
| P1-6 | VM 帧只增不回收；执行器每阶段重建 | `src/graph.rs:313-316`、`src/pipeline.rs:112-115` | 寄存器 liveness 分析复用槽位；Executable/VM 实例跨步缓存复用 | 长图内存下降；装配开销下降 | 中 |
| P1-7 | 调度器每步重建 waiting、双列表线性查找 | `src/engine/scheduler.rs:75-80`、`src/engine/scheduler.rs:83-105` | waiting 按策略键索引/有序结构复用；请求句柄建 id 索引 | 调度开销从 O(n) 查找降到近 O(1) | 中 |
| P1-8 | AdamW 每参数多次派发独立内核 | `src/train/optimizer.rs:286-376` | 矩估计、预条件、衰减合并为单参数内核内循环；减少跨内核物化跳数 | 训练步内存带宽与派发开销大幅下降 | 中 |

### 11.3 P2 架构级优化（底层架构调整，长期收益高、改动量大）

| 编号 | 问题描述 | 代码锚点 | 改造思路 | 预期收益 | 难度 |
|---|---|---|---|---|---|
| P2-1 | 真实后端 FFI/句柄/设备分配空缺；池无 VA 映射 | `src/device/framework.rs:166-179`、`src/storage.rs:176-181`、`src/tensor.rs:156-235` | 落地后端缓冲对象、设备分配/释放、原生句柄与流事件；池映射真实设备 VA | 打通硬件执行路径；支撑 P1-3 向量化与设备侧内核 | 高 |
| P2-2 | 图 IR 无 lowering：融合/布局提升/常量折叠/内存规划均未实现 | `src/graph.rs:118-143`、`src/graph.rs:237-265`、`src/graph.rs:295-301` | 落地 Pass 链：算子融合、布局与分块提升、常量折叠、寄存器/缓冲分配规划 | 整图级性能与内存收益；跨算子消除中间物化 | 高 |
| P2-3 | 量化 GEMM 缺失，反量化无法融合进 MAC | `src/reference.rs:1469-1487`、`src/dtype/codec.rs:110-132` | 块内尺度/码值融合进乘加循环（dequant-on-fly），避免逐块物化 f32 向量 | 量化推理带宽利用；匹配现代 LLM 内核形态 | 高 |
| P2-4 | KV 无 CoW 拆分、无前缀缓存、物理缓冲未登记 | `src/engine/paged_kv.rs:102-113`、`src/engine/mod.rs:100-122` | fork 后写时复制拆块；radix 前缀复用；块物理张量归属登记；可用容量实测 | 多请求共享与显存管理正确落地 | 高 |
| P2-5 | FP8/量化误差上界未标定，容差为保守宽限 | `src/profile.rs:301`、`src/profile.rs:320-351` | 建立标定语料与误差统计，回填各精度实测 atol/rtol；误差分布画像 | 对拍口径从宽限转为可验证上界 | 高 |
| P2-6 | 集合通信与三维并行仅 trait 占位 | `src/contract.rs:58-77`、`src/profile.rs:113-149` | 接入真实通信后端；数据/张量/流水并行的切分、归约与调度闭环 | 多卡扩展能力 | 高 |
| P2-7 | 能力画像静态，真机探测未落地 | `src/device/hardware.rs:33-45`、`src/device/firmware.rs:45`、`src/device/device.rs:35-45` | 启动期探测 ISA/向量宽度/显存与算力，回写能力画像；选核按实测择优 | 避免档案静态画像与真机不符 | 高 |

---

## 十二、自检报告（三轮独立复核）

### 12.1 第一轮：路径与锚点重映射

- 旧版引用的 `src/pipeline/reference/{host,kernels,bridge}.rs`、`src/pipeline/dispatch/registry.rs`、`src/pipeline/context.rs`、`src/pipeline/compare.rs`、`src/nn/nn.rs`、`src/comm.rs`、`src/config/*` 路径在当前树已不存在；本轮全部重映射到现行文件：`src/reference.rs`、`src/registry.rs`、`src/context.rs`、`src/profile.rs`、`src/strategy.rs`、`src/meta.rs`、`src/nn/layers.rs`、`src/contract.rs`。
- 逐条回链核对：trait/struct/fn/常量名与现行源码一致，行号以本轮 `grep`/`Read` 实测为准。

### 12.2 第二轮：事实漂移修正（与旧版结论对照）

| 旧版结论 | 本轮源码核对结果 | 处置 |
|---|---|---|
| matmul 为 i-j-p、B 列跨步、内层重算下标 | 现行 `src/reference.rs:182-191` 已为 i-p-j，a_row/b_row 行切片连续访问 | 改写 §8.2.1 / §8.3 P-H1；P0-1 分块/向量化降级并入 P1-3 |
| `read_view` 逐元素新建坐标 Vec | 现行坐标缓冲单次复用（`src/reference.rs:134-137`） | 改写 §8.3 P-H3；保留偏移求解与 `dims` 拷贝开销 |
| 池 `release` 不回补 `allocated_bytes` | 现行 `src/context.rs:79-80` 已回补并注释口径 | 改写 §10.3 缺陷 2；P1-1 聚焦“未接分配路径 + 无跨尺寸复用” |
| 梯度汇聚取首份、叶子覆盖写 | 现行 `accumulate` 经 Add 内核累加，叶子叠加后写回（`src/train/autodiff.rs:102-119`、`175-188`） | 改写 §7.3 / §9.3；旧 P1-5 从方案表移除 |
| `Module::load` 不回填数据、形状不符静默跳过 | 现行 `set_tensor` 回填且形状不符返回 `ShapeMismatch`（`src/prof/module.rs:61-69`） | 改写 §3.6 / §5.3 |
| 配置反查在值表线性 `find` | 现行 `kind_index` + `op_configs` 双 HashMap（`src/registry.rs:89-91`、`194-198`） | 改写 §3.3 / §8.3 P-H6 |
| top-k/top-p 两次全量排序 | top-k 已 `select_nth_unstable_by` 部分选择；top-p 仍排序幸存集（`src/engine/sampler.rs:194-223`） | 改写 §8.3 P-H9 / P0-2 |
| 采样 softmax 无除零兜底 | 采样侧已退均匀分布（`src/engine/sampler.rs:182-185`）；主机 softmax 仍无兜底 | 区分写入 §9.5 / P0-6 |
| `zero_like` 硬编码 F32 与 4B/元素 | 现行按 `dtype().scalar_bytes().max(1)` 分配（`src/train/optimizer.rs:54-59`） | 旧 P0-4 从方案表移除 |

### 12.3 第三轮：边界、未体现清单与门禁复核

- **门禁复核（本轮实测）**：`cargo fmt --check` 干净；`cargo clippy --workspace --all-targets` 无 warning/error；`cargo test --workspace --all-targets` lib 355 / bin 12 / testkit 56+15 / xtask 19 全绿；`cargo run -p xtask` 十阶段全过。
- **代码侧先行修复**：xtask 双 target 探测原只认 `src/main.rs`，自定义 `[[bin]]` 路径（`src/cli/main.rs`）漏判导致 orphans 阶段未补 `--lib`；本轮改为解析 manifest `[[bin]]` 段判定双 target（`xtask/runner.rs:39`、`xtask/runner.rs:83-87`），修复后十阶段恢复全绿。
- **「源码未明确体现」清单（不得当作已实现能力）**：
  1. 设备侧内核、FFI 符号、原生句柄与设备分配（`src/storage.rs:176-181`、`src/device/framework.rs:166-179`）。
  2. Attention/RoPE/Gate/RouteTopK/Quantize/Dequantize/通信族参考实现（`src/prof/operator.rs:18-46`）。
  3. 内存池真实 VA 映射与跨尺寸复用（`src/context.rs:53-91`）。
  4. KV 写时复制拆分、radix 前缀缓存、块物理缓冲登记（`src/engine/paged_kv.rs:39-127`）。
  5. 图 lowering：融合/布局提升/常量折叠/内存规划（`src/graph.rs:118-143`）。
  6. 真机 OS/驱动枚举与运行时 ISA/能力探测回写（`src/device/hardware.rs:38-45`）。
  7. 量化/FP8 误差上界实测标定（`src/profile.rs:301` 注释段）。
  8. 真实分词器、模型装配、pipeline 产出 logits 的完整闭环（`src/engine/mod.rs:150-160`）。
  9. 算子入口 NaN/Inf 清洗策略（`src/dtype/codec.rs:179-181`）。

### 12.4 口径与边界声明

- 本报告所有“已实现”结论均有可执行函数体与/或 `rstest` 覆盖；“占位/契约”结论以 trait、空实现、返回错误或注释为限。
- 未对二进制运行行为做推测；未落地能力不并入正向结论。
- 行号锚点基于本轮审计时的仓内源码；后续改动行号可能漂移，结论以函数/字段名与相对路径为准。
- 本审计为静态源码阅读，**未运行性能基准**（骨架期无设备后端）；§11 收益为定性推断，未标注量化提速比。
