# llm — 单 crate 大模型推理 / 训练框架骨架

单 crate、泛型 + 配置化 + 注解优先的工业级骨架。配置解析仅引入 `toml`（parse + serde，
不挂 derive / JSON）；其余厂商后端、内核实现、编解码、分词器均以 trait 适配点接入，
骨架不绑定任何具体栈。

## 1. 分层（自底向上）

```text
engine    请求 · 连续批处理 · 分页 KV · 采样 · 分词 · 权重加载
pipeline  图绑定设备 · 推理流水 · 阶段编排（流水并行通信点）
nn/module 模型层抽象 · 参数持有 · 状态树扁平化
train     GradFn 反向图 · SGD/AdamW · 检查点
comm      集合通信契约（数据 / 张量 / 流水并行共用，中立基础设施层）
exec      执行接缝中立契约：执行上下文设备访问器 + 可执行内核句柄（graph / pipeline 共同依赖）
graph     图级 IR · Pass 流水线 · 寄存器式 VM 执行器
tile      分块 DSL · 数据流/调度解耦 · 路由/量化/门控原语
operator  算子定义与内核原语
dispatch  按 Device / DType / Layout / OpKind 选核（autotune 候选）
weight    命名权重包 · 量化/分片元信息 · 惰性视图
format    safetensors / gguf / L2MF 适配与识别
context   设备绑定 · 活动适配 · 能力画像（流队列 / 缓存池 / 结果表属 P2 预留）
device    设备标识（运行时实例：大类 CPU/GPU/NPU/APU/加速器 + 厂商 + 序号，厂商开放登记）
registry  设备单表登记（目录画像身份 kind+vendor+model + 软件栈 + 画像，反向关系派生 + 按键合并；序号不进目录键）
framework 厂商框架适配与能力查询
tensor    Storage + Shape + Stride + DType + Device 的不可变视图
storage   底层内存块（Owned / Slice / Device）
shape     形状 · 步长 · 行主/列主/分块布局
dtype     精度与量化块尺寸
scalar    标量能力分层 trait 栈（Numeric/Arithmetic/Comparable/Float）
convert   中性转换契约：FromSource<'a,S> trait，不绑定具体值模型；具体值适配由上层模块实现
toml      TOML 取值一类职责：解析入口 + 导航 value + 组合 extract/extract_array/table_array + lang 文案取值；外部 crate 仅本模块直连
archive   算子档案 TOML 表装配
```

## 2. 业界调研 → 骨架落点对照

| 业界来源 | 关键设计结论 | 骨架落点 |
|---|---|---|
| Burn | `Backend` 关联类型契约；张量→Bridge→Dispatch→Backend；Autodiff/Fusion 是可组合的后端装饰器；Module/Config 派生式组织 | `framework::FrameworkAdapter`、`dispatch::Dispatcher`、`train::autodiff`、`module::Module`、`config::Config` |
| candle | 张量 = 设备 + dtype + layout(shape/stride) + storage；零拷贝视图；CPU/CUDA/Metal 后端枚举；权重多格式加载 | `tensor::TensorView`、`storage::Storage`、`identity::DeviceId`、`weight::WeightBag` |
| TileLang | 调度空间（线程绑定/布局/张量化/流水）与数据流解耦，收为注解与原语；多级 tile（Global→Shared→Fragment）；`Pipelined(num_stages)`、`Parallel`、tile GEMM | `tile::dsl::TileStmt`、`tile::desc::ScheduleAnnot`、`tile::primitives` |
| vLLM | PagedAttention 固定块 + 逻辑/物理块表 + 按需分配 + 引用计数 CoW；free block 池；连续批处理每步选候选；KV 预算由显存利用率 − 权重 − 激活推算 | `engine::paged_kv`、`engine::scheduler`、`config::EngineConfig` |
| SGLang | RadixAttention 前缀树复用；cache-aware 调度按最长共享前缀优先，避免缓存抖动 | `engine::scheduler::SchedulePolicy::CacheAwareLongestPrefix`、`Request.prefix_match_len` |
| PyTorch autograd | 前向同步记录 `grad_fn` 节点；`Edge` 连上下游；叶子挂 `AccumulateGrad` 累积 `.grad`；引擎拓扑逆序链式传播；图每轮重建 | `train::autodiff::{GradFn, GradNode, GradEdge, GradGraph}` |
| safetensors | 8B 头长 + JSON 头 + 原始字节；无可执行代码；偏移边界校验；零拷贝 mmap；单张量懒加载；头大小上限 | `format::stream::JsonIndex` |
| gguf | 魔数 + 版本 + 计数；类型化 KV 自描述（架构/上下文/词表/量化）；张量表登记类型与对齐偏移；对齐数据段 | `format::stream::KvIndex` |
| AdamW (Loshchilov & Hutter) | 权重衰减与预条件解耦：先乘性收缩 `θ(1−ηλ)`，矩估计只由梯度；偏差校正；可选 AMSGrad | `train::optimizer::AdamW` |
| TVM Relax / VM | 图级 IR 描述算子与数据流；VM 寄存器式解释器（Call/Ret/Goto/If），自身不算数学，只派发给编译好的内核；Pass 流水线融合/布局/内存规划 | `graph::{Graph, PassPipeline, VMInstruction, VMExecutor}` |

## 3. 自有权重格式 L2MF（`format/stream.rs` 的 `ManifestIndex`）

### 取主流之长
- 继承 safetensors：纯声明式、无可执行代码段；偏移相对数据段、读取前边界校验；头长度上限；重复键拒绝；保留 mmap 零拷贝与单张量懒加载锚点。
- 继承 gguf：魔数 + 版本号可演进；文件级 Manifest 自描述（架构、量化方案、组大小、对齐、分片、校验和算法）；每条目登记量化块内权重数 / 块字节数 / 组大小。

### 避主流之短
- 补 safetensors 短板：Manifest 段携带模型结构与量化块元信息，不再只靠 dtype 字符串猜布局。
- 补 gguf 短板：固定 flat v1 schema、小端、条目结构规整，解析不依赖 C 中心化约定。
- 规避 pickle RCE：文件内不存在任何代码 / callable 段。

### 二进制布局（v1，小端）

```text
[4B  magic "L2MF"]
[4B  version u32]
[8B  manifest_len u64]
[manifest_len B  Manifest JSON]
[8B  tensor_count u64]
[entries ×] name_len · name · dtype u8 · rank u8 · dims u64[]
             · block_len u32 · block_bytes u32 · group_size u32
             · offsets [u64;2] · checksum u32
[对齐后的原始数据段]
```

## 4. 设计原则落地

### 4.1 泛型（双层结构）

- **标量能力分层 trait 栈**（`scalar.rs`）：`Scalar → Zero/One → Numeric(+Add/Mul) → Arithmetic(+Sub/Div/Rem/Neg) → Comparable(PartialOrd) → Float(超越函数)`。每个算子只挂满足语义的最小边界，整数 / 布尔不会被强制要求 exp/sqrt；全部 blanket impl，新增原生精度在登记宏里加一行。单位元显式声明（`Zero`/`One`），不靠 `Default` 隐式推零元。
- **编译期秩 + 元素类型视图**（`tensor.rs`）：`TypedTensor<const R, E: Scalar>` 构造时校验运行时秩等于 `R`、运行时 dtype 与 `E::DTYPE` 对齐；擦除边界仍是 `TensorView`，单态化在装配桥完成。
- **后端关联类型**（`tensor.rs`）：`Backend` 带 `Buffer` 与 GAT `Tensor<E: Scalar>: BackendTensorLike<E>`；`BackendTensor<B>` 编译期绑定后端，阻止跨后端误用。
- **泛型核心层 + 擦除 facade 双层**（对照 Burn）：泛型 trait 在装配边界单态化、吃后端关联张量；dyn trait 面向注册表，方法签名用擦除 `TensorView`，适配器在边界转视图。两层并存：

  | 层 | 泛型核心（单态化） | 擦除 facade（dyn 注册表） |
  |---|---|---|
  | 算子 / 内核 | `KernelOp<B: Backend, E: Scalar>` | `Operator` / `Kernel` |
  | 模型层 | `Forward<B: Backend, E: Scalar>` | `Layer`（擦除前向）/ `Module`（参数树） |
  | 优化器 | —（类型化优化器留 P2） | `Optimizer` |

  通信契约当前只落擦除 `Communicator`（吃 `TensorView`）；类型化通道待真实后端与类型化缓冲落地后再补泛型核心对应物。

  这样既保住编译期后端 / 精度检查，又不破坏 `dyn` 对象安全（Rust vtable 不能分派泛型方法）。
- **f16/bf16 与子字节量化**不进标量栈，走独立打包存储路径，避免把不可能满足的方法挂到不具备的精度上。

### 4.2 配置化（v2，强于参考内核档案）

- **三层合并**：内置默认 → 档案覆盖 → 运行时覆写，`ProfileConfig::merge` 按层解析；算子条目按名合并，不整表冲掉；`resolve()` 在装配上下文前统一校验。
- **typed 算子清单**：`OperatorConfig` 携带允许精度集合、输入/输出 [`TensorSpec`] 签名、属性、[`KernelPolicy`] 策略链、设备/精度/布局偏好、回退链、启用开关、按精度登记的容差表与基准档；不是松散键值表。资格判定收敛为 `KernelEligibility` 谓词（精度 / 布局 / 形状下界 / 必备能力标志，空集合放行；能力画像缺失时凡声明必备能力即保守拒绝），从配置派生。
- **内核策略可执行**：`KernelPolicy.strategy`（reference/vectorized/blas/vendor 偏好链）、`tile_m/n/k`、`threads`、`isa` 全部落成字段；registry 选核先过资格谓词过滤，再按策略档位位次、最后按 autotune 代价排序；资格不命中时错误归因到具体约束维度。
- **启动期对账校验**：算子名唯一、回退引用可解析、回退链无环路、策略分块/线程合法、精度名可解析；子配置内部不变量（计算精度必须浮点、存储禁 bool、KV 走浮点/fp8、group-wise 量化必须给正 `group_size`、批量/序列/块/预算 >0、序列长度 ≥ 块大小、显存利用率 ∈ (0,1]、基准档采样数与时长为正）与跨配置一致性（量化方案 ↔ 权重存储精度族）在 `resolve()` 一次对账；档案与内核签名漂移在启动期暴露。
- **档案 schema 锚点与键白名单**：`[meta] schema_version` 锚定档案格式版本，不兼容演进时拒绝未来 / 过期档案；设备 / 算子档案的顶层、条目、基准档、容差、meta 段全部走键白名单，未登记键的拼写漂移在解析期拒绝，不静默忽略（强于 GGUF / vLLM 对未知键的容忍权衡）。
- **厂商 / 栈开放登记**：厂商与框架栈都是档案登记的开放字符串标签（`Vendor` / `Framework` 为归一化 newtype），代码不维护具名厂商或栈枚举；只有设备大类 `DeviceKind`（结构轴，含 `is_cpu` 判定）与七主栈编译期 feature 判定（`feature_enabled()` 一处）留在代码里。厂商只是设备分类标签，不建独立厂商表；栈归属由设备条目 `frameworks` 清单派生，不重复存字段。设备条目登记所属厂商标签、支持框架清单 `frameworks` 与最优框架 `optimal_framework`；厂商 → 设备、框架 → 设备、厂商 → 框架的反查全部由清单派生。`validate()` 查目录身份键（大类 + 厂商 + 型号）唯一、框架名非空、最优框架 / 精度 / 指令集落在支持清单内；`merge()` 按身份键整条覆盖、新条目并入。新增厂商 / 设备 / 栈 = 档案加一条，不碰代码匹配分支。运行时身份哈希键只留 `大类+厂商+序号`，型号是目录画像、框架是偏好选择，均不进哈希键。设备身份本身不做泛型参数化——缓存键与 dyn 分派边界需要稳定类型，后端扩展点仍由 `FrameworkAdapter` trait 承担。
- **设备型号能力画像**：`DeviceEntry` 登记支持框架清单 `frameworks` 与最优框架 `optimal_framework`、精度集合 `dtypes`、指令集集合 `isas`、最优计算精度 `optimal_dtype` 与最优指令集 `optimal_isa`（各最优值必须落在对应集合内，启动期对账；最优值省略且清单仅一项时自动取该项兜底，单栈设备无需重复写最优框架）。ISA 集合：CPU 为 SIMD 指令集（avx2/avx512/neon），GPU/NPU/APU 为厂商原生指令路径（`vendor`），代际记在 `arch`。另附架构代号 `arch`（如 `sm86` / `gfx942` / `armv9.2`）、板载容量 `memory_mb`、核数 `compute_units` 与峰值算力 `compute_tops`（NPU 按 INT8 TOPS、GPU 按 Tensor TFLOPS）作目录元数据；可选加速器单元名 `accelerator`（如 `tensor_core` / `ane`），精度、核数、代际复用设备字段，加速器段不重复登记。运行时实测能力（fp16/bf16/int8 标志、tensor core、线程与共享内存）由适配器上报到 `framework::Capability`，静态目录与运行时探测两层不混。
- **设备档案装配**：`ProfileConfig::load_device_file` 按 [`ArchivePaths`] 锚点读取设备档案，`[active]` 段绑定当前设备与偏好框架，`[[devices]]` 表数组登记设备条目；两档案相对路径由清单 `Cargo.toml` 的 `[package.metadata.paths]` 段声明（`meta::archive_paths` 只读缓存，缺段 / 缺键回退内置约定），装配层与测试夹具一律回查该锚点，不在源码拼目录段；取值导航与组合收敛在 `std::toml`（`load_table` / `extract::<T>` / `extract_array::<T>` / `table_array`），`Value → T` 转换契约归 `std::toml::FromSource`，toml 上层实现适配，元素类型由目标位置回推，装配层只写“表 → typed 结构”闭包，不重复造文件读取与类型判断；算子画像档案按锚点并列装载，叠到默认 profile 后统一 `resolve()` 校验。
- **消息文案外置 i18n 字典**：代码只持有点状稳定键（`error.*` / `xtask.*`），模板落在 `.cargo/i18n/<lang>.toml`；`std::toml::lang(locale, key)` 按键取值、缺键回退 `en`，`std::toml::render(locale, key, args)` 取值并替换 `{name}` 占位符。机器身份（错误类别、算子名、设备键）不进翻译字典。环境语言自动解析、字典缓存与目录配置覆盖留 P2。
- **算子档案装载**（`profile.rs` 解析 → `registry.rs` 灌入）：标准 TOML 表 → typed struct；未知精度/策略/布局/设备名在解析期报错。随仓基线清单 `.cargo/device/operators.toml` 登记 25 个内置族算子的精度集合、策略偏好链、回退链、内核属性（`[operator.attrs]` 标量子表）、输入/输出张量签名（`inputs`/`outputs` 槽位的秩/精度/布局契约，秩由 `dims` 长度派生）与代表形状基准档，由 `Dispatcher::from_profile` 批量装入；参考用例张量数据仍归测试档案，不混进运行时清单。
- 设备、精度、三维并行、量化、引擎预算集中在 `profile`，策略（调度、采样、优化器）以枚举切换。

### 4.3 其余原则

- **注解优先**：tile 内核本体只写数据流，线程数/流水级数/展开/张量化全部是 `ScheduleAnnot` 注解；并行维度、分片定位写进元数据，不硬编码进算子。
- **高内聚低耦合**：张量视图不持有计算；算子不含设备分支；选核集中在 dispatch；格式与权重包通过中间表示解耦。
- **先析后码 · 性能实测 · 抽象取最优**：每段代码落地前先分析算子依赖、内存访问模式、块粒度、向量化与并行空间、抽象边界，结论收敛后再写实现，不边写边补设计；实现上优先批处理、循环展开与向量化，替代朴素逐元素循环，压低访存往返与分支判断。性能优劣一律以基准实测为准（`BenchSpec` 基准档跑数 + `ToleranceSpec` 跨后端对拍），不凭估算断言快慢；优化到达标、收益收敛后再收口。代码追求极致精简；抽象可以预留扩展点，但抽象边界必须落在性能最优的那个点上——扩展点依附该边界做最小预留，不为求通用而抬高抽象层级、牺牲性能，避免过度泛化与堆叠中间层。
- **架构满分级 · 单一职责 · 命名即文档**：架构按满分级标准打磨——高内聚、低耦合、单一职责：每个模块 / 类型 / trait 只挂一个变化轴，跨轴职责下沉到对应下层模块，依赖单向、上层不反向依赖下层实现；设计模式只取最适配当前职责的一种（策略 / 注册表 / 装饰器 / 外观等），模式服务于边界划分与扩展点，不为套用模式引入多余间接层。功能、架构、质量、性能、设计协同提升，不以牺牲一项换取另一项。命名遵循顶级规范：模块与文件蛇形、类型与 trait 大驼峰、常量全大写、档案键 / 算子名蛇形小写，全局一致；名字承载领域语义、自描述无歧义，不造隐晦缩写，让命名本身即接口文档。

## 5. 模块清单

| 模块 | 文件 | 职责 |
|---|---|---|
| `dtype` | `src/dtype/dtype.rs` | 浮点/整型/量化类型身份键，位宽、标量字节、字节长度推算；量化块元信息由 `dtype::codec` 注册表派生 |
| `dtype::codec` | `src/dtype/codec.rs` | `QuantCodec` trait + 静态注册表：块内权重数 / 块字节数 / 单权重位宽 / 存储标量字节 / 块量化打包与去量化按 `DType` 查表；新增量化变体只补 codec 条目，不改上层 match 表；打包 / 解包均带块尺寸预检（越界返回不变量错误，不做静默切片）；Q8_0 / Q4_0 打包解包与往返误差测试落地，Q4_K / Q6_K 多级尺度解包落地，K-quant 迭代最优量化打包留 P2 |
| `dtype::float` | `src/dtype/float.rs` | 窄化浮点 f16 / bf16 / FP8 E4M3 / E5M2 位模式 ↔ f32 编解码（次正规 / 零 / 无穷 / NaN / 溢出钳位，RNE 舍入；FP8 两种格式共用规格参数化骨架）；对拍比对器逐元素解码与量化 codec 的 f16 尺度存取共用 |
| `shape` | `src/std/shape.rs` | `Shape`、`Strides`、`MemoryLayout`（RowMajor/ColMajor/Blocked） |
| `storage` | `src/storage.rs` | `StorageKind`（Owned/Slice/Device{buffer_id}）、`MemoryBlock`、对齐与边界校验 |
| `device` | `src/device/device.rs` | `DeviceKind`（Cpu/Gpu/Npu/Apu/Accelerator，封闭结构轴）/`Vendor`（开放字符串标签）/`DeviceId`/`IsaPreference`（指令集画像轴） |
| `device::registry` | `src/device/registry.rs` | `DeviceConfig`（活动设备 + 框架绑定）/`DeviceEntry`/`DeviceArchive`：单表装配、身份键对账、反向关系派生查询、按身份键合并 |
| `framework` | `src/device/framework.rs` | `Framework`（开放字符串栈名，档案登记）、`Capability`、`FrameworkAdapter` 契约、`FrameworkRegistry`；归属与能力画像由档案 `DeviceArchive` 派生，`FrameworkRegistry::from_archives` 同时回查设备档案与栈档案装配、`resolve(设备, 声明栈)` 优先命中声明框架再回退兜底，`ProfileConfig::active_adapter` 按 `[active]` 段解析活动适配；七主栈挂 feature 编译门控（cuda/metal/opencl/sycl/vulkan/rocm/musa），子能力位（cuda-cudnn/cuda-nccl/metal-mps/metal-mpsgraph）从属主栈，`backends-all` 聚合；CPU 参考路径常驻 |
| `context` | `src/context.rs` | `Context`（绑定设备 / 框架 / 活动适配与能力画像）；`Context::from_profile` 按画像 `[active]` 段装配；`Context` 实现中立 `ExecutionContext`；命令流 / 显存池 / 结果表属 P2 预留，骨架期未预埋 |
| `api` | `src/api/` | 中立接缝端口，按族分组：`contract` 公共基座（`Port`/`Inputs`/`Outputs`）、`operator` 算子内核族（`ExecutionContext`/`Operator`/`OpKey`/`Kernel`/`ExecutableKernel`）、`dispatch` 选核执行族（`KernelSelector`/`KernelRunner`/`KernelRegistry`）、`communicator` 通信族（`CollectiveCommunicator`/`P2PCommunicator`/`Communicator`/`ReduceOp`）；图编译产物与 VM 执行器只持本端口，不接触具体装配；上层（`nn`/`pipeline`/优化器）只依赖本层抽象 |
| `scalar` | `src/std/scalar.rs` | 标量能力分层 trait 栈（Scalar/Zero/One/Numeric/Arithmetic/Comparable/Float） |
| `tensor` | `src/tensor.rs` | `TensorView` 擦除视图、`Backend`（关联 Buffer）、`TypedTensor<R,E>`、`BackendTensor<B>` |
| `parameter` | `src/prof/parameter.rs` | 可训练参数 + 梯度槽、`ParameterSet` |
| `profile` | `src/profile.rs` | 引擎预算 / 精度 / 并行 / 量化运行子配置（`EngineConfig`/`PrecisionConfig`/`ParallelConfig`/`QuantConfig`）；`TensorSpec`/`ToleranceSpec`/`BenchSpec`/`OperatorConfig`/`OperatorSetConfig`；`Config` 校验契约与 `ProfileConfig` 三层合并 |
| `strategy` | `src/strategy.rs` | 内核策略轴：`KernelStrategy`（Reference/Vectorized/Blas/Vendor）、`KernelPolicy`（策略档位 / 分块 / 线程 / isa）、`KernelEligibility` 资格谓词 |
| `std::toml` | `src/std/toml.rs` | TOML 取值一类职责：文件 / 文本解析（边界 `Table` 再导出，外部 `toml` crate 引用仅收敛在本模块）；组合入口 `extract::<T>` / `extract_array::<T>` / `table_array`；中性转换契约 `FromSource<'a,S>` + `from_source`/`from_many`（不认识具体值模型，`toml::Value → T` 适配在本模块单态化静态分派）；`lang(locale, key)` 取国际化文案、缺键回退 `en`，`render(locale, key, args)` 替换占位符 |
| `std::wire` | `src/std/wire.rs` | 字节线原语（纯叶子）：小端定位读 `le_u16/le_u32/le_u64`、LE/BE 顺序游标 `Cursor`（任意宽度整数 / 长度前缀文本 / 维度）、链式小端写出器 `Writer`、对齐取整、FNV-1a32 校验和、长度前缀文本段判据；越界一律归 `FrameError::Format` |
| `std::zip` | `src/std/zip.rs` | ZIP STORED 容器几何（纯叶子）：EOCD / ZIP64 目录定位、宽字段哨兵回退、成员定位与越界校验、多盘 / 压缩条目显式拒绝；分段落盘（头 + 载荷免拼接）+ 流式 CRC-32，预分配上限由调用方注入 |
| `std::json` | `src/std/json.rs` | 无依赖最小 JSON 子集：对象 / 数组 / 字符串 / 数值 / 布尔 / null；序列化键排序保确定性；重复键解析拒绝、字符串转义闭合、未转义控制字符报错；供权重 Manifest 编解码使用，不引入 serde_json |
| `std::compress` | `src/std/compress/mod.rs` | 无损字节基座（单目录收口）：定宽位打包、rANS 8-lane 熵帧、块级独立流并行聚合（`thread::scope` 并发块编解码、按索引有序回填）、小端游标线序、外层容器帧魔数 / 版本 / 标记 / 可选 CRC 尾；CRC-32 IEEE 802.3 反射多项式 `0xEDB8_8320` 八路查表，一次性 `crc32` 与流式 `Crc32`，表在编译期 const fn 自展开，冻结向量空串 `0`、`"123456789"` = `0xCBF43926`；择优闸门回退原样存储保证压缩不放大；tANS 码位 3 保留、后端未编译，解码显式拒绝；`[compress]`/`[compress.parallel]` 档案段由 profile 层装配 |
| `meta` | `src/meta.rs` | 档案路径锚点 `ArchivePaths`/`archive_paths` + `schema_version` 版本锚定与键白名单校验：装配期核对档案版本，拒绝未来 / 过期档案；算子 / 设备档案 TOML 表 → typed struct 的装载由 `profile` 解析、`registry` 按 `from_profile` 灌入 |
| `operator` | `src/prof/operator.rs` | `OpKind`（内置 + `Custom`）、`AttrMap`、`OpDef`、泛型 `KernelOp<B,E>` |
| `registry` | `src/registry.rs` | `Dispatcher`：精确键 + 族回退 + 按名注册 + `register_configs` / `from_profile` 批量灌入画像算子清单 + 配置偏好 + 回退链；双轨“候选队列 + 回退”收敛为泛型 `CandidateTable<K,F>`；族路径策略链与按名路径同由算子配置 `policy.strategy_chain()` 派生，未登记退回参考档；上层（`nn` / `pipeline` / 优化器）只依赖 `KernelRegistry` trait，不碰具体注册表结构；图编译产物改持中立 `ExecutableKernel` 句柄；族路径与按名路径候选解析各收敛到一个共享助手；同算子合格候选入队，按策略档位位次、autotune 代价排序，执行路径失败依次顺延（redispatch），首个成功返回，全失败回末一个错误 |
| `reference` | `src/reference.rs` | 主机参考后端（单文件内联 `host`/`kernels`/`bridge`/`compare`）：`host`（`HostScalar` 小端编解码、物化 `Slice` 视图/索引、后端无关纯数学 helper 与反传归约 helper）；`kernels`（参考内核私有契约与 matmul / add / sub / mul / scale / sqrt / recip / maximum / silu / rms_norm / layer_norm / softmax / gelu / embedding oracle 实现 + 矩阵乘 / 归一化 / softmax / embedding 及全部元素族 adjoint）；`bridge`（单态 `HostKernel` 装配桥 + `register_reference` 登记回退）；`compare`（oracle 与候选同输入双跑逐张量一致性核对：结构对账先行，按候选 dtype 分级容差 `atol + rtol·|e|`，主机字节解码统一上收 `DType::decode_host_f64`，失配定位首元素）。反向图逆序回传到叶子参数；testkit `verify` 双跑 harness 复用本档与候选内核对拍 |
| `module` | `src/prof/module.rs` | 擦除 `Module` trait、泛型 `Forward<B,E>`、`ModuleTree`、状态树扁平/回填 |
| `nn::layer` | `src/nn/layer.rs` | `Layer` 擦除前向契约、`LayerCore` 泛型预留轨、`LayerFactory`/`LayerRegistry` 工厂注册表；`kind`（族标识）/`spec`（蓝图条目）同目录 |
| `nn::layers` | `src/nn/layers.rs` | 九族内置层实现与内置工厂：`Linear`/`Embedding`/`RmsNorm`/`LayerNorm`/`Softmax`/`Gelu`/`GatedMlp`；`Sequential` 级联容器 / `Residual` 残差包装 |
| `graph` | `src/graph.rs` | `Graph`/`Node`/`Edge`、`Pass`/`PassPipeline`、`Executable`、`VMExecutor` |
| `train::autodiff` | `src/train/autodiff.rs` | `GradFn`（= `prof::operator::Adjoint` 别名）/`GradNode`/`GradEdge`/`GradGraph`/`AccumulateGrad`；反向契约下沉到算子 trait 可选钩子，前向反向关联同一算子 |
| `train::optimizer` | `src/train/optimizer.rs` | 擦除 `Optimizer`、`Sgd`（耦合权重衰减 / 动量缓冲 / Nesterov 方向）、`AdamW`（一阶/二阶矩 + 偏差校正 + AMSGrad `vmax` + 预条件 + 解耦衰减）、每参数状态槽与快照；`step` 经 `&dyn KernelRegistry` 派发逐元素更新内核 |
| `train::checkpoint` | `src/train/checkpoint.rs` | `Checkpoint`/`CheckpointIo` |
| `tile::desc` | `src/tile/desc.rs` | `MemLevel`/`TileDim`/`ScheduleAnnot`/`TileBinding` |
| `tile::dsl` | `src/tile/dsl.rs` | `TileStmt` 数据流 IR、`TileKernel`、`TileLowering`/`CompiledKernel` |
| `tile::primitives` | `src/tile/primitives.rs` | 路由/分组量化/门控混合原语与配置 |
| `format` | `src/format/mod.rs` | 门面：`FormatKind`/`WeightCodec`/`detect`/`read`/`read_as`/`write`，格式族注册表分派 |
| `format::wire` | `src/format/wire.rs` | 权重侧线原语：精度 ↔ 线码位单源表（档案装配）；条目 ↔ 记录规划 / 物化；数据段布局与区间校验；读入载体 `Body`（mmap 块零拷贝切片 / 内存拷贝装配）。字节游标 / 写出器 / 小端定位读 / 对齐 / FNV-1a32 归 `std::wire` |
| `format::stream` | `src/format/stream.rs` | 单流直编族（`StreamIndex` 模板：解析索引 → 区间校验 → 切片物化；规划 → 布局 → 索引 → 载荷）+ 三个索引适配器 `JsonIndex`（safetensors）/ `KvIndex`（gguf）/ `ManifestIndex`（L2MF：JSON 清单、FNV-1a32 条目校验和、量化块字段、逐条对齐） |
| `format::container` | `src/format/container.rs` | 多成员容器族：`PickleContainer`（torch 检查点：索引成员引用存储成员，内联受限 pickle 栈机）/ `ArrayContainer`（NumPy：`.npy` 头字典编解码，单成员 / `.npz`）。ZIP STORED 容器几何归 `std::zip` |
| `format::format` | `src/format/format.rs` | 线格式规格档案：装载 `.cargo/format.toml`，线参数单源 |
| `weight` | `src/weight/mod.rs` | `WeightBag`/`WeightEntry`/`QuantMeta`/`ShardMeta`、分片切片；命名 / 清单 / merkle / 补丁 / 来源在同目录子模块 |
| `pipeline` | `src/pipeline.rs` | `PipelineStage`/`DevicePipeline` 阶段编排；`run_one` 单输出执行助手（nn / 优化器共用选核 → 前向 → 取首视图） |
| `engine::request` | `src/engine/request.rs` | 请求状态机 |
| `engine::paged_kv` | `src/engine/paged_kv.rs` | 块池/块表/引用计数/fork CoW/槽位映射 |
| `engine::scheduler` | `src/engine/scheduler.rs` | 连续批处理、token 预算、三种调度策略 |
| `engine::sampler` | `src/engine/sampler.rs` | `Sampler` 契约、`GreedySampler`（平局取最小下标）、`TopPSampler`（种子化 xorshift64 原子 RNG、温度 ≤1e-5 回退贪心、top-k ∩ top-p 联合掩码、核内重归一化） |
| `engine::tokenizer` | `src/engine/tokenizer.rs` | 分词契约 |
| `engine` | `src/engine/mod.rs` | `Engine`/`EngineOutput` 装配 |

## 6. 自检报告

```text
$ cargo check --workspace --all-targets   通过（0 error）
$ cargo clippy --workspace --all-targets  通过（0 warning）
$ cargo fmt --check                       通过
$ cargo test --workspace --all-targets    529 passed（llm 405 + bin 12 + testkit 93 + xtask 19）+ 8 ignored（llm 6 + testkit 2）/ 0 failed
```

工作区含三个包：`llm`（生产 lib，`src/`，不含测试 / 门禁工具代码）、`testkit`（测试与门禁工具 lib：harness 夹具、measure/prop/fuzz/e2e/bench/iai/cov 分层、gate 口径配置与 baseline 基线裁决，`testkit/`，单向路径依赖 llm）与 `xtask`（门禁编排 bin，`xtask/`，路径依赖 llm 与 testkit）。

覆盖的骨架单测：行主/列主步长连续性、步长连乘与坐标偏移溢出拒绝、元素数、标量字节、量化块字节长度推算；
标量 dtype 映射与单位元、浮点能力；算子回退链解析/未知回退拒绝/精度过滤；
算子档案解析、round-trip 与未知精度拒绝；禁用算子选核拒绝；厂商规范名 round-trip、
`cpu` 非厂商名拒绝、未登记厂商按开放标签归一；设备档案单表装配、同型号多实例共享一份画像与
关系派生查询、未知大类 / 精度拒绝、框架名非空校验、身份键重复拒绝、
最优框架/精度/指令集越出支持清单拒绝、单一项省略最优值时自动兜底、加速器单元名装配与空名拒绝、档案未知键与不兼容 schema 版本拒绝，随仓 `device.toml` 装配校验
（22 台型号设备目录，CPU 登记 Intel / AMD / ARM / Apple 真实厂商，NPU / 加速器均挂真实软件栈）；随仓 `operators.toml` 装载校验（25 个内置族算子，回退链可解析、无环；未知键 / 不兼容版本拒绝）；子配置不变量（精度域、引擎预算范围、基准档正数）与量化方案 ↔ 存储精度族对账拒绝；
TOML 泛型抽取：u32/u64 解析、负数与缺失拒绝、裸 Value 经 `convert::from_source` 独立转换；i18n：`lang` 中文/英文取值、未知语言回退 en、未知键返回 None，`render` 占位符替换与缺键回退键名；xtask 阶段默认集 / `all` / 按 id / 分类展开 / 未知键拒绝；泛型核心 trait
后端/精度约束编译期满足性（桩后端 + `KernelOp`/`Forward`）。
属性层抽查形状 numel 与行列主序连续性、dtype 名往返与字节长度、reshape 守恒、二维分片划分；模糊层对格式识别、算子档案解析、枚举名解析、小端定长读取回灌种子语料与变异字节；端到端层跑随仓档案装配 → 活动适配绑定 → 算子配置灌入 → L2MF 往返 → 桩内核图指令 VM 派发整条回路；主机参考内核数值核对（matmul / add / sub / mul / scale / sqrt / recip / maximum / silu / rms_norm / layer_norm / softmax / gelu / embedding 查表，F16 等不支持精度显式拒绝），反传对拍覆盖矩阵乘 / 归一化 / softmax / embedding 与全部元素族；SGD 耦合衰减 / 动量首步与 AdamW 首步数值对拍；采样贪心平局 / top-p 窄核 / 跨阈值保留 / top-k 截断 / 温度地板回退 / 种子可复现；L2MF 数值 / 形状 / 元数据存活、字节翻转被校验和检出、坏魔数 / 截断 manifest 拒绝，safetensors 往返与越界偏移拒绝；注册表抽象层（`nn` / 流水 / 优化器只面向 `KernelRegistry` trait）、跨后端容差对拍比对器与双跑 harness、参考档装配桥、算子 `adjoint` 反向钩子、优化器经注册表派发参数更新、量化块元信息与去量化由 `QuantCodec` 注册表派生；图 IR 访问者模式：算子族计数只读遍历、死分支整图消除，经 `VisitorPass` 接入既有 Pass 流水线，新增优化不改 `Node` 结构；bench 层在 release 下计时形状算术、算子档案解析、按名选核、权重分片、KV 分配回收、格式识别、采样抽取、格式往返、优化器步长九个纯逻辑入口，暖身后防优化采样，报 min/mean 与 p50/p95/p99/p999 分位及 ops/s、GiB/s 吞吐；iai 层同口径跑形状算术、档案解析、按名选核、格式识别、采样抽取、格式往返六个入口，固定轮次无暖身，报 min/median/mean/max 与标准分位档位；覆盖率层登记九个纯逻辑边界场景并按配置行覆盖下限做计数、比例与裁决纯函数；testkit `baseline` 模块解析基准报告行、TSV 建档并按预登记容差比例裁决延迟 / 吞吐回归，xtask `bench` 阶段复用同一套纯函数完成首跑建档与回归比对。
测试统一走自研 `rstest!` / `bench_case!`（lib）与 `bench!` / `iai!`（testkit）宏登记，无裸 `#[test]`；用例编排由随仓档案 `.cargo/testkit/test.toml` 声明式驱动——执行体按名登记一次，形状 / 格式 / 算子名 / 轮次 / 暖身 / 种子 / 抽样数与工作量口径全部写档案，**加一条 `[[cases]]` 即加一个测试**（bench / iai / prop / fuzz 四层各有唯一档案驱动入口，运行期读档，`LLM_TEST_ARCHIVE` 可指向外部档案）；`rstest!` / `bench_case!` 原语留在主 crate `src/test.rs`（lib 内部测试树与外置 testkit 经 `use llm::rstest;` 复用），`bench!` / `iai!` 与跨层 harness 外置到工作区成员 `testkit/`（单向依赖 llm），分层为：`gate` 配置单源（门禁口径 `.cargo/testkit/gate.toml` + 用例编排档案 `.cargo/testkit/test.toml` + fuzz 口径档案 `.cargo/testkit/fuzz.toml` 在此装配为 typed 结构，路径经根清单 `[package.metadata.paths]` 的 `gate_archive` / `test_archive` / `fuzz_archive` 锚点解析，共用键白名单 / 缺省回退 / 不变量校验同一套解析纪律，层 ↔ 执行体闭集在解析期校验）、`baseline` 基线归档（报告行解析、TSV 建档与容差回归裁决纯函数）、`unit` 主机 CPU 夹具（存储 / 连续视图构造与随仓档案装载，路径回查 `archive_paths` 锚点）、`cases` 两 harness 共用的基准边界夹具（统一实现 `Boundary` 契约）、`measure` 防优化采样、分位汇总、吞吐换算与 bootstrap 置信区间 / A/B 裁决原语、`prop` 确定性种子属性引擎（不变量抽查，失败按种子复现）、`fuzz` 任意字节 harness 契约 + 种子语料回灌与确定性变异、`e2e` 档案 → 画像 → 上下文 → 调度器 → 图 → VM 装配回路、`bench` release wall-clock 计时基准（`#[ignore]`，经 xtask `bench` 阶段触发）、`iai` 确定性基准（`#[ignore]`，`iai_` 前缀，经 xtask `iai` 阶段过滤器触发）、`cov` 覆盖率场景登记与阈值裁决（行覆盖统计本体走 xtask `cov` 阶段外部 llvm-cov）。外置 harness 用例装在各自 `mod tests` 内 `cfg(test)` 编译，主 crate 内部夹具仅随 `cfg(test)` 装配；`gate` / `baseline` 与 harness 同属 testkit 工具层，不进生产 lib。门禁口径缺档回退内置默认并在启动期校验不变量；基准轮次仍允许环境变量临时覆写，env 优先于档案。libfuzzer 进程、llvm-cov 产物解析与场景到源码行回挂、设备侧真实执行留 P2。

## 7. 边界与后续（P2）

以下在骨架中是 trait 适配点 / 结构占位，未接真实实现：

- 各 framework 的原生句柄、FFI 与内核注册：`FrameworkRegistry::from_archives` 按两份档案条目装配，七主栈 feature 为编译门控（`cuda/metal/opencl/sycl/vulkan/rocm/musa`），子能力位从属主栈；后续按栈经 `dep:` 挂 optional 依赖（cuda→cudarc，metal→objc2-* + block2，opencl/sycl/vulkan/rocm/musa→libloading），Apple 绑定收 target 段别名，补运行时探测、上下文/队列/缓冲句柄与真实内核；
- 设备侧 / BLAS / 厂商加速内核及其设备/精度分派（主机 CPU 参考 oracle 内核已落地：matmul / add / sub / mul / scale / sqrt / recip / maximum / silu / rms_norm / layer_norm / softmax / gelu / embedding，泛型标量 F32/F64，经 `Kernel` 抽象注册为参考档回退）；
- 量化身份轴仍封闭：`DType` 枚举变体与 `as_str` / `from_name` 名称表是类型身份锚点；块布局 / 位宽 / 标量字节 / 解包已归 `QuantCodec` 注册表，新增打包格式补 codec 条目即可，枚举与名称表仍需登记一行；窄化精度（f16/bf16/fp8）与量化类型不进标量栈，主机标量解码在参考边界显式拒绝；
- 微缩放 4-bit（MXFP4 / NVFP4）未登记：二者元素均为 E2M1，MXFP4 每 32 值配一个 E8M0 纯指数块尺度，NVFP4 每 16 值配一个 E4M3 块尺度并叠一个 FP32 全局尺度；属 Blackwell / MI350 世代 W4A4 激活—权重格式，目标平台无对应内核，留待 E2M1 规格解码与双重量化回灌链路落地后再补 codec 条目；
- mmap 零拷贝视图构造与单张量懒加载（当前走主机字节段往返；L2MF FNV-1a32 条目校验和、最小 JSON 子集编解码已落地）；
- 优化器逐元素张量更新已闭环：SGD 耦合衰减 / 动量缓冲 / Nesterov、AdamW 矩估计 / 偏差校正 / AMSGrad / 预条件 / 解耦衰减经注册表派发；剩余参数分组、多上游梯度逐元素累加、状态持久化到检查点留后续；
- 采样贪心 / top-p 数值实现已落地；min-p、温度惩罚 / 重复惩罚等 logits processor 与分词器词表（BPE / 词表文件）留适配点；
- 分布式通信后端（NCCL/HCCL/XCCL/MPI/共享内存）；
- 引擎前向 logits 产出与 stop-token 闭环（调度 / 采样状态机已落地，真实 token 产出属设备执行冻结边界）、KV 块池容量按显存 − 权重 − 激活推算（当前给固定下限）；
- GGUF KV 段与张量表解析（魔数 / 版本 / 对齐骨架在位，类型化元数据段留适配点）、检查点 `CheckpointIo` 编解码（快照内容结构在位，持久化格式留适配点）；
- 反向图同一输出多上游梯度的逐元素累加（当前保留首份，累加由注册内核完成）、图编译产物缓存复用（当前每次构造执行器）；
- 算子签名派生布局集合 / 形状下界（当前空集合放行）、FP8 / 量化容差上界实测校准（当前保守宽限放行）、归一化 / 线性层 bias 参数；
- 参数形状与待加载权重一致性断言（当前 `validate_shapes` 空钩子，模块树回填按名匹配后由后端 Kernel 写入前补齐）、上下文显存上限探测（当前给固定上限，真实值由引擎显存利用率探测回填）；
- 错误与门禁提示按运行时环境语言渲染（错误 → 消息键/参数映射、环境语言自动解析、字典解析结果缓存、目录由配置层覆盖留 P2；占位符插值已由 `render` 落地；`FrameError::Display` 暂走内置英文口径）；
- 装配现状与待决：参考档回退内核仅在 `pipeline::assemble_dispatcher` 单一装配桥登记，是否默认挂进所有生产上下文由后端接入阶段按策略决定；容差比对器落在 lib `reference::compare`，双跑编排在 testkit `verify`；`OpDef` 暂不携带 adjoint 声明名，反向钩子只挂运行时 `Operator` trait。
- xtask 已接成依赖 lib 与 testkit 的 workspace bin（提示文案走 `llm::std::toml::render`）；`bench` 阶段捕获报告行经 testkit `baseline` 模块建档并比对回归（告警不阻断，归档写入失败不阻断）；阈值与轮次经 testkit `gate` 从 `.cargo/testkit/gate.toml`（清单锚点 `gate_archive`）注入；库成员（llm / testkit）由 runner 按根 manifest `[workspace] members` 枚举进入 orphans 阶段，typos 目录参数覆盖 `src` / `xtask` / `testkit`；分类/工具名改读自有 TOML 注册表留 P2，当前阶段表自洽校验只查 id 唯一与字段非空。
