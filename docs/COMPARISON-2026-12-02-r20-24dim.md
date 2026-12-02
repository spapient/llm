# 四仓源码级 r20 重评：`/Users/fei/Documents/llm` 主仓与 `llm·old` / `llm.u` / Burn 对照（2026-12-02）

> **基线声明**：本报告只以 2026-12-02 当前磁盘快照重新取证、源码扫描和门禁复跑；**不沿用 r11–r19 分数**。源码定义、Cargo feature、TOML 档案、目录名、测试桩、注释计划、未提交改动分别裁决。feature 门控、目录存在、测试装配和文档计划不计作生产后端激活；未在本机构建/运行的后端能力标 `unknown`，不外推为真机可用、数值正确或性能达标。
>
> **证据等级**
> - `confirmed`：本轮源码、配置或运行日志直接表达且路径/符号可回链。
> - `inferred`：由多个已确认结构推出，但缺少运行时观测或生产装配闭环。
> - `unknown`：本轮未复跑、缺少设备/库/链路证据，或证据停在契约/桩位。

## 0. 结论先行

| 仓库 | HEAD | 等权和 /24 | 等权均值 | 加权点积 /100 | 加权均值 | r20 定位 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| llm·new / 主仓 | `e214f0c` | 119 | 4.958 | **493** | **4.93** | 单 crate 分层、TOML 档案、Trait 契约、Host 参考注册表、权重格式/量化元信息、自研 testkit 骨架清晰；默认与 `backends-all` 门禁全绿，但推理闭环、损失/指标/数据集、真实服务、常驻设备队列与厂商内核回读仍是主要赤字 |
| llm·old | `d7fe181f` | 152 | 6.333 | **627** | **6.27** | 旧厚栈训练、自动微分、优化器、损失、数据集、HTTP 服务、NN/算子/分词器/拓扑端口更完整；本轮门禁全绿；真机设备、跨后端一致性和性能未在本报告测量 |
| llm.u | `cf4e8fe` | 133 | 5.542 | **547** | **5.47** | 多后端目录、训练/执行/服务/RL/检查点端口较多，Host 与 FFI 混合；check/test/clippy 通过但格式门未过，真机激活、常驻设备链路和服务 HTTP 成熟度证据有限 |
| Burn | `c81a904` | 211 | 8.792 | **857** | **8.57** | 通用框架覆盖最宽：NN、训练、优化、损失、指标、数据集、后端、IR、通信、Store、Remote 均成体系；本轮只复跑 `burn-core`，全工作区与 CUDA/WGPU/ROCm/Metal 真机状态保持 `unknown` |

**一句话排序**：架构收敛、依赖瘦身、配置画像和测试组织方向上主仓最干净；工程成熟度、训练闭环、模型层广度和生态覆盖上 Burn 显著领先；旧厚栈仓在已落地训练/推理/拓扑链路上仍高于主仓；llm.u 的端口广度与运行成熟度之间仍有明显落差。

### 0.1 r20 相对 r19 的关键变化

- 主仓 HEAD 从 r19 工作树状态推进到干净工作树 `e214f0c`；源码 `.rs` 107 个、38,396 行；默认测试 **630 passed / 0 failed / 8 ignored**，`backends-all` 测试 **512 passed / 0 failed / 6 ignored**。
- 主仓 `check` / `clippy` / `fmt` / `test` 与 `backends-all` 编译/测试均为 exit 0；r19 的 xtask 格式漂移在当前快照已闭合。
- 旧仓与 llm.u 本轮重新复跑门禁：旧仓 **3,122 passed / 0 failed / 21 ignored**，llm.u **846 passed / 0 failed / 28 ignored**；llm.u 格式门仍 exit 非零。
- Burn 本轮仍只复跑 `burn-core`：**114 passed / 0 failed / 3 ignored**；全工作区、CPU/CUDA/WGPU/ROCm/Metal/CubeCL 后端与真机性能未复跑。

## 1. 身份卡、规模基线与门禁

### 1.1 本轮源码度量

计数口径：剔除 `target/`；`.rs` 文件、源码行、`rstest!` / `#[rstest]`、裸 `#[test]` 文本、`unsafe` 词频、Markdown 与 CI workflow 均由脚本扫描。主仓测试入口是自研 `rstest!` 宏，宏内部展开为标准 `#[test]`；文本计数不等同业务裸测试。

| 仓库 | dirty | manifest | `.rs` | 源码行 | 自研 rstest 入口 | 裸 `#[test]` 文本 | unsafe 词频 | markdown | CI workflow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llm·new | 0 | 4 | 107 | 38,396 | 667 | 8 | 63 | 49 | 1 |
| llm·old | 222 | 23 | 583 | 165,187 | 0 | 468 | 171 | 118 | 3 |
| llm.u | 174 | 15 | 349 | 104,789 | 0 | 1,128 | 558 | 59 | 1 |
| Burn | 0 | 66 | 1,989 | 490,469 | 107 | 6,758 | 263 | 135 | 9 |

### 1.2 门禁实测

#### 主仓 `/Users/fei/Documents/llm`

| 门 | 命令 | r20 结果 |
| --- | --- | ---: |
| 工作区编译 | `cargo check --workspace --all-targets` | **exit 0** |
| Clippy | `cargo clippy --workspace --all-targets` | **exit 0** |
| 格式 | `cargo fmt --all --check` | **exit 0** |
| 工作区测试 | `cargo test --workspace` | **630 passed / 0 failed / 8 ignored** |
| 七特征编译 | `cargo check --features backends-all --all-targets` | **exit 0** |
| 七特征测试 | `cargo test --features backends-all` | **512 passed / 0 failed / 6 ignored** |

运行日志：`/tmp/r20-main-check.log`、`/tmp/r20-main-clippy.log`、`/tmp/r20-main-fmt.log`、`/tmp/r20-main-test.log`、`/tmp/r20-main-backends-check.log`、`/tmp/r20-main-backends-test.log`。

#### llm·old `/Users/fei/code/llm`

| 门 | 命令 | r20 结果 |
| --- | ---: |
| 编译 | `cargo check --workspace --all-targets` | exit 0 |
| 格式 | `cargo fmt --all --check` | exit 0 |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0 |
| 测试 | `cargo test --workspace` | **3,122 passed / 0 failed / 21 ignored** |

#### llm.u `/Users/fei/code/llm.u`

| 门 | 命令 | r20 结果 |
| --- | ---: |
| 编译 | `cargo check --workspace --all-targets` | exit 0 |
| 格式 | `cargo fmt --all --check` | **exit 非零**；`crates/device/src/backend/ffi.rs:317` 三元表达式行宽/换行差异 |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0 |
| 测试 | `cargo test --workspace` | **846 passed / 0 failed / 28 ignored** |

#### Burn `/Users/fei/code/burn`

本轮只复跑 `burn-core`：`cargo test -p burn-core` **114 passed / 0 failed / 3 ignored**。全工作区编译、全量测试、CPU/CUDA/WGPU/ROCm/Metal/CubeCL 真机后端、数值一致性和性能基准均为 `unknown`。

## 2. 后端激活分层裁决

| 层级 | 裁决口径 |
| --- | --- |
| L1 编译接入 | Cargo feature / workspace 依赖可被编译；只证明源码分支可达。 |
| L2 档案/桥源码 | TOML 档案、FFI 类型、工厂、内核映射和桥实现静态在位。 |
| L3 本机上下文 | 测试或探针在本机建立到设备/库的句柄；仅证明该环境可枚举或加载。 |
| L4 内核回读 | 厂商内核实际执行并把输出回传 Host 对拍通过。 |
| L5 常驻设备/队列 | 设备常驻张量、命令队列生命周期、异步依赖、跨后端内存语义和一致性/性能证据。 |

### 2.1 主仓后端现状

- `confirmed`：native/reference 参考栈常驻编译；Dispatcher 可按精确键 + 族回退登记内核；`cuda`、`metal`、`opencl`、`sycl`、`vulkan`、`rocm`、`musa` 七个主栈 feature 在 `Cargo.toml:42-61` 声明，`backends-all` 可编译。
- `confirmed`：`cuda_factory`、`metal_factory`、`musa_factory`、`opencl_factory`、`sycl_factory`、`vulkan_factory` 静态导出；ROCm 只有 HIP 驱动探测/端口档案，未导出 L4 工厂。
- `confirmed`：Metal 探针/固件/句柄测试在本机通过；OpenCL 库加载、探针、句柄、固件、生产装配、SGEMM/HGEMM 对拍用例在日志中通过。
- `conditional`：CUDA、MUSA、SYCL、Vulkan 的矩阵乘/装配测试以 `context().is_none() → return` 跳过；本轮日志中的 `ok` 不能证明这些栈在当前 macOS 环境建立了设备上下文或执行了厂商内核。
- `unknown`：除已观测的 Metal/OpenCL 路径外，其余栈的 L4 回读、L5 常驻设备队列、异步同步、数值边界和性能均未测量。
- `confirmed`：基础 `metal` 与 `metal-mps` 是两个子能力档；MPS 工厂受 `metal-mps` 约束，不能把基础 Metal 编译等同于 MPS 内核激活。

### 2.2 对照仓后端现状

- `llm·old`：`crates/prof/src` 下存在 CPU、Intel OpenCL/CL 源码、Metal `.metal`、NVIDIA CUDA `.cu`、MUSA `.cu`、Ascend C++ 端口；本轮未在 macOS 对这些 GPU 栈做真机内核回读。
- `llm.u`：`crates/device/src/backend` 下存在 CUDA、Metal、Intel OpenCL/SYCL、MUSA/ROCm/BLAS/NPU 与 FFI 封装；真机句柄、内核回读和常驻设备语义保持 `unknown`。
- `Burn`：源码覆盖 CPU/Flex、CUDA、WGPU（Vulkan/Metal/DX12/OpenGL/WebGPU 入口）、ROCm、CubeCL；本轮只复跑 core，后端 runtime 初始化、设备枚举、内核执行与跨后端一致性保持 `unknown`。

## 3. 固定 24 维评分

### 3.1 权重

固定权重向量：`[3,7,12,6,4,2,2,2,2,1,1,3,14,3,9,3,4,4,3,2,4,4,3,2]`，合计 **100**。

### 3.2 评分矩阵（1–10）

| # | 维度 | 权重 | 主仓 | old | u | Burn |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 张量类型 | 3 | 7 | 8 | 7 | 10 |
| 2 | 后端广度 | 7 | 5 | 5 | 6 | 9 |
| 3 | 执行成熟度 | 12 | 4 | 5 | 6 | 9 |
| 4 | 算子覆盖 | 6 | 5 | 7 | 7 | 10 |
| 5 | NN 层 | 4 | 5 | 7 | 7 | 10 |
| 6 | 自动微分 | 2 | 5 | 7 | 7 | 10 |
| 7 | 优化器 | 2 | 5 | 7 | 7 | 9 |
| 8 | 调度训练 | 2 | 3 | 8 | 7 | 10 |
| 9 | 损失 | 2 | 1 | 8 | 6 | 8 |
| 10 | 指标 | 1 | 1 | 5 | 3 | 10 |
| 11 | 数据集 | 1 | 1 | 6 | 3 | 10 |
| 12 | 序列化 | 3 | 7 | 7 | 6 | 9 |
| 13 | 推理服务 | 14 | 3 | 7 | 3 | 7 |
| 14 | 分布式 | 3 | 2 | 5 | 3 | 8 |
| 15 | 量化精度 | 9 | 5 | 6 | 6 | 8 |
| 16 | 随机数 | 3 | 4 | 5 | 5 | 8 |
| 17 | 内核 DSL | 4 | 4 | 6 | 6 | 9 |
| 18 | 架构 | 4 | 8 | 7 | 7 | 10 |
| 19 | 测试门禁 | 3 | 8 | 8 | 6 | 8 |
| 20 | 生态文档 | 2 | 5 | 6 | 5 | 9 |
| 21 | unsafe | 4 | 7 | 6 | 4 | 8 |
| 22 | 依赖 | 4 | 9 | 7 | 6 | 7 |
| 23 | 图 IR/形状 | 3 | 7 | 6 | 6 | 9 |
| 24 | 自研测试框架 | 2 | 8 | 3 | 3 | 6 |
|  | **加权总分** | **100** | **493** | **627** | **547** | **857** |

### 3.3 加权明细

| # | 维度 | 权重 | 主仓 | old | u | Burn |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 张量类型 | 3 | 21 | 24 | 21 | 30 |
| 2 | 后端广度 | 7 | 35 | 35 | 42 | 63 |
| 3 | 执行成熟度 | 12 | 48 | 60 | 72 | 108 |
| 4 | 算子覆盖 | 6 | 30 | 42 | 42 | 60 |
| 5 | NN 层 | 4 | 20 | 28 | 28 | 40 |
| 6 | 自动微分 | 2 | 10 | 14 | 14 | 20 |
| 7 | 优化器 | 2 | 10 | 14 | 14 | 18 |
| 8 | 调度训练 | 2 | 6 | 16 | 14 | 20 |
| 9 | 损失 | 2 | 2 | 16 | 12 | 16 |
| 10 | 指标 | 1 | 1 | 5 | 3 | 10 |
| 11 | 数据集 | 1 | 1 | 6 | 3 | 10 |
| 12 | 序列化 | 3 | 21 | 21 | 18 | 27 |
| 13 | 推理服务 | 14 | 42 | 98 | 42 | 98 |
| 14 | 分布式 | 3 | 6 | 15 | 9 | 24 |
| 15 | 量化精度 | 9 | 45 | 54 | 54 | 72 |
| 16 | 随机数 | 3 | 12 | 15 | 15 | 24 |
| 17 | 内核 DSL | 4 | 16 | 24 | 24 | 36 |
| 18 | 架构 | 4 | 32 | 28 | 28 | 40 |
| 19 | 测试门禁 | 3 | 24 | 24 | 18 | 24 |
| 20 | 生态文档 | 2 | 10 | 12 | 10 | 18 |
| 21 | unsafe | 4 | 28 | 24 | 16 | 32 |
| 22 | 依赖 | 4 | 36 | 28 | 24 | 28 |
| 23 | 图 IR/形状 | 3 | 21 | 18 | 18 | 27 |
| 24 | 自研测试框架 | 2 | 16 | 6 | 6 | 12 |
|  | **合计** | **100** | **493** | **627** | **547** | **857** |

## 4. 分仓强项、赤字与证据锚点

### 4.1 主仓 llm·new

#### 已确认强项

- **张量/存储/形状层骨架完整**：`src/tensor.rs:17` `TensorView` 持有 `Arc<Storage>`、`Shape`、`Strides`、`MemoryLayout`、`DType`、`DeviceId` 和 `elem_offset`；`src/storage.rs` 提供 `MemoryBlock` trait、Unix mmap 块和 Owned/Slice/Foreign 存储分类；`src/std/shape.rs` 做元素数溢出检查、行主/列主序和布局推导。
- **中立契约与注册表解耦**：`src/contract.rs` 定义 `ExecutionContext`、`ExecutableKernel`、`Communicator`、`Operator`、`Kernel`、`KernelSelector`、`KernelRunner`、`KernelRegistry`；`src/registry.rs:86` `Dispatcher` 双轨登记精确键、族回退、按名候选与策略链。
- **算子档案与 Host oracle 在位**：`src/prof/operator.rs` 的 `OpKind` 覆盖 GEMM/GEMV、逐元素、归一化、激活、注意力、RoPE、Embedding、门控、TopK、量化/反量化、集合通信和 `Custom(String)`；`src/reference.rs` 注册 16 个 Host 参考内核。
- **NN/训练基础契约**：`src/nn/kind.rs` 与 `src/nn/layers.rs` 覆盖 Linear、Embedding、RmsNorm、LayerNorm、Softmax、Gelu、GatedMlp、Sequential、Residual 和 Custom；`src/train/autodiff.rs` 有 `GradGraph`、`GradNode`、叶子参数与反传；`src/train/optimizer.rs` 有 SGD 与 AdamW；`src/train/checkpoint.rs` 有 `Checkpoint` 与 `CheckpointIo` 契约。
- **图 IR 与 Tile DSL 有明确良构收口**：`src/graph.rs:39` `Graph` 持节点、边、常量、输入输出；`Pass`/`NodeVisitor`/`VisitorPass` 在位；`src/tile/dsl.rs:103` `TileLowering` trait 定义硬件无关 TileKernel 到 `CompiledKernel` 的下降契约。
- **测试组织是主仓最大工程亮点**：`src/test.rs:23` 自研 `rstest!`，`src/test.rs:37` `bench_case!`；`testkit/src/lib.rs` 分层提供 gate、baseline、unit、cases、measure、rng、prop、shrink、corpus、fuzz、e2e、bench、iai、cov、mutate、verify；`.cargo/testkit/test.toml` 登记 36 条 bench/iai/prop/fuzz 用例。
- **依赖面极瘦**：生产依赖仅 `toml`；CUDA/Apple/各栈绑定均为 optional feature，`Cargo.toml:14-35`。

#### 关键赤字

- **推理闭环未闭合**：`src/engine/mod.rs:157` `step()` 调度、分配/回收 KV 后，`src/engine/mod.rs:167-169` 明确把 logits、采样、decode 回填标为 P2，当前 `outputs = Vec::new()`；`src/cli/cmd.rs:34-59` 只有 Version/Devices/Profile/Operators 只读检视命令，无 run/serve/train。
- **训练侧业务链缺口**：未发现独立 Loss、Metric、Dataset/DataLoader 生产模块；Tokenizer 只在 `src/engine/tokenizer.rs:5-11` 留契约；Autodiff 只覆盖已挂 adjoint 的有限算子族；Optimizer 状态按参数名存 HashMap，参数分组和状态持久化未落地；CheckpointIo 未见具体文件系统实现。
- **后端仍是 Host 切片桥**：现有桥输入输出以 Host f32/f16 切片经统一 C ABI 调用并回到 Host `Storage`；不等同设备常驻张量、命令队列生命周期、异步依赖和跨后端内存语义。
- **IR/DSL 未接到厂商发射**：Tile lowering trait 和 `CompiledKernel` 在位，但未看到 CUDA/Metal/OpenCL/Vulkan/SYCL 的厂商 lowering、SPIR-V/MSL/Cubin/PTX 产物注册和真实内核发射闭环。
- **打包量化运行边界有限**：`DType` 含 Q8_0/Q4_0/Q4_K/Q6_K/Q4_1/Q5_0/Q5_1/Q8_1/Q2_K/Q3_K/Q5_K/Q8_K，但打包类型 Host f64 解码受限，设备量化内核覆盖有限。

### 4.2 llm·old

#### 已确认强项

- **模型与训练栈最厚**：`crates/nn/src` 含 attention、conv、deconv、recurrent、pool、rope、embed、norm、softmax、activation 等 36 个源文件；`crates/train/src` 含 backprop、checkpoint、dataset、loss、optimizer、rng、session、learner、pool、distill/RL 相关模块。
- **损失/指标/数据集闭环多于主仓**：`crates/train/src/loss.rs:134` 起有 cross entropy、argmax hits、MSE、BCE、Huber、hinge、log prob、entropy、advantage、policy loss、GRPO、KL/蒸馏；`crates/train/src/dataset.rs:196` 有 `Dataset` trait，`Loader`/`Batch` 实现批采样和迭代器。
- **服务端口真实到 TCP 监听**：`crates/serve/src/http.rs:63` `TcpListener::bind`，`:86` `serve_once`，`:96` `serve` 阻塞 accept 循环；另有 endpoint、frame、model、speculate、decode attention kernels。
- **并行拓扑/分片计划在位**：`crates/shard/src/topology.rs` 定义 DP/TP/PP 三维拓扑、rank 编码与通信组；`placement.rs` 做层归属和权重分片形状/范围；`tiling` 拒绝不可整除分片。
- **门禁成熟**：本轮 check、fmt、clippy、test 全绿，3,122 条测试通过。

#### 主要保留项

- 本轮未测量 CUDA/Metal/OpenCL/MUSA/Ascend 的真机句柄、内核回读、常驻设备队列和性能；拓扑/分片计划不等于真实进程通信闭环。
- 468 个裸 `#[test]`，未采用主仓式 TOML 档案测试框架；工程结构偏厚，单仓职责边界不如主仓收敛。
- 工作树 222 项未提交改动，本报告只按当前工作树取证，不把未提交状态当作已发布能力。

### 4.3 llm.u

#### 已确认强项

- **多后端目录与 FFI 面宽**：`crates/device/src/backend` 含 cuda、metal、intel/opencl、intel/sycl、blas、musa、rocm_ops、npu、gpu、serving 和 ffi；`crates/exec`、`crates/kernel`、`crates/graph`、`crates/engine`、`crates/serve`、`crates/train` 分层明确。
- **训练/优化/检查点/卸载在位**：`crates/train/src/optim.rs` 有 SGD 与 Adam；`trainer.rs` 有 Session、Adam 状态、梯度累积、学习率/裁剪/同步；`checkpoint.rs` 有 save/restore/write/read；`offload.rs` 描述设备常驻权重、设备 Adam、半精度缓存刷新和 fp8 观测。
- **服务 facade/契约较多**：`facade.rs` 有 submit/poll/cancel；`openai.rs` 有 ChatRequest/Message/ChatResponse；`health.rs`、`token.rs`、`detokenize.rs`、`assemble.rs`、`ensemble.rs`、`router.rs` 在位。
- **Graph/执行/RL 端口**：`crates/graph/src` 有 contract、ir、lower、fuse、sheet、reference；`rl.rs` 有 rollout、importance ratio、objective、GAE、REINFORCE/GRPO baseline。

#### 主要保留项

- `crates/serve/src/server.rs:3-7` 明确 HTTP 层需要 axum/tokio，当前只提供请求路由纯逻辑；服务运行时闭环不能按生产 HTTP 服务裁决。
- 未发现通用 Dataset trait/DataLoader；`data.rs` 只有 pack/shard 工具；指标模块很少。
- Autograd 是模型特定 `Grads`/`back.rs` 路径，不是通用张量计算图反传框架。
- 格式门未过；558 处 `unsafe` 词频和 FFI 混合边界需要更细的内存安全审计；真机后端激活、数值一致性和性能为 `unknown`。

### 4.4 Burn

#### 已确认强项

- **框架生态覆盖最宽**：源码包含 `burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard` 等体系化 crate。
- **NN/损失/指标/数据集/优化器成体系**：`burn-nn/src/modules` 覆盖 Linear、Embedding、Conv、Pool、Norm、RNN/LSTM/GRU、Attention、RoPE、Dropout 等；`burn-nn/src/loss` 含 cross entropy、MSE、BCE、Huber、KL、CTC、RNNT、triplet、margin、smooth L1、LP 等；`burn-train/src/metric` 含 AUC/PR 等指标；`burn-dataset/src` 有 base、iterator、in-memory、dataframe、vision/NLP/audio、transform、sampler、shuffle；`burn-optim/src/optim` 有 SGD、Momentum、Adam、AdamW、AdaGrad、AdaFactor、LAMB、Lion、Muon、RMSProp、LBFGS、Adan 等。
- **后端与 DSL 抽象成熟**：`burn-cubecl` 作为统一 CubeCL 后端，CPU/CUDA/WGPU/ROCm 类型共享同一后端类型；`burn-wgpu` 文档列出 Vulkan/Metal/DX12/OpenGL/WebGPU；`burn-ir` 与 CubeCL 提供内核/IR 层。
- **Remote/通信有客户端/服务端/Transport 结构**：`burn-remote/src/client`、`server`、`transport/websocket`、`transport/iroh`、`shared`、`burn-communication` 提供通道、会话、任务、传输与鉴权结构。
- **测试与文档体量厚**：66 个 manifest、1,989 个 `.rs`、135 个 Markdown、9 个 CI workflow；本轮 core 测试 114 passed。

#### 主要保留项

- 本轮只跑 `burn-core`，未复跑全工作区；CUDA/WGPU/ROCm/Metal/CubeCL/Flex/CPU 真机初始化、内核执行、跨后端一致性、自动化调优和性能基准均为 `unknown`。
- 评分按源码体系与已复跑 core 门限定档，不把仓库内测试/示例装配推断为本机生产后端激活。

## 5. 逐维裁决说明

### 5.1 主仓逐维

| # | 维度 | 分数 | 裁决 |
| --- | --- | ---: | --- |
| 1 | 张量类型 | 7 | `TensorView`/`TypedTensor`/Storage/Shape/Strides/Layout/DType/DeviceId 静态完整；非 CPU `Storage` 只登记 Foreign opaque，设备常驻生命周期未成型。 |
| 2 | 后端广度 | 5 | 七主栈 feature + 档案/工厂/桥源码在位；本机仅观测到 Metal/OpenCL 较明确路径，其余栈 L3/L4 多为跳过或 unknown，ROCm 无 L4 工厂。 |
| 3 | 执行成熟度 | 4 | Dispatcher、VM Executable、Pipeline forward、参考内核和 Host 桥在位；但 Engine.step 空输出，无端到端 logits→sample→decode，设备队列/异步/一致性未闭合。 |
| 4 | 算子覆盖 | 5 | OpKind 枚举宽，但 Host 参考内核落地 16 个；Attention、RoPE、TopK、Quantize/Dequantize、集合通信未见对应参考内核装配。 |
| 5 | NN 层 | 5 | 基础线性/嵌入/归一化/激活/门控/序列/残差在位；缺 Conv、RNN/LSTM/GRU、复杂注意力和完整模型组合层。 |
| 6 | 自动微分 | 5 | GradGraph 记录边/叶子/根/反传和梯度累加；反传规则只覆盖有限 adjoint 族，非通用张量图反传。 |
| 7 | 优化器 | 5 | SGD（动量/阻尼/衰减/Nesterov）与 AdamW 在位；参数分组、状态持久化、分布式状态分片未落地。 |
| 8 | 调度训练 | 3 | Scheduler 有 FCFS/Priority/CacheAwareLongestPrefix、KV 分配回收；但无 epoch 训练循环、loss/metric/dataset 链路，Engine 不产 token。 |
| 9 | 损失 | 1 | 源码内未发现独立损失算子或损失层；autodiff 注释提到根 loss，不是已实现损失计算。 |
| 10 | 指标 | 1 | 未发现训练指标体系；`weight::Metrics` 是权重体积/无损/压缩比统计，不是分类/回归/序列指标。 |
| 11 | 数据集 | 1 | 未发现 Dataset/DataLoader/Batcher；训练输入链路未接数据源。 |
| 12 | 序列化 | 7 | FormatKind 含 L2m/SafeTensors/GGUF/Torch/Numpy；codec registry、detect、read_file、write 和 roundtrip 测试在位；训练 checkpoint Io 仍只是契约。 |
| 13 | 推理服务 | 3 | Engine/Scheduler/Sampler/Pipeline 骨架在位，但 step 输出空 Vec，CLI 无 run/serve/train，无 HTTP/RPC 服务端。 |
| 14 | 分布式 | 2 | 集合通信 OpKind、Communicator/P2P trait、WeightBag 分片和流水线通信参数在位；无 concrete communicator、RPC、集合通信执行器或多 rank 闭环。 |
| 15 | 量化精度 | 5 | 27 个 DType 变体、QuantCodec trait、量化块元信息和压缩指标在位；打包量化 Host f64 解码受限，设备量化内核与精度验证有限。 |
| 16 | 随机数 | 4 | Sampler TopP 用可复现 xorshift64；testkit 有共享确定性 PRNG；缺通用 tensor RNG、分布采样、dropout/初始化随机数体系。 |
| 17 | 内核 DSL | 4 | Tile stmt IR、绑定/分配/循环/流水/良构校验和 lowering trait 在位；无厂商 lowering、产物格式和 GPU 发射注册。 |
| 18 | 架构 | 8 | 23 个公开模块、47 个 trait、配置档案、Dispatcher、Pipeline、Visitor/Strategy 分层清晰；单 crate 收敛度高，但执行链未闭合影响实际架构成熟度。 |
| 19 | 测试门禁 | 8 | 默认/七特征 check/clippy/fmt/test 全绿；testkit 有 prop/fuzz/bench/iai/baseline/cov/mutate 契约；真机设备门和外部覆盖率/变异执行仍未在本轮完全观测。 |
| 20 | 生态文档 | 5 | 49 个 Markdown，含架构审计、设备/存储/格式/压缩/测试/CLI 设计；用户集成、部署、模型样例和外部接口文档不足。 |
| 21 | unsafe | 7 | 63 处词频，集中在 mmap、FFI 函数指针、Send/Sync 和测试计量 allocator；未见工作区 `unsafe_code = deny` 级 lint 收口。 |
| 22 | 依赖 | 9 | 生产依赖面极瘦，后端绑定 optional；可选 FFI/Apple objc2 依赖集中在 feature 后，运行库版本与加载边界仍需 P2 固化。 |
| 23 | 图 IR/形状 | 7 | Graph 节点/边/常量/输入输出、Pass/Visitor/VM、Shape/Strides/Layout 在位；缺完整形状推导、类型推断、循环/控制流和优化 pass 落地。 |
| 24 | 自研测试框架 | 8 | 自研宏 + TOML 用例档案 + 分层 harness/基线/属性/模糊/基准/变异口径；仍依赖标准 `#[test]` 展开，跨仓 CI 外部工具链未完全固化。 |

### 5.2 对照仓评分要点

- **old**：训练、损失、数据集、HTTP 服务、NN/算子和拓扑计划是主要加分项；后端真机、分布式通信执行、测试框架现代化和依赖收敛是扣分点。
- **u**：后端目录、执行/训练/服务 facade 和 Graph/RL 端口较宽；格式门、unsafe/FFI 边界、HTTP 未落地、模型特定反传和 Dataset 缺口拉低成熟度。
- **Burn**：源码体系和生态覆盖显著领先；本轮证据边界只到 `burn-core`，后端真机与全量工作区门禁不能外推。

## 6. 未验证清单与最小验证动作

### 6.1 主仓下一步最小闭环

1. **推理闭环**：在 `Engine::step` 接入 `pipeline.forward(batch)`、logits 采样、tokenizer decode 和 finished 输出；补 CLI `run`/`serve`。
2. **训练闭环**：补 Loss、Metric、Dataset/Batcher、训练 step 与 CheckpointIo 文件落盘；把 Autodiff adjoint 从有限算子族接到 NN 层。
3. **后端 L4/L5**：对 Metal/OpenCL 之外的栈建立本机上下文测试；补齐设备常驻张量、命令队列、异步依赖、释放语义和跨后端 f32/f16 对拍。
4. **量化运行边界**：为打包量化块补 Host 解码/设备反量化路径、误差边界和 roundtrip 测试。
5. **Tile/Graph lowering**：把 TileKernel 下降到至少一个可编译厂商映像，并注册可执行 kernel；补形状/类型推导和真实优化 pass。

### 6.2 对照仓复核边界

- old/u：在目标设备复跑后端上下文、SGEMM/HGEMM/量化/注意力回读；核对未提交工作树是否应纳入发布基线。
- Burn：跑全工作区 check/test，分别初始化 CPU/Flex、CUDA、WGPU-Metal/Vulkan、ROCm 和 CubeCL，记录设备枚举、内核执行、跨后端一致性与 release 性能。

## 7. 自检台账

- **覆盖完整性**：四仓路径、HEAD、规模、门禁、24 维评分和未知边界均已列表；未跑的后端/全量测试均标 `unknown`。
- **激活混淆检查**：未把 Cargo feature、目录名、TOML 槽位、测试桩、注释计划或跳过用例写成真机后端激活。
- **负向搜索边界**：主仓 Loss/Metric/Dataset/DataLoader/HTTP/RPC 的缺口结论限定在本轮 `src/` 搜索范围；对照仓缺口只表述为该范围内未发现或证据停在契约层。
- **运行证据**：主仓默认与七特征测试计数来自本轮 `/tmp/r20-main-*.log`；old/u/Burn 计数来自本轮门禁日志；源码锚点来自当前磁盘快照。
- **分数口径**：所有分数为本轮源码/配置/可观测运行证据的综合定档，不沿用 r19 向量；加权和由固定权重重新计算。
