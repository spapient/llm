# r24 三仓 24 维源码级深度对比报告

- 生成时间：2026-12-04（Asia/Shanghai）
- 本轮快照：
  - 主仓：`/Users/fei/Documents/llm`，HEAD `8edb06bbd39663b3cda2f5404ac5be62d507606e`，提交时间 `2026-12-04T06:00:41+08:00`，提交信息 `testkit: 台账编号校正（测绘条目 D99→D100，去重 measure 字段）`；工作树含 6 项已跟踪改动、1 个删除项与 3 个未跟踪路径。
  - llm.u：`/Users/fei/code/llm.u`，HEAD `cf4e8fe37bb533c47d3bc0b5b237288001bb14f7`，提交时间 `2026-11-11T04:55:22+08:00`，dirty 174。
  - Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`，提交时间 `2026-11-22T13:06:56-05:00`，dirty 0。
- 证据边界：结论来自当前磁盘源码、TOML 档案、本机门禁日志与静态检索；本轮未 SSH 接入外部真机。feature、目录名、测试桩、README 计划、未提交 diff 均不直接计作生产激活。
- 评分口径：每维 0–10；加权总分 `Σ(权重 × 维度分)`，满分 1000，归一化为 10 分制。`unknown` 不加分；“定义存在”不等于“CLI 装配/运行时选中/真机发射”。

## 1. 第一屏结论

### 1.1 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 本轮裁决 |
|---|---:|---:|---|
| Burn | 749 | 7.49 | 多 crate 体系、张量/NN/训练/后端/IR 仍最完整；本轮 clippy 在 `-D warnings` 下失败，远程 codegen 7 例因未启动服务连接被拒，exclude 段仍有 2 条 autodiff cast 失败。 |
| 主仓 `Documents/llm` | 570 | 5.70 | 本轮新增 NN 档案装配、族门控/默认属性合并、Mamba 栈蓝图生成、档案模型装箱、参考反向内核与 testkit 参数化用例；但 CLI 仍无 `serve/run/train`，生产后端闭环与真机发射未知。 |
| llm.u | 439 | 4.39 | 训练/引擎/KV/RL/distill/offload 静态面仍较宽；HTTP 服务仅纯路由逻辑，本轮 criterion benchmark 因缺失 fixture 失败，fmt 未通过。 |

### 1.2 与上一轮 r23 的分数关系

- 主仓：r23 **5.60** → r24 **5.70**，净增 10 分，不是下降。
- llm.u：r23 **4.42** → r24 **4.39**，降 3 分，扣分来自测试门禁：benchmark 缺失 fixture 导致 `cargo test` 退出 101。
- Burn：r23 **7.52** → r24 **7.49**，降 3 分，扣分来自 clippy `-D warnings` 失败与既有测试失败集合。

### 1.3 为什么代码变多，分数不会线性上涨

本轮权重最高的几项不是“源码行数”：

- `执行成熟度` 权重 12：需要命令入口、引擎/模型/设备/内核/输出形成可观察闭环；主仓当前可验证闭环仍以 CPU native reference 为主。
- `推理服务` 权重 14：需要 CLI/HTTP 入口、accept/并发循环、真实引擎装配与外部客户端调用；主仓已有 TCP 帧和服务 trait，但命令轴未登记 `serve/run/train`。
- `后端广度` 权重 7：档案/feature 只证明后端轴存在；CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 在本机是否选中、是否发射内核、是否数值对拍，仍需真机或桥库证据。
- `量化精度` 权重 9：codec 回环存在不等于低比特 GEMM/后端内核已在生产路径对拍通过。

因此，NN 蓝图、参考反向内核、testkit 用例增加会抬升 `算子覆盖 / NN 层 / 架构 / 测试框架` 等维度，但不会自动抬高 `服务闭环、后端激活、真机执行` 这些高权重维度。

## 2. 代码量统计

排除 `target/`、`.git/`、`.idea/`、`fuzz/target/` 生成目录；Rust 行数以 `wc -l` 为准。

| 仓库 | `.rs` | Rust 行 | Cargo manifest | 非 Cargo TOML | Markdown | CI YAML | `unsafe` 词频 | 裸 `#[test]` | rstest 入口 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 163 | 73,275 | 5 | 34 | 82 | 1 | 150 | 8 | 1,489 |
| llm.u | 349 | 104,789 | 15 | 22 | 59 | 1 | 668 | 1,128 | 0 |
| Burn | 1,989 | 490,469 | 66 | 14 | 135 | 10 | 270 | 6,758 | 0 |

> 依赖条目按运行时 `[dependencies]` 解析：主仓 15 条直接运行时依赖，其中 6 条 optional；llm.u 112 条直接运行时依赖，5 条 optional；Burn 466 条直接运行时依赖，134 条 optional。该计数包含工作区 path 依赖，反映装配宽度，不等同于第三方 crates.io 条目数。

### 2.1 主仓当前目录分布

| 目录 / 区域 | `.rs` | 行数 |
|---|---:|---:|
| `src/` 根文件 | 11 | 13,792 |
| `testkit` | 20 | 8,657 |
| `src/device` | 7 | 7,782 |
| `src/nn` | 10 | 6,188 |
| `src/std` | 16 | 5,086 |
| `src/format` | 5 | 4,858 |
| `src/train` | 9 | 4,690 |
| `src/weight` | 9 | 4,353 |
| `src/cli` | 8 | 3,574 |
| `src/dtype` | 4 | 2,387 |
| `src/engine` | 8 | 2,324 |
| `src/compress` | 6 | 1,670 |
| `xtask` | 5 | 1,455 |
| `agent` | 4 | 1,321 |
| `src/tile` | 5 | 1,157 |
| `src/prof` | 5 | 1,042 |
| `src/tensor` | 4 | 801 |
| `src/shape` | 3 | 622 |
| `src/data` | 4 | 477 |
| `src/api` | 6 | 469 |
| `src/alloc` | 3 | 332 |
| `examples` | 2 | 175 |
| `fuzz` | 11 | 73 |

本轮静态计数：37 个 `OpKind` 变体（含 `Custom(String)`）、33 个已注册 `ref-*` 参考内核、27 个 DType 变体、14 个注册表 NN 族、5 个已注册线格式 codec。

### 2.2 主仓工作树未提交项

- 已跟踪改动：`docs/refactor-prompt-contract-config.md`、`src/engine/engine.rs`、`src/engine/sampler.rs`、`src/engine/scheduler.rs`、`src/reference.rs`、`testkit/src/cases.rs`。
- 删除：`src/nn/nn-design.md`。
- 未跟踪：`docs/COMPARISON-2026-12-04-r23-24dim.md`、`docs/COMPARISON-2026-12-04-r24-24dim.md`、`src/nn/README.md`。

这些未提交源码只作为当前工作树证据；未写成已发布版本能力。

## 3. 本轮门禁结果

### 3.1 门禁汇总

| 仓库 | check | fmt | clippy | test | 测试聚合 |
|---|---:|---:|---:|---:|---|
| 主仓 | 0 | 0 | 101 | 0 | 默认：1,189 passed / 0 failed / 7 ignored；`backends-all`：1,160 passed / 4 failed / 7 ignored。 |
| llm.u | 0 | 1 | 0 | 101 | 已聚合到的前置段：14 passed / 0 failed / 5 ignored；criterion benchmark 在 composite fixture 处 panic 退出 101。 |
| Burn | 0 | 0 | 101 | 101 | 全工作区远程段：1 passed / 7 failed；`--workspace --exclude burn`：738 passed / 2 failed / 2 ignored。 |

### 3.2 主仓门禁细节

- `cargo check --all-targets`：0；仅有 `rope_grad` 未使用告警，不阻断 check。
- `cargo fmt --all --check`：0。
- `cargo clippy --all-targets -- -D warnings`：101，4 个错误：
  - `src/reference.rs:2247`：very complex type，建议抽取 `type` 别名；
  - `src/reference.rs:2237`：`rope_grad` 参数 9 个，超过 7 个阈值；
  - `src/reference.rs:3969`：`rope_grad_typed` 参数 9 个，超过 7 个阈值；
  - `src/std/i18n.rs:21`：`explicit_auto_deref`。
- 默认 `cargo test --all-targets`：0；聚合 1,108 + 81 = **1,189 passed / 0 failed / 7 ignored**。
- `cargo test --features backends-all --all-targets`：101；聚合 **1,160 passed / 4 failed / 7 ignored**。
- backends-all 4 条失败：
  - `cuda_buffer_roundtrip`
  - `cuda_sgemm_idx_matches_reference`
  - `musa_buffer_roundtrip`
  - `musa_sgemm_idx_matches_reference`
- 失败断点均为 native bridge 缺失：`native::bridge("cuda" | "musa").expect("native bridge")`。这不能证明桥接源码语义错误，但也不能裁决 CUDA/MUSA 已激活。

### 3.3 llm.u 门禁细节

- check/clippy 通过；fmt 退出 1。
- `cargo test --all-targets` 在 criterion benchmark `composite` 处失败：`crates/benches/src/crit.rs:156` 读取 `{CARGO_MANIFEST_DIR}/../cli/tests/fixtures/composite_softmax.toml`，日志为 `composite fixture: Io(Os { code: 2, kind: NotFound })`；仓内未检索到该 fixture。
- 该失败属于 benchmark 夹具/路径装配问题，不等同于已运行单元测试失败，但门禁聚合仍为红。

### 3.4 Burn 门禁细节

- clippy `-D warnings` 在 `pytorch-tests` 测试中触发 11 处 `redundant field names in struct initialization`；另有多个 unused workspace dependency / missing `[lints]` 警告。
- 远程 codegen 7 例：日志为 `nothing answered after trying for 15.75s (connection refused); is the server running?`，本机未启动远程服务。
- `--workspace --exclude burn` 两条失败：`autodiff::base::cast::cast_keeps_gradient_flow`、`autodiff::checkpointing::cast::cast_keeps_gradient_flow`；panic 日志指向 WGSL validation error。

### 3.5 本轮日志回链

- 主仓：`/tmp/r24b-main-check.log`、`/tmp/r24b-main-fmt.log`、`/tmp/r24b-main-clippy2.log`、`/tmp/r24b-main-test.log`、`/tmp/r24b-main-backends-test.log`。
- llm.u：`/tmp/r24-u-check.log`、`/tmp/r24-u-fmt.log`、`/tmp/r24-u-clippy.log`、`/tmp/r24-u-test.log`。
- Burn：`/tmp/r24-burn-check.log`、`/tmp/r24-burn-fmt.log`、`/tmp/r24-burn-clippy.log`、`/tmp/r24-burn-test.log`、`/tmp/r24-burn-test-exclude-burn.log`。

## 4. 24 维评分矩阵

固定权重：张量类型 3、后端广度 7、执行成熟度 12、算子覆盖 6、NN 层 4、自动微分 2、优化器 2、调度训练 2、损失 2、指标 1、数据集 1、序列化 3、推理服务 14、分布式 3、量化精度 9、随机数 3、内核 DSL 4、架构 4、测试门禁 3、生态文档 2、unsafe 4、依赖 4、图 IR/形状 3、自研测试框架 2。

| # | 维度 | 权重 | 主仓 | 主仓加权 | llm.u | llm.u 加权 | Burn | Burn 加权 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | 6 | 18 | 5 | 15 | 9 | 27 |
| 2 | 后端广度 | 7 | 5 | 35 | 5 | 35 | 8 | 56 |
| 3 | 执行成熟度 | 12 | 5 | 60 | 4 | 48 | 8 | 96 |
| 4 | 算子覆盖 | 6 | 7 | 42 | 5 | 30 | 8 | 48 |
| 5 | NN 层 | 4 | 7 | 28 | 5 | 20 | 9 | 36 |
| 6 | 自动微分 | 2 | 4 | 8 | 4 | 8 | 9 | 18 |
| 7 | 优化器 | 2 | 5 | 10 | 5 | 10 | 8 | 16 |
| 8 | 调度训练 | 2 | 5 | 10 | 6 | 12 | 8 | 16 |
| 9 | 损失 | 2 | 6 | 12 | 5 | 10 | 8 | 16 |
| 10 | 指标 | 1 | 3 | 3 | 3 | 3 | 9 | 9 |
| 11 | 数据集 | 1 | 5 | 5 | 4 | 4 | 8 | 8 |
| 12 | 序列化 | 3 | 8 | 24 | 6 | 18 | 9 | 27 |
| 13 | 推理服务 | 14 | 4 | 56 | 2 | 28 | 5 | 70 |
| 14 | 分布式 | 3 | 3 | 9 | 3 | 9 | 8 | 24 |
| 15 | 量化精度 | 9 | 7 | 63 | 5 | 45 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 4 | 12 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 7 | 28 | 6 | 24 | 9 | 36 |
| 19 | 测试门禁 | 3 | 6 | 18 | 5 | 15 | 6 | 18 |
| 20 | 生态文档 | 2 | 6 | 12 | 5 | 10 | 8 | 16 |
| 21 | unsafe | 4 | 8 | 32 | 4 | 16 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 7 | 28 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 6 | 18 | 5 | 15 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 8 | 16 | 4 | 8 | 5 | 10 |
|  | **合计** | **100** |  | **570** |  | **439** |  | **749** |

## 5. 主仓 r24 证据链与裁决

### 5.1 本轮新增/升级面

| 面 | 证据定位 | 已确认状态 | 未闭合边界 |
|---|---|---|---|
| NN 档案装配 | `src/nn/assembly.rs:24` `assemble`；`:37` `assemble_archive`；`src/nn/spec.rs:281` `NnArchive`；`src/engine/model.rs:60` `from_archive` | 蓝图树递归解析权重袋、注册表工厂装箱、族 enabled 门控、族默认属性合并、单顶层校验均已实现。 | 权重袋与层树仍跑主机参考轨；外部真实权重、后端设备与编译产物未在此链路上激活。 |
| Mamba/MIMO 栈生成 | `src/nn/assembly.rs:177` `MambaArch`；`:256` `from_table`；`:315` `arch_from_table`；`:325` `load_shipped_model_arch`；`:413` `stack_spec`；`.cargo/nn/nn.toml` `[model]` | 可由栈超参生成 Embedding → N×MambaLayer → RmsNorm → Linear 蓝图；几何宽度、头数、投影拆分有推导函数。 | 栈几何仍是随仓最小参考几何；未接入真实 LLM 权重、tokenizer 词表与生产采样配置。 |
| 档案模型构造 | `src/engine/model.rs:49` `host_reference`；`:88` `host_reference_archive`；`:100` `from_shipped_archive` | 可装载随仓 `.cargo/nn/nn.toml` / `module.toml`，经注册表装箱为 `AssembledModel`。 | `host_reference_*` 固定 CPU native；`from_archive` 虽接受外部注入的 `Dispatcher/Context`，但当前 CLI 没有上层画像装配入口。 |
| 参考反向内核 | `src/reference.rs:1429` `attention_grad`；`:1576` `matmul_grad_a/b`；`:1645` `rms_norm_grad`；`:1685` `layer_norm_grad`；`:1734` `embedding_grad`；`:1510` `gelu_grad`；`:1622` `softmax_grad`；`:3940` `RopeAdjoint` | 参考轨已具备一组前向/反向主机标量内核函数、类型下钻与 adjoint 注册面。 | 层前向不会自动挂 adjoint；训练图仍需闭包显式交付 `TrainStep { loss, graph, root_grads }`。 |
| testkit 参数化边界 | `testkit/src/cases.rs:12` `Boundary`；`:37` `BoundaryOp`；`testkit/src/bench.rs`、`testkit/src/iai.rs` | bench / iai 两个 harness 共用同一套主机 CPU 夹具边界，覆盖 shape/archive/dispatch/weight/kv/format 等区域。 | 夹具不触设备句柄；不构成后端性能基准或真机吞吐证据。 |
| 引擎单步回路 | `src/engine/engine.rs:129` `submit`；`:139` `step`；`src/engine/scheduler.rs:82` `schedule`；`src/engine/sampler.rs:37` `Sampler` | 请求编码 → 调度 → KV 分配 → 活跃请求收集 → 模型前向 → 采样 → 解码 → EOS/结束回收在 `Engine` 内形成单步闭环。 | 闭环中的模型/采样器/分词器由构造函数注入；CLI 未装配生产 Engine，也未从档案权重包到后端设备完成外层启动。 |

### 5.2 主仓强项

1. **架构与契约抽象（7/10）**：`Layer`、`Model`、`Tokenizer`、`Dataset`、`Rng`、`InferenceService`、`Backend` 等 trait 边界清晰；TOML 档案承担设备、算子、层族、模型栈、权重配置事实源；装配、工厂、参数树与设备上下文分离。
2. **序列化与权重组织（8/10）**：weight manifest、条目校验、shard/format、压缩 codec、checkpoint、量化编解码静态面完整；5 个线格式 codec 有主机回环测试。
3. **依赖克制（8/10）**：核心运行只保留轻量解析与基础密码原语，原生绑定多为 optional feature；未把重型 async/RPC/UI 框架拖入默认路径。
4. **自研测试体系（8/10）**：仓内自定义 `rstest!` 入口 1,489 处；默认测试 1,189 passed / 0 failed。
5. **算子覆盖（7/10）**：37 个 OpKind 变体、33 个 `ref-*` 内核；主机参考轨覆盖 matmul/gemv/attention/norm/embedding/softmax/gelu/conv1d/SSM/MIMO/RoPE 及一组反向梯度内核。
6. **NN 层（7/10）**：14 个注册表族包含基础层、门控 MLP、容器、残差、Mamba/MIMO mixer/block/layer；蓝图规格、族门控、默认属性、权重路径与形状对账已进入装配链。

### 5.3 主要赤字

| 维度 | 分数 | 限制与证据 |
|---|---:|---|
| 执行成熟度 | 5 | `AssembledModel::host_reference` 与 reference dispatcher 可构造 CPU 参考轨；`Engine::step` 完成 submit → schedule → KV 分配 → forward → sample → decode → finish 单步回路；但命令轴没有真实 `run/train/serve` 入口，外部后端桥接用例在本机缺失 bridge。 |
| 后端广度 | 5 | `.cargo/device/framework.toml` 登记 native reference，CUDA/MUSA/Metal/Metal-MPS/OpenCL/Vulkan 为 preview，cuDNN/NCCL/MPSGraph/SYCL/ROCm 为 placeholder；本轮只观察到 native 参考轨，其余真机发射 unknown。 |
| 推理服务 | 4 | `transport.rs` 已有 TCP bind、请求/响应/流式帧、`EngineService` 包装；但 `cmd.rs` 命令表与 `cli.rs::handler_for` 未映射 serve/run/train；`TcpServer` 只有单流 `handle_stream` 与阻塞 `accept`，无并发派发、HTTP/SSE、鉴权、超时或限流。 |
| 自动微分 | 4 | `GradGraph` 可记录叶子/算子/根边并执行 `backward`；参考反向内核与 RoPE adjoint 已存在，但层前向自动挂 adjoint、算子反向规则自动登记、损失根梯度自动接图仍未闭合。 |
| 数据集 | 5 | `Dataset/VecDataset/DataLoader/BatchConfig/DistributedSampler` 已实现；未接文件语料、tokenize 数据集、异步预取、张量化与设备搬运。 |
| 随机数 | 5 | `XorShift64` 与主机分布器存在；设备侧 RNG、dropout、参数初始化随机源尚未与后端张量闭环。 |
| 分布式 | 3 | peer 握手、rank/world 校验、连接表与数据分片存在；未见 allreduce/allgather/broadcast/参数同步/集合通信运行时。 |
| 指标 | 3 | 仅基础 accuracy/top-k；缺少体系化 metric 注册、聚合、日志导出与跨训练对比基准。 |
| 内核 DSL | 4 | 内核以 Rust reference 函数 + TOML 档案 + native bridge 承载；没有可移植 GPU kernel IR、融合 pass 或高阶 shading DSL。 |

### 5.4 关键链路回链

- **模型端口**：`src/engine/model.rs:23` 定义 `Model`；`:36` `AssembledModel` 持有 `Box<dyn Layer>`、`Dispatcher`、`Context`；`:60` 档案装配；`:100` 随仓档案构造；`:161` 实现前向并取末位 vocab logits。
- **分词器**：`src/engine/tokenizer.rs:13` 定义 `Tokenizer`；`:77` `LookupTokenizer` 为词表查表 + 最长前缀匹配；BPE/字节级回退仍是适配点。
- **引擎单步**：`src/engine/engine.rs:129` `submit` 编码请求；`:139` `step` 调度、分配 KV、模型前向、采样、解码、回收结束请求。
- **训练单步**：`src/train/trainer.rs:92` `step` 顺序为 `zero_grad → forward 闭包 → graph.backward → scheduler 回填 lr → optimizer.step`；`:119` 明确前向录制仍由闭包完成，编排层不伪造自动微分链。
- **服务组件**：`src/cli/transport.rs:498` `InferenceService`；`:511` `EngineService`；`:527` `engine.submit`；`:534` `engine.step`；`:592` `TcpListener::bind`；`:610` `handle_stream`；`:635` 阻塞 `accept`。
- **入口未接线**：`src/cli/cmd.rs:22-41` `Handler` 只有 Version/Devices/Profile/Operators/Frameworks/Drivers/Firmwares/Kernels/Compress；`:44-99` `COMMANDS` 未登记 serve/run/train；`src/cli/cli.rs:96-107` 动作映射未包含服务/训练处理器。
- **数据层**：`src/data/dataset.rs:9` 定义 `Dataset`；`src/data/loader.rs:66` 的 `DataLoader` 持有数据集、`BatchConfig`、`DistributedSampler`；`src/data/batcher.rs` 按索引切批。
- **RNG**：`src/std/rng.rs:16` 的 `Rng::next_u64` 提供 `next_u32/next_f32/uniform_usize`；`src/tensor/factory.rs` 输出主机连续 f32 视图。

## 6. llm.u 裁决

### 6.1 静态优势

- 训练面：`crates/train/src/trainer.rs` 有 `Session/Trainer`，支持 warmup、cosine、梯度累积、权重衰减；`optim.rs` 有 SGD 与 Adam；`rl.rs` 有 rollout、importance ratio、objective、GAE；`distill.rs` 有教师目标；`offload.rs` 有 GPU/CPU 驻留与梯度搬运面。
- 引擎面：`crates/engine/src/scheduler.rs` 有请求队列、batch、phase、调度统计；`kv.rs` 有 page cache、radix cache、压缩几何；`exec` 侧有 kernel trait、schema、reg、plan、worker、sampler、SSM/attention 适配。
- 后端目录：`crates/device/src/backend` 下可见 CUDA/cuBLAS、Metal、Intel SYCL/OpenCL、MUSA/ROCm BLAS、host SIMD/CPU 等分支；本轮未逐一运行真机数值对账。

### 6.2 限制

- **服务未形成 HTTP 闭环**：`crates/serve/src/server.rs:3-4` 写明 HTTP 层需要 axum/tokio，当前只提供 `/v1/chat/completions`、`/v1/completions`、`unknown` 的路径路由纯逻辑；未见真实 router、TLS、SSE、连接生命周期或模型服务装配。
- **体系化契约弱于 Burn**：功能分散在 `exec/engine/train/device`，缺少 Burn 那样成体系的 backend tensor、nn module、autodiff、optim、dataset 公共 crate 边界。
- **门禁红项**：fmt 未通过；criterion benchmark 缺失 fixture，导致 `cargo test` 退出 101。
- **unsafe 密度较高**：本轮统计 668 个 `unsafe` 词频，高于主仓 150 与 Burn 270；需要按 FFI 边界逐项复核生命周期、别名与指针有效性。

## 7. Burn 裁决

### 7.1 成熟度证据

- 体系化 crate：`burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard`、`burn-router`、`burn-rl`、`burn-vision`、`burn-signal`。
- 既有静态计数：`burn-nn` 公共 struct 189、loss 文件 19、train metric 公共 fn 199、dataset 公共 trait/struct/enum 55、optim 公共 struct/trait/enum 94。
- 架构、IR、autodiff、NN、数据集、指标维度显著领先；CubeCL 提供可移植内核 DSL 面。

### 7.2 本轮环境限制

- 远程扩展测试依赖本地服务，连接被拒导致 7 例失败；这不是框架能力终局否定，但报告不能把 remote extension 写成当前环境已验证可用。
- 两条 autodiff cast 梯度流用例在 `--exclude burn` 段失败。
- clippy 在 `-D warnings` 下失败：主要为测试代码 redundant field names，另有 unused dependency / lints 继承警告。
- 依赖面较厚：466 条直接运行时依赖、134 条 optional；与主仓极简依赖取向不同。

## 8. 跨仓对比判断

### 8.1 主仓 vs llm.u

- 主仓领先：架构契约清晰度、NN 档案装配、依赖克制、序列化/量化 codec、自研测试框架、TOML 配置事实源、类型化张量缝。
- llm.u 领先：训练闭环组件（session/accumulation/RL/distill/offload）、引擎调度/KV/worker 静态面、数据集与 tokenize 工具链。
- 共同缺口：HTTP/生产服务未闭合；多后端在本机只看到静态分支或档案；自动微分都未达到 Burn 式完整层级 adjoint 体系。

### 8.2 主仓 vs Burn

- Burn 在张量类型、后端、执行成熟度、算子、NN、autodiff、优化器、训练、损失、指标、数据集、序列化、分布式、RNG、内核 DSL、架构、文档、IR 上均有体系化 crate 和大量公共表面。
- 主仓当前更接近“强配置、强契约、强测试骨架”：代码密度高、依赖少、档案完整，但生产闭环宽度和成熟度仍落后一个代际。
- 主仓下一步最能抬分的不是继续堆层族，而是闭合高权重链路：`serve/run/train` CLI 入口 → 真实 Engine/Model/Tokenizer 装配 → 后端选中 → 内核发射 → 输出/采样 → 外部客户端可观测。

## 9. 未覆盖与 unknown 清单

1. 本轮未 SSH 到 region41、Win、sha1；CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 的真机句柄、内核发射、数值对拍、吞吐均为 unknown。
2. 主仓未复核到生产 BPE/字节级分词器、真实 LLM 权重加载后的前向、设备侧 dropout/RNG、端到端文本生成。
3. 主仓 TCP 服务只复核到 `bind/handle_stream/accept` 与测试 loopback；未见生产 accept 循环、线程池/async 派发、超时、限流、鉴权、HTTP/SSE 协议。
4. llm.u 后端分支只做目录与符号级检索；未在本机逐一运行后端桥接与数值对账。
5. Burn 远程 codegen 失败依赖未启动的外部服务；WGSL/f64 能力、CUDA/WGPU/ROCm 真机表现本轮未单独观测。
6. 性能、内存峰值、吞吐、编译时间不在本轮 24 维评分内；本轮只裁决源码结构、装配边界与门禁可观察结果。

## 10. 主仓下一步闭环优先级

| 优先级 | 闭环项 | 影响维度 | 最小可验证动作 |
|---|---|---|---|
| P0 | 修复当前 clippy 4 项：复杂类型别名、两处过多参数、显式 deref | 测试门禁 | `cargo clippy --all-targets -- -D warnings` 退出 0；保留现有 1,189 条默认测试通过。 |
| P0 | CLI 登记 `serve/run/train` 并装配 `EngineService/TcpServer` | 推理服务、执行成熟度 | `llm serve --config ...` 可绑定端口；客户端发 `GenerateRequest`，收到 `GenerateResponse` 或 `StreamChunk`；命令表与 `handler_for` 同步登记。 |
| P1 | 层前向自动挂 adjoint，损失根梯度自动接图 | 自动微分、调度训练 | `AssembledModel/Layer` 前向产出可反向图；不用闭包手工交付完整 `GradGraph`。 |
| P1 | 主机张量工厂迁移到后端关联缓冲，补齐设备侧 RNG | 张量类型、随机数、执行成熟度 | CPU 参考后端有 concrete `Tensor<Backend,E>`；设备后端能承接 zeros/ones/full/random 分配与分发。 |
| P1 | 数据集接文件语料、tokenizer、张量化与设备搬运 | 数据集、调度训练 | `DataLoader` 产出可直接进入训练步的批量张量；支持 epoch/shuffle/distributed rank/world。 |
| P2 | 指标体系化注册、聚合与日志导出 | 指标 | 每个训练步可产出 accuracy/top-k/loss/grad norm，并进入统一 metric 收集器。 |
| P2 | 内核 DSL / IR 融合层 | 内核 DSL、图 IR | 算子表达式可 lowered 到后端可执行计划，并保留形状、dtype、输入输出校验。 |
