# r25 三仓 24 维源码级深度对比报告

- 生成时间：2026-12-04（Asia/Shanghai）
- 本轮快照：
  - 主仓：`/Users/fei/Documents/llm`，HEAD `e18790358b590eaf41b5059a517ded01e29e213e`，提交时间 `2026-12-04T16:49:32+08:00`，提交信息 `R55 P2-11: #2/#3 profile 族下沉分轮清单复核入档`；tracked diff 为空，6 个未跟踪文档/审计路径。
  - llm.u：`/Users/fei/code/llm.u`，HEAD `cf4e8fe37bb533c47d3bc0b5b237288001bb14f7`，提交时间 `2026-11-11T04:55:22+08:00`，dirty 174。
  - Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`，提交时间 `2026-11-22T13:06:56-05:00`，dirty 0。
- 证据边界：结论来自当前磁盘源码、TOML 档案、本轮本机门禁日志与静态检索；本轮未 SSH 接入外部真机。feature、目录名、测试桩、README/计划文档、未提交 diff 均不直接计作生产激活。
- 评分口径：每维 0–10；加权总分 `Σ(权重 × 维度分)`，满分 1000，归一化为 10 分制。`unknown` 不加分；“定义存在”不等于“CLI 装配/运行时选中/真机发射”。

## 1. 第一屏结论

### 1.1 r25 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 本轮裁决 |
|---|---:|---:|---|
| Burn | 749 | 7.49 | 多 crate 体系、张量/NN/训练/后端/IR 仍最完整；本轮 clippy 在 `-D warnings` 下失败，远程 codegen 7 例因未启动服务连接被拒，exclude 段仍有 2 条 autodiff cast 失败。 |
| 主仓 `Documents/llm` | 593 | 5.93 | 本轮门禁转绿、图 IR/形状推导与 VM lowering、进程内集合通信、Trace 反传录制、AdamW/损失面/调度器面均有增强；但 `serve/run/train` CLI 入口、跨进程通信、真机后端句柄与设备侧张量闭环仍是赤字。 |
| llm.u | 439 | 4.39 | 训练/引擎/KV/RL/distill/offload 静态面仍较宽；HTTP 服务仅纯路由逻辑，本轮 criterion benchmark 因缺失 fixture 失败，fmt 未通过。 |

### 1.2 与历史轮次的分数关系

- 主仓：r23 **5.60** → r24 **5.70** → r25 **5.93**，本轮净增 **23** 分，不是下降。
- llm.u：HEAD 未变，r25 仍为 **4.39**；扣分集中在 fmt 与 benchmark fixture 门禁。
- Burn：HEAD 未变，r25 仍为 **7.49**；扣分集中在 clippy、远程服务未启动与两条 WGSL autodiff cast 用例。

### 1.3 为什么“功能变多”不等于分数线性上涨

本轮权重最高的几项不是源码行数：

- `执行成熟度` 权重 12：需要命令入口、引擎/模型/设备/内核/输出形成可观察闭环；主仓当前可验证闭环仍以 CPU native reference 为主。
- `推理服务` 权重 14：需要 CLI/HTTP 入口、accept/并发循环、真实引擎装配与外部客户端调用；主仓已有 TCP/HTTP/SSE 帧处理面，但命令轴未登记 `serve/run/train`。
- `后端广度` 权重 7：档案/feature 只证明后端轴存在；CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 在本机是否选中、是否发射内核、是否数值对拍，仍需真机或桥库证据。
- `量化精度` 权重 9：codec 回环存在不等于低比特 GEMM/后端内核已在生产路径对拍通过。

因此，算子、层族、图 IR、测试用例、训练损失和调度器增加，只会在被证据确认的维度加分；服务闭环、后端激活、真机执行、跨进程通信这些高权重维度不会因目录、feature、测试桩或注释计划自动抬分。

### 1.4 r25 主仓增量与扣分/封顶关系

| r25 已确认增量 | 加分维度 | 仍未越过的边界 |
|---|---|---|
| `cargo check/fmt/clippy/test` 默认门禁全部退出 0 | 测试门禁 | `backends-all` 仍有 4 条 CUDA/MUSA bridge 缺失失败。 |
| `src/graph.rs`：形状推导、CSE、死分支回收、寄存器式 lowering、VM 指令流 | 图 IR/形状、架构 | 融合、常量折叠、内存规划仍是预留轨；未形成跨后端可移植 kernel IR。 |
| `src/cli/protocol.rs`：进程内多 rank all_reduce/all_gather/reduce_scatter/broadcast 与多线程测试 | 分布式 | RPC/NCCL/MPI 跨进程 bootstrap 与设备侧张量集合通信返回 `NotImplemented`。 |
| `src/train/trace.rs`、`src/nn/layer.rs`、`src/nn/basic.rs`：Recorder、叶子登记、算子 adjoint 节点、层 tracked 前向 | 自动微分 | `Trainer` 仍接收前向闭包产出的已登记图与根梯度，层树到设备参数/梯度搬运未自动闭合。 |
| `src/train/optimizer.rs`：SGD、AdamW、配置校验、快照；`src/train/scheduler.rs`：Constant/Linear/Cosine/Step/Warmup/Exp/Noam/组合 | 优化器、调度训练 | 优化器更新仍作用于主机/参考轨参数槽；未接设备张量与后端梯度回写。 |
| `src/train/loss.rs`：回归/分类/序列/蒸馏、MSE/MAE/CE/sequence CE/perplexity/KL/JS/LP/Huber/grad/clip | 损失 | 损失根梯度到图、层树到设备侧参数的自动链接未闭合。 |
| `src/cli/transport.rs`：TCP 前缀帧、HTTP/1.1、JSON 映射、SSE/chunked 响应、loopback 测试 | 推理服务面 | 生产命令入口未接线；阻塞 `accept`，无并发派发、超时、限流、鉴权或 OpenAI 兼容完整路由。 |

## 2. 代码量统计

排除 `target/`、`.git/`、`.idea/`、`fuzz/target/` 生成目录；Rust 行数以全仓 `.rs` 文件 `wc -l` 为准。

| 仓库 | `.rs` | Rust 行 | Cargo manifest | 非 Cargo TOML | Markdown | CI YAML | `unsafe` 词频 | 裸 `#[test]` | rstest 入口 | 运行时依赖 | optional 依赖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 165 | 76,334 | 5 | 34 | 88 | 1 | 163 | 6 | 1,539 | 15 | 6 |
| llm.u | 349 | 104,789 | 15 | 22 | 59 | 1 | 558 | 1,128 | 0 | 112 | 5 |
| Burn | 1,989 | 490,469 | 66 | 14 | 135 | 11 | 263 | 6,758 | 0 | 466 | 134 |

> 依赖条目按直接 `[dependencies]` 解析，包含工作区 path 依赖；它反映装配宽度，不等同于第三方 crates.io 条目数。

### 2.1 主仓当前目录分布

| 目录 / 区域 | `.rs` | 行数 |
|---|---:|---:|
| `testkit` | 20 | 8,657 |
| `src/device` | 6 | 7,431 |
| `src/reference.rs` | 1 | 7,160 |
| `src/nn` | 10 | 6,181 |
| `src/std` | 16 | 5,088 |
| `src/format` | 5 | 4,861 |
| `src/train` | 9 | 4,648 |
| `src/weight` | 9 | 4,375 |
| `src/cli` | 8 | 4,133 |
| `src/graph.rs` | 1 | 2,494 |
| `src/dtype` | 4 | 2,396 |
| `src/engine` | 8 | 2,324 |
| `xtask` | 6 | 2,297 |
| `src/profile.rs` | 1 | 2,196 |
| `src/compress` | 6 | 1,670 |
| `agent` | 4 | 1,321 |
| `src/storage.rs` | 1 | 1,196 |
| `src/tile` | 5 | 1,157 |
| `src/prof` | 5 | 1,042 |
| `src/registry.rs` | 1 | 882 |
| `src/tensor` | 4 | 801 |
| `src/shape` | 3 | 622 |
| `src/api` | 6 | 499 |
| `src/data` | 4 | 477 |
| `src/test.rs` | 1 | 428 |
| `src/alloc` | 3 | 332 |
| `src/strategy.rs` | 1 | 297 |
| `src/pipeline.rs` | 1 | 291 |
| `src/identity.rs` | 1 | 283 |
| `src/meta.rs` | 1 | 263 |
| `examples` | 2 | 175 |
| `src/context.rs` | 1 | 134 |
| `src/lib.rs` | 1 | 108 |
| `fuzz` | 9 | 63 |
| `src/capability.rs` | 1 | 52 |

本轮静态计数：37 个 `OpKind` 变体（含 `Custom(String)`）、33 个已注册 `ref-*` 参考内核、27 个 DType 变体、14 个 NN 注册表族、6 个线格式 codec。

### 2.2 主仓相对 r24 提交快照

- 基线：r24 HEAD `8edb06bbd39663b3cda2f5404ac5be62d507606e`。
- 本轮：117 个文件变化，`+6,444 / -973`。
- 未跟踪路径：`docs/COMPARISON-2026-12-04-r23-24dim.md`、`docs/COMPARISON-2026-12-04-r24-24dim.md`、`docs/architecture-pattern-blueprint.md`、`docs/audit/2026-12-04-p0-baseline.json`、`docs/audit/2026-12-04-p0-survey.md`、`docs/audit/p0/`。
- 这些未跟踪文档只作为当前工作树证据，不计作已发布版本能力。

## 3. 本轮门禁结果

### 3.1 门禁汇总

| 仓库 | check | fmt | clippy | test | 测试聚合 |
|---|---:|---:|---:|---:|---|
| 主仓 | 0 | 0 | 0 | 0 | 默认：1,230 passed / 0 failed / 7 ignored；`backends-all`：1,186 passed / 4 failed / 7 ignored。 |
| llm.u | 0 | 1 | 0 | 101 | 已聚合到的前置段：14 passed / 0 failed / 5 ignored；criterion benchmark 在 composite fixture 处 panic 退出 101。 |
| Burn | 0 | 0 | 101 | 101 | 全工作区远程段：1 passed / 7 failed；`--workspace --exclude burn`：738 passed / 2 failed / 2 ignored。 |

### 3.2 主仓门禁细节

- `cargo check --all-targets`：退出 0。
- `cargo fmt --all --check`：退出 0。
- `cargo clippy --all-targets -- -D warnings`：退出 0。
- 默认 `cargo test --all-targets`：退出 0；聚合 **1,134 + 96 = 1,230 passed / 0 failed / 7 ignored**。
- `cargo test --features backends-all --all-targets`：退出 101；聚合 **1,186 passed / 4 failed / 7 ignored**。
- backends-all 4 条失败：
  - `cuda_buffer_roundtrip`，panic `src/device/driver.rs:2321:44`
  - `cuda_sgemm_idx_matches_reference`，panic `src/device/driver.rs:2343:44`
  - `musa_buffer_roundtrip`，panic `src/device/driver.rs:2534:44`
  - `musa_sgemm_idx_matches_reference`，panic `src/device/driver.rs:2556:44`
- 失败断点均为 native bridge 缺失：`native::bridge("cuda" | "musa").expect("native bridge")`。这不能证明桥接源码语义错误，但也不能裁决 CUDA/MUSA 已激活。

### 3.3 llm.u 门禁细节

- check/clippy 通过；fmt 退出 1。
- `cargo test --all-targets` 在 criterion benchmark `composite` 处失败：`crates/benches/src/crit.rs:156` 读取 `{CARGO_MANIFEST_DIR}/../cli/tests/fixtures/composite_softmax.toml`，日志为 `composite fixture: Io(Os { code: 2, kind: NotFound, message: "No such file or directory" })`；仓内未检索到该 fixture。
- 该失败属于 benchmark 夹具/路径装配问题，不等同于已运行单元测试失败，但门禁聚合仍为红。

### 3.4 Burn 门禁细节

- clippy `-D warnings` 在 `pytorch-tests` 测试中触发 11 处 `redundant field names in struct initialization`；另有 unused workspace dependency / lints 继承警告。
- 远程 codegen 7 例：日志为 `nothing answered after trying for 15.75s (connection refused); is the server running?`，本机未启动远程服务。
- `--workspace --exclude burn` 两条失败：`autodiff::base::cast::cast_keeps_gradient_flow`、`autodiff::checkpointing::cast::cast_keeps_gradient_flow`；panic 日志指向 WGSL validation error。

### 3.5 本轮日志回链

- 主仓：`/tmp/r25-main-check.log`、`/tmp/r25-main-fmt.log`、`/tmp/r25-main-clippy.log`、`/tmp/r25-main-test.log`、`/tmp/r25-main-backends-test.log`。
- llm.u：`/tmp/r25-u-check.log`、`/tmp/r25-u-fmt.log`、`/tmp/r25-u-clippy.log`、`/tmp/r25-u-test.log`。
- Burn：`/tmp/r25-burn-check.log`、`/tmp/r25-burn-fmt.log`、`/tmp/r25-burn-clippy.log`、`/tmp/r25-burn-test.log`、`/tmp/r25-burn-test-exclude-burn.log`。

## 4. 24 维评分矩阵

固定权重：张量类型 3、后端广度 7、执行成熟度 12、算子覆盖 6、NN 层 4、自动微分 2、优化器 2、调度训练 2、损失 2、指标 1、数据集 1、序列化 3、推理服务 14、分布式 3、量化精度 9、随机数 3、内核 DSL 4、架构 4、测试门禁 3、生态文档 2、unsafe 4、依赖 4、图 IR/形状 3、自研测试框架 2。

| # | 维度 | 权重 | 主仓 | 主仓加权 | llm.u | llm.u 加权 | Burn | Burn 加权 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | 6 | 18 | 5 | 15 | 9 | 27 |
| 2 | 后端广度 | 7 | 5 | 35 | 5 | 35 | 8 | 56 |
| 3 | 执行成熟度 | 12 | 5 | 60 | 4 | 48 | 8 | 96 |
| 4 | 算子覆盖 | 6 | 7 | 42 | 5 | 30 | 8 | 48 |
| 5 | NN 层 | 4 | 7 | 28 | 5 | 20 | 9 | 36 |
| 6 | 自动微分 | 2 | 5 | 10 | 4 | 8 | 9 | 18 |
| 7 | 优化器 | 2 | 6 | 12 | 5 | 10 | 8 | 16 |
| 8 | 调度训练 | 2 | 6 | 12 | 6 | 12 | 8 | 16 |
| 9 | 损失 | 2 | 7 | 14 | 5 | 10 | 8 | 16 |
| 10 | 指标 | 1 | 3 | 3 | 3 | 3 | 9 | 9 |
| 11 | 数据集 | 1 | 5 | 5 | 4 | 4 | 8 | 8 |
| 12 | 序列化 | 3 | 8 | 24 | 6 | 18 | 9 | 27 |
| 13 | 推理服务 | 14 | 4 | 56 | 2 | 28 | 5 | 70 |
| 14 | 分布式 | 3 | 4 | 12 | 3 | 9 | 8 | 24 |
| 15 | 量化精度 | 9 | 7 | 63 | 5 | 45 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 4 | 12 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 8 | 32 | 6 | 24 | 9 | 36 |
| 19 | 测试门禁 | 3 | 7 | 21 | 5 | 15 | 6 | 18 |
| 20 | 生态文档 | 2 | 7 | 14 | 5 | 10 | 8 | 16 |
| 21 | unsafe | 4 | 8 | 32 | 4 | 16 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 7 | 28 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 5 | 15 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 8 | 16 | 4 | 8 | 5 | 10 |
|  | **合计** | **100** |  | **593** |  | **439** |  | **749** |

### 4.1 主仓 r24 → r25 分档变化

| 维度 | r24 | r25 | 加权变化 | 依据 |
|---|---:|---:|---:|---|
| 自动微分 | 4 | 5 | +2 | Recorder/Trace、叶子与 adjoint 节点、层 `forward_one_tracked` 与参考反向用例已形成局部链；但训练编排仍由闭包交付图。 |
| 优化器 | 5 | 6 | +2 | SGD/AdamW、配置校验、状态与快照面完整；设备侧参数/梯度回写未闭合。 |
| 调度训练 | 5 | 6 | +2 | Constant/Linear/Cosine/Step/Warmup/Exp/Noam/组合调度器有配置与测试；训练步仍依赖闭包前向。 |
| 损失 | 6 | 7 | +2 | 回归/分类/序列/蒸馏及多种损失、梯度、KL/JS/Huber/LP/grad clip 面扩展；根梯度自动接图未闭合。 |
| 分布式 | 3 | 4 | +3 | 进程内多 rank 集合通信与 P2P 队列有实现和测试；RPC/NCCL/跨进程/设备侧集合通信未闭合。 |
| 架构 | 7 | 8 | +4 | identity/capability 拆分、Layer/Backend/Recorder/Graph/Comm trait 边界、工厂注册表与配置档案分离更清晰。 |
| 测试门禁 | 6 | 7 | +3 | check/fmt/clippy/test 默认门禁全绿；backends-all 仍有 4 条 bridge 缺失失败。 |
| 生态文档 | 6 | 7 | +2 | 架构、审计、回退债务、权重格式等文档与台账面增加；部分仍是计划/审计材料，不计作运行能力。 |
| 图 IR/形状 | 6 | 7 | +3 | 图节点/边/常量、形状推导、CSE、死分支回收、lowering 与 VM 执行器存在；融合/常量折叠/内存规划预留。 |

## 5. 主仓 r25 证据链与裁决

### 5.1 本轮新增/升级面

| 面 | 证据定位 | 已确认状态 | 未闭合边界 |
|---|---|---|---|
| 计算图 IR | `src/graph.rs:1-9` Graph/形状推导/PassPipeline/Graph::lower/VMExecutor；`:77-131` 节点、常量、选核挂载；`:141-173` 输入形状与常量节点 | 拓扑序、形状对账、CSE、死分支回收、寄存器 lowering 与 VM 指令流有源码与测试锚点。 | 融合、常量折叠、内存规划仍是预留轨；图未接管生产 Engine/Model 主路径。 |
| 进程内通信 | `src/cli/protocol.rs:91` `LocalCommunicator`；`:235` `CollectiveCommunicator`；`:244-296` all_reduce/all_gather/reduce_scatter/broadcast；`:508-515` InMemory/Rpc/Nccl 后端选择 | 多线程进程内多 rank 集合语义有实现；all_reduce/all_gather/reduce_scatter/broadcast 有对拍测试。 | RPC 跨进程 bootstrap、NCCL/MPI、设备侧张量集合通信均返回 `NotImplemented`。 |
| 反传录制 | `src/train/trace.rs:38` `Trace`；`:58` 叶子；`:82` `forward_op`；`:108` 根边；`:123` Recorder impl；`src/nn/layer.rs:62-97` tracked 前向契约；`src/nn/basic.rs:130/239/320/421/523/601` 层 tracked 覆写 | 参数叶子、算子 adjoint、常量占位与层 tracked 前向签名已接通；基础层可把权重/输入边登记进磁带。 | `Trainer::step/step_module` 仍接收闭包产出的 `TrainStep { loss, graph, root_grads }`；层树自动录制到设备参数/梯度搬运未闭合。 |
| 优化器与调度 | `src/train/optimizer.rs:26` `Optimizer`；`:174` `Sgd`；`:354` `AdamW`；`:511` kind；`:589` `build`；`src/train/scheduler.rs:78` 调度配置；`:302-306` 构造；`:335-494` 各策略实现 | 优化器 trait、配置校验、AdamW 状态、快照与多类 LR 调度器存在，并有配置/因子测试。 | 更新槽仍偏主机参考轨；未接设备后端参数、梯度张量与异步优化。 |
| 损失面 | `src/train/loss.rs:66` `LossKind`；`:123` `LossConfig`；`:405` `LossSet`；`:244-344` 回归/分类/序列/蒸馏；`:544-920` LP/Huber/MSE/MAE/CE/sequence CE/perplexity/KL/JS/grad/clip | 损失函数、梯度、权重聚合与配置校验面扩展。 | 损失输出到图根梯度、层反向图到参数梯度的自动链路仍依赖训练闭包。 |
| 服务协议面 | `src/cli/transport.rs:706` `TcpServer`；`:732` `handle_stream`；`:758` `handle_http`；`:764-781` SSE/chunked；`:795-801` 阻塞 accept；`src/cli/wire.rs:431/826/854` HTTP 与帧编解码 | 前缀帧、HTTP 请求/响应、JSON 请求映射、SSE chunk 与 loopback 测试存在。 | CLI 命令轴未登记 `serve/run/train`；无 accept 循环、并发派发、超时、限流、鉴权、完整 OpenAI 兼容路由。 |
| 设备身份与能力 | `src/identity.rs:11-175` DeviceKind/IsaPreference/Vendor/Framework/DeviceId；`src/capability.rs:8-45` CapabilityFlag/Capability | 设备身份、ISA 偏好、厂商标签、能力标志与共享内存/线程上限抽象已拆分。 | 真机设备枚举、能力实测、设备句柄与能力回写仍依赖桥库/外部环境，本轮未实测。 |

### 5.2 主仓强项

1. **架构与契约抽象（8/10）**：`Layer`、`Model`、`Tokenizer`、`Dataset`、`Rng`、`InferenceService`、`Backend`、`Recorder`、`Communicator` 等 trait 边界清晰；TOML 档案承担设备、算子、层族、模型栈、权重配置事实源；装配、工厂、参数树与设备上下文分离。
2. **序列化与权重组织（8/10）**：weight manifest、条目校验、shard/format、压缩 codec、checkpoint、量化编解码静态面完整；6 个线格式 codec 有主机回环测试。
3. **依赖克制（8/10）**：默认路径只保留轻量解析与基础密码原语，原生绑定多为 optional feature；未把重型 async/RPC/UI 框架拖入默认路径。
4. **自研测试体系（8/10）**：仓内自定义 `rstest!` 入口 1,539 处；默认测试 1,230 passed / 0 failed。
5. **算子覆盖（7/10）**：37 个 OpKind 变体、33 个 `ref-*` 内核；主机参考轨覆盖 matmul/gemv/attention/norm/embedding/softmax/gelu/conv1d/SSM/MIMO/RoPE 及一组反向梯度内核。
6. **NN 层（7/10）**：14 个注册表族包含基础层、门控 MLP、容器、残差、Mamba/MIMO mixer/block/layer；蓝图规格、族门控、默认属性、权重路径与形状对账已进入装配链。
7. **图 IR/形状（7/10）**：图节点/边/常量、形状推导、CSE、死分支回收、lowering 与 VM 执行器已落地测试；仍缺融合与内存规划。

### 5.3 主要赤字

| 维度 | 分数 | 限制与证据 |
|---|---:|---|
| 执行成熟度 | 5 | `AssembledModel::host_reference` 与 reference dispatcher 可构造 CPU 参考轨；`Engine::step` 完成 submit → schedule → KV 分配 → forward → sample → decode → finish 单步回路；但命令轴没有真实 `run/train/serve` 入口，外部后端桥接用例在本机缺失 bridge。 |
| 后端广度 | 5 | `.cargo/device/framework.toml` 登记 native reference，CUDA/MUSA/Metal/OpenCL/Vulkan 为 preview，cuDNN/NCCL/MPSGraph/SYCL/ROCm 为 placeholder；本轮只观察到 native 参考轨，其余真机发射 unknown。 |
| 推理服务 | 4 | `transport.rs` 已有 TCP bind、请求/响应/流式帧、HTTP/SSE 与 `EngineService` 包装；但 `cmd.rs` 命令表与 `cli.rs::handler_for` 未映射 serve/run/train；`TcpServer` 只有单流 `handle_stream/handle_http` 与阻塞 `accept`，无并发派发、鉴权、超时或限流。 |
| 自动微分 | 5 | Trace/Recorder 与层 tracked 前向已存在；但训练编排仍收闭包交付的图与根梯度，层树自动挂 adjoint、损失根梯度自动接图、设备侧参数/梯度搬运未闭合。 |
| 数据集 | 5 | `Dataset/VecDataset/DataLoader/BatchConfig/DistributedSampler` 已实现；未接文件语料、tokenize 数据集、异步预取、张量化与设备搬运。 |
| 随机数 | 5 | `XorShift64` 与主机分布器存在；设备侧 RNG、dropout、参数初始化随机源尚未与后端张量闭环。 |
| 分布式 | 4 | 进程内集合通信与 P2P 队列有测试；跨进程 RPC bootstrap、NCCL/MPI、设备侧张量集合通信未闭合。 |
| 指标 | 3 | 仅基础 accuracy/top-k；缺少体系化 metric 注册、聚合、日志导出与跨训练对比基准。 |
| 内核 DSL | 4 | 内核以 Rust reference 函数 + TOML 档案 + native bridge 承载；没有可移植 GPU kernel IR、融合 pass 或高阶 shading DSL。 |
| 量化精度 | 7 | 12 个量化 codec 有块元数据与编解码回环；低比特 GEMM/后端内核、跨栈数值对拍与性能仍未在本轮证据中闭合。 |

### 5.4 关键链路回链

- **模型端口**：`src/engine/model.rs:36` `AssembledModel`；`:44` `new`；`:50-53` CPU reference 内核与 context；`:69` 档案装配接受外部注入 runner/context；`:173` 前向调用 `root.forward`。
- **引擎单步**：`src/engine/engine.rs:129` `submit`；`:139-186` `step` 调度、分配 KV、模型前向、采样、解码、回收结束请求。
- **训练单步**：`src/train/trainer.rs:92` `step` 顺序为 `zero_grad → forward 闭包 → graph.backward → scheduler 回填 lr → optimizer.step`；`:120` `step_module` 汇集/回写参数，但前向录制仍由闭包完成。
- **服务组件**：`src/cli/transport.rs:633` `EngineService`；`:706` `TcpServer`；`:732` `handle_stream`；`:758` `handle_http`；`:795-801` 阻塞 `accept`。
- **入口未接线**：`src/cli/cmd.rs:22-41` `Handler` 只有 Version/Devices/Profile/Operators/Frameworks/Drivers/Firmwares/Kernels/Compress；`:44-99` `COMMANDS` 未登记 serve/run/train；`src/cli/cli.rs:96-107` 动作映射未包含服务/训练处理器。
- **数据层**：`src/data/dataset.rs:9` `Dataset`；`src/data/loader.rs:66` `DataLoader`；`:13` `DistributedSampler`；`src/data/batcher.rs:10` `BatchConfig`。
- **RNG**：`src/std/rng.rs:16` `Rng`；`:50` `XorShift64`；`src/tensor/factory.rs:30-81` 主机 zeros/ones/ones/rand_uniform/rand_normal/rand_bernoulli。
- **量化 codec**：`src/dtype/codec.rs:17` `QuantCodec`；`:119` codec 查询；`:1132` 12 个注册 codec；`:1173-1203` 块元数据断言。

## 6. llm.u 裁决

### 6.1 静态优势

- 训练面：`crates/train/src/trainer.rs` 有 `Session/Trainer`，支持 warmup、cosine、梯度累积、权重衰减；`optim.rs` 有 SGD 与 Adam；`rl.rs` 有 rollout、importance ratio、objective、GAE、GRPO 基线与 REINFORCE objective；`distill.rs` 有教师目标；`offload.rs` 有 GPU/CPU 驻留与梯度搬运面。
- 引擎面：`crates/engine/src/scheduler.rs` 有请求队列、batch、phase、调度统计；`kv.rs` 有 page cache、radix cache、压缩几何；`exec` 侧有 kernel trait、schema、reg、plan、worker、sampler、SSM/attention 适配。
- 后端目录：`crates/device/src/backend` 下可见 CUDA/cuBLAS、Metal、Intel SYCL/OpenCL、MUSA/ROCm BLAS、host SIMD/CPU 等分支；本轮未逐一运行真机数值对账。
- 存储面：`crates/storage/src` 含 gguf、safetensors、tans、merkle、sign、pack、patch、codec 等格式/完整性工具面。

### 6.2 限制

- **服务未形成 HTTP 闭环**：`crates/serve/src/server.rs:3-4` 写明 HTTP 层需要 axum/tokio，当前只提供 `/v1/chat/completions`、`/v1/completions`、`unknown` 的路径路由纯逻辑；未见真实 router、TLS、SSE、连接生命周期或模型服务装配。
- **体系化契约弱于 Burn**：功能分散在 `exec/engine/train/device`，缺少 Burn 那样成体系的 backend tensor、nn module、autodiff、optim、dataset 公共 crate 边界。
- **门禁红项**：fmt 未通过；criterion benchmark 缺失 fixture，导致 `cargo test` 退出 101。
- **unsafe 密度较高**：本轮统计 558 个 `unsafe` 词频，高于主仓 163 与 Burn 263；需要按 FFI 边界逐项复核生命周期、别名与指针有效性。

## 7. Burn 裁决

### 7.1 成熟度证据

- 体系化 crate：`burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard`、`burn-router`、`burn-rl`、`burn-vision`、`burn-signal`。
- 本轮静态计数：`burn-nn` 公共 struct 189、loss 文件 19、train metric 公共 fn 357、dataset 公共 trait/struct/enum 55、optim 公共 struct/trait/enum 94。
- 架构、IR、autodiff、NN、数据集、指标维度显著领先；CubeCL 提供可移植内核 DSL 面。

### 7.2 本轮环境限制

- 远程扩展测试依赖本地服务，连接被拒导致 7 例失败；这不是框架能力终局否定，但报告不能把 remote extension 写成当前环境已验证可用。
- 两条 autodiff cast 梯度流用例在 `--exclude burn` 段失败。
- clippy 在 `-D warnings` 下失败：主要为测试代码 redundant field names，另有 unused dependency / lints 继承警告。
- 依赖面较厚：466 条直接运行时依赖、134 条 optional；与主仓极简依赖取向不同。

## 8. 跨仓对比判断

### 8.1 主仓 vs llm.u

- 主仓领先：架构契约清晰度、NN 档案装配、依赖克制、序列化/量化 codec、自研测试框架、TOML 配置事实源、类型化张量缝、图 IR/VM lowering、进程内通信测试。
- llm.u 领先：训练闭环组件（session/accumulation/RL/distill/offload）、引擎调度/KV/worker 静态面、数据集与 tokenize 工具链。
- 共同缺口：HTTP/生产服务未闭合；多后端在本机只看到静态分支或档案；自动微分都未达到 Burn 式完整层级 adjoint 体系。

### 8.2 主仓 vs Burn

- Burn 在张量类型、后端、执行成熟度、算子、NN、autodiff、优化器、训练、损失、指标、数据集、序列化、分布式、RNG、内核 DSL、架构、文档、IR 上均有体系化 crate 和大量公共表面。
- 主仓当前更接近“强配置、强契约、强测试骨架”：代码密度高、依赖少、档案完整，但生产闭环宽度和成熟度仍落后一个代际。
- 主仓下一步最能抬分的不是继续堆层族，而是闭合高权重链路：`serve/run/train` CLI 入口 → 真实 Engine/Model/Tokenizer 装配 → 后端选中 → 内核发射 → 输出/采样 → 外部客户端可观测。

## 9. 未覆盖与 unknown 清单

1. 本轮未 SSH 到 region41、Win、sha1；CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 的真机句柄、内核发射、数值对拍、吞吐均为 unknown。
2. 主仓未复核到生产 BPE/字节级分词器、真实 LLM 权重加载后的前向、设备侧 dropout/RNG、端到端文本生成。
3. 主仓 TCP/HTTP 服务只复核到 `bind/handle_stream/handle_http/accept` 与测试 loopback；未见生产 accept 循环、线程池/async 派发、超时、限流、鉴权、OpenAI 兼容完整路由。
4. llm.u 后端分支只做目录与符号级检索；未在本机逐一运行后端桥接与数值对账。
5. Burn 远程 codegen 失败依赖未启动的外部服务；WGSL/f64 能力、CUDA/WGPU/ROCm 真机表现本轮未单独观测。
6. 性能、内存峰值、吞吐、编译时间不在本轮 24 维评分内；本轮只裁决源码结构、装配边界与门禁可观察结果。

## 10. 主仓下一步闭环优先级

| 优先级 | 闭环项 | 影响维度 | 最小可验证动作 |
|---|---|---|---|
| P0 | CLI 登记 `serve/run/train` 并装配 `EngineService/TcpServer` | 推理服务、执行成熟度 | `llm serve --config ...` 可绑定端口；客户端发 `GenerateRequest`，收到 `GenerateResponse` 或 `StreamChunk`；命令表与 `handler_for` 同步登记。 |
| P0 | 补齐 CUDA/MUSA native bridge 缺失或把 bridge 依赖从默认测试路径分离 | 后端广度、测试门禁 | `backends-all` 四条失败转为真实桥接对拍，或在无桥环境下给出可解释 skip，而不是 `expect("native bridge")` panic。 |
| P1 | 层前向自动挂 adjoint，损失根梯度自动接图 | 自动微分、调度训练 | `AssembledModel/Layer` 前向产出可反向图；不用闭包手工交付完整 `GradGraph`。 |
| P1 | 主机张量工厂迁移到后端关联缓冲，补齐设备侧 RNG | 张量类型、随机数、执行成熟度 | CPU 参考后端有 concrete `Tensor<Backend,E>`；设备后端能承接 zeros/ones/full/random 分配与分发。 |
| P1 | 数据集接文件语料、tokenizer、张量化与设备搬运 | 数据集、调度训练 | `DataLoader` 产出可直接进入训练步的批量张量；支持 epoch/shuffle/distributed rank/world。 |
| P2 | RPC/NCCL 跨进程通信与设备侧集合通信 | 分布式 | 多进程 endpoint bootstrap 可建链；all_reduce 等操作能在设备张量上执行并对拍。 |
| P2 | 指标体系化注册、聚合与日志导出 | 指标 | 每个训练步可产出 accuracy/top-k/loss/grad norm，并进入统一 metric 收集器。 |
| P2 | 内核 DSL / IR 融合层 | 内核 DSL、图 IR | 算子表达式可 lowered 到后端可执行计划，并保留形状、dtype、输入输出校验、融合与内存规划。 |
