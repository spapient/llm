# r23 三仓 24 维源码级对比分析报告

- 生成时间：2026-12-04（Asia/Shanghai）
- 分析对象：
  - 主仓：`/Users/fei/Documents/llm`，HEAD `ac4c5aff3876351e84a2d67a9ee79b33510cc4eb`，提交时间 `2026-12-04T04:57:05+08:00`，工作树干净。
  - llm.u：`/Users/fei/code/llm.u`，HEAD `cf4e8fe`，提交时间 `2026-11-11T04:55:22+08:00`，dirty 174。
  - Burn：`/Users/fei/code/burn`，HEAD `c81a904`，提交时间 `2026-11-22T13:06:56-05:00`，dirty 0。
- 本轮边界：只基于当前磁盘快照、静态源码检索与本机可复跑门禁日志；未 SSH 接入 region41 / Win / sha1 等外部真机。未提交改动、feature 名、目录名、测试桩、README 计划均不计作生产激活。
- 评分口径：每维 0–10；加权总分 = `Σ(权重 × 维度分)`，满分 1000，归一化为 10 分制。`unknown` 不加分；组件存在只证明定义存在，不等于 CLI 入口装配、运行时选中或真机激活。

## 1. 第一屏结论

### 1.1 总分与排名

| 仓库 | 加权总分 / 1000 | 10 分制 | 本轮定位 |
|---|---:|---:|---|
| Burn | 752 | 7.52 | 成熟多 crate 训练/张量/后端/NN 体系；本轮环境下远程 codegen 与两条 autodiff cast 测试失败。 |
| 主仓 `Documents/llm` | 560 | 5.60 | 本轮已补齐数据集、标量/主机 RNG、类型化张量缝、SSM 层族与 TCP 服务组件；但生产 CLI 入口、设备后端激活、端到端推理/训练闭环仍未闭合。 |
| llm.u | 442 | 4.42 | 训练、引擎调度、KV、RL/distill/offload 静态面较宽；HTTP 服务仍是纯路由逻辑，多后端真机激活与体系化契约弱于 Burn。 |

### 1.2 对“功能变多为什么分数没有更高”的直接解释

本轮主仓相对 r22 的旧参考分 **4.94 升至 5.60，不是下降**。若历史上出现过更高分数，主要可能来自旧口径把“定义、目录、feature、测试桩、待接线计划”计入了能力；本轮口径按 `源码定义 → 装配接线 → 运行时选中 → 真机/生产激活` 分层，高权重维度只在可观察闭环处给分。

代码量增加不会自动抬分，因为高权重维度不是代码行数：

- `执行成熟度` 权重 12：需要命令入口、引擎/后端/内核/输出结果形成可跑闭环；主仓当前常驻可验证路径仍是 CPU native reference。
- `推理服务` 权重 14：需要 CLI/HTTP 入口、accept/并发循环、真实引擎装配、外部客户端可调用；主仓已有 TCP 帧和服务 trait，但命令轴未登记 `serve/run/train`，也没有 accept 循环。
- `后端广度` 权重 7：档案与 feature 证明存在轴，不证明 CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 在当前环境选中并发射内核；主仓 backends-all 4 条桥接用例因 native bridge 缺失失败。
- `量化精度` 权重 9：codec 编解码与测试存在，但低比特 GEMM/内核在生产后端上的数值对拍仍是 unknown。

### 1.3 主仓 r23 已确认的增量面

| 增量面 | 证据定位 | 当前可裁决状态 |
|---|---|---|
| 数据集与批组 | `src/data/dataset.rs`、`src/data/loader.rs`、`src/data/batcher.rs` | `Dataset` / `VecDataset` / `DataLoader` / `BatchConfig` / `DistributedSampler` 已实现；仅主机样本与索引，未接语料 tokenizer、异步预取或设备搬运。 |
| 随机数 | `src/std/rng.rs`、`src/tensor/factory.rs` | `Rng` trait、`XorShift64`、主机 `zeros/ones/full/rand_uniform/rand_normal/rand_bernoulli` 存在；GPU RNG、dropout、参数初始化随机接线仍未知。 |
| 类型化张量缝 | `src/tensor/tensor.rs`、`src/tensor/factory.rs` | `Backend`、`BackendTensorLike`、`TypedTensor`、`TensorView` 契约存在；生产后端关联张量、设备缓冲、命令队列与跨后端单态算子尚未闭合。 |
| NN / SSM | `src/nn/basic.rs`、`src/nn/ssm.rs`、`src/nn/registry.rs` | 14 个注册表族：Linear、Embedding、RmsNorm、LayerNorm、Softmax、Gelu、GatedMlp、Sequential、Residual、MambaMixer、MimoMixer、MambaBlock、MimoBlock、MambaLayer；主机参考轨装配。 |
| 推理传输组件 | `src/cli/transport.rs` | `InferenceService`、`EngineService`、`TcpServer`、`GenerateRequest/Response/StreamChunk`、TcpListener bind/handle_stream/accept 存在；测试内 loopback 装配，CLI 生产入口未接线。 |
| 引擎端口 | `src/engine/model.rs`、`src/engine/tokenizer.rs` | `AssembledModel` 与 `LookupTokenizer` 是 concrete 主机参考实现；不是真实权重 LLM 与 BPE/字节级分词器。 |

## 2. 代码量与静态规模统计

排除 `target/`、`.git/`、`.idea/`；Rust 行数以 `wc -l` 为准。

| 仓库 | `.rs` 文件 | Rust 行 | Cargo manifest | 非 Cargo TOML | Markdown | CI YAML | `unsafe` 词频 | 裸 `#[test]` | rstest 入口 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 163 | 70,484 | 5 | 34 | 75 | 1 | 150 | 6 | 1,447 |
| llm.u | 349 | 104,789 | 15 | 22 | 59 | 1 | 558 | 1,128 | 0 |
| Burn | 1,989 | 490,469 | 66 | 14 | 135 | 10 | 263 | 6,758 | 0 |

### 2.1 主仓 `src/` 目录分布（当前快照）

| 目录 | `.rs` | 行数 |
|---|---:|---:|
| `src/device` | 7 | 7,782 |
| `src/reference.rs` | 1 | 5,557 |
| `src/nn` | 10 | 5,255 |
| `src/std` | 16 | 5,077 |
| `src/format` | 5 | 4,858 |
| `src/train` | 9 | 4,690 |
| `src/weight` | 9 | 4,353 |
| `src/cli` | 8 | 3,574 |
| `src/dtype` | 4 | 2,387 |
| `src/profile.rs` | 1 | 2,173 |
| `src/engine` | 8 | 2,140 |
| `src/compress` | 6 | 1,670 |
| `src/graph.rs` | 1 | 1,619 |
| `src/storage.rs` | 1 | 1,230 |
| `src/tile` | 5 | 1,157 |
| `src/prof` | 5 | 1,042 |
| `src/registry.rs` | 1 | 882 |
| `src/tensor` | 4 | 801 |
| `src/shape` | 3 | 622 |
| `src/data` | 4 | 477 |
| `src/api` | 6 | 469 |
| 其余 `src` 根文件 | 11 | 1,121 |

主仓关键静态计数：36 个 `OpKind`、31 个 `ref-*` 参考内核、26 个 DType、12 个注册量化 codec、14 个注册表 NN 族。

## 3. 本轮门禁结果

### 3.1 门禁汇总

| 仓库 | check | fmt | clippy | test | 测试聚合 |
|---|---:|---:|---:|---:|---|
| 主仓 | 0 | 0 | 101 | 0 | 默认：1,159 passed / 0 failed / 7 ignored；`backends-all`：1,130 passed / 4 failed / 7 ignored。 |
| llm.u | 0 | 1 | 0 | 0 | 846 passed / 0 failed / 28 ignored。 |
| Burn | 0 | 0 | 0 | 101 | 全工作区远程段：1 passed / 7 failed；`--exclude burn`：738 passed / 2 failed / 2 ignored。 |

### 3.2 主仓失败项与边界

- clippy：`src/std/i18n.rs:21` 触发 `explicit-auto-deref`；在 `-D warnings` 门禁下退出 101。
- `backends-all` 失败 4 例：
  - `device::driver::cuda::tests::cuda_buffer_roundtrip`
  - `device::driver::cuda::tests::cuda_sgemm_idx_matches_reference`
  - `device::driver::musa::tests::musa_buffer_roundtrip`
  - `device::driver::musa::tests::musa_sgemm_idx_matches_reference`
- 失败断点：`native::bridge("cuda" | "musa").expect("native bridge")`，当前环境未提供可加载 native bridge；这不能证明桥接源码语义错误，但也不能把 CUDA/MUSA 裁决为当前激活后端。

### 3.3 Burn 失败项与边界

- 远程 codegen / remote extension 7 例：日志为 `nothing answered after trying for 15.75s (connection refused); is the server running?`，属于本轮本机未启动远程服务环境。
- `--exclude burn` 下两条 autodiff cast 用例失败：`autodiff::base::cast::cast_keeps_gradient_flow`、`autodiff::checkpointing::cast::cast_keeps_gradient_flow`。

## 4. 24 维评分矩阵

权重固定：张量类型 3、后端广度 7、执行成熟度 12、算子覆盖 6、NN 层 4、自动微分 2、优化器 2、调度训练 2、损失 2、指标 1、数据集 1、序列化 3、推理服务 14、分布式 3、量化精度 9、随机数 3、内核 DSL 4、架构 4、测试门禁 3、生态文档 2、unsafe 4、依赖 4、图 IR/形状 3、自研测试框架 2。

| # | 维度 | 权重 | 主仓分 | 主仓加权 | llm.u 分 | llm.u 加权 | Burn 分 | Burn 加权 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | 6 | 18 | 5 | 15 | 9 | 27 |
| 2 | 后端广度 | 7 | 5 | 35 | 5 | 35 | 8 | 56 |
| 3 | 执行成熟度 | 12 | 5 | 60 | 4 | 48 | 8 | 96 |
| 4 | 算子覆盖 | 6 | 6 | 36 | 5 | 30 | 8 | 48 |
| 5 | NN 层 | 4 | 6 | 24 | 5 | 20 | 9 | 36 |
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
| 19 | 测试门禁 | 3 | 6 | 18 | 6 | 18 | 7 | 21 |
| 20 | 生态文档 | 2 | 6 | 12 | 5 | 10 | 8 | 16 |
| 21 | unsafe | 4 | 8 | 32 | 4 | 16 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 7 | 28 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 6 | 18 | 5 | 15 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 8 | 16 | 4 | 8 | 5 | 10 |
|  | **合计** | **100** |  | **560** |  | **442** |  | **752** |

## 5. 主仓分维度裁决

### 5.1 已确认强项 / 接近闭环的面

1. **架构与契约抽象（7/10）**：`Layer`、`Model`、`Tokenizer`、`Dataset`、`Rng`、`InferenceService`、`Backend` 等 trait 边界清晰；TOML 档案承担设备、算子、层、权重配置事实源，模块按 `api / device / dtype / tensor / nn / train / engine / cli / weight` 分层。
2. **序列化与权重组织（8/10）**：weight manifest、条目校验、shard/format、压缩 codec、checkpoint 与量化编解码静态面完整；12 个 codec 有回环测试。
3. **依赖克制（8/10）**：核心运行只保留轻量解析与基础密码原语，原生绑定多为 optional feature；没有把重型 async/RPC/UI 框架拖入默认路径。
4. **自研测试体系（8/10）**：仓内自定义 `rstest!` 入口 1,447 处，默认测试聚合 1,159 passed / 0 failed。
5. **量化编码面（7/10）**：26 DType、12 codec 覆盖 Q4_0/Q4_K/Q6_K/Q4_1/Q5_0/Q5_1/Q8_1/Q2_K/Q3_K/Q5_K/Q8_K/Q8_0；编码/解码块格式与 host 回环已测。
6. **静态 NN 与 SSM 扩展（6/10）**：基础层、门控 MLP、容器、残差与 Mamba/MIMO 族进入注册表；层蓝图与参数树可装配。

### 5.2 主要赤字与未闭合边界

| 维度 | 分数 | 证据与限制 |
|---|---:|---|
| 执行成熟度 | 5 | `AssembledModel::host_reference` 与 reference dispatcher 可在 CPU 主机轨构造；命令轴没有真实 `run/train/serve` 执行入口，外部后端桥接用例在本机缺失 bridge。 |
| 后端广度 | 5 | `.cargo/device/framework.toml` 登记 native reference，CUDA/MUSA/Metal/Metal-MPS/OpenCL/Vulkan 为 preview，cuDNN/NCCL/MPSGraph/SYCL/ROCm 为 placeholder；当前环境只观察到 native 参考轨，其余真机发射 unknown。 |
| 推理服务 | 4 | `transport.rs` 已有 TCP bind、请求/响应/流式帧、`EngineService` 包装；但 `cmd.rs` 的 `COMMANDS` 未登记 serve，`cli.rs::handler_for` 未映射服务处理器，`TcpServer` 只有单连接 `handle_stream` 与阻塞 `accept`，无并发派发、HTTP/SSE、OpenAI 兼容路由。 |
| 自动微分 | 4 | `GradGraph` 可记录叶子/算子/根边并执行 `backward`；`Trainer::step` 反向链依赖闭包显式交付 `TrainStep { loss, graph, root_grads }`，层前向自动挂 adjoint、算子反向规则、损失梯度自动接图仍是 P1/P2。 |
| 数据集 | 5 | `DataLoader`、batch、shuffle、rank/world 分片已实现；未接文件语料、tokenize 数据集、异步预取、张量张量化与设备搬运。 |
| 随机数 | 5 | `XorShift64` 与主机分布器存在；张量随机初始化、dropout、设备侧随机数、采样器随机源尚未与后端张量闭环。 |
| 分布式 | 3 | peer 握手、rank/world 校验、连接表与数据分片存在；未见 allreduce/allgather/broadcast/参数同步/集合通信运行时。 |
| 指标 | 3 | 仅 accuracy / top-k 等基础指标；缺少体系化 metric 注册、聚合、日志导出与训练对比基准。 |
| 内核 DSL | 4 | 内核以 Rust reference 函数 + TOML 档案 + native bridge 承载；没有面向 GPU 的高阶 kernel IR、融合 pass、可移植 shading DSL 或单测对照的后端 DSL 层。 |

### 5.3 主仓关键证据链

- **模型端口**：`src/engine/model.rs:20` 定义 `Model` trait；`src/engine/model.rs:32` 的 `AssembledModel` 包 `Box<dyn Layer>`、`Dispatcher`、`Context`；`src/engine/model.rs:45` 的 `host_reference` 只登记 reference 内核到 CPU。`src/engine/model.rs:98` 实现前向，但输出仍是主机 `TensorView`。
- **分词器**：`src/engine/tokenizer.rs:13` 定义 `Tokenizer`；`src/engine/tokenizer.rs:77` 的 `LookupTokenizer` 是 piece 查表 + 最长前缀匹配；BPE/字节级回退在注释中标为适配点。
- **训练单步**：`src/train/trainer.rs:92` 的 `step` 顺序为 `zero_grad → forward 闭包 → graph.backward → scheduler 回填 lr → optimizer.step`；`src/train/trainer.rs:119` 明确说明前向录制仍由闭包完成，编排层不伪造自动微分链。
- **服务组件**：`src/cli/transport.rs:498` 定义 `InferenceService`；`src/cli/transport.rs:511` 的 `EngineService` 持有 `Engine`；`src/cli/transport.rs:527` 调 `engine.submit`，`src/cli/transport.rs:534` 调 `engine.step`；`src/cli/transport.rs:592` 调 `TcpListener::bind`，`src/cli/transport.rs:610` 处理单流，`src/cli/transport.rs:635` 为阻塞 accept。
- **入口未接线**：`src/cli/cmd.rs:44-99` 的命令表只含 Version/Devices/Profile/Operators/Frameworks/Drivers/Firmwares/Kernels/Compress；`src/cli/cli.rs:97-107` 的动作映射未包含 serve/run/train。
- **数据层**：`src/data/dataset.rs` 定义 `Dataset`；`src/data/loader.rs` 的 `DataLoader` 持有数据集、`BatchConfig`、`DistributedSampler`；`src/data/batcher.rs` 只按索引切批。
- **RNG**：`src/std/rng.rs` 的 `Rng::next_u64` 提供 `next_u32/next_f32/uniform_usize`；`src/tensor/factory.rs` 的随机工厂输出主机连续 f32 视图。

## 6. llm.u 裁决

### 6.1 已观察到的静态优势

- 训练面：`crates/train/src/trainer.rs` 有 `Session` / `Trainer`，支持 warmup、cosine、梯度累积、权重衰减；`optim.rs` 有 SGD 与 Adam；`rl.rs` 有 rollout、importance ratio、objective、GAE；`distill.rs` 有教师目标；`offload.rs` 有 GPU/CPU 驻留与梯度搬运面。
- 引擎面：`crates/engine/src/scheduler.rs` 有请求队列、batch、phase、调度统计；`kv.rs` 有 page cache / radix cache / 压缩几何；`exec` 侧有 kernel trait、schema、reg、plan、worker、sampler、SSM/attention 适配。
- 后端目录：`crates/device/src/backend` 下可见 CUDA/cuBLAS、Metal、Intel SYCL/OpenCL、MUSA/ROCm BLAS、host SIMD/CPU 等分支；但本轮未做真机数值对拍。

### 6.2 主要限制

- **服务未形成 HTTP 闭环**：`crates/serve/src/server.rs:3-4` 明确写明 HTTP 层需要 axum/tokio，当前只提供 `/v1/chat/completions`、`/v1/completions`、`unknown` 的路径路由纯逻辑；未见真实 router、TLS、SSE、连接生命周期或模型服务装配。
- **体系化张量/NN 契约弱于 Burn**：静态功能较分散在 `exec/engine/train/device`，缺少 Burn 那样成体系的 backend tensor、nn module、autodiff、optim、dataset 公共 crate 边界。
- **门禁格式未闭合**：check/clippy/test 通过，但 `fmt --check` 退出 1。
- **unsafe 密度较高**：本轮统计 558 个 `unsafe` 词频，高于主仓 150 与 Burn 263；需要按 FFI 边界逐项复核生命周期、别名与指针有效性。

## 7. Burn 裁决

### 7.1 成熟度证据

- 体系化 crate：`burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard`、`burn-router`、`burn-rl`、`burn-vision`、`burn-signal` 等。
- 本轮静态计数：`burn-nn` 公共 struct 189、loss 文件 19、train metric 公共 fn 199、dataset 公共 trait/struct/enum 55、optim 公共 struct/trait/enum 94。
- 架构与 IR/自动微分/NN/数据集/指标维度显著领先；CubeCL 提供可移植内核 DSL 面。

### 7.2 本轮环境限制

- 远程扩展测试依赖本地服务，连接被拒导致 7 例失败；这不是框架源码能力的终局否定，但报告不能把 remote extension 写成当前环境已验证可用。
- 两条 autodiff cast 梯度流用例在 `--exclude burn` 段失败，需要单独定位 cast dtype/checkpointing 边界。
- 依赖面较厚：149 个解析到的 manifest 依赖、84 个 optional 依赖；与主仓的极简依赖取向不同。

## 8. 维度级对比说明

### 8.1 主仓 vs llm.u

- 主仓领先：架构契约清晰度、依赖克制、序列化/量化 codec、自研测试框架、TOML 配置事实源、类型化张量缝。
- llm.u 领先：训练闭环组件（session/accumulation/RL/distill/offload）、引擎调度/KV 缓存/worker 静态面、数据集与 tokenize 工具链。
- 双方共同缺口：HTTP/生产服务未闭合；多后端在本机只看到静态分支或档案，未形成本轮可复跑的真机数值对拍；自动微分都未达到 Burn 式完整层级 adjoint 体系。

### 8.2 主仓 vs Burn

- Burn 在张量类型、后端、执行成熟度、算子、NN、autodiff、优化器、训练、损失、指标、数据集、序列化、分布式、RNG、内核 DSL、架构、文档、IR 上均有体系化 crate 和大量公共表面。
- 主仓当前更接近“强配置、强契约、强测试骨架”：代码密度高、依赖少、档案完整，但生产闭环宽度和成熟度仍落后一个代际。
- 主仓短期最能抬分的不是继续堆层族，而是把高权重链路闭合：`serve/run/train` CLI 入口 → 真实 Engine/Model/Tokenizer 装配 → 后端选中 → 内核发射 → 输出/采样 → 外部客户端可观测。

## 9. 未覆盖与 unknown 清单

1. 本轮未 SSH 到 region41、Win、sha1；CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 的真机句柄、内核发射、数值对拍、吞吐均为 unknown。
2. 主仓未复核到生产 BPE/字节级分词器、真实 LLM 权重加载后的前向、设备侧 dropout/RNG、端到端文本生成。
3. 主仓 TCP 服务只复核到 `bind/handle_stream/accept` 与测试 loopback；未见生产 accept 循环、线程池/async 派发、超时、限流、鉴权、HTTP/SSE 协议。
4. llm.u 的后端分支只做目录与符号级检索；未在本机逐一运行后端桥接与数值对账。
5. Burn 远程 codegen 失败依赖未启动的外部服务；WGSL/f64 能力、CUDA/WGPU/ROCm 真机表现本轮未单独观测。
6. 性能、内存峰值、吞吐、编译时间不在本轮 24 维评分内；本轮只裁决源码结构、装配边界与门禁可观察结果。

## 10. 主仓下一步闭环优先级（按评分权重）

| 优先级 | 闭环项 | 影响维度 | 最小可验证动作 |
|---|---|---|---|
| P0 | CLI 登记 `serve/run/train` 并装配 `EngineService/TcpServer` | 推理服务、执行成熟度 | `llm serve --config ...` 可绑定端口；客户端发 `GenerateRequest`，收到 `GenerateResponse` 或 `StreamChunk`；命令表与 `handler_for` 同步登记。 |
| P0 | 补齐当前环境可加载的 CUDA/MUSA bridge 或让桥接用例在无桥环境显式 `ignore`/跳过，避免 `backends-all` 红测 | 后端广度、测试门禁 | `cargo test --features backends-all` 聚合通过；bridge 缺失时返回可诊断状态而不是 `expect("native bridge")` panic。 |
| P1 | 层前向自动挂 adjoint，损失根梯度自动接图 | 自动微分、调度训练 | `AssembledModel`/`Layer` 前向产出可反向图；不用闭包手工交付完整 `GradGraph`。 |
| P1 | 主机张量工厂迁移到后端关联缓冲，补齐设备侧 RNG | 张量类型、随机数、执行成熟度 | CPU 参考后端有 concrete `Tensor<Backend,E>`；GPU/设备后端能承接 zeros/ones/full/random 分配与分发。 |
| P1 | 数据集接文件语料、tokenizer、张量化与设备搬运 | 数据集、调度训练 | `DataLoader` 产出可直接进入训练步的批量张量；支持 epoch/shuffle/distributed rank/world。 |
| P2 | 指标体系化注册、聚合与日志导出 | 指标 | 每个训练步可产出 accuracy/top-k/loss/grad norm，并进入统一 metric 收集器。 |
| P2 | 内核 DSL / IR 融合层 | 内核 DSL、图 IR | 算子表达式可 lowered 到后端可执行计划，并保留形状、dtype、输入输出校验。 |
