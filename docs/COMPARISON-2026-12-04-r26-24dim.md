# r26 四仓 24 维源码级深度对比报告

- 生成时间：2026-12-04（Asia/Shanghai）
- 本轮仓库：
  - 主仓：`/Users/fei/Documents/llm`，HEAD `65532d619578552741386b058476ad091c905b4c`，提交时间 `2026-12-04T18:55:57+08:00`，提交信息 `R70 远端 win/sha1 复测回填：R69 平台适配真机无回归，原两处 Win 失败消除`；dirty 10，其中 tracked 修改 1 个 Rust 文件，其余为未跟踪文档/审计路径。
  - llm.u：`/Users/fei/code/llm.u`，HEAD `cf4e8fe37bb533c47d3bc0b5b237288001bb14f7`，提交时间 `2026-11-11T04:55:22+08:00`，dirty 174。
  - Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`，提交时间 `2026-11-22T13:06:56-05:00`，dirty 0。
  - llama.cpp：`/Users/fei/code/llama.cpp`，HEAD `459ab1cdd3c566168c814b6f50cb1a7e6eb79914`，提交时间 `2026-11-11T10:46:13+02:00`，dirty 0。
- 证据边界：本轮结论以当前磁盘源码、TOML/CMake 档案、本机门禁日志和仓内审计台账为准；未提交 diff、README、fixture、目录名、历史远端日志不能单独证明生产激活。llama.cpp 为 C/C++/CUDA/OpenCL/Python 混合仓，24 维口径保持不变，Rust 专属维度按等价语言风险映射：`unsafe` 映射到原生内存安全风险，`依赖` 映射到外部/系统依赖宽度，`自研测试框架` 映射到自有 C++/Python/CTest 测试组织方式。
- 评分口径：每维 0–10；加权总分 `Σ(权重 × 维度分)`，满分 1000，归一化为 10 分制。`unknown` 不加分；“定义存在”不等于“CLI 装配、运行时选中、真机发射、外部客户端闭环”。

## 1. 第一屏结论

### 1.1 r26 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 本轮裁决 |
|---|---:|---:|---|
| llama.cpp | 768 | **7.68** | 推理引擎、GGUF 序列化、服务路由、量化类型、CPU/GPU 后端面与模型架构覆盖最成熟；训练反传/优化器/数据集是压缩在 `ggml-opt` 内的实验性数值优化面，不是完整 LLM 训练框架。 |
| Burn | 749 | **7.49** | 体系化 crate、张量/NN/训练/后端/IR 与 autodiff 结构最完整；本轮 clippy 在 `-D warnings` 下失败，远程 codegen 7 例连接拒绝，exclude 段仍有 2 条 WGSL autodiff cast 失败。 |
| 主仓 `Documents/llm` | 617 | **6.17** | 本轮 `serve` 命令轴、`Engine::assemble_engine`、服务 accept 循环、鉴权限流与参考栈装配已接通；但本机门禁存在 fmt/clippy/测试挂起问题，参考参数袋仍是全 1 连通性占位，真实权重、后端设备张量和训练闭环未完全越过。 |
| llm.u | 439 | **4.39** | 训练/引擎/KV/RL/distill/offload 静态面较宽；HTTP 服务仍以纯路由逻辑为主，fmt 未通过，criterion benchmark 因缺失 fixture 退出 101。 |

### 1.2 与 r25 主仓分数关系

- 主仓：r25 **5.93** → r26 **6.17**，净增 **24** 分。
- 本轮加分来自：服务命令轴接通、引擎装配门面、远端审计台账补回的后端面、执行链路可见度提高。
- 本轮扣分来自：fmt 未通过、clippy `-D warnings` 失败、默认测试在三条传输鉴权用例处挂起后被 SIGKILL，`backends-all` 未能在本轮默认门禁之后继续闭合。
- llm.u 与 Burn 的 HEAD 未变，r26 分数沿用本轮新门禁复核后的同一静态裁决；llama.cpp 为本轮新纳入对照仓。

### 1.3 为什么代码变多不等于分数线性上涨

代码行数只在被证据确认的维度加分。本轮权重最高、最容易被“看起来已有”误导的维度是：

- `执行成熟度` 权重 12：需要命令入口 → 画像 → 引擎/模型/分词器 → 后端选中 → 内核发射 → 采样输出形成可观察闭环；主仓当前闭环仍主要是 CPU reference + 全 1 参考袋。
- `推理服务` 权重 14：需要外部客户端可访问的真实服务边界。主仓已有 HTTP/前缀帧、鉴权、限流、loopback 测试和 accept 线程派发，但路由仍是内部 `/generate`，不是完整 OpenAI 兼容服务；三条鉴权拒绝用例存在挂起。
- `后端广度` 权重 7：目录、feature、TOML 档案不等于真机句柄/内核发射/数值对拍。主仓远端台账记录了 Win CUDA/OpenCL/Vulkan 与 sha1 MUSA 复测，但本轮未 SSH 重跑；本机 `backends-all` bridge 缺口仍未在本轮闭合。
- `量化精度` 权重 9：codec 回环和量化类型枚举存在，不等于低比特 GEMM/后端内核在生产路径完成跨栈对拍。
- `自动微分/优化器/训练`：llama.cpp 虽然有 `ggml-opt` 的 backward、AdamW/SGD、MSE/CE 与数据集分片，但它是独立数值优化面，没有形成 Burn/llm.u 那样的模块级训练栈。

## 2. 代码量统计

### 2.1 Rust 三仓

排除 `target/`、`.git/`、`.idea/`、`fuzz/target/` 生成目录；Rust 行数以全仓 `.rs` 文件 `wc -l` 为准。

| 仓库 | `.rs` | Rust 行 | Cargo manifest | 非 Cargo TOML | Markdown | CI YAML | `unsafe` 词频 | 裸 `#[test]` | rstest 入口 | 运行时依赖 | optional 依赖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 165 | 76,981 | 5 | 36 | 92 | 1 | 163 | 6 | 1,554 | 15 | 6 |
| llm.u | 349 | 104,789 | 15 | 22 | 59 | 1 | 558 | 1,128 | 0 | 112 | 5 |
| Burn | 1,989 | 490,469 | 66 | 14 | 135 | 11 | 263 | 6,758 | 0 | 466 | 134 |

主仓顶层分布：

| 区域 | `.rs` | 行数 |
|---|---:|---:|
| `testkit` | 20 | 8,657 |
| `src/device` | 6 | 7,431 |
| `src/reference.rs` | 1 | 7,160 |
| `src/nn` | 10 | 6,222 |
| `src/std` | 16 | 5,096 |
| `src/format` | 5 | 4,875 |
| `src/train` | 9 | 4,648 |
| `src/cli` | 8 | 4,624 |
| `src/weight` | 9 | 4,375 |
| `src/graph.rs` | 1 | 2,494 |
| `src/engine` | 8 | 2,403 |
| `src/dtype` | 4 | 2,396 |
| `xtask` | 6 | 2,297 |
| `src/profile.rs` | 1 | 2,196 |
| `src/compress` | 6 | 1,670 |
| `agent` | 4 | 1,321 |
| `src/storage.rs` | 1 | 1,196 |
| `src/tile` | 5 | 1,157 |
| `src/prof` | 5 | 1,042 |
| 其余 `src` 根文件与小模块 | 31 | 3,111 |

主仓静态计数：37 个 `OpKind` 变体（含 `Custom(String)`）、33 个已注册 `ref-*` 参考内核、27 个 DType 变体、14 个 NN 注册表族、6 个线格式 codec。

### 2.2 llama.cpp 源码分类统计

排除 `models/`、`docs/`、`testdata/`、`node_modules/`、构建产物与模型数据；按源码目录分类。

| 分类 | 文件数 | 行数 | 主要语言/说明 |
|---|---:|---:|---|
| native core（`src` + `ggml/src` + `include`） | 1,205 | 559,869 | C/C++/CUDA/OpenCL/Metal/HIP/CANN/Vulkan/SYCL/OpenVINO 等后端与 ggml 内核 |
| `common` | 96 | 45,153 | CLI、参数、分词、采样、上下文公共工具 |
| 核心 + common 合计 | 1,301 | 605,022 | 框架原生主体 |
| `tests` | 87 | 67,822 | C++/C/Python 行为、后端算子、KV、采样、语法、量化测试 |
| `examples` | 54 | 18,453 | 示例程序与对照用法 |
| `tools`（含 Web UI） | 1,025 | 220,328 | server、量化、tokenizer、Web 前端与工具脚本 |
| `conversion` / `gguf-py` | 142 | 48,836 | 权重转换与 GGUF Python 工具链 |
| `scripts` / `ci` | 30 | 13,646 | CI、打包、发布脚本 |

llama.cpp 静态计数：176 个 `src/models/*.cpp` 模型实现文件；后端目录覆盖 CPU、BLAS、CUDA、HIP、Metal、MUSA、OpenCL、OpenVINO、CANN、Hexagon、VirtGPU、RPC、SYCL、Vulkan、WebGPU、ZDNN/ZENDNN；`ggml_type` 枚举至 `GGML_TYPE_COUNT = 44`，包含 F32/F16/BF16/F64/F8、Q4/Q5/Q8、K-quants、IQ-quants、TQ、MXFP4、NVFP4、Q1/Q2、I8/I16/I32/I64 等类型。

## 3. 本轮门禁结果

### 3.1 门禁汇总

| 仓库 | check / configure | fmt | clippy / build | test | 测试聚合与失败 |
|---|---:|---:|---:|---:|---|
| 主仓 | check 0 | fmt 1 | clippy 101 | 默认 test 被挂起后 SIGKILL | 挂起前 1,242 个测试 `ok`，0 条已记录失败；三条传输鉴权拒绝用例未在 150 秒内退出；`backends-all` 未在本轮默认挂起后继续完成。 |
| llm.u | check 0 | fmt 1 | clippy 0 | test 101 | 已聚合前置段 14 passed / 0 failed / 5 ignored；criterion benchmark 读取缺失 fixture 后 panic 退出 101。 |
| Burn | check 0 | fmt 0 | clippy 101 | test 101 | 全工作区远程段 1 passed / 7 failed；`--workspace --exclude burn` 738 passed / 2 failed / 2 ignored。 |
| llama.cpp | configure 0；`llama` target build 0 | 不适用 | full build 2 | 未执行 CTest | 完整 `all` 目标被缺少预构建 UI 资产阻塞；CPU 库目标 `llama` 编译通过；测试清单来自 CMake 注册，未在本轮逐条运行。 |

### 3.2 主仓门禁细节

- `cargo check --all-targets`：退出 0。
- `cargo fmt --all --check`：退出 1，日志 12 行格式差异。
- `cargo clippy --all-targets -- -D warnings`：退出 101；12 处测试变量 `unused_mut`，1 处 `needless_option_as_deref`；bin 编译因此失败。
- `cargo test --all-targets`：挂起后被 SIGKILL；挂起前日志统计 1,242 个 `ok`，无已记录 `FAILED`。
- 挂起点集中在传输鉴权拒绝用例：
  - `tcp_stream_rejects_missing_handshake_token`
  - `tcp_stream_rejects_wrong_handshake_token`
  - `tcp_stream_reports_sync_response_over_frame`
- 失败性质：不是数值对拍失败，而是测试/连接生命周期边界没有在对端关闭或错误回写后解除阻塞；在评分中记入测试门禁与服务健壮性赤字，不计入模型数值能力。

### 3.3 llm.u 门禁细节

- check/clippy 通过；fmt 退出 1。
- `cargo test --all-targets` 在 criterion benchmark 处退出 101：`crates/benches/src/crit.rs:156:39` 读取 `{CARGO_MANIFEST_DIR}/../cli/tests/fixtures/composite_softmax.toml`，日志为 `composite fixture: Io(Os { code: 2, kind: NotFound, message: "No such file or directory" })`。
- 已通过前置测试聚合：14 passed / 0 failed / 5 ignored。

### 3.4 Burn 门禁细节

- check/fmt 通过；clippy `-D warnings` 退出 101。
- clippy 主要问题：`pytorch-tests` 测试代码 11 处 `redundant field names in struct initialization`；另有 unused workspace dependency 警告。
- 远程 codegen 7 例：`nothing answered after trying for 15.75s (connection refused); is the server running?`，本机未启动远程服务。
- exclude 段两条失败：`autodiff::base::cast::cast_keeps_gradient_flow`、`autodiff::checkpointing::cast::cast_keeps_gradient_flow`；panic 指向 WGSL kernel validation error。

### 3.5 llama.cpp 门禁细节

- CMake 配置：`cmake -S . -B /tmp/llama-r26 -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF ...` 退出 0。
- CPU 库目标：`cmake --build /tmp/llama-r26 --target llama -j2` 退出 0，产出 `libllama.dylib`。
- 完整 `all` 构建退出 2：`tools/ui` 校验缺少预构建 `bundle[hash].js`、`bundle[hash].css`、`workbox[hash].js`；这是前端产物缺失，不是 native 编译错误。
- CTest 未在本轮逐条运行；`tests/CMakeLists.txt` 注册了 behavior/backend/model/python 等标签测试，含 tokenizer、grammar、sampling、batch alloc、KV cache、chat、server component、JSON schema、thread safety、mmap、backend tensor、matmul、rope、conv、gelu、quantize、gguf 等用例。

### 3.6 本轮日志回链

- 主仓：`/tmp/r26-main-check.log`、`/tmp/r26-main-fmt.log`、`/tmp/r26-main-clippy.log`、`/tmp/r26-main-test.log`。
- llm.u：`/tmp/r26-u-check.log`、`/tmp/r26-u-fmt.log`、`/tmp/r26-u-clippy.log`、`/tmp/r26-u-test.log`。
- Burn：`/tmp/r26-burn-check.log`、`/tmp/r26-burn-fmt.log`、`/tmp/r26-burn-clippy.log`、`/tmp/r26-burn-test.log`、`/tmp/r26-burn-test-exclude-burn.log`。
- llama.cpp：`/tmp/r26-llama-configure.log`、`/tmp/r26-llama-build.log`、`/tmp/r26-llama-llama-build.log`。

## 4. 固定 24 维评分矩阵

固定权重：张量类型 3、后端广度 7、执行成熟度 12、算子覆盖 6、NN 层 4、自动微分 2、优化器 2、调度训练 2、损失 2、指标 1、数据集 1、序列化 3、推理服务 14、分布式 3、量化精度 9、随机数 3、内核 DSL 4、架构 4、测试门禁 3、生态文档 2、unsafe 4、依赖 4、图 IR/形状 3、自研测试框架 2。

| # | 维度 | 权重 | 主仓 | 主仓加权 | llm.u | llm.u 加权 | Burn | Burn 加权 | llama.cpp | llama 加权 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | 6 | 18 | 5 | 15 | 9 | 27 | 9 | 27 |
| 2 | 后端广度 | 7 | 6 | 42 | 5 | 35 | 8 | 56 | 9 | 63 |
| 3 | 执行成熟度 | 12 | 6 | 72 | 4 | 48 | 8 | 96 | 9 | 108 |
| 4 | 算子覆盖 | 6 | 7 | 42 | 5 | 30 | 8 | 48 | 9 | 54 |
| 5 | NN 层 | 4 | 7 | 28 | 5 | 20 | 9 | 36 | 8 | 32 |
| 6 | 自动微分 | 2 | 5 | 10 | 4 | 8 | 9 | 18 | 4 | 8 |
| 7 | 优化器 | 2 | 6 | 12 | 5 | 10 | 8 | 16 | 4 | 8 |
| 8 | 调度训练 | 2 | 6 | 12 | 6 | 12 | 8 | 16 | 5 | 10 |
| 9 | 损失 | 2 | 7 | 14 | 5 | 10 | 8 | 16 | 4 | 8 |
| 10 | 指标 | 1 | 3 | 3 | 3 | 3 | 9 | 9 | 4 | 4 |
| 11 | 数据集 | 1 | 5 | 5 | 4 | 4 | 8 | 8 | 4 | 4 |
| 12 | 序列化 | 3 | 8 | 24 | 6 | 18 | 9 | 27 | 10 | 30 |
| 13 | 推理服务 | 14 | 5 | 70 | 2 | 28 | 5 | 70 | 9 | 126 |
| 14 | 分布式 | 3 | 4 | 12 | 3 | 9 | 8 | 24 | 3 | 9 |
| 15 | 量化精度 | 9 | 7 | 63 | 5 | 45 | 7 | 63 | 10 | 90 |
| 16 | 随机数 | 3 | 5 | 15 | 4 | 12 | 8 | 24 | 5 | 15 |
| 17 | 内核 DSL | 4 | 4 | 16 | 4 | 16 | 8 | 32 | 7 | 28 |
| 18 | 架构 | 4 | 8 | 32 | 6 | 24 | 9 | 36 | 8 | 32 |
| 19 | 测试门禁 | 3 | 4 | 12 | 5 | 15 | 6 | 18 | 6 | 18 |
| 20 | 生态文档 | 2 | 7 | 14 | 5 | 10 | 8 | 16 | 9 | 18 |
| 21 | unsafe / 原生内存风险 | 4 | 8 | 32 | 4 | 16 | 8 | 32 | 3 | 12 |
| 22 | 依赖 | 4 | 8 | 32 | 7 | 28 | 6 | 24 | 7 | 28 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 5 | 15 | 9 | 27 | 8 | 24 |
| 24 | 自研测试框架 | 2 | 8 | 16 | 4 | 8 | 5 | 10 | 6 | 12 |
|  | **合计** | **100** |  | **617** |  | **439** |  | **749** |  | **768** |

## 5. 主仓 r26 证据链与裁决

### 5.1 本轮已接通链路

| 链路 | 证据定位 | 已确认状态 | 未闭合边界 |
|---|---|---|---|
| 服务命令轴 | `src/cli/cmd.rs:21-43` `Handler::Serve`；`:101-106` `serve` 条目；`src/cli/app.rs:212-227` `serve` 调 `Engine::assemble_engine`、`TcpServer::bind`、`server.serve()` | `serve` 已进入封闭命令轴；服务配置、引擎装配、端口绑定和 accept 循环在同一生产处理器内接通。 | 仍只有内部 `/generate` 通道；无完整 OpenAI/Anthropic 兼容路由；三条鉴权拒绝测试挂起；真实外部客户端压测未做。 |
| 引擎装配门面 | `src/engine/engine.rs:92-128` `assemble_engine`：画像 → dispatcher/context → 模型栈超参 → reference bag → 层根 → 分词器 → KV 块表；`src/engine/model.rs:104-117` `from_shipped_archive`；`src/engine/tokenizer.rs:44-106` 分词器档案与词表对账 | 画像、模型蓝图、参考参数袋、查表分词器、KV 几何在装配期串联；有 `engine_assemble_engine_wires_reference_stack` 测试。 | `reference_bag` 为全 1.0 连通性占位；真实权重数值装载、设备参数/梯度搬运、模型语义正确性未闭合。 |
| 服务传输层 | `src/cli/transport.rs:860-902` bind/accept/serve 线程派发；`:905-911` HTTP/前缀帧探测；`:918` 服务锁与 Outcome；鉴权门、连接限流器、SSE/chunked 响应在同文件装配 | 每连接许可证、线程作用域、协议探测、同步/流式通道、token/bearer 鉴权和 max_tokens 钳制均有代码与 loopback 测试锚点。 | 阻塞 accept 由线程作用域串行起协程式任务；无 async 运行时、连接超时、请求超时、限流回退队列、健康检查、客户端观察点；鉴权拒绝路径存在挂起。 |
| 计算图 IR | `src/graph.rs:1-9` Graph/形状推导/PassPipeline/Graph::lower/VMExecutor；节点/常量、形状对账、CSE、死分支回收、寄存器 lowering 与 VM 指令流 | 图拓扑、形状校验、基础优化和 lowering 面较 r25 更完整。 | 融合、常量折叠、内存规划预留；图尚未接管生产 Engine/Model 主路径。 |
| 进程内通信 | `src/cli/protocol.rs:91` `LocalCommunicator`；`:235` `CollectiveCommunicator`；all_reduce/all_gather/reduce_scatter/broadcast；`:508-515` InMemory/Rpc/Nccl 后端选择 | 多线程进程内多 rank 集合语义有实现和对拍测试。 | RPC 跨进程 bootstrap、NCCL/MPI、设备侧张量集合通信仍未闭合。 |
| 反传录制 | `src/train/trace.rs:38-123` Trace/叶子/forward_op/Recorder；`src/nn/layer.rs` tracked 前向契约；基础层 tracked 覆写 | 参数叶子、算子 adjoint、常量占位和层 tracked 前向签名已接通。 | `Trainer` 仍接收闭包产出的图与根梯度；层树自动挂 adjoint、损失根梯度自动接图、设备参数/梯度搬运未闭合。 |
| 优化器/调度/损失 | `src/train/optimizer.rs` SGD/AdamW；`src/train/scheduler.rs` Constant/Linear/Cosine/Step/Warmup/Exp/Noam/组合；`src/train/loss.rs` 回归/分类/序列/蒸馏与 MSE/MAE/CE/perplexity/KL/JS/Huber/LP/grad/clip | 训练静态面较宽，配置校验和因子测试在位。 | 优化器更新仍偏主机参考轨；未接设备后端参数、梯度张量与异步优化。 |
| 远端后端台账 | `.cargo/agent/ledger.tsv` D177；`docs/phase2-a1-remote-backend-rollout.md:223-229` | 台账记录：sha1 MUSA driver 23 passed / 0 failed、全 lib 1155 passed / 0 failed；Win default lib 1128 passed / 0 failed；Win CUDA 24/0、OpenCL 25/0、Vulkan 22/0；testkit 172 passed / 0 failed。 | 本轮未 SSH 重跑；SYCL 仍缺 oneMKL SYCL DLL；region41 连接拒绝；ROCm 无真机；本机 `backends-all` bridge 状态未在本轮默认挂起后继续完成；台账不能替代本轮真机观测。 |

### 5.2 主仓强项

1. **架构与契约抽象（8/10）**：`Layer`、`Model`、`Tokenizer`、`Dataset`、`Rng`、`InferenceService`、`Backend`、`Recorder`、`Communicator` trait 边界清晰；TOML 档案承担设备、算子、层族、模型栈、权重配置事实源；装配、工厂、参数树与设备上下文分离。
2. **依赖克制（8/10）**：默认路径只保留轻量解析与基础密码原语，原生绑定多为 optional feature；未把重型 async/RPC/UI 框架拖入默认路径。
3. **自研测试体系（8/10）**：仓内自定义 `rstest!` 入口 1,554 处；挂起前 1,242 个测试已通过。
4. **序列化与权重组织（8/10）**：weight manifest、条目校验、shard/format、压缩 codec、checkpoint、量化编解码静态面完整；6 个线格式 codec 有主机回环测试。
5. **算子与 NN 覆盖（7/10）**：37 个 OpKind、33 个参考内核、14 个 NN 注册表族；CPU 参考轨覆盖 matmul/gemv/attention/norm/embedding/softmax/gelu/conv1d/SSM/MIMO/RoPE 与一组反向梯度内核。
6. **图 IR/形状（7/10）**：图节点/边/常量、形状推导、CSE、死分支回收、lowering 与 VM 执行器已落地测试；仍缺融合与内存规划。

### 5.3 主要赤字

| 维度 | 分数 | 限制与证据 |
|---|---:|---|
| 执行成熟度 | 6 | `assemble_engine` 可装配参考栈并进入引擎单步回路；但参考袋全 1、分词器为查表实现、真实 LLM 权重与后端设备张量未接入。 |
| 推理服务 | 5 | serve 命令、线程派发、鉴权限流、HTTP/SSE/前缀帧 loopback 测试在位；但路由范围窄、外部客户端闭环未验证，三条拒绝用例挂起。 |
| 后端广度 | 6 | 远端台账记录 CUDA/OpenCL/Vulkan/MUSA 真机对拍；本轮未复测，SYCL/ROCm/region41 仍有明确缺口，本机后端桥未闭合到生产张量对象。 |
| 自动微分 | 5 | Trace/Recorder 与层 tracked 前向存在；训练编排仍收闭包图与根梯度，层树自动录制到设备参数/梯度搬运未闭合。 |
| 数据集 | 5 | `Dataset/VecDataset/DataLoader/BatchConfig/DistributedSampler` 已实现；未接文件语料、tokenize 数据集、异步预取、张量化与设备搬运。 |
| 指标 | 3 | 仅基础 accuracy/top-k；缺体系化 metric 注册、聚合、日志导出与跨训练基准。 |
| 分布式 | 4 | 进程内集合通信与 P2P 队列有测试；跨进程 RPC bootstrap、NCCL/MPI、设备侧张量集合通信未闭合。 |
| 内核 DSL | 4 | 内核以 Rust reference 函数 + TOML 档案 + native bridge 承载；没有可移植 GPU kernel IR、融合 pass 或高阶 shading DSL。 |
| 测试门禁 | 4 | check 通过，但 fmt 红、clippy 红、默认测试挂起；门禁成熟度被本轮静态门与测试生命周期问题压住。 |

## 6. llm.u 裁决

### 6.1 静态优势

- 训练面：`crates/train/src/trainer.rs` 有 `Session/Trainer`，支持 warmup、cosine、梯度累积、权重衰减；`optim.rs` 有 SGD 与 Adam；`rl.rs` 有 rollout、importance ratio、objective、GAE、GRPO 基线与 REINFORCE objective；`distill.rs` 有教师目标；`offload.rs` 有 GPU/CPU 驻留与梯度搬运面。
- 引擎面：`crates/engine/src/scheduler.rs` 有请求队列、batch、phase、调度统计；`kv.rs` 有 page cache、radix cache、压缩几何；`exec` 侧有 kernel trait、schema、reg、plan、worker、sampler、SSM/attention 适配。
- 后端目录：`crates/device/src/backend` 下可见 CUDA/cuBLAS、Metal、Intel SYCL/OpenCL、MUSA/ROCm BLAS、host SIMD/CPU 等分支；本轮未逐一运行真机数值对账。
- 存储面：`crates/storage/src` 含 gguf、safetensors、tans、merkle、sign、pack、patch、codec 等格式/完整性工具面。

### 6.2 限制

- **服务未形成 HTTP 闭环**：`crates/serve/src/server.rs` 注释写明 HTTP 层需要 axum/tokio，当前只提供 `/v1/chat/completions`、`/v1/completions`、`unknown` 的路径路由纯逻辑；未见真实 router、TLS、SSE、连接生命周期或模型服务装配。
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
- 两条 autodiff cast 梯度流用例在 exclude 段失败。
- clippy 在 `-D warnings` 下失败：主要为测试代码 redundant field names，另有 unused dependency / lints 继承警告。
- 依赖面较厚：466 条直接运行时依赖、134 条 optional；与主仓极简依赖取向不同。

## 8. llama.cpp 裁决

### 8.1 已确认强项

| 维度 | 证据定位 | 裁决 |
|---|---|---|
| 张量类型 | `ggml/include/ggml.h:690-722` `ggml_tensor`：type、backend buffer、`ne[]`、`nb[]`、op、flags、src、view、data；`:667-673` input/output/param/loss/compute 标志 | 多维张量、视图、stride、后端缓冲与计算图对象定义成熟；评分 9。 |
| 后端广度 | `ggml/src` 下 CPU/BLAS/CUDA/HIP/Metal/MUSA/OpenCL/OpenVINO/CANN/Hexagon/VirtGPU/RPC/SYCL/Vulkan/WebGPU/ZDNN/ZENDNN 目录 | 后端覆盖面宽；本轮 CPU 库目标编译通过，其他后端未在本机全量构建/真机复测；评分 9 以源码与后端目录证据为主，真机表现保持 unknown。 |
| 执行成熟度 | `src/llama-context.cpp`、`src/llama-kv-cache*.cpp`、`src/llama-sampler.cpp`、`src/llama-model.cpp`；examples/tools 提供 CLI/server/量化/转换工具 | 推理上下文、KV 缓存、采样、模型加载、批量解码与服务工具链是成熟生产形态；评分 9。 |
| 算子/NN | `ggml/src/ggml.c` 及 CPU/CUDA/Metal/OpenCL/Vulkan 后端；`src/models` 176 个模型实现文件 | 算子与架构覆盖宽；评分算子 9、NN 8。 |
| 序列化 | GGUF 为一等公民；`src/llama-model-loader.cpp`、`src/llama-model-saver.cpp`、`src/llama-vocab.cpp`、GGUF Python 转换工具 | 模型权重、元数据、词表、保存/加载与生态工具链成熟；评分 10。 |
| 推理服务 | `tools/server/server.cpp:170-205`：`/health`、`/props`、`/models`、`/completions`、`/v1/completions`、`/chat/completions`、`/v1/chat/completions`、`/v1/responses`、audio transcription/speech、WS realtime、messages、infill、embeddings、rerank、tokenize/detokenize/apply-template | 服务路由面广，覆盖 OpenAI 兼容、Anthropic 消息、嵌入、重排、音频、实时 WS；评分 9。 |
| 量化精度 | `ggml/include/ggml.h:392-436` 39 个活跃类型枚举；`ggml/src/ggml-quants.c` 与各后端量化 kernel；`tests/test-quantize-fns.cpp`、`test-fp8*` 测试 | 低比特族系完整，量化回环/性能测试在 CMake 清单内；评分 10。 |
| 图 IR/形状 | ggml compute graph、tensor shape/stride、graph build/alloc/scheduler 体系 | 计算图与形状/缓冲分配体系成熟；评分 8。 |

### 8.2 训练侧边界

`ggml/src/ggml-opt.cpp` 不是空白：

- `:16-28` `ggml_opt_dataset`：data/labels、ndata、shard、permutation。
- `:86-130` dataset 初始化与 CPU 后端缓冲分配。
- `:150-193` shuffle 与 batch 取数。
- `:223-258` 默认/固定优化器参数，`GGML_OPT_OPTIMIZER_TYPE_ADAMW`。
- `:386-428` MSE/CE/error 等 loss 构造。
- `:488-490` forward/backward graph 与梯度累加。

但训练侧仍应低分：

- 自动微分 4：有 backward graph、梯度累加与 param/loss 标志，但不是 Burn 那样贯穿模块层、梯度图、检查点、autodiff 后端的完整框架。
- 优化器 4：AdamW/SGD 存在，优化状态面有限，未见完整 LR scheduler、正则、分布式优化、设备优化器后端生态。
- 调度训练 5：推理 continuous batching 强，但训练只有 opt period、batch/shard/shuffle 类基础调度。
- 损失 4：MSE/CE/error 等基础损失，未见分类/序列/蒸馏/RL/metric 体系。
- 数据集 4：内存 dataset + shard/batch，不是文件语料、tokenizer 流水线、分布式数据集与张量化训练管线。
- 分布式 3：存在 RPC 后端目录与设备拆分入口，但没有主仓/Burn 式通信 trait 或 NCCL/MPI 多节点训练集合通信体系。
- 指标 4：`ncorrect` 等基础统计，未见体系化训练指标注册与导出。

### 8.3 本机构建限制

- CPU `llama` 库目标编译通过。
- 完整 `all` 构建被 Web UI 预构建资产阻塞；本轮未运行 CTest，未对 CUDA/Metal/OpenCL/Vulkan/SYCL/CANN/ROCm/Hexagon 等后端做本机或远端真机对拍。
- 因此后端广度、量化 kernel 性能、服务并发吞吐和远程设备行为均有源码证据，但运行时性能/正确性仍属未在本轮观测的 unknown。

## 9. 跨仓对比判断

### 9.1 主仓 vs llama.cpp

- llama.cpp 领先：推理服务、执行成熟度、GGUF 序列化、量化类型、后端目录广度、模型架构覆盖、工程文档与测试清单。
- 主仓领先：Rust trait/配置契约清晰度、依赖克制、自研 rstest 框架、图 IR/VM lowering 与架构分离设计。
- 主仓最需要向 llama.cpp 学习的不是继续堆文件，而是把“参考栈装配 → 真实权重加载 → 后端缓冲/张量 → 采样输出 → 外部 HTTP 客户端”的主路径压成可运行、可压测、可回链的闭环。

### 9.2 主仓 vs Burn

- Burn 在张量类型、NN、autodiff、优化器、训练、损失、指标、数据集、分布式、RNG、内核 DSL、架构与 IR 上有体系化 crate 和大量公共表面。
- 主仓当前更接近“强配置、强契约、强测试骨架”：代码密度高、依赖少、档案完整，但生产闭环宽度和成熟度仍落后一个代际。

### 9.3 主仓 vs llm.u

- llm.u 领先：训练闭环组件（session/accumulation/RL/distill/offload）、引擎调度/KV/worker 静态面、数据集与 tokenize 工具链。
- 主仓领先：架构契约、序列化/量化 codec、自研测试框架、TOML 配置事实源、类型化张量缝、图 IR/VM lowering。
- 共同缺口：真实生产服务闭环、多后端本机激活、完整模块级 autodiff 与训练到设备参数的闭环。

## 10. 未覆盖与 unknown 清单

1. 本轮主仓未 SSH 到 region41、Win、sha1；远端台账只作为历史审计证据，CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 的本轮真机句柄、内核发射、数值对拍与性能均为 unknown。
2. 主仓未复核到真实 LLM 权重加载后的端到端文本生成；当前 `reference_bag` 为全 1.0 连通性占位。
3. 主仓 TCP/HTTP 服务只复核到命令轴、bind、accept/线程派发、协议探测、鉴权限流与 loopback 测试；未见生产 async 运行时、连接/请求超时、健康检查、完整 OpenAI 兼容路由、外部客户端压测。
4. llm.u 后端分支只做目录与符号级检索；未在本机逐一运行后端桥接与数值对账。
5. Burn 远程 codegen 失败依赖未启动的外部服务；WGSL/f64 能力、CUDA/WGPU/ROCm 真机表现本轮未单独观测。
6. llama.cpp 完整测试套件未逐条运行；Web UI 预构建资产缺失；各 GPU 后端本机/远端真机表现、吞吐、内存峰值与数值精度本轮未观测。
7. 性能、内存峰值、吞吐、编译时间不在本轮 24 维评分内；本轮只裁决源码结构、装配边界与门禁可观察结果。

## 11. 主仓下一步闭环优先级

| 优先级 | 闭环项 | 影响维度 | 最小可验证动作 |
|---|---|---|---|
| P0 | 修掉三条传输鉴权拒绝用例挂起，恢复默认测试全绿 | 测试门禁、推理服务 | 对端未发后续帧/服务返回错误时，连接必须释放；增加超时与 EOF 分支断言；`cargo test --all-targets` 退出 0。 |
| P0 | 清 fmt 与 clippy `-D warnings` | 测试门禁、架构 | 删除测试 `mut`、修正 option deref；`cargo fmt --all --check` 与 `cargo clippy --all-targets -- -D warnings` 退出 0。 |
| P0 | 把真实权重袋从全 1 参考占位推进到 GGUF/ safetensors 装载与形状对账 | 执行成熟度、序列化、量化精度 | 加载真实小模型权重；embedding/linear/mixer 参数与蓝图形状逐项对账；前向 logits 可采样出非占位序列。 |
| P1 | 后端缓冲族从桥指针/索引推进到 `Backend::Tensor` 对象 | 后端广度、张量类型、执行成熟度 | CPU 参考后端与至少一个真机后端能分配/上下行/释放张量；引擎前向持有设备张量视图。 |
| P1 | 层前向自动挂 adjoint，损失根梯度自动接图 | 自动微分、调度训练 | `AssembledModel/Layer` 前向产出可反向图；不用闭包手工交付完整 `GradGraph`。 |
| P1 | 数据集接文件语料、tokenizer、张量化与设备搬运 | 数据集、调度训练 | `DataLoader` 产出可直接进入训练步的批量张量；支持 epoch/shuffle/distributed rank/world。 |
| P2 | 服务补完整 OpenAI 兼容路由、健康检查、超时与限流回退 | 推理服务 | `/v1/chat/completions`、`/v1/completions`、`/v1/embeddings` 可由外部客户端调用；流式 chunk、错误码、连接生命周期可观测。 |
| P2 | RPC/NCCL 跨进程通信与设备侧集合通信 | 分布式 | 多进程 endpoint bootstrap 可建链；all_reduce 等操作能在设备张量上执行并对拍。 |
| P2 | 指标体系化注册、聚合与日志导出 | 指标 | 每个训练步可产出 accuracy/top-k/loss/grad norm，并进入统一 metric 收集器。 |
| P2 | 内核 DSL / IR 融合层 | 内核 DSL、图 IR | 算子表达式可 lowered 到后端可执行计划，并保留形状、dtype、输入输出校验、融合与内存规划。 |
