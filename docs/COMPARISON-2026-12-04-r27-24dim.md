# r27 三仓 24 维源码级深度对比报告

- 生成时间：2026-12-04（Asia/Shanghai）
- 本轮仓库：
  - 主仓：`/Users/fei/Documents/llm`，HEAD `e3a8b34a8b2d921a64bad060ebdbf471baa3cc13`，提交时间 `2026-12-04T21:34:02+08:00`，提交信息 `R88 空档 TOML 分级盘点: 三 0 字节档前置结构/消费方缺失不强填成死文件, llm/rocm 空置为正确设计`；tracked 工作树干净，10 项未跟踪文档/审计路径。
  - llm.u：`/Users/fei/code/llm.u`，HEAD `cf4e8fe37bb533c47d3bc0b5b237288001bb14f7`，提交时间 `2026-11-11T04:55:22+08:00`，提交信息 `perf(plan-a): cut serving hot path and harden resident graph fallback`；dirty 174。
  - Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`，提交时间 `2026-11-22T13:06:56-05:00`，提交信息 `feat(attention): caches state their depth; reduce takes its workspace (#6581)`；dirty 0。
- 证据边界：本轮结论以当前磁盘源码、TOML 档案、本机门禁日志和仓内审计台账为准。未提交 diff、README、fixture、目录名、历史远端日志不能单独证明生产激活；仓内远端台账只作为历史审计证据，本轮未重新 SSH 复测。
- 评分口径：每维 0–10；加权总分 `Σ(权重 × 维度分)`，满分 1000，归一化为 10 分制。`unknown` 不加分；“定义存在”不等于“CLI 装配、运行时选中、真机发射、外部客户端闭环”。

## 1. 第一屏结论

### 1.1 证据矩阵

| 点名阶段 | literal locator | observed branch / callee | claim scope | status |
|---|---|---|---|---|
| 主仓快照 | `/Users/fei/Documents/llm` @ `e3a8b34` | tracked 干净；未跟踪 r23–r27 对比文档与 audit 目录 | 本轮静态统计与门禁基于该工作树 | confirmed |
| 主仓默认门禁 | `/tmp/r27-main-check.log`、`/tmp/r27-main-fmt.log`、`/tmp/r27-main-clippy.log`、`/tmp/r27-main-test.log` | check 0、fmt 0、clippy 0；lib 1148 passed / 7 ignored，bin 108 passed | 默认 feature 下静态门与本机测试通过 | confirmed |
| 主仓后端面 | `/tmp/r27-main-backends-test.log` | `backends-all` 1201 passed / 4 failed / 7 ignored；失败为 CUDA/MUSA buffer roundtrip 与 sgemm_idx | 本机聚合后端桥仍有 4 条 native bridge 缺口 | confirmed |
| 主仓服务链 | `src/cli/app.rs:212-227`；`src/cli/transport.rs:857-930` | `serve` → `Engine::assemble_engine` → `TcpServer::bind` → `serve()`；accept 线程派发、HTTP/帧探测、鉴权、限流、同步/流式分支 | 内部 TCP 服务边界与 loopback 测试已接通；不是完整 OpenAI 兼容服务 | confirmed |
| 主仓装配与权重 | `src/engine/engine.rs:92-128`；`src/weight/config.rs:120-128,458-487,564`；`src/format/mod.rs:207,240,258,269` | `load_bag` 按 File/Shard/Remote/RemoteShards 走格式门面；无来源时回 `reference_bag`；真实装载袋套 naming/adapter | 四源装载接缝与映射链在位；仓内无真实 checkpoint 样本，端到端真实数值仍 unknown | confirmed / unknown |
| llm.u 快照 | `/Users/fei/code/llm.u` @ `cf4e8fe` | dirty 174；训练/引擎/设备/存储/serve 多 crate | 静态面以工作树为准；dirty 不作为已发布生产事实 | confirmed |
| llm.u 门禁 | `/tmp/r27-u-check.log`、`/tmp/r27-u-fmt.log`、`/tmp/r27-u-clippy.log`、`/tmp/r27-u-test.log` | check 0、clippy 0；fmt 1；test 101，benchmark 缺 `composite_softmax.toml` fixture | 前置测试段通过，但全量门禁未闭合 | confirmed |
| llm.u 服务 | `crates/serve/src/server.rs:6-10` | `route` 只映射 `/v1/chat/completions`、`/v1/completions`、`unknown`；注释写明 HTTP 层需 axum/tokio | 当前是路由纯逻辑，未形成真实 HTTP 服务闭环 | confirmed |
| Burn 快照 | `/Users/fei/code/burn` @ `c81a904` | dirty 0；tensor/autodiff/nn/optim/train/dataset/comm/remote/backend 等 crate 体系 | 框架结构与公共表面以当前 HEAD 为准 | confirmed |
| Burn 门禁 | `/tmp/r27-burn-check.log`、`/tmp/r27-burn-fmt.log`、`/tmp/r27-burn-clippy.log`、`/tmp/r27-burn-test.log`、`/tmp/r27-burn-test-exclude-burn.log` | check 0、fmt 0；clippy 101；全工作区远程段 1 passed / 7 connection refused；exclude 段 738 passed / 2 WGSL cast 失败 | 体系成熟，但本轮本机门禁仍有静态 lint、远程服务与 WGSL 三类失败 | confirmed |

### 1.2 r27 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 本轮裁决 |
|---|---:|---:|---|
| Burn | 749 | **7.49** | crate 体系、张量/NN/autodiff/optim/train/dataset/通信/IR 与内核 DSL 最完整；本轮 clippy、远程 codegen 与两条 WGSL autodiff cast 失败仍压住执行成熟度与门禁分。 |
| 主仓 `Documents/llm` | 652 | **6.52** | 默认门禁已清零，服务鉴权/拒绝路径、引擎装配、四源权重装载接缝和远端台账证据较 r26 明显闭合；但真实 checkpoint、设备常驻张量、跨进程通信、完整外部服务路由仍是未越过边界。 |
| llm.u | 439 | **4.39** | 训练、RL、蒸馏、offload、引擎调度/KV 与设备后端静态面较宽；HTTP 服务仍停在路由纯逻辑，fmt 未过，criterion benchmark 因缺 fixture 退出 101。 |

### 1.3 与历史主仓分数的关系

| 轮次 | 主仓总分 | 10 分制 | 主要变化 |
|---|---:|---:|---|
| r23 | 560 | 5.60 | 早期骨架与基础参考轨。 |
| r24 | 570 | 5.70 | 静态类型、档案与测试面小幅补齐。 |
| r25 | 593 | 5.93 | 默认测试与部分后端台账形成，但 `backends-all` 仍有 bridge 失败。 |
| r26 | 617 | 6.17 | serve 命令轴、引擎门面、远端台账补回；但 fmt/clippy 红、默认测试在鉴权拒绝路径挂起。 |
| r27 | 652 | **6.52** | check/fmt/clippy/默认测试全绿；服务 loopback 全通过；权重四源与 naming/adapter 装配链可见；后端面仍受本机 bridge 与远端未复测限制。 |

### 1.4 为什么“代码变多”不等于分数必然上涨

本轮评分不按代码行数或目录数量线性加分。权重最高的几个维度只承认可观察闭环：

- `执行成熟度` 权重 12：需要画像 → 引擎/模型/分词器 → 后端选中 → 内核发射 → 采样输出形成可观察链路；占位参数袋、未接入设备张量的参考轨不能等同真实 LLM 执行。
- `推理服务` 权重 14：需要外部客户端可访问的真实服务边界。内部 TCP/帧协议、鉴权、限流和 loopback 测试只覆盖到服务骨架与单连接生命周期，不覆盖完整 OpenAI 路由、async、超时、健康检查、队列与压测。
- `后端广度` 权重 7：TOML、feature、目录和桥源码不等于真机句柄、内核发射、跨栈数值对拍；历史远端台账不能替代本轮 SSH 复测。
- `量化精度` 权重 9：codec 回环、量化枚举和参考 qmatmul 存在，不等于低比特 GEMM 在生产后端路径完成跨栈对拍。
- `自动微分/优化器/训练`：优化器、调度器、损失、Trace 存在只证明训练组件在位；层树自动录制、设备参数/梯度搬运和端到端训练闭环未闭合前，不按完整训练框架加分。

因此，早期偏高分数通常来自把“定义/注册/候选实现”计成了能力；r27 口径把定义、装配、选择、运行时激活分层后，新增代码只有落到可验证链路才进入高权重维度。

## 2. 代码量统计

排除 `target/`、`.git/`、`.idea/`、`fuzz/target/` 生成目录；Rust 行数以全仓 `.rs` 文件行数为准。

### 2.1 三仓总览

| 仓库 | `.rs` | Rust 行 | Cargo manifest | 非 Cargo TOML | Markdown | CI YAML | `unsafe` 词频 | 裸 `#[test]` | rstest 入口 | 运行时依赖 | optional 依赖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 165 | 77,293 | 5 | 36 | 93 | 1 | 163 | 6 | 1,566 | 15 | 6 |
| llm.u | 349 | 104,789 | 15 | 22 | 59 | 1 | 558 | 1,128 | 0 | 112 | 5 |
| Burn | 1,989 | 490,469 | 66 | 14 | 135 | 11 | 263 | 6,758 | 0 | 466 | 134 |

### 2.2 主仓顶层分布

| 区域 | `.rs` | 行数 |
|---|---:|---:|
| `src/device` | 6 | 7,528 |
| `src/reference.rs` | 1 | 7,160 |
| `src/nn` | 10 | 6,222 |
| `src/std` | 16 | 5,097 |
| `src/format` | 5 | 4,875 |
| `src/train` | 9 | 4,648 |
| `src/cli` | 8 | 4,621 |
| `src/weight` | 9 | 4,552 |
| `src/graph.rs` | 1 | 2,494 |
| `src/engine` | 8 | 2,433 |
| `src/dtype` | 4 | 2,396 |
| `xtask` | 6 | 2,297 |
| `src/profile.rs` | 1 | 2,196 |
| `src/compress` | 6 | 1,670 |
| `agent` | 4 | 1,321 |
| `src/storage.rs` | 1 | 1,196 |
| `src/tile` | 5 | 1,157 |
| `src/prof` | 5 | 1,042 |
| `testkit` | 20 | 8,667 |

主仓静态计数：36 个封闭 `OpKind` 变体 + `Custom(String)`；33 个已注册 `ref-*` 参考内核；27 个 DType 变体；14 个 NN 注册表族；5 个线格式 codec（L2m / SafeTensors / Gguf / Torch / Numpy）；12 个量化权重类型（Q8_0、Q4_0、Q4_K、Q6_K、Q4_1、Q5_0、Q5_1、Q8_1、Q2_K、Q3_K、Q5_K、Q8_K）。

### 2.3 llm.u crate 分布（节选）

| crate | `.rs` | 行数 |
|---|---:|---:|
| `device` | 83 | 30,845 |
| `exec` | 73 | 26,660 |
| `train` | 29 | 7,821 |
| `storage` | 27 | 10,343 |
| `benches` | 15 | 4,933 |
| `config` | 20 | 4,799 |
| `cli` | 16 | 2,926 |
| `engine` | 22 | 5,677 |
| `tool` | 19 | 5,765 |
| `serve` | 15 | 1,088 |
| `fuzz` | 5 | 241 |
| `graph` | 7 | 818 |
| `kernel` | 5 | 1,451 |
| `proto` | 13 | 1,422 |

### 2.4 Burn crate 分布（节选）

| crate | `.rs` | 行数 |
|---|---:|---:|
| `burn-backend-tests` | 483 | 69,742 |
| `burn-train` | 160 | 34,366 |
| `burn-nn` | 121 | 29,613 |
| `burn-tensor` | 65 | 25,940 |
| `burn-cubecl` | 125 | 25,240 |
| `burn-fusion` | 62 | 27,313 |
| `burn-cubecl-fusion` | 58 | 14,771 |
| `burn-remote` | 69 | 17,276 |
| `burn-store` | 66 | 17,198 |
| `burn-backend` | 47 | 16,399 |
| `burn-autodiff` | 37 | 12,368 |
| `burn-optim` | 44 | 10,941 |
| `burn-dataset` | 33 | 8,062 |
| `burn-communication` | 9 | 1,591 |
| `burn-cpu` / `burn-cuda` / `burn-wgpu` / `burn-rocm` | 1 / 1 / 1 / 1 | 61 / 58 / 253 / 26 |

> 后端 crate 文件少不等于后端能力弱：Burn 的多数后端经 CubeCL/共享 backend 抽象承接；本轮只按源码、装配和门禁证据裁决，不按文件密度推断真机性能。

## 3. 本轮门禁结果

### 3.1 门禁汇总

| 仓库 | check | fmt | clippy / build | test | 测试聚合与失败 |
|---|---:|---:|---:|---:|---|
| 主仓 | check 0 | fmt 0 | clippy 0 | 默认 test 0 | lib 1148 passed / 0 failed / 7 ignored；bin 108 passed / 0 failed；examples 0。 |
| 主仓 `backends-all` | — | — | — | 101 | 1201 passed / 4 failed / 7 ignored；失败为 CUDA/MUSA buffer roundtrip 与 sgemm_idx。 |
| llm.u | check 0 | fmt 1 | clippy 0 | test 101 | 前置段 14 passed / 0 failed / 5 ignored；criterion benchmark 缺 `composite_softmax.toml` fixture 后退出 101。 |
| Burn | check 0 | fmt 0 | clippy 101 | test 101 | 全工作区远程段 1 passed / 7 failed（connection refused）；`--workspace --exclude burn` 738 passed / 2 failed / 2 ignored。 |

### 3.2 主仓门禁细节

- `cargo check --all-targets`：退出 0。
- `cargo fmt --all --check`：退出 0；r26 的 12 行格式差异已清零。
- `cargo clippy --all-targets -- -D warnings`：退出 0；r26 的 `unused_mut` 与 `needless_option_as_deref` 已清零。
- `cargo test --all-targets`：退出 0。日志结果：
  - `running 1155 tests`：1148 passed / 0 failed / 7 ignored。
  - bin 段：108 passed / 0 failed。
  - examples：0 tests。
- `cargo test --features backends-all`：退出 101；1201 passed / 4 failed / 7 ignored。四条失败：
  - `device::driver::cuda::tests::cuda_buffer_roundtrip`
  - `device::driver::cuda::tests::cuda_sgemm_idx_matches_reference`
  - `device::driver::musa::tests::musa_buffer_roundtrip`
  - `device::driver::musa::tests::musa_sgemm_idx_matches_reference`
- 失败性质：本机 native bridge/缓冲族缺口；不是参考数值对拍失败，也不是默认 CPU 参考轨回归。

### 3.3 llm.u 门禁细节

- check 0；clippy 0；fmt 退出 1，4 处格式差异。
- `cargo test --all-targets` 退出 101。前置聚合：2 + 1 + 3 + 1 + 5 + 1 + 1 = 14 passed / 0 failed / 5 ignored。
- 退出点：`crates/benches/src/crit.rs:156:39` 读取 `{CARGO_MANIFEST_DIR}/../cli/tests/fixtures/composite_softmax.toml`，日志 `composite fixture: Io(Os { code: 2, kind: NotFound, message: "No such file or directory" })`。

### 3.4 Burn 门禁细节

- check 0；fmt 0。
- clippy `-D warnings` 退出 101：`pytorch-tests` 11 处 `redundant field names in struct initialization`；另有 unused workspace dependency、unused dependency 与 `[lints]` 继承警告。
- 全工作区远程 codegen：1 passed / 7 failed；panic 为 `nothing answered after trying for 15.75s (connection refused); is the server running?`，本机未启动远程服务。
- `--workspace --exclude burn`：738 passed / 2 failed / 2 ignored；两条失败：
  - `autodiff::base::cast::cast_keeps_gradient_flow`
  - `autodiff::checkpointing::cast::cast_keeps_gradient_flow`
  - panic 指向 WGSL kernel validation error。

### 3.5 本轮日志回链

- 主仓：`/tmp/r27-main-check.log`、`/tmp/r27-main-fmt.log`、`/tmp/r27-main-clippy.log`、`/tmp/r27-main-test.log`、`/tmp/r27-main-backends-test.log`。
- llm.u：`/tmp/r27-u-check.log`、`/tmp/r27-u-fmt.log`、`/tmp/r27-u-clippy.log`、`/tmp/r27-u-test.log`。
- Burn：`/tmp/r27-burn-check.log`、`/tmp/r27-burn-fmt.log`、`/tmp/r27-burn-clippy.log`、`/tmp/r27-burn-test.log`、`/tmp/r27-burn-test-exclude-burn.log`。

## 4. 固定 24 维评分矩阵

固定权重：张量类型 3、后端广度 7、执行成熟度 12、算子覆盖 6、NN 层 4、自动微分 2、优化器 2、调度训练 2、损失 2、指标 1、数据集 1、序列化 3、推理服务 14、分布式 3、量化精度 9、随机数 3、内核 DSL 4、架构 4、测试门禁 3、生态文档 2、unsafe 4、依赖 4、图 IR/形状 3、自研测试框架 2。

| # | 维度 | 权重 | 主仓 | 主仓加权 | llm.u | llm.u 加权 | Burn | Burn 加权 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | 6 | 18 | 5 | 15 | 9 | 27 |
| 2 | 后端广度 | 7 | 6 | 42 | 5 | 35 | 8 | 56 |
| 3 | 执行成熟度 | 12 | 7 | 84 | 4 | 48 | 8 | 96 |
| 4 | 算子覆盖 | 6 | 7 | 42 | 5 | 30 | 8 | 48 |
| 5 | NN 层 | 4 | 7 | 28 | 5 | 20 | 9 | 36 |
| 6 | 自动微分 | 2 | 5 | 10 | 4 | 8 | 9 | 18 |
| 7 | 优化器 | 2 | 6 | 12 | 5 | 10 | 8 | 16 |
| 8 | 调度训练 | 2 | 6 | 12 | 6 | 12 | 8 | 16 |
| 9 | 损失 | 2 | 7 | 14 | 5 | 10 | 8 | 16 |
| 10 | 指标 | 1 | 3 | 3 | 3 | 3 | 9 | 9 |
| 11 | 数据集 | 1 | 5 | 5 | 4 | 4 | 8 | 8 |
| 12 | 序列化 | 3 | 8 | 24 | 6 | 18 | 9 | 27 |
| 13 | 推理服务 | 14 | 6 | 84 | 2 | 28 | 5 | 70 |
| 14 | 分布式 | 3 | 4 | 12 | 3 | 9 | 8 | 24 |
| 15 | 量化精度 | 9 | 7 | 63 | 5 | 45 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 4 | 12 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 8 | 32 | 6 | 24 | 9 | 36 |
| 19 | 测试门禁 | 3 | 7 | 21 | 5 | 15 | 6 | 18 |
| 20 | 生态文档 | 2 | 7 | 14 | 5 | 10 | 8 | 16 |
| 21 | unsafe / 原生内存风险 | 4 | 8 | 32 | 4 | 16 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 7 | 28 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 5 | 15 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 8 | 16 | 4 | 8 | 5 | 10 |
|  | **合计** | **100** |  | **652** |  | **439** |  | **749** |

## 5. 主仓 r27 证据链与裁决

### 5.1 已接通链路

| 链路 | 证据定位 | 已确认状态 | 未闭合边界 |
|---|---|---|---|
| 服务命令轴 | `src/cli/cmd.rs:21-43` `Handler::Serve`；`:101-106` `serve` 条目；`src/cli/app.rs:212-227` `serve` 调 `Engine::assemble_engine`、`TcpServer::bind`、`server.serve()` | `serve` 进入封闭命令轴；服务配置、引擎装配、端口绑定和 accept 循环在同一生产处理器内接通；本轮 loopback 测试全绿。 | 仍只有内部生成通道；无完整 OpenAI/Anthropic 兼容路由；无 async 运行时、连接/请求超时、健康检查、限流回退队列和外部客户端压测。 |
| 引擎装配门面 | `src/engine/engine.rs:92-128`：dispatcher/context → 栈超参 → archive → bag → registry/root → model → tokenizer → KV；`src/engine/model.rs:166-175` `forward` 取末行 vocab logits；`src/engine/tokenizer.rs:44-106` 档案装载、词表对账、build | 画像、蓝图、参考袋、查表分词器、KV 几何和模型前向在装配期串联；默认测试覆盖装配与单步回路。 | 无来源时 `reference_bag` 为全 1.0 连通性占位；真实权重数值、设备参数/梯度搬运、真实模型语义正确性未闭合；KV heads/head_dim 当前占位为 1。 |
| 权重装载与映射 | `src/weight/config.rs:120-128` `WeightSource::{File,Shard,Remote,RemoteShards}`；`:458-487` 白名单解析；`:564` `weight_source()`；`src/engine/engine.rs:136-159` `load_bag` / `decorate`；`src/format/mod.rs:207,240,258,269` | 本地文件、分片包、远端、远端分片表四条来源接缝在位；真实装载袋先 naming 过滤/改名，再 adapter 转置/列切片；缺条目或形状不符由装配器上抛。 | 仓内没有真实 checkpoint 样本；无损逐元素零容差装载对账、端到端前向 oracle、大权重内存画像和远程分片表生产运行仍待样本/后端前置。 |
| 服务传输层 | `src/cli/transport.rs:857-902` bind/local_addr/accept/serve 线程作用域；`:905-911` HTTP 与前缀帧探测；`:918` `invoke` 锁内选择流式/同步；鉴权门、连接限流器、SSE/chunked 响应在同文件装配 | 许可证、线程派发、协议探测、同步/流式、token/Bearer 鉴权、max_tokens 钳制和并发隔离均有代码与 loopback 测试锚点；r26 挂起的三条拒绝用例本轮通过。 | 阻塞线程模型；无 async、超时、健康检查、回退队列、结构化 tracing、外部客户端观察点；连接级错误走 `eprintln!`。 |
| 计算图 IR | `src/graph.rs:1-9` Graph/形状推导/PassPipeline/lower/VMExecutor；`:191` `lower`；`:442` `PassPipeline`；`:562` 死分支回收；`:940` CSE；`:1125` `VMExecutor` | 图拓扑、输入/常量/边、形状校验、CSE、死分支回收、寄存器 lowering 与 VM 指令流有实现和测试。 | 融合、常量折叠、内存规划仍预留；图尚未接管生产 Engine/Model 主路径。 |
| 进程内通信 | `src/cli/protocol.rs:235-296` all_reduce/all_gather/reduce_scatter/broadcast；`:508-515` InMemory/Rpc/Nccl 选择 | 多线程进程内多 rank 集合语义有实现和对拍测试。 | RPC 跨进程 bootstrap、NCCL/MPI、设备侧张量集合通信返回 `NotImplemented` 或未闭合。 |
| 反传与训练组件 | `src/train/trace.rs:38-123` Trace/叶子/forward_op/Recorder；`src/nn/layer.rs` tracked 前向契约；`src/train/trainer.rs:92-145` 两步训练闭环；`src/train/optimizer.rs:26,174,354,511,589`；`src/train/scheduler.rs:14,24,78,300`；`src/train/loss.rs:66,244-344` | 参数叶子、算子 adjoint、SGD/AdamW、多类调度器、回归/分类/序列/蒸馏损失与梯度裁剪在位；trainer 能清梯度、反传、调度 LR、优化器步进、回写模块参数。 | 前向图仍大量依赖闭包交付；层树自动挂 adjoint、损失根梯度自动接图、设备参数/梯度搬运和真实数据训练闭环未闭合。 |
| 量化 codec | `src/dtype/codec.rs:1134-1165`；`src/weight/mod.rs:717-728` | 12 个量化权重类型有块尺寸、编解码与参考回环测试；DType 枚举覆盖浮点、整数、布尔和低比特族。 | 量化方案/分组大小配置校验在位，但生产量化内核选择、低比特跨栈 GEMM 对拍、后端量化 kernel 性能未闭合。 |
| 远端后端台账 | `.cargo/agent/ledger.tsv` D177–D198；`docs/phase2-a1-remote-backend-rollout.md:266-309` | 台账记录 Win CUDA/SYCL/OpenCL/Vulkan 与 sha1 MUSA 历史复测；R81 记录 MUSA hgemm fp16 容差内通过；R79 记录 Win 四栈 driver 对拍。 | 本轮未 SSH 重跑；region41 refused；ROCm 无真机；本机 `backends-all` 仍有 4 条 bridge 失败；台账不能替代本轮真机观测。 |

### 5.2 主仓强项

1. **架构与契约抽象（8/10）**：`Layer`、`Model`、`Tokenizer`、`Dataset`、`Rng`、`InferenceService`、`Backend`、`Recorder`、`Communicator` trait 边界清晰；TOML 档案承担设备、算子、层族、模型栈、权重配置事实源；装配、工厂、参数树与设备上下文分离。
2. **依赖克制（8/10）**：默认路径只保留轻量解析与基础密码原语；重型原生绑定多为 optional feature；未把 async/RPC/UI 框架拖入默认路径。
3. **自研测试体系（8/10）**：仓内自定义 `rstest!` 入口 1,566 处；`testkit` 20 个文件覆盖 gate/prop/fuzz/snapshot/verify/numerics/cross/e2e 等组织方式。
4. **序列化与权重组织（8/10）**：五族线格式、manifest、条目校验、shard/remote/remote-shards、naming/adapter、压缩 codec、checkpoint 与量化编解码静态面完整；主机回环测试在位。
5. **算子与 NN 覆盖（7/10）**：36 个封闭 OpKind + Custom、33 个参考内核、14 个 NN 注册表族；CPU 参考轨覆盖 matmul/gemv/attention/norm/embedding/softmax/gelu/conv1d/SSM/MIMO/RoPE 与一组反向梯度内核。
6. **图 IR/形状（7/10）**：图节点/边/常量、形状推导、CSE、死分支回收、lowering 与 VM 执行器已落地测试；融合与内存规划仍预留。
7. **默认门禁（7/10）**：r27 默认 check/fmt/clippy/test 全部退出 0；1148 lib + 108 bin 测试通过；主要扣分来自 `backends-all` 四条本机 bridge 失败。

### 5.3 主要赤字

| 维度 | 分数 | 限制与证据 |
|---|---:|---|
| 后端广度 | 6 | 静态档案覆盖 native/cuda/musa/metal/opencl/sycl/vulkan/rocm；历史台账有 Win/sha1 真机记录，但本轮未 SSH 复测，本机 `backends-all` 仍有 CUDA/MUSA bridge 失败，设备缓冲族与 `Backend::Tensor` 生产消费点不足。 |
| 执行成熟度 | 7 | 装配、调度、采样、KV 与服务回路可跑参考栈；但参考袋全 1、分词器为查表实现、真实 LLM 权重与后端设备张量未接入。 |
| NN 层 | 7 | 14 族注册表与 Mamba/MIMO 拓扑在位；真实权重形状对账、层树参数搬运和成熟模型生态仍缺。 |
| 自动微分 | 5 | Trace/Recorder 与参考梯度内核在位；训练编排仍收闭包图与根梯度，层树自动录制到设备参数/梯度搬运未闭合。 |
| 优化器 | 6 | SGD/AdamW 配置、状态、快照与 step 在位；设备后端优化器和大规模训练状态管理未闭合。 |
| 调度训练 | 6 | 多类 LR scheduler 与 trainer 两步闭环在位；文件语料、张量化、设备搬运、分布式训练调度未闭合。 |
| 损失 | 7 | 回归/分类/序列/蒸馏、MSE/MAE/CE/perplexity/KL/JS/Huber/LP/grad/clip 在位；指标聚合和训练日志面较薄。 |
| 指标 | 3 | 仅基础 accuracy/top-k；缺体系化 metric 注册、聚合、日志导出与跨训练基准。 |
| 数据集 | 5 | `Dataset/VecDataset/DataLoader/BatchConfig/DistributedSampler` 已实现；未接文件语料、tokenize 数据集、异步预取、张量化与设备搬运。 |
| 推理服务 | 6 | serve 命令、线程派发、鉴权限流、HTTP/SSE/前缀帧 loopback 测试在位；路由范围窄，外部客户端闭环、超时、健康检查和压测未验证。 |
| 分布式 | 4 | 进程内集合通信与 P2P 队列有测试；跨进程 RPC bootstrap、NCCL/MPI、设备侧张量集合通信未闭合。 |
| 量化精度 | 7 | codec 与量化类型回环完整；生产低比特内核选择、跨栈量化 GEMM 对拍和性能未闭合。 |
| 内核 DSL | 4 | 内核以 Rust reference 函数 + TOML 档案 + native bridge 承载；tile DSL 结构在位但模块外生产消费点为零，没有可移植 GPU kernel IR、融合 pass 或高阶 shading DSL。 |
| 图 IR/形状 | 7 | 形状推导、CSE、死分支回收、lowering/VM 在位；融合、常量折叠、内存规划和生产主路径接管仍缺。 |

## 6. llm.u 裁决

### 6.1 静态优势

- 训练面：`crates/train/src/trainer.rs` 有 `Session/Trainer`，支持 warmup、cosine、梯度累积、权重衰减；`optim.rs` 有 SGD 与 Adam；`rl.rs` 有 rollout、importance ratio、objective、GAE、GRPO 基线与 REINFORCE objective；`distill.rs` 有教师目标；`offload.rs` 有 GPU/CPU 驻留与梯度搬运面。
- 引擎面：`crates/engine/src` 有请求队列、batch、phase、调度统计；KV/cache/压缩几何；`exec` 侧有 kernel trait、schema、reg、plan、worker、sampler、SSM/attention 适配。
- 后端目录：`crates/device/src/backend` 下可见 CUDA/cuBLAS、Metal、Intel SYCL/OpenCL、MUSA/ROCm BLAS、host SIMD/CPU 等分支；本轮未逐一运行真机数值对账。
- 存储面：`crates/storage/src` 含 gguf、safetensors、tans、merkle、sign、pack、patch、codec 等格式/完整性工具面。

### 6.2 限制

- **服务未形成 HTTP 闭环**：`crates/serve/src/server.rs:6-10` 只做路径到处理器名的纯路由；注释写明 HTTP 层需要 axum/tokio。未见真实 router、TLS、SSE、连接生命周期或模型服务装配。
- **体系化契约弱于 Burn**：功能分散在 `exec/engine/train/device`，缺少 Burn 那样成体系的 backend tensor、nn module、autodiff、optim、dataset 公共 crate 边界。
- **门禁红项**：fmt 未通过；criterion benchmark 缺失 fixture，导致 `cargo test` 退出 101；dirty 174 表明工作树存在大量未提交整理，不能把未提交改动全部计作稳定生产能力。
- **unsafe 密度较高**：本轮统计 558 个 `unsafe` 词频，高于主仓 163 与 Burn 263；需要按 FFI 边界逐项复核生命周期、别名与指针有效性。

## 7. Burn 裁决

### 7.1 成熟度证据

- 体系化 crate：`burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard`、`burn-router`、`burn-rl`、`burn-vision`、`burn-signal`。
- 本轮静态计数：`burn-nn` 121 个 Rust 文件 / 29,613 行；`burn-train` 160 / 34,366；`burn-optim` 44 / 10,941；`burn-dataset` 33 / 8,062；`burn-communication` 9 / 1,591。
- 架构、IR、autodiff、NN、数据集、指标、通信与 CubeCL 内核 DSL 显著领先主仓与 llm.u。
- 测试面厚：6,758 个裸 `#[test]` 入口；exclude 段 738 passed / 2 failed / 2 ignored。

### 7.2 本轮环境限制

- 远程扩展测试依赖本地服务，连接被拒导致 7 例失败；这不是框架能力终局否定，但报告不能把 remote extension 写成当前环境已验证可用。
- 两条 autodiff cast 梯度流用例在 exclude 段失败，panic 指向 WGSL kernel validation error。
- clippy 在 `-D warnings` 下失败：主要为测试代码 redundant field names，另有 unused dependency / lints 继承警告。
- 依赖面较厚：466 条直接运行时依赖、134 条 optional；与主仓极简依赖取向不同。

## 8. 未覆盖与 unknown 清单

1. 本轮主仓未 SSH 到 region41、Win、sha1；远端台账只作为历史审计证据，CUDA/MUSA/Metal/OpenCL/Vulkan/SYCL/ROCm 的本轮真机句柄、内核发射、数值对拍与性能均为 unknown。
2. 主仓未复核到真实 LLM 权重加载后的端到端文本生成；无来源时 `reference_bag` 为全 1.0 连通性占位。
3. 主仓 TCP/HTTP 服务只复核到命令轴、bind、accept/线程派发、协议探测、鉴权限流与 loopback 测试；未见生产 async 运行时、连接/请求超时、健康检查、完整 OpenAI 兼容路由、外部客户端压测。
4. llm.u 后端分支只做目录与符号级检索；未在本机逐一运行后端桥接与数值对账；dirty 工作树未提交部分不计入稳定能力。
5. Burn 远程 codegen 失败依赖未启动的外部服务；WGSL/f64 能力、CUDA/WGPU/ROCm 真机表现本轮未单独观测。
6. 性能、内存峰值、吞吐、编译时间不在本轮 24 维评分内；本轮只裁决源码结构、装配边界与门禁可观察结果。

## 9. 主仓下一步闭环优先级

| 优先级 | 闭环项 | 影响维度 | 最小可验证动作 |
|---|---|---|---|
| P0 | 接入真实小模型 checkpoint，完成装载无损对账与前向 logits oracle | 执行成熟度、序列化、量化精度 | 加载 GGUF/SafeTensors/本地分片；参数名经 naming/adapter 后与蓝图逐项对账；前向终层 logits 与参考 oracle 容差内一致。 |
| P0 | 关闭本机 CUDA/MUSA bridge 四条失败，推进缓冲族到设备张量对象 | 后端广度、张量类型、执行成熟度 | `alloc/free/upload/download/destroy/sgemm_idx` 真机或本机桥回环通过；引擎前向持有设备张量视图，不再只持主机占位袋。 |
| P1 | 层树前向自动挂 adjoint，损失根梯度自动接图 | 自动微分、调度训练 | `AssembledModel/Layer` 前向产出可反向图；不要求闭包手工交付完整 `GradGraph`；训练步能回写层参数与梯度。 |
| P1 | 数据集接文件语料、tokenizer、张量化与设备搬运 | 数据集、调度训练 | `DataLoader` 产出可直接进入训练步的批量张量；支持 epoch/shuffle/distributed rank/world。 |
| P1 | 服务补完整 OpenAI 兼容路由、健康检查、超时与限流回退 | 推理服务 | `/v1/chat/completions`、`/v1/completions`、`/v1/embeddings` 可由外部客户端调用；流式 chunk、错误码、连接生命周期可观测。 |
| P2 | RPC/NCCL 跨进程通信与设备侧集合通信 | 分布式 | 多进程 endpoint bootstrap 可建链；all_reduce 等操作能在设备张量上执行并对拍。 |
| P2 | 指标体系化注册、聚合与日志导出 | 指标 | 每个训练步可产出 accuracy/top-k/loss/grad norm，并进入统一 metric 收集器。 |
| P2 | 内核 DSL / IR 融合层 | 内核 DSL、图 IR | 算子表达式可 lowered 到后端可执行计划，并保留形状、dtype、输入输出校验、融合与内存规划。 |
