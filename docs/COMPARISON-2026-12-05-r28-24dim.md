# r28 主仓 / Burn 24 维源码级深度对比报告

- 生成时间：2026-12-05（Asia/Shanghai）
- 本轮仓库：
  - 主仓：`/Users/fei/Documents/llm`，HEAD `53e23d18d277c4303e48fc30cf5a6cae91c5becf`，提交时间 `2026-12-05T02:04:23+08:00`，提交信息 `docs(blueprint): R102 P4-7 回填——主机 f32 归约族合并闭环，候选表按新测绘更新`；tracked 工作树干净，5 项未跟踪历史对比报告。
  - Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`，提交时间 `2026-11-22T13:06:56-05:00`，提交信息 `feat(attention): caches state their depth; reduce takes its workspace (#6581)`；dirty 0。
- 证据边界：本轮结论以当前磁盘源码、TOML 档案、本机门禁日志、仓内真机矩阵报告和审计台账为准。未提交 diff、README、fixture、目录名不能单独证明生产激活；`target/machines/*/summary.json` 是仓内已有运行产物，对应快照 `cc55f8b` / `dbd63c7`，不是本轮重新 SSH 复测。
- 评分口径：每维 0–10；加权总分 `Σ(权重 × 维度分)`，满分 1000，归一化为 10 分制。`unknown` 不加分；“定义存在”不等于“CLI 装配、运行时选中、真机发射、外部客户端闭环”。

## 1. 第一屏结论

### 1.1 证据矩阵

| 点名阶段 | literal locator | observed branch / callee | claim scope | status |
|---|---|---|---|---|
| 主仓快照 | `/Users/fei/Documents/llm` @ `53e23d1` | tracked 干净；未跟踪 r23–r27 对比报告 | 本轮静态统计与本机门禁基于该工作树 | confirmed |
| 主仓默认门禁 | `/tmp/r28-main-check.log`、`/tmp/r28-main-fmt.log`、`/tmp/r28-main-clippy.log`、`/tmp/r28-main-test.log` | check 0、fmt 0、clippy 0、test 0；lib 1164 passed / 9 ignored，bin 109 passed | 默认 feature 下静态门与本机测试通过 | confirmed |
| 主仓后端门禁 | `/tmp/r28-main-backends-test.log` | `backends-all` 退出 0；lib 1228 passed / 0 failed / 9 ignored，bin 109 passed | r27 的 CUDA/MUSA 四条 bridge 失败已清零 | confirmed |
| 主仓 testkit / xtask | `/tmp/r28-main-testkit.log`、`/tmp/r28-main-xtask.log` | testkit 173 passed / 22 ignored；xtask 63 passed | 跨后端矩阵、量化行、机器矩阵解析等测试通过 | confirmed |
| 进程内多卡 | `src/pipeline.rs:205-470` `ShardedKernel` / `register_tensor_parallel`；`:526-640` `DevicePipeline::bind_on`；`src/device/driver.rs:2582-2669` CUDA/MUSA 双卡用例 | 画像 `tensor_world ≥ 2` 且显卡足够时装配列并行分片内核；流水阶段可绑不同卡；双卡对拍/压测用例在位 | 进程内张量/流水并行代码与测试已接通；性能仍受权重重复上传限制 | confirmed |
| 权重常驻端口 | `src/api/operator.rs:90-102` `BoundOperator` / `ResidentKernel`；`src/device/driver.rs:1996-2120` `BoundVendorKernel` / `VendorKernel::bind` | f32 MatMul 可 bind 常驻 B，forward 只搬 A/C，Drop 释放 B | 端口与厂商 f32 实现存在；线性层仍走无状态 `run_one`，未见生产消费点 | confirmed / unknown |
| 量化闭环 | `src/dtype/codec.rs:1230-1264` 12 族 CODECS；`testkit/src/cross.rs:391-412`；`.cargo/testkit/verify.toml` cross.quant | 12 个可打包族进入跨后端矩阵，参考档基线 Matched；厂商量化内核缺失时记 Skipped | codec 打包/解码与参考 qmatmul 对拍闭合；厂商 mmq/mmvq 生产内核未闭合 | confirmed |
| 真机矩阵产物 | `target/machines/1796405738/summary.json`（`cc55f8b`）；`target/machines/1796406826/summary.json`（`dbd63c7`） | nmb2/sha1/v100/bjb1 或 nmb2/sha1/win 各段 rc 0、failed 0、桥产物数非 0 | 仓内历史矩阵证据支持多机多栈通过；不是当前 HEAD 的本轮 SSH 复测 | confirmed（历史产物） |
| Burn 快照 | `/Users/fei/code/burn` @ `c81a904` | dirty 0；tensor/autodiff/nn/optim/train/dataset/comm/remote/backend 等 crate 体系 | 框架结构与公共表面以当前 HEAD 为准 | confirmed |
| Burn 门禁 | `/tmp/r28-burn-check.log`、`/tmp/r28-burn-fmt.log`、`/tmp/r28-burn-clippy.log`、`/tmp/r28-burn-test.log`、`/tmp/r28-burn-test-exclude-burn.log` | check 0、fmt 0；clippy 101；远程段 1 passed / 7 connection refused；exclude 段 738 passed / 2 WGSL cast 失败 | 体系成熟，但本轮本机门禁仍有静态 lint、远程服务与 WGSL 三类失败 | confirmed |

### 1.2 r28 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 本轮裁决 |
|---|---:|---:|---|
| Burn | 749 | **7.49** | crate 体系、张量/NN/autodiff/optim/train/dataset/通信/IR 与 CubeCL 最完整；本轮 clippy、远程 codegen 与两条 WGSL autodiff cast 失败仍压住执行成熟度与门禁分。 |
| 主仓 `Documents/llm` | 706 | **7.06** | 默认与 `backends-all` 门禁全绿，testkit/xtask 通过；进程内多卡、12 族量化参考对拍、真机矩阵与权重常驻端口显著推进；真实 checkpoint、常驻权重生产消费、厂商量化内核、完整外部服务路由仍是主要缺口。 |

### 1.3 与 r27 主仓分数的关系

| 轮次 | 主仓总分 | 10 分制 | 主要变化 |
|---|---:|---:|---|
| r27 | 652 | 6.52 | 默认门禁清零；服务 loopback 全通过；四源权重装载接缝可见；`backends-all` 仍有 4 条 bridge 失败。 |
| r28 | 706 | **7.06** | `backends-all` 清零；testkit 173 / xtask 63 通过；进程内张量/流水并行与双卡电池落地；12 族量化打包与参考矩阵闭合；真机矩阵产物在仓；unsafe 词频 163→105；权重常驻端口与厂商 f32 bind 实现。 |

### 1.4 为什么“功能变多”不等于分数必然上涨

本轮评分不按代码行数或目录数量线性加分。权重最高的几个维度只承认可观察闭环：

- `执行成熟度` 权重 12：需要画像 → 引擎/模型/分词器 → 后端选中 → 内核发射 → 采样输出形成可观察链路；占位参数袋、未接入生产消费点的常驻端口不能等同真实 LLM 执行。
- `推理服务` 权重 14：需要外部客户端可访问的真实服务边界。内部 TCP/帧协议、鉴权、限流和 loopback 测试只覆盖服务骨架与单连接生命周期，不覆盖完整 OpenAI 路由、async、超时、健康检查、队列与压测。
- `后端广度` 权重 7：TOML、feature、目录和桥源码不等于真机句柄、内核发射、跨栈数值对拍；仓内矩阵产物是历史快照证据，不能替代当前 HEAD 的远端复测。
- `量化精度` 权重 9：codec 回环、12 族参考 qmatmul 对拍存在，不等于厂商 mmq/mmvq 低比特 GEMM 在生产路径完成跨栈对拍。
- `分布式` 权重 3：进程内多卡张量/流水并行已实现，但跨进程 RPC/NCCL、设备侧集合通信和自动流水切分仍未闭合。

因此，新增代码只有落到可验证链路才进入高权重维度；r28 主仓分数上升来自门禁清零、多卡与量化参考闭环、矩阵取证和 unsafe 收敛，而不是单纯行数增长。

## 2. 代码量统计

排除 `target/`、`.git/`、`.idea/`、`fuzz/target/` 生成目录；Rust 行数以全仓 `.rs` 文件行数为准。

### 2.1 两仓总览

| 仓库 | `.rs` | Rust 行 | Cargo manifest | 非 Cargo TOML | Markdown | CI YAML | `unsafe` 词频 | 裸 `#[test]` | rstest 入口 | 运行时依赖 | optional 依赖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 167 | 77,665 | 5 | 37 | 95 | 1 | 105 | 6 | 1,562 | 15 | 6 |
| Burn | 1,989 | 490,469 | 66 | 14 | 135 | 11 | 263 | 6,758 | 0 | 466 | 134 |

### 2.2 主仓顶层分布

| 区域 | `.rs` | 行数 |
|---|---:|---:|
| `testkit` | 20 | 8,803 |
| `src/device` | 6 | 7,199 |
| `src/nn` | 10 | 6,188 |
| `src/reference.rs` | 1 | 5,946 |
| `src/std` | 17 | 5,182 |
| `src/format` | 5 | 4,875 |
| `src/cli` | 8 | 4,623 |
| `src/weight` | 9 | 4,552 |
| `src/train` | 9 | 4,429 |
| `xtask` | 7 | 3,348 |
| `src/dtype` | 4 | 2,532 |
| `src/graph.rs` | 1 | 2,494 |
| `src/engine` | 8 | 2,418 |
| `src/profile.rs` | 1 | 2,260 |
| `src/compress` | 6 | 1,670 |
| `agent` | 4 | 1,321 |
| `src/storage.rs` | 1 | 1,197 |
| `src/tile` | 5 | 1,157 |
| `src/prof` | 5 | 1,079 |
| `src/pipeline.rs` | 1 | 970 |
| `src/registry.rs` | 1 | 882 |
| `src/tensor` | 4 | 801 |
| `src/shape` | 3 | 622 |
| `src/api` | 6 | 517 |
| `src/test.rs` | 1 | 506 |
| `src/data` | 4 | 477 |
| `src/alloc` | 3 | 332 |
| `src/meta.rs` | 1 | 322 |
| `src/strategy.rs` | 1 | 297 |
| `src/identity.rs` | 1 | 283 |

主仓静态计数：36 个封闭 `OpKind` 变体 + `Custom(String)`；33 个已注册 `ref-*` 参考内核；27 个 DType 变体；14 个 NN 注册表族；5 个线格式 codec（L2m / SafeTensors / Gguf / Torch / Numpy）；12 个量化权重类型全部具备打包槽位。

### 2.3 Burn crate 分布（节选）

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

| 仓库 | check | fmt | clippy | test | 测试聚合与失败 |
|---|---:|---:|---:|---:|---|
| 主仓默认 | 0 | 0 | 0 | 0 | lib 1164 passed / 0 failed / 9 ignored；bin 109 passed / 0 failed。 |
| 主仓 `backends-all` | — | — | — | 0 | lib 1228 passed / 0 failed / 9 ignored；bin 109 passed / 0 failed。 |
| 主仓 testkit | — | — | — | 0 | 173 passed / 0 failed / 22 ignored。 |
| 主仓 xtask | — | — | — | 0 | 63 passed / 0 failed。 |
| Burn | 0 | 0 | 101 | 101 | 全工作区远程段 1 passed / 7 failed（connection refused）；`--workspace --exclude burn` 738 passed / 2 failed / 2 ignored。 |

### 3.2 主仓门禁细节

- `cargo check --all-targets`：退出 0。
- `cargo fmt --all --check`：退出 0。
- `cargo clippy --all-targets -- -D warnings`：退出 0。
- `cargo test --all-targets`：退出 0；lib 1164 passed / 9 ignored，bin 109 passed。
- `cargo test --features backends-all`：退出 0；lib 1228 passed / 9 ignored，bin 109 passed。r27 的 `cuda_buffer_roundtrip`、`cuda_sgemm_idx_matches_reference`、`musa_buffer_roundtrip`、`musa_sgemm_idx_matches_reference` 四条失败已不再出现。
- `cargo test -p testkit`：退出 0；173 passed / 22 ignored。
- `cargo test -p xtask`：退出 0；63 passed。

### 3.3 Burn 门禁细节

- check 0；fmt 0。
- clippy `-D warnings` 退出 101：`pytorch-tests` 11 处 `redundant field names in struct initialization`；另有 unused workspace dependency、unused dependency 与 `[lints]` 继承警告。
- 全工作区远程 codegen：1 passed / 7 failed；panic 为 `nothing answered after trying for 15.75s (connection refused); is the server running?`，本机未启动远程服务。
- `--workspace --exclude burn`：738 passed / 2 failed / 2 ignored；两条失败：
  - `autodiff::base::cast::cast_keeps_gradient_flow`
  - `autodiff::checkpointing::cast::cast_keeps_gradient_flow`
  - panic 指向 WGSL kernel validation error。

### 3.4 本轮日志回链

- 主仓：`/tmp/r28-main-check.log`、`/tmp/r28-main-fmt.log`、`/tmp/r28-main-clippy.log`、`/tmp/r28-main-test.log`、`/tmp/r28-main-backends-test.log`、`/tmp/r28-main-testkit.log`、`/tmp/r28-main-xtask.log`。
- Burn：`/tmp/r28-burn-check.log`、`/tmp/r28-burn-fmt.log`、`/tmp/r28-burn-clippy.log`、`/tmp/r28-burn-test.log`、`/tmp/r28-burn-test-exclude-burn.log`。

## 4. 固定 24 维评分矩阵

固定权重：张量类型 3、后端广度 7、执行成熟度 12、算子覆盖 6、NN 层 4、自动微分 2、优化器 2、调度训练 2、损失 2、指标 1、数据集 1、序列化 3、推理服务 14、分布式 3、量化精度 9、随机数 3、内核 DSL 4、架构 4、测试门禁 3、生态文档 2、unsafe 4、依赖 4、图 IR/形状 3、自研测试框架 2。

| # | 维度 | 权重 | 主仓 | 主仓加权 | Burn | Burn 加权 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | 6 | 18 | 9 | 27 |
| 2 | 后端广度 | 7 | 7 | 49 | 8 | 56 |
| 3 | 执行成熟度 | 12 | 8 | 96 | 8 | 96 |
| 4 | 算子覆盖 | 6 | 7 | 42 | 8 | 48 |
| 5 | NN 层 | 4 | 7 | 28 | 9 | 36 |
| 6 | 自动微分 | 2 | 6 | 12 | 9 | 18 |
| 7 | 优化器 | 2 | 6 | 12 | 8 | 16 |
| 8 | 调度训练 | 2 | 6 | 12 | 8 | 16 |
| 9 | 损失 | 2 | 7 | 14 | 8 | 16 |
| 10 | 指标 | 1 | 3 | 3 | 9 | 9 |
| 11 | 数据集 | 1 | 5 | 5 | 8 | 8 |
| 12 | 序列化 | 3 | 8 | 24 | 9 | 27 |
| 13 | 推理服务 | 14 | 6 | 84 | 5 | 70 |
| 14 | 分布式 | 3 | 6 | 18 | 8 | 24 |
| 15 | 量化精度 | 9 | 8 | 72 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 9 | 36 | 9 | 36 |
| 19 | 测试门禁 | 3 | 9 | 27 | 6 | 18 |
| 20 | 生态文档 | 2 | 8 | 16 | 8 | 16 |
| 21 | unsafe / 原生内存风险 | 4 | 9 | 36 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 9 | 18 | 5 | 10 |
|  | **合计** | **100** |  | **706** |  | **749** |

## 5. 主仓 r28 证据链与裁决

### 5.1 已接通链路

| 链路 | 证据定位 | 已确认状态 | 未闭合边界 |
|---|---|---|---|
| 服务命令轴 | `src/cli/cmd.rs` `Handler::Serve`；`src/cli/app.rs:212-227` `serve` 调 `Engine::assemble_engine`、`TcpServer::bind`、`server.serve()` | `serve` 进入封闭命令轴；服务配置、引擎装配、端口绑定和 accept 循环在同一生产处理器内接通；loopback 测试通过。 | 仍只有内部生成通道；无完整 OpenAI/Anthropic 兼容路由；无 async 运行时、连接/请求超时、健康检查、限流回退队列和外部客户端压测。 |
| 引擎装配门面 | `src/engine/engine.rs:92-128`：dispatcher/context → 栈超参 → archive → bag → registry/root → model → tokenizer → KV；`src/engine/model.rs` forward 取末行 vocab logits | 画像、蓝图、参考袋、查表分词器、KV 几何和模型前向在装配期串联；默认测试覆盖装配与单步回路。 | 无来源时 `reference_bag` 为全 1.0 连通性占位；真实权重数值、设备参数/梯度搬运、真实模型语义正确性未闭合；KV heads/head_dim 当前占位为 1。 |
| 权重装载与映射 | `src/weight/config.rs` `WeightSource::{File,Shard,Remote,RemoteShards}`；`src/engine/engine.rs` `load_bag` / `decorate`；`src/format/mod.rs` 格式门面 | 本地文件、分片包、远端、远端分片表四条来源接缝在位；真实装载袋先 naming 过滤/改名，再 adapter 转置/列切片；缺条目或形状不符由装配器上抛。 | 仓内没有真实 checkpoint 样本；无损逐元素零容差装载对账、端到端前向 oracle、大权重内存画像和远程分片表生产运行仍待样本/后端前置。 |
| 进程内多卡 | `src/pipeline.rs:205-470` `ShardedKernel` / `register_tensor_parallel`；`:526-640` `DevicePipeline::bind_on`；`src/device/driver.rs:2582-2669` CUDA/MUSA 双卡用例 | 画像 `tensor_world ≥ 2` 且显卡足够时，f32 MatMul 按列切到各卡并发计算并拼接；流水阶段可绑不同卡；双卡对拍与并发压测用例在位。 | 权重每次调用仍在主机侧重新切分/上传；行并行、自动流水切分、设备间通信未做；张量并行当前实测慢于单卡，不是加速开关。 |
| 权重常驻端口 | `src/api/operator.rs:90-102` `BoundOperator` / `ResidentKernel`；`src/device/driver.rs:1996-2120` `BoundVendorKernel` / `VendorKernel::bind` | f32 MatMul 可 bind 常驻 B，forward 只搬 A/C，Drop 幂等释放 B；桥缺符号或 dtype 不支持时 `Ok(None)` 回退。 | 线性层 `src/nn/basic.rs` 仍走无状态 `run_one([x, weight])`；未见生产消费点、常驻基准或真机常驻性能闭环。 |
| 量化 codec 与参考对拍 | `src/dtype/codec.rs:1230-1264` 12 族 CODECS；`src/reference.rs` `RefQuantMatmul`；`testkit/src/cross.rs:391-412`；`.cargo/testkit/verify.toml` cross.quant | 12 个可打包族全部具备打包槽位；参考档量化 matmul 对拍与跨后端矩阵量化行闭合；厂商桥缺失记 Skipped。 | 厂商 mmq/mmvq 融合内核未接；量化行厂商侧历史取证为 0 matched / 108 skipped / 0 failed；低比特生产 GEMM 性能与精度未闭合。 |
| 真机矩阵 | `.cargo/machines.toml`；`xtask/src/machines.rs`；`target/machines/1796405738/summary.json`、`target/machines/1796406826/summary.json` | 清单驱动六机矩阵；历史产物记录 nmb2/sha1/v100/bjb1 或 nmb2/sha1/win 各段 rc 0、failed 0、桥产物数非 0。 | 产物对应 `cc55f8b` / `dbd63c7`，不是当前 HEAD `53e23d1` 的本轮 SSH 复测；v100/bjb1 在后续提交上未复验。 |
| 计算图 IR | `src/graph.rs` Graph/形状推导/PassPipeline/lower/VMExecutor；CSE、死分支回收、寄存器 lowering | 图拓扑、输入/常量/边、形状校验、基础优化和 VM 指令流有实现和测试。 | 融合、常量折叠、内存规划仍预留；图尚未接管生产 Engine/Model 主路径。 |
| 反传与训练组件 | `src/train/trace.rs` Trace/Recorder；`src/prof/module.rs` Module 契约；`src/train/trainer.rs` step / step_module；`src/train/optimizer.rs` SGD/AdamW；`src/train/loss.rs` 损失门面 | 参数叶子、算子 adjoint、模块参数收集/梯度回写、优化器 NaN 拒绝、损失解析收敛在位。 | 前向图仍大量依赖闭包交付；层树自动挂 adjoint、损失根梯度自动接图、设备参数/梯度搬运和真实数据训练闭环未闭合。 |

### 5.2 主仓强项

1. **架构与契约抽象（9/10）**：路径契约归一、`layer_spec` 构造收敛、主机归约族合并、`ResidentKernel` 可选端口不侵入派发键；TOML 档案承担设备、算子、层族、模型栈、权重与机器矩阵事实源。
2. **测试门禁（9/10）**：默认、`backends-all`、testkit、xtask 全部退出 0；1,562 个 rstest 入口；跨后端矩阵覆盖 f32 与 12 族量化权重行。
3. **自研测试体系（9/10）**：`testkit` 20 个文件覆盖 gate/prop/fuzz/snapshot/verify/numerics/cross/e2e；`xtask machines` 提供清单驱动真机矩阵与桥产物证据裁决。
4. **unsafe 收敛（9/10）**：全仓 `unsafe` 词频从 r27 的 163 降至 105；主要集中在 `src/device/driver.rs` FFI 边界，桥契约测试要求导出函数/结构体唯一定义，矩阵裁决统计桥编译器报错。
5. **量化参考闭环（8/10）**：12 族 codec 打包/解码回环与参考 qmatmul 对拍闭合；Q4_K/Q6_K 打包补齐，Q6_K 组尺度升级加权 LS 搜索。
6. **进程内多卡（6/10 分布式）**：张量并行列切分、流水阶段绑卡、双卡对拍/压测用例在位；但跨进程通信、设备侧集合通信和自动流水切分未闭合。
7. **依赖克制（8/10）**：默认路径只保留轻量解析与基础密码原语；重型原生绑定多为 optional feature；未把 async/RPC/UI 框架拖入默认路径。

### 5.3 主要赤字

| 维度 | 分数 | 限制与证据 |
|---|---:|---|
| 张量类型 | 6 | DType 27 变体、TensorView/Storage、TypedTensor/BackendTensor 包装与设备缓冲索引在位；但 `Backend::Tensor` 生产消费点不足，引擎主路径仍经擦除视图与主机袋。 |
| 后端广度 | 7 | 本机 `backends-all` 全绿，仓内矩阵产物支持 CUDA/MUSA/OpenCL/SYCL/Vulkan 多机通过；但 ROCm 仍占位，矩阵产物非当前 HEAD 复测，厂商量化内核未接。 |
| 执行成熟度 | 8 | 装配、调度、采样、KV、服务回路、多卡与量化参考矩阵可跑；但参考袋全 1、分词器为查表实现、真实 LLM 权重与常驻权重生产消费未接入。 |
| 自动微分 | 6 | Trace/Recorder、参考梯度元模板、Module 参数/梯度契约在位；训练编排仍收闭包图与根梯度，设备参数/梯度搬运未闭合。 |
| 优化器 | 6 | SGD/AdamW 配置、状态、快照与 NaN 拒绝在位；设备后端优化器和大规模训练状态管理未闭合。 |
| 调度训练 | 6 | 多类 LR scheduler 与 trainer 两步闭环在位；文件语料、张量化、设备搬运、分布式训练调度未闭合。 |
| 损失 | 7 | 回归/分类/序列/蒸馏、MSE/MAE/CE/perplexity/KL/JS/Huber/LP/grad/clip 在位，损失门面解析收敛；指标聚合和训练日志面较薄。 |
| 指标 | 3 | 仅基础 accuracy/top-k；缺体系化 metric 注册、聚合、日志导出与跨训练基准。 |
| 数据集 | 5 | `Dataset/VecDataset/DataLoader/BatchConfig/DistributedSampler` 已实现；未接文件语料、tokenize 数据集、异步预取、张量化与设备搬运。 |
| 推理服务 | 6 | serve 命令、线程派发、鉴权限流、HTTP/SSE/前缀帧 loopback 测试在位；路由范围窄，外部客户端闭环、超时、健康检查和压测未验证。 |
| 分布式 | 6 | 进程内张量/流水并行与双卡电池在位；跨进程 RPC bootstrap、NCCL/MPI、设备侧张量集合通信、自动流水切分未闭合。 |
| 量化精度 | 8 | 12 族 codec 与参考 qmatmul 矩阵闭合；厂商 mmq/mmvq 生产内核、低比特跨栈 GEMM 对拍和性能未闭合。 |
| 内核 DSL | 4 | 内核以 Rust reference 函数 + TOML 档案 + native bridge 承载；tile DSL 结构在位但模块外生产消费点为零，没有可移植 GPU kernel IR、融合 pass 或高阶 shading DSL。 |
| 图 IR/形状 | 7 | 形状推导、CSE、死分支回收、lowering/VM 在位；融合、常量折叠、内存规划和生产主路径接管仍缺。 |

## 6. Burn 裁决

### 6.1 成熟度证据

- 体系化 crate：`burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard`、`burn-router`、`burn-rl`、`burn-vision`、`burn-signal`。
- 本轮静态计数：`burn-nn` 121 个 Rust 文件 / 29,613 行；`burn-train` 160 / 34,366；`burn-optim` 44 / 10,941；`burn-dataset` 33 / 8,062；`burn-communication` 9 / 1,591。
- 架构、IR、autodiff、NN、数据集、指标、通信与 CubeCL 内核 DSL 显著领先主仓。
- 测试面厚：6,758 个裸 `#[test]` 入口；exclude 段 738 passed / 2 failed / 2 ignored。

### 6.2 本轮环境限制

- 远程扩展测试依赖本地服务，连接被拒导致 7 例失败；这不是框架能力终局否定，但报告不能把 remote extension 写成当前环境已验证可用。
- 两条 autodiff cast 梯度流用例在 exclude 段失败，panic 指向 WGSL kernel validation error。
- clippy 在 `-D warnings` 下失败：主要为测试代码 redundant field names，另有 unused dependency / lints 继承警告。
- 依赖面较厚：466 条直接运行时依赖、134 条 optional；与主仓极简依赖取向不同。

## 7. 未覆盖与 unknown 清单

1. 本轮未重新 SSH 到 nmb2、sha1、v100、bjb1、Win；`target/machines` 产物只作为历史快照证据，当前 HEAD 的远端真机句柄、内核发射、数值对拍与性能均为 unknown。
2. 主仓未复核到真实 LLM 权重加载后的端到端文本生成；无来源时 `reference_bag` 为全 1.0 连通性占位。
3. `ResidentKernel` / `BoundOperator` 端口与厂商 f32 bind 已实现，但线性层/引擎未见生产消费点；常驻权重性能收益未在本轮验证。
4. 张量并行当前实测慢于单卡，根因是权重每次调用重新上传；不能把 `tensor_world` 当作加速开关。
5. 主仓 TCP/HTTP 服务只复核到命令轴、bind、accept/线程派发、协议探测、鉴权限流与 loopback 测试；未见生产 async 运行时、连接/请求超时、健康检查、完整 OpenAI 兼容路由、外部客户端压测。
6. Burn 远程 codegen 失败依赖未启动的外部服务；WGSL/f64 能力、CUDA/WGPU/ROCm 真机表现本轮未单独观测。
7. 性能、内存峰值、吞吐、编译时间不在本轮 24 维评分内；本轮只裁决源码结构、装配边界与门禁可观察结果。

## 8. 主仓下一步闭环优先级

| 优先级 | 闭环项 | 影响维度 | 最小可验证动作 |
|---|---|---|---|
| P0 | 把 `ResidentKernel` 接入线性层/引擎生产消费点，并补常驻基准 | 执行成熟度、后端广度、张量类型 | 线性层装载权重时 bind；前向优先 `BoundOperator::forward`；M=1/16、K=N=4096 真机对照无状态路径，数值一致且耗时显著下降。 |
| P0 | 接入真实小模型 checkpoint，完成装载无损对账与前向 logits oracle | 执行成熟度、序列化、量化精度 | 加载 GGUF/SafeTensors/本地分片；参数名经 naming/adapter 后与蓝图逐项对账；前向终层 logits 与参考 oracle 容差内一致。 |
| P1 | 厂商 mmq/mmvq 量化内核与跨栈量化矩阵真机对拍 | 量化精度、后端广度 | 桥补 `llm_mmq` / `llm_mmvq` 槽位；12 族量化行在 CUDA/MUSA/OpenCL/SYCL/Vulkan 上从 Skipped 转 Matched。 |
| P1 | 层树前向自动挂 adjoint，损失根梯度自动接图 | 自动微分、调度训练 | `AssembledModel/Layer` 前向产出可反向图；不要求闭包手工交付完整 `GradGraph`；训练步能回写层参数与梯度。 |
| P1 | 服务补完整 OpenAI 兼容路由、健康检查、超时与限流回退 | 推理服务 | `/v1/chat/completions`、`/v1/completions`、`/v1/embeddings` 可由外部客户端调用；流式 chunk、错误码、连接生命周期可观测。 |
| P2 | 跨进程 RPC/NCCL 与设备侧集合通信 | 分布式 | 多进程 endpoint bootstrap 可建链；all_reduce 等操作能在设备张量上执行并对拍。 |
| P2 | 指标体系化注册、聚合与日志导出 | 指标 | 每个训练步可产出 accuracy/top-k/loss/grad norm，并进入统一 metric 收集器。 |
| P2 | 内核 DSL / IR 融合层 | 内核 DSL、图 IR | 算子表达式可 lowered 到后端可执行计划，并保留形状、dtype、输入输出校验、融合与内存规划。 |
