# r29 主仓 / Burn 24 维源码级深度对比报告

- 生成时间：2026-12-05（Asia/Shanghai）
- 本轮仓库：
  - 主仓：`/Users/fei/Documents/llm`，HEAD `5e15d2e9c2c2ee66d085e395e096373ca863114b`，提交时间 `2026-12-05T03:45:00+08:00`，提交信息 `refactor(reference): R109 norm 反传统一 const CENTER 泛型 + 缓冲复用（-18 行，位级对拍通过）`。
  - Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`，提交时间 `2026-11-22T13:06:56-05:00`，dirty 0。
- **本轮最重要的状态事实**：主仓工作树有 7 个已跟踪文件被修改且**当前编译不过**（`cargo check` 退出 101）。因此本轮采用**双态取证**：
  - **工作树态**（用户磁盘现状，含在途改动）：门禁失败，明细见 §3.1。
  - **HEAD 态**（`git archive HEAD` 隔离副本 `/tmp/r29-head-llm`，独立 `CARGO_TARGET_DIR=/tmp/r29-head-target`）：门禁全绿，明细见 §3.2。
  - 评分以 **HEAD 态**为准；在途未提交改动只作候选证据，不计入已交付能力。
- 评分口径：每维 0–10；加权总分 `Σ(权重 × 维度分)`，满分 1000。`unknown` 不加分；定义存在 ≠ 装配 ≠ 运行时选中 ≠ 真机发射 ≠ 外部闭环。仓内 `target/machines/*/summary.json` 与审计测数是**绑定其快照的历史运行产物**，本轮未重新 SSH 复测。

## 1. 第一屏结论

### 1.1 证据矩阵

| 点名阶段 | literal locator | observed branch / callee | claim scope | status |
|---|---|---|---|---|
| 主仓工作树编译 | `/tmp/r29-main-check.log`；`src/reference.rs:1004`；`src/test.rs:117-136` | `error[E0277] E cannot be sent between threads safely`（lib）+ 10 处 `cannot find type TensorView`（lib test） | 在途 `parallel_rows` 泛型缺 `Send` 约束、`src/test.rs` 缺导入；当前磁盘态不可构建 | confirmed（失败） |
| 主仓 HEAD 门禁 | `/tmp/r29-head-check.log`、`-fmt`、`-clippy`、`-test`、`-backends`、`-testkit`、`-xtask` | 七项全部退出 0 | 已提交态静态门与本机测试全绿 | confirmed |
| 内核常驻端口 W-1/W-2 | `src/api/operator.rs:81` `Kernel::bind` 默认 `Ok(None)`；`:101` `BoundOperator`；`src/device/driver.rs:2071` `VendorKernel::bind` | f32 MatMul 一次上传 B，前向只搬 A/C，`Drop` 幂等释放 | 端口 + 厂商 f32 实现已提交 | confirmed |
| 线性层消费 W-3 | `src/nn/basic.rs:178` `resident: Mutex<Option<ResidentMatmul>>`；`:224` `bind_resident`；`:274` `forward_one` 命中句柄走 `BoundOperator::forward` | 生产前向路径已消费常驻句柄，异卡/未绑定回退无状态 | 层内消费已提交；**装载期触发方在 HEAD 只有 `src/test.rs:426` 与 `driver.rs:4112` 两处测试/基准** | confirmed / 缺口 |
| 列并行常驻 W-4 | `src/pipeline.rs:416` `ShardedKernel::bind`；`:452` `BoundShardedKernel`；`:460` `ShardWorker`；`:488` `Drop` 先关 job 通道再 join | bind 时各卡权重列段一次性驻卡，常驻 worker 免每轮建线程 | 分片常驻 + 常驻线程已提交 | confirmed |
| 缓冲复用池 P1-b | `src/device/driver.rs:1590` `BufPool`；`:1629` `Pooled`；`:2112` `BoundVendorKernel.pool` | A/C 跨前向复用，池槽精确匹配借出（`ae727d5` 修复） | 逐调用 alloc/free 往返已消除 | confirmed |
| 真机常驻测数 | `docs/audit/2026-12-04-quant-precision-closure.md` §12.13/§12.14；`docs/audit/2026-12-05-tensor-parallel-deep-dive.md` §6/§8.1 | nmb2 M=1 60.7→0.12 ms（503×）、sha1 78.8→1.09 ms（73×）；P1 后 nmb2 TP2 M=1 **0.102 ms 反超单卡 0.113 ms（0.90×）** | 历史快照真机产物，非本轮复测 | confirmed（历史产物） |
| 能力账 / 端口 / 容差 | `docs/capabilities.toml`（109 条）；`docs/arch/ports.md`；`.cargo/tolerances.toml`；`src/profile.rs:2309/2315` | 能力账由 `docs/audit/p0/capability_scan.py` 生成并校验；容差表与 `for_dtype` 双向校验 + canary 自证 | 建尺设施已提交并进入测试 | confirmed |
| Burn 门禁 | `/tmp/r29-burn-check.log`、`-fmt`、`-clippy`、`-test`、`-test-exclude` | check 0、fmt 0；clippy 101；远程段 7 passed / 7 connection refused；exclude 段 738 passed / 2 failed / 2 ignored | 与 r28 完全一致的三类失败仍在 | confirmed |

### 1.2 r29 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 本轮裁决 |
|---|---:|---:|---|
| Burn | 749 | **7.49** | 框架体系、张量/NN/autodiff/optim/train/dataset/通信/IR 与 CubeCL 仍最完整；clippy、远程 codegen、两条 WGSL autodiff cast 失败本轮原样复现。 |
| 主仓（HEAD 态） | 711 | **7.11** | 常驻内核 W-1→W-4 全链落地并有双机真机测数，nmb2 解码形状 TP2 首次反超单卡；缓冲池 + 常驻线程压掉逐调用固定开销；能力账/端口登记/容差契约三把尺子建成。**工作树在途改动当前编译不过**，引擎级自动绑定尚未提交。 |

### 1.3 趋势（仅对照，不代入）

| 轮次 | 主仓总分 | 10 分制 | 关键变化 |
|---|---:|---:|---|
| r23 | 560 | 5.60 | — |
| r24 | 570 | 5.70 | — |
| r25 | 593 | 5.93 | — |
| r26 | 617 | 6.17 | — |
| r27 | 652 | 6.52 | 默认门禁清零；`backends-all` 仍 4 条 bridge 失败 |
| r28 | 706 | 7.06 | `backends-all` 清零；进程内多卡；12 族量化参考闭环；常驻端口落码但无消费点 |
| **r29** | **711** | **7.11** | 常驻消费点 W-3/W-4 + 缓冲池 + 常驻 worker；TP2 解码形状首次反超；建尺三件套；driver unsafe 82→70 |

> 为什么只涨 5 分：本轮的性能突破集中在**分布式（权重 3）与生态文档（权重 2）**两维；权重最高的执行成熟度（12）、推理服务（14）、量化精度（9）三维的**核心断点没有变化**——真实 checkpoint 仍缺、KV 头数/头维仍占位 1、厂商量化 GEMM 仍 0 命中、服务仍无完整外部路由。详见 §5.3。

## 2. 代码量统计（r29 重扫）

排除 `target/`、`.git/`、`.idea/`、`fuzz/target/`。

### 2.1 三态总览

| 对象 | `.rs` | Rust 行 | Cargo manifest | 非 Cargo TOML | Markdown | CI YAML | `unsafe` 词频 | `unsafe fn/impl/{` | 裸 `#[test]` | rstest 入口 | 运行时依赖 | optional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 HEAD | 167 | 79,005 | 5 | 39 | 101 | 1 | 113 | 63 | 6 | 1,577 | 15 | 6 |
| 主仓工作树 | 167 | 79,997 | 5 | 39 | 101 | 1 | 116 | 63 | 6 | 1,587 | 15 | 6 |
| Burn | 1,989 | 490,469 | 66 | 14 | 135 | 11 | 270 | — | 6,758 | 0 | 460 | 134 |

- 主仓较 r28（77,665 行）净增 **1,340 行**（HEAD），在途再加 992 行。
- `unsafe` 词频口径为全文匹配（含注释/文档字符串）；真实 `unsafe fn / unsafe impl / unsafe {` 计 **63** 处。分布：`src/device/driver.rs` 70 词（r28 为 82）、`xtask/src/audit.rs` 21、`src/storage.rs` 8、`src/alloc/measure.rs` 4、`src/reference.rs` 2、`src/std/cache.rs` 1。R108 桥 FFI 单网关是本轮 unsafe 下降主因。
- Burn 依赖口径：crate manifest `[dependencies]` 声明 460 条（其中 optional 134），`[dev-dependencies]` 61 条。

### 2.2 主仓 HEAD 分区分布

| 区域 | `.rs` | 行数 | 区域 | `.rs` | 行数 |
|---|---:|---:|---|---:|---:|
| `testkit` | 20 | 8,803 | `src/dtype` | 4 | 2,532 |
| `src/device` | 6 | 7,449 | `src/engine` | 8 | 2,418 |
| `src/nn` | 10 | 6,248 | `src/compress` | 6 | 1,670 |
| `src/reference.rs` | 1 | 5,988 | `agent` | 4 | 1,321 |
| `src/std` | 17 | 5,182 | `src/tile` | 5 | 1,157 |
| `src/format` | 5 | 4,875 | `src/prof` | 5 | 1,079 |
| `src/cli` | 8 | 4,623 | `src/tensor` | 4 | 801 |
| `src/weight` | 9 | 4,552 | `src/shape` | 3 | 622 |
| `src/train` | 9 | 4,429 | `src/api` | 6 | 517 |
| `xtask` | 7 | 3,756 | `src/data` | 4 | 477 |
| `src/graph.rs` | 1 | 2,494 | `src/alloc` | 3 | 332 |
| `src/profile.rs` | 1 | 2,327 | `src/pipeline.rs` | 1 | 1,118 |
| `src/storage.rs` | 1 | 1,210 | `src/registry.rs` | 1 | 882 |
| `src/test.rs` | 1 | 709 | | | |

r28→r29 增量主要落在：`src/device`（+250，桥网关 + 缓冲池 + 常驻）、`xtask`（+408，审计器扩面）、`src/pipeline.rs`（+148，分片常驻 + worker）、`src/test.rs`（+203，常驻/TP 基准档）、`src/nn`（+60，线性层常驻槽）。

### 2.3 主仓静态计数（HEAD 复核）

- `OpKind`：36 个封闭变体 + `Custom(String)`（`src/prof/operator.rs`）。
- `DType`：27 个变体（`src/dtype/dtype.rs:9`）。
- 参考内核：`src/reference.rs` 内 `("ref-*` 词条 38 处（含测试夹具），注册表实体 33 条。
- NN 层族：`src/nn/registry.rs` 14 条 `layer_entry!`。
- 量化 codec：`src/dtype/codec.rs:1230` `CODECS: [&dyn QuantCodec; 12]`，12 族全部带打包槽（含 `qu_q4_k:1075`、`qu_q6_k:1130`）。
- 能力账：`docs/capabilities.toml` **109 条** `[[capability]]`，覆盖 backend/dtype/op/command/format/config-family/feature。

### 2.4 Burn crate 分布（节选，与 r28 一致）

| crate | `.rs` | 行数 |
|---|---:|---:|
| `burn-backend-tests` | 483 | 69,742 |
| `burn-train` | 160 | 34,366 |
| `burn-nn` | 121 | 29,613 |
| `burn-fusion` | 62 | 27,313 |
| `burn-tensor` | 65 | 25,940 |
| `burn-cubecl` | 125 | 25,240 |
| `burn-remote` | 69 | 17,276 |
| `burn-store` | 66 | 17,198 |
| `burn-autodiff` | 37 | 12,368 |
| `burn-optim` | 44 | 10,941 |
| `burn-dataset` | 33 | 8,062 |
| `burn-communication` | 9 | 1,591 |

## 3. 门禁：双态结果

### 3.1 工作树态（当前磁盘，含在途改动）——失败

| 门禁 | 退出码 | 日志 |
|---|---:|---|
| `cargo check --all-targets` | **101** | `/tmp/r29-main-check.log` |
| `cargo fmt --all --check` | 0 | `/tmp/r29-main-fmt.log` |
| `cargo clippy --all-targets -- -D warnings` | **101** | `/tmp/r29-main-clippy.log` |
| `cargo test --all-targets` | **101** | `/tmp/r29-main-test.log` |
| `cargo test --features backends-all` | **101** | `/tmp/r29-main-backends-test.log` |
| `cargo test -p testkit` | **101** | `/tmp/r29-main-testkit.log` |
| `cargo test -p xtask` | **101** | `/tmp/r29-main-xtask.log` |

失败根因（两类，均为在途改动）：

1. **生产代码错误 1 处**：`src/reference.rs:1004`，在途把 matmul/gemv/softmax 的行并行抽成泛型 `parallel_rows<E, F>`，`thread::scope` 的 `spawn` 要求闭包 `Send`，而 `E` 未加 `Send` 约束 → `error[E0277]: E cannot be sent between threads safely`。**lib 本身编译不过**。
2. **测试代码错误 10 处**：`src/test.rs:117/119/124/130/136/...` 使用了 `TensorView` 但未导入 → `E0425 / E0433`。

在途改动清单（`git diff --stat`，7 文件 +1,094/−106）：`src/engine/model.rs`（+109，`AssembledModel::bind_resident` + 首前向懒绑定）、`src/nn/basic.rs`（+56/−…，`bind_resident` 迁入 `Layer` trait）、`src/nn/layer.rs`（+14，`Layer::bind_resident` 默认实现）、`src/reference.rs`（+154，`parallel_rows` 泛型化）、`src/test.rs`（+80）、`xtask/src/audit.rs`（+784）、`xtask/src/main.rs`（+3）。

> 这批在途改动正是"引擎级自动常驻绑定"的关键一步，但**当前状态不可构建**，因此不计入本轮任何维度的已交付能力。

### 3.2 HEAD 态（隔离副本）——全绿

| 门禁 | 退出码 | 计数 |
|---|---:|---|
| `cargo check --all-targets` | 0 | — |
| `cargo fmt --all --check` | 0 | — |
| `cargo clippy --all-targets -- -D warnings` | 0 | — |
| `cargo test --all-targets` | 0 | lib **1167 passed / 0 failed / 15 ignored**；bin **109 passed**；合计 1276 |
| `cargo test --features backends-all` | 0 | lib **1237 passed / 0 failed / 15 ignored**；bin **109 passed**；合计 1346 |
| `cargo test -p testkit` | 0 | **173 passed / 0 failed / 22 ignored** |
| `cargo test -p xtask` | 0 | **69 passed / 0 failed**（r28 为 63） |

15 个 ignored 全部是需要真实 GPU 或基准开关的档位：`bench_cpu`、`gpu_{cuda,metal,musa,opencl,sycl,vulkan}`、`gpu_resident_{cuda,musa}`、`gpu_tp_{cuda,musa}`、`gpu_tp_resident_{cuda,musa}`、`gpu_linear_resident_{cuda,musa}`。本机（Apple Silicon）无 CUDA/MUSA 设备，这些档位在本轮**未执行**，其真机结论只能引用仓内历史产物。

### 3.3 Burn 门禁

| 门禁 | 退出码 | 计数 / 失败 |
|---|---:|---|
| check | 0 | — |
| fmt | 0 | — |
| clippy `-D warnings` | **101** | `pytorch-tests` 11 处 redundant field names；unused workspace deps 等警告 |
| 全工作区 test | **101** | 远程 codegen 段 7 passed / **7 failed**，`connection refused`（本机未起服务） |
| `--workspace --exclude burn` | **101** | **738 passed / 2 failed / 2 ignored**；失败为 `autodiff::base::cast::cast_keeps_gradient_flow` 与 `autodiff::checkpointing::cast::cast_keeps_gradient_flow`（WGSL kernel validation error） |

日志：`/tmp/r29-burn-check.log`、`/tmp/r29-burn-fmt.log`、`/tmp/r29-burn-clippy.log`、`/tmp/r29-burn-test.log`、`/tmp/r29-burn-test-exclude.log`。

## 4. 固定 24 维评分矩阵

权重合计 100，满分 1000。

| # | 维度 | 权重 | 主仓 | 加权 | Burn | 加权 |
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
| 14 | 分布式 | 3 | **7** | 21 | 8 | 24 |
| 15 | 量化精度 | 9 | 8 | 72 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 9 | 36 | 9 | 36 |
| 19 | 测试门禁 | 3 | 9 | 27 | 6 | 18 |
| 20 | 生态文档 | 2 | **9** | 18 | 8 | 16 |
| 21 | unsafe / 原生内存风险 | 4 | 9 | 36 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 9 | 18 | 5 | 10 |
|  | **合计** | **100** |  | **711** |  | **749** |

相对 r28 的两处上调：

- **分布式 6→7（+3）**：`ShardedKernel::bind` + `BoundShardedKernel` 常驻 worker + `BufPool` 已提交；双机 `sharded_resident_parity` 三形状 ×8 轮逐元素一致；P1 后 nmb2 M=1/M=16 的 TP2 **首次反超单卡**（0.90×/0.99×）。未给 8+ 的原因：跨进程 RPC/NCCL 仍 `NotImplemented`，行并行不常驻，设备侧集合通信与自动流水切分缺失，sha1 与方阵形状仍慢 1.1–1.9×。
- **生态文档 8→9（+2）**：`docs/capabilities.toml` 109 条能力账（生成器 + 校验器）、`docs/arch/ports.md` 端口登记（含 §4A 删除规则与泛型契约要求）、`.cargo/tolerances.toml` 容差契约表 + 双向校验 + canary、`2026-12-05-tensor-parallel-deep-dive.md` 含外部对标与三层根因定量、P0 刷新测绘诚实记录"生产行净增 1212 是能力只增的必然"。

## 5. 主仓深度裁决

### 5.1 本轮新闭合的链路（已提交）

| 链路 | 锚点 | 闭合内容 | 剩余断点 |
|---|---|---|---|
| 内核常驻契约 | `src/api/operator.rs:81` `Kernel::bind` 默认 `Ok(None)`；`:101` `BoundOperator: Port` | 以默认方法扩展端口，`Dispatcher::select` / `Operator::forward` 契约零改动；否决独立 `ResidentKernel` trait 以避免 `Any` 下转 | 仅 f32 MatMul 实现；f16（W-5）需桥补 `llm_hgemm_idx` |
| 厂商常驻实现 | `src/device/driver.rs:2071` `VendorKernel::bind`；上传前 `bridge.bind(index)` 绑本卡 | B 一次上传常驻，前向只搬 A/C；`Drop` 幂等 release；跨卡误绑校验 | 非 f32 / 量化内核不支持，返回 `Ok(None)` 回退 |
| 缓冲复用池 | `driver.rs:1590` `BufPool` / `:1629` `Pooled` / `:2112` `BoundVendorKernel.pool` | A/C 跨前向复用，池槽精确匹配借出，消除每轮驱动 alloc/free | 池容量与多线程竞争策略未见基准取证 |
| 线性层消费 | `src/nn/basic.rs:178/224/274` | `forward_one` 命中同设备句柄走常驻前向；训练轨 `forward_one_tracked` 不碰常驻；异卡自动回退 | **HEAD 无生产装载方调用 `bind_resident`**，只有 `src/test.rs:426` 基准与 `driver.rs:4112` 对拍 |
| 列并行常驻 | `src/pipeline.rs:416/452/460/488` | 各卡权重列段 bind 时驻卡；常驻 worker 经 job/out 通道派发；`Drop` 先关通道再 join；worker 全灭后清残留输出要求 rebind | 行并行首版不常驻；无设备侧归约 |
| 主机参考并行 | `src/reference.rs:947/964/975` | 矩阵乘按行分片多线程，逐位一致；提交记录 1024³ 62.6 ms→5.7–8.4 ms | 在途进一步泛型化到 gemv/softmax 的版本编译不过 |
| 建尺三件套 | `docs/capabilities.toml`、`docs/arch/ports.md`、`.cargo/tolerances.toml` + `src/profile.rs:2309/2315` | 能力账 109 条只增不减 + 路径/test id 校验；端口登记含契约测试要求；容差表与代码默认双向锁定 + canary 自证 | 能力账校验器是 Python 脚本，未进 `cargo xtask`；`ports.md` 自述"精确独立消费点计数依赖 R_q 分析器（未建）" |

### 5.2 真机性能证据（历史产物，绑定其快照）

单卡无状态 → 常驻（`docs/audit/2026-12-04-quant-precision-closure.md` §12.13）：

| 机器 | 形状 | 无状态 | 常驻 | 加速 |
|---|---|---:|---:|---:|
| nmb2 | 1×4096×4096 | 60.7 ms | 0.12 ms | 503× |
| nmb2 | 16×4096×4096 | 61.6 ms | 0.28 ms | 221× |
| nmb2 | 1024³ | 5.35 ms | 3.19 ms | 1.7× |
| sha1 | 1×4096×4096 | 78.8 ms | 1.09 ms | 73× |
| sha1 | 1024³ | 3.34 ms | 2.21 ms | 1.5× |

P1（缓冲池 + 常驻线程，`f12b821`+`ae727d5`）后 TP2 vs 单卡常驻（`2026-12-05-tensor-parallel-deep-dive.md` §8.1）：

| 机器 | 形状 | 单卡常驻 | TP2 常驻 | 比值 |
|---|---|---:|---:|---:|
| nmb2 | 1×4096×4096 | 0.113 ms | **0.102 ms** | **0.90×（反超）** |
| nmb2 | 16×4096×4096 | 0.299 ms | **0.297 ms** | **0.99×（打平反超）** |
| nmb2 | 64×4096×4096 | 0.901 ms | 1.077 ms | 1.20× 慢 |
| nmb2 | 1024³ | 2.82 ms | 4.87 ms | 1.73× 慢 |
| sha1 | 1×4096×4096 | 1.047 ms | 1.180 ms | 1.13× 慢 |
| sha1 | 1024³ | 1.873 ms | 3.479 ms | 1.86× 慢 |

线性层生产路径（W-3，P1 后）：nmb2 M=1 **0.113 ms（537×）**、M=16 0.273 ms、M=64 0.901 ms。

审计自述的第三层根因（诚实边界，本轮源码复核认可其方向）：① TP2 每轮 A 双份上行 + C 分片下行 + 主机拼接，PCIe 总流量约 1.5× 于单卡；② sha1 MUSA 单卡 M=1 仍 ~1 ms 是桥内逐调用同步地板，池化几乎无收益，需桥侧异步流改造（P2）。

### 5.3 压制项（决定 7.11 仍低于 Burn 7.49）

| 维度 | 分 | 未闭合断点与锚点 |
|---|---:|---|
| 执行成熟度 | 8 | `src/engine/engine.rs:99-128` 装配门面注释明写"参考袋为全 1.0 连通性占位，真实权重数值装载归后端轮"，KV 头数/头维硬编码 `1, 1`；分词器为查表实现；HEAD 无引擎级常驻触发 |
| 推理服务 | 6 | `src/cli/app.rs:225-227` serve→`assemble_engine`→`TcpServer::bind`→`serve` 仍是内部通道；无完整 OpenAI 兼容路由、async 运行时、连接/请求超时、健康检查、外部客户端压测 |
| 量化精度 | 8 | 12 族 codec + 参考 qmatmul 矩阵 Matched（`testkit/src/cross.rs:391`），但厂商 mmq/mmvq 仍缺；审计 §12.5 记录厂商侧 0 matched / 108 skipped |
| 后端广度 | 7 | 本机 `backends-all` 全绿，但 ROCm 仍占位；真机矩阵产物停在 `cc55f8b` / `dbd63c7`，落后当前 HEAD |
| 张量类型 | 6 | `Backend::Tensor` 泛型轨仍以编译期契约 + 测试桩为主，引擎主路径走擦除 `TensorView` 与主机袋 |
| 内核 DSL | 4 | tile DSL 结构在位但模块外生产消费点为零；无可移植 GPU kernel IR / 融合 pass |
| 图 IR | 7 | `src/graph.rs` 有形状推导/CSE/死分支/lower/VM，融合、常量折叠、内存规划预留，未接管生产主路径 |
| 指标 | 3 | 仅 accuracy/top-k，无体系化注册与聚合导出 |
| 分布式 | 7 | `src/cli/protocol.rs:413-431` RPC/NCCL 分支仍 `NotImplemented`；`all_gather`/`reduce_scatter` 非 0 维未实现 |
| 自动微分 | 6 | 训练编排仍收闭包图与根梯度；设备参数/梯度搬运未闭合 |

### 5.4 工程治理面的真实进步

- **R108 桥 FFI 单网关**：`driver.rs:1667` `sgemm_idx`、`:1685` `softmax` 统一网关，`DevBuf` 切片安全 API，删 `Ctx` 冗余 `unsafe impl`；driver unsafe 词频 82→70。
- **审计器扩面**：`xtask/src/audit.rs` 增加 untested/dead pub 切分与三字段口径修正，xtask 测试 63→69。
- **P0 刷新测绘的诚实性**：`docs/audit/2026-12-05-p0-survey.md` 明确写出"100+ 轮生产行净增 1212（+3.4%）是能力只增的必然"、"生产 LOC 收敛到 0.6× 基线在当前约束下不现实"，并把缺口定位到"尺子"而非"代码"。这类自曝式台账在本轮评分的生态文档维度给分。

## 6. Burn 裁决（与 r28 一致，本轮复跑确认）

- 体系化 crate 覆盖张量/autodiff/NN/optim/train/dataset/communication/store/IR/CubeCL/remote/shard/router/rl/vision/signal，架构与生态仍领先。
- 本轮门禁三类失败原样复现：clippy `-D warnings` 101；远程 codegen 7 例 `connection refused`；两条 autodiff cast 梯度流用例 WGSL validation error。
- 依赖面 460 条运行时声明 / 134 optional / 61 dev，显著厚于主仓 15 / 6。
- 推理服务维度仍给 5：Burn 定位是训练/推理框架而非服务运行时，`burn-remote` 是远程后端执行通道，不是对外推理服务。

## 7. unknown 与未覆盖清单

1. 本轮未 SSH 复测任何真机；`target/machines/1796405738`（`cc55f8b`）与 `1796406826`（`dbd63c7`）以及 §12.13/§12.14/§8.1 的测数均绑定其快照，**不能外推到当前 HEAD `5e15d2e`**。
2. 本机 15 个 GPU/基准档位 ignored，CUDA/MUSA/Metal/OpenCL/SYCL/Vulkan 的常驻与 TP 用例本轮未执行。
3. 工作树在途的引擎级懒绑定（`AssembledModel::bind_resident` + `Layer::bind_resident` + `Sequential` 递归）**未提交且编译不过**，其行为、性能与回归影响均为 unknown。
4. 真实 checkpoint 端到端文本生成未复核；无来源时参考袋为全 1.0 占位。
5. 厂商量化 GEMM、f16 常驻（W-5）、行并行常驻、设备侧集合通信、CUDA Graph / persistent kernel 均未落地。
6. Burn 的 CUDA/WGPU/ROCm 真机表现与远程服务可用性本轮未观测。
7. 吞吐、内存峰值、编译时长不在 24 维评分内。

## 8. 下一步优先级

| 优先级 | 动作 | 影响维度 | 最小验证 |
|---|---|---|---|
| **P0** | 修复工作树编译：`parallel_rows` 补 `E: Send` 约束、`src/test.rs` 补 `TensorView` 导入 | 测试门禁、执行成熟度 | 工作树 `cargo check --all-targets` 与 `cargo test --all-targets` 回到 0 |
| **P0** | 提交引擎级常驻触发（`Layer::bind_resident` + `Sequential` 递归 + 首前向懒绑定），并补"绑定恰好一次 / 重复前向不重绑 / 显式 rebind"回归 | 执行成熟度、张量类型 | 已有在途测试 `first_forward_binds_resident_once_and_rebind_entry_works` 通过；真机 serve 路径 M=1 延迟与层路径同量级 |
| P1 | 接入真实小模型 checkpoint，装载无损对账 + 前向 logits oracle | 执行成熟度、序列化、量化精度 | 参数逐项对账零容差；终层 logits 与参考 oracle 容差内一致 |
| P1 | 厂商 mmq/mmvq 量化内核 + 跨栈量化矩阵真机对拍 | 量化精度、后端广度 | 12 族量化行在 CUDA/MUSA/OpenCL/SYCL/Vulkan 从 Skipped 转 Matched |
| P1 | 桥侧异步流 / 时间戳取证，攻 sha1 MUSA ~1 ms 同步地板 | 分布式、执行成熟度 | 桥内分段耗时可观测；sha1 M=1 单卡延迟显著下降 |
| P2 | 服务补完整 OpenAI 路由、健康检查、超时与限流回退 | 推理服务 | 外部客户端可调用 `/v1/chat/completions` 等并观测流式与错误码 |
| P2 | 跨进程 RPC/NCCL 与设备侧集合通信 | 分布式 | 多进程 bootstrap 建链；设备张量 all_reduce 对拍 |
| P2 | 能力账校验器从 Python 迁入 `cargo xtask`，补 R_q 独立消费点分析器 | 架构、自研测试框架 | `cargo xtask audit` 直接校验能力账与端口消费点，进 CI 门禁 |
