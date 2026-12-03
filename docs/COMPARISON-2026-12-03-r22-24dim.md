# 四仓源码级 r22 重评：`/Users/fei/Documents/llm` 主仓与 `llm·old` / `llm.u` / Burn 对照（2026-12-03）

> **基线声明**
>
> ：本报告只以 2026-12-03 当前磁盘快照、源码扫描和本轮门禁日志重新裁决；不沿用 r11–r21 的历史分数。源码定义、Cargo feature、TOML 档案、目录名、测试桩、注释计划、未提交改动分别取证。feature 门控、目录存在、测试装配和文档计划不计作生产后端激活；本轮未在本机或外部设备复跑的真机能力标 
>
> `unknown`
>
> ，不外推为真机可用、数值正确或性能达标。
> **证据等级**
>
> ：
>
> `confirmed`
>
>  为本轮源码、配置或运行日志直接表达且路径 / 符号可回链；
>
> `inferred`
>
>  为由多个已确认结构推出，但缺少运行时观测或生产装配闭环；
>
> `unknown`
>
>  为缺少设备、库或链路证据，或证据停在契约 / 桩位。

## 0. 结论先行



| 仓库                                      | HEAD       | dirty      | 等权和 /240 | 等权均值 | 加权点积 /100 | 加权均值     | r22 定位                                                                                                                                                                                                                                              |
| --------------------------------------- | ---------- | ---------- | -------- | ---- | --------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| llm・new / 主仓 `/Users/fei/Documents/llm` | `54919db`  | 20 tracked | 122      | 5.08 | **494**   | **4.94** | 单仓分层、TOML 档案、Trait 契约、Host 参考注册表、权重格式 / 完整性 / 压缩、Tile IR、自研 testkit 体系清晰；r22 已补齐 loss/metric/optimizer/scheduler/trainer 与 Mamba/MIMO 层族。主要赤字仍是具体 Model/Tokenizer、Dataset/DataLoader、HTTP/RPC 推理服务、具体通信器、张量随机数与后端真机 L3–L5 激活；clippy 仍有 2 条 deny 错误。 |
| llm·old `/Users/fei/code/llm`           | `d7fe181f` | 222        | 129      | 5.38 | **538**   | **5.38** | 旧厚栈训练、自动微分、优化器、损失、指标、数据集、std-only HTTP 服务、NN / 算子 / 分词器 / 拓扑端口更落地；本轮 check/fmt/clippy/test 全绿。通用后端张量栈、现代 DSL/IR 和生态广度不如 Burn；工作树未提交改动较多。                                                                                                            |
| llm.u `/Users/fei/code/llm.u`           | `cf4e8fe`  | 174        | 112      | 4.67 | **442**   | **4.42** | 多后端目录、训练 / 执行 / RL / 检查点 / 设备 FFI 端口较多，Host 与 FFI 混合；check/clippy/test 通过但格式门非零。HTTP 仅路由纯逻辑，axum/tokio 服务未落地；unsafe 词频最高，运行成熟度与端口广度落差明显。                                                                                                            |
| Burn `/Users/fei/code/burn`             | `c81a904`  | 0          | 189      | 7.88 | **752**   | **7.52** | 通用框架覆盖最宽：tensor/autodiff/nn/optim/train/dataset/communication/store/cpu/cuda/wgpu/rocm/cubecl/ir/remote/shard/router/rl/vision/signal 均成体系；check/fmt/clippy 绿，但全工作区测试在远程 codegen 段失败，`--exclude burn` 段仍有 2 个 WGSL f64 能力失败。                        |

**一句话排序**：工程框架广度、训练 / 数据集 / 指标 / 通信 / 生态成熟度上 Burn 显著领先；旧厚栈仓在已落地训练、服务和推理拓扑链路上仍高于主仓；主仓在配置化架构、依赖瘦身、权重 / 压缩 / 测试组织方向边界最清晰，但服务、数据集、具体模型 / 分词器和多后端生产闭环仍是扣分主因。

### 0.1 r22 相对 r21 的关键变化



* 主仓 HEAD 从旧快照推进到 `54919db`（2026-12-03 18:31:56 +0800），工作树 20 项 tracked 改动；`vendor/` 已不在扫描口径内。

* 主仓 Rust 源码规模：**148 个&#x20;**`.rs`**、62,196 行**；公开声明计数为 trait 51、struct 177、enum 55、pub fn 654。

* `src/train/` 已形成 `autodiff`、`checkpoint`、`loss`、`metric`、`optimizer`、`scheduler`、`trainer` 同仓结构；r21“无生产 Loss/Metric/ 训练调度链” 的旧赤字判断不能沿用。

* `src/nn/` 已登记 14 个内置工厂层族，包含 Linear/Embedding/RmsNorm/LayerNorm/Softmax/Gelu/GatedMlp/Sequential/Residual/MambaMixer/MimoMixer/MambaBlock/MimoBlock/MambaLayer。

* 主仓默认测试 **1,215 passed / 0 failed / 7 ignored**；`backends-all` 测试 **1,039 passed / 0 failed / 7 ignored**；但 clippy exit 101，含 2 条 deny 级 `approx_constant` 错误和 4 条 warning。

* Burn 本轮重新复跑：根工作区远程 codegen 测试段观测 **1 passed / 7 failed**，失败为连接被拒；`--exclude burn` 最终段观测 **738 passed / 2 failed / 2 ignored**，失败为 WGSL `FLOAT64` 能力校验。不能宣称全工作区测试通过。

## 1. 身份卡、规模基线与门禁

### 1.1 代码量与静态规模

计数口径：剔除 `target/`、`.git/`、`.idea/`；`.rs` 行按文件非空 / 空行统一计物理行；`unsafe` 为词频；rstest 同时统计 `rstest!(` 与 `#[rstest]` 属性。主仓源码根为 `src`、`testkit`、`agent`、`xtask`、`examples`、`fuzz/fuzz_targets`。



| 仓库      | manifest | `.rs` 文件 | Rust 源码行 | 非 Cargo TOML | Markdown | CI workflow | unsafe 词频 | 裸 `#[test]` | rstest 入口 |
| ------- | -------- | -------- | -------- | ------------ | -------- | ----------- | --------- | ----------- | --------- |
| llm·new | 5        | 148      | 62,196   | 34           | 72       | 1           | 93        | 6           | 1,275     |
| llm·old | 23       | 583      | 165,187  | 54           | 118      | 3           | 217       | 468         | 0         |
| llm.u   | 15       | 349      | 104,789  | 22           | 59       | 1           | 668       | 1,128       | 0         |
| Burn    | 66       | 1,989    | 490,469  | 14           | 135      | 10          | 270       | 6,758       | 107       |

主仓 `src/` 分目录规模：



| 目录           | `.rs` | 行数    | 目录             | `.rs` | 行数    |
| ------------ | ----- | ----- | -------------- | ----- | ----- |
| `src/device` | 7     | 7,186 | `src/prof`     | 5     | 863   |
| `src/std`    | 19    | 4,909 | `src/cli`      | 5     | 791   |
| `src/format` | 5     | 4,874 | `src/shape`    | 3     | 622   |
| `src/weight` | 9     | 4,353 | `src/api`      | 5     | 424   |
| `src/nn`     | 6     | 4,179 | `src/alloc`    | 3     | 332   |
| `src/train`  | 8     | 4,102 | `src/dtype`    | 4     | 2,387 |
| `src/engine` | 7     | 1,738 | `src/compress` | 6     | 1,670 |
| `src/tile`   | 5     | 1,157 |                |       |       |

主仓测试 / 工具根分布：`src` 109 文件、51,475 行；`testkit` 20 文件、7,826 行；`agent` 4 文件、1,321 行；`xtask` 5 文件、1,455 行；`examples` 1 文件、56 行；`fuzz/fuzz_targets` 9 文件、63 行。

### 1.2 门禁实测

#### 主仓 `/Users/fei/Documents/llm`



| 门      | 命令                                                  | r22 结果                                                                              |
| ------ | --------------------------------------------------- | ----------------------------------------------------------------------------------- |
| 工作区编译  | `cargo check --workspace --all-targets`             | exit 0；日志 `/tmp/r22-main-check.log`                                                 |
| 格式     | `cargo fmt --all --check`                           | exit 0；日志 `/tmp/r22-main-fmt.log`                                                   |
| Clippy | `cargo clippy --workspace --all-targets`            | **exit 101**；日志 `/tmp/r22-main-clippy.log`                                          |
| 默认测试   | `cargo test --workspace`                            | exit 0；**1,215 passed / 0 failed / 7 ignored**；日志 `/tmp/r22-main-test.log`          |
| 七特征编译  | `cargo check --features backends-all --all-targets` | exit 0；日志 `/tmp/r22-main-backends-check.log`                                        |
| 七特征测试  | `cargo test --features backends-all`                | exit 0；**1,039 passed / 0 failed / 7 ignored**；日志 `/tmp/r22-main-backends-test.log` |

Clippy 精确赤字：



* `src/reference.rs:4415:15`：deny，`approx_constant`，数组值 `0.6931472`。

* `src/reference.rs:4480:43`：deny，`approx_constant`，断言值 `0.6931472`。

* warning：`src/train/loss.rs:1233`、`src/train/optimizer.rs:756`、`src/train/optimizer.rs:765` 的 `field_reassign_with_default`；`src/nn/layers.rs:2400` 的 `useless_vec`。

#### llm·old `/Users/fei/code/llm`



| 门      | 命令                                       | r22 结果                                                           |
| ------ | ---------------------------------------- | ---------------------------------------------------------------- |
| 编译     | `cargo check --workspace --all-targets`  | exit 0；`/tmp/r22-old-check.log`                                  |
| 格式     | `cargo fmt --all --check`                | exit 0；`/tmp/r22-old-fmt.log`                                    |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0；`/tmp/r22-old-clippy.log`                                 |
| 测试     | `cargo test --workspace`                 | **3,122 passed / 0 failed / 21 ignored**；`/tmp/r22-old-test.log` |

#### llm.u `/Users/fei/code/llm.u`



| 门      | 命令                                       | r22 结果                                                       |
| ------ | ---------------------------------------- | ------------------------------------------------------------ |
| 编译     | `cargo check --workspace --all-targets`  | exit 0；`/tmp/r22-u-check.log`                                |
| 格式     | `cargo fmt --all --check`                | exit 非零；`/tmp/r22-u-fmt.log`                                 |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0；`/tmp/r22-u-clippy.log`                               |
| 测试     | `cargo test --workspace`                 | **846 passed / 0 failed / 28 ignored**；`/tmp/r22-u-test.log` |

#### Burn `/Users/fei/code/burn`



| 门            | 命令                                       | r22 结果                                                                                                         |
| ------------ | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| 编译           | `cargo check --workspace --all-targets`  | exit 0；`/tmp/r22-burn-check.log`                                                                               |
| 格式           | `cargo fmt --all --check`                | exit 0；`/tmp/r22-burn-fmt.log`                                                                                 |
| Clippy       | `cargo clippy --workspace --all-targets` | exit 0；`/tmp/r22-burn-clippy.log`                                                                              |
| 全工作区测试       | `cargo test --workspace`                 | **exit 101**；根 crate 远程 codegen 段 1 passed / 7 failed，连接被拒；`/tmp/r22-burn-test.log`                            |
| 排除根 crate 测试 | `cargo test --workspace --exclude burn`  | **exit 101**；最终段 738 passed / 2 failed / 2 ignored，WGSL `FLOAT64` 能力校验失败；`/tmp/r22-burn-test-exclude-burn.log` |

## 2. 主仓 r22 深度链路复核

### 2.1 证据矩阵



| 阶段      | 字面定位                                                     | 本轮观察到的分支 / 装配                                                                                                                             | 可裁决范围                                             | 状态                                                        |
| ------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- | --------------------------------------------------------- |
| 训练配置    | `src/train/mod.rs:30-52`                                 | `TrainConfig` 含 loss、可选 LossSet、optimizer、可选 scheduler；`validate()` 逐子配置校验                                                                | 训练配置契约与校验存在                                       | confirmed                                                 |
| 损失族     | `src/train/loss.rs`                                      | 1,363 行；公开 `Reduction`/`LossOutput`/`LossKind`/`LossConfig`/`LossSet`；LP/Huber/MSE/MAE/CE/sequence CE/perplexity/KL/JS/grad clip          | Host f32 序列损失与梯度函数存在                              | confirmed                                                 |
| 指标      | `src/train/metric.rs`                                    | 112 行；`accuracy`、`top_k_accuracy`；校验 `[batch, classes]` 布局与标签对齐                                                                           | 纯 Host 分类指标存在，不绑定设备上下文                            | confirmed                                                 |
| 单步编排    | `src/train/trainer.rs:63-101`                            | `step`：`zero_grad` → forward 闭包 → `graph.backward` → scheduler 回填 lr → optimizer step                                                     | 训练单步编排存在；前向 / 损失 / 图登记由闭包产出                       | confirmed                                                 |
| 自动微分边界  | `src/train/trainer.rs:14-18` 注释；`src/train/autodiff.rs`  | `GradGraph`/`GradNode`/`GradEdge` 与 backward 存在；层前向自动挂 adjoint、算子反向规则、损失梯度接图仍属 P1/P2                                                      | 图反向机制存在，但端到端自动接图未闭合                               | inferred                                                  |
| NN 层    | `src/nn/mod.rs:20-23`；`src/nn/layers.rs:1380-1589`       | 14 族内置工厂注册到 `LayerRegistry`；Mamba/MIMO 状态通道注释为未接                                                                                          | 层蓝图 / 工厂 / Host 装配存在；递归状态通道未闭合                    | inferred                                                  |
| 模型端口    | `src/engine/model.rs:11-15`                              | `Model::forward(ids, vocab_size)` 只定义 trait；仓内实现仅 `src/engine/mod.rs` 的 `FixedModel`/`FailModel` 测试桩                                      | 生产模型实现不存在于本轮快照                                    | confirmed                                                 |
| 分词器端口   | `src/engine/tokenizer.rs:5-11`                           | `Tokenizer` trait；仓内实现仅 `StubTokenizer`/`FailTokenizer` 测试桩                                                                               | 生产 BPE / 词表实现不存在于本轮快照                             | confirmed                                                 |
| 数据集     | `src` 全量检索 \`Dataset                                     | DataLoader                                                                                                                                | Batcher\`                                         | 未发现生产 Dataset/DataLoader/Batcher；仅权重 / 压缩 / 缓存的 loader 命名 |
| 推理服务    | `src/cli/cmd.rs:22-41`；`src/std/remote.rs`               | CLI 无 `run/serve/train`；`HttpRemote` 是同步 HTTP Range 权重客户端，不是推理端点                                                                          | 无生产 HTTP/RPC 推理服务端                                | confirmed                                                 |
| 通信      | `src/api/communicator.rs`；`src/pipeline.rs:7,120+`       | `CollectiveCommunicator`/`P2PCommunicator`/`Communicator` trait；pipeline 持有可选 `P2PCommunicator`；未发现 concrete communicator/RPC/ 多 rank 执行器 | 通信契约存在，生产通信器未落地                                   | confirmed                                                 |
| 后端档案    | `.cargo/device/framework.toml`；`Cargo.toml:65-80`        | native=reference；cuda/musa/metal/metal-mps/opencl/vulkan=preview；cuda-cudnn/cuda-nccl/metal-mpsgraph/sycl/rocm=placeholder                | 条件 feature 与档案接线存在；不等于真机激活                        | confirmed                                                 |
| 权重 / 格式 | `src/weight/`、`src/format/`                              | 5 类格式探测：L2m/SafeTensors/GGUF/Torch/Numpy；manifest/naming/ledger/merkle/patch/stream/container/wire                                        | 权重档案、只读 / 导入与完整性校验体系较完整                           | confirmed                                                 |
| 量化精度    | `src/dtype/dtype.rs`；`src/dtype/codec.rs:1123`           | 26 个 DType 变体；12 个注册 codec                                                                                                                | 精度枚举与 Host codec 存在；后端量化内核覆盖需另行按设备复核              | inferred                                                  |
| 内核 DSL  | `src/tile/dsl.rs:35-105`                                 | `TileStmt`/`TileKernel`/`TileLowering`/`CompiledKernel`；`validate()` 做 IR 良构审计                                                            | 中性 Tile IR 与 lowering 契约存在；厂商产物发射 concrete 实现未见闭合 | inferred                                                  |
| 随机数     | `src/compress/mod.rs:41`；`src` 检索 rand/Generator/Uniform | 仅压缩测试 / 支持用 seed 字节 PRNG；未发现张量随机数分布器                                                                                                      | 张量随机数能力缺失                                         | confirmed                                                 |

### 2.2 主仓已闭合的部分



1. **Host 参考执行链**：`Graph`/`PipelineStage`/`Dispatcher`/reference factory 形成选核兜底链；reference registry 登记 31 个 `ref-*` 内核。

2. **训练编排骨架**：Trainer 按固定顺序清梯度、前向闭包、反传、调度回填、优化器步进；损失 / 优化器 / 调度器配置可校验。

3. **层工厂与蓝图**：`LayerFactory` + `LayerRegistry` 按族名派发，装配侧不写按层 `match`；Mamba/MIMO 已进入层族与内置注册表。

4. **权重侧深度**：格式探测、流 / 容器、分片 manifest、命名、Merkle、patch、远程 Range 客户端、磁盘 / 内存缓存和压缩模块同仓组织。

5. **测试组织**：自研 `rstest!` 宏、testkit gate TOML、bench/iai/prop/fuzz/mutate/e2e 分层，1,275 个 rstest 入口。

### 2.3 主仓未闭合或证据不足的部分



* **生产模型 / 分词器**：`Model`、`Tokenizer` 仍为端口；仓内只有测试桩，不能宣称端到端 LLM 前向已接通具体网络。

* **训练数据闭环**：未发现 Dataset/DataLoader/Batcher；当前 Trainer 依赖闭包交图与根梯度，不负责从数据集中取批。

* **自动微分端到端接图**：`GradGraph::backward` 可反传，但层前向自动挂 adjoint、算子反向规则注册、损失梯度入图仍是注释中的 P1/P2 事项。

* **推理服务**：CLI 命令轴只有 version/devices/profile/operators/frameworks/drivers/firmwares/kernels/compress；`HttpRemote` 面向权重分片 Range 读取，不提供 `/v1/chat/completions` 一类推理 API。

* **分布式**：collective/P2P 是 trait 和算子枚举；未见 NCCL / 自研 RPC / 多 rank concrete communicator。

* **后端真机激活**：本轮本地 `backends-all` 测试通过只证明条件编译 / Host 与桩测试可构建；各厂商 L3 句柄、L4 桥符号、L5 常驻张量 / 命令队列 / 异步依赖与真机数值对拍，本轮未重新接入外部设备，标 `unknown`。

* **随机数与 lowering 发射**：无张量随机分布器；TileLowering 是契约 trait，未观察到到厂商 shader/ISA 产物的 concrete lowering 链。

## 3. 对照仓 r22 复核

### 3.1 llm·old `/Users/fei/code/llm`



* **训练 / 指标 / 数据**：`crates/train/src/dataset.rs` 有 `Batch`、`Dataset`、`Loader`；`crates/train/src/learner.rs` 有 `Metric`、`MetricPoint`、`MetricsBoard`；`crates/train/src/loss.rs` 覆盖 cross entropy、argmax hits、MSE、BCE、Huber、hinge、log prob、entropy、advantage、policy loss、GRPO、KL / 蒸馏。

* **服务**：`crates/serve/src/http.rs:63-99` 有 `TcpListener::bind`、`serve_once` 和阻塞 `serve` accept 循环；这是 std-only 同步 HTTP 服务端，不是 async 高并发服务。

* **引擎**：`crates/engine/src/` 有 pager、radix、scheduler、queue/local executor 等推理拓扑组件。

* **NN / 后端**：`crates/nn/src/` 公共 struct 42 个；`crates/shard/src/backend.rs` 含 CUDA/Metal/OpenCL/Ascend/MUSA 探测与 codegen/runner  harness，但核心通用后端张量抽象与现代 IR/DSL 覆盖有限。

* **门禁**：check/fmt/clippy/test 全绿，3,122 passed / 0 failed / 21 ignored；工作树 222 项未提交改动。

### 3.2 llm.u `/Users/fei/code/llm.u`



* **训练**：`crates/train/src/` 有 checkpoint、data、distill、grads、learn、loss、offload、optim、pipe、RL、schedule、tokenize、trainer；`Trainer`/`Session`/Adam/SGD/cosine/accumulation/RL rollout 端口较多。

* **设备**：`crates/device/src/backend/` 含 metal、cuda/cublas、intel sycl/opencl、blas/ssm；FFI 符号与 backend open/serve 结构存在。

* **服务边界**：`crates/serve/src/server.rs:3-7` 明确 HTTP 层需要 axum/tokio，当前只提供 `/v1/chat/completions`、`/v1/completions`、`unknown` 的请求路由纯逻辑。

* **门禁**：check/clippy/test 通过，846 passed / 0 failed / 28 ignored；fmt exit 非零；unsafe 词频 668，为四仓最高。

### 3.3 Burn `/Users/fei/code/burn`



* **覆盖广度**：crates 包含 `burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard`、`burn-router`、`burn-rl`、`burn-vision`、`burn-signal`。

* **本轮静态计数**：NN modules 公共 struct 116；NN loss 文件 18；train metric 公共 fn 199；dataset 公共 trait/struct 42；optim 公共 struct/trait 87。

* **后端**：CPU/CUDA/WGPU/ROCm 与 CubeCL 体系存在；本轮未测量外部设备数值一致性与性能。

* **测试缺口**：远程 codegen 测试需要外部 server，当前连接拒绝；WGSL 段 f64 能力未开启。两项均属本轮环境 / 后端能力观测到的失败，不计作框架源码已闭合。

* **依赖规模**：manifest 唯一依赖名 146，optional 引用 136；功能强大但依赖面远大于主仓。

## 4. 24 维评分

### 4.1 评分口径



* 每维 0–10 分：0 缺失；1 仅 trait / 枚举；2 少量 Host 桩或参考函数；3 部分 Host 能力；4 Host 链路局部闭合；5 Host 闭环或条件后端局部激活；6 多类能力 / 部分后端；7 较完整生产雏形；8 成熟多后端 / 生态；9 行业标杆级覆盖；10 不设预留。

* 固定权重合计 100；加权点积 = Σ(权重 × 维度分)。

* `unknown` 不加分：未真机激活、未运行观测的后端能力不因 feature / 目录 / 文档而抬分。

### 4.2 维度分数表



| #  | 维度        | 权重      | 主仓      | old     | u       | Burn    |
| -- | --------- | ------- | ------- | ------- | ------- | ------- |
| 1  | 张量类型      | 3       | 5       | 5       | 5       | 9       |
| 2  | 后端广度      | 7       | 5       | 4       | 5       | 8       |
| 3  | 执行成熟度     | 12      | 5       | 5       | 4       | 8       |
| 4  | 算子覆盖      | 6       | 6       | 6       | 5       | 8       |
| 5  | NN 层      | 4       | 5       | 6       | 5       | 9       |
| 6  | 自动微分      | 2       | 4       | 5       | 4       | 9       |
| 7  | 优化器       | 2       | 5       | 5       | 5       | 8       |
| 8  | 调度训练      | 2       | 5       | 6       | 6       | 8       |
| 9  | 损失        | 2       | 6       | 7       | 5       | 8       |
| 10 | 指标        | 1       | 3       | 5       | 3       | 9       |
| 11 | 数据集       | 1       | 0       | 5       | 4       | 8       |
| 12 | 序列化       | 3       | 8       | 6       | 6       | 9       |
| 13 | 推理服务      | 14      | 1       | 6       | 2       | 5       |
| 14 | 分布式       | 3       | 2       | 3       | 3       | 8       |
| 15 | 量化精度      | 9       | 7       | 5       | 5       | 7       |
| 16 | 随机数       | 3       | 2       | 3       | 4       | 8       |
| 17 | 内核 DSL    | 4       | 4       | 5       | 4       | 8       |
| 18 | 架构        | 4       | 7       | 6       | 6       | 9       |
| 19 | 测试门禁      | 3       | 6       | 7       | 6       | 7       |
| 20 | 生态文档      | 2       | 6       | 6       | 5       | 8       |
| 21 | unsafe    | 4       | 8       | 7       | 4       | 8       |
| 22 | 依赖        | 4       | 8       | 6       | 7       | 6       |
| 23 | 图 IR / 形状 | 3       | 6       | 5       | 5       | 9       |
| 24 | 自研测试框架    | 2       | 8       | 5       | 4       | 5       |
|    | **合计**    | **100** | **494** | **538** | **442** | **752** |

### 4.3 加权贡献对照



| 维度        | 权重      | 主仓贡献    | old 贡献  | u 贡献    | Burn 贡献 |
| --------- | ------- | ------- | ------- | ------- | ------- |
| 张量类型      | 3       | 15      | 15      | 15      | 27      |
| 后端广度      | 7       | 35      | 28      | 35      | 56      |
| 执行成熟度     | 12      | 60      | 60      | 48      | 96      |
| 算子覆盖      | 6       | 36      | 36      | 30      | 48      |
| NN 层      | 4       | 20      | 24      | 20      | 36      |
| 自动微分      | 2       | 8       | 10      | 8       | 18      |
| 优化器       | 2       | 10      | 10      | 10      | 16      |
| 调度训练      | 2       | 10      | 12      | 12      | 16      |
| 损失        | 2       | 12      | 14      | 10      | 16      |
| 指标        | 1       | 3       | 5       | 3       | 9       |
| 数据集       | 1       | 0       | 5       | 4       | 8       |
| 序列化       | 3       | 24      | 18      | 18      | 27      |
| 推理服务      | 14      | 14      | 84      | 28      | 70      |
| 分布式       | 3       | 6       | 9       | 9       | 24      |
| 量化精度      | 9       | 63      | 45      | 45      | 63      |
| 随机数       | 3       | 6       | 9       | 12      | 24      |
| 内核 DSL    | 4       | 16      | 20      | 16      | 32      |
| 架构        | 4       | 28      | 24      | 24      | 36      |
| 测试门禁      | 3       | 18      | 21      | 18      | 21      |
| 生态文档      | 2       | 12      | 12      | 10      | 16      |
| unsafe    | 4       | 32      | 28      | 16      | 32      |
| 依赖        | 4       | 32      | 24      | 28      | 24      |
| 图 IR / 形状 | 3       | 18      | 15      | 15      | 27      |
| 自研测试框架    | 2       | 16      | 10      | 8       | 10      |
| **总计**    | **100** | **494** | **538** | **442** | **752** |

## 5. 分维度裁决依据

### 5.1 主仓相对强项



* **架构与依赖控制（18/22）**：模块边界、TOML 档案、工厂注册表、Trait 端口和配置校验集中；manifest 唯一依赖 16、optional 引用 12，默认零后端。

* **序列化 / 权重格式（12）**：L2m/SafeTensors/GGUF/Torch/Numpy 探测，stream/container/wire/manifest/naming/ledger/merkle/patch/remote range/disk cache 成体系。

* **量化精度（15）**：26 个 DType、12 个注册 codec，覆盖 f16/bf16/fp8/i8 与 Q4/Q5/Q6/Q8/K 族。

* **自研测试框架（24）**：rstest 宏 + testkit gate + bench/iai/prop/fuzz/mutate/e2e 四层编排，TOML 驱动用例口径。

* **unsafe 控制（21）**：93 个 unsafe 词频 / 62,196 行，密度在四仓中较低。

### 5.2 主仓主要扣分点



* **推理服务（13，权重 14）**：无 serve/run/train 命令，无 HTTP/RPC 服务端；远程模块是权重客户端。这是主仓与 old/Burn 差距最大的维度。

* **数据集（11）**：未发现 Dataset/DataLoader/Batcher，训练闭环缺数据入口。

* **分布式（14）**：仅 trait / 枚举 / 算子名，无 concrete communicator、RPC 或多 rank 执行器。

* **随机数（16）**：无张量分布器；只有压缩支持里的 seed 字节序列。

* **后端成熟度（2/3）**：feature 和档案覆盖七栈，但 preview/placeholder 分层明确；本轮未重新接入外部设备，真机 L3–L5 状态 `unknown`。

* **测试门禁（19）**：测试通过但 clippy 有 deny 错误，静态门禁未全绿。

### 5.3 与对照仓的关键差距



| 能力面    | 主仓 r22                   | old r22                    | u r22                   | Burn r22                       |
| ------ | ------------------------ | -------------------------- | ----------------------- | ------------------------------ |
| 训练数据   | 无 Dataset/DataLoader     | Dataset/Loader/Batch       | data pack/shard         | burn-dataset 体系                |
| 服务端    | 仅权重远程客户端                 | std HTTP accept 循环         | 路由纯逻辑                   | communication/remote server 抽象 |
| 指标     | accuracy/top-k           | Metric/Board/accuracy      | 未见独立指标                  | 199 个 metric fn                |
| 自动微分   | 图反向 + 闭包交图               | autograd crate             | 手工 Grad/Grads           | burn-autodiff 成熟               |
| 后端     | 七栈 feature / 档案 / 桥桩     | shard codegen / 探测 harness | metal/cuda/intel FFI    | CPU/CUDA/WGPU/ROCm/CubeCL      |
| DSL/IR | Tile IR + lowering trait | cutile codegen             | kernel/exec/graph crate | CubeCL/IR/fusion/capture       |
| 测试组织   | rstest + testkit TOML    | 标准裸 `#[test]`              | 标准裸 `#[test]`           | 标准测试 + 少量 rstest               |

## 6. 未覆盖范围与最小验证动作



1. **外部设备真机**：本轮没有 SSH 接入 region41/Win/sha1 复跑；主仓七栈、Burn CUDA/WGPU/ROCm 的真机句柄、内核发射、数值对拍和性能均保持 `unknown`。最小动作：在对应设备上跑后端 probe/matmul/ 端到端算子对拍，并把日志回链到 driver 段测试。

2. **服务闭环**：主仓需要补 `serve` 命令、请求模型、HTTP/RPC 编解码、生命周期与并发连接边界；当前不能把 `HttpRemote` 权重客户端算作推理服务。

3. **训练闭环**：需要补 Dataset/DataLoader/Batcher、具体 Model 前向、Tokenizer、层 adjoint 自动入图和损失梯度接图；当前 Trainer 只编排闭包产出的图。

4. **静态门清零**：先修两条 `approx_constant` deny 错误和四条 warning，再重跑 `cargo clippy --workspace --all-targets`。

5. **Burn 集成测试环境**：远程 codegen 段需启动对应服务端；WGSL f64 段需开启 `FLOAT64` 能力或显式限定测试精度，之后才能判断全工作区测试是否稳定。

## 7. 附：本轮日志与路径



* 主仓：`/tmp/r22-main-check.log`、`/tmp/r22-main-fmt.log`、`/tmp/r22-main-clippy.log`、`/tmp/r22-main-test.log`、`/tmp/r22-main-backends-check.log`、`/tmp/r22-main-backends-test.log`

* old：`/tmp/r22-old-check.log`、`/tmp/r22-old-fmt.log`、`/tmp/r22-old-clippy.log`、`/tmp/r22-old-test.log`

* u：`/tmp/r22-u-check.log`、`/tmp/r22-u-fmt.log`、`/tmp/r22-u-clippy.log`、`/tmp/r22-u-test.log`

* Burn：`/tmp/r22-burn-check.log`、`/tmp/r22-burn-fmt.log`、`/tmp/r22-burn-clippy.log`、`/tmp/r22-burn-test.log`、`/tmp/r22-burn-test-exclude-burn.log`