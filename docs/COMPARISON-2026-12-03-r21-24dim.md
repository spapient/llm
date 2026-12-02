# 四仓源码级 r21 重评：`/Users/fei/Documents/llm` 主仓与 `llm·old` / `llm.u` / Burn 对照（2026-12-03）

> **基线声明**
>
> ：本报告只以 2026-12-03 当前磁盘快照重新取证、源码扫描和门禁复跑；
>
> **不沿用 r11–r20 分数**
>
> 。源码定义、Cargo feature、TOML 档案、目录名、测试桩、注释计划、未提交改动分别裁决。feature 门控、目录存在、测试装配和文档计划不计作生产后端激活；未在本机构建 / 运行的后端能力标 
>
> `unknown`
>
> ，不外推为真机可用、数值正确或性能达标。
> **证据等级**
> `confirmed`
>
> ：本轮源码、配置或运行日志直接表达且路径 / 符号可回链。
> `inferred`
>
> ：由多个已确认结构推出，但缺少运行时观测或生产装配闭环。
> `unknown`
>
> ：本轮未复跑、缺少设备 / 库 / 链路证据，或证据停在契约 / 桩位。

## 0. 结论先行



| 仓库                                      | HEAD       | 等权和 /24 | 等权均值  | 加权点积 /100 | 加权均值     | r21 定位                                                                                                                                                                                                                                           |
| --------------------------------------- | ---------- | ------- | ----- | --------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| llm・new / 主仓 `/Users/fei/Documents/llm` | `f1c0845`  | 117     | 4.875 | **513**   | **5.13** | 单 crate 分层、TOML 档案、Trait 契约、Host 参考注册表、惰性权重、五格式适配、Merkle/ledger/manifest/patch 与自实现无损压缩成体系；推理主链已形成请求→调度→KV→forward→采样→解码→EOS / 回收的内部闭环。当前工作树存在未提交的惰性归档增强，但 check/clippy/test/ 七特征门在编译阶段中止，格式门未过；真实模型、具体 Tokenizer、外部服务、训练业务链、常驻设备队列和厂商内核回读仍是主要赤字 |
| llm·old `/Users/fei/code/llm`           | `d7fe181f` | 152     | 6.333 | **627**   | **6.27** | 旧厚栈训练、自动微分、优化器、损失、指标、数据集、std-only HTTP 服务、NN / 算子 / 分词器 / 拓扑端口更完整；本轮 check/fmt/clippy/test 全绿；真机设备、跨后端一致性和性能未在本报告测量                                                                                                                              |
| llm.u `/Users/fei/code/llm.u`           | `cf4e8fe`  | 132     | 5.500 | **547**   | **5.47** | 多后端目录、训练 / 执行 / 服务 / RL / 检查点端口较多，Host 与 FFI 混合；check/test/clippy 通过但格式门未过，HTTP 仅路由纯逻辑，真机激活、常驻设备链路和服务运行成熟度证据有限                                                                                                                                   |
| Burn `/Users/fei/code/burn`             | `c81a904`  | 209     | 8.708 | **851**   | **8.51** | 通用框架覆盖最宽：NN、训练、优化、损失、指标、数据集、后端、IR、通信、Store、Remote 均成体系；本轮 check/fmt/clippy 绿，但全工作区测试在两个集成 / 后端测试段中止，观测到 7 个远程服务连接失败与 2 个 WGSL f64 能力失败；其余后端真机状态保持 `unknown`                                                                                      |

**一句话排序**：在静态架构收敛、依赖瘦身、权重格式 / 完整性 / 压缩与测试组织方向上，主仓设计边界最清晰；工程成熟度、训练闭环、模型层广度和生态覆盖上 Burn 显著领先；旧厚栈仓在已落地训练 / 推理 / 拓扑链路上仍高于主仓；llm.u 的端口广度与运行成熟度之间仍有明显落差。

### 0.1 r21 相对 r20 的关键变化



* 主仓 HEAD `f1c0845`；工作树含 7 项已跟踪改动（`ledger.tsv`、权重格式计划文档、`container.rs`、`mod.rs`、`stream.rs`、`wire.rs`、`zip.rs`）与本报告未跟踪文件；核心口径 135 个 `.rs`、46,258 行、`.rs` 内 unsafe 词频 91（含 README 为 94）、裸 `#[test]` 文本 6、全仓 `rstest!(` 入口 866、Markdown 72（含本报告）。

* **当前工作树门禁未闭合**：`cargo check --workspace --all-targets` 在 `src/std/zip.rs:89` 报 E0308（`total: usize` 与 `u16::MAX` 比较类型不匹配）；clippy 与默认 / 七特征测试均在同一编译阶段中止；`cargo fmt --all --check` 报 `zip.rs` 两处格式差异。06:13 的旧日志先于当前未提交惰性归档改动，不能作为当前工作树门禁通过证据。

* 主仓引擎已形成内部闭环：`Engine::submit` 接请求、`step()` 遍历 prefill/decode、取整段 token、调 `Model::forward` 得 logits、采样、解码、判 EOS/finished 并回收 KV；但 `Model` 与 `Tokenizer` 仍是 trait 端口，仓库内只有测试 stub。

* 主仓权重 / 格式侧明显加厚：惰性存储与文件按需读入、L2m/SafeTensors/GGUF/Torch/Numpy 探测读写、flat stream 与容器归档区间索引、patch diff/apply/encode/decode、分片 manifest 拆分合并、ledger 漂移校验、Merkle 名绑定证明、受限 Torch pickle 栈机、Numpy 容器、rANS 与块级并行无损压缩。

* old 与 llm.u 本轮重新复跑门禁：old **3,122 passed / 0 failed / 21 ignored**；u **846 passed / 0 failed / 28 ignored**，格式门仍 exit 非零。

* Burn 本轮复跑 check/fmt/clippy 均 exit 0；`cargo test --workspace` 在根 crate 远程 codegen 测试段中止，观测 **7 passed / 7 failed**，失败原因为远程服务连接被拒；`--exclude burn` 复跑在 `burn-backend-tests` autodiff 段中止，聚合观测 **799 passed / 2 failed / 2 ignored**，失败原因为 WGSL f64 能力校验失败。两段之后的 crate / 测试未继续跑完，不能宣称全工作区测试通过。

## 1. 身份卡、规模基线与门禁

### 1.1 本轮源码度量

计数口径：剔除 `target/`；`.rs` 文件、源码行、`rstest!` / `#[rstest]`、裸 `#[test]` 文本、`unsafe` 词频、Markdown 与 CI workflow 均由脚本扫描。主仓测试入口是自研 `rstest!` 宏，宏内部展开为标准 `#[test]`；文本计数不等同业务裸测试。



| 仓库      | dirty                | manifest         | `.rs`                     | 源码行                              | 自研 rstest 入口 | 裸 `#[test]` 文本 | unsafe 词频                | markdown | CI workflow |
| ------- | -------------------- | ---------------- | ------------------------- | -------------------------------- | ------------ | -------------- | ------------------------ | -------- | ----------- |
| llm·new | 7 tracked + 1 report | 5 核心 + 57 vendor | 135 核心（含 vendor 全量 2,785） | 46,258 核心（含 vendor 全量 1,172,009） | 866          | 6（`src` 口径）    | 91（`.rs`）/94（含 README 3） | 72       | 1           |
| llm·old | 222                  | 23               | 583                       | 165,187                          | 0            | 468            | 171                      | 118      | 3           |
| llm.u   | 174                  | 15               | 349                       | 104,789                          | 0            | 1,128          | 558                      | 59       | 1           |
| Burn    | 0                    | 66               | 1,989                     | 490,589                          | 107          | 6,758          | 263                      | 135      | 9           |

主仓 `vendor/` 是离线依赖副本：57 个 vendored `Cargo.toml`、2,650 个 vendored `.rs`、约 1,125,751 行；这些依赖源码不计入主仓自研工程规模。

### 1.2 门禁实测

#### 主仓 `/Users/fei/Documents/llm`



| 门      | 命令                                                  | r21 当前工作树结果                                                                |
| ------ | --------------------------------------------------- | -------------------------------------------------------------------------- |
| 工作区编译  | `cargo check --workspace --all-targets`             | **exit 101**；`src/std/zip.rs:89` E0308：`total: usize` 与 `u16::MAX` 比较类型不匹配 |
| Clippy | `cargo clippy --workspace --all-targets`            | **exit 101**；同一编译错误中止，未产出 lint 汇总                                          |
| 格式     | `cargo fmt --all --check`                           | **exit 非零**；`src/std/zip.rs:148`、`:186` 两处函数签名 / 返回值格式差异                   |
| 工作区测试  | `cargo test --workspace`                            | **exit 101**；编译阶段中止，本轮未观测到聚合 passed/failed/ignored                         |
| 七特征编译  | `cargo check --features backends-all --all-targets` | **exit 101**；同一编译错误中止                                                      |
| 七特征测试  | `cargo test --features backends-all`                | **exit 101**；编译阶段中止，未观测到聚合测试计数                                             |

当前工作树日志：`/tmp/r21-main-current-check.log`、`/tmp/r21-main-current-clippy.log`、`/tmp/r21-main-current-fmt.log`、`/tmp/r21-main-current-test.log`、`/tmp/r21-main-current-backends-check.log`、`/tmp/r21-main-current-backends-test.log`。06:13 的 `/tmp/r21-main-*.log` 先于当前未提交的惰性归档改动，只作为历史过程记录，不作为当前工作树门禁通过证据。

#### llm·old `/Users/fei/code/llm`



| 门      | 命令                                       | r21 结果                                   |
| ------ | ---------------------------------------- | ---------------------------------------- |
| 编译     | `cargo check --workspace --all-targets`  | exit 0                                   |
| 格式     | `cargo fmt --all --check`                | exit 0                                   |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0                                   |
| 测试     | `cargo test --workspace`                 | **3,122 passed / 0 failed / 21 ignored** |

运行日志：`/tmp/r21-old-check.log`、`/tmp/r21-old-fmt.log`、`/tmp/r21-old-clippy.log`、`/tmp/r21-old-test.log`。工作树 222 项未提交改动，本报告只按当前工作树取证。

#### llm.u `/Users/fei/code/llm.u`



| 门      | 命令                                       | r21 结果                                                                                                                              |
| ------ | ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 编译     | `cargo check --workspace --all-targets`  | exit 0                                                                                                                              |
| 格式     | `cargo fmt --all --check`                | **exit 非零**；差异位于 `crates/benches/src/benchocl.rs:330`、`:365`、`crates/benches/src/ocl.rs:114`、`crates/device/src/backend/ffi.rs:317` |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0                                                                                                                              |
| 测试     | `cargo test --workspace`                 | **846 passed / 0 failed / 28 ignored**                                                                                              |

运行日志：`/tmp/r21-u-check.log`、`/tmp/r21-u-fmt.log`、`/tmp/r21-u-clippy.log`、`/tmp/r21-u-test.log`。工作树 174 项未提交改动。

#### Burn `/Users/fei/code/burn`



| 门            | 命令                                       | r21 结果                                                                                                                  |
| ------------ | ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| 工作区编译        | `cargo check --workspace --all-targets`  | **exit 0**                                                                                                              |
| 格式           | `cargo fmt --all --check`                | **exit 0**                                                                                                              |
| Clippy       | `cargo clippy --workspace --all-targets` | **exit 0**                                                                                                              |
| 全工作区测试       | `cargo test --workspace`                 | **exit 101**；在 `backend_extension_remote_codegen` 段中止，观测 7 passed / 7 failed；7 个失败均为远程服务连接被拒                            |
| 排除根 crate 测试 | `cargo test --workspace --exclude burn`  | **exit 101**；在 `burn-backend-tests --test autodiff` 段中止，观测 799 passed / 2 failed / 2 ignored；2 个失败为 WGSL `FLOAT64` 能力校验 |

运行日志：`/tmp/r21-burn-check.log`、`/tmp/r21-burn-fmt.log`、`/tmp/r21-burn-clippy.log`、`/tmp/r21-burn-test.log`、`/tmp/r21-burn-test-exclude-burn.log`。全工作区其余 crate、CPU/CUDA/WGPU/ROCm/Metal/CubeCL 真机初始化、内核执行与跨后端一致性未在本轮完成观测。

## 2. 后端激活分层裁决



| 层级           | 裁决口径                                       |
| ------------ | ------------------------------------------ |
| L1 编译接入      | Cargo feature /workspace 依赖可被编译；只证明源码分支可达。 |
| L2 档案 / 桥源码  | TOML 档案、FFI 类型、工厂、内核映射和桥实现静态在位。            |
| L3 本机上下文     | 测试或探针在本机建立到设备 / 库的句柄；仅证明该环境可枚举或加载。         |
| L4 内核回读      | 厂商内核实际执行并把输出回传 Host 对拍通过。                  |
| L5 常驻设备 / 队列 | 设备常驻张量、命令队列生命周期、异步依赖、跨后端内存语义和一致性 / 性能证据。   |

### 2.1 主仓后端现状



* `confirmed`：native/reference 参考路径与 Dispatcher 静态存在；Dispatcher 设计为按精确键 + 族回退登记内核；`cuda`、`metal`、`opencl`、`sycl`、`vulkan`、`rocm`、`musa` 七个主栈 feature 在 `Cargo.toml:49-64` 声明，`backends-all` 为聚合轴；但当前工作树被 `zip.rs:89` 编译错误阻断，本轮不能复跑 feature 编译或后端用例。

* `confirmed`：`.cargo/device/framework.toml` 中 native 为 `reference`；cuda/musa/metal/metal-mps/opencl/vulkan 为 `preview`；cuda-cudnn/cuda-nccl/metal-mpsgraph/sycl/rocm 为 `placeholder`。

* `confirmed`：`cuda_factory`、`metal_factory`、`musa_factory`、`opencl_factory`、`sycl_factory`、`vulkan_factory` 静态导出；ROCm 只有 HIP 驱动探测 / 端口档案，未导出 L4 工厂。

* `conditional`：06:13 历史日志观测到 Metal 探针 / 句柄 / 固件与 OpenCL 库加载 / 探针 / 句柄 / 固件 / SGEMM/HGEMM 对拍通过；当前工作树因 `zip.rs:89` 编译错误无法重跑这些后端用例，因此上述后端观测不能在当前快照上复核为仍成立。CUDA、MUSA、SYCL、Vulkan 的矩阵乘 / 装配测试以 `context().is_none() → return` 或 `bridge_gpu() → return` 提前返回；历史日志中的 `ok` 不能证明这些栈在当前 macOS 环境建立了设备上下文或执行了厂商内核。

* `unknown`：除历史已观测的 Metal/OpenCL 路径外，其余栈的 L4 回读、L5 常驻设备队列、异步同步、数值边界和性能均未测量；当前工作树修复编译阻断后需重新复跑。

* `confirmed`：基础 `metal` 与 `metal-mps` 是两个子能力档；MPS 工厂受 `metal-mps` 约束，不能把基础 Metal 编译等同于 MPS 内核激活。

### 2.2 对照仓后端现状



* `llm·old`：`crates/prof/src` 下存在 CPU、Intel OpenCL/CL 源码、Metal `.metal`、NVIDIA CUDA `.cu`、MUSA `.cu`、Ascend C++ 端口；本轮未在 macOS 对这些 GPU 栈做真机句柄、内核回读或常驻队列测量。

* `llm.u`：`crates/device/src/backend` 下存在 CUDA、Metal、Intel OpenCL/SYCL、BLAS、MUSA、ROCm ops、NPU 与 FFI 封装；真机句柄、内核回读和常驻设备语义保持 `unknown`。

* `Burn`：源码覆盖 CPU/Flex、CUDA、WGPU（Vulkan/Metal/DX12/OpenGL/WebGPU 入口）、ROCm、CubeCL；本轮只完成 check/fmt/clippy 与两段中止的测试观测，后端 runtime 初始化、设备枚举、内核执行、跨后端一致性和性能基准保持 `unknown`。

## 3. 固定 24 维评分

### 3.1 权重

固定权重向量：`[3,7,12,6,4,2,2,2,2,1,1,3,14,3,9,3,4,4,3,2,4,4,3,2]`，合计 **100**。

### 3.2 评分矩阵（1–10）



| #  | 维度        | 权重      | 主仓      | old     | u       | Burn    |
| -- | --------- | ------- | ------- | ------- | ------- | ------- |
| 1  | 张量类型      | 3       | 7       | 8       | 7       | 10      |
| 2  | 后端广度      | 7       | 5       | 5       | 6       | 9       |
| 3  | 执行成熟度     | 12      | 5       | 5       | 6       | 9       |
| 4  | 算子覆盖      | 6       | 5       | 7       | 7       | 10      |
| 5  | NN 层      | 4       | 5       | 7       | 7       | 10      |
| 6  | 自动微分      | 2       | 5       | 7       | 7       | 10      |
| 7  | 优化器       | 2       | 5       | 7       | 7       | 9       |
| 8  | 调度训练      | 2       | 3       | 8       | 7       | 10      |
| 9  | 损失        | 2       | 1       | 8       | 6       | 8       |
| 10 | 指标        | 1       | 1       | 5       | 3       | 10      |
| 11 | 数据集       | 1       | 1       | 6       | 3       | 10      |
| 12 | 序列化       | 3       | 8       | 7       | 6       | 9       |
| 13 | 推理服务      | 14      | 4       | 7       | 3       | 7       |
| 14 | 分布式       | 3       | 2       | 5       | 3       | 8       |
| 15 | 量化精度      | 9       | 6       | 6       | 6       | 8       |
| 16 | 随机数       | 3       | 4       | 5       | 5       | 8       |
| 17 | 内核 DSL    | 4       | 4       | 6       | 6       | 9       |
| 18 | 架构        | 4       | 8       | 7       | 7       | 10      |
| 19 | 测试门禁      | 3       | 2       | 8       | 6       | 6       |
| 20 | 生态文档      | 2       | 5       | 6       | 5       | 9       |
| 21 | unsafe    | 4       | 7       | 6       | 4       | 8       |
| 22 | 依赖        | 4       | 9       | 7       | 6       | 7       |
| 23 | 图 IR / 形状 | 3       | 7       | 6       | 6       | 9       |
| 24 | 自研测试框架    | 2       | 8       | 3       | 3       | 6       |
|    | **加权总分**  | **100** | **513** | **627** | **547** | **851** |

### 3.3 加权明细



| #  | 维度        | 权重      | 主仓      | old     | u       | Burn    |
| -- | --------- | ------- | ------- | ------- | ------- | ------- |
| 1  | 张量类型      | 3       | 21      | 24      | 21      | 30      |
| 2  | 后端广度      | 7       | 35      | 35      | 42      | 63      |
| 3  | 执行成熟度     | 12      | 60      | 60      | 72      | 108     |
| 4  | 算子覆盖      | 6       | 30      | 42      | 42      | 60      |
| 5  | NN 层      | 4       | 20      | 28      | 28      | 40      |
| 6  | 自动微分      | 2       | 10      | 14      | 14      | 20      |
| 7  | 优化器       | 2       | 10      | 14      | 14      | 18      |
| 8  | 调度训练      | 2       | 6       | 16      | 14      | 20      |
| 9  | 损失        | 2       | 2       | 16      | 12      | 16      |
| 10 | 指标        | 1       | 1       | 5       | 3       | 10      |
| 11 | 数据集       | 1       | 1       | 6       | 3       | 10      |
| 12 | 序列化       | 3       | 24      | 21      | 18      | 27      |
| 13 | 推理服务      | 14      | 56      | 98      | 42      | 98      |
| 14 | 分布式       | 3       | 6       | 15      | 9       | 24      |
| 15 | 量化精度      | 9       | 54      | 54      | 54      | 72      |
| 16 | 随机数       | 3       | 12      | 15      | 15      | 24      |
| 17 | 内核 DSL    | 4       | 16      | 24      | 24      | 36      |
| 18 | 架构        | 4       | 32      | 28      | 28      | 40      |
| 19 | 测试门禁      | 3       | 6       | 24      | 18      | 18      |
| 20 | 生态文档      | 2       | 10      | 12      | 10      | 18      |
| 21 | unsafe    | 4       | 28      | 24      | 16      | 32      |
| 22 | 依赖        | 4       | 36      | 28      | 24      | 28      |
| 23 | 图 IR / 形状 | 3       | 21      | 18      | 18      | 27      |
| 24 | 自研测试框架    | 2       | 16      | 6       | 6       | 12      |
|    | **合计**    | **100** | **513** | **627** | **547** | **851** |

## 4. 分仓强项、赤字与证据锚点

### 4.1 主仓 llm・new

#### 已确认强项



* **张量 / 存储 / 形状层骨架完整**：`src/tensor.rs:203` `BackendTensorLike`、`:218` `Backend` 关联 `Buffer`/`Tensor`、`:255` `TypedTensor<R,E>`、`:290` `BackendTensor<B>`；`TensorView` 持有 `Arc<Storage>`、`Shape`、`Strides`、`MemoryLayout`、`DType`、`DeviceId`、`elem_offset`，构造期校验 stride、numel 与存储容量，支持 view/slice/transpose。`src/storage.rs` 提供 `MemoryBlock`、`LazySource`、`LazyOwned`、`LazyFile`、Unix `MmapBlock`。

* **推理主链已形成内部闭环**：`src/engine/mod.rs:136` `submit` 编码请求并入调度器；`:146` `step()` 调度 prefill/decode、分配 KV、收集整段序列、调用 `model.forward(&ids, vocab)`、`sampler.sample`、`tokenizer.decode`、判定 EOS/finished 并回收 KV；`EngineOutput` 携带 request id、token、text、finished。

* **调度与分页 KV 结构在位**：`src/engine/request.rs:8` 请求状态含 Waiting/Running/WaitingForMem/Finished/Aborted，后两者迁移与抢占逻辑标注 P2；`src/engine/paged_kv.rs` 有块表、空闲队列、引用计数、alloc、fork 共享、free、slot\_map/table；CoW 写时复制留 P2。

* **中立契约与注册表解耦**：`src/api/contract.rs` `Port`；`src/api/operator.rs` `ExecutionContext/OpKey/Operator/Kernel/ExecutableKernel`；`src/api/dispatch.rs` `KernelSelector/KernelRunner/KernelRegistry`；`src/api/communicator.rs` `CollectiveCommunicator/P2PCommunicator/Communicator`。

* **算子档案与 Host oracle 在位**：`src/prof/operator.rs` `OpKind` 计数 25，覆盖 Matmul、Gemv、逐元素、归一化、激活、Attention、RoPE、Embedding、Gate、RouteTopK、Quantize/Dequantize、AllReduce/AllGather/ReduceScatter/Broadcast；`src/reference.rs` 当前注册 16 个 Host 参考内核。

* **权重格式、完整性与压缩是本轮最厚增量**：`src/weight/mod.rs` `FormatKind = L2m/SafeTensors/Gguf/Torch/Numpy`，`Tier = Native/ImportReady/Reserved`，`CodecCategory = Flat/Archive`；`src/format/mod.rs` 有 detect/read/read\_as/read\_file/write/write\_file 与 `read_lazy_file`；`src/format/container.rs` 把 Torch/Numpy 容器适配到 `RangeSource` 区间读源，`src/std/zip.rs` 提供 `ArchiveIndex`/ 中央目录 / EOCD / 本地头区间解析；`src/format/stream.rs` 含 SafeTensors、GGUF、manifest 流与 flat 惰性索引；`patch.rs`、`ledger.rs`、`merkle.rs`、`manifest.rs` 覆盖 patch 编解码、漂移校验、名绑定证明与分片合并；`src/compress/` 含 wire/rANS/parallel/plane/frame，rANS 256 符号、8 lane 状态链、块级独立流并发与全零 / 单块 / 块级择优。

* **NN / 训练基础契约**：`src/nn/layer.rs` 有 `Layer`、`LayerFactory`、`LayerRegistry`，`LayerCore<B,E>` 是预留后端单态轨；内置 Linear、Embedding、RmsNorm、LayerNorm、Softmax、Gelu、GatedMlp、Sequential、Residual、Custom。`src/train/autodiff.rs` 有 `GradEdge/GradNode/GradGraph`、record/leaf/root/backward；`src/train/optimizer.rs` 有 Optimizer trait、SGD（动量 / 阻尼 / 权重衰减 / Nesterov）、AdamW、快照状态；`src/train/checkpoint.rs` 有 Checkpoint 与 CheckpointIo 契约。

* **图 IR 与 Tile DSL 有明确良构收口**：`src/graph.rs` `Graph/Node/Edge/Pass/NodeVisitor/VisitorPass/VMExecutor`；`src/tile/dsl.rs` `TileStmt/TileKernel/CompiledKernel/TileLowering`，校验符号缓冲、循环区间、流水级数与算子源非空。

* **测试组织是主仓静态工程亮点**：`src/test.rs` 自研 `rstest!`；`.cargo/testkit/test.toml` 41 条 `[[cases]]`；testkit 分层含 gate、baseline、unit、cases、measure、rng、prop、shrink、corpus、fuzz、e2e、bench、iai、cov、mutate、verify；`fuzz/fuzz_targets/` 9 个目标。

* **依赖面极瘦**：根生产依赖仅 `toml 1.2`、`sha2 0.11`；`cudarc 0.19.10`、`libloading 0.9.1` 与 Apple objc2/block2 族均为 optional feature。

#### 关键赤字



* **当前工作树 P0 门禁未闭合**：`src/std/zip.rs:89` 的 `total == u16::MAX` 是 `usize` 与 `u16` 直接比较，check/clippy/test/ 七特征编译均中止；`cargo fmt` 指出同一文件函数签名与返回元组格式未整理。静态阅读还发现 `src/format/mod.rs:402` 的容器族惰性拒绝用例与 `src/format/container.rs:80`、`:197` 已落地的 Torch/Numpy `read_lazy` 覆盖契约相冲突，编译通过后该负向用例需要改为归档惰性 roundtrip 或明确新的边界契约。

* **真实模型与分词器仍未落地**：`src/engine/model.rs:11` `Model` trait 只要求 `forward(&self, ids: &[u32], vocab_size: usize) -> Result<TensorView>`；`src/engine/tokenizer.rs:5` 只有 encode/decode/vocab\_size/eos\_token trait；仓库内未见生产 BPE / 词表加载，引擎闭环依赖测试 stub 模型 / 分词器。

* **外部服务未接线**：`src/cli/cmd.rs:21-41` 命令为 Version/Devices/Profile/Operators/Frameworks/Drivers/Firmwares/Kernels/Compress；未发现 `run/serve/train` 命令、HTTP/RPC 服务端或常驻请求队列。

* **训练业务链缺口**：源码范围内未发现生产 Loss、Metric、Dataset/DataLoader/Batcher；Tokenizer 是契约；Autodiff 只覆盖有限 adjoint 族；Optimizer 分组、状态持久化与分布式状态分片未落地；`CheckpointIo` 的内存实现在测试模块内，未见生产文件落盘提供器。

* **后端仍是 Host 切片桥为主**：现有桥输入输出以 Host f32/f16 切片经统一 C ABI 调用并回到 Host `Storage`；不等同设备常驻张量、命令队列生命周期、异步依赖和跨后端内存语义。

* **IR/DSL 未接到厂商发射**：Tile lowering trait 和 `CompiledKernel` 在位，但未看到 CUDA/Metal/OpenCL/Vulkan/SYCL 的厂商 lowering、SPIR-V/MSL/Cubin/PTX 产物注册和真实内核发射闭环。

* **打包量化运行边界有限**：12 个量化 codec 已注册块布局与部分 dequant/quant 路径，但部分 K-quant 打包函数指针为 `None`；设备量化内核、校准流程、量化模型反量化路径与精度边界验证有限。

### 4.2 llm·old

#### 已确认强项



* **模型与训练栈最厚**：`crates/nn/src` 含 attention、conv、deconv、recurrent、pool、rope、embed、norm、softmax、activation、gemm/gemv、reduce/unary 等 37 个源文件；`crates/train/src` 含 backprop、checkpoint、dataset、loss、optimizer、rng、session、learner、pool、distill/RL 相关模块。

* **损失 / 指标 / 数据集闭环多于主仓**：`crates/train/src/loss.rs:134` 起有 cross entropy、argmax hits、MSE、BCE、Huber、hinge、log prob、entropy、advantage、policy loss、GRPO、KL / 蒸馏；`crates/train/src/dataset.rs:156` `Batch`、`:196` `Dataset` trait、`:218` `Loader`；`crates/train/src/learner.rs:95` `Metric` 枚举、`:362` `MetricPoint`、`:427` `MetricsBoard`。

* **服务端口真实到 TCP 监听**：`crates/serve/src/http.rs:63` `TcpListener::bind`，`:86` `serve_once`，`:96` `serve` 阻塞 accept 循环；另有 endpoint、frame、model、speculate、decode attention kernels。

* **并行拓扑 / 分片计划在位**：`crates/shard/src/topology.rs` 定义 DP/TP/PP 三维拓扑、rank 编码与通信组；`placement.rs` 做层归属和权重分片形状 / 范围；tiling 拒绝不可整除分片。

* **门禁成熟**：本轮 check、fmt、clippy、test 全绿，3,122 条测试通过。

#### 主要保留项



* 本轮未测量 CUDA/Metal/OpenCL/MUSA/Ascend 的真机句柄、内核回读、常驻设备队列和性能；拓扑 / 分片计划不等于真实进程通信闭环。

* 468 个裸 `#[test]`，未采用主仓式 TOML 档案测试框架；工程结构偏厚，单仓职责边界不如主仓收敛。

* 工作树 222 项未提交改动，本报告只按当前工作树取证，不把未提交状态当作已发布能力。

### 4.3 llm.u

#### 已确认强项



* **多后端目录与 FFI 面宽**：`crates/device/src/backend` 含 cuda/cublas/teach、metal/rt、intel/opencl、intel/sycl、blas/musa/rocm\_ops、npu、serving、ffi；`crates/exec`、`crates/kernel`、`crates/graph`、`crates/engine`、`crates/serve`、`crates/train` 分层明确。

* **训练 / 优化 / 检查点 / 卸载在位**：`crates/train/src/optim.rs` 有 SGD 与 Adam；`trainer.rs` 有 Session、Adam 状态、梯度累积、学习率 / 裁剪 / 同步；`checkpoint.rs` 有 save/restore/write/read；`offload.rs` 描述设备常驻权重、设备 Adam、半精度缓存刷新和 fp8 观测。

* **服务 facade / 契约较多**：`facade.rs` 有 submit/poll/cancel；`openai.rs` 有 ChatRequest/Message/ChatResponse；`health.rs`、`token.rs`、`detokenize.rs`、`assemble.rs`、`ensemble.rs`、`router.rs` 在位。

* **Graph / 执行 / RL 端口**：`crates/graph/src` 有 contract、ir、lower、fuse、sheet、reference；`rl.rs` 有 rollout、importance ratio、objective、GAE、REINFORCE/GRPO baseline。

#### 主要保留项



* `crates/serve/src/server.rs:3-7` 明确 HTTP 层需要 axum/tokio，当前只提供请求路由纯逻辑；服务运行时闭环不能按生产 HTTP 服务裁决。

* 未发现通用 Dataset trait/DataLoader；`data.rs` 只有 pack/shard 工具；指标模块很少。

* Autograd 是模型特定 `Grads`/`back.rs` 路径，不是通用张量计算图反传框架。

* 格式门未过；558 处 `unsafe` 词频和 FFI 混合边界需要更细的内存安全审计；真机后端激活、数值一致性和性能为 `unknown`。

### 4.4 Burn

#### 已确认强项



* **框架生态覆盖最宽**：源码包含 `burn-tensor`、`burn-autodiff`、`burn-nn`、`burn-optim`、`burn-train`、`burn-dataset`、`burn-communication`、`burn-store`、`burn-cpu`、`burn-cuda`、`burn-wgpu`、`burn-rocm`、`burn-cubecl`、`burn-ir`、`burn-remote`、`burn-shard`、`burn-router`、`burn-rl`、`burn-vision`、`burn-signal` 等体系化 crate。

* **NN / 损失 / 指标 / 数据集 / 优化器成体系**：`burn-nn/src/modules` 23 个模块目录 / 文件，覆盖 Linear、Embedding、Conv、Pool、Norm、RNN/LSTM/GRU、Attention、RoPE、Dropout、Transformer；`burn-nn/src/loss` 19 个损失文件；`burn-train/src/metric` 34 个指标文件；`burn-dataset/src` 31 个 Rust 源文件；`burn-optim/src/optim` 21 个优化器源文件。

* **优化器族宽**：SGD、Momentum、Adam、AdamW、AdaGrad、AdaFactor、LAMB、Lion、Muon、RMSProp、LBFGS、Adan 等源文件在位；另有梯度裁剪、学习率调度、梯度累积与并行训练封装。

* **后端与 DSL 抽象成熟**：`burn-cubecl` 作为统一 CubeCL 后端，CPU/CUDA/WGPU/ROCm 类型共享同一后端类型；`burn-wgpu` 文档列出 Vulkan/Metal/DX12/OpenGL/WebGPU；`burn-ir` 与 CubeCL 提供内核 / IR 层。

* **Remote / 通信有客户端 / 服务端 / Transport 结构**：`burn-remote`、`burn-communication` 提供通道、会话、任务、传输与鉴权结构；`examples/server` 使用 `RemoteServer::serve` 承载远程后端示例。

* **测试与文档体量厚**：66 个 manifest、1,989 个 `.rs`、135 个 Markdown、9 个 CI workflow；107 个 rstest 属性入口与 6,758 个裸测试文本。

#### 主要保留项



* 本轮全工作区测试未跑完：根 crate 7 个远程 codegen 测试因服务连接被拒失败；排除根 crate 后 2 个 autodiff cast 测试因 WGSL 不支持 f64 编译失败；之后的测试段未继续执行。

* CUDA/WGPU/ROCm/Metal/CubeCL/Flex/CPU 真机初始化、内核执行、跨后端一致性、自动化调优和性能基准均为 `unknown`。

* 评分按源码体系、已复跑 check/fmt/clippy 与部分测试观测定档，不把仓库内测试 / 示例装配推断为本机生产后端激活。

## 5. 逐维裁决说明

### 5.1 主仓逐维



| #  | 维度        | 分数 | 裁决                                                                                                                                                                                              |
| -- | --------- | -- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1  | 张量类型      | 7  | `TensorView`/`TypedTensor`/`BackendTensor`/Storage/Shape/Strides/Layout/DType/DeviceId 静态完整；`Backend` 关联 Buffer/Tensor 已留单态轨，但生产设备常驻张量对象与跨后端内存语义未成型。                                            |
| 2  | 后端广度      | 5  | 七主栈 feature + 档案 / 工厂 / 桥源码在位；本机仅观测到 Metal/OpenCL 较明确路径，其余栈 L3/L4 多为提前返回或 unknown，ROCm 无 L4 工厂。                                                                                                 |
| 3  | 执行成熟度     | 5  | Dispatcher、VM Executable、参考内核、Host 桥与引擎 submit/step 主链在位；但 Model/Tokenizer 为 stub，采样只读 Host f32/f64 logits，无异步队列、常驻设备和生产模型前向闭环。                                                                 |
| 4  | 算子覆盖      | 5  | OpKind 枚举宽，但 Host 参考内核落地 16 个；Attention、RoPE、TopK、Quantize/Dequantize、集合通信未见对应参考内核装配。                                                                                                           |
| 5  | NN 层      | 5  | 基础线性 / 嵌入 / 归一化 / 激活 / 门控 / 序列 / 残差在位；缺 Conv、RNN/LSTM/GRU、复杂注意力和完整模型组合层。                                                                                                                        |
| 6  | 自动微分      | 5  | GradGraph 记录边 / 叶子 / 根 / 反传和梯度累加；反传规则只覆盖有限 adjoint 族，非通用张量图反传。                                                                                                                                  |
| 7  | 优化器       | 5  | SGD（动量 / 阻尼 / 衰减 / Nesterov）与 AdamW 在位；参数分组、状态持久化、分布式状态分片未落地。                                                                                                                                   |
| 8  | 调度训练      | 3  | 调度器有 FCFS/Priority/CacheAwareLongestPrefix、KV 分配回收；但无 epoch 训练循环、loss/metric/dataset 链路，引擎不接生产训练样本。                                                                                             |
| 9  | 损失        | 1  | 源码内未发现独立损失算子或损失层；autodiff 注释提到根 loss，不是已实现损失计算。                                                                                                                                                 |
| 10 | 指标        | 1  | 未发现训练指标体系；`weight::Metrics` 是权重体积 / 无损 / 压缩比统计，不是分类 / 回归 / 序列指标。                                                                                                                                |
| 11 | 数据集       | 1  | 未发现 Dataset/DataLoader/Batcher；训练输入链路未接数据源。                                                                                                                                                     |
| 12 | 序列化       | 8  | L2m/SafeTensors/GGUF/Torch/Numpy 探测读写、mmap 读入、adapter、manifest 拆分合并、ledger、Merkle、patch 与压缩帧在位；训练 checkpoint 文件提供器仍停在契约 / 测试内存实现。                                                               |
| 13 | 推理服务      | 4  | Engine/Scheduler/Sampler/Pipeline/KV 骨架与内部 token 生成闭环在位；但无生产模型 / 分词器，CLI 无 run/serve/train，无 HTTP/RPC 服务端、流回复发和多请求常驻服务。                                                                         |
| 14 | 分布式       | 2  | 集合通信 OpKind、Communicator/P2P trait、WeightBag 分片和流水线通信参数在位；无 concrete communicator、RPC、集合通信执行器或多 rank 闭环。                                                                                        |
| 15 | 量化精度      | 6  | 26 个 DType 变体、12 个注册 QuantCodec、块布局 / 位宽 / 块字节与部分 dequant/quant 路径在位；打包类型 Host 解码仍受限，设备量化内核、校准与量化模型运行路径有限。                                                                                      |
| 16 | 随机数       | 4  | Greedy/TopP 用可复现 xorshift64，testkit 共享确定性 PRNG；缺通用 tensor RNG、Uniform/Normal/Bernoulli 分布、dropout / 初始化随机数体系。                                                                                   |
| 17 | 内核 DSL    | 4  | Tile stmt IR、绑定 / 分配 / 循环 / 流水 / 良构校验和 lowering trait 在位；无厂商 lowering、产物格式和 GPU 发射注册。                                                                                                           |
| 18 | 架构        | 8  | 24 个业务公开模块 + 独立 `test` 模块、50 个 trait、165 个 struct、配置档案、Dispatcher、Pipeline、Visitor/Strategy 分层清晰；单 crate 收敛度高，但执行链未完全闭合影响实际架构成熟度。                                                               |
| 19 | 测试门禁      | 2  | testkit 分层、TOML 用例档案、prop/fuzz/bench/iai/baseline/cov/mutate 口径与 866 个 `rstest!(` 入口静态在位；但当前工作树 check/clippy/test/ 七特征编译均被 `zip.rs:89` E0308 中止，格式门未过，本轮未观测到可运行聚合测试结果，真机设备门与外部覆盖率 / 变异执行也未完成测量。 |
| 20 | 生态文档      | 5  | 72 个 Markdown（含本 r21 报告），含架构审计、设备 / 存储 / 格式 / 压缩 / 测试 / CLI 设计；用户集成、部署、模型样例和外部接口文档不足。                                                                                                           |
| 21 | unsafe    | 7  | 91 处词频，79 处集中在 `device/driver.rs`，其余在 storage mmap、测试计量 allocator；关键 FFI 有 SAFETY 注释，但未见工作区 `unsafe_code = deny` 级 lint 收口。                                                                     |
| 22 | 依赖        | 9  | 生产外部依赖仅 toml/sha2，后端绑定 optional；可选 FFI/Apple objc2 依赖集中在 feature 后；vendor 离线副本与运行库版本加载边界仍需后续固化。                                                                                                 |
| 23 | 图 IR / 形状 | 7  | Graph 节点 / 边 / 常量 / 输入输出、Pass/Visitor/VM、Shape/Strides/Layout/Rank 在位；缺完整形状推导、类型推断、循环 / 控制流和真实优化 pass 落地。                                                                                       |
| 24 | 自研测试框架    | 8  | 自研宏 + TOML 用例档案 + 分层 harness / 基线 / 属性 / 模糊 / 基准 / 变异口径；仍依赖标准 `#[test]` 展开，跨仓 CI 外部工具链未完全固化。                                                                                                    |

### 5.2 对照仓评分要点



* **old**：训练、损失、数据集、HTTP 服务、NN / 算子和拓扑计划是主要加分项；后端真机、分布式通信执行、测试框架现代化和依赖收敛是扣分点。

* **u**：后端目录、执行 / 训练 / 服务 facade 和 Graph/RL 端口较宽；格式门、unsafe/FFI 边界、HTTP 未落地、模型特定反传和 Dataset 缺口拉低成熟度。

* **Burn**：源码体系和生态覆盖显著领先；本轮 check/fmt/clippy 绿，但两段测试中止与失败拉低测试门禁分；后端真机与全量工作区门禁不能外推。

## 6. 未验证清单与最小验证动作

### 6.1 主仓下一步最小闭环



1. **先闭合当前 P0 门禁**：把 `zip.rs:89` 的条目数比较改为 `usize` 类型，整理 `zip.rs` 格式；同步复核容器族惰性负向用例与 Torch/Numpy `read_lazy` 新契约，随后重跑 check/clippy/fmt/test 与 `backends-all`。

2. **生产模型 / 分词器**：落地至少一个可构造的 NN 模型栈与 BPE / 词表加载实现，让 `Engine::step` 不依赖测试 stub；补 CLI `run` 端到端命令。

3. **服务闭环**：补 HTTP/RPC 服务端、请求排队、SSE / 流回复发、并发请求生命周期与取消 / 抢占；把 WaitingForMem/Aborted 接到调度器迁移。

4. **训练闭环**：补 Loss、Metric、Dataset/Batcher、训练 step 与 CheckpointIo 文件落盘；把 Autodiff adjoint 从有限算子族接到 NN 层。

5. **后端 L4/L5**：对 Metal/OpenCL 之外的栈建立本机上下文测试；补齐设备常驻张量、命令队列、异步依赖、释放语义和跨后端 f32/f16 对拍。

6. **量化运行边界**：为剩余打包量化块补齐 Host 解码 / 设备反量化路径、误差边界和 roundtrip 测试；接校准流程与量化模型存储。

7. **Tile/Graph lowering**：把 TileKernel 下降到至少一个可编译厂商映像，并注册可执行 kernel；补形状 / 类型推导和真实优化 pass。

### 6.2 对照仓复核边界



* old/u：在目标设备复跑后端上下文、SGEMM/HGEMM/ 量化 / 注意力回读；核对未提交工作树是否应纳入发布基线；u 先闭合格式门。

* Burn：补齐远程 codegen 服务环境或拆分需服务的集成测试；在 WGPU 目标上显式关闭 f64 用例或开启对应能力；跑完其余工作区测试，分别初始化 CPU/Flex、CUDA、WGPU-Metal/Vulkan、ROCm 和 CubeCL，记录设备枚举、内核执行、跨后端一致性与 release 性能。

## 7. 自检台账



* **覆盖完整性**：四仓路径、HEAD、规模、门禁、24 维评分和未知边界均已列表；未跑的后端 / 全量测试均标 `unknown`。

* **激活混淆检查**：未把 Cargo feature、目录名、TOML 槽位、测试桩、注释计划或跳过用例写成真机后端激活。

* **负向搜索边界**：主仓 Loss/Metric/Dataset/DataLoader/HTTP/RPC 的缺口结论限定在本轮 `src/` 搜索范围；对照仓缺口只表述为该范围内未发现或证据停在契约层。

* **运行证据**：主仓当前工作树结果来自 `/tmp/r21-main-current-*.log`；06:13 旧 `/tmp/r21-main-*.log` 仅作历史过程记录。old/u/Burn 计数来自本轮门禁日志；源码锚点来自当前磁盘快照。

* **分数口径**：所有分数为本轮源码 / 配置 / 可观测运行证据的综合定档，不沿用 r19/r20 向量；加权和由固定权重重新计算。

* **供应商副本边界**：主仓 `vendor/` 依赖副本单独计量，未用其 112 万余行度量主仓自研代码规模。