# 四仓源码级 r18 重评：`/Users/fei/Documents/llm` 主仓与 `llm·old` / `llm.u` / Burn 对照（2026-12-01）

> **基线声明**：本轮 r18 只以 2026-12-01 当前磁盘快照重新取证、扫描和门禁复跑；**不沿用 r11–r17 分数**。源码定义、配置门控、目录存在、测试桩、注释计划、未提交 diff 分别裁决。feature 空门控、目录名、计划文档和测试装配不计作生产后端激活；未在本机构建/运行的后端能力标 `unknown`，不外推为真机可用、数值正确或性能达标。
>
> **仓库口径**
> - **llm·new / 主仓**：`/Users/fei/Documents/llm`，当前单主 crate + `xtask` / `testkit` 工作区成员的推理/训练框架骨架。
> - **llm·old**：`/Users/fei/code/llm`，历史厚栈仓，训练、推理、DSL、分布式与算子端口更完整。
> - **llm.u**：`/Users/fei/code/llm.u`，多后端执行、格式与推理旧仓。
> - **Burn**：`/Users/fei/code/burn`，成熟通用训练/后端框架。

## 0. 结论先行

| 仓库 | 等权和 / 24 | 等权均值 | 加权点积 / 100 | 加权均值 | r18 定位 |
| --- | ---: | ---: | ---: | ---: | --- |
| llm·new | 114 | 4.750 | 462 | **4.62** | 单 crate 分层、配置画像、Host 参考注册表、权重格式/熵编码/补丁与自研 testkit 骨架清晰；门禁全绿，但生产模型 Runner、epoch 训练闭环、厂商后端真机链路、损失/指标/数据集和真实 HTTP/分布式仍是主要赤字 |
| llm·old | 153 | 6.375 | 630 | **6.30** | 训练、自动微分、推理调度、集合通信、DSL 与厚算子/格式端口在位；本轮旧栈门禁复跑通过；真机设备、跨后端一致性和性能仍未在本报告测量 |
| llm.u | 132 | 5.500 | 547 | **5.47** | 多后端目录、执行/格式/RL 端口较多，Host 与 FFI 混合；check/test/clippy 通过但格式门未过，真机激活与数值成熟度证据有限 |
| Burn | 212 | 8.833 | 860 | **8.60** | 通用框架覆盖最宽：NN/训练/优化/数据集/指标/后端/IR/通信/Store 均成体系；本轮未在本机构建，本机后端运行状态保持 `unknown` |

**一句话排序**：架构收敛、依赖瘦身、配置画像与测试组织上主仓方向最干净；工程成熟度、训练闭环、模型层广度和生态覆盖上 Burn 显著领先；旧厚栈仓在已落地训练/推理/分布式链路上仍高于主仓；llm.u 的端口广度与其运行成熟度之间差距最大。

### 0.1 相对历史轮次的口径变化

- 本轮主仓不是旧路径 `/Users/fei/llm` 的继续目录：当前包名为 `llm`，单主 crate，工作区成员为 `xtask` 与 `testkit`；历史 r16/r17 旧仓向量不能套用到本快照。
- 主仓当前 HEAD 为 `8b37cca`，工作树 **31 项未提交改动**；这些改动只作为当前工作树证据，不计成已提交发布能力。
- 主仓本轮 `cargo check --workspace --all-targets`、`cargo fmt --all --check`、`cargo clippy --workspace --all-targets`、`cargo test --workspace` 均 exit 0；测试聚合 **530 passed / 0 failed / 8 ignored**。
- Burn 本轮只复核源码、manifest、workflow、目录和测试组织；未本机构建、未跑测试、未起真机后端。

## 1. 身份卡、规模基线与门禁

### 1.1 本轮快照与源码度量

计数口径：剔除 `target/`、`target-base/`、`.git/`；`.rs` 文件、源码行、`#[rstest]`、裸 `#[test]`、`unsafe` 词频、markdown 与 CI workflow 均由脚本扫描。主仓 `#[rstest]` 计数为 0 是因为其测试入口是宏 `rstest!`，宏内部展开生成 `#[test]`；该文本计数不等同业务裸测试。

| 仓库 | HEAD | 提交时间 | dirty | Cargo manifest | `.rs` | 源码行 | rstest 标签 | 裸 `#[test]` 文本 | unsafe 词频 | markdown | CI workflow |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llm·new | `8b37cca` | 2026-12-01T21:21:37+08:00 | 31 | 3 | 101 | 35,274 | 0 | 8 | 60 | 31 | 0 |
| llm·old | `d7fe181f` | 2026-11-26T13:45:09+08:00 | 222 | 23 | 580 | 165,592 | 0 | 468 | 171 | 118 | 3 |
| llm.u | `cf4e8fe3` | 2026-11-11T04:55:22+08:00 | 174 | 15 | 349 | 105,138 | 0 | 1,128 | 558 | 59 | 1 |
| Burn | `c81a904` | 2026-11-22 13:06:56-0500 | 0 | 66 | 1,989 | 492,458 | 99 | 6,758 | 263 | 135 | 9 |

### 1.2 门禁实测

#### llm·new（主仓工作树现场）

| 门 | 命令 | r18 结果 |
| --- | --- | --- |
| 全工作区编译 | `cargo check --workspace --all-targets` | **exit 0** |
| 全量 Clippy | `cargo clippy --workspace --all-targets` | **exit 0**，0 warning/0 error 命中 |
| 格式 | `cargo fmt --all --check` | **exit 0**，无输出 |
| 全量测试 | `cargo test --workspace` | **530 passed / 0 failed / 8 ignored** |
| CI | `.github/workflows/` | 未发现 workflow 文件 |

> 门禁裁决：主仓 Host 参考链路、档案装配、格式往返、调度/KV/采样骨架和 testkit 编排可在本机编译并通过测试；但零后端构建未触发厂商库加载，真机设备初始化、内核正确性、跨后端一致性和性能仍属 `unknown`。

#### llm·old（旧厚栈仓工作树现场）

| 门 | 命令 | r18 结果 |
| --- | --- | --- |
| 编译 | `cargo check --workspace --all-targets` | exit 0 |
| 测试 | `cargo test --workspace` | **3,122 passed / 0 failed / 21 ignored** |
| 格式 | `cargo fmt --all --check` | exit 0，日志为空 |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0，无 warning/error 命中 |

#### llm.u（工作树现场）

| 门 | 命令 | r18 结果 |
| --- | --- | --- |
| 编译 | `cargo check --workspace --all-targets` | exit 0 |
| 测试 | `cargo test --workspace` | **846 passed / 0 failed / 28 ignored** |
| 格式 | `cargo fmt --all --check` | **exit 非零**；`benchocl.rs` / `ocl.rs` 存在行宽与换行格式差异 |
| Clippy | `cargo clippy --workspace --all-targets` | exit 0，无 warning/error 命中 |

#### Burn

本轮只做目录、源码、依赖、能力端口与 workflow 复核，**未在本机构建、未跑测试、未起真机后端**。CUDA/WGPU/Metal/ROCm/CubeCL 的真机激活、跨后端数值一致性和性能全部标 `unknown`；评分按源码体系、CI 与仓库内测试组织定档。

## 2. 主仓 r18 现场证据矩阵

| 能力面 | 现场定位 | 观测到的分支/装配 | 状态分层 |
| --- | --- | --- | --- |
| 张量 / 类型基座 | `src/tensor.rs`；`src/storage.rs`；`src/std/shape.rs` | `TensorView` 持有 `Arc<Storage>`、Shape、Strides、MemoryLayout、DType、Device、elem_offset；`Backend` 关联 `Buffer` 与 `Tensor<E>`；`TypedTensor<const R,E>` 校验运行时秩和 dtype；`BackendTensor<B>` 携带后端标记；`StorageKind` 为 Owned/Slice/Foreign，Foreign 只存不透明句柄，不解引用设备指针 | confirmed（视图/形状/布局/归属契约）；unknown（多后端张量生命周期与设备内存语义） |
| 后端契约与探测 | `src/device/framework.rs`；`src/device/registry.rs`；`src/context.rs`；`src/profile.rs` | 开放 `Framework`、`Capability`、设备条目、能力画像、平台/端口契约和配置驱动探测/驱动/固件骨架；`Context` 绑定活动适配与能力画像 | confirmed（契约与 Host/档案装配）；unknown（厂商上下文、命令队列、设备内存和异步流） |
| 注册表 / 选核 | `src/registry.rs`；`src/strategy.rs`；`src/pipeline.rs` | `Dispatcher` 有精确键 + 族回退、按名路径、算子配置、候选排序；策略链与 autotune 候选配置化；`run_one` 经 `KernelRegistry` 派发改写视图 | confirmed（Host 参考注册表与策略链）；confirmed（未接真实厂商内核执行结果） |
| Host 参考算子 | `src/reference.rs`；`src/prof/operator.rs` | `OpKind` 覆盖 Matmul、Gemv、Add、Sub、Mul、Scale、Sqrt、Recip、Maximum、RmsNorm、LayerNorm、Softmax、Silu、Gelu、Attention、RoPE、Embedding、Gate、RouteTopK、Quantize、Dequantize、AllReduce、AllGather、ReduceScatter、Broadcast、Custom；参考内核以 f32/f64 标量和部分 adjoint 为主 | confirmed（Host 参考数值与有限反向）；unknown（设备内核、非 Host 精度、高阶微分） |
| NN 层 | `src/nn/layers.rs`；`src/nn/contract.rs` | Linear、Embedding、RmsNorm、LayerNorm、Softmax、Gelu、GatedMlp、Sequential、Residual；层前向经 `pipeline::run_one` 调注册表；未在 `src/` 中看到 Conv2d/ElmanRnn/LSTM/GRU 层实现 | confirmed（九族窄层组合）；confirmed（CNN/RNN/3D Conv/复杂掩码层族缺失） |
| 自动微分 | `src/train/autodiff.rs` | `GradNode`、`GradEdge`、`GradGraph`、record、record_leaf、set_root、backward；叶子参数名挂 `AccumulateGrad`；上游梯度按槽位累加；逆序遍历节点 | confirmed（Host 反向图与叶子累加模型）；confirmed（覆盖算子有限，设备反向、高阶微分和控制流未落地） |
| 优化器 | `src/train/optimizer.rs` | SGD 含 lr/momentum/dampening/weight_decay/nesterov；AdamW 含 lr/beta1/beta2/eps/weight_decay/amsgrad；状态按参数路径隔离；测试以两参数梯度步校验更新 | confirmed（Host 双优化器与状态槽）；confirmed（无设备优化器、梯度累积、LR 调度器、Muon/Lion 等族） |
| 训练编排 | `src/train/checkpoint.rs`；`src/train/` | 只有 autodiff/checkpoint/optimizer 三模块；`Checkpoint` 含 step、params、optimizer、metadata；`CheckpointIo` 定义 save/load；未见具体落盘 IO；src 目录未见独立 Dataset/DataLoader、Metric 累计器或 Loss 模块 | confirmed（检查点结构契约）；confirmed（epoch Trainer、数据装载、指标累计、损失族未接入主循环） |
| 推理引擎 | `src/engine/mod.rs`；`scheduler.rs`；`paged_kv.rs`；`sampler.rs`；`tokenizer.rs` | 调度器支持 waiting/running/finished、FCFS/Priority/CacheAwareLongestPrefix、批大小与 token 预算；KV 池有块表、引用计数、fork CoW、释放回收和 slot map；采样器有 Greedy/TopP；`Engine::submit` 走 tokenizer encode | confirmed（请求/调度/KV/采样骨架）；confirmed（`step` 未调用真实 pipeline.forward，finished 占位输出 token 0、空文本；未见生产模型 Runner、HTTP serve 命令或在线服务接入） |
| 通信 | `src/contract.rs` | `Communicator` 含 rank/world、all_reduce、all_gather、reduce_scatter、broadcast、send、recv、barrier；`ReduceOp` 为 Sum/Mean/Max/Min；本轮未见本地或 RPC Communicator 具体实现 | confirmed（中立集合通信契约）；confirmed（无单副本本地实现、无跨进程 RPC、无训练梯度聚合链路） |
| 图 IR / VM | `src/graph.rs` | Graph、Node、Edge、Constant、Output、Pass、NodeVisitor、KindCount、DeadBranchElimination、VMExecutor；`PipelineStage` 可绑定 Graph/Context/Executable | confirmed（图结构、访问者、死分支消除和解释器壳）；confirmed（无成熟类型传播、常量折叠、布局提升、内存规划或设备 lowering） |
| Tile DSL | `src/tile/dsl.rs`；`src/tile/desc.rs`；`src/tile/primitives.rs` | `TileStmt` 含 Alloc/Copy/Gemm/Reduce/Parallel/Pipelined/Compute/Clear；`TileKernel`、`CompiledKernel`、`TileLowering` trait；未见具体厂商 lowering、编译产物或 GPU 发射 | confirmed（数据流 DSL 契约）；unknown（厂商 kernel 编译、缓存、真机发射） |
| 权重与格式 | `src/weight/mod.rs`；`src/format/stream.rs`；`src/format/container.rs`；`src/format/mod.rs` | FormatKind 为 L2m/SafeTensors/Gguf/Torch/Numpy；ManifestIndex/JsonIndex/KvIndex/PickleContainer/ArrayContainer；支持 detect/read/read_as/write/read_file；mmap 只读块与区间校验；补丁 `Patch` 支持 Delta/Replacement 与底档合成 | confirmed（Host 格式档案、索引适配器、补丁与校验契约）；confirmed（打包量化类型完整运行时数值装载和设备侧格式消费仍有限） |
| 量化 / 精度 | `src/dtype/dtype.rs`；`src/dtype/codec.rs`；`src/dtype/float.rs` | DType 闭集 27 个变体，含浮点、整型、布尔、FP8 与 GGUF 量化块类型；`QuantCodec` 注册块长度/块字节/位宽/标量字节/dequant/quantize；f16/bf16/FP8 位模式转换；打包量化 Host f64 解码显式拒绝 | confirmed（精度身份、块布局与部分编解码）；confirmed（校准、QAT、低比特设备内核和混合精度调度缺失） |
| 压缩 / 自有权重格式 | `src/std/compress/frame.rs`；`src/std/compress/rans.rs`；`src/std/zip.rs`；`src/weight/patch.rs` | 外层帧含魔数、版本、标志、标记、CRC-32；rANS/ZERO/STORE/PARALLEL 择优；tANS 码位保留但显式拒绝；ZIP STORED 几何与 XOR 补丁在位 | confirmed（纯字节基座与 Host 往返契约）；unknown（大规模真实权重包压缩收益、流式解包和设备亲和） |
| 测试体系 | `src/test.rs`；`testkit/src/`；`.cargo/testkit/test.toml`；`.cargo/testkit/gate.toml` | `rstest!` 宏生成测试入口；bench/iai/prop/fuzz 四层用例由 TOML 档案按名登记；corpus 固化 seed/value/hex witness；gate 配置轮次、容差、覆盖率下限；xtask 编排 | confirmed（自研档案化测试与回归语料）；confirmed（宏仍是过程入口包装，无独立 proc-macro 属性注册表；CI workflow 缺失） |
| 依赖谱 | `Cargo.toml`；`testkit/Cargo.toml`；`xtask/Cargo.toml` | 生产侧仅 `toml`；optional `cudarc`、`libloading`；Apple target optional `objc2`、`objc2-foundation`、`objc2-metal`、`block2`、`objc2-metal-performance-shaders`、`objc2-metal-performance-shaders-graph`；测试工具依赖集中在 testkit/xtask | confirmed（依赖面薄、厂商依赖按 feature/平台收敛）；confirmed（optional 后端依赖不等于当前零后端构建已接通） |

### 2.1 主仓未闭合边界

1. **训练闭环未形成**：没有 Dataset/DataLoader、Loss 族、Metric 累计器或 epoch Trainer；`CheckpointIo` 只是契约，未见文件系统落盘与训练状态联合恢复。
2. **推理前向仍是边界占位**：`Engine::step` 调度并分配 KV，但没有调用 `pipeline.forward` 产出真实 logits；输出由 finished 分支回填占位 token/空文本。
3. **厂商后端未真机激活**：七主栈 feature 与工厂委托在位，但本轮零后端构建没有加载系统库、打开设备上下文、分配设备内存或回读设备结果。
4. **服务入口未接线**：CLI 当前为 version/list_devices/list_profile/list_operators 等只读档案检视；未见 serve/train/checkpoint 命令、HTTP listener、并发执行器、SSE/鉴权/TLS 或模型 Runner。
5. **分布式只停在 trait**：`Communicator` 方法签名在位，但未见本地/远程实现、连接建立、消息序列化或多副本梯度同步。
6. **DSL/IR 尚未到厂商发射**：图 Pass、Tile Lowering 和 CompiledKernel 是抽象壳；没有 MSL/CUDA/OpenCL/SPIR-V 等生成产物，也没有编译缓存与真机基准。

## 3. 对照仓现场复核

### 3.1 llm·old：厚栈端口在位，门禁本轮复跑通过

- **张量/类型**：`crates/tensor/src/lib.rs` 形成 Host 视图、布局、精度和存储槽；`Tensor<B,R,K>` 按后端、秩、元素参数化，转置/置换/广播/切片为元数据运算；张量仓明确不持有设备句柄。
- **自动微分**：`crates/autograd/src/` 含 account、facts、graph、plan、replay、schedule、tape、lib；反向图、调度、账本、计划、回放与存储口子独立成层。
- **优化器**：`crates/train/src/optimizer.rs` 含 Sgd、Adam/AdamW、Muon、`Hybrid<M,N>`；优化器 trait 覆盖 step、clip_norm、validate、restore、配置指纹。
- **损失/训练**：`crates/train/src/loss.rs` 覆盖 CE、argmax hits、MSE、BCE、Huber、hinge、log_prob、entropy、advantage、policy_loss、clipped_surrogate、GRPO、distill、KL；Dataset/Loader/Chunks/Sampler 与 Learner 装配训练/评估账本。
- **推理**：`crates/engine/src/` 含 scheduler、batch、sequence、pager、kv、radix、cpu、ifb、exec、queue；`crates/serve/src/http.rs` 有 Httpd::bind/serve_once/serve 与 Router 分派。
- **分布式**：`crates/shard/src/collective.rs` 有 Collective trait、all_reduce、all_gather、broadcast、reduce_scatter；Local/FileRemote/Remote 实现或拒绝路径、拓扑、placement、pipeline 端口完整。
- **DSL**：`crates/cutile/src/` 覆盖 AST、parser、expr、emit、fuse、pass、plan、printer、validate、kernel、cache、lru、builtin、harness。
- **边界**：222 项未提交改动不单独计为已提交能力；OpenCL/Metal/CUDA/Ascend 真机设备能力、数值一致性和性能本轮未测量。

### 3.2 llm.u：多后端与推理端口厚，但格式门和运行成熟度证据有限

- **训练**：`crates/train/src/optim.rs` 有 SGD、Adam/AdamW；`trainer.rs` 设备常驻权重与 offload 路径；`offload.rs` 设备端 Adam、半精度缓存刷新、tie 回填；`loss.rs` 序列 CE、perplexity、bits、MSE、entropy、distill；`rl.rs` 覆盖 PPO、GAE、proper reward、GRPO、REINFORCE。
- **设备后端**：`crates/device/src/backend.rs` 按 feature 组织 cuda、metal、blas(rocm/musa)、intel(opencl/sycl)、npu、ffi、gpu、serving；CUDA cuBLAS GEMM/低比特/SSM/注意力训练文件较多。
- **执行/服务**：`crates/exec/src/` 含 attention、quantize、dequant、safetensors、HF/zip 格式、weights、sampler、worker、model、resident、stack、mixer；`crates/serve/src/` 含 server、openai、router、transport、health、assemble、ensemble、admin、token、detokenize、facade。
- **门禁**：check/test/clippy 通过，**格式门未过**；测试 846 passed/0 failed/28 ignored。
- **边界**：多后端目录不等于多后端真机接通；本轮未逐项核对系统库加载、设备内核正确性和性能；FFI 与参考层混合，unsafe 词频 558，风险集中度高于主仓。

### 3.3 Burn：通用框架覆盖最宽，本轮未复跑本机后端

- **库 crate 面**：66 个 manifest，覆盖 core、autodiff、backend、cpu、cuda、rocm、wgpu、cubecl、fusion、dataset、nn、optim、train、vision、rl、ir、store、remote、shard、communication、backend-tests 等。
- **NN**：`burn-nn/src/modules/` 含 attention/MHA/cache、Conv1D/2D/3D、转置卷积、deform conv、batch/group/instance/layer/RMS norm、pool、RNN/GRU/LSTM、encoder/decoder/PWFF、ROPE/position encoding、dropout、fold/unfold、interpolate/noise。
- **优化器**：`burn-optim/src/optim/` 含 AdaFactor、Adagrad、Adam、AdamW、Adan、Lamb、LBFGS、Lion、Momentum、Muon、RMSprop、SGD，以及 grad accumulation、grad clip、decay、state/visitor/module/lr。
- **训练/指标/数据集**：`burn-train/src/` 含 learner、evaluator、checkpoint、logger/metric/renderer、RL runner；指标覆盖分类、回归、AUC/ROC、BLEU/CER/WER/ROUGE、top-k、RL、视觉 FID/SSIM/LPIPS/PSNR/dice；`burn-dataset/src/` 含 Dataset、Sampler、shuffle、window、NLP/vision/audio、HuggingFace source、SQLite/CSV/transform。
- **后端/分布式**：burn-cpu、burn-cuda、burn-wgpu、burn-rocm、burn-cubecl；`burn-communication` 含 websocket client/server/base/external comm；`burn-shard` 有 shard backend/channel/custom ops；autodiff 有 distributed/collective ops。
- **IR/Store**：`burn-ir/src/` 含 graph/operation/scalar/tensor/builder/handle/backend；`burn-store/src/` 含 PyTorch/Safetensors/burnpack、adapter/applier/collector/filter/key remapper。
- **边界**：本机未构建；CUDA/WGPU/Metal/ROCm/CubeCL 真机激活、性能与设备激活状态保持 `unknown`。

## 4. 24 维评分矩阵

评分档：`0` 无端口；`1–2` 契约/桩/未接通；`3–4` Host 或窄参考实现；`5–6` 局部装配但覆盖面/成熟度有限；`7–8` 多模块集成；`9–10` 体系化、多后端或生产级成熟度。权重合计 100。

| # | 维度 | 权重 | llm·new | llm·old | llm.u | Burn | r18 评分依据 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 张量类型 | 3 | 7 | 8 | 7 | 10 | 主仓 TensorView/Backend/TypedTensor/BackendTensor + 归属与布局契约，但设备张量生命周期未落地；old 张量/布局/存储/精度体系厚；u 有 Host/后端桥但类型面分散；Burn 张量族、Float/Int/Bool/QTensor 与后端泛型完整 |
| 2 | 后端广度 | 7 | 3 | 5 | 6 | 9 | 主仓七主栈 feature 与工厂委托在位，但零后端构建未加载厂商库；old 有 CPU/OpenCL/Metal/CUDA/Ascend 规格与部分驱动；u 目录覆盖 cuda/metal/sycl/opencl/rocm/musa/npu，真机未验；Burn CPU/CUDA/WGPU/ROCm/CubeCL 成体系 |
| 3 | 执行成熟度 | 12 | 3 | 5 | 6 | 9 | 主仓 Host Dispatcher/参考内核/VM 壳可测，但 Engine 前向占位、无厂商队列/异步执行；old CPU 执行/调度/队列/回读端口较多；u exec/resident/worker 端口多但 Host 与 FFI 混合；Burn CubeCL runtime、fusion、backend tests 体系成熟 |
| 4 | 算子覆盖 | 6 | 5 | 7 | 7 | 10 | 主仓 24 个内置 OpKind + `Custom` 扩展槽，参考内核覆盖基础代数/归一化/softmax/激活/embedding 等，设备族有限；old prof/nn 算子族厚；u attention/SSM/量化/基础代数较多；Burn linalg/einsum/conv/pool/attention/归一化/插值/噪声等覆盖最宽 |
| 5 | NN 层 | 4 | 5 | 7 | 7 | 10 | 主仓 Linear/Embedding/RmsNorm/LayerNorm/Softmax/Gelu/GatedMlp/Sequential/Residual，未见 Conv/RNN；old 经典层/卷积/循环/注意力/栈较厚；u model/stack/exec 偏参考；Burn 层族完整且含 CNN/RNN/Transformer/缓存/归一化/池化 |
| 6 | 自动微分 | 2 | 5 | 7 | 7 | 10 | 主仓反向图、叶子累积、逆拓扑与部分 adjoint；old autograd 图/计划/调度/回放/账本完整；u grads/back/数值对拍有限但有设备侧路径；Burn autodiff graph/node/requirement/traversal/checkpoint/distributed/runtime 完整 |
| 7 | 优化器 | 2 | 5 | 7 | 7 | 9 | 主仓 SGD/AdamW 状态与参考注册表步进；old SGD/Adam/Muon/Hybrid/restore/config fingerprint；u SGD/Adam/AdamW/device Adam；Burn 优化器族、grad accum/clip/decay/state/scheduler 最全 |
| 8 | 调度训练 | 2 | 2 | 8 | 7 | 10 | 主仓无 epoch Trainer、Dataset/Loader、Metric 和 Loss 接入；old Learner/Session/evaluate/dataset/checkpoint 串联；u trainer/offload/accum/decay/log 在位；Burn Learner/Evaluator/Checkpoint/Logger/RL/DDP 体系完整 |
| 9 | 损失 | 2 | 1 | 8 | 6 | 8 | 主仓 src 未见独立 Loss 模块；old CE/MSE/BCE/Huber/KL/RL/GRPO/distill 族；u sequence CE/perplexity/MSE/entropy/distill/RL objective；Burn 分类/回归/序列/距离/边缘损失族覆盖宽 |
| 10 | 指标 | 1 | 1 | 5 | 3 | 10 | 主仓未见指标累计器；old MetricsBoard 记录 loss/acc/eval；u forward stats/grad norms 有限；Burn 指标处理器、store、RL 与视觉指标体系最完整 |
| 11 | 数据集 | 1 | 1 | 6 | 3 | 10 | 主仓未见 Dataset/DataLoader；old Dataset/Loader/Chunks/Sampler 与 Learner 装配；u 打包/分片/窗口工具有限；Burn Dataset/Sampler/shuffle/window/NLP/vision/audio/HF/SQLite 成体系 |
| 12 | 序列化 | 3 | 7 | 7 | 6 | 9 | 主仓五种格式画像、索引适配器、mmap、压缩帧、补丁和校验和；old archive/ledger/quant/rans/checkpoint 厚；u safetensors/HF/zip/weights/checkpoint；Burn PyTorch/Safetensors/burnpack/adapter/filter/roundtrip 体系成熟 |
| 13 | 推理服务 | 14 | 3 | 7 | 3 | 7 | 主仓 Engine 调度/KV/采样骨架在位，但无真实 logits Runner、HTTP listener 或 CLI serve；old Httpd/bind/serve/router + engine IFB 链路；u OpenAI/router/transport/health/ensemble/admin 端口多但服务成熟度有限；Burn remote/communication/router/backend extension 成框架生态，非 LLM 在线推理产品 |
| 14 | 分布式 | 3 | 2 | 6 | 3 | 8 | 主仓 Communicator trait 无实现；old Collective/local/file/remote + 拓扑/placement/pipeline；u exec/comm/proto 端口有限；Burn communication websocket、autodiff collective/distributed、shard/parallel training |
| 15 | 量化精度 | 9 | 5 | 6 | 6 | 8 | 主仓 27 dtype、量化块 codec、FP8/位模式转换，但打包量化 Host f64 解码受限，无校准/QAT/设备低比特族；old i8/i4/lowbit/PTQ/dequant 参考更厚；u quant/dequant/int4/int8/awq/fp8 observe；Burn QTensor/量化后端路径成熟，本轮未现场测量低比特性能 |
| 16 | 随机数 | 3 | 3 | 5 | 5 | 8 | 主仓采样器有种子化 xorshift/splitmix 测试源，通用 RNG trait/分布族有限；old train rng/sampler；u sampler/rand 与工具初始化随机源；Burn RandomKey/Distribution/初始化/随机张量与后端随机源体系完整 |
| 17 | 内核 DSL | 4 | 4 | 6 | 6 | 9 | 主仓 TileStmt/TileKernel/TileLowering 契约，无厂商 lowering/编译产物；old cutile AST/parser/emit/fuse/pass/plan/validate/kernel cache；u SSM/attention/stage 专用 kernel；Burn CubeCL/CubeK/融合/custom kernel 是框架级 DSL |
| 18 | 架构 | 4 | 8 | 7 | 7 | 10 | 主仓单 crate 分层、配置画像、注册表/策略/契约/context/strategy 职责收敛，抽象边界清晰；old 端口完整但厚栈/历史混合；u 参考层/FFI/执行层混杂；Burn core/nn/train/optim/dataset/backend/ir/store 边界成熟 |
| 19 | 测试门禁 | 3 | 8 | 8 | 6 | 9 | 主仓 530 通过/8 ignored，check/fmt/clippy 绿，testkit prop/fuzz/bench/iai/corpus/gate 配置化，但无 CI workflow；old 3,122 通过/21 ignored，check/fmt/clippy 绿；u 846 通过/28 ignored，check/clippy 绿但格式门失败；Burn 6,758 测试文本、9 workflow、backend-tests 体系，本机未复跑 |
| 20 | 生态文档 | 2 | 5 | 6 | 5 | 9 | 主仓 31 篇内部设计/档案/README，外部用户文档不足；old cli/tools/benchmarks/fuzz/doctor/ledger 工具面厚；u tool/bench/proto/cli 有限；Burn book/README/examples/backend docs/CI 生态完整 |
| 21 | unsafe | 4 | 7 | 6 | 4 | 8 | 主仓 unsafe 词频 60，FFI 岛集中；old 171 分散在 OpenCL/Metal/GEMM/GEMV/runtime；u 558 高度分散；Burn 263 但后端边界与成熟 Rust 框架封装更稳 |
| 22 | 依赖 | 4 | 9 | 7 | 6 | 7 | 主仓外部依赖最薄，厂商依赖按 feature/平台收敛；old 内部厚栈 + 外部工具依赖混合；u FFI/legacy 目标依赖混合；Burn 生态依赖多但版本/锁定/发布体系成熟 |
| 23 | 图 IR/形状 | 3 | 7 | 6 | 6 | 9 | 主仓 Graph/Pass/Visitor/DeadBranch/VM 与 Shape/Stride/Layout；old autograd graph/plan/schedule + cutile IR/plan/validate；u ir/fuse/reference/lower/sheet/contract；Burn burn-ir graph/operation/scalar/tensor/builder/handle + CubeCL IR |
| 24 | 自研测试框架 | 2 | 8 | 3 | 3 | 6 | 主仓 rstest! 宏 + TOML 用例档案 + corpus/gate/measure/bench/iai/fuzz/prop 分层；old/u 以裸 `#[test]` + 自定义 harness 组织为主；Burn 标准 test/proptest/backend-tests/derive/macro 组织强，但不是自研 TOML 档案测试框架 |

### 4.1 评分向量与闭合计算

固定顺序：张量类型、后端广度、执行成熟度、算子覆盖、NN 层、自动微分、优化器、调度训练、损失、指标、数据集、序列化、推理服务、分布式、量化精度、随机数、内核 DSL、架构、测试门禁、生态文档、unsafe、依赖、图 IR/形状、自研测试框架。

| 仓库 | 24 维向量 | 等权和 | 加权点积 | 加权均值 |
| --- | --- | ---: | ---: | ---: |
| llm·new | `[7,3,3,5,5,5,5,2,1,1,1,7,3,2,5,3,4,8,8,5,7,9,7,8]` | 114 | 462 | 4.62 |
| llm·old | `[8,5,5,7,7,7,7,8,8,5,6,7,7,6,6,5,6,7,8,6,6,7,6,3]` | 153 | 630 | 6.30 |
| llm.u | `[7,6,6,7,7,7,7,7,6,3,3,6,3,3,6,5,6,7,6,5,4,6,6,3]` | 132 | 547 | 5.47 |
| Burn | `[10,9,9,10,10,10,9,10,8,10,10,9,7,8,8,8,9,10,9,9,8,7,9,6]` | 212 | 860 | 8.60 |

权重：`[3,7,12,6,4,2,2,2,2,1,1,3,14,3,9,3,4,4,3,2,4,4,3,2]`，合计 100。

闭合校验：四仓向量长度均为 24；等权和为分量直接求和；加权点积按上表权重逐维相乘求和；加权均值 = 加权点积 / 100。

## 5. 主仓强项、赤字与最小验证动作

### 5.1 已确认强项

- **分层职责清晰**：tensor/storage/shape/dtype/device/framework/context/registry/strategy/contract/reference/nn/train/engine/graph/tile/format/weight/pipeline 各自成模块，上层依赖中立契约，不反向触碰旧后端实现。
- **配置画像可装配可校验**：设备、框架、能力、算子策略、引擎预算、精度、并行与量化子配置集中在 ProfileConfig；策略链、资格谓词、回退候选和档案键白名单形成启动期对账面。
- **Host 参考面有可回归闸门**：参考注册表、双跑对拍、形状/步长/边界校验、格式往返和优化器步进由 530 个本机测试覆盖；check/fmt/clippy 本轮全绿。
- **权重格式与压缩基座扎实**：多格式索引模板、区间/重叠/越界校验、mmap 只读、FNV/CRC、rANS 帧、ZIP STORED 几何和 XOR 补丁形成独立的 Host 字节层。
- **测试组织具备自研档案化雏形**：TOML 声明 bench/iai/prop/fuzz 用例，corpus 固化失败 witness，gate 收敛轮次、容差和覆盖率口径；依赖面明显薄于对照仓。

### 5.2 关键赤字（按权重影响排序）

1. **执行成熟度与服务 Runner 缺失（权重 12 + 14）**：需要真实模型 Runner 把权重、注意力/KV、logits、设备后端和采样闭环到 `Engine::step`；当前占位输出不能证明推理服务可用。
2. **厂商后端未真机接通（权重 7）**：需要真实库加载、设备上下文、设备内存、命令队列、内核调用/回读、能力白名单和真机对拍；feature 名和工厂委托不能替代运行证据。
3. **训练编排未闭合（权重 2+2+2+1+1）**：需要 Loss、Metric、Dataset/DataLoader、epoch Trainer、周期 checkpoint、验证集切换和训练状态恢复串联。
4. **分布式未聚合（权重 3）**：需要本地/远程 Communicator 实现、连接建立、消息编解码、all-reduce/broadcast/barrier 和训练梯度同步证据。
5. **算子与 NN 覆盖面偏窄（权重 6+4）**：当前参考族以基础代数、归一化、激活、embedding 和少量注意力/RoPE 为主；CNN/RNN/复杂注意力/池化/序列建模层缺失。
6. **量化与 DSL 偏规格/Host 参考（权重 9+4）**：低比特设备计算、校准、QAT、混合精度调度、厂商 lowering、编译缓存和真机性能基准仍未落地。
7. **CI 与外部用户文档不足（权重 3+2）**：当前没有 workflow；测试虽绿，但缺少持续集成门禁、release 基准和对外部署/模型接入文档。

### 5.3 未覆盖与 unknown 清单

- 主仓：Metal/CUDA/OpenCL/SYCL/Vulkan/ROCm/MUSA 的真机初始化、内核正确性、性能、内存与跨后端一致性未测量。
- 主仓：未进行 release 基准、长序列推理、并发服务压测、真实模型装载、训练恢复端到端跑通。
- old：OpenCL/Metal/CUDA/Ascend 真机设备能力、数值一致性和性能本轮未测量。
- u：CUDA/Metal/SYCL/OpenCL/ROCm/MUSA/NPU 系统库加载和设备内核结果本轮未逐项测量。
- Burn：本机未构建、未跑 CPU/CUDA/WGPU/Metal/ROCm 后端测试；后端性能与设备激活状态保持 `unknown`。

## 6. 审计结论

- **证据回链**：本报告主仓结论回指 `src/`、`testkit/`、`.cargo/testkit/`、manifest、门禁日志或脚本扫描结果；计划文档只作为背景，未作为已运行能力证据。
- **激活分层**：定义存在、注册表安装、Host 测试通过、生产装配、真机激活五层已分开；feature 名表和目录名未被写成后端激活。
- **反证检查**：Engine 占位前向、CheckpointIo 无落盘、Communicator 无实现、Loss/Metric/Dataset 缺失、Tile lowering 无产物、打包量化解码受限均已保留；测试装配未外推为生产模型服务。
- **不自评满分**：主仓架构、Host 对拍、格式基座和测试框架具备明显优势，但执行成熟度、后端广度、训练闭环、服务生产化和分布式仍是明确赤字；评分以本轮门禁和源码证据为上限。
