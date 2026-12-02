# P2 动工前置清单：五条开放待办的环境 · 接线 · 基线解锁条件

> 范围：台账开放待办 A1 / A3 / E1 / D1 / D4 的动工前置项，配合 `phase23-open-tasks-baseline.md` 的源码锚点与验收口径使用。
> 证据等级（沿用 r20 口径）：
> - `confirmed`：本轮源码 / 配置 / 日志可回链；
> - `memory`：来自历史环境记录，动工前必须在目标机复测确认，不得当作已验证；
> - `unknown`：未测量、缺设备 / 库 / 链路证据，不外推为真机可用、数值正确或性能达标。
> 红线：不加依赖；测试只走自研 rstest；不改 reference 数值语义与测试断言；逐批独立 ship 可回滚。

## 1. 环境事实表（动工前复测）

### 1.1 本机 macOS aarch64（M5 Pro，macOS 27.0.1 / SDK 27.2）

| 项 | 现状 | 等级 |
| --- | --- | --- |
| 系统 / SDK | `sw_vers`：macOS 27.0.1 build 26A434；`xcrun --sdk macosx`：SDK 27.2；`system_profiler`：Apple M5 Pro，20 核，Metal 4 | confirmed（本轮系统命令实测） |
| Metal 运行时 | `Metal.framework` / `MetalPerformanceShaders`(blas) / `MPSNeuralNetwork`(MPSCNN 子框架) / `MetalPerformanceShadersGraph` 系统在位；metal 编译器在 cryptex MetalToolchain 27.2.47，`metalfe-32023.922.4`，target `air64-apple-darwin27.0.0` | confirmed（本轮 `ls` / `xcrun metal --version` 实测） |
| Metal 探针 / 对拍 | `--features metal-mps` 下 8 项 Metal 测试全过：probe 枚举 apple 设备、driver 真实 registryID 非零、firmware Healthy、MPS matmul / hgemm / softmax 对拍 reference 一致；观测到一条 `UNSUPPORTED: createKernel: newComputePipelineState failed` 降级日志（对应测试仍 ok，降级到可用路径），P2 自写 shader 注册时需复核 | confirmed（本轮 18 项 `device::driver` 测试） |
| Metal 缺口 | objc2 桥 + MPS 厂商预置内核回读已通；缺口仍是自写 `.metal`/`.air` shader 编译注册、常驻命令队列与异步依赖、顶层 `framework-metal` Backend trait 落地，属 P2 | confirmed |
| OpenCL | `OpenCL.framework` 在位；`--features opencl` 下库从档案装载、probe 枚举 GPU、real handle、firmware、matmul / hgemm 对拍 reference 一致 | confirmed（本轮复测） |

### 1.2 region41：V100-SXM2-32GB（sm70）

| 项 | 现状 | 等级 |
| --- | --- | --- |
| 硬件 / 驱动 | Tesla V100-SXM2-32GB，32768 MiB，compute 7.0，驱动 580.105.08 | confirmed（本轮 `nvidia-smi` 实测） |
| CUDA 运行库 | `/usr/local/cuda` 软链 → `cuda-12.6`；cudart `12.6.77`、cuBLAS `12.6.4.1`、nvcc 12.6 V12.6.85；`cuda-13.0`（cuBLAS `13.1.1.3`）仍保留未删 | confirmed（本轮库目录实测） |
| 版本教训 | sm70 上运行库必须链 12.6；13.0 cuBLAS `13.1.1.3` `cublasCreate` 返回 status=8 `NOT_SUPPORTED`、句柄空；编译器版本无关，链接 / 运行库须 12.6 | memory（历史实测，本轮未重跑 `cublasCreate`） |
| cudnn / nccl | 系统 `/usr/lib/x86_64-linux-gnu` 在位 cuDNN 9 全套（`libcudnn.so.9` + cnn/adv/graph/engines/ops/heuristic）与 `libnccl.so.2`；**非** CUDA 目录内，ldconfig 可见 | confirmed（本轮 `ldconfig` 实测） |
| Rust | rustc 1.100.0 / cargo 1.100.1，装在 `~/.cargo/bin`（默认 PATH 需 source） | confirmed（本轮实测） |
| 仓快照 | `/root/llm` 为解压快照（含 src/testkit/xtask/Cargo.lock/target），无 `.git`；driver.rs 3096 行 / destroy 6 处，落后本机 A6 之前快照 | confirmed |
| 仓内测试（旧快照） | `export PATH=/usr/local/cuda/bin:$PATH` + `cargo test --features cuda --offline --lib device::driver` **7 passed**：probe 枚举 / real_handle / firmware / production assembly / `cuda_matmul_matches_reference` 对拍一致；桥现场编译（nvcc+cuBLAS 12.6）成功，离线依赖解析 OK；13.0 运行库 status=8 问题在 12.6 下不复现 | confirmed（本轮 SSH 实测） |
| 桥诊断 | 句柄空回传 `-(3000 + cuBLAS status)` | memory（历史约定，动工接线时复核） |

### 1.3 Win 对拍机：`ssh win`（192.168.0.65，fei，cmd 壳）

| 栈 | 现状 | 等级 |
| --- | --- | --- |
| 独显 / 核显 | RTX A3000 12GB Laptop（sm86）+ Intel UHD750；i7-11700；Windows 10.0.26300.9974；NVIDIA 驱动 621.14 | confirmed（本轮 `nvidia-smi` 实测） |
| CUDA | nvcc 13.3 V13.3.33；`lib\x64` 在位 cublas / cublasLt / cufft / curand / cusolver / cusparse / NPP 全套 / nvjpeg / `OpenCL.lib`；**缺 cudnn、nccl**（lib 与 bin 均无） | confirmed（本轮库目录实测） |
| OpenCL | `OpenCL.dll` 在位；Intel NEO ICD：UHD750 GPU（OpenCL 3.0 NEO 32.0.101.7088）+ i7-11700 CPU×2；无 NVIDIA OpenCL 设备；clblast / clblas 未装 | confirmed（本轮 `sycl-ls` OpenCL 后端枚举） |
| SYCL | oneAPI 2026.0（compiler / dpl / tbb / umf / common / ocloc / mkl）；`sycl-ls` 枚举 Level-Zero UHD750 + OpenCL 后端；**oneMKL 库在位**（`mkl_blas95_lp64/ilp64`、`mkl_sycl_blas_dll.lib`）；**oneDNN 缺失**（无 dnnl 目录） | confirmed（本轮目录 + sycl-ls 实测；修正旧记“oneMKL 未装”） |
| Vulkan | loader / `vulkaninfo.exe` 在位；双设备 UHD750 + A3000；无 VulkanSDK | confirmed（本轮 `vulkaninfo --summary` 枚举） |
| 工具链 | rustc / cargo **1.100.0-nightly**（非 stable；rustc 0dfb098f3、cargo e8cb624d5）；仓为多份解压快照（`llm`/`llm-sync`/`llm-cuda`/`llm-verify` 等），无 `.git`；`llm-verify` 为当前最新快照（driver.rs 2870 行 / destroy 6，落后本机），`llm` 主目录近乎空 | confirmed（本轮实测；修正旧记“固定 1.100.0 stable”） |
| 仓内测试（旧快照 llm-verify） | `cargo check/test --features opencl --offline`：**8 passed**（UHD750 NEO 枚举 + `opencl_matmul_matches_reference` 对拍）；`--features cuda`：**7 passed**（A3000 sm86 枚举 + `cuda_matmul_matches_reference` 对拍，nvcc 13.3 在 sm86 正常）；均离线、0 error。`sycl`/`vulkan` 未跑（oneAPI 环境未激活、无 VulkanSDK）；旧快照有 1 处既有 `unused variable: path` 告警 | confirmed（本轮 SSH 实测） |

### 1.4 sha1：Moore Threads MUSA（MTT S4000）

| 项 | 现状 | 等级 |
| --- | --- | --- |
| 硬件 | lspci 见 8 颗 Moore Threads `0327`；`mthreads-gmi` 枚举到 1 张 **MTT S4000 48GB**（49152 MiB），驱动 5.2.0-server，gmi 2.4.2；其余卡虚拟化未暴露 | confirmed（本轮实测） |
| MUSA 工具链 | MUSA toolkit 5.2.0（2026-06-02）/ mcc 5.2.0，clang/LLVM 工具链在 `/usr/local/musa/bin`；runtime `libmusa.so.1` 在位 | confirmed（本轮 `version.json` + 目录实测） |
| BLAS / DNN / 集合通信 | `libmublas.so.1.13.0` + `libmublasLt.so.1.13.0`；`libmudnn.so.3.4.0.0`；`libmccl.so.2.11.4`（MUSA 集合通信，对应 nccl） | confirmed（本轮库目录实测） |
| Rust / 仓 | rustc 1.100.0（`~/.cargo/bin`）；`/root/llm` 解压快照，无 `.git`；无独立 CUDA 目录，OpenCL 仅见 CL 兼容头 | confirmed（本轮实测） |
| 仓内测试（旧快照） | `export PATH=/usr/local/musa/bin:$PATH` + `cargo test --features musa --offline --lib device::driver` **4 passed**：`musa_map_is_config_driven` / `musa_production_assembly_wires_gpu_and_cpu` / `musa_matmul_matches_reference` 对拍一致；**缺** probe / real_handle / firmware / hgemm 测试项（旧快照未补 L3 探测与 f16 用例） | confirmed（本轮 SSH 实测） |

### 1.5 旧仓参考件（仅作接入参照，不直接拷贝运行库假设）

| 来源 | 可复用参考 | 教训 |
| --- | --- | --- |
| `/Users/fei/code/llm.u` | `backend/intel/sycl.rs`（Sycl 结构 + Intel OpenCL↔oneMKL 择优）、`ffi.rs`（typed 符号 `sycl_init/destroy/upload/gemm/download`，库解析 env>配置>平台默认）、`c/vitis.cc`（`-DLLM_BACKEND_SYCL` 段：`sycl::queue` gpu_selector + resident USM 三块，oneMKL `blas::gemm` 列主序 `C^T=B^T·A^T`，`q.wait` 同步）；feature `sycl` 隐含 `opencl`；配置 `[intel.gemm] prefer=auto min_gain=0.03`；仅 f32 SGEMM | 旧仓 `mkl_sycl_blas.dll` 缺失回退 OpenCL 时仍挂 Sycl 标签，易误记已验证；运行库手工放置未固化 |
| `/Users/fei/code/llm`（较新副本） | 实现已移除，仅剩 `shard/platform.rs` 归类 `("sycl", Gpu)` 与 testkit `e2e.rs` 厂商清单 | — |

## 2. 后端激活分层现状（L1–L5，r20 口径）

| 层级 | 口径 | 主仓现状 |
| --- | --- | --- |
| L1 编译接入 | feature / 依赖可编译；只证明源码分支可达 | 七主栈 feature 声明、`backends-all` 可编译（confirmed） |
| L2 档案 / 桥源码 | TOML 档案、FFI 类型、工厂、内核映射、桥实现静态在位 | 六栈工厂静态导出；ROCm 仅 HIP 探测 / 端口档案，无 L4 工厂（confirmed） |
| L3 本机上下文 | 测试 / 探针建立到设备 / 库的句柄 | 本轮 `--features metal-mps,opencl` 复测：Metal/OpenCL 探针枚举、真实句柄、固件报告通过；CUDA/MUSA/SYCL/Vulkan/ROCm 测试 `context().is_none() → return` 跳过（conditional） |
| L4 内核回读 | 厂商内核实际执行并回传 Host 对拍通过 | 本机 Metal MPS matmul/hgemm/softmax、OpenCL matmul/hgemm 对拍 reference 一致（本轮实测）；其余栈 unknown |
| L5 常驻设备 / 队列 | 常驻张量、队列生命周期、异步依赖、跨后端内存语义与一致性 / 性能证据 | 全部 unknown |

## 3. 五条待办解锁前置清单

### 3.1 A1 真实句柄与端到端对拍（phase2/wire · impact5/risk5 · blocking）

**环境前提**
- [x] 首条贯通栈选定：优先 CPU 参考栈（native reference）先把链路跑通对拍，不依赖真机；真机栈作为第二步回读句柄。A2（`bcb02d0`）已把 e2e 回路参考档回退从形状校验升级为 oracle 容差对账，主机参考栈对拍闭环。
- [x] 真机候选复测：本机 Metal（`--features metal-mps` 11 项 driver 测试全过：probe 枚举、real_handle registryID 非零、firmware Healthy、matmul/hgemm/softmax 对拍 reference 一致 + A6 close 四分支；本轮复测 `nextest` 633/8/0、default clippy 0、clang++ 21 在位、桥缓存命中）。远端三机**旧快照** L3/L4 已本轮 SSH 实测：region41 V100 CUDA 7 passed（12.6 库，对拍一致）、sha1 S4000 MUSA 4 passed（对拍一致）、Win A3000 CUDA 7 passed + UHD750 OpenCL 8 passed（对拍一致）；远端仓均落后本机 A6，**当前仓同步后须复测无回归**；Win SYCL/Vulkan、sha1 hgemm 尚未验证。
- [x] **CUDA 双机当前仓复测（#74）**：region41 V100（副本 `/root/llm-sync-20261202`）与 Win A3000（副本 `llm-sync-20261202`）同步当前仓后 default / cuda check 0 error，driver **8 passed / 0 failed**，桥产物与 5 符号在位，e2e gpu 阶段 `reason=None` 精确键命中、oracle all_matched。Win 根因：`cuda.toml` windows 段缺 vcvars env 致 nvcc 找不到 cl.exe（桥未编译、ctx 早退假通过），已补 vcvars64 env。双机 L5 缓冲族 / Foreign `opaque:0` 退出仍留续；sha1 MUSA、Win OpenCL/SYCL/Vulkan 当前仓复测未动工。
- [x] **MUSA 单机当前仓复测（#75）**：sha1 S4000（副本 `/root/llm-sync-20261202`，旧快照备份包在位）default / musa check 0 error，driver 初测 **5 passed / 0 failed**，`libmusa_bridge.so` 编译产出、sgemm/hgemm/host_unregister/dev 族 7 符号在位，e2e gpu `reason=None` mthreads 精确键命中、oracle all_matched。**#80 补齐探测族**：probe / real_handle / firmware 三件套按 cuda/metal 同构落地，sha1 真机 driver **8 passed / 0 failed**，e2e 1 passed 无回归。留续：L5 缓冲族/索引 GEMM、hgemm Rust 索引入参、Foreign `opaque:0` 退出留 D1 批。
- [x] **Win 多栈可达性复测（#76）**：副本 `llm-sync-20261202`。**OpenCL 真机接通**：driver **10 passed**（含 hgemm 对拍），e2e gpu `reason=None` intel 命中对拍。**SYCL 条件接通（非默认）**：oneAPI 2026.0 编译链可达，`sycl_bridge.dll` 编出、依赖 `sycl9.dll`+`mkl_sycl_blas.6.dll`；默认测试进程 PATH 不含 oneAPI bin → 桥装载失败 ctx 早退；外部 `setvars.bat` 注入运行库路径后桥装载 Some、matmul 对拍一致；仓内未接 DLL 目录搜索，不记默认接通。**Vulkan 桥接通**：系统 loader `vulkan-1.dll` 在位，`vulkan_bridge.dll` 导出 dev 族+`llm_sgemm`，`bridge_gpu()` 命中 `intel:0`（UHD750），四形状 vkSgemm 对拍一致，driver 5 passed。留续：SYCL 运行期库路径接入仓内装载逻辑；Vulkan A3000 侧选用与 L5 缓冲族；各栈 L5 缓冲族随 D1 批。

**接线前提**（在位能力与 G1–G9 缺口、S1–S5 子切片见 `phase2-a1-x2-metal-gap.md`；Rust↔桥 FFI 签名 / 所有权 / 待定裁决见 `phase2-a1-s1s3-ffi-contract.md`；行号级落码步骤 / 签名 / 门禁 / 回滚见 `phase2-a1-build-execution.md`）
- [~] `FrameworkAdapter::native_handle`（`device/framework.rs:143`）返回真实句柄，替换 `placeholder_handle`（`:514`）的 `NativeHandle::NULL`（`:131`）占位。A4（`b237b41`）已打通 adapter→driver 委托接缝；真机设备 / 队列对象句柄上提仍待 X2-G1（桥 `llm_queue` 导出 + 内核缓存队列位）。
- [~] 句柄打开 / 懒初始化 / 关闭 / Drop 释放路径完整，线程安全与早释护栏齐备（ADR-A1-003）。A5（`692d422`）落地 `NativeDriver::close` 默认幂等空实现；A6（`c442668`）贯通 destroy 注入链（`Bridge.destroy` 槽 + `native::destroy` + `VendorDriver.destroy` 注入 + `close` 覆写）；A7（`491ecea`）Metal 桥端 `llm_destroy` 复位登记表。剩余：`llm_queue` 队列句柄导出（D2 无读取方暂不落地）、close 后再取句柄回错误的早释护栏（G3）。
- [~] `StorageKind::Foreign { opaque }`（`storage.rs:131`）登记真实不透明句柄，替换 `opaque: 0` 占位（`:201`）；设备侧结果可回拷主机进 `TensorView`（ADR-A1-004；缺口 G4/G5/G6/G8）。A7 已贯通 `alloc/free/upload/download` 桥原语与 f32 输出上下行回环（缺符号直通降级）；A8（`3660f50`）f32 MatMul 已走 `sgemm_idx` 设备索引链路（upload→索引计算→download）。剩余：`Storage::foreign` 构造点、Foreign 输入直传、hgemm/softmax 索引入参，随 D1 常驻复用批同批落地。
- [ ] `Context`（`context.rs:13`）持有真实上下文 / 队列句柄；句柄不下沉中立 `ExecutionContext`，装配期由内核结构缓存（ADR-A1-002）。

**对拍基线前提**
- [x] 复用 `testkit/verify.rs`：`reference_dispatcher:22` / `dual_run:29` / `compare_outputs:42` / `all_matched:62` 作为 e2e 对拍 harness。A2 用于 Silu 参考回退对账；G7（`dc5371f`）续用同一设施对 gpu 厂商 MatMul 候选与 oracle 容差对账，未另造比对。

**解除标志（验收打勾）**
- [ ] `native_handle` 返回非 NULL 真实句柄；打开 / 关闭 / 析构完整。
- [~] 至少一条链路 Context → Dispatcher → Kernel → TensorView 贯通并对拍通过。主机参考链 A2 已闭环；G7（`dc5371f`）生产链 gpu 回路贯通 metal-mps apple 精确键选核 → VendorKernel `forward` → 回读张量与 oracle 容差对账一致（default 无 feature 记 skip，不伪造命中）；其余后端栈随远端接入复测。
- [ ] 占位命中清零（placeholder / NULL / Foreign 不透明存储退出生产路径）。

### 3.2 A3 单态轨 ↔ 擦除视图装配桥（phase2/wire · impact4/risk4）

**环境前提**
- [ ] 不依赖真机；可先在 CPU 参考栈验证类型装配（`CpuTensor` 桩在位，`tensor.rs:293`）。

**接线前提**
- [ ] 桥接适配器：`KernelOp<B,E>`（`prof/operator.rs:234`，`forward:239`）适配成擦除 `Operator`（`contract.rs:97`，`forward:110`）；`LayerCore<B,E>`（`nn/layer.rs:66`）适配成 `Layer`（`:24`，`forward_one:50`）入注册表。
- [ ] 张量双向成套：`B::Tensor<E>` 经 `BackendTensorLike`（`tensor.rs:154`）上抬为 `TensorView`；补下沉构造 `TensorView → B::Tensor<E>` 成套路径。
- [ ] 桥边界挂形状 / dtype 断言；装配在唯一入口 `assemble_dispatcher`（`pipeline.rs:44`）登记。

**解除标志**
- [ ] 单态轨经桥适配成擦除 Operator/Layer 入注册表；调用方不再手写视图转换。
- [ ] `Backend::Tensor<E>` 转 TensorView 成套且带形状 / 精度断言。

### 3.3 E1 归一化 eps 下沉（phase2/wire · impact2/risk1）

**依赖前提**
- [ ] A3 属性通道贯通：eps 经 OpKey / 层字段穿过装配桥到达内核。

**接线前提**
- [ ] 类型口径在桥层统一：层字段 f32（`nn/layers.rs:579/587`）与 reference f64 常量（`reference.rs:454` `DEFAULT_NORM_EPS`）之间的转换在桥层裁决，不 `as f32` 直转（clippy `cast_precision_loss` 禁 allow），不改 reference 数值语义。
- [ ] 层 `eps` 字段（`layers.rs:85`）写进前向到达内核；属性表可观测面（`:94`）已就位，缺的是传输通道。

**解除标志**
- [ ] 缺省 ε 收口单一常量；eps 由 OpKey / 层字段传入装配桥；层 eps 到达内核。

### 3.4 D1 消除每跳双物化（phase3/perf · impact5/risk4）

**基线前提**
- [ ] 计数分配器独立 testkit bin 基线通道已通（9 夹具 200 轮分配计数在档）；池化 / 跨块分配属 P2 接线边界（`storage.rs:3` 注释：骨架期不经池中转）。

**接线前提**
- [ ] `Context` 持有按形状 / dtype 缓存的 Storage 池；同形状同 dtype 输出复用上游 / 池缓冲。
- [ ] 输出算子支持 `&mut [E]` 原地写出；新增路径与分配路径对拍一致。

**解除标志（须取证）**
- [ ] 不再每跳新建 Storage / Arc；单跳分配次数 counting allocator 实测下降 ≥50%。
- [ ] 原地写出对拍结果与基线一致；复用缓冲别名 / 生命周期 / 跨跳形状失配 / 线程安全护栏齐备。

### 3.5 D4 热路径去重与缓冲复用（phase3/perf · impact3/risk2）

**基线前提**
- [ ] bench lat/thr 归档（32 条）与独立 bin 计数基线通道已通；骨架期每 OpKey 候选稀少，重排无可测收益，不提前优化。

**接线前提**
- [ ] 选核 `ordered`（`registry.rs:479`）：策略位次与输入无关，可按 OpKey 派生一次复用；`autotune_cost(inputs)` 依赖输入，不可整体缓存。
- [ ] 调度器 `running.drain(..)`（`engine/scheduler.rs:86`）原地分区替代重建；`waiting` 策略排序（`:102/:109`）为策略必需，保留。
- [ ] top-p `nucleus_mask`（`engine/sampler.rs:200`）排序是累计概率的语义必需，保留幸存集排序。

**解除标志（须取证）**
- [ ] 选核有序候选按 OpKey 复用、不每次 run 重排；原地分区替代 drain 重建。
- [ ] 每条改动附计数 / bench 取证；基线接通前不报提速倍数。

## 4. 动工顺序与依赖

```text
A1 真机/参考栈句柄与执行链路贯通
   └─→ A3 单态轨 ↔ 擦除视图装配桥（需真实 Context / 句柄 / 后端张量）
          └─→ E1 eps 属性下沉（属性通道走 A3 的桥）

D1 缓冲池 / 原地写出 ──┐
                       ├─ 共享缓冲池设计，待 phase2 链路贯通 + 计数/bench 基线取证
D4 热路径去重复用 ─────┘
```

- 建议顺序：**A1 → A3 → E1 → D1 / D4**。
- A1 可先在 CPU 参考栈闭合对拍，再上真机；A3 可在参考栈先行验证类型接缝；E1 随 A3 属性通道落地；D1/D4 等链路可跑、基线可测后再动热路径。

## 5. 不臆断声明

- region41 / sha1 / Win 本轮已在**旧快照**上离线编译本仓并跑通 L3 探针 + L4 matmul 回读对拍（见 §1.2–1.4 实测行）；但这些快照落后本机 A6 之前，**不代表当前仓接线状态**，且 L5 设备缓冲（alloc/free/upload/download/Foreign 登记）在所有远端栈均未落地。接入当前代码前须先备份旧快照并同步 src/.cargo/device/Cargo.toml/Cargo.lock/成员目录，同步后在目标机复测无回归。**进展（#74/#75/#76）**：region41 V100 与 Win A3000 CUDA、sha1 S4000 MUSA 已按此边界完成当前仓同步复测（副本目录、旧快照保留、check 0 error、driver passed、e2e gpu 命中对拍）；Win OpenCL 真机接通、Vulkan 桥对拍一致、SYCL 条件接通（运行期库路径待接入），均已在当前仓副本复测。
- 除 r20 与本轮旧快照已观测的 Metal / OpenCL / CUDA / MUSA L4 条件路径外，各栈 L4 f16 回读、L5 常驻队列与缓冲、异步同步、数值边界与性能均为 `unknown`，动工前须在目标机复测并留日志。
- 环境表中标 `memory` 的库版本 / 设备能力可能已漂移，不得作为已验证结论引用；接入前以目标机 `sycl-ls` / `clinfo` / `nvidia-smi` / Vulkan 枚举与实际加载结果为准。
- 本清单是动工前置核对表，不替代台账 `agent.toml` 的 accept / touches / gate 定义；条目口径冲突以台账为准。
