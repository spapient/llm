# A1 真机批 · 远端三机多栈接入路线图

> 状态：盘点定稿；**远端生产接入未动工**。本图把 region41（CUDA V100）、sha1（MUSA S4000）、Win（CUDA A3000 + OpenCL UHD750 + SYCL/Vulkan）三台远端机的接入现状、依赖顺序、逐栈缺口、同步方案与批次归属固化为可核对清单。
> 实测基准：本轮（2026-12-02）SSH BatchMode 短超时实证；远端均为**落后本机 A6 之前**的非 git 旧快照，旧快照通过结论不代表当前仓接线状态。
> 红线沿用：不加依赖；测试只用自研 rstest；不改 `reference.rs` 数值语义与既有断言；禁 `#[allow]` 压 dead_code；逐批独立 ship 可回滚；缺库 / 缺符号栈不得标已接通。

## 1. 本轮实测现状矩阵（旧快照 offline）

| 机 / 栈 | 设备 | 工具链（本轮实测） | 旧快照 `cargo test --offline --lib device::driver` | 未验证 / 缺口 |
| --- | --- | --- | --- | --- |
| region41 · cuda | V100-SXM2-32GB，sm70，32GB，驱动 580.105.08 | `/usr/local/cuda`→cuda-12.6（cudart 12.6.77 / cuBLAS 12.6.4.1 / nvcc 12.6.85）；rustc/cargo 1.100.0 在 `~/.cargo/bin`；registry 离线缓存在位 | **7 passed**：probe 枚举 / real_handle / firmware / production assembly / `cuda_matmul_matches_reference` 对拍一致；桥现场编译（nvcc+cuBLAS 12.6）成功 | L5 缓冲族（alloc/free/upload/download）未落地；无 hgemm 用例；sm70 运行库必须 12.6（13.0 cuBLAS `13.1.1.3` `cublasCreate` 返回 status=8 NOT_SUPPORTED） |
| sha1 · musa | MTT S4000 48GB，驱动 5.2.0-server，gmi 2.4.2 | MUSA toolkit 5.2.0 / mcc 5.2.0（`/usr/local/musa/bin`）；libmublas 1.13.0 + mublasLt / libmudnn 3.4.0.0 / libmccl 2.11.4；rust 1.100.0 | **4 passed**：`musa_map_is_config_driven` / `musa_production_assembly_wires_gpu_and_cpu` / `musa_matmul_matches_reference` 对拍一致 | 旧快照**缺** probe / real_handle / firmware / hgemm 测试项；L5 缓冲族未落地 |
| Win · cuda | RTX A3000 12GB，sm86；i7-11700；驱动 621.14 | nvcc 13.3 V13.3.33；`lib\x64` cublas/cublasLt/cufft/curand/cusolver/cusparse/NPP/nvjpeg 在位，**缺 cudnn/nccl**；rustc/cargo 1.100.0-nightly | **7 passed**：probe 枚举 / real_handle / firmware / production assembly / `cuda_matmul_matches_reference` 对拍一致；13.3 在 sm86 正常 | L5 缓冲族未落地；旧快照 1 处既有 `unused variable: path` 告警（非 error） |
| Win · opencl | Intel UHD750（NEO GPU）+ i7-11700 CPU×2；无 NVIDIA OpenCL | `OpenCL.dll` 在 System32 与 msys64 ucrt64；NEO ICD 在位；clblast/clblas 未装 | **8 passed**：枚举 / library loaded / probe / real_handle / firmware / production assembly / `opencl_matmul_matches_reference` 对拍一致 | L5 缓冲族未落地；仅 UHD750 + CPU 设备 |
| Win · sycl | UHD750（Level-Zero + OpenCL 后端） | oneAPI 2026.0；oneMKL 库在位（mkl_blas95_lp64/ilp64、mkl_sycl_blas_dll.lib）；**oneDNN 缺**；`icx-cl`/`sycl-ls` **不在默认 PATH** | 未跑（环境未激活） | 须先 source oneAPI 环境脚本使编译器 / 枚举器可达；旧仓教训：mkl_sycl_blas 缺失回退 OpenCL 时不得仍挂 Sycl 标签记已验证 |
| Win · vulkan | UHD750 + A3000 | loader / `vulkaninfo` 在位；**无 VulkanSDK** | 未跑 | 仅 loader 枚举；L4 vkSgemm 对拍待 SDK |
| rocm | 无 Linux / Win 真机 | — | — | 保持 `framework.toml` placeholder，不排接入批次 |

> 本机 macOS aarch64（M5 Pro，Metal 4 / MPS / MPSCNNGraph）为 A1 首栈，基线 `--features metal-mps` driver **11 passed**，不在本图远端范围。

## 2. 接入依赖顺序（不可倒置）

1. **本机 Metal 模板闭环**（A1 主线，进行中）：S3a 桥登记表 + alloc/free → S3b upload/download → S4 VendorKernel 设备张量进出 → S5 占位清零回归 + testkit gpu 回路。契约定稿见 `phase2-a1-s1s3-ffi-contract.md`、`phase2-a1-s3a-device-buffer-plan.md`、`phase2-a1-build-execution.md`。
2. **同构栈推广**：模板契约（Bridge 槽类型表、`Storage::foreign`、VendorKernel 进出接缝）复用到 cuda / musa / opencl 栈桥与对应桥档案导出；Rust 侧槽位复用 A1 已落地结构，不重复预埋。
3. **远端同步 + 复测**：同步当前仓 → 离线编译 → 先跑既有 L3/L4 对拍确认无回归 → 再上 L5 缓冲回环与 e2e gpu 对拍。

**dead_code 约束**：任一缓冲槽（alloc/free/upload/download/queue）在远端栈落地时必须同批有本机或远端读取方；不得为远端预埋无消费方休眠槽（避免重蹈 dead_code 预埋红线）。queue 槽是否落地沿用 D2：无读取方则本批不落地，留 accept#1 队列句柄上提同批补。

## 3. 逐栈缺口与前置条件

### 3.1 CUDA · region41（V100 sm70）
- 运行库硬约束：链 CUDA **12.6**；`/usr/local/cuda` 软链已指向 cuda-12.6；编译前 `export PATH=/usr/local/cuda/bin:$PATH`。`cuda-13.0` 目录保留未删，勿让链接 / 运行库指向 13.0（sm70 cuBLAS `cublasCreate` status=8）。
- 桥档案 `cuda.toml` 现仅 `llm_cap_flags/dev_count/dev_handle/dev_name/sgemm`；推广补 `llm_alloc/free/upload/download`（`cudaMalloc` / `cudaMemcpy` H2D、D2H），索引 i64 / `-1` 失败口径与 Metal 模板一致。
- 无 hgemm 用例：首版 f32 SGEMM 对齐现状；f16 列为后续增量。
- 系统 `/usr/lib` 另有 cuDNN9 全套与 `libnccl.so.2`（非 CUDA 目录），本批不启用 cudnn/nccl 子能力。

### 3.2 CUDA · Win（A3000 sm86）
- nvcc 13.3 在 sm86 实测可编译、matmul 对拍一致；13.x 运行库版本约束仅适用 sm70，sm86 不强制回 12.6。
- 桥档案补同 3.1 缓冲族；缺 cudnn/nccl，`cuda-cudnn`/`cuda-nccl` feature 本批不接。
- 旧快照既有 `unused variable: path` 告警在同步当前仓后复核是否消除。

### 3.3 MUSA · sha1（S4000）
- 编译前 `export PATH=/usr/local/musa/bin:$PATH`；桥档案 `musa.toml` 现有 sgemm + hgemm + host_unregister，推广补 `llm_alloc/free/upload/download`（`musaMalloc` / `musaMemcpy` H2D、D2H）。
- 测试补齐：旧快照缺 probe / real_handle / firmware 与 hgemm 对拍用例，同步当前仓后按 cuda/metal 同构补 L3 探测族与 f16 用例。
- libmudnn / libmccl 在位，本批不启用 DNN / 集合通信。

### 3.4 OpenCL · Win（UHD750 NEO）
- 桥档案 `opencl.toml` 现有 sgemm + hgemm；推广补缓冲族（`clCreateBuffer` / `clEnqueueWriteBuffer` / `clEnqueueReadBuffer`，事件同步口径对齐模板）。
- 设备面：仅 UHD750 GPU + CPU×2，无 NVIDIA OpenCL；对拍目标限定 NEO GPU。

### 3.5 SYCL · Win（可达性先行）
- 先激活 oneAPI 环境（source `setvars.sh`/`setvars.bat` 等效脚本），使 `icx-cl` / `sycl-ls` 入 PATH，再枚举 L0 UHD750 + OpenCL 后端。
- oneMKL blas 在位可接 `mklSgemm`；oneDNN 缺，DNN 角色本批不接。
- 旧仓 SYCL 教训（归档 `/Users/fei/code/llm.u`）：`mkl_sycl_blas.dll` 缺失回退 OpenCL 时仍挂 Sycl 标签易误记已验证；缺库 / 缺符号栈在台账与 `framework.toml` 保持 placeholder，不得标接通。

### 3.6 Vulkan · Win
- 无 VulkanSDK，首版仅核验 loader 双设备枚举；L4 `vkSgemm` 对拍与缓冲族待 SDK 到位后排期。

## 4. 仓同步方案与备份边界

- **现状**：远端 `/root/llm`（region41/sha1）、`C:\Users\fei\llm-verify` 等（Win）均为解压快照，无 `.git`；driver.rs 行数 / destroy 计数落后本机 A6 之前。
- **备份**：覆盖旧快照前先打包留存带时间戳副本（Linux `tar`、Win `.zip`），旧目录不删除，仅新增同步副本目录，便于回滚对照。
- **同步清单**：`src/`、`.cargo/device/`、`Cargo.toml`、`Cargo.lock`、`xtask/`、`testkit/`、`agent/`、`docs/`；`target/` 构建缓存可保留（哈希命中加速）或清空重建。
- **离线依赖**：远端 registry 缓存在位；`Cargo.lock` 随仓同步；依赖漂移导致 `--offline` 解析缺包时，回本机核对 vendor / feature 后再推。
- **不覆盖**：远端环境变量 / PATH 约定；旧仓参考件 `/Users/fei/code/llm.u` 仅本机参照，不回传远端。
- **顺序**：同步后先跑既有栈 driver 测试确认无回归，再上 L5 缓冲回环与 e2e 对拍。

## 5. 批次切分与台账归属

- **本机 Metal 模板**：生产 `.rs` 归 A1（`driver.rs` + `storage.rs` 同条目，同文件不可拆）；`metal.toml` 桥档案独立 chore commit；testkit gpu 对拍另立 phase2 wire 条目（`testkit/src/e2e.rs` 或 `verify.rs`）。
- **远端栈推广**：每栈栈桥 `.rs` 改动复用 A1 槽位结构，归对应 wire 条目；桥档案 `.toml` 独立 chore；远端实测日志 / 对拍结论回填本图与 `phase2-unblock-checklist.md` 环境表。
- **远端同步部署**：远端无 git，不进 `agent ship` 的 `.rs` add 门禁；接入结论以目标机实测日志为准，不以旧快照或本机推断代填。

## 6. 风险护栏

- 旧快照 L3/L4 通过仅证明环境链路（编译器 / 运行库 / 设备枚举 / 桥装载 / GEMM 回读）可行；**当前仓** L5 接线状态须同步后复测。
- 缺库 / 缺符号 / 回退到别栈实现时，栈标签与接通状态据实标注，不沿用 Sycl 旧仓误记教训。
- sm70（region41）运行库版本硬约束 12.6；sm86（Win）不套用该约束。
- 不改 `reference.rs` 数值语义与既有断言；不加第三方依赖；新增休眠设施禁止 `#[allow(dead_code)]` 压告警。
- L5 首版口径（定稿）：alloc 返回桥内登记表索引 `i64`（非负有效、`-1` 失败）；Foreign Drop 首版**不挂 free**；libloading 族槽位 `None` 降级；裸 `as f32` 触 `cast_precision_loss` 须规避。

## 7. 验收勾选（每栈接入完成后回填）

- [ ] 旧快照已打包备份；当前仓代码 + lock 同步到位，`--offline` 解析 0 error。
- [ ] 既有 L3 枚举 + L4 matmul 对拍在当前仓无回归。
- [ ] 桥档案 `alloc/free/upload/download` 导出在位；Rust 槽有读取方；缓冲回环 `alloc→upload→download` 逐元素一致；未知索引 / 越界返错误码。
- [ ] e2e：Context → Dispatcher → Kernel → TensorView 贯通，oracle CPU 参考档 `compare_outputs/all_matched` 容差对账通过。
- [ ] 占位 / NULL / Foreign `opaque:0` 退出该栈生产路径；缺符号槽 `None` 降级路径有测试覆盖。
