# A1 真机批 · 远端三机多栈接入路线图

> 状态：**CUDA 双机 + MUSA 单机已接当前仓复测**（region41 V100、Win A3000 CUDA + sha1 S4000 MUSA，L3 枚举 / L4 厂商 BLAS 对拍 / e2e gpu 精确键对拍均闭合）；Win OpenCL/SYCL/Vulkan 未动工。本图把 region41（CUDA V100）、sha1（MUSA S4000）、Win（CUDA A3000 + OpenCL UHD750 + SYCL/Vulkan）三台远端机的接入现状、依赖顺序、逐栈缺口、同步方案与批次归属固化为可核对清单。
> 实测基准：旧快照（2026-12-02 盘点）SSH BatchMode 短超时实证，远端均为**落后本机 A6 之前**的非 git 快照，旧快照通过结论不代表当前仓接线状态；当前仓复测副本见 §3.1 / §3.2，结论以目标机实测日志为准。
> 红线沿用：不加依赖；测试只用自研 rstest；不改 `reference.rs` 数值语义与既有断言；禁 `#[allow]` 压 dead_code；逐批独立 ship 可回滚；缺库 / 缺符号栈不得标已接通。

## 1. 本轮实测现状矩阵（旧快照 offline）

| 机 / 栈 | 设备 | 工具链（本轮实测） | 旧快照 `cargo test --offline --lib device::driver` | 未验证 / 缺口 |
| --- | --- | --- | --- | --- |
| region41 · cuda | V100-SXM2-32GB，sm70，32GB，驱动 580.105.08 | `/usr/local/cuda`→cuda-12.6（cudart 12.6.77 / cuBLAS 12.6.4.1 / nvcc 12.6.85）；rustc/cargo 1.100.0 在 `~/.cargo/bin`；registry 离线缓存在位 | **7 passed**：probe 枚举 / real_handle / firmware / production assembly / `cuda_matmul_matches_reference` 对拍一致；桥现场编译（nvcc+cuBLAS 12.6）成功 | L5 缓冲族（alloc/free/upload/download）未落地；无 hgemm 用例；sm70 运行库必须 12.6（13.0 cuBLAS `13.1.1.3` `cublasCreate` 返回 status=8 NOT_SUPPORTED） |
| sha1 · musa | MTT S4000 48GB，驱动 5.2.0-server，gmi 2.4.2 | MUSA toolkit 5.2.0 / mcc 5.2.0（`/usr/local/musa/bin`）；libmublas 1.13.0 + mublasLt / libmudnn 3.4.0.0 / libmccl 2.11.4；rust 1.100.0 | 旧快照 **8 passed**：probe 枚举 / real_handle / firmware / map / production assembly / `musa_matmul_matches_reference` 对拍一致 | L5 缓冲族五符号与 `llm_sgemm_idx` 桥档案、回环/索引用例已同构回填，本机 check/clippy 绿；真机缓冲回环 + sgemm_idx 索引链路对拍待 sha1 新副本复测；hgemm 符号在位但 Rust 索引入参未接；softmax 走 reference 兜底（muBLAS 不覆盖、红线不手写 kernel） |
| Win · cuda | RTX A3000 12GB，sm86；i7-11700；驱动 621.14 | nvcc 13.3 V13.3.33；`lib\x64` cublas/cublasLt/cufft/curand/cusolver/cusparse/NPP/nvjpeg 在位，**缺 cudnn/nccl**；rustc/cargo 1.100.0-nightly | **9 passed**：probe 枚举 / real_handle / firmware / map / production assembly / `cuda_matmul_matches_reference`(Sgemm) / `cuda_hgemm_matches_reference`(Hgemm) / `cuda_buffer_roundtrip`(alloc→upload→download→free) / `cuda_sgemm_idx_matches_reference`(设备索引 GEMM)；13.3 在 sm86 `cublasCreate` 正常（无 sm70 NOT_SUPPORTED）；导出表核实缓冲族五符号 + sgemm/hgemm/sgemm_idx 在位 | softmax 未接桥：cuBLAS 不覆盖、缺 cuDNN、红线不手写 kernel，走 reference 兜底；既有 `unused variable: path` 告警（非 error，平台 cfg 差异） |
| Win · opencl | Intel UHD750（NEO GPU）+ i7-11700 CPU×2；无 NVIDIA OpenCL | `OpenCL.dll` 在 System32 与 msys64 ucrt64；NEO ICD 在位；clblast/clblas 未装 | **10 passed**：枚举 / library loaded / probe / real_handle / firmware / map / production assembly / `opencl_matmul_matches_reference` / `opencl_buffer_roundtrip`(alloc→upload→download→free) / `opencl_sgemm_idx_matches_reference`(设备索引 GEMM)；新缓存 `0125ab4068907a80` 导出表核实设备族 4 + `sgemm/hgemm/sgemm_idx` + 缓冲族 5 共 12 符号 | softmax 走 reference 兜底（无厂商 DNN C ABI，红线不手写 kernel）；仅 UHD750 + CPU 设备 |
| Win · sycl | UHD750（OpenCL 后端枚举 2 枚，无 level-zero）+ i7-11700 | oneAPI 2026.0（icx-cl Build 20260331）；oneMKL mkl_sycl_blas/mkl_sycl/mkl_core/mkl_tbb_thread/tbb/sycl 在位；**oneDNN/cuDNN 缺**；编译器经 run.cmd 注入 D 盘 vcvars64 + setvars.bat 可达 | **9 passed**：probe 枚举 / real_handle / firmware / map / production assembly / `sycl_matmul_matches_reference`(oneMKL Sgemm) / `sycl_hgemm_matches_reference`(half) / `sycl_buffer_roundtrip`(shared USM alloc→upload→download→free) / `sycl_sgemm_idx_matches_reference`(设备索引 GEMM)；新缓存 b3431af963557fd3 导出表核实 `llm_sgemm_idx` 在位 | softmax 未接桥：oneMKL 不覆盖、缺 oneDNN、红线不手写 kernel，走 reference 兜底；仅 OpenCL 后端 shared USM 直访回环通过 |
| Win · vulkan | UHD750 + A3000 | loader / `vulkaninfo` 在位；**无 VulkanSDK** | 未跑 | 仅 loader 枚举；L4 vkSgemm 对拍待 SDK |
| rocm | 无 Linux / Win 真机；无 AMD GPU / 海光 DCU | 无 ROCm/HIP 运行库、无 rocBLAS、无 hipcc | L3：libloading 枚举骨架（`hipGetDeviceCount`/`hipDeviceGetName`），无设备 `context()` 返 None；`framework.toml` placeholder | L4 rocBLAS 桥接口契约预留于 `rocm.toml`（`hipMalloc`/`hipFree`/`hipMemcpy` + `rocblasSgemm` 列主序 1-based 对换 + 统一五符号/`sgemm_idx`）；满足 Linux + AMD/DCU + ROCm + rocBLAS 前置条件前不回填算子符号、不预埋未验证 kernel；softmax 走 reference 兜底 |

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
- **当前仓复测（#74，副本 `/root/llm-sync-20261202`，旧 `/root/llm` 保留未删，备份包 `/root/llm-backup-20261202-054710.tar.gz`）**：driver.rs 3450 行 / members xtask-testkit-agent / package `llm` 与本机一致；`cargo check --workspace` 与 `--features cuda` 均 0 error（cudarc 0.19.10 / libloading 0.9.1 编入）；`cargo test --features cuda --lib device::driver` **8 passed / 0 failed**；桥 `libcuda_bridge.so` 现场编译产出（nvcc 12.6.85 + gcc），`nm -D` 导出 `llm_dev_count/dev_name/dev_handle/cap_flags/sgemm`；枚举 Tesla V100-SXM2-32GB sm70 32768 MiB、驱动 580.105.08；`cuda_matmul_matches_reference` 经桥 `llm_sgemm`→cuBLAS 12.6.4.1 对拍一致（主机指针上下行）。testkit e2e `--features llm/cuda` 1 passed，gpu 阶段 `reason=None`（nvidia 精确键命中，非 skip），oracle 对账 all_matched。留续：L5 缓冲族 `alloc/free/upload/download` 与 `sgemm_idx` 未回填；Foreign `opaque:0` 未退出；无 hgemm 用例。

### 3.2 CUDA · Win（A3000 sm86）
- nvcc 13.3 在 sm86 实测可编译、matmul 对拍一致；13.x 运行库版本约束仅适用 sm70，sm86 不强制回 12.6。
- 桥档案补同 3.1 缓冲族；缺 cudnn/nccl，`cuda-cudnn`/`cuda-nccl` feature 本批不接。
- 旧快照既有 `unused variable: path` 告警在同步当前仓后复核是否消除。
- **编译环境根因与修复（#74）**：nvcc 在 Windows 以 MSVC `cl.exe` 作主机编译器；`cuda.toml` 原 `[build.windows]` 未注入 vcvars，`cl.exe` 不在 PATH → `nvcc fatal: Cannot find compiler 'cl.exe' in PATH` → 桥 `.dll` 编译失败 → `bridge`/`ctx` 降级 `None`，测试 `context().is_none()` 早退记 ok（假通过，非真机接通）。已在 `[build.windows]` 补 `env = call "<VS18 BuildTools>\VC\Auxiliary\Build\vcvars64.bat"`，与 opencl/vulkan 同口径；MSVC 工具集 14.51.36231 在 `D:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools`。
- **当前仓复测（#74，副本 `C:\Users\fei\llm-sync-20261202`，旧 `llm-verify` 2870 行保留未删）**：driver.rs 3450 行 / members / package `llm` 与本机一致；default 与 `--features cuda` check 0 error；`cargo test --features cuda --lib device::driver` **8 passed / 0 failed**；桥 `cuda_bridge.dll` 由仓内 env 自包含首次编译产出（vcvars x64 初始化 → nvcc 13.3），dumpbin 导出 `llm_dev_count/dev_name/dev_handle/cap_flags/sgemm`；枚举 RTX A3000 12GB Laptop sm86 12288 MiB、驱动 621.14；`cuda_matmul_matches_reference` 经桥 `llm_sgemm`→cuBLAS 对拍一致。testkit e2e `--features llm/cuda` 1 passed，gpu 阶段 `reason=None`（nvidia 精确键命中，非 skip），oracle 对账 all_matched。
- **跨平台 lint 定性**：`storage.rs:279 mmap_block(path)` 的 `unused variable: path` 告警是 cfg 平台差异——`#[cfg(unix)]` 分支使用 `path`（macOS/Linux 不触发），`#[cfg(not(unix))]` 分支仅返回 Err 不用参数（Win 触发）；非代码回归缺陷，留跨平台 lint 批次统一处置。另：nightly cargo 报 `unused manifest key lints.cargo`，stable 不认/不触发，本机 stable 无此告警。留续：L5 缓冲族与 `sgemm_idx` 未回填；Foreign `opaque:0` 未退出。

### 3.3 MUSA · sha1（S4000）
- 编译前 `export PATH=/usr/local/musa/bin:$PATH`；桥档案 `musa.toml` 现有 sgemm + hgemm + host_unregister，推广补 `llm_alloc/free/upload/download`（`musaMalloc` / `musaMemcpy` H2D、D2H）。
- 测试补齐：probe / real_handle / firmware L3 探测族已按 cuda/metal 同构落地（#80，sha1 真机通过）；hgemm 对拍用例待 Rust 索引入参接通后补。
- libmudnn / libmccl 在位，本批不启用 DNN / 集合通信。
- **当前仓复测（#75，副本 `/root/llm-sync-20261202`，旧 `/root/llm` 保留未删，备份包 `/root/llm-backup-20261202.tar.gz`）**：driver.rs 3450 行 / members / package `llm` 与本机一致；default 与 `--features musa` check 0 error（libloading 0.9.1 编入）；`cargo test --features musa --lib device::driver` **5 passed / 0 failed**（cpu + vendor close + 3 musa）；桥 `libmusa_bridge.so` 现场编译产出（mcc 5.2.0 / clang 14），`nm -D` 导出 `llm_dev_count/dev_name/dev_handle/cap_flags/sgemm/hgemm/host_unregister`；枚举 MTT S4000 48GB、驱动 5.2.0-server / gmi 2.4.2；`musa_matmul_matches_reference` 经桥 `llm_sgemm`→muBLAS 1.13.0 对拍一致。testkit e2e `--features llm/musa` 1 passed，gpu 阶段 `reason=None`（mthreads 精确键命中，非 skip），oracle 对账 all_matched。留续：L5 缓冲族与 `sgemm_idx` 桥导出未回填；hgemm 符号在位但 Rust 索引入参未接；Foreign `opaque:0` 未退出。**#80 复测**：L3 探测族 `probe / real_handle / firmware` 已按 cuda/metal 同构补齐，sha1 真机 driver **8 passed / 0 failed**（含三件套真机 Some 执行：枚举 S4000、句柄非零、固件版本 MUSA / Healthy），e2e 1 passed 无回归。

### 3.4 OpenCL · Win（UHD750 NEO）
- 桥档案 `opencl.toml` 已回填缓冲族：登记表 `LlmEntry{Buf buf; size_t bytes; bool alive}`（释放位留作空位复用），`llm_alloc/free/upload/download/destroy` + `llm_sgemm_idx`；`clCreateBuffer` 按字节建 `cl_mem`，上下行阻塞 `clEnqueueWriteBuffer`/`ReadBuffer`，索引版 GEMM 直取三枚登记缓冲，选核 / 绑参 / 提交复用 `select_kernel`/`set_gemm_args`/`launch_gemm` 同一辅助。
- 设备面：仅 UHD750 GPU + CPU×2，无 NVIDIA OpenCL；对拍目标限定 NEO GPU。
- **当前仓复测（#76，副本 `llm-sync-20261202`）**：`--features opencl` check 0 error；driver **10 passed / 0 failed**（map / library loaded / probe 枚举 / real_handle / firmware / hgemm / production / matmul 对拍）；桥 `opencl_bridge.dll` 编译产出；testkit e2e `--features llm/opencl` 1 passed，gpu 阶段 `reason=None`（intel 精确键命中），oracle all_matched。留续：L5 缓冲族未落地。
- **#72 复测（2026-12-04，副本 `llm-sync-20261204`）**：`--features opencl` check/clippy 0 error；driver **10 passed / 0 failed**，新增 `opencl_buffer_roundtrip`（alloc→upload→download→free，f32 16 元素一致）与 `opencl_sgemm_idx_matches_reference`（3×4×2 sin/cos，三登记缓冲索引 GEMM，download 对账 `host::matmul`）；桥 `opencl_bridge.dll`（cl `/LD`，无 OpenCL.lib）现场编译，缓存 `%TEMP%\llm-native\opencl\0125ab4068907a80\`，dumpbin 导出 12 符号（设备族 4 + sgemm/hgemm/sgemm_idx + 缓冲族 5）；Rust 契约回归 `native_bridge_buffer_symbols_present` 栈表纳入 opencl。边界：无 softmax 桥（reference 兜底）；仅 UHD750 + CPU 设备。

### 3.5 SYCL · Win（可达性先行）
- 先激活 oneAPI 环境（source `setvars.sh`/`setvars.bat` 等效脚本），使 `icx-cl` / `sycl-ls` 入 PATH，再枚举 L0 UHD750 + OpenCL 后端。
- oneMKL blas 在位可接 `mklSgemm`；oneDNN 缺，DNN 角色本批不接。
- 旧仓 SYCL 教训（归档 `/Users/fei/code/llm.u`）：`mkl_sycl_blas.dll` 缺失回退 OpenCL 时仍挂 Sycl 标签易误记已验证；缺库 / 缺符号栈在台账与 `framework.toml` 保持 placeholder，不得标接通。
- **当前仓复测（#76，条件接通，非默认接通）**：oneAPI 2026.0 装于 `C:\Program Files (x86)\Intel\oneAPI`，`setvars.bat` 在位；注入环境后 `icx-cl.exe` / `sycl-ls.exe` 可达，枚举 Level-Zero GPU（UHD750 12.1.0）+ OpenCL GPU UHD750 + CPU×2。桥 `sycl_bridge.dll` 经 icx-cl 2026.0 编译产出，依赖 `sycl9.dll`（compiler/bin）+ `mkl_sycl_blas.6.dll`（mkl/bin），导出 dev 族 + `llm_sgemm`。**根因**：默认测试进程 PATH 不含 oneAPI bin，桥运行期依赖解析失败 → `context()` None → matmul/production 早退假通过（探针 `SYCL_CTX_NONE_SKIP`）；外部 `call setvars.bat` 注入 PATH 后桥装载 `SYCL_CTX_SOME`，matmul 经 oneMKL SYCL 对拍一致。仓内 native 装载逻辑尚未把 oneAPI compiler/mkl bin 加入 DLL 搜索路径，**故 SYCL 栈标「编译链可达、注入运行库路径后接通」，不在默认环境记已接通**；运行期库路径接入列为后续改造。

### 3.6 Vulkan · Win
- 无 VulkanSDK，首版仅核验 loader 双设备枚举；L4 `vkSgemm` 对拍与缓冲族待 SDK 到位后排期。
- **当前仓复测（#76）**：系统 loader `vulkan-1.dll` 在 System32 在位；桥 `vulkan_bridge.dll` 依赖 `vulkan-1.dll` + KERNEL32，编译产出、导出 dev 族 + `llm_sgemm`；`bridge_gpu()` 接通 `intel:0`（UHD750），matmul 四形状（2×2、3×5×7、127×129×33、128×64×64）`vkSgemm` 对拍 reference 一致，driver 5 passed / 0 failed。桥 source 自包含内嵌着色器，未依赖外部 SDK 编译产物。留续：L5 缓冲族；A3000 侧 Vulkan 设备选用未专项核验。
- **缓冲族 + 索引链路闭环（#77）**：Vulkan 桥补登记表 `LlmEntry{Buf, bytes, alive}`（host visible coherent，map/unmap 直通，索引复用空槽）与五符号 `llm_alloc/free/upload/download/destroy`；`llm_sgemm_idx(m,n,k,a_idx,b_idx,c_idx)` 按三枚登记缓冲动态写 descriptor set 后复用 `commit_gemm` 分片提交，结果留 c 缓冲由 Rust download 回主机。缓冲按字节创建 / map / descriptor 绑定 / 分片提交抽为静态辅助（`buf_create_bytes` / `buf_map` / `bind_descriptors` / `commit_gemm`），主机路径 `llm_sgemm` 同复用，消除内联重复。Win 实测 `driver::vulkan` 7 passed / 0 failed：probe / map / matmul / hgemm / production / `buffer_roundtrip` / `sgemm_idx_matches_reference`；新缓存 `9305c0fc204504fe` 导出表核实 `llm_alloc/free/upload/download/destroy/sgemm_idx` 全部在位。边界：桥内无 softmax（标准 Vulkan 生态无厂商 BLAS/DNN C ABI，红线不手写 softmax kernel），走 reference 兜底；A3000 侧 Vulkan 设备选用未专项核验；本机 macOS 无 MoltenVK / Vulkan 头，桥 C++ 仅 Win 远端验证。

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

### 7.1 CUDA 双机达成明细（#74，region41 V100 + Win A3000，2026-12-02）

| 验收条 | region41 · cuda | Win · cuda |
| --- | --- | --- |
| ① 旧快照备份 + 当前仓同步 + 解析 0 error | ✓ 旧 `/root/llm` 保留，备份包在位；副本 `/root/llm-sync-20261202`；default / cuda check 0 error | ✓ 旧 `llm-verify` 保留；副本 `llm-sync-20261202`；default / cuda check 0 error |
| ② L3 枚举 + L4 matmul 当前仓无回归 | ✓ driver 8 passed，桥 `.so` 编译产出、符号在位，V100 枚举 + cuBLAS 对拍一致 | ✓ driver 8 passed，桥 `.dll` 编译产出、符号在位，A3000 枚举 + cuBLAS 对拍一致 |
| ③ 桥档案缓冲族 `alloc/free/upload/download` + 回环 | ✗ 留续（现走主机指针 `llm_sgemm`） | ✗ 留续（同左） |
| ④ e2e Context→Dispatcher→Kernel→TensorView 贯通 + oracle 对账 | ✓ testkit e2e 1 passed，gpu `reason=None` 精确键命中，all_matched | ✓ testkit e2e 1 passed，gpu `reason=None` 精确键命中，all_matched |
| ⑤ 占位 / NULL / Foreign `opaque:0` 退出生产路径 | ✗ 留续（锁 D1 常驻复用批同批落地） | ✗ 留续（同左） |

> 双机当前为**主机指针式**上下行：输入主机向量经桥 `cudaMalloc`/`cudaMemcpy` H2D，cuBLAS SGEMM 后 D2H 回读；L5 设备索引缓冲族（登记表索引 / i64 / `-1` 失败口径对齐 Metal 模板）随 D1 批推广。

### 7.2 MUSA 单机达成明细（#75，sha1 S4000，2026-12-02）

| 验收条 | sha1 · musa |
| --- | --- |
| ① 旧快照备份 + 当前仓同步 + 解析 0 error | ✓ 旧 `/root/llm` 保留，备份包 `/root/llm-backup-20261202.tar.gz` 在位；副本 `/root/llm-sync-20261202`；default / musa check 0 error |
| ② L3 枚举 + L4 matmul 当前仓无回归 | ✓ driver 8 passed（cpu + vendor close + 6 musa，含 probe / real_handle / firmware 三件套），桥 `.so` 编译产出、7 符号在位，S4000 枚举 + muBLAS 对拍一致 |
| ③ 桥档案缓冲族 `alloc/free/upload/download` + 回环 | ✗ 留续（现走主机指针 `llm_sgemm`） |
| ④ e2e Context→Dispatcher→Kernel→TensorView 贯通 + oracle 对账 | ✓ testkit e2e 1 passed，gpu `reason=None` mthreads 精确键命中，all_matched |
| ⑤ 占位 / NULL / Foreign `opaque:0` 退出生产路径 | ✗ 留续（锁 D1 常驻复用批同批落地） |

> MUSA 桥 `llm_hgemm` 符号在位，但 Rust 侧 hgemm 索引入参未接（仍主机指针过渡，对齐 CUDA/Metal 现状）；L3 探测族 probe / real_handle / firmware 已于 #80 补齐。

### 7.3 Win 多栈达成明细（#76，副本 `llm-sync-20261202`，2026-12-02）

| 验收条 | Win · opencl | Win · sycl | Win · vulkan |
| --- | --- | --- | --- |
| ① 当前仓同步 + 解析 0 error | ✓ check 0 error | ✓ check 0 error | ✓ check 0 error |
| ② L3 枚举 + L4 matmul 当前仓无回归 | ✓ driver 10 passed，UHD750 NEO 枚举 + sgemm/hgemm 对拍一致 | ◑ 编译链可达，桥编出 5 符号；**默认环境**桥装载失败 ctx 早退，外部 `setvars.bat` 注入运行库路径后 ctx Some、matmul 对拍一致；仓内未接 oneAPI bin DLL 搜索 | ✓ driver 5 passed，`bridge_gpu()` 命中 intel:0（UHD750），四形状 vkSgemm 对拍一致 |
| ③ 桥档案缓冲族 `alloc/free/upload/download` + 回环 | ✗ 留续 | ✗ 留续 | ✗ 留续 |
| ④ e2e Context→Dispatcher→Kernel→TensorView 贯通 + oracle 对账 | ✓ e2e 1 passed，gpu `reason=None` intel 命中，all_matched | ✗ 默认环境未贯通（运行期库路径缺口）；注入后 driver 层对拍 | ◑ driver 层对拍一致；e2e 与 OpenCL 同 vendor intel，遍历撞首栈，未单独取 gpu 命中 |
| ⑤ 占位 / NULL / Foreign `opaque:0` 退出生产路径 | ✗ 留续 | ✗ 留续 | ✗ 留续 |

> SYCL 运行期依赖 `sycl9.dll`（compiler/latest/bin）+ `mkl_sycl_blas.6.dll`（mkl/latest/bin）不在默认 PATH；接入方式（仓内装载逻辑补 DLL 目录搜索，或部署约定外部 source setvars）列为待裁决，旧仓「回退别栈仍挂 Sycl 标签」教训为红线，不得把条件接通记为默认已接通。Vulkan 桥 source 自包含内嵌着色器，未依赖外部 VulkanSDK 编译产物。

### 7.4 A9 后当前仓回归复测（#83，2026-12-02）

A9（f32 MatMul/SoftMax `Cow` 零拷贝直通 + 六栈测试夹具上提）合入后，三机副本同步至本机当前仓（`driver.rs` 3438 行 / `test.rs` 375 行 / `Cow` 8 处；`Cargo.lock` 495 / `Cargo.toml` 94 无依赖漂移）。同步前各机副本源码打包备份：region41 `/root/llm-sync-backup-preA9.tar.gz`、sha1 `/root/llm-sync-backup-preA9.tar.gz`、Win `C:\Users\fei\llm-sync-backup-preA9.tar.gz`；`target/` 构建缓存保留。

| 机 / 栈 | 离线 check | driver 测试 | 全量 lib | e2e gpu |
| --- | --- | --- | --- | --- |
| region41 · cuda（V100 sm70，12.6 库） | 0 error | ✓ 8 passed / 0 failed | 481 passed / 6 ignored / 0 failed | ✓ 1 passed |
| sha1 · musa（S4000） | 0 error | ✓ 8 passed / 0 failed | 481 passed / 6 ignored / 0 failed | ✓ 1 passed |
| Win · cuda（A3000 sm86，nvcc 13.3） | 0 error（仅既有 `path` cfg 告警） | ✓ 8 passed / 0 failed | 478 passed / 6 ignored / 0 failed | ✓ 1 passed |
| Win · opencl（UHD750 NEO） | — | ✓ 10 passed / 0 failed（含 hgemm） | — | 沿用 #76 intel 命中 |
| Win · vulkan（UHD750） | — | ✓ 7 passed / 0 failed（含 roundtrip + sgemm_idx） | — | #77 缓冲族 + 索引链路闭环 |
| Win · sycl | — | 未跑（运行期库路径缺口，条件接通口径不变） | — | — |

- Win lib 计数 478 较 Linux 481 少 3，为 `not(unix)` cfg 平台差异（mmap 等主机件不参与），非回归；`storage.rs:279 path` unused 告警与 `lints.cargo` manifest 键为既有跨平台 / nightly 已知项，留 lint 批次统一处置。
- 留续不变：各栈 L5 缓冲族 `alloc/free/upload/download` 与 `sgemm_idx` 未回填；Foreign `opaque:0` 未退出；MUSA hgemm 索引入参未接；均锁 D1 常驻复用批。

**#84 零漂移复核（2026-12-02）**：`#83` 之后 `src/` 零提交（`1c515f1` 仅 baseline 文档）。三机副本与本机逐字节对齐：`driver.rs` MD5 `d59fed51…d8dd`、`test.rs` MD5 `cdd578cd…832c`，region41 / sha1 / Win 三机一致；行数 `driver` 3438 / `test` 375 / `Cargo.lock` 495 / `Cargo.toml` 94 不变，无依赖漂移，无需再同步。

## 8. 远端真机对拍交接清单（#141，当前仓 r22，2026-12-04）

> 口径：本节「仓内源码在位」为当前仓可核事实（桥档案 `.cargo/device/*.toml` 导出函数 + `src/device/driver.rs` 对拍用例，行号锚点）；「远端副本」为 2026-12-02 preference 实测状态，旧快照通过不代表当前仓——须同步当前仓后以目标机实测日志为准。本机 macOS aarch64 无 CUDA/ROCm/Vulkan/OpenCL SDK，**不执行真机发射**，本节仅交接清单与复测命令。

### 8.1 仓内源码 / 对拍用例在位表（r22 可核）

| 栈（feature） | 桥档案导出符号（`.cargo/device/<stack>.toml`） | Rust 对拍用例（`driver.rs` 行号） | 仓内缺口 |
| --- | --- | --- | --- |
| cuda（`cuda`，`:2137`） | dev_count/name/handle/cap_flags + alloc/free/upload/download/destroy + sgemm + sgemm_idx（:152）+ hgemm（:180） | probe :2195 / handle :2205 / firmware :2224 / matmul :2243 / hgemm :2258 / roundtrip :2318 / sgemm_idx :2340 | 仓内源码齐备；待 region41/Win 同步当前仓后真机复测 |
| musa（`musa`，`:2402`） | dev 族 + alloc/free/upload/download/destroy + host_unregister + sgemm + sgemm_idx（:215）+ hgemm（:244） | map :2459 / probe :2474 / handle :2484 / firmware :2498 / matmul :2514 / roundtrip :2531 / sgemm_idx :2553 / production :2588 | **无 hgemm 对拍用例**：桥 `llm_hgemm` 符号在位，Rust 索引入参未接；无 `Backend::Tensor` 对象槽 |
| opencl（`opencl`，`:2620`） | dev 族 + 缓冲族 5 + sgemm/hgemm/sgemm_idx | probe :2832 / handle :2844 / firmware :2856 / matmul :2942 / hgemm :2963 / roundtrip :3025 / sgemm_idx :3047 | 仓内齐备；仅 UHD750 NEO GPU + CPU×2，无 NVIDIA OpenCL |
| vulkan（`vulkan`，`:3209`） | dev 族 + 缓冲族 5 + sgemm/hgemm/sgemm_idx（计算 shader，无厂商 BLAS） | probe :3421 / matmul :3473 / hgemm :3486 / roundtrip :3544 / sgemm_idx :3566 | 无单列 handle/firmware 用例；A3000 侧设备选用未专项核验；e2e 与 opencl 同 vendor intel 撞首栈 |
| sycl（`sycl`，`:3643`） | dev 族 + 缓冲族 5 + sgemm/hgemm/sgemm_idx；编译 env 链 `vcvars64 + setvars.bat`（:285） | probe :3746 / handle :3756 / firmware :3770 / matmul :3793 / hgemm :3810 / roundtrip :3870 / sgemm_idx :3892 | **运行期库路径未接**：`sycl9.dll`（compiler/bin）+ `mkl_sycl_blas.6.dll`（mkl/bin）不在默认 PATH，默认进程 ctx None 早退假通过；需外部注入 setvars 后才 Some |

### 8.2 远端副本实测状态（2026-12-02，待当前仓复测）

| 机 / 栈 | 副本与环境 | 已闭环实测 | 待复测 / 受限 |
| --- | --- | --- | --- |
| region41 · cuda（V100-SXM2-32GB sm70，32GB，驱动 580.105.08） | 副本 `/root/llm-sync-20261202`；旧 `/root/llm` 已备份 `/root/llm-backup-20261202-054710.tar.gz`；Rust 1.100.0 `~/.cargo/bin` | 旧快照 driver 7 passed：probe/handle/firmware/production assembly/cuda_matmul 对拍 | **仓同步、offline 编译回归、缓冲族回环 + sgemm_idx 真机对拍未做**；sm70 运行库硬约束 CUDA 12.6（cudart 12.6.77/cublas 12.6.4.1/nvcc 12.6.85），13.0 cublas 13.1.1.3 `cublasCreate` status=8 NOT_SUPPORTED；仓源码/SSH 密钥仅在 MBP，vm 无副本 |
| sha1 · musa（MTT S4000 48GB，驱动 5.2.0-server，gmi 2.4.2） | 副本 `/root/llm-sync-20261202`；MUSA toolkit 5.2.0/mcc 5.2.0（`/usr/local/musa/bin`）；libmublas 1.13.0+mublasLt、libmudnn 3.4、libmccl 2.11.4（库目录 `lib` 非 `lib64`）；Rust 1.100.0 `~/.cargo/bin` | `cargo test --features musa --lib` 488 passed / 6 ignored / 0 failed；driver 11 passed（musa 5 真机：probe/handle/firmware/matmul muBLAS 对拍/assembly）；桥 `libmusa_bridge.so` 缓存 `$TMPDIR/llm-native/musa/`；hgemm 符号在位 | 仅 f32 matmul（+hgemm 符号）；桥 alloc/free/upload/download 槽 None；无 `Backend::Tensor` 对象；hgemm Rust 索引入参未接 |
| Win · cuda/opencl/sycl/vulkan（RTX A3000 sm86 12GB + UHD750，i7-11700，Win11 26300.9974，驱动 621.14） | 副本 `C:\Users\fei\llm-sync-20261202`；rustc 1.100.0-nightly；CUDA 13.3 nvcc；OpenCL NEO UHD750+CPU×2；SYCL oneAPI 2026.0（icx-cl，mkl_sycl_blas 在位，sycl-ls 仅 OpenCL 后端 2 枚 UHD750，无 level-zero）；Vulkan SDK 1.4.363.1（vulkaninfo 双设备，桥选 UHD750） | 三栈真机闭环：sycl 3 例（oneMKL gemm 对拍）、vulkan 3 例（compute shader 4 组形状对拍）；合并 cuda/opencl/sycl/vulkan 25 passed / 0 failed | sycl 默认环境运行期库路径缺口（条件接通口径不变）；vulkan A3000 设备选用未核验；storage `path` unused 跨平台 cfg 告警与 nightly `lints.cargo` manifest 键留 lint 批次 |

### 8.3 复测命令（远端执行，本机不跑）

- **同步**（远端无 `.git`，覆盖前旧目录打包保留，仅新增同步副本）：`src/`、`.cargo/device/`、`Cargo.toml`、`Cargo.lock`、`xtask/`、`testkit/`、`agent/`、`docs/`；`target/` 构建缓存可保留加速。
- **region41**：`export PATH=/usr/local/cuda/bin:$PATH`（软链→cuda-12.6，勿指向 13.0）；`cargo test --features cuda --lib device::driver`；`testkit` e2e `--features llm/cuda`。
- **sha1**：`export PATH=/usr/local/musa/bin:$PATH`；`cargo test --features musa --lib device::driver`；全量 lib 回归。
- **Win**：副本目录下按栈 `cargo test --features <cuda|opencl|sycl|vulkan> --lib device::driver`；sycl 进程外先 `call setvars.bat` 注入 oneAPI compiler/mkl bin 再跑，否则 ctx None。
- 每栈按 §7 五条验收勾选：备份+同步+解析 0 error → L3 枚举+L4 matmul 无回归 → 缓冲族导出在位+回环逐元素一致+越界返错误码 → e2e Context→Dispatcher→Kernel→TensorView oracle all_matched → 占位/NULL/ Foreign `opaque:0` 退出生产路径。

### 8.4 待回填 / 待接线缺口（按栈）

- **region41 cuda**：仓内缓冲族 + sgemm_idx 源码已在位（8.1），旧副本未编出；同步当前仓后复测真机回环与索引 GEMM。sm70 运行库 12.6 硬约束不变。
- **sha1 musa**：缓冲族真机回环与 `sgemm_idx` 已在 2026-12-04 副本复测通过（见 §8.6）；残留：接 hgemm Rust 索引入参并补 `musa_hgemm_matches_reference` 对拍用例；`Backend::Tensor` 对象槽列为后续装配轮。
- **Win sycl**：2026-12-04 实证 mkl 目录无 `mkl_sycl*.dll`（oneMKL SYCL 运行时整组缺失），compiler bin 仅有 sycl9.dll；先补齐运行时 DLL（重装/补包 oneMKL SYCL 组件），再裁决仓内装载逻辑是否补 oneAPI compiler/mkl bin DLL 搜索目录，或部署约定外部 source setvars；裁决前 sycl 标「编译链可达、缺运行库未接通」，不记默认已接通（旧仓回退别栈仍挂 Sycl 标签教训为红线）。
- **Win vulkan**：核验 A3000 侧 Vulkan 设备选用；e2e 与 opencl 同 vendor intel 撞首栈，单独取 gpu 命中。
- **全局**：Foreign `opaque:0` 退出各栈生产路径；softmax 全栈 reference 兜底（无厂商 DNN C ABI，红线不手写 kernel）；缺 cudnn/nccl/oneDNN 栈本批不启用对应子能力。

### 8.6 R56 当前仓复测（2026-12-04，副本 `llm-sync-20261204`）

> 口径：本机 macOS 无 SDK，结论以远端实测日志为准；副本经 rsync/tar 同步当前工作树快照（排除 `target/`、`.git/` 与 P0 隔离档）。

**连通性（SSH BatchMode 短超时实证）**：region41 `Connection refused`（未开机，复测挂起）；sha1 在线；win 通道可达（Win11 26300.9974）。

| 栈 · 机 | 副本 | 本轮实测 | 要点 / 残留 |
| --- | --- | --- | --- |
| sha1 · musa（S4000） | `/root/llm-sync-20261204`（driver.rs 4299 行） | driver **23 passed / 0 failed**；全 lib **1151 passed / 1 failed** | 真机：`musa_buffer_roundtrip`（alloc→upload→download→free 回环）、`musa_sgemm_idx_matches_reference`、`musa_matmul_matches_reference` + 三件套（probe 枚举 S4000 / real_handle / firmware real）；最新桥 `/tmp/llm-native/musa/c86da29dcd367c4f/libmusa_bridge.so` 导出 13 符号（dev 族 + alloc/free/upload/download/destroy/host_unregister/sgemm/sgemm_idx/hgemm）。残留：hgemm 符号在位但 Rust 索引入参用例未接；softmax reference 兜底；Foreign `opaque:0` 未退出。唯一失败 `std::remote::tests::conn_tests::dial_rejects_https_without_tls_feature`：dial 先 `connect_tcp` 后判 TLS feature，443 无监听返 Format 而非 InvalidState，属测试顺序缺陷、环境敏感，非 musa 回归，本机 stable 基线绿 |
| Win · cuda（A3000 sm86） | `C:\Users\fei\llm-sync-20261204`（driver.rs 4299 行） | driver **9 passed / 0 failed**（0.51s） | probe / real_handle / firmware / map / production assembly / `buffer_roundtrip` / `sgemm_idx` / `matmul` / **`hgemm_matches_reference`**；cuBLAS 真机对拍一致 |
| Win · opencl（UHD750 NEO） | 同上 | driver **10 passed / 0 failed**（0.27s） | map / library loaded / probe / firmware / real_handle / `buffer_roundtrip` / `sgemm_idx` / `hgemm` / production / `matmul`；真机对拍一致 |
| Win · sycl（oneAPI 2026.0） | 同上 | driver **9 passed**，但 **`context()` None 静默早退，非真机接通**（0.00s，无主机 oracle 计算耗时） | 实证：`C:\Program Files (x86)\Intel\oneAPI\mkl\lib\intel64` 与 `mkl\bin\intel64` 下**无任何 mkl_sycl\*.dll**（oneMKL SYCL 运行时整组缺失）；compiler/bin 仅见 `sycl9.dll`/`sycl-jit.dll`。桥装载失败→`load()` 返 None→真机用例 `is_none() return` 记 ok（假通过）。残留：补回 oneMKL SYCL 运行时 DLL 或将 oneAPI compiler/mkl bin 纳入进程 DLL 搜索路径后再复测；未接通前不记已闭环 |
| Win · vulkan（UHD750） | 同上 | driver **7 passed / 0 failed**（0.28s，含真实计算耗时） | probe / map / `buffer_roundtrip` / `sgemm_idx` / `hgemm` / `matmul` / production；残留：A3000 侧 Vulkan 设备选用未专项核验；e2e 与 opencl 同 vendor intel 撞首栈 |

**Win 环境处置（本轮实测）**：
- 首跑编译 `rustc-LLVM ERROR: no space on device`（C: Free 0）；枚举 13 个旧副本 `target/` 合计约 28GB，清理旧副本构建缓存（源码旧副本保留未删，仅可再生的 `target/`）后释放 **22.2GB**，当前副本 target 保留。
- 工具链：active default 为 nightly-2026-09-01（GAT 报 E0220），`+stable` 解析到 1.99.0 不满足 rust-version 1.100；须显式 `cargo +1.100.0`（`1.100.0-x86_64-pc-windows-msvc`）。
- 首跑 E0761（module `tensor` 同时存在 `src\tensor.rs` 与 `src\tensor\mod.rs`）+ 次生 E0220：根因是旧快照残留 `src\tensor.rs`（23611 字节，本机仅 `src/tensor/mod.rs`），删残留与 AppleDouble `._*` 侧车后 check 通过；唯一告警 `storage.rs:629 mmap_block(path)` unused variable `path`（`#[cfg(not(unix))]` 分支不用参，平台 cfg 差异，非回归）。

**Win default lib 基线**：1126 passed / 2 failed / 7 ignored。两处失败均为 Windows 平台适配缺口，非本轮重构回归：
- `format::tests::read_shard_pack_merges_two_shards`（`src/format/mod.rs:1075`）：`storage: mmap only available on unix`——用例走 mmap 存储但缺 `#[cfg(unix)]` 守卫，Win 应平台跳过而非删断言。
- `std::remote::tests::conn_tests::dial_rejects_https_without_tls_feature`：同 sha1，dial 先连 TCP 后判 TLS feature 的顺序缺陷，环境敏感。

### 8.7 R69 当前仓复测（2026-12-04，副本同步至提交 `0be0e29`）

> 口径：本机 macOS 无 SDK，结论以远端实测日志为准；副本经 rsync（sha1）/tar（win）同步当前工作树快照，排除 `target/`、`.git/` 与临时档。

**连通性（SSH BatchMode 短超时实证）**：region41 `Connection refused`（未开机，复测挂起）；sha1 在线；win 通道可达（Win11 26300.9974）。

| 栈 · 机 | 本轮实测 | 要点 / 残留 |
| --- | --- | --- |
| sha1 · musa（S4000） | driver **23 passed / 0 failed**；全 lib **1155 passed / 0 failed / 7 ignored** | 真机 probe / real_handle / firmware / assembly / buffer_roundtrip / sgemm_idx / matmul 在位；`dial_rejects_https_without_tls_feature` 前置门控转绿（R56 唯一失败消除）；mmap 用例 unix 正常跑 |
| Win · default lib | **1128 passed / 0 failed / 7 ignored** | R56 两处失败消除：三条 mmap 分片用例 `#[cfg(unix)]` 平台跳过（非删断言）；TLS 拒绝用例前置返 InvalidState，不再先碰 443 |
| Win · cuda（A3000 sm86） | driver **24 passed / 0 failed**（0.67s 真机耗时） | cuBLAS 真机对拍一致 |
| Win · opencl（UHD750 NEO） | driver **25 passed / 0 failed**（0.38s） | 真机对拍一致 |
| Win · vulkan（UHD750） | driver **22 passed / 0 failed**（0.32s） | 计算 shader 对拍一致 |
| Win · sycl | 本轮未重跑（结论见 §8.8 更正：DLL 在位，根因是运行期搜索路径） | R56/R69 一度按「缺 mkl_sycl DLL」记，路径取证有误，§8.8 重测更正 |
| Win · testkit | **172 passed / 0 failed / 22 ignored** | 与本机持平；gpu e2e 真机命中留后端轮复核 |

- 备份：sha1 `/root/llm-sync-backup-preR69.tar.gz`；win `C:\Users\fei\llm-sync-backup-preR69.tar.gz`。
- 残留不变：Foreign `opaque:0` 未退出；MUSA hgemm 索引入参未接；softmax 全栈 reference 兜底；vulkan A3000 侧设备选用未核验；region41 待开机后补 CUDA 复测。

### 8.8 R71 Win CUDA 复测 + SYCL 根因更正 + 后端轮 P0 测绘（2026-12-04）

**Win CUDA（代 region41）**：A3000 sm86 driver **24 passed / 0 failed**（0.67s）；testkit e2e `shipped_archive_assembly_loop` **1 passed**（0.51s 真机耗时），装配回路 Context→Dispatcher→Kernel→TensorView 贯通。region41 仍 `Connection refused`，CUDA 复测由 win 承担。

**SYCL 根因更正（推翻 R56「缺运行库」结论）**：
- 路径取证：oneAPI 2026.0 Component Directory Layout，运行库在 `mkl\latest\bin`（`mkl_sycl_blas.6.dll` / `mkl_sycl.6.dll` / `mkl_core.3.dll` / `mkl_tbb_thread.3.dll` 全套在位）与 `compiler\latest\bin`（`sycl9.dll` / `sycl-jit.dll`）；R56 查 `mkl\lib\intel64`、`mkl\bin\intel64` 空目录，误判整组缺失。
- 实测①（外部 `call setvars.bat` 注入环境）：driver **24 passed / 0 failed**（0.43s），probe / handle / firmware / matmul / hgemm / roundtrip / sgemm_idx / assembly 全真机对拍。
- 实测②（不调 setvars，仅 `set PATH=<compiler\latest\bin>;<mkl\latest\bin>;%PATH%`）：driver **24 passed / 0 failed**（0.39s）。根因确认：桥 `sycl_bridge.dll` 间接依赖在默认进程 PATH 不可达 → `Library::new` 返 None → ctx 早退；非缺库。
- 调研口径（Microsoft Learn DLL 搜索序）：标准序末位查进程 PATH 环境块；`SetDllDirectoryW` / `AddDllDirectory` 需 `LoadLibraryEx` 带 `LOAD_LIBRARY_SEARCH_USER_DIRS` flag 才生效，libloading `Library::new` 不暴露该 flag；仓内不引 WinAPI crate（不加依赖红线）。
- 方案裁决（留 P1，本轮不改码）：U2 表驱动——sycl.toml `[driver.windows]` 声明可选 `runtime_dirs`（oneAPI compiler/mkl bin），`load()` 在 `Library::new` 前于 Windows 下把目录追加进进程 PATH（`std::env::set_var`）；字段缺失即跳过，其他栈无该字段不参与，不预埋通用基座（C4）。替代：部署约定外部 source setvars（现状条件接通）；桥同目录拷依赖 dll 复杂且拷二进制，不优先。

**后端轮 P0 测绘（真实权重 / Range 入口，不改码）**：
- 接线在位：`engine.rs load_bag` 档案驱动四源 `WeightSource::File/Shard/Remote/RemoteShards`（`weight/config.rs:120`）；远程链 `HttpRemote::open` → `CachedRemote` 缓存装饰 → `LazyRemote` 区间按需读 → `assemble_lazy` 解码；`read_lazy_remote_shards` 多分片 Range 切片拼接 + 区间对账；naming/adapter 映射规则族在位；四源与 loopback 对拍有测试覆盖。
- 真实缺口：`.cargo/weight.toml [source]` 段注释缺省 `None` → 走 `reference_bag` 全 1.0 连通性占位；无真实 checkpoint 样本与数值 oracle 对拍；archive 手写 `[[layer]]` 轨 vocab 反解口径未定；e2e gpu 命中 reason（None=精确键）取证钩子待加固。

### 8.9 R78 后端轮真实装载 oracle 对拍前置测绘（P0，不改码）

**档案包构成（小几何参考档，四件齐备）**：蓝图 `.cargo/nn/nn.toml` + `module.toml`；词表 `.cargo/tokenizer.toml` `pieces`（下标即 id）；画像 `.cargo/profile.toml`；权重 `.cargo/weight.toml`（`[source]` 注释）。vocab 由 `reconcile_vocab` 在 `nn.toml [model] vocab` 数与 `tokenizer.toml pieces` 间对账。

**已在位对账接缝**：
- 装载四源 + decorate（naming 过滤/改名 → adapter 转置/列切片）；naming/adapter 表已按 Mamba-3 1.5B 几何（intermediate 3840 / gate 7680）配置。
- 元数据 / 完整性对账：`ledger::verify`（条目数 / 参数 / 字节 / lossless / dtype / shape / numel / quant 布局）、`check_geometry`（驻留段长 = 精度 × 形状几何字节）、`manifest::verify_entries`。
- 数值容差原语：`test::assert_close(left, right, tol, label)`（绝对 + 相对容差）+ `DType::finfo().epsilon`；driver 层 matmul/hgemm 真机对拍已用此口径。

**缺口分级（无样本不硬造、不预埋实现，守 F1/F8）**：
1. **阻塞前置**：仓内 / 远端无真实 checkpoint 文件（safeTensors / GGUF / torch pickle / numpy 任一）；`[source]` 指过去前无数值可对。
2. **装载无损对账缺口**：ledger 只对元数据，未逐元素比对「原始文件张量值 vs 装载袋张量值」；无损格式该比对应零容差。接口与口径待样本到位后补，本轮不写空实现。
3. **端到端前向 oracle 缺口**：reference 桩全 1.0 无数值语义，无参考基线输出可对账；需参考实现导出 oracle hidden / logits 落档，Rust 侧前向后按 dtype 容差对账（f32 近精确，f16/bf16 按 epsilon 档位）。
4. **口径未定**：手写 `[[layer]]` 轨 embedding spec 反解 vocab 数；前向 oracle 容差档位与采样点（每层 hidden / 仅终层 logits）。

**前置排序**：P1a 取一份真实 checkpoint 落仓外样本目录并接 `[source]`，先跑装载 + 元数据 / 几何对账；P1b 补装载无损逐元素零容差对账；P1c 参考实现导出 oracle 档，接端到端前向容差对账；vocab 反解随档案包一并定。

### 8.10 R79 win 代 region41 全栈复测 + R77 方案 B 真机验证（2026-12-04）

副本同步至提交 `69f17e6`（git archive HEAD）；Win11 26300.9974，cargo `+1.100.0`（不显式指定会落 nightly 触发 GAT E0220）。

| 栈 · 机 | 实测 | 要点 |
| --- | --- | --- |
| default lib | **1139 passed / 0 failed / 7 ignored** | 与本机 1148 差 9 为 unix-only mmap 等平台守卫口径，非回归 |
| cuda（A3000 sm86，代 region41） | driver **31 passed / 0 failed**（0.66s） | real_handle / firmware / probe / matmul / hgemm / sgemm_idx 真机对拍一致；region41 仍 `Connection refused`，CUDA 由 win 承担 |
| sycl（方案 B 验证） | driver **31 passed / 0 failed**（0.44s） | **未外部 `call setvars.bat`**，仅仓内 `runtime_dirs` 前置进进程 PATH；probe / handle / firmware / roundtrip / assembly / matmul / hgemm 真机全过，R77 假设真机成立 |
| opencl（UHD750 NEO） | driver **32 passed / 0 failed**（0.39s） | 真机对拍一致 |
| vulkan（UHD750） | driver **29 passed / 0 failed**（0.28s） | 计算 shader 对拍一致 |
| testkit | **172 passed / 0 failed / 22 ignored** | `shipped_archive_assembly_loop` 1 passed；`passed()` 要求全 stage ok，非早退；④b gpu matmul 无厂商精确键记 skip（reason=None），真机命中取证钩子仍待加固 |

- 已知非回归告警：`storage.rs:629` `path` unused（`not(unix)` 跨平台 cfg 既有项）。
- 残留不变：region41 待开机补原生 CUDA 复测；vulkan A3000 侧设备选用未专项核验；MUSA hgemm 真机对拍已通过（R81，见 §8.13）；e2e gpu 命中取证钩子已加固（R83）。

### 8.11 R82 softmax 兜底口径核验 + R84 oracle 对拍接口定档（2026-12-04）

**softmax 全栈核验（不改码）**：
- 厂商符号：仅 metal 桥导出 `llm_softmax`（`metal.toml:276`，MPSMatrixSoftMax）；cuda / opencl / sycl / vulkan / musa / rocm 桥均无 softmax 符号。
- 映射表：`registry.toml` 仅登记 `metal-softmax`（mps）与 `ref-softmax`（reference / vectorized 策略）；cuda / musa / opencl / vulkan map 测试断言 `!contains_key("softmax")`，无误登记厂商槽。
- 回退链：非 metal 栈选不到厂商 softmax → 调度回退 `RefSoftmax` 主机内核（`reference.rs:3901`，工厂槽 `ref-softmax` :4903）。无手写厂商 DNN kernel，符合红线；`VendorKernel.softmax` 桥符号缺失回 `InvalidState`，不静默读 reference。

**oracle 对拍接口定档（待样本，不写空实现 F8）**：
- **装载无损对账（P1b）**：无损格式（safeTensors / GGUF 权重段）装载袋逐元素比对原始文件张量，零容差（atol=0, rtol=0）；条目名 / dtype / shape / numel / 量化布局由既有 `ledger::verify` + `check_geometry` 覆盖，数值层为本轮新增缺口。
- **端到端前向 oracle（P1c）**：参考实现导出 hidden / logits 落仓外 oracle 档；Rust 侧装配前向后复用 `verify::compare_outputs` + `all_matched` 逐张量对账。首版采样点仅终层 logits（固定输入 token id），逐层 hidden 留后续。
- **容差档位**：复用 atol + rtol 双容差（`|a−n| ≤ atol + rtol·|n|`）；f32 近精确档，f16 / bf16 按 dtype epsilon 放宽（既有 hgemm 用例相对档 5e-2 为参照）。
- **档案包**：checkpoint + tokenizer 词表（`reconcile_vocab` 对账）+ 权重清单 ledger + profile 画像；oracle 档与样本落仓外目录，不入库。
- **阻塞前置**：无真实 checkpoint 样本前不实现对账内核；接口签名随样本形状定档。

**e2e gpu 命中取证钩子（#173，代码已加固）**：
- `run_gpu_matmul` 遍历计数 factories 与 fell_back；无厂商键时 skip 串落 `{factories} backend factor(ies), {fell_back} fell back to cpu reference`；命中对账通过后返 `Some("vendor matmul hit: device=<DeviceId> kernel=<op_name>")` 作取证标注，reason 不改变通过判定。

### 8.12 R80 vulkan 双设备选用取证（win，2026-12-04）

- 远端 `vulkaninfo --summary`：GPU0 `vendorID=0x8086 / deviceID=0x4c8a / INTEGRATED_GPU / Intel UHD Graphics 750`；GPU1 `vendorID=0x10de / deviceID=0x24bb / DISCRETE_GPU / NVIDIA RTX A3000 12GB Laptop GPU`。
- 仓内现状：`vulkan::bridge_gpu()` 取 `enumerate(...).first()`（`driver.rs:3433`），枚举层只读 vendorID / deviceName，未提取 `device_type`；按枚举序首台 = GPU0 集显 UHD750，A3000 独显未被选用。
- 裁决：本轮仅 P0 取证定级，不改选核策略。设备画像补 `device_type` + 独显优先排序属能力轮候选；当前真实消费点仅 vulkan win 双设备一例（C4 非测试消费点 ≥2 才抽共享），不预埋通用优选基座（F8）。集显对拍 R79 vulkan 29/0 已通过；独显优先待第二栈双设备场景或生产画像需求触发。

### 8.13 R81 sha1 MUSA hgemm 真机对拍闭环（2026-12-04）

- 测绘澄清：桥侧 `llm_hgemm` 为**指针版**（走 mublasHgemm 真机，`musa.toml:244`），无 hgemm 索引版；Rust `VendorKernel.hgemm` 同为指针版 `&[u16]` 契约。真实缺口是 musa mod 缺 hgemm 对拍用例，非索引入参未接。
- 本轮落地：`musa_archive` 登记精度 F32+F16；新增 `musa_hgemm_matches_reference`（形状 3×4×2，fp16，相对容差 5e-2，对齐 cuda/vulkan hgemm 模板）。
- 真机复测（副本 `/root/llm-sync-20261204`，HEAD c36ed15，rust 1.100.0，MUSA S4000）：`cargo test --features musa --lib device::driver::musa` **9 passed / 0 failed / 0 ignored**（0.12s）：map / firmware / real_handle / probe / production assembly / buffer_roundtrip / sgemm_idx / **hgemm** / matmul 全真机执行，hgemm fp16 对拍容差内通过。
- 边界：桥 alloc/free/upload/download 槽仍为 None；无 `Backend::Tensor` 对象；softmax 走 reference 兜底；`Foreign opaque:0` 未退出。

### 8.5 边界与红线

- 本机无各栈 SDK，清单结论以远端实测日志为准；旧快照 L3/L4 通过仅证环境链路可行，当前仓 L5 接线状态须同步后复测。
- 缺库 / 缺符号 / 回退别栈实现时，栈标签与接通状态据实标注，`None` 降级；不改 `reference.rs` 数值语义与既有断言；不加第三方依赖；不写休眠设施、不以 `#[allow(dead_code)]` 压告警。
- ROCm 无 Linux/AMD 真机与 rocBLAS，桥接口契约预留于 `rocm.toml`，前置条件满足前不回填算子符号、不预埋未验证 kernel。

### 8.14 R91 五机真机栈复测（HEAD 6abec01，2026-12-04）

快照：本机 `git archive HEAD`（`6abec01`）2.1MB 包，md5 `f11eec03…`，五机解包后 `src/lib.rs` md5 一致（`7ec0c9ca…`）。仓内并发会话未提交改动（`src/reference.rs`）**未**纳入本次快照。

| 机 | 设备 | 栈 | lib `--lib` | driver 段 | testkit |
|---|---|---|---|---|---|
| sha1 | 2× MTT S4000 48GB | `--features musa` | **1166 passed / 0 failed / 7 ignored** | 25 项（musa 真机 9，见下） | — |
| win | RTX A3000 12GB + UHD750 | `--features cuda` | **1157 / 0 / 7ig** | 9 | **173 / 0 / 22ig** |
| win | 同上 | `--features opencl` | **1158 / 0 / 7ig** | — | — |
| win | 同上 | `--features sycl` | **1157 / 0 / 7ig** | — | — |
| win | 同上 | `--features vulkan` | **1155 / 0 / 7ig** | — | — |
| bjb1 | A800-SXM4-80GB sm80 | `--features cuda` | **1166 / 0 / 7ig** | 9 | — |
| nmb2 | 2× RTX 3080 Ti 12GB | `--features cuda` | **1166 / 0 / 7ig** | 9 | — |
| v100 | Tesla V100-PCIE-32GB **sm70** | `--features cuda`（12.6 库） | **1166 / 0 / 7ig** | 9 | — |
| v100 | 同上 | `--features cuda`（13.0 库，对照） | **1162 passed / 4 failed** | 4 fail | — |

**v100 sm70 × CUDA 13 反例取证（关键）**：仅链接 `cuda-13.0` 的 cuBLAS 时，4 例矩阵乘全失败，`rc=-3008`（桥约定 `-(3000+cuBLAS status)`，即 `CUBLAS_STATUS_NOT_SUPPORTED`）：

- `cuda_matmul_matches_reference`：`native sgemm_idx rc=-3008`
- `cuda_hgemm_matches_reference`：`native hgemm rc=-3008`
- `cuda_sgemm_idx_matches_reference`：`indexed GEMM failed left:-3008 right:0`
- `cuda_production_assembly_wires_gpu_and_cpu`：同上

probe / real_handle / firmware / buffer_roundtrip 均通过，说明 cudart 链路正常，**仅 cuBLAS 13 弃用 Volta（sm70）**。

**修复路径（已在 v100 验证，零代码改动）**：装 12.6 运行库并让桥链到它，不改 `cuda.toml`：

1. `pip install --target /opt/cu126 nvidia-cublas-cu12==12.6.4.1 nvidia-cuda-runtime-cu12==12.6.77`（Tuna 源可达；官方 pypi 在本机不可达）
2. `/opt/cu126/lib` 下建 `libcublas.so→.so.12`、`libcublasLt.so→.so.12`、`libcudart.so→.so.12`
3. 构建期 `LIBRARY_PATH=/opt/cu126/lib:/usr/local/cuda-13.0/lib64`；运行期 `LD_LIBRARY_PATH=/opt/cu126/nvidia/{cublas,cuda_runtime}/lib:/usr/local/cuda-13.0/lib64`
4. 清桥缓存 `${TMPDIR}/llm-native/cuda` 后重跑 → 9/9 通过

nvcc 13 编译桥不受影响（桥无设备侧 kernel，纯 host 调 cuBLAS），故**无需装 12.6 工具链**，只需 12.6 运行库。

**双卡枚举实据（ctypes 直调桥 `llm_dev_count/llm_dev_name`）**：

- nmb2：`dev_count 2` → `0/1 NVIDIA GeForce RTX 3080 Ti`
- sha1：`dev_count 2` → `0/1 MTT S4000`
- v100：`nvidia-smi` 单卡（`dev_count` 受 13.0 缓存缺 `.so` 影响未直测，测试链路同源）
- 结论：桥枚举层双卡在位；`vendor_test::gpu()` 与 `bridge_gpu().first()` 仍取卡 0，**多卡分片/择优无消费点**，不预埋。

**新机接入事实**：v100 无 Rust、无 python3，工具链用 `rsproxy.cn` 装 rustup 1.100.0 minimal（`~/.cargo/config.toml` 指 sparse 源），pip 用 `/root/miniconda3/bin/pip` + Tuna 源。

**仍未覆盖**：`--features remote-tls`（需各机额外 TLS 依赖）未在本批跑；ROCm 无真机。
