# OpenCL Intel 核显 GEMM 性能审计：UHD750 真机基线 · 可达上界 · 1230 / 1550–1567 GF/s 核查

> 范围：Win 对拍机（i7-11700，Intel UHD Graphics 750 32EU + NVIDIA RTX A3000 12GB），OpenCL NEO 后端。
> 方法：旧仓 `llm.u` 源码同步到 `C:\Users\fei\llm-opt`，release `benchocl`，1024³、设备驻留、warmup 30 + min-of-50；GF/s = 2·M·N·K / sec。归因探针剥离 SLM 填充 / barrier / 内层读 / 纯 FMA 四段；FP16 探针固定寄存器系数，无 SLM、无 barrier、无全局载入，只测 EU 算术管道。
> 立场：所有数字来自本轮真机输出，不引用文档旧值替代实测；硬件峰值按 Intel 官方 EU 吞吐 × 频率核算。旧仓路径为 P2 动工参考，骨架仓 `llm` 当前 OpenCL 仍为空门控位。

## 1. 基线实测（2026-12-01，UHD750 32EU @1300 MHz）

| 路径 | 内核 / 探针 | best GF/s | med GF/s | 备注 |
| --- | --- | ---: | ---: | --- |
| OpenCL 手写生产 | `sgemm_xe` 128×64 / 128 线程 / 8×8 / BK16 / SG8 | 517.9 | 509.2 | max_rel_err 2.24e-6 |
| OpenCL 纯标准 | `std` 64×128 BK8 lws16×8 | 470.5 | 468.1 | |
| 归因 probe0 | 完整内核（填充+barrier+内层读+FMA） | 516.8 | 508.2 | |
| 归因 probe1 | 去内层 SLM 读，留 barrier | 519.1 | 515.5 | |
| 归因 probe2 | 纯 FMA，固定寄存器（f32 发射上界） | 540.8 | 538.4 | |
| 归因 probe3 | 去填充，留 barrier + 内层读 | 584.2 | 581.5 | |
| FP16 探针 | `hprobe_f32acc`：half 乘 / float 累加 | 643.7 | 635.3 | 纯 FMA，无内存依赖 |
| FP16 探针 | `hprobe_hhacc`：全程 half 累加 | 621.3 | 619.4 | 纯 FMA；精度仅吞吐参考 |

对照口径：f32 完整内核 / f32 纯 FMA = 516.8 / 540.8 = **95.6%**，即 SLM 载入 + barrier + 填充在内的全部税约 **4.4%**；手写生产内核已贴住本机 f32 发射上界。多轮复测抖动 ±3% 内。

## 2. 硬件峰值与利用率（UHD750 / Xe-LP，Gen12.1，32 EU，1.30 GHz）

| 精度 | EU 吞吐（ops/clk/EU） | 名义峰值 GF/s | 本轮实测 | 峰值利用率 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 8 | 665.6 | 517.9（完整）/ 540.8（纯 FMA） | 77.8% / 81.2% |
| FP16 | 16（双速率） | 1331.2 | 643.7（探针，f32 累加） | 48.4%（= 116.4% FP32 峰值） |

- EU：7 线程 SMT，128 GRF（32B 宽），8-wide SIMD 主 ALU；无 XMX / 张量核。
- FP16 双速率是标称值；OpenCL C 代码生成下是否走专用 half 管道，取决于 IGC。本轮实测 half 探针比 f32 纯 FMA 高 **19.0%**（643.7 vs 540.8），**只兑现了不到一半的 2× 名义增益**；全程 half 累加（621.3）相对 float 累加无额外收益。

## 3. “1230 GF/s” 核查结论

### 3.1 检索范围与结果

- 全量检索 mac 旧仓 `llm.u`、骨架仓 `llm`、Win 全部 `llm*` 目录的 `.md / .log / .txt / .csv / .rs / .c`：**无 `1230` 性能记录**。命中项均为依赖测试数据里的数值巧合。
- 项目历史性能表中最接近的高数字是本机 Metal `matmul_packed` 1024³ **1244.5 GF/s**（跨设备、跨栈，非 Intel 核显 OpenCL）。
- OpenCL / UHD750 历史实测闭环区间：手写 517–522，纯标准 467–470，SYCL/oneMKL 委托 562–571，Intel auto 择优 565.8–568.6。

### 3.2 口径判定

- **FP32 下物理不可能**：1230 / 665.6 = 1.85× 名义峰值；32EU@1.3GHz 的 FP32 发射上界本轮实测 540.8。
- **FP16 口径下**：1230 / 1331.2 = 92.4% FP16 峰值。本轮 half 探针仅达 48.4%，完整 GEMM 还要叠加 SLM / barrier / 载入 / 转换税，只会更低。
- 结论：`1230 GF/s` 不是本设备 OpenCL 可复现的实测值；最可能是 Metal 高数字与 FP16 名义峰值在记忆中的混淆。**在 UHD750 + OpenCL 条件下，1230 GF/s 不可达。**

### 3.3 “1550 / 1560 GF/s” 二轮溯源（2026-12-01，Win 主机彻查）

> 用户补充“之前在 Win 主机上测到 1550/1560”。对 Win 全仓 `llm*`、`oplogs/`、根目录 `*.log/*.txt/*.csv` 递归检索 `1550–1569 / 1.55 / 1.56 / GF/s / GFLOP`，命中两条高数字链，**均非“OpenCL Intel 核显 GEMM”**。

#### 链 A：UHD750 · Vulkan(wgpu/WGSL) · 纯 FMA 压力探针（非 OpenCL，非端到端 GEMM）

- 日志：`C:\Users\fei\oplogs\igpu_v2.log`；源码：`C:\Users\fei\igpu\src\main.rs`；运行器 `run.ps1`（wgpu 0.20.1，Vulkan 后端）。
- 设备段原文：`== SELECTED "Intel(R) UHD Graphics 750"  backend=Vulkan  driver=Intel Corporation 101.7088`。
- 命中行（`[peak f32 FMA]`，每线程 16 个独立累加器 × 4096 迭代）：

  | dispatch | 耗时 | 报告 GF/s |
  | ---: | ---: | ---: |
  | 4096w × 64t | 22.895 ms | 1500.7 |
  | 16384w × 64t | 90.916 ms | 1511.7 |
  | 8192w × 64t | 45.556 ms | 1508.5 |

- 源码锚点：内核 `PEAK_WGSL` `main.rs:679`（`a0..a15` 十六路 FMA，结果仅当 `s == 12345.678` 才写 `sink`，几乎不落内存）；harness `main.rs:968` `iters=4096`、`:971` `groups×thr`、`:981` `flops = 2·groups·thr·iters·16`、`:983` 打印。
- 口径判定：这是**寄存器算术发射探针**，无端到端取数、SLM、屏障与回写；报告值 1500.7 / 665.6 = **2.25×** spec FP32 峰值，说明计数/调度口径测的是发射上界，不是 GEMM 可达吞吐。同一段日志里 UHD750 真实 SGEMM f32 1024³ 只有：v6 275.2、v7 258.7、v8 **368.8**、v9 **326.5** GF/s。
- 栈差异：后端是 **Vulkan/WGSL**，与 OpenCL 的代码生成、调度、缓存路径都不同；两组数字不可直接对标。探针为何超 spec 峰值（IGC 向量化打包 16 累加器、睿频短时高于 1.3 GHz、无回写不进带宽段）需硬件计数器佐证，本表不据此调整峰值模型。

#### 链 B：NVIDIA RTX A3000 · CUDA core half · 着色器 GEMM（非 Intel，非 OpenCL）

- 日志：`C:\Users\fei\oplogs\hgemm_core_roofline.log`（`1 passed`）+ `hgemm_core_roofline.log.err`（数字）。
- 命中行（着色器 FP16，CUDA core half，**非 WMMA / 张量核**）：

  | 尺寸 | GF/s | 占 FP32 基线 1709 |
  | ---: | ---: | ---: |
  | 256³ | 1088 | 63.7% |
  | 512³ | 1498 | 87.7% |
  | 1024³ | **1567** | 91.7% |
  | 2048³ | 1519 | 88.9% |

- 源码锚点：`C:\Users\fei\llm-opt\crates\exec\tests\cuda.rs:1302` `hgemm_core_roofline`；设备入口 `cuda_dev()` `cuda.rs:31` = `Cuda::new()`，拿不到 CUDA context 即 `return`，**不触碰 OpenCL / 核显**；算子 `dev.hgemm_core_kernel_sec`；口径 `gflops = 2·d³·reps/sec/1e9`，分母 1709.0 为该卡 FP32 基线。
- 旁证：`oplogs/perf2.log`、`wfull.log` 首行均为 `cargo test -p llm-device --release --features cuda`；同链 sgemm f32/TF32 1024³ 1178–1293 GF/s，cublasLt fp16 仅 147–223 GF/s。

#### 其余 11xx–12xx 命中（同属 CUDA 独显链）

`cuda_small_gemm` 512³ 1363 / 1024³ 1220；`sgemm_tiled` 1024³ 1188；`sgemm_hi` 1024³ 1160；`sgemm_kernel` 512³ 1082 —— 全部 `--features cuda`，无一条 OpenCL/Intel 输出。

#### 溯源结论

- 记忆中的 “1550/1560” 对应：链 B **1567 GF/s**（A3000 CUDA 着色器 FP16，1024³）与链 A **1508.5 / 1511.7 GF/s**（UHD750 Vulkan 纯 FMA 探针）的混合印象。两者一个是独显 CUDA half GEMM，一个是核显 Vulkan 算术探针，**都不是 OpenCL Intel 核显 GEMM**。
- UHD750 OpenCL 可复现上界仍以 §1 真机复测为准：f32 纯 FMA **540.8** / 完整 GEMM **517.9**；FP16 探针 **643.7**。

## 4. 本轮落地改动（旧仓 `llm.u`，均可回滚）

### P0 — 双显卡平台选择被硬编码抢占 NVIDIA

- **现象**：`device/src/backend/ffi.rs` `gpu()` 原逻辑“优先选 NVIDIA（如果有）”，双显卡机上静默选中 A3000，Intel 核显基线被张冠李戴（首轮 `ocl_solo` 跑出 4404 GF/s 即 A3000 数字）。
- **处置**：平台选择改为 `LLM_OPENCL_PLATFORM` 显式覆盖 > 既有 NVIDIA 优先 > 平台 0。覆盖值为整数索引，或厂商子串（`intel`/`nvidia`/`amd`/`apple`，大小写不敏感）；越界 / 无匹配直接报错，不静默落到另一块卡。默认行为不变。
- **锚点**：`ffi.rs:286` `gpu()`；`ffi.rs:317` `select_platform()`；单测 `ffi.rs:115` `select_platform_resolves_index_and_vendor`。
- **验证**：`cargo test --features opencl -p llm-device --lib` 69 passed / 0 failed；Win 重 build check 通过；`LLM_OPENCL_PLATFORM=intel` 正确选中 platform[0] UHD750。

### 探针 — FP16 发射速率对照

- **新增**：`crates/benches/src/c/half.c`，`hprobe_f32acc`（:15）/ `hprobe_hhacc`（:62）；`benchocl.rs:307` `ocl_half` 子命令；`ocl.rs` 裸字节上传 `write_raw`。
- 用途：剥离内存子系统，单独量化 Xe-LP half 管道在 OpenCL 代码生成下的真实吞吐，作为是否值得做完整 half GEMM 的判据。

### A/B — 编译选项（无收益）

- 基线 `-cl-std=CL2.0`：518.1 best；追加 `-cl-mad-enable -cl-denorms-are-zero -cl-no-signed-zeros`：517.4 best。噪声内持平。
- 输入为正态量级、无 denorm；Intel GPU 指令本就是 FMA。`-cl-fast-relaxed-math` 按旧仓 §15 纪律禁用（破坏数值一致性）。

## 5. 已证伪路径（旧仓 §5.2 继承 + 本轮复核）

- 内核形状：64×128 / 128×128 / 64×64 / 32×128 / 256×64；BK24 / BK32；SG16；4×16/线程；256 GRF；静态双缓冲；M-fastest / snake / Morton 排序。
- 内存路径：去 SLM 直读 global；L1 + subgroup broadcast；image2d block-read；global block-read8；2D block IO（TGL 驱动不支持 LSC）。
- 算法：一级 Strassen（SLM 往返税超过 12.5% FLOP 节省）。
- 本轮：安全数学编译选项无收益；half 全程累加相对 float 累加无额外收益。

## 6. 可达边界与 P2 候选

### 6.1 本设备 / 本精度内的剩余空间

- FP32 同精度：完整内核已达 f32 纯 FMA 上界的 95.6%，理论余量 ≤4.4%；指令发射 + SLM 往返 + barrier 是瓶颈，非 DRAM（算术强度 21.3 FLOP/B，远离带宽 roofline）。
- “指数级提升”（×10）在 32EU 核显上不成立：受 EU 数量、SIMD 宽度、无 XMX 硬约束。

### 6.2 候选 P2（不在骨架期预埋，附取舍）

| 候选 | 预期量级 | 前置条件 / 风险 |
| --- | --- | --- |
| 完整 FP16 GEMM（half 载入 SLM，float 累加） | 探针 643.7 × 完整效率 0.956 ≈ **615 GF/s** 量级 | 需补 half buffer 上传/回传、f64 抽样对拍；half 权重存储与反量化链路配套；仍远低于 1230 |
| INT8 量化 GEMM | 不可先验乐观；向量 ALU 倍率未获可信实测 | **Xe-LP(UHD750) 无 XMX/DPAS 张量核**（DPAS 属 Xe-HPG/Alchemist 起）；int8 只走普通向量 ALU，无专用 DP4A 管道。首轮朴素寄存器探针被 IGC 常量折叠/DCE，报告 6736 GOPS（=5.06× 名义峰值，物理不可能），**不可采信**（见 §8.6）；须在完整内存 GEMM 内核 + 读回校验下复测，不预设能力位 |
| oneMKL SYCL 委托 | 历史 562–571 GF/s（f32） | Win 上 oneMKL / oneDNN 未装，需重装 oneAPI base kit + wrapper 库；仅 f32 SGEMM 验证过 |
| 换独显 / 带 XMX 设备 | 受目标设备峰值约束 | 超出本审计范围 |

### 6.3 复测命令

```bat
cd C:\Users\fei\llm-opt
set "LLM_OPENCL_PLATFORM=intel"
D:\cargo-target\llm-opt\release\benchocl.exe ocl_solo     :: f32 生产内核
D:\cargo-target\llm-opt\release\benchocl.exe ocl_std      :: f32 纯标准基线
D:\cargo-target\llm-opt\release\benchocl.exe ocl_probe    :: 四段归因
D:\cargo-target\llm-opt\release\benchocl.exe ocl_half    :: FP16 管道探针
D:\cargo-target\llm-opt\release\benchocl.exe ocl_info     :: 设备扩展/能力枚举
D:\cargo-target\llm-opt\release\benchocl.exe ocl_i8        :: INT8 探针（首轮失真，数字不采信，见 §8.6）
```

## 7. 正向结论

- 当前 `sgemm_xe` 在 UHD750 OpenCL 上已处于 f32 可达区间的高位（77.8% 峰值 / 95.6% 纯 FMA 上界），继续在同精度同内核形状内调参收益已接近收敛。
- 平台选择缺陷（P0）已修复并补单测；half 探针为后续精度路线提供了可复现的真机判据。
- 任何 “1230 / 1560 GF/s” 级别的目标都必须换精度口径或换设备；在 UHD750 OpenCL f32 上，可验证的上界就是本轮实测的 540 GF/s（纯 FMA）/ 517 GF/s（完整 GEMM）。1567 已溯源为 A3000 CUDA 着色器 FP16（§3.3 链 B），1500–1512 为 UHD750 Vulkan 纯 FMA 探针（§3.3 链 A），均不构成 OpenCL 核显 GEMM 的可达基准。

## 8. 骨架仓 OpenCL 桥契约审计与自洽化（2026-12-01）

> 对象：骨架仓 `/Users/fei/Documents/llm/.cargo/device/opencl.toml` 内嵌桥 `OCL_SOURCE`（L4 动态编译；设备发射属冻结边界，本轮未在真机编译该桥）。Rust 侧仅按 ABI 符号名 `llm_sgemm / llm_hgemm / llm_cap_flags` 动态挂载，不感知桥内 split-K 细节。

### 8.1 修复前断裂（逐行定论）

| # | 缺陷 | 修复前锚点 | 后果 |
| --- | --- | --- | --- |
| A | `f16_reduce` 归约内核在源码段从未定义，host 却 `clCreateKernel(prog,"f16_reduce")` | Engine `kred` 字段；`engine_create()` 创建 `kred` | `kred=NULL` → `k16` 被联动清零 → `llm_hgemm` 条件恒 false，**f16 内核即使编译成功也从不被调用**，整路回退主机转 fp32 |
| B | split-K 契约 host/内核双向错配：host 按 `chunks=ceil(K/1024)` 分配 fp32 部分和 `hp`、3D grid；`sgemm_xe_f16` 却遍历整 K、half 累加后直接写全局 half C，不写部分和、不感知 chunk 维度；内核签名 `(A,B,C,M,N,K)`，host 却把 `hp` 绑到 arg2（C 指针位） | `Engine.hp`；`llm_hgemm` 分配/3D grid/arg 绑定 | 参数错位 + 部分和从未写入，归约读垃圾；split-K 为未接通死支路 |
| C | 网格/swizzle 维度错配：内核用 `get_num_groups(1)` 取列块数，host `gws[1]=16 / lws[1]=16` 使 group(1) 数恒为 1；`gws[0]` 又多乘线程宽 8 | f16 内核 `nt=get_num_groups(1)`；host `gws[3]` | 列块被压成 0，行块映射失真；工作组数与线程维度混淆 |
| D | tile 形状错配：内核 `XE_BN=32`，host 却按 `n/64` 切分、门禁 `n%64==0` | f16 `XE_BN 32`；host `nt=ceil(n/64)`、`n%64` | n=64 时只覆盖前 32 列；对齐门禁与 tile 不符 |

### 8.2 本轮自洽化修复（符号锚点）

- **内核** `sgemm_xe_f16`（opencl.toml:550）：列块数改为按 tile 自算 `nt=(N+XE_BN-1)/XE_BN`（:558），1D `gid=get_group_id(0)` 展开、`tn=gid%nt`，与 f32 `sgemm_xe`（:443）的网格约定对齐；去掉对 `get_num_groups(1)` 的错误依赖。
- **删除 split-K 死支路**：移除 `Engine.kred` / `Engine.hp` 字段、`f16_reduce` 内核创建与回退联动、`chunks` / 部分和分配 / 3D grid / 归约内核启动；`Engine.k16` 字段见 :644，内核创建见 :695。
- **host** `llm_hgemm`（:863）改为单内核整 K 路径：参数绑定对齐内核签名 `(A,B,C,M,N,K)`；`mt=ceil(m/128)`、`nt=ceil(n/32)`（:881）；`gws={mt*nt*8,16}`、`lws={8,16}`（:883–884）；门禁 `m%128==0 && n%32==0 && k%16==0`（:870，与 BM128 / BN32 / BK16 一致）；不满足或分配失败仍回退主机转 fp32。
- **能力画像** `firmware.toml` opencl 段：补注 Xe-LP 无 XMX/DPAS 张量核、int8 仅普通向量 ALU，不映射 `tensor_core`、不预设 int8 能力位。
- 验证：`cargo check` / `cargo test --workspace` 通过；registry 对 `opencl.toml` 的声明式解析测试全绿。桥内 C++/OpenCL 编译与真机发射仍属 P2 冻结边界，本轮未编译。

### 8.3 调研依据（能力边界）

- Intel NEO GPU 平台 OpenCL 暴露 `cl_khr_fp16`，half 为硬件加速（非软件模拟）；核显 UHD750 走 OpenCL 3.0 NEO。本设备 fp16 扩展已真机枚举确认在位（见 §8.5）。
- XMX / DPAS（`cl_intel_subgroup_matrix_multiply_accumulate`）属 Xe-HPG（Alchemist/Arc）及以后；**Xe-LP（Gen12 核显，UHD750）无该张量管道**。`cl_khr_integer_dot_product` 扩展在位，但点积由 8-wide SIMD 向量 ALU 执行，无专用矩阵引擎 / DP4A 管道。
- Xe-LP EU 吞吐（ops/clk/EU，oneAPI 指南）：FP32 8、FP16 16、INT16 16、INT8 32；INT8 名义峰值 32EU×1.3GHz×32 ≈ 1331 GOPS，但是否在 OpenCL 代码生成下兑现须真机探针实测。
- 来源：Intel Xe-LP 架构对比（XMX Ops/Clock Xe-LP = “-”）、oneAPI GPU Optimization Guide（Xe-LP EU 数据类型与吞吐）、Intel OpenCL features 页（cl_khr_integer_dot_product GPU Client 全支持）、Intel OpenCL GEMM sample（SLM tiling / work-group 权衡）。

### 8.4 仍挂起的 P2 项

- 桥 C++/OpenCL 在 Win 真机编译装载、f16 内核数值对拍（fp32 oracle 容差）。
- f16 `half4` 对齐载入依赖行首与 K 对齐；当前内核无 edge 分支，仅整块对齐形状放行，其余回退 fp32。非对齐形状的边界处理留 P2。
- 脚手架 `ocl_info` 的标量属性读取按 4 字节 `cl_uint` 解包，对 `size_t`/`ulong` 属性（SLM 容量、子组宽、half fp config）返回 None；扩展串枚举不受影响。修 `info_size_t` 读取为本地小项。

### 8.5 真机枚举结果（2026-12-01，`benchocl ocl_info`，UHD750）

设备：Intel(R) UHD Graphics 750，32 EU @1300 MHz，驱动 32.0.101.7088，OpenCL 3.0 NEO。

| 能力 | 扩展 / 属性 | 结果 | 架构含义 |
| --- | --- | --- | --- |
| FP16 | `cl_khr_fp16` | **在位** | half 载入/内积路径有真机前提；桥 `llm_hgemm` fp16 条件成立 |
| 子组 | `cl_intel_subgroups` / `cl_intel_required_subgroup_size` | **在位** | Intel 自有前缀（非 `cl_khr_subgroups`，后者未命中）；子组宽 8 |
| 子组 char/short | `cl_intel_subgroups_char` / `cl_intel_subgroups_short` / `cl_intel_subgroups_long` | **在位** | 8/16/32 位子组向量原语可用 |
| 整数点积 | `cl_khr_integer_dot_product` | **在位** | int8/int16 点积可编；但走 8-wide SIMD 向量 ALU，非矩阵引擎 |
| 字节可寻址 | `cl_khr_byte_addressable_store` | **在位** | char 级存取可用 |
| 2D block IO | `cl_intel_subgroup_2d_block_io` | **未命中** | 与旧仓证伪矩阵一致（TGL 驱动 LSC 不支持） |
| DPAS / 张量核 | `cl_intel_subgroup_matrix_multiply_accumulate` | **不在列表** | Xe-LP 无 XMX，确认不具备张量管道 |

- 子组内原语：`cl_khr_subgroup_shuffle / shuffle_relative / ballot / non_uniform_vote / non_uniform_arithmetic / clustered_reduce` 均在位。
- 结论：fp16 是本机 OpenCL 唯一有硬件双速率支撑的上行精度；int8 扩展在位但收益属向量 ALU 倍率，须真机点积探针实测后再定能力位，不预设 `tensor_core`。

### 8.6 INT8 首轮探针失真记录（2026-12-01，不可采信）

- 探针：旧仓 `crates/benches/src/c/i8.c` `i8probe`，char4 乘 → int4 累加，几何与 half 探针同构（lws 8×16、每线程 8×2 累加），1024³、warmup 30 + min-of-50，GOPS = 2·M·N·K / sec。
- 首轮输出：**best 6736.1 / med 6259.1 GOPS**。
- 失真判定（物理复核）：Xe-LP int8 名义峰值 = 32 EU × 1.30 GHz × 32 ops/clk/EU ≈ **1331 GOPS**；6736 = 5.06× 名义峰值，超出 EU 发射上界，不可能由真实 int8 ALU 执行达成。同 harness 复跑对照：half f32acc 644.6 / hhacc 629.0、f32 纯 FMA probe2 539.5，均落在物理区间，排除计时与 harness 口径问题。
- 根因：探针全程寄存器常量、结果写回 C 后 host 不读回校验，IGC 常量传播 / 死代码消除（或 char 乘法被过度打包）使计入的乘加数与实际执行指令不符；与 §3.3 链 A 同类——纯寄存器算术压力探针易把发射上界/优化失真计成吞吐。
- 处置：**6736 / 6259 GOPS 不采信、不进性能台账**。int8 复测前置条件：①从全局载入系数切断常量传播；②host 读回 C 做非零/数值校验防 DCE；③在完整内存 GEMM 内核上测，而非纯算术探针。架构含义不变：Xe-LP 无张量核，int8 上行受向量 ALU 约束。

### 8.7 横向后端桥契约核对（2026-12-01）

把 §8.1 的断裂模式（创建未定义内核 / 参数错位 / 网格错配 / 缓冲残留）套到其余后端桥逐一核对。统一 C ABI 契约见 `driver.rs` 注释：`llm_dev_count/name` 必备，`handle/cap_flags/sgemm/hgemm/softmax/host_unregister` 按需可选。

| 桥 | 内核来源 | 导出符号 | 核对结论 |
| --- | --- | --- | --- |
| cuda | cuBLAS（无自定义 kernel） | count/name/handle/cap_flags/sgemm | 自洽；sgemm 每次调用 `cudaMalloc/cudaFree` 未复用缓冲（musa 已复用 static 缓冲），性能优化留 P2 |
| metal | MPS 预编译对象 | count/name/handle/cap_flags/sgemm/hgemm/softmax | 自洽；static 对象按 shape 复用，ARC 释放旧对象 |
| musa | muBLAS（模板 `gemm_forward`） | count/name/handle/cap_flags/host_unregister/sgemm/hgemm | 自洽；device 缓冲复用 + 持久 pin/unregister 联动 |
| sycl | oneMKL SYCL | count/name/handle/cap_flags/sgemm | 本轮补 `llm_dev_handle`（原先缺，L3 句柄契约不对称）；返回不透明序号 `idx+1`，与 cuda/musa 同构 |
| opencl | 手写 OpenCL C 内核 | count/name/handle/cap_flags/sgemm/hgemm | 断裂与修复见 §8.1–8.2 |
| rocm / vulkan | 无内嵌源码（声明式探测） | 探测/驱动符号登记 | rocm 取名符号原误登为 `hipGetDeviceName`，已核实标准入口为 **`hipDeviceGetName(char* name, int len, hipDevice_t device)`**（三参，与 Rust `FnGetDeviceName` 绑定签名一致）并修正，与 `firmware.toml` 的 `arch.fn` 对齐；`hipGetDeviceCount` 正确；`hipInit/hipCtxCreate` 属 CUDA 兼容上下文别名，接通真机时再核。vulkan 符号均为标准 API |

- 导出精度集合与 `registry.toml` 登记一致：cuda/sycl 仅 f32（无 hgemm），metal/musa/opencl 登记 f32+f16（有 hgemm）；softmax 仅 metal 登记。能力位（`cap_flags`/档案 `default_capability`）报硬件支持，`registry dtypes` 报桥已接精度，二者分层（同 musa 注释口径），如 cuda 报 fp16 能力但桥暂只接 f32，不视为不一致。
- 可选符号降级：`Bridge` 中 `handle/cap_flags/sgemm/hgemm/softmax/host_unregister` 全为 `Option`，dlsym 缺失即 `None`；hgemm/softmax 调用前 `.ok_or_else` 转 `Err`，host_unregister 走 `if let Some(f)`，无空指针解引用。
- 档案预留字段：`default_capability`/`aperture_class` 当前无 Rust 解析消费（装配层 P2），缺段不影响运行时。
- 回归：`cargo test --workspace` 405+12+93+19 passed / 0 failed，clippy 干净。
- 遗留 P2：① cuda 桥每次调用 `cudaMalloc/cudaFree` 三块未复用（musa 已 static buffer + ensure 扩容）；② rocm `hipInit/hipCtxCreate` 为 CUDA 兼容上下文别名，接通真机时核对；③ 其余 GPU 桥档案 `[device]` 预留段补齐。

### 8.8 Vulkan 后端真机核实与接入评估（2026-12-01）

**SDK / loader 真机状态（ssh win Apexly，192.168.0.65）**

- VulkanSDK `C:\VulkanSDK\1.4.363.1` 已安装成功（旧记录"无 VulkanSDK"已过时）：Bin 工具链完整——`glslc` / `glslangValidator` / `glslang`，SPIR-V 工具链（`spirv-dis/val/opt/link/cross/reflect/objdump`），`dxc`、`slang`、validation layers、`vkcube`；loader `vulkan-1.dll` 与 `vulkaninfo.exe` 在 System32。
- loader 枚举到双设备：

| 设备 | vendorID | 类型 | apiVersion | driverVersion | 矩阵 / 数值扩展 |
| --- | --- | --- | --- | --- | --- |
| Intel UHD Graphics 750 | 0x8086 | 集成 | 1.4.323 | 101.7088 | **无 cooperative_matrix**；`VK_KHR_shader_float16_int8` 在位；maxSubgroup 32 |
| NVIDIA RTX A3000 12GB | 0x10DE | 独显 | 1.4.357 | 621.14.0.0 | `VK_KHR_cooperative_matrix` + `VK_NV_cooperative_matrix` + `VK_NV_cooperative_matrix2` 在位；maxSubgroup 32 |

**接入路径与硬件依据（联网调研）**

- Vulkan 无 cuBLAS 式厂商预置 BLAS C ABI；生产 GEMM（llama.cpp ggml-vulkan、Burn Vulkan、kronos-compute）均为手写 tiled compute shader → SPIR-V，不调现成矩阵库。
- `VK_KHR_cooperative_matrix`（Vulkan 1.4 升核心）是 vendor-neutral 张量单元抽象，后端落到 tensor core / XMX / WMMA；**Xe-LP 无 XMX / 矩阵单元**，UHD750 枚举也无 coopmat 扩展，该路径在本机核显不成立。
- 同一颗 UHD750，Vulkan 与 OpenCL 共享 Xe-LP 物理上界（FP32 665.6 / FP16 1331.2 GF/s），换 API 不突破峰值；旧链 A 的 1500 GF/s 是 wgpu/WGSL 纯寄存器 FMA 探针失真（见 §3.3），不构成 Vulkan GEMM 可达性能。
- A3000 的 tensor core 经 CUDA/cuBLAS 已最优，Vulkan coopmat2 路径无额外收益。

**骨架仓现状与代码精简**

- 接线：`framework.toml` vulkan `status = Placeholder`，feature 仅挂 `libloading`（无 wgpu/ash 残留绑定）；`driver.rs` vulkan mod 走通用 `vendor_ports` 装配（context/list_devices/handle/measure/ports），与 rocm 同构；`registry.toml` 无 vulkan 内核登记（无算子桥，与"零手写着色器"约束一致）。
- 编译门控：`cargo check --features vulkan` 与 `--features backends-all` 均干净；`FrameworkStatus = Reference | Placeholder`，placeholder 不门控 L3 枚举。
- 精简结论：枚举层无死代码；与 rocm 的差异仅在 `enumerate` 与 vendor 映射，装配样板已抽进公共 `vendor_ports`。再抽需泛型化各自 ctx 类型，收益小、风险增，本轮不做。

**P2 候选（若未来接 Vulkan GEMM）**

- 仅 A3000 值得评估 NV coopmat2（tensor core）；UHD750 只能走向量 ALU compute shader，性能上界同 OpenCL（f32 ~518 / half ~615 GF/s 量级），无独立优化价值。
- 编译链 glslc/Slang→SPIR-V 已就绪；但 compute pipeline / descriptor / SSBO 内核须手写，违背当前零着色器约束，须先开 Vulkan 着色器策略档。骨架仓尚未同步 Win 编译装载，真机枚举对拍留 P2。

**调研来源**

- Cooperative Matrices 硬件约束：https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/09_Specialized_Math/02_cooperative_matrices.html
- 厂商吞吐与 XMX 定位：https://docs.vulkan.org/tutorial/latest/ML_Inference/Advanced_Topics/03_vendor_optimizations.html
- NV coopmat2 / ML in Vulkan：https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf
- Intel UHD750 支持 API 表：https://www.intel.cn/content/www/us/en/support/articles/000005524./graphics.html
