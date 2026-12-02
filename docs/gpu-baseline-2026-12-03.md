# GPU 真机基准基线快照（2026-12-03）

## 1. 基线管线口径

- 设备 matmul 基准登记在 lib 测试基座 `src/test.rs`，用例名统一 `gpu_` 前缀，`#[ignore]`，release 下经 `--ignored --nocapture` 触发。
- 报告行两类：
  - 基线可解析延迟行：`[gpu_<vendor>_matmul_<shape>_<dtype>] n=<iters> mean=<ns> p999=<ns>`，主指标入 `target/bench/gpu/measure.tsv`（lat，纳秒）。
  - 非解析后缀行：`avg/peak GFLOPS …`，`GFLOPS` 不含 `ops/s` 子串，不会被误归为吞吐档。
- xtask 阶段 `gpu-bench`（bench 分类）：`cargo test --release --lib -- --ignored --nocapture gpu_`；后端 feature 经环境变量 `LLM_BENCH_FEATURES` 注入（before-dash），不落死表。
- 归档隔离：CPU boundary 基线入 `target/bench/measure.tsv`；GPU 真机基线入 `target/bench/gpu/`。`persist` 按 `id` upsert 合并、按 id 排序，同机多后端分轮采集互不清理。
- 基线绑定同一机器画像，**跨机器数字不可直接比较**；归档在 `target/`（gitignore，机器本地）。

## 2. 后端接入现状（档案状态 + 本轮真机实测）

| 栈 | framework.toml | 真机 | 实测接通情况 |
| --- | --- | --- | --- |
| native | reference | CPU | 主机参考回退路径，常驻 |
| cuda | preview | region41 V100-SXM2 32GB / Win RTX A3000 12GB | f32 + f16 cuBLAS 内核接通（V100/A3000 真机 f16 对拍通过） |
| musa | preview | sha1 Moore Threads S4000 48GB | f32 + f16 muBLAS 内核接通 |
| metal / metal-mps | preview | 本机 MBP M5 Pro（Metal 4） | f32 + f16 MPS 内核接通 |
| opencl | preview | Win UHD750（NEO） | f32 + f16 内核接通 |
| vulkan | preview | Win UHD750 | 16×16 工作组 + 2×2 寄存器阻塞（32×32 tile）+ 1024 行带分片 f32 六档接通；f16 经桥内主机转 fp32 复用 sgemm 路径再转回 half（fp32 物化适配，非原生 half compute 内核），真机对拍通过 |
| sycl | preview | Win UHD750（oneAPI 2026.0，level-zero + opencl 后端） | 运行期须先注入 `setvars.bat`；f32 + f16 oneMKL 六/三档接通 |
| rocm | placeholder | — | 无 L4 内核工厂，未接通 |
| cuda-cudnn / cuda-nccl / metal-mpsgraph | placeholder | — | 仅登记门控与绑定声明，无真机内核 |

## 3. f32 matmul 有效算力（avg GFLOPS，按归档延迟重算）

| 后端 / 设备 | 64 | 256 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metal M5 Pro（apple） | 2.2 | 133.5 | 644.1 | 1792.2 | 2566.0 | 3660.9 |
| CUDA V100 32GB（region41） | 8.6 | 112.0 | 189.6 | 486.3 | 1123.9 | 1532.7 |
| MUSA S4000 48GB（sha1） | 2.2 | 70.0 | 369.6 | 1209.0 | 2586.0 | 4285.0 |
| Win A3000 CUDA（nvidia） | 10.1 | 188.9 | 275.4 | 666.8 | 1387.3 | 2435.3 |
| Win UHD750 OpenCL（intel） | 6.6 | 181.7 | 299.7 | 388.6 | 432.6 | 498.0 |
| Win UHD750 SYCL oneMKL（intel，setvars） | 6.9 | 147.9 | 225.2 | 426.0 | 494.6 | 545.3 |
| Win UHD750 Vulkan（intel，2×2 阻塞 + 行带分片） | 2.6 | 16.7 | 60.3 | 69.3 | 83.3 | 103.7 |

## 4. f16 matmul 有效算力（avg GFLOPS）

| 后端 / 设备 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| Metal M5 Pro（apple） | 4541.9 | 13297.7 | 20019.0 |
| MUSA S4000 48GB（sha1） | 2186.3 | 7796.3 | 10877.8 |
| Win UHD750 OpenCL（intel） | 231.7 | 240.0 | 245.6 |
| Win UHD750 SYCL oneMKL（intel，setvars） | 908.4 | 1046.6 | 1150.3 |
| Win UHD750 Vulkan（intel，fp32 物化适配） | 60.0 | 79.9 | 98.3 |
| CUDA V100 32GB（region41） | 776.0 | 2159.2 | 3221.7 |
| Win A3000 CUDA（nvidia） | 1268.9 | 3220.1 | 7161.8 |

## 5. 口径与限制

- 手动 wall-clock 路径：暖身 5 轮，逐形状固定迭代数（64/256/512/1024/2048/4096 = 200/100/50/20/10/5）；延迟取迭代均值，p999 同档回填（无分位采样）。区别于 testkit Boundary 的 p9999 量化口径。
- 大形状算力占理论峰值比例偏低：当前桥路径每次 forward 含 host↔device 上传/下载与调度开销，测到的是「桥 + 内核」端到端单迭代成本，非纯 GEMM 内核吞吐；纯内核优化属后续批次。
- Vulkan 大尺寸：朴素内核无 shared memory 分块，2048 起每线程从全局内存重载 A/B，内存流量把核显拖过 Windows TDR 看门狗（`vkQueueWaitIdle` 返回 `VK_ERROR_DEVICE_LOST`，wait ~3.1s）。本轮改为 16×16 工作组 + 2×2 寄存器阻塞（32×32 tile、BK=16，4 累加器复用 shared 装载），并按 1024 行带多次 `submit + waitIdle`，带间队列空闲让看门狗计时复位；4096 端到端 1.32s，六档对拍通过。大形状较首版分块内核 2.7–3.0× 提速（4096 34.1→103.7 GFLOPS）。
- Vulkan f16：桥无原生 half compute 内核，`llm_hgemm` 在主机侧把 u16 转 fp32、复用 sgemm compute shader 跑完再转回 half（类型直通适配，不取 fp16 张量算力），故 f16 吞吐约为同档 f32 减主机转换开销（4096 f16=98.3 vs f32=103.7）。真机 f16 对拍通过（容差 5e-2）。
- Vulkan 小形状复核（C2）：P2-B 单轮测得 256 avg 9.7 GFLOPS 一度判为 32-tile 过度划分回落；本轮干净复测 256 avg 16.7 / peak 30.0，回到旧 1×1 基线 17.1 水平，峰值反超旧值 20.7——先前回落系核显调度抖动拉低均值，非内核 tile 退化。64 档 2.6 GFLOPS 的瓶颈是每次 forward 的 host↔device 映射 / 描述符更新 / 分派固定开销，属桥内主机侧成本，调 tile 或阻塞比不回收；8×8 阻塞在 Xe-LP 上会抬高累加器寄存器压力、挤占占用，float4 向量载入仅省装载指令数，对主机主导的小形状收益有限。结论：维持现 2×2 阻塞 shader，小形状主机开销归后续 P3（设备常驻缓冲复用 / 描述符一次更新），本批不另出小 tile 管线。
- SYCL：未出数根因是运行期环境缺口——未注入 oneAPI `setvars` 时 SYCL runtime 找不到后端插件，`dev_count=0` → ctx None → 工厂回退 Reference；桥 DLL 本身编译成功。注入 setvars 后 f32 命中 oneMKL 内核；本批续接 f16（`llm_hgemm`，oneMKL SYCL half GEMM，USM shared 缓冲镜像 sgemm），真机对拍通过，4096 f16=1150.3 GFLOPS。

## 6. 复现命令

```bash
# 本机 Metal
LLM_BENCH_FEATURES=metal-mps cargo run -p xtask -- gpu-bench

# region41（CUDA 12.6，V100）
source ~/.cargo/env
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
LLM_BENCH_FEATURES=cuda cargo run --offline -p xtask -- gpu-bench

# sha1（MUSA 5.2.0，S4000）
source ~/.cargo/env
export PATH=/usr/local/musa/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:$LD_LIBRARY_PATH
LLM_BENCH_FEATURES=musa cargo run --offline -p xtask -- gpu-bench

# Win（cmd）：A3000=cuda，UHD750=opencl/sycl/vulkan
set LLM_BENCH_FEATURES=cuda
cargo run --offline -p xtask -- gpu-bench

# Win SYCL：运行前必须注入 oneAPI 环境，否则后端插件找不到、dev_count=0 回退 Reference
call "C:\PROGRA~2\Intel\oneAPI\setvars.bat"
set LLM_BENCH_FEATURES=sycl
cargo test --offline --features sycl --release --lib -- --ignored --nocapture gpu_sycl
```

离线采集依赖 `vendor/` 目录（`cargo vendor` 产物，已 gitignore，不入库）；远端 `.cargo/config.toml` 指向 `vendor/` 做 source replacement。
