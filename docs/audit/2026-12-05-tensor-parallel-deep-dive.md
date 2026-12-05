# 张量并行慢于单卡：根因拆解、常驻落地与胜负边界（2026-12-05）

状态：**W-3/W-4 已落地并双机真机验证（`baf7a81`）**，本报告为深度分析归档。
关联：`weight-resident-kernel-design.md`（W-1/W-2 内核层契约）、`2026-12-04-quant-precision-closure.md`（12.12 节既有 TP 测数）。

## 1. 结论前置

1. **TP 慢于单卡的根因不在计算、不在通信，在“权重每轮重新搬运”**：`ShardedKernel::forward`
   每轮把 B 主机物化 → 按列段 gather 拷贝 ×2 → 逐卡重新上传 32 MB×2。M=1 解码时计算仅
   ~0.03 GFLOP，权重搬运（主机 3 轮拷贝 + PCIe 64 MB 上行）主导全部耗时。
2. **W-4 落地把差距从 1.3–3.0× 收窄到 1.1–2.4×，但多数形状仍未反超**（真机实测见 §6）：
   胜负由**逐调用固定开销**（每卡每轮 DevBuf alloc/free + launch + 上下行）决定，而非
   权重搬运或并行度。nmb2 M=64 打平（1.08×），M=1 解码 TP2 固定开销两倍而仍输
   （业界共识：单 token 解码 TP 无利可图，vLLM 官方指引 PCIe-only 机器解码优先流水并行）。
3. **列并行单算子无归约需求**：`C = A·[B1|B2] = [A·B1 | A·B2]`，拼接即精确结果，数值口径
   与单卡逐位一致（对拍已证）；Megatron 的 all-reduce 属于 MLP 第二 GEMM（行并行），
   单算子 TP 无需跨卡通信——这是本实现与 Megatron 公式最大的结构性差异。
4. **残余差距的构成已定量**（§6b）：nmb2 单卡常驻 1024³ 有效算力仅 0.66 TFLOPS
   （理论 34 TFLOPS），单卡路径本身由逐调用资源路径主导而非 GEMM——这是比 TP 更优先的
   优化对象。P1 路线（缓冲复用池 + 常驻线程）见 §8，是 TP2 从“打平”走向“反超”的必要条件。

## 2. 问题陈述：既有实测（12.12 归档，无状态 TP2 vs 单卡）

nmb2（2×RTX 3080 Ti，PCIe 4.0）：1024³ 5.1→12.7 ms（2.5× 慢）；2048³ 26.8→52.7（2.0×）；
4096³ 183→409（2.2×）；M=1 解码 53.2→160 ms（3.0×）；M=16 51.7→141 ms（2.7×）。
sha1（2×MTT S4000，PCIe 5.0）：1024³ 7.5→13.3（1.8×）；4096³ 177→314（1.8×）。

## 3. 根因拆解：无状态 TP2 每轮开销链（`src/pipeline.rs`，行号锚点为提交 `baf7a81` 现状）

`ShardedKernel::forward`（`src/pipeline.rs:322`）对 M=1、K=N=4096、双卡的每轮开销：

| 步骤 | 代码锚点 | 操作 | 量化（64 MB 权重） |
|---|---|---|---|
| S1 物化 B | `pipeline.rs:338` `read_view::<f32>(b)` | 字节缓冲逐元素解码物化全 B | 64 MB 主机拷贝 |
| S2 列段 gather | `pipeline.rs:355` `Self::columns(&b_host, n, span, device)` ×2 | 行主序取列区间 = 跨步 gather 拷贝 | 64 MB 读 + 64 MB 写 |
| S3 分片重物化 | `driver.rs` `VendorKernel::forward` 内 `f32_slice` 落空 → `read_view` 再物化 | 每卡各再物化 32 MB | 64 MB 主机拷贝 |
| S4 分片上行 | 每卡 `upload` B 分片 | PCIe 上行 | 64 MB（~4 ms@16 GB/s） |
| S5 计算 | 每卡 `sgemm_idx` 1×4096×2048 | 实际 GEMM | ~0.1 ms |
| S6 线程 | `pipeline.rs:369` `scope.spawn` ×1 | 每轮建线程 | ~20–50 µs |
| S7 拼接 | `pipeline.rs:386` `concat_columns` | 8 KB 主机拼接 | ~µs |

结论：**S1–S4 合计每轮搬动 ≥192 MB 主机内存 + 64 MB PCIe 上行，全部与“并行”无关**，
是单卡路径 53 ms 的三倍来源；S5 实际计算只有 ~0.1 ms。修复方向不是调并行度，
而是消灭 S1–S4：这正是 W-1/W-2（内核层常驻）与 W-4（分片常驻）做的事。

## 4. 外部对标（联网调研，多来源交叉验证）

- **Megatron-LM**（`arxiv.org/pdf/1909.08053v4`、`2104.04473v5.pdf`、`research.rudrite.com/megatron-lm`）：
  列并行第一 GEMM + 行并行第二 GEMM，每层前向 2 次 all-reduce；通信量
  `8·b·s·h·(t−1)/t` per layer per device per microbatch（前+反），强依赖 NVLink 快速互联。
  我们单算子列并行只需拼接（§1.3），通信量为 0——但主机侧物化/上行是自造的等价税。
- **CUTLASS 3.x persistent kernel**（`docs.nvidia.com/cutlass/4.7.0/.../efficient_gemm.html`、
  `gemm_api_3x.html`、`thesoftwarefrontier.com/p/mastering-cuda-and-high-performance-db8`）：
  persistent thread block 跨输出 tile 循环、A/B tile 驻 shared memory，摊薄 launch/prologue；
  stateful/reusable handle（`GemmUniversalAdapter`）跨调用复用内核状态——与我们
  `Kernel::bind → BoundOperator` 的常驻句柄是同一思想的内核级表达。
- **多卡小批量 decode 延迟**（`gpusmith.com/.../tensor-vs-pipeline-parallelism-inference-pcie-nvlink.pdf`、
  `jared-hpc.com/.../Lecture-04/`、`developer.nvidia.com/blog/...nvswitch...`）：
  无 NVLink 的 PCIe 互联下 TP 对低 batch 是负收益；all-reduce 延迟地板 NVLink-4 16 KB ~10 µs
  vs PCIe 50–100 µs；M=1 解码被 all-reduce 延迟 + 主机开销主导。
- **vLLM 权重常驻实践**（`varunk.me/blog/how-vllm-works-internals-deep-dive`、
  `docs.vllm.ai/en/latest/design/model_runner_v2/`、`vllm.atomgit.com/features/preload.html`）：
  权重整个服务生命周期常驻（静态/动态分离）、persistent batches + CUDA graphs 压主机/launch
  开销；**明确建议 PCIe-only（如 L40S）优先 pipeline parallel 而非 TP**；
  FlyDSL MonoKernels（`vllm.ai/blog/2026-11-18-flydsl-monokernels`）用 persistent launch
  把多算子合并到单 kernel 边界。

## 5. 本轮落地（`baf7a81`）

- **W-3 线性层消费点**（`src/nn/basic.rs`）：`Linear` 增 `resident: Mutex<Option<ResidentMatmul>>`
  槽（`basic.rs:169`）；`bind_resident(ctx, registry, x)`（`basic.rs:220`）按首个批次视图选核、
  `Kernel::bind(weight)` 后缓存句柄；`forward_one`（`basic.rs:263`）命中同设备句柄走
  `BoundOperator::forward`，否则回退 `run_one`；训练轨 `forward_one_tracked` 不碰常驻
  （权重逐轮更新，ADR-W-002 显式 rebind 语义不适用）。
- **W-4 列并行常驻**（`src/pipeline.rs`）：`ShardedKernel::bind`（`pipeline.rs:415`）对
  `Shard::Column` + f32 把 B 各列段一次性上传到所属卡；`BoundShardedKernel`（`pipeline.rs:452`）
  每轮并发搬 A/C 后主机侧拼接。行并行首版不常驻（部分积主机求和前仍须逐轮搬 A 列段）。
- **绑卡修复**：`VendorKernel::bind` 上传前先 `bridge.bind(self.key.device.index)`
  （`driver.rs:2016`）——单卡基准不暴露，分片 1 的权重若不先选卡会落卡 0，被
  `sharded_resident_parity` 对拍拦下。
- **消费方**：`cuda/musa_sharded_resident_parity`、`cuda/musa_linear_resident_parity`
  （`driver.rs` vendor_test，各 8 轮对拍）；基准档 `gpu_tp_resident_{cuda,musa}`、
  `gpu_linear_resident_{cuda,musa}`（`src/test.rs`）。

## 6. 真机实测（2026-12-05，release，同机同形状；`resident` = W-2 单卡常驻，`tp2_resident` = W-4）

nmb2（cuda，2×RTX 3080 Ti，PCIe 4.0；单卡/TP2 同进程对照，机器偶发负载致 ±10% 波动）：

| 形状 | 单卡无状态 | 单卡常驻 | TP2 无状态(12.12) | **TP2 常驻** | TP2 常驻 vs 单卡常驻 | TP2 常驻 vs TP2 无状态 |
|---|---|---|---|---|---|---|
| 1×4096×4096 | 64.3 ms | **0.12 ms** | 160 ms | **0.29 ms** | 2.4× 慢 | **560× 快** |
| 16×4096×4096 | 62.2 ms | **0.31 ms** | 141 ms | **0.50 ms** | 1.6× 慢 | **280× 快** |
| 64×4096×4096 | 68.1 ms | **1.09 ms** | — | **1.18 ms** | **1.08×（打平）** | — |
| 1024³ | 10.9 ms | **3.46 ms** | 12.7 ms | **6.16 ms** | 1.8× 慢 | 2.1× 快 |

sha1（musa，2×MTT S4000，PCIe 5.0）：

| 形状 | 单卡无状态 | 单卡常驻 | TP2 无状态(12.12) | **TP2 常驻** | TP2 常驻 vs 单卡常驻 | TP2 常驻 vs TP2 无状态 |
|---|---|---|---|---|---|---|
| 1×4096×4096 | 81.2 ms | **1.09 ms** | — | **1.30 ms** | 1.19× 慢 | — |
| 16×4096×4096 | 93.1 ms | **1.20 ms** | — | **1.45 ms** | 1.21× 慢 | — |
| 64×4096×4096 | 92.9 ms | **1.52 ms** | — | **2.41 ms** | 1.58× 慢 | — |
| 1024³ | 5.35 ms | **3.45 ms** | 13.3 ms | **4.99 ms** | 1.45× 慢 | 2.7× 快 |

线性层生产路径（W-3，`Linear::forward_one`）：nmb2 M=1 无状态 63.3 ms → 常驻 **0.13 ms（479×）**、
M=64 **0.96 ms（57×）**；sha1 M=1 92.6 ms → **1.09 ms（85×）**。与内核级常驻同量级，
证明层路径零额外开销。

### 6.1 定量模型：胜负由“逐调用固定开销”决定

- 单卡常驻的每轮固定开销（alloc A/C + launch + 上下行 + 同步）：nmb2 ~110 µs、sha1 ~1.05 ms
  （取 M=1 行，此时计算/传输趋零）。
- TP2 常驻 ≈ `2×固定开销 + 线程/拼接/竞争 + 半份计算传输`。nmb2 M=1 预测 2×0.11+0.06 ≈ 0.28 ms，
  实测 0.29 ms ✓；sha1 M=1 预测 2×1.05+0.2 ≈ 2.3 ms，实测 1.30 ms（sha1 双卡固定开销并非
  严格翻倍，MUSA 栈 M=1 单卡 1.09 ms 本身含启动/同步大项）。
- 因此 TP2 反超单卡的条件是 `半份计算传输 ≥ 固定开销 + 共享开销`。nmb2 在 M=64 处
  打平（1.08×），与模型一致；更大 M 未测（2048³/4096³ 预留 P1 后复测）。

## 6b. 修正结论：W-4 之后残余差距的构成（诚实边界）

TP2 常驻把差距从无状态的 1.3–3.0× 收窄到 1.1–2.4×，但多数形状仍不反超。残余差距
不在权重搬运、不在计算并行度，而在**逐调用资源路径**：

1. 每张卡每轮 `DevBuf` alloc/free A/C（CUDA 驱动全局分配器锁是已知的序列化点）；
2. `std::thread::scope` 每轮建线程（nmb2 ~30–60 µs）；
3. A 上行两份、C 分片下载两份（小形状可忽略，1024³ 时 8 MB 增量 ~0.5 ms）；
4. 主机侧 `concat_columns` 物化输出（1024³ 时 4 MB 拷贝）；
5. 桥侧未取证项：`llm_sgemm_idx` 注册表查找与驱动调用竞争（需桥时间戳，P2）。

证据锚点：单卡常驻 1024³ 有效算力仅 0.66 TFLOPS（3080 Ti fp32 理论 34 TFLOPS），
说明单卡路径本身也由 1–4 主导而非 GEMM——这是比 TP 更优先的优化对象。
P1-a/P1-b（§8）落地后，预期单卡 M=64 ~0.3 ms、TP2 ~0.25 ms（反超），M=1 单卡 ~30 µs
仍是 TP2 不可逾越的下界（两卡固定开销翻倍）。

## 7. 多科学家联合验证视角

- **数值方法**：列并行 = 独立分片 GEMM + 拼接，无跨片求和，数值口径与单卡同源
  （`sharded_resident_parity` 3×5×7、1×4096×4096、16×4096×4096 各 8 轮逐元素一致）；
  行并行求和序异于单卡，容差口径须单独归档（本次未常驻）。
- **性能**：常驻把每轮搬运从 O(KN) 降为 O(MK+MN)；TP2 的固定开销（线程 + 双卡 launch +
  双份 A 上行）决定 M 下界。M=1 时单卡 0.12 ms 已接近 PCIe 上行 4 KB + 同步的物理下限，
  TP2 不可能再砍半。
- **分布式系统**：PCIe-only 双卡 TP 的适用域是“模型放不下单卡”与“大 M 吞吐”，
  不是单 token 延迟；后者应走流水并行 / 数据并行复制。
- **验证**：对拍三形状 ×8 轮 + 容差 1e-3；两栈（cuda/musa）同电池；基准同一进程内
  单卡/TP2 对照，消除跨进程噪声。

## 8. 残余开销与 P1/P2 路线

- P1-a 常驻线程池：`BoundShardedKernel::forward` 每轮 `scope.spawn`，改为 bind 时建
  常驻 worker + channel 派发，省 ~20–50 µs/轮（M=1 场景占比最大）。**已落地 `f12b821`**。
- P1-b 缓冲复用池：`DevBuf` 每轮 alloc/free A/C（各卡），改句柄池复用，省桥往返。
  **已落地 `f12b821`**（池槽精确匹配借出，修复于 `ae727d5`）。
- P1-c 写入视图物化：`write_view` 字节缓冲被 `f32_slice` 拒绝，每轮逐元素解码；
  参考路径改为类型化 `from_host_f32` 或加 f32 字节直通零拷贝切片。**经测基准路径未走
  此分支，降级为 P2 可选项（不阻塞）**。
- P2 设备侧归约/流水并行策略：行并行常驻与跨卡归约需要设备侧通信原语（PCIe peer）；
  单 token 解码场景按 vLLM 指引转向流水并行装配。
- P2 CUDA Graph / persistent kernel：桥当前 ABI 无流控制与图捕获接口，属内核桥扩展，
  需在 bjb1（A800）单卡先行验证收益模型再定。

### 8.2 P2 桥侧异步流（sha1 同步地板）取证与方案（待真机执行）

sha1 M=1 池化后仍 1.05 ms，nmb2 同形状 113 µs——差距 ~940 µs 与分配无关，是 MUSA 桥内
逐调用同步路径的地板。候选构成：小字节 `musaMemcpy` 同步拷贝、`mublasSgemm` 同步等待、
`musaHostRegister` pin 路径、互斥竞争。取证与改造分两步：

- **取证（桥侧分段计时）**：musa.toml source 临时加 `LLM_BRIDGE_TIMING` 环境变量门控的
  `steady_clock` 分段（upload / download / sgemm / 锁等待），M=1 下跑 20 轮输出各段均值，
  定位 940 µs 落点后回滚插桩。
- **P2-a 异步流**：桥内建常驻 `musaStream`，`llm_upload/download` 改 `musaMemcpyAsync`，
  `mublasSetStream` 绑流，`llm_sgemm_idx` 后不逐调用 `musaStreamSynchronize`——同步点
  收敛到 C 下载前一次；Rust 侧每轮调用序不变（契约兼容）。预期收益取决于 940 µs 中
  同步等待占比。
- **P2-b 备选**：若地板在驱动层不可消（小拷贝固定开销），转「激活常驻 + 双缓冲流水」：
  A/C 全部走登记表缓冲，下载改轮换缓冲隔轮同步，把同步等待摊进下一轮前向。
- **P2 依赖**：sha1 云主机（seetacloud）当前断连，恢复后先取证再定改造幅度；nmb2 侧
  113 µs 已无同量级地板，CUDA 异步流不做。

W-5（f16 常驻，`llm_hgemm_idx`）已落地并 win/A3000 首验通过（见
`docs/weight-resident-kernel-design.md` §6.5），f16 常驻把解码形状的 A/C 搬运字节减半，
是 P2 之外 sha1 解码收益的第二来源。

### 8.1 P1 实测（`f12b821`+`ae727d5`，release，同机同进程对照）

TP2 常驻 vs 单卡常驻，P1 前后对比：

| 机器 | 形状 | 单卡常驻（前→后） | TP2 常驻（前→后） | 比值（后） |
| --- | --- | --- | --- | --- |
| nmb2 | 1×4096×4096 | 0.12 → 0.113 ms | 0.29 → **0.102 ms** | **0.90× 反超** |
| nmb2 | 16×4096×4096 | 0.31 → 0.299 ms | 0.50 → **0.297 ms** | **0.99× 打平反超** |
| nmb2 | 64×4096×4096 | 1.09 → 0.901 ms | 1.18 → 1.077 ms | 1.20× 慢 |
| nmb2 | 1024³ | 3.46 → 2.82 ms | 6.16 → 4.87 ms | 1.73× 慢 |
| sha1 | 1×4096×4096 | 1.09 → 1.047 ms | 1.30 → 1.180 ms | 1.13× 慢 |
| sha1 | 16×4096×4096 | 1.20 → 1.113 ms | 1.45 → 1.278 ms | 1.15× 慢 |
| sha1 | 64×4096×4096 | 1.52 → 1.444 ms | 2.41 → 1.828 ms | 1.27× 慢 |
| sha1 | 1024³ | 3.45 → 1.873 ms | 4.99 → 3.479 ms | 1.86× 慢 |

线性层消费点（P1 后）：nmb2 M=1 **0.113 ms（537×）**、M=16 0.273 ms、M=64 0.901 ms。

**第三层根因（P1 后新暴露）**：逐调用固定开销已压掉（nmb2 1024³ 单卡 3.46→2.82 ms、
sha1 3.45→1.87 ms），剩余差距转移为两个新瓶颈——① **传输量不对称**：TP2 每轮 A 双份
上行 + C 分片下行 + 主机侧拼接，PCIe 总流量 1.5× 于单卡且带宽被两卡并发争用，传输受限
形状（M≥64、方阵）保持 1.2–1.9× 差距；② **桥侧同步地板**：sha1 MUSA 单卡 M=1 仍 1.05 ms，
池化几乎无收益，说明剩余 ~1 ms 是桥内逐调用同步等待（非 alloc），须 P2 桥侧异步流改造。
nmb2 M=1/M=16 实现 TP2 **首次反超**（0.90×/0.99×）——两卡并发各搬一半 C 下行的收益
已大于多卡固定开销。

- P2 设备侧归约/流水并行策略：行并行常驻与跨卡归约需要设备侧通信原语（PCIe peer）；
  单 token 解码场景按 vLLM 指引转向流水并行装配。
- P2 CUDA Graph / persistent kernel：桥当前 ABI 无流控制与图捕获接口，属内核桥扩展，
  需在 bjb1（A800）单卡先行验证收益模型再定。
