# 权重常驻显存 · 内核层绑定契约设计（Weight-Resident Kernel）

状态：W-1/W-2/W-3/W-4 已落地并双机真机测数（`942f7a9`+`73ab561`+`baf7a81`，见 §6 实测）；P1 已落地（`f12b821`+`ae727d5`，见 §6.3）；W-3 生产链路已接线（`c0b27a6`：`Layer::bind_resident` 递归 + `AssembledModel` 首前向装载绑定 + rebind 入口）；W-5 f16 常驻已落地（`4a5bbcb`+`a07151f`：桥补 `llm_hgemm_idx` + bind/forward f16 分支，win/A3000 + sha1/MUSA 对拍已过、sha1 基准全档位 ~2×，见 §6.5；win 补验已过（基准见 §6.5））；P2 取证已闭环（deep-dive §8.2：sha1 D2H 字节线性主导、桥侧不可消、f16 即最优解）；W-6 f16 列并行常驻已落地（`9a24293`：TP2 解码形状打平单卡、大形状落后，判据反证——TP 在 sha1 带宽墙下不可快于单卡，见 deep-dive §8.3）。

范围：本文只补“内核如何复用一份已上传的权重缓冲”这一块。Storage 接缝、设备缓冲分配/拷贝/释放原语、内存池簿籍不在本文，见既有文档 `device-storage-resident-design.md`（ADR-S-001…S-006，P2-1…P2-4）与 `phase2-a1-s3a-device-buffer-plan.md`（定稿 A，`DevBuf` / `llm_sgemm_idx`）。

## 1. 为什么现在做：真机实测依据

2026-12-05 发布模式实测（归档 12.12，`docs/audit/2026-12-04-quant-precision-closure.md`）：

- 单卡 nmb2，M=1、K=N=4096 解码：**53.2 ms/次**，其中计算量仅约 0.03 GFLOP，耗时几乎全部花在每次调用重新上传 64 MB 权重。
- 张量并行（tensor_world=2）在所有已测形状慢于单卡 1.3–3.0 倍，根因同一条：内核接口无状态，权重每次调用重新上传，并行还要额外在主机侧切分、拼接并把激活上传两遍。
- 结论：**权重一次上传、跨调用复用**是端到端最大收益项；它同时是让张量并行有意义的前提。

`Storage` 层设计已把“设备常驻缓冲”与“权重/激活分簿籍”定稿，但没有任何文档落到内核消费面：`VendorKernel::forward` 如何用一份已驻留的 B 缓冲跑很多次前向。本文补这块。

## 2. 现状核对（逐锚点）

- 内核擦除端口：`Operator::forward(ctx, inputs)` / `Kernel::key()/strategy()/autotune_cost()` 在 `src/api/operator.rs:36,60`；`Inputs<'a> = &'a [TensorView]`、`Outputs = Vec<TensorView>` 在 `src/api/contract.rs:11,14`；另有 `ExecutableKernel::forward(ctx, inputs)` 只暴露前向（`operator.rs:76`）。
- 厂商内核 `VendorKernel`（`src/device/driver.rs:1605`）持 `Arc<Ctx>`；`Ctx.bridge: Arc<Bridge>`。f32 矩阵乘 `forward`（`driver.rs:1851`）零拷贝借主机切片后走 `sgemm_idx`（`driver.rs:1720`）：每次 `DevBuf::alloc` A/B/C → `upload` A+B → `llm_sgemm_idx(m,n,k, a_idx,b_idx,c_idx)` → `download` C → `release_all`。
- `DevBuf`（`driver.rs:1509`）是桥登记表索引句柄（`index: i64`，负为错误），持 `free/upload/download` 函数指针，显式 `release` 幂等置 `-1`，首版不挂 Drop（s3a 裁决 6.4）。`llm_sgemm_idx` 已在 metal/cuda/sycl/vulkan 接通并真机对拍、musa 桥同构回填（s3a 文档第 6 行注记）。
- f16 走主机指针 `hgemm`（`driver.rs:1789`），**没有 `llm_hgemm_idx`**，故首版常驻只覆盖 f32。
- 消费点：线性层把权重作为 `Parameter` 存进 `store`，前向 `run_one(ctx, registry, op, &[x, weight], label)`（`src/nn/basic.rs:220-224`）。权重是逐调用从 `store` 取出的 `TensorView`，内核不保存任何权重状态。
- 张量并行：`ShardedKernel`（`src/pipeline.rs:205`）持 `Vec<(DeviceId, Arc<dyn Kernel>)>`，`forward`（`pipeline.rs:321`）每次把 B 主机切分、逐片重新上传。

**缺口**：没有“把 B 上传一次并跨调用复用”的内核接口，也没有对应的生命周期契约。

## 3. 接口提案

在 `src/api/operator.rs` 增一个前向句柄端口，并在 `Kernel` 上增一个**默认返回 `Ok(None)` 的选做方法**：

```rust
/// 一次前向、只传激活；权重在 bind 时已上传到设备并随句柄存活。
pub trait BoundOperator: Port {
    fn forward(&self, ctx: &dyn ExecutionContext, x: &TensorView) -> Result<Outputs>;
}

// Kernel 上新增（不改 forward([x, w]) 契约）：
fn bind(&self, b: &TensorView) -> Result<Option<Arc<dyn BoundOperator>>> {
    Ok(None) // 不支持常驻的内核继承默认回退
}
```

不新增独立 `ResidentKernel` trait：从 `Dispatcher::select` 拿到的 `Arc<dyn Kernel>` 无法在不引入
`Any` 对象边界的条件下下转到 `Arc<dyn ResidentKernel>`（仓库在 `src/nn/ssm.rs` 明确回避 `Any`
下转）。把 `bind` 做成 `Kernel` 上的默认 `Ok(None)` 方法，层/加载器直接 `kernel.bind(b)` 即可，
未实现方零改动、零 `Any`。`ResidentKernel` 的能力边界由「是否覆盖 `bind`」表达，不再需要独立 trait。

实现方：

- `VendorKernel`（f32 MatMul）：覆盖 `bind`，校验 `b` 为行主序连续 f32 二维视图，`DevBuf::alloc(k*n*4)` + `upload(b)`，把 B 的 `index` 收进 `BoundVendorKernel`；其 `forward` 每轮只 `DevBuf::alloc` A/C、`upload` A、`llm_sgemm_idx(…, b_idx, c_idx)`、`download` C、释放 A/C，**不动 B**。
- `ShardedKernel`：覆盖 `bind`，逐片对 B 的列段 bind（列并行）；`BoundShardedKernel::forward` 只把 A 逐片上传，复用各片常驻 B，输出按既有 `concat_columns`/`sum_parts` 拼回。
- 其余内核不覆盖 `bind`，走默认 `Ok(None)` → 调用方走原 `forward([x, w])` 路径，行为不变。

## 4. 决策（ADR）

### ADR-W-001 常驻是 `Kernel` 上的默认 `Ok(None)` 选做方法，不进 `Dispatcher::select`

- `Dispatcher::select` 以 `(kind, device, dtype, layout)` 为键，不携带权重身份；常驻是“某一层自己的权重”的生命周期，归属层/加载器，不属于内核派发表。
- 决策：`Kernel` 增 `fn bind(&self, b) -> Result<Option<Arc<dyn BoundOperator>>>`，默认 `Ok(None)`；`Dispatcher`、`Operator::forward` 签名一律不改。
- 否决独立 `ResidentKernel` trait：从 `Arc<dyn Kernel>` 下转需引入 `Any` 对象边界，与仓库回避 `Any` 下转的既有约束（`src/nn/ssm.rs`）相悖；默认方法让层/加载器直接 `kernel.bind(b)`，零下转、零新 trait、未实现方零改动。
- 后果：启用常驻的调用点直接调 `kernel.bind(b)`，`None` 回退无状态；派发路径零改动、零回归面。
- 备选：*独立 `ResidentKernel: Kernel` trait + 下转* —— 否决（见上，需 `Any`）。

### ADR-W-002 绑定显式、按句柄生命周期回收，绝不按权重身份缓存

- 现状风险：按指针/内容哈希缓存“同一份权重”会在原地改写、地址复用、权重替换时陈旧命中。
- 决策：`bind(b) -> Arc<dyn BoundOperator>` 显式构造，句柄 `Drop` 释放设备缓冲；权重改写/替换由调用方显式 rebind（drop 旧句柄 + bind 新权重）。契约不提供运行时陈旧检测。
- 后果：无隐式缓存，无陈旧窗口；句柄即所有权，`Arc` 共享收口生命周期。
- 备选：*按 `TensorView` 身份自动缓存* —— 否决。身份 ≠ 内容，加载期改写 / 原地覆盖都会陈旧命中，量化精度红线不容许。

### ADR-W-003 常驻 B 由绑定句柄独占，Drop 幂等释放（区别于逐调用 `DevBuf`）

- 现状：逐调用 `DevBuf` 显式 `release`、不挂 Drop（s3a 6.4），因为 A/B/C 三句柄同活一轮、多处出口。
- 决策：常驻句柄内部持有的 B 是 1:1 独占、索引不外泄、不可 `Clone`，在 `Bound*Kernel` 的 `Drop` 里幂等 `release`。逐调用 A/C 仍走显式 `release_all`。
- 后果：常驻缓冲不悬挂不重复 free；与 s3a 6.4 不冲突——6.4 约束的是同一轮多出口的临时句柄，常驻句柄的生命周期与 `Arc` 最后一次 drop 精确对齐。
- 备选：*常驻句柄也要求调用方显式 `close`* —— 否决。与 `Arc<dyn BoundOperator>` 的共享所有权相抵触，漏关即泄漏。

### ADR-W-004 首版 f32-only，f16 待桥补 `llm_hgemm_idx`

- 现状：`llm_sgemm_idx` 已接通；`llm_hgemm_idx` 不存在，f16 只有主机指针 `hgemm`。
- 决策：`Kernel::bind` 首版只接受 f32 连续二维；f16 权重请求直接 `Ok(None)` 回退无状态。
- 后果：fp8/量化权重（经参考量化内核，非厂商 f32 GEMM）天然不命中常驻，走既有路径；不伪接通。
- 备选：*首版在 Rust 侧把 f16 塞进 f32 缓冲* —— 否决。破坏 dtype 契约、引入隐式转换与精度风险。

### ADR-W-005 调用点归属层/加载器，不在派发层

- 决策：线性层（`src/nn/basic.rs`）在权重装载或首次前向时，对选中的内核直接 `kernel.bind(weight)` 并缓存 `Option<Arc<dyn BoundOperator>>`；前向优先 `bound.forward(ctx, x)`，`None` 回退 `run_one([x, w])`。权重替换时 rebind。
- 后果：改动收敛在层装配与 `VendorKernel`/`ShardedKernel` 实现，`Dispatcher`/`run_one`/`reference.rs` 零改动。
- 备选：*在 `Dispatcher::run` 内做常驻* —— 否决。派发层不持有层权重，无法跨调用记住句柄。

### ADR-W-006 消费方与基准同批落地，不预埋无消费槽

- 现状红线（s3a 第 5 节）：新增端口/槽无生产消费方即 clippy dead_code，禁 `#[allow]`。
- 决策：`Kernel::bind` 默认方法与 `BoundOperator` 与（a）`VendorKernel` f32 覆盖实现、（b）线性层消费点、（c）常驻基准 `bench_resident`（对照 12.12 的 M=1/16 数据）同一批落地，避免只出空回退骨架。
- 后果：每处新端口都有真实调用链，可用真机数值验收（见 §6）。

## 5. 落地顺序

| 步 | 内容 | 验收 |
| --- | --- | --- |
| W-1 | `Kernel::bind` 默认方法 + `BoundOperator` 端口；`VendorKernel` f32 `bind`/`BoundVendorKernel` | 本机 `--no-run` + clippy 0 告警；桥符号缺失时 `Ok(None)` |
| W-2 | 常驻基准 `bench_resident`：M=1/16、K=N=4096，无状态 vs 常驻，同机同形状 | nmb2/sha1 真机数值，见 §6 |
| W-3 | 线性层消费点：权重装载 bind，前向优先常驻，替换 rebind | lib/testkit 回归不变，量化对拍不变 |
| W-4 | `ShardedKernel::bind`（列并行，f32） | 双卡机 `tensor_parallel_two_cards` 数值一致 + 常驻对拍 |
| W-5 | f16 `llm_hgemm_idx`（桥侧，各 native 栈） | 后续独立批次，不在本设计闭包内 |

## 6. 验收标准（可测量）

- 单卡常驻解码（nmb2，M=1，K=N=4096）：无状态 53.2 ms/次 → 常驻预期 **≤ 3 ms/次**（只剩 A 上传 + C 下载 + 计算）。
- 双卡常驻张量并行（同形状）：预期相对无状态并行 160 ms 降到个位数毫秒，且与单卡常驻同精度（对拍容差沿用 `parallel_stress_two_cards`）。
- 数值一致性：常驻路径与无状态路径同输入输出逐元素一致（对拍参考实现），量化行断言不因常驻而变。
- 质量门禁：`cargo test -p llm --lib`、`-p testkit`、`clippy --workspace --all-features --all-targets` 0 告警；矩阵 `cargo xtask machines` 各机 PASS 且桥产物证据非 0。

### 6.1 实测（W-2，`73ab561`，release）

| 机器 | 形状 | 无状态 | 常驻 | 加速比 |
| --- | --- | --- | --- | --- |
| nmb2 | 1×4096×4096 | 60.7 ms | 0.12 ms | 503× |
| nmb2 | 16×4096×4096 | 61.6 ms | 0.28 ms | 221× |
| nmb2 | 64×4096×4096 | 62.0 ms | 1.05 ms | 59× |
| nmb2 | 1024³ | 5.35 ms | 3.19 ms | 1.7× |
| sha1 | 1×4096×4096 | 78.8 ms | 1.09 ms | 73× |
| sha1 | 16×4096×4096 | 77.7 ms | 1.20 ms | 65× |
| sha1 | 64×4096×4096 | 80.4 ms | 1.51 ms | 53× |
| sha1 | 1024³ | 3.34 ms | 2.21 ms | 1.5× |

单卡解码 M=1 目标「≤3 ms」实测 **0.12 ms**（nmb2），达标且远超预期；数值对拍 `resident_matmul_parity` 两机各 8 轮一致。

### 6.2 实测（W-3/W-4，`baf7a81`，release）

线性层生产路径（W-3）：nmb2 M=1 63.3 ms → **0.13 ms（479×）**、M=64 **0.96 ms（57×）**；
sha1 M=1 92.6 ms → **1.09 ms（85×）**。层路径与内核级常驻同量级，零额外开销。

双卡列并行常驻（W-4，TP2 常驻 vs 单卡常驻，同进程对照）：

| 机器 | 形状 | 单卡常驻 | TP2 常驻 | 比值 |
| --- | --- | --- | --- | --- |
| nmb2 | 1×4096×4096 | 0.12 ms | 0.29 ms | 2.4× 慢 |
| nmb2 | 16×4096×4096 | 0.31 ms | 0.50 ms | 1.6× 慢 |
| nmb2 | 64×4096×4096 | 1.09 ms | 1.18 ms | 1.08×（打平） |
| nmb2 | 1024³ | 3.46 ms | 6.16 ms | 1.8× 慢 |
| sha1 | 1×4096×4096 | 1.09 ms | 1.30 ms | 1.19× 慢 |
| sha1 | 16×4096×4096 | 1.20 ms | 1.45 ms | 1.21× 慢 |
| sha1 | 64×4096×4096 | 1.52 ms | 2.41 ms | 1.58× 慢 |
| sha1 | 1024³ | 3.45 ms | 4.99 ms | 1.45× 慢 |

相对 TP2 无状态：nmb2 M=1 160 ms → 0.29 ms（**560×**）、M=16 141 → 0.50（280×）、
1024³ 12.7 → 6.16（2.1×）；sha1 1024³ 13.3 → 4.99（2.7×）。
对拍 `sharded_resident_parity` / `linear_resident_parity` 两机各 3 形状 ×8 轮逐元素一致。

**结论**：W-4 把 TP2 差距从 1.3–3.0× 收窄到 1.1–2.4×，胜负由逐调用固定开销（每卡每轮
alloc/free + launch + 上下行）决定；详见 `docs/audit/2026-12-05-tensor-parallel-deep-dive.md`
（§6b 定量模型与 P1 路线：缓冲复用池 + 常驻线程是 TP2 反超的必要条件）。

### 6.3 实测（P1，`f12b821`+`ae727d5`，release，同机同进程对照）

P1（A/C 缓冲复用池 + 常驻 worker 线程）落地后 TP2 常驻 vs 单卡常驻：

| 机器 | 形状 | 单卡常驻 | TP2 常驻 | 比值 |
| --- | --- | --- | --- | --- |
| nmb2 | 1×4096×4096 | 0.113 ms | 0.102 ms | **0.90× 反超** |
| nmb2 | 16×4096×4096 | 0.299 ms | 0.297 ms | **0.99× 打平反超** |
| nmb2 | 64×4096×4096 | 0.901 ms | 1.077 ms | 1.20× 慢 |
| nmb2 | 1024³ | 2.82 ms | 4.87 ms | 1.73× 慢 |
| sha1 | 1×4096×4096 | 1.047 ms | 1.180 ms | 1.13× 慢 |
| sha1 | 16×4096×4096 | 1.113 ms | 1.278 ms | 1.15× 慢 |
| sha1 | 64×4096×4096 | 1.444 ms | 1.828 ms | 1.27× 慢 |
| sha1 | 1024³ | 1.873 ms | 3.479 ms | 1.86× 慢 |

解码形状（M=1/M=16）nmb2 首次实现 TP2 反超/打平；大形状差距转移为传输量不对称
（TP2 每轮 A 双份上行 + C 分片下行 + 主机拼接）与 sha1 桥侧同步地板（MUSA 单卡 M=1
池化后仍 1.05 ms，~1 ms 为逐调用同步等待）。P2 方向：桥侧异步流 + 设备侧归约/图捕获。
对拍 `resident_matmul_parity` / `sharded_resident_parity` / `linear_resident_parity`
两机各 3 形状 ×8 轮逐元素一致（P1 修复池槽精确匹配与 worker 退出序后复测）。

### 6.4 生产链路接线（W-3，`c0b27a6`）

- `Layer::bind_resident` 默认 no-op（镜像 `Kernel::bind` 范式）；`Linear` 移入 trait 覆写
  （原固有方法经 `dyn Layer` 派发不可达）；`Sequential` 递归绑定，`x` 直通子层（选核只看
  设备/精度/布局）。
- `AssembledModel::forward` 首前向装载期懒绑定整树权重一次（`resident_bound` 一次性标记）；
  `AssembledModel::bind_resident` 为装载方 rebind 入口（ADR-W-002：权重替换后再次调用即
  rebind，旧句柄随槽位替换释放）。
- 验证：`BindProbe` 计数测试（首前向绑定恰好一次、重复前向不重绑、显式调用即 rebind）；
  两机 `resident` 对拍三件套 6 项全过（trait 化零回归），nmb2 线性层基准 M=1 112.8 µs
  （527×）无回退。

### 6.5 实测（W-5 f16 常驻，`4a5bbcb`+`a07151f`，release）

- 桥补 `llm_hgemm_idx`：cuda.toml / musa.toml source 段各 +33 行（镜像 `llm_sgemm_idx`，
  `cublasHgemm` / `mublasHgemm` 按位重解释 `__half`，长度按 2 字节/元素校验，锁序与
  sgemm_idx 同构）；driver 增 `FnHgemmIdx` 契约 / `Bridge::hgemm_idx` 网关 / `bind`
  f16 分支 / `BoundVendorKernel::forward_f16`（A/C 池与几何校验共用，字节宽分派）。
- f16 视图契约：常驻要求连续行主序 u16 类型化缓冲零拷贝（`f16_elems`），无通用字节
  解码轨，不符即上抛不伪接通。
- 对拍 `hgemm_resident_parity`（f16 常驻 vs 主机 f32 oracle，相对容差 5e-2，×8 轮）：
  **win/A3000 CUDA 通过**（3×5×7 与 1×4096×4096 两形状，nvcc 新桥编译成功）；桥回归
  四件套（hgemm 无状态 / resident / sharded / linear）全过，sgemm_idx 无回归；
  **sha1/MUSA 通过**（同两形状）。nmb2（CUDA）待云主机恢复后补验。
- **sha1 f16 常驻基准**（release，同机同快照 vs f32 常驻，`0001864` 新增
  `gpu_resident_f16` / `gpu_linear_resident_f16` 档）：

  | 形状 | f32 常驻 | f16 常驻 | 比值 |
  | --- | --- | --- | --- |
  | M=1/4096² | 1042 µs | 549 µs | 1.90× |
  | M=16 | 1108 µs | 572 µs | 1.94× |
  | M=64 | 1498 µs | 706 µs | 2.12× |
  | 1024³ | 2119 µs | 1063 µs | 1.99× |

  全档位 ~2×，根因 D2H 字节线性主导（sha1 小尺寸段 ~16 GB/s、大尺寸段 ~2.4 GB/s），
  f16 减半 D2H 字节即全档收益；线性层生产路径与 driver 档一致（M=1 549 µs，无回退）。
  修正 P2 取证「固定 ~1ms 地板」表述（见 deep-dive §8.2）：无固定项，各尺寸段均字节线性。
- **win/A3000 f16 常驻基准**（release，同机对照）：

  | 形状 | f32 常驻 | f16 常驻 | 比值 |
  | --- | --- | --- | --- |
  | M=1/4096² | 239 µs | 186 µs | 1.29× |
  | M=16 | 374 µs | 228 µs | 1.64× |
  | M=64 | 1088 µs | 293 µs | 3.71× |
  | 1024³ | 2449 µs | 764 µs | 3.21× |

  f16 收益随 M 增大（1.29×→3.71×）：小尺寸档搬运占比低，大尺寸档 gemm f16 加速与
  搬运减半叠加；线性层 M=1 158 µs 优于 driver 档（186 µs，层路径无中间物化）。
  nmb2 已下线，CUDA 双卡线不再维护。

- **减码重构后复测（R118，提交 858504c）**：driver 对拍四合一（`resident_parity_core` +
  四壳）、常驻前向 f32/f16 双轨合一（`forward_impl`）、test 基准 dtype 参数化后，
  sha1（MUSA）与 win/A3000（CUDA）resident 对拍 5 项各 8 轮全绿；f16 常驻基准复测与
  重构前一致（win M=1 184 / M=16 229 / M=64 293 / 1024³ 802 µs vs 重构前 186 / 228 /
  293 / 764 µs；sha1 M=1 541 / M=16 559 / M=64 694 µs vs 549 / 572 / 706 µs）。
  减码净 −270 行（driver 4612→4522，test 965→785）。bjb1 云入口拒连未复测（MUSA+CUDA
  双线已覆盖 f32/f16 常驻路径）。

- **后续减码轮（R119-R121）**：R119 将 driver 七栈 cfg 全组合宏化为 `cfg_any_gpu`（−94 行，
  21 处共用一份列表），sha1（MUSA）/ win（CUDA）resident 对拍 5 项复测全绿——宏化语义等价
  真机确认。R120/R121 收敛 TCP 测试服务器（−27）、KV 管理器与分片索引夹具（−42），均测试段，
  不动真机代码路径。

- **减码轮补记（db95ecb…ade4dde，−274 行）**：engine / format / assembly / weight 夹具收敛
  （`fixture_kv` / `write_index` / `archive_from` / `mini_arch` / `lazy8` / `stub_tokenizer`），
  `cfg_any_gpu!` 提升为 crate 级宏，graph `attach_cpu`、transport `loopback_auth` / `dog_req`、
  wire `ok_response`、`FrameError::unsupported` 收敛；均测试段或无行为分支，未触真机路径。
- **R124 driver 测试电池装配（7ec4ca0，−30 行）**：cuda / musa / sycl / vulkan / opencl 五栈
  tests 内同构的 `archive` / `dispatcher` 夹具与 ladder / battery / parity 三段电池调用收敛为
  一份 `native_stack!` 声明（battery 必备，ladder / parity 按栈选配，`caps` / `hgemm` 以 tt
  透传；opencl 保留手写 Intel 守卫阶梯）。快照经 `git archive` 分发（不建 worktree）：
  sha1（MUSA）与 win（CUDA）`driver::` 各 34 项全绿、桥编译器报错 0；f16 常驻基准与
  R118 复测一致——sha1 M=1/16/64 = 557/580/811 µs、1024³ 1052 µs（f32 同档 1060/1149/1618/2417，
  比值 1.90–2.30×），win M=1/16/64 = 154/236/293 µs、1024³ 761 µs（f32 237/343/1139/2901，
  比值 1.45–3.88×）；线性层 f16 M=1 sha1 553 µs / win 184 µs。
- **R125 参考测试装配（4054e9e，−130 行）**：`run_f32` 收敛 CPU 上下文、单态前向与首输出
  读取，`adjoint_ones` 收敛单位上游梯度构造、`apply` 与各槽梯度读取；36 个同构用例只保留
  输入、期望与容差。`reference::` 115 项通过；纯 CPU 测试段，不触桥与真机路径。

## 7. 风险与缓解

- **陈旧权重**：无隐式缓存、句柄显式、权重替换 rebind（ADR-W-002）；层/加载器是唯一改写权重的所有者，职责单点。
- **缓冲泄漏/悬挂**：常驻句柄独占索引、Drop 幂等释放（ADR-W-003）；逐调用 A/C 沿用显式 `release_all`。
- **跨卡误绑**：`bind` 记录绑定时的 `DeviceId`，`forward` 断言 `ctx.device() == bound_device`，不一致返回 `InvalidState`（不隐式拷贝）。
- **内存占用**：常驻 B 长期占用显存；与激活临时缓冲分簿籍（既有 ADR-S-002），常驻按模型权重大小显式记账，不在激活空闲链回收。
- **f16/量化不命中**：显式 `Ok(None)` 回退，不伪接通（ADR-W-004）。

## 8. 与既有文档的关系

- `device-storage-resident-design.md`：Storage 接缝 + 簿籍层（`StorageKind::Device`、alloc/free/copy 端口、MemoryPool）。本文不依赖其 P2-1/P2-3/P2-4 先落地——常驻走内核侧 `DevBuf`（s3a 定稿 A），可先行取得解码收益；`StorageKind::Device` 与池化仍按原计划推进，二者在“权重分簿籍、Drop 释放”口径上对齐。
- `phase2-a1-s3a-device-buffer-plan.md`：设备缓冲原语与 `llm_sgemm_idx` 的现状；本文复用其 `DevBuf` 与“内核经 Ctx/bridge 分配”定稿 A，仅新增“跨调用复用 B”的生命周期契约。
- 归档 `docs/audit/2026-12-04-quant-precision-closure.md` 12.12 节的“下一步方向”即本文的正式落地件。
