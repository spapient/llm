# A1 真机批落码执行单（S3a → S3b → S4 → S5）

> 状态：动工前最后收口；**生产码未写**。本单把五份设计稿（生命周期设计 / X2 缺口 / FFI 契约 / S3a 清单 / S3a+S4 实施稿）收敛为可勾选的落码步骤，行号为 A6 ship 后本轮实测锚点，动工前须以重读现状为准。
> 基线（本轮实测）：NCLOC **25074 / 82**；`nextest --workspace` **633 passed / 8 skipped / 0 failed**；default clippy **0 warning/error**；`--features metal-mps` driver **11 passed**；clang++ 21.0.0 在位，桥缓存命中 `$TMPDIR/llm-native/metal/<hash>`。
> 红线沿用：不加依赖；测试只用自研 rstest；不改 `reference.rs` 数值语义与既有断言；禁 `#[allow]` 压 dead_code；逐批独立 ship 可回滚。

## 0. 批次归属与提交切分（agent 门禁取证复述）

- **生产 `.rs`（归 A1，一次 ship）**：`src/device/driver.rs`、`src/storage.rs`。framework/context 按方案 A 不新增反向链路，保留在 touches 上界（`src/device/framework.rs`、`src/context.rs`）。
  - 归属规则：`touches` 路径与改动文件**精确相等**才命中；同文件不可拆归两条（driver.rs 内注入链与内核进出必须同条目 ship）。
- **桥档案（独立 chore commit，不进 ship 的 `.rs` add）**：`.cargo/device/metal.toml`。
- **testkit gpu 对拍（独立台账条目，不归属 A1）**：`testkit/src/e2e.rs`（或 `verify.rs`），生产通路通后补。
- A1 为一次性 blocking 条目，三条 accept 缺一不可，id 不可重复记账；前置子切片须另立条目（A6 即先例）。

## 1. 现状锚点（本轮重读，落码前复核偏移）

| 接缝 | 锚点 | 现状 |
| --- | --- | --- |
| `Bridge` 槽 | `driver.rs:480-499` | count/name/handle/cap_flags/sgemm/hgemm/softmax/host_unregister/destroy；无 alloc/free/upload/download/queue |
| `load` 解析 | `driver.rs:645-688` | 硬编码 `llm_*` dlsym，缺符号 `.ok().map(\|s\| *s)` 降级 None |
| `Ctx` | `driver.rs:748-750` | `{ bridge: Arc<Bridge> }`；`ctx(name)` 进程缓存 `:755-773` |
| native 函数 | `driver.rs:777-792` | `handle/measure/destroy`（cfg metal/cuda/musa）；alloc/free/upload/download/queue 待补 |
| `VendorDriver<C>` | `driver.rs:176-181` | ownership/ctx/handle/destroy；close 覆写 `:215-227` |
| `vendor_ports` | `driver.rs:296-321` | 8 参数；native 宏 `:1191-1200` 传 `Some(destroy)`；opencl `:2045` / rocm `:2463` / vulkan `:2678` / sycl `:2932` 传 `None` |
| `VendorKernel` | `driver.rs:869-875` | 持 `Arc<Ctx>`；前向 `:1011-1113` host→桥→host |
| 内核切片 | `driver.rs:880-920` | `f32_slice/f16_slice` 从 `host_bytes()` 取主机连续切片 |
| 计算调用 | `driver.rs:922-1003` | `sgemm/hgemm/softmax` 收主机裸指针，输出回 `Vec` 再 `from_host_*` |
| `factory` | `driver.rs:1128-1157` | `ctx(backend)?` 装配 `VendorKernel` |
| `StorageKind` | `storage.rs:121-132` | `Owned/Slice/Foreign{opaque:usize}` |
| `Storage::alloc` | `storage.rs:180-208` | CPU 走 Owned；设备分支 `Foreign{opaque:0}` 占位 `:201` |
| `host_bytes` | `storage.rs:313-323` | Foreign → None |
| `Context` | `context.rs:13-17` | device/framework/adapter；**不堆**句柄/队列/池字段（ADR-A1-002） |
| 中立契约 | `contract.rs:27-35` | 仅 `device()/capability()`，不扩 |
| Metal 桥 | `metal.toml:37-44` static device/queue；`:84-196` sgemm/hgemm/softmax | static shape 复用 buffer + MPSMatrix + 内核，互斥锁串行；无登记表 |
| 测试桩构造 `VendorDriver` | `driver.rs:1504 / 1648 / 2120 / 3190 / 3199 / 3208` | 6 处测试桩；新增字段时同步补 `None`（A6 先例） |

## 2. Step 1 — 桥登记表与新导出（`metal.toml`，chore）

不改动现有 `llm_sgemm/llm_hgemm/llm_softmax` 的主机指针契约与对拍行为（首版保守过渡，见 §6 裁决点 D1）。

1. **登记表**（文件级，互斥锁保护）：
   - 顶部 `#include <vector>`；`struct Entry { id<MTLBuffer> buf; NSUInteger len; };`
   - `static std::mutex reg_mtx; static std::vector<Entry> registry;` 复用空槽（`buf == nil`），否则 push_back；索引即 `size_t` 下标，跨边界转 `i64`。
2. 导出符号（对齐契约 §4，Shared 存储模式，`pmemcpy` 复用 `:21-33`）：
   - `llm_alloc(size_t bytes, int dtype) -> long long`：`[shared_device() newBufferWithLength:options:MTLResourceStorageModeShared]`；dev 缺 / 分配失败返 `-1`；成功返登记表索引。`dtype` 首版仅签名保留（长度已给字节数）。
   - `llm_free(long long index) -> int`：索引越界或 `buf==nil` 返 `-1`；否则释放并置空项，返 0；重复 free 幂等返 `-1`。
   - `llm_upload(long long dst, const void *host, size_t bytes) -> int`：查表校验 `len >= bytes`，`memcpy(registry[dst].buf.contents, host, bytes)`。
   - `llm_download(long long src, void *host, size_t bytes) -> int`：查表校验，`memcpy(host, registry[src].buf.contents, bytes)`。
   - `llm_queue() -> unsigned long long`：返 `shared_queue()` 句柄位；无 device 返 0。
   - `llm_destroy()`：复位登记表与 shape 复用 static（必要时把函数内 static 提级到文件作用域以便复位）；**device/queue 保留至进程退出析构**（契约 6.2）；幂等返 0。
3. 编译段 `[build.macos]`（`:205-210`）不变；`-framework Metal/MetalPerformanceShaders` 已在位。

## 3. Step 2 — Rust Bridge 槽与 native 函数（`driver.rs`）

1. **Fn 类型别名**（`:458-471` 族）：
   - `FnAlloc = unsafe extern "C" fn(usize, i32) -> i64`
   - `FnFree = unsafe extern "C" fn(i64) -> i32`
   - `FnUpload = unsafe extern "C" fn(i64, *const u8, usize) -> i32`
   - `FnDownload = unsafe extern "C" fn(i64, *mut u8, usize) -> i32`
   - `FnQueue = unsafe extern "C" fn() -> u64`
2. **`Bridge` 补可选槽**（`:480-499`）：`alloc/free/upload/download/queue: Option<...>`；`load()` `:663-685` 按 `llm_alloc/llm_free/llm_upload/llm_download/llm_queue` dlsym 降级 None。
   - dead_code 核对：每个槽必须被 Step 3/4 的 Rust 读取方引用；native 族经 `Ctx.bridge`，libloading 族槽留 None。若某槽本批无读取方，**不落地该槽**（避免预埋死件）。
3. **native 函数**（`:777-792` 旁，cfg `metal/cuda/musa`）：
   - `alloc(ctx, bytes, dtype_tag) -> Result<i64>`：`-1` → `InvalidState("device alloc failed")`；
   - `free(ctx, idx) -> i32`；`upload(ctx, idx, host, bytes) -> Result<()>`；`download(ctx, idx, host, bytes) -> Result<()>`；`queue_of(ctx) -> u64`。
   - 缺符号映射 `Err(InvalidState("native: <sym> absent"))`，不 panic、不伪造非零位。
4. **`VendorDriver` 不新增 alloc 注入字段**（方案 A：消费方是 `VendorKernel` 经 `Arc<Ctx>.bridge`，不走 driver 注入链）；`vendor_ports` 签名本批不动。

## 4. Step 3 — Storage Foreign 构造（`storage.rs`）

- 补构造点 `Storage::foreign(index: usize, dtype: DType, device: DeviceId, align: usize, byte_len: usize) -> Arc<Self>`，封装 `Foreign { opaque: index }`；元数据（dtype/device/align/byte_len）沿用既有字段。
- `Storage::alloc` 设备分支首版**不经静态路径取桥**（无 ctx 句柄，方案 A）；真机归属内的设备缓冲由内核 Step 4 经 `bridge.alloc` 产出并走 `foreign()`。静态 `alloc` 设备分支在骨架/测试白名单路径维持占位，退出真机命中路径（accept#3 / ADR-A1-005）。
- `host_bytes()` 对 Foreign 仍返 None；回拷只走 `download` 原语构造 host `Owned`。

## 5. Step 4 — VendorKernel 设备缓冲进出（`driver.rs`）

首版闭环口径（实施稿 §2）：**upload → 设备计算 → download 回主机**；单次调用内分配回收，跨算子常驻复用归 D1/D4。

1. **f32 MatMul 分支**（`:1059-1094`）：
   - 输入仍取 host 连续切片（oracle `read_view` 拒 Foreign，输入视图仍是 host Owned）；
   - 输出：`bridge.alloc(m·n·4, F32)` 取索引 → 计算结果回 `Vec<f32>` → `upload` 到输出缓冲（或按 §6 D1 口径直传设备索引给计算符号）→ `download` 回 host `Vec` → `from_host_f32` 包 host 视图供 `compare_outputs` 对账；
   - 索引 `-1`/越界 → `InvalidState`；`free` 首版随内核调用结束显式回收，**Drop 暂不挂 free**（契约 6.3）。
2. **f16 / SoftMax**：先维持既有主机指针过渡路径；索引入参切换随 D1 决策推进，不在首版强行同改。
3. **Foreign 输入直传分支**：首版链路内不出现 Foreign 输入；不预埋死直传码（实施稿 §3.3-1）。

## 6. 动工前待定裁决点

- **D1 桥计算符号入参深度**：定稿 6.2 倾向甲——`sgemm/hgemm/softmax` 入参从主机裸指针改为设备索引，桥内从登记表取 MTLBuffer 建 MPSMatrix。**风险**：重构现有 static-shape 复用桥，可能影响 11 项通过测试。**保守预案**：首版保留主机指针计算契约，alloc/upload/download 仅贯通缓冲原语与 Foreign 登记；索引入参切换列为 S4 后半段。动工前先在 Metal 现场编译验证甲方案 MPSMatrix 包装可行性，再定是否首版切索引。
- **D2 queue 槽消费方**：`llm_queue` 句柄位首版是否有内核/驱动读取方；无读取方则 queue 槽本批不落地（避免死件），留 accept#1 队列句柄上提同批补。
- **D3 远端栈**：首栈本机 Metal；region41 CUDA 须先同步当前仓并链 12.6 运行库，不作首条闭环。

## 7. Step 5 — 测试与回归（自研 rstest，不改既有断言）

- 桥符号在位：`bridge.alloc/free/upload/download`（及 `queue` 若落地）`is_some()`；缺符号栈 `None` 降级路径。
- 回环：`alloc → upload(确定性 f32) → download` 回 host，逐元素一致；未知索引 free / 越界 upload-download 返错误码。
- Foreign 登记：真机归属内分配 `opaque != 0`；`host_bytes()` 返 None。
- 既有 11 项 Metal 对拍断言保留；CPU/骨架/测试桩 NULL 与 `opaque:0` 白名单断言不动（ADR-A1-005）。
- testkit gpu 回路（独立条目）：`assemble_dispatcher` + `Context` 链下候选取 `VendorKernel`，oracle 仍 CPU 参考档，输出 download 后 `compare_outputs/all_matched` 容差对账。

## 8. Step 6 — 门禁矩阵（动工与 ship 前逐项过）

- `cargo fmt --all --check`
- `cargo clippy --workspace --all-targets`（default 0 warning/error；framework.rs:552 既有 matches! 观察项维持现状）
- `cargo nextest run --workspace`（633 基线只增不减）
- `cargo test --features metal-mps --lib device::driver`（现场编译桥，源码哈希缓存）
- 七主栈 + all-features `--no-run` 0 error；逐 feature 无 dead_code/unused 断裂。

## 9. 回滚边界

- `metal.toml` 桥档案独立 chore，可单独回退（Rust 侧槽 None 降级不依赖桥实现）。
- Rust 批 driver.rs + storage.rs 同条目 ship；半成品不入库（无消费方槽不落地）。
- 远端仓 `/root/llm`、`C:\Users\fei\llm*` 均非 git 快照，真机编译对拍前须先同步当前仓代码。
