# A1 · S3a 设备缓冲（alloc/free/destroy）实施清单

> 状态：动工前拆解，**未写生产码**。本文只做字段级改动点、接缝与待裁决盘点，供 S3a 定稿后落码。
> 落地注记（2026-12-04，本机 Metal 模板）：未走 `VendorDriver` 注入槽，分配/上下行经内核 `Ctx/bridge` 收口为 `DevBuf` 句柄（定稿 A）；`alloc/free/upload/download` 槽在 `Bridge` 解析，native  VendorKernel 读取，libloading 族仍 `None` 降级。句柄显式 `release`、幂等置 `-1`，首版不挂 `Drop`（裁决 6.4）。`Storage::alloc` 设备分支未接通，设备缓冲由内核侧产出（定稿 A）。
> 回填进展（2026-12-04）：native 族 metal/cuda/musa/sycl/vulkan 缓冲族 `alloc/free/upload/download/destroy` 五符号已在各自 `.cargo/device/<stack>.toml` 内嵌源码齐备；Rust 侧 `Bridge` 五槽通用 dlsym 承接、`DevBuf` 既有消费，零 Rust 改动。`driver.rs` 顶层文本级契约回归用例 `native_bridge_buffer_symbols_present` 免编译免真机锁定五族回填不回退（default features 下可跑）。opencl/rocm libloading 族 Ctx 只持设备快照不持库，缓冲/算子槽 `None` 降级（裁决 6.3）；vulkan 为混合栈——L3 libloading 只枚快照，L4 另有 native 内嵌桥经 `native::ctx("vulkan")` 持 bridge，缓冲族落在该 native 桥。桥 C++ 编译与真机数值对拍留 region41(CUDA)/sha1(MUSA)/Win(SYCL/Vulkan) 远端批次，本机无 nvcc/mcc/icpx/Vulkan 头不自检。
> 索引链路续注（2026-12-04）：`llm_sgemm_idx`（设备缓冲索引 GEMM，数据已在设备侧、桥内不再上传输入，结果留 c 缓冲由 Rust download）metal、cuda、sycl、vulkan 已接通并真机对拍；musa 桥档案 `llm_sgemm_idx` 与回环/索引用例已同构回填，Rust 侧 check/clippy 绿，真机 muBLAS 索引链路对拍留 sha1（MTT S4000 MUSA5.2.0）批次。cuda 经 Win A3000(sm86) nvcc13.3、sycl 经 Win UHD750 oneAPI 2026.0、vulkan 经 Win UHD750 MSVC 14.51 + VulkanSDK 1.4.363.1 现场编译，各自 `*_sgemm_idx_matches_reference` 真机对拍一致，导出表核实 `llm_sgemm_idx` 在位。`softmax` 仅 metal 经 MPS 预置接通：cuBLAS/oneMKL/muBLAS/Vulkan compute 均不覆盖 softmax（softmax 属 cuDNN `cudnnSoftmaxForward` 或手写 kernel），Win 机缺 cuDNN、仓内红线不手写 CUDA/SYCL/MUSA/Vulkan kernel，故 cuda/musa/sycl/vulkan softmax 走 native reference 兜底，不预埋桥符号。
> 关联：`phase2-a1-s1s3-ffi-contract.md`（FFI 契约定稿）、`phase2-a1-x2-metal-gap.md`（G1–G9 缺口）。
> 基线：NCLOC 24993 / 82，633 passed / 8 skipped / 0 failed。

## 1. 前置事实（已逐锚点核定）

1. **生产路径没有任何设备侧 `Storage::alloc` 调用方**。`Storage::alloc`（`storage.rs:180`）现有调用全是 CPU/测试：`storage.rs:370/377`、`test.rs:113`；设备张量目前一律由 `from_host / from_host_f32 / write_view` 构造为 host `Owned` 视图（`storage.rs:211/224/237`）。
2. `Storage` 是静态关联分配，函数签名只收 `byte_len/dtype/device/align`，**不持 registry、context 或桥句柄**；设备侧要分配必须先有一条「设备 → driver/ctx → bridge」的取端口链路。
3. 通用厂商引擎 `VendorKernel` 持 `Arc<Ctx>`（`driver.rs:831`），native 族 `Ctx.bridge: Arc<Bridge>`（`driver.rs:717-718`）可经桥调符号；libloading 族（opencl/rocm/vulkan/sycl）上下文只持设备快照，库符号落在静态 `LIB`/函数指针，**Ctx 内不持库**（例：`OpenclCtx{ devices }` `driver.rs:1875-1877`）。
4. 桥现存导出符号仅 8 个 `llm_dev_count/name/handle/cap_flags/sgemm/hgemm/softmax/host_unregister`；无 alloc/free/upload/download/destroy/queue。native 自编译桥（metal/cuda/musa/sycl）读 `<name>.toml` 的 `source` 内嵌源码现场 `compile()`；libloading 族走档案 `probe_symbols/driver_symbols`。
5. 泛型阻塞已确认（S2 回退教训）：`VendorDriver<C>::ctx: Arc<C>` 各栈上下文类型不保证含 `bridge` 字段；不能直接 `ctx.bridge.destroy`，须仿 `handle` 走函数指针注入。

## 2. 栈分层与注入落点（7 主栈）

| 栈 | ports 装配 | 上下文 / 库归属 | 注入可行性 |
| --- | --- | --- | --- |
| metal | `native_l3!` 宏 `driver.rs:1198` | `native::Ctx{bridge}` | 经 `&Ctx` 闭包取桥 |
| cuda | `native_l3!` 宏 `driver.rs:1508` | `native::Ctx{bridge}` | 经 `&Ctx` 闭包取桥 |
| musa | `native_l3!` 宏 `driver.rs:1692` | `native::Ctx{bridge}` | 经 `&Ctx` 闭包取桥 |
| opencl | 独立 `ports` `driver.rs:1997` | `OpenclCtx{devices}`，符号在静态 `LIB` | 闭包拿不到库；族级暂 `None` 或注入无参 fn |
| rocm | 独立 `ports` `driver.rs:2414` | libloading 族 | 同上 |
| vulkan | 独立 `ports` `driver.rs:2628` | 混合栈：L3 libloading 枚快照；L4 native 内嵌桥经 `native::ctx("vulkan")` 持 bridge | L4 经 `&Ctx` 闭包取桥；L3 快照族槽 `None` |
| sycl | 独立 `ports` `driver.rs:2881` | libloading 族 | 同上 |

### 2.1 注入链改动点（native 族先行）

1. `VendorDriver<C>`（`driver.rs:176`）在 `handle: fn(&C)->usize` 旁补可选注入槽：
   - `destroy: Option<fn(&C)->i32>`（首版仅复位静态缓存，见契约 6.2）；
   - `alloc: Option<fn(&C, usize, u32) -> i64>`（返回登记表索引，6.1）；`free: Option<fn(i64) -> i32>` 可后置。
   签名按各槽先定死，避免预埋未消费槽触 dead_code（红线上一轮已踩）。
2. `vendor_ports(...)`（`driver.rs:274`）签名对齐新增槽；`VendorDriver` 构造处注入。
3. `native_l3!` 宏（`driver.rs:1129-1164`）`ports()` 转发新增参数；native 注入函数经 `ctx: &native::Ctx` 访问 `ctx.bridge`。
4. 独立 4 栈 `ports` 对齐签名；libloading 族本批传 `None` 降级（6.4：缺能力不标已接通）。
5. `VendorDriver::close` 覆写：调 `self.destroy`（存在且非空时），幂等；缺槽走 trait 默认空实现。

### 2.2 桥侧（Metal 首栈，`.cargo/device/metal.toml` 内嵌 ObjC++）

- 登记表：`static NSMutableArray<MTLBuffer*>` 或索引表，`llm_alloc(bytes, dtype_tag) -> i64` 返回登记表索引（非 `gpuAddress`，契约 6.1）；`llm_free(index)` 回收并置空项；`llm_destroy()` 首版只复位静态 device/queue/表（6.2）。
- Shared 存储模式；句柄位不复用后校验；Rust 侧只存 `opaque: usize`，不持裸 ObjC 引用（契约 §3）。
- 符号缺失 → Rust 侧 `None` 降级，不硬失败（6.4）。

## 3. 设备分配端口归属（定稿 A）

`Storage::alloc` 静态路径拿不到桥。三选项：

- **A（定稿）. 内核经 `Ctx/bridge` 分配**：`VendorKernel` 执行时持 `Arc<Ctx>`，经 `ctx.bridge.alloc` 取索引，直接构造 `Foreign{opaque: index}`。`Storage::alloc` 设备分支不在本批接通；设备缓冲由内核侧产出。与现有 `Ctx` 缓存/句柄装配（ADR-A1-002）一致，不新增 registry→storage 反向链路。
- ~~B. 设备 allocator 端口~~：否决。`NativeDriver` 加 `alloc`，registry 按 device `port(...)` 解析；需把 registry 句柄带进静态分配路径，链路最长。
- ~~C. 桥进程缓存按设备名取~~：否决。仿 `native::ctx(name)` 按 device 名查桥缓存；仅 native 族可用，libloading 族不适用。

> 定稿 **A**：桥符号 + native 注入槽 + `Foreign` 登记结构随 S4 内核同批落地；设备分配消费方是内核，不在静态 `Storage::alloc` 接通。

## 4. Foreign 登记与回拷接缝（S3a 仅登记结构，回拷属 S3b/S4）

- `StorageKind::Foreign{ opaque: usize }`（`storage.rs:131`）：登记真实索引位，`opaque:0` 退出设备在位路径（accept#3）。
- `host_bytes()`（`storage.rs:313`）Foreign 仍返回 `None`；设备数据回拷走 S3b `download` 原语，不在 S3a。
- Drop 联动 `host_unregister`（`storage.rs:143-154`）：设备 `Foreign` 释放后续接 `llm_free` 索引回收；首版可先不挂 `free`，避免悬挂索引。

## 5. 消费方与 dead_code 核对（红线）

- 新增桥可选槽/注入字段若**没有生产消费方**，clippy 报 dead_code，仓规禁 `#[allow]` 压告警。S3a 落码必须保证每个新增槽在本机 Metal 在位路径有真实调用链，或与 S4 设备张量内核同批落地。
- 独立 feature 全 `--no-run` + default `clippy` 0 warning/error 门禁；Metal 专项 `cargo test --features metal-mps --lib device::driver`（触发现场编译，源码哈希缓存 temp/llm-native）。
- 不改 `reference.rs` 数值语义与既有测试断言；CPU/骨架 ConfigDriver/测试桩占位 NULL 白名单保留（ADR-A1-005）。

## 6. 定稿裁决项（对齐契约 §6）

| # | 事项 | 定稿 | 否决项 / 理由 |
| --- | --- | --- | --- |
| 6.1 | 分配端口归属（§3 A/B/C） | **A 内核经 Ctx/bridge** | B 链路最长；C 仅 native 族 |
| 6.2 | S3a 是否与 S4 合并批次 | **合并为一个 A1 真机批**：alloc/free/destroy 槽随设备张量内核同批落地，规避 dead_code 预埋 | 先出符号骨架：再踩 S2 同类预埋红线 |
| 6.3 | libloading 族本批槽位 | 全 `None` 降级，仅 metal/native 族接通 | 强行注入无参 fn：与静态 LIB 生命周期耦合 |
| 6.4 | `Foreign` Drop 是否挂 `free` | 首版不挂，索引回收随内核调用结束显式 free | 首版挂 free：悬挂/重复 free 风险 |
| 6.5 | 登记表索引类型 | `i64`，-1/负为错误码位 | `usize`：错误码需另立返回通道 |

## 7. 落码前置核对清单

- [ ] 复核 `native::Ctx`/`Bridge` 可见性与符号表解析（`driver.rs:434-460, 616-644, 717-721`）。
- [ ] 复核 Metal `.mm` static 生命周期与 Shared 存储（`metal.toml:37-44`）。
- [ ] 复核 `Storage::alloc`/`Foreign`/`host_bytes` 接缝（`storage.rs:131,180,198-207,313`）。
- [x] §6 裁决已定稿（对齐契约 §6）；台账 A1 一次性 ship，不可重复记账。
